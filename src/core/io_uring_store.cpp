#include "extensa/core/io_uring_store.hpp"

#include "extensa/core/assert.hpp"

#ifdef _WIN32

#include "extensa/core/win_compat.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>

namespace extensa {

namespace {

struct OverlappedSlot {
    OVERLAPPED ov{};
    size_t req_idx{0};
    size_t head_skip{0};
    uint32_t expected_read{0};
    uint8_t* bounce_ptr{nullptr};
};
static_assert(offsetof(OverlappedSlot, ov) == 0, "OVERLAPPED must be the first member of OverlappedSlot");

}  // namespace

IoUringStore::IoUringStore() = default;

IoUringStore::~IoUringStore() {
    close();
}

void IoUringStore::close() {
    for (void* h : handles_) {
        if (h != nullptr && h != INVALID_HANDLE_VALUE) {
            ::CloseHandle(static_cast<HANDLE>(h));
        }
    }
    handles_.clear();
    completed_.clear();
    if (iocp_ != nullptr) {
        ::CloseHandle(static_cast<HANDLE>(iocp_));
        iocp_ = nullptr;
    }
    if (bounce_pool_ != nullptr) {
        compat::aligned_free_bytes(bounce_pool_);
        bounce_pool_ = nullptr;
    }
    bounce_pool_bytes_ = 0;
    queue_depth_ = 0;
    timeout_ms_ = kDefaultTimeoutMs;
    direct_io_ = false;
    fallback_to_pread_ = false;
    pread_fallback_events_ = 0;
}

bool IoUringStore::init(const std::vector<std::string>& paths, uint32_t queue_depth, bool use_direct_io,
                        std::string& err) {
    close();
    if (paths.empty()) {
        err = "IoUringStore::init called with empty path list";
        return false;
    }
    if (queue_depth < 16) queue_depth = 16;
    // Allow full V<=16 decode PLE batches (up to 256 misses) to stay single-shot async without mid-batch sync.
    if (queue_depth >= 128u && queue_depth < 256u) queue_depth = 256u;

    timeout_ms_ = kDefaultTimeoutMs;
    if (const char* env_to = std::getenv("EXTENSA_IOURING_TIMEOUT_MS"); env_to && env_to[0] != '\0') {
        char* end = nullptr;
        const unsigned long v = std::strtoul(env_to, &end, 10);
        if (end != env_to && *end == '\0') {
            timeout_ms_ = static_cast<uint32_t>(std::min<unsigned long>(v, 600000ul));
        }
    }

    HANDLE iocp = ::CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0, 1);
    if (iocp == nullptr) {
        err = "CreateIoCompletionPort failed: " + compat::win32_error_string(::GetLastError());
        return false;
    }
    iocp_ = static_cast<void*>(iocp);

    auto open_all = [&](bool direct, bool& rejected_direct) -> bool {
        rejected_direct = false;
        const DWORD flags = FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS |
                            (direct ? FILE_FLAG_NO_BUFFERING : 0u);
        handles_.reserve(paths.size());
        for (size_t i = 0; i < paths.size(); ++i) {
            HANDLE h = ::CreateFileA(paths[i].c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                     OPEN_EXISTING, flags, nullptr);
            if (h == INVALID_HANDLE_VALUE) {
                const DWORD gle = ::GetLastError();
                if (direct && (gle == ERROR_INVALID_PARAMETER || gle == ERROR_NOT_SUPPORTED)) {
                    rejected_direct = true;
                    return false;
                }
                err = "IoUringStore CreateFileA(" + paths[i] + ") failed: " + compat::win32_error_string(gle);
                return false;
            }
            if (::CreateIoCompletionPort(h, iocp, static_cast<ULONG_PTR>(i), 0) == nullptr) {
                const DWORD gle = ::GetLastError();
                ::CloseHandle(h);
                err = "CreateIoCompletionPort(associate " + paths[i] + ") failed: " + compat::win32_error_string(gle);
                return false;
            }
            handles_.push_back(static_cast<void*>(h));
        }
        return true;
    };

    bool actual_direct = use_direct_io;
    bool rejected_direct = false;
    if (!open_all(actual_direct, rejected_direct)) {
        if (rejected_direct && actual_direct) {
            for (void* h : handles_) {
                if (h != nullptr && h != INVALID_HANDLE_VALUE) ::CloseHandle(static_cast<HANDLE>(h));
            }
            handles_.clear();
            actual_direct = false;
            if (!open_all(false, rejected_direct)) {
                close();
                return false;
            }
        } else {
            close();
            return false;
        }
    }

    queue_depth_ = queue_depth;
    direct_io_ = actual_direct;
    completed_.assign(queue_depth_, 0u);

    if (direct_io_) {
        bounce_pool_bytes_ = static_cast<size_t>(queue_depth_) * kMaxBounceBytes;
        void* p = compat::aligned_alloc_bytes(kBlockAlign, bounce_pool_bytes_);
        if (p == nullptr) {
            err = "aligned_alloc_bytes failed for IoUringStore FILE_FLAG_NO_BUFFERING bounce pool";
            close();
            return false;
        }
        bounce_pool_ = static_cast<uint8_t*>(p);
    }
    return true;
}

bool IoUringStore::pread_one(const IoReadReq& r, std::string& err) const {
    EXTENSA_ASSERT(r.file_index < handles_.size());
    EXTENSA_ASSERT(r.dst != nullptr);
    if (r.nbytes == 0) return true;

    HANDLE h = static_cast<HANDLE>(handles_[r.file_index]);
    HANDLE ev = ::CreateEventA(nullptr, TRUE, FALSE, nullptr);
    if (ev == nullptr) {
        err = "CreateEventA failed for sync fallback: " + compat::win32_error_string(::GetLastError());
        return false;
    }

    // Setting low bit of OVERLAPPED.hEvent suppresses posting to the associated IOCP.
    OVERLAPPED ov{};
    ov.hEvent = reinterpret_cast<HANDLE>(reinterpret_cast<uintptr_t>(ev) | 1u);

    if (direct_io_) {
        const uint64_t aligned_off = r.file_offset & ~(static_cast<uint64_t>(kBlockAlign) - 1);
        const size_t head_skip = static_cast<size_t>(r.file_offset - aligned_off);
        const uint64_t aligned_end =
            (r.file_offset + r.nbytes + kBlockAlign - 1) & ~(static_cast<uint64_t>(kBlockAlign) - 1);
        const DWORD read_len = static_cast<DWORD>(aligned_end - aligned_off);
        EXTENSA_ASSERT_MSG(read_len <= kMaxBounceBytes, "direct sync fallback read exceeds bounce slot size");

        alignas(kBlockAlign) uint8_t aligned_buf[kMaxBounceBytes];
        ov.Offset = static_cast<DWORD>(aligned_off & 0xFFFFFFFFull);
        ov.OffsetHigh = static_cast<DWORD>(aligned_off >> 32);

        const BOOL ok = ::ReadFile(h, aligned_buf, read_len, nullptr, &ov);
        if (!ok && ::GetLastError() != ERROR_IO_PENDING) {
            const DWORD gle = ::GetLastError();
            ::CloseHandle(ev);
            err = "direct sync ReadFile fallback failed: " + compat::win32_error_string(gle);
            return false;
        }
        DWORD xfer = 0;
        if (!::GetOverlappedResult(h, &ov, &xfer, TRUE)) {
            const DWORD gle = ::GetLastError();
            ::CloseHandle(ev);
            err = "direct sync GetOverlappedResult failed: " + compat::win32_error_string(gle);
            return false;
        }
        ::CloseHandle(ev);
        if (static_cast<uint64_t>(xfer) < head_skip + r.nbytes) {
            err = "short direct sync fallback read";
            return false;
        }
        std::memcpy(r.dst, aligned_buf + head_skip, r.nbytes);
        return true;
    }

    ov.Offset = static_cast<DWORD>(r.file_offset & 0xFFFFFFFFull);
    ov.OffsetHigh = static_cast<DWORD>(r.file_offset >> 32);
    const BOOL ok = ::ReadFile(h, r.dst, static_cast<DWORD>(r.nbytes), nullptr, &ov);
    if (!ok && ::GetLastError() != ERROR_IO_PENDING) {
        const DWORD gle = ::GetLastError();
        ::CloseHandle(ev);
        err = "buffered sync ReadFile fallback failed: " + compat::win32_error_string(gle);
        return false;
    }
    DWORD xfer = 0;
    if (!::GetOverlappedResult(h, &ov, &xfer, TRUE)) {
        const DWORD gle = ::GetLastError();
        ::CloseHandle(ev);
        err = "buffered sync GetOverlappedResult failed: " + compat::win32_error_string(gle);
        return false;
    }
    ::CloseHandle(ev);
    if (static_cast<uint32_t>(xfer) != r.nbytes) {
        err = "short buffered sync fallback read";
        return false;
    }
    return true;
}

bool IoUringStore::read_batch_pread(const IoReadReq* reqs, size_t count, std::string& err) const {
    for (size_t i = 0; i < count; ++i) {
        if (!pread_one(reqs[i], err)) return false;
    }
    return true;
}

bool IoUringStore::submit_batch(const IoReadReq* reqs, size_t count, std::string& err) {
    return read_batch(reqs, count, err);
}

bool IoUringStore::wait_batch(std::string&) {
    return true;
}

// Windows refuses reads for a moment when it runs short of memory for them.
static bool is_transient_read_error(DWORD gle) {
    return gle == ERROR_NO_SYSTEM_RESOURCES || gle == ERROR_NOT_ENOUGH_MEMORY || gle == ERROR_WORKING_SET_QUOTA ||
           gle == ERROR_NOT_ENOUGH_QUOTA || gle == ERROR_INVALID_USER_BUFFER;
}

bool IoUringStore::read_batch(const IoReadReq* reqs, size_t count, std::string& err) {
    EXTENSA_ASSERT(iocp_ != nullptr || fallback_to_pread_);
    if (count == 0) return true;
    if (fallback_to_pread_) {
        return read_batch_pread(reqs, count, err);
    }
    if (timeout_ms_ == 0u) {
        fallback_to_pread_ = true;
        ++pread_fallback_events_;
        return read_batch_pread(reqs, count, err);
    }

    HANDLE iocp = static_cast<HANDLE>(iocp_);
    std::vector<OverlappedSlot> slots(queue_depth_);
    std::vector<OVERLAPPED_ENTRY> entries(queue_depth_);

    auto drain_inflight = [&](size_t inflight) {
        if (inflight == 0) return;
        for (void* h : handles_) {
            if (h != nullptr && h != INVALID_HANDLE_VALUE) {
                (void) ::CancelIoEx(static_cast<HANDLE>(h), nullptr);
            }
        }
        size_t drained = 0;
        while (drained < inflight) {
            ULONG removed = 0;
            if (!::GetQueuedCompletionStatusEx(iocp, entries.data(),
                                               static_cast<ULONG>(inflight - drained),
                                               &removed, kDefaultTimeoutMs, FALSE) ||
                removed == 0) {
                break;
            }
            drained += removed;
        }
    };

    size_t offset = 0;
    while (offset < count) {
        const size_t batch = std::min(count - offset, static_cast<size_t>(queue_depth_));
        std::fill(completed_.begin(), completed_.begin() + static_cast<ptrdiff_t>(batch), uint8_t{0});
        size_t submitted = 0;

        for (size_t i = 0; i < batch; ++i) {
            const auto& r = reqs[offset + i];
            EXTENSA_ASSERT(r.file_index < handles_.size());
            EXTENSA_ASSERT(r.dst != nullptr);

            OverlappedSlot& slot = slots[i];
            slot.ov = OVERLAPPED{};
            slot.req_idx = offset + i;

            void* read_buf = nullptr;
            uint64_t read_off = 0;
            uint32_t read_len = 0;

            if (direct_io_) {
                const uint64_t aligned_off = r.file_offset & ~(static_cast<uint64_t>(kBlockAlign) - 1);
                const size_t head_skip = static_cast<size_t>(r.file_offset - aligned_off);
                const uint64_t aligned_end =
                    (r.file_offset + r.nbytes + kBlockAlign - 1) & ~(static_cast<uint64_t>(kBlockAlign) - 1);
                read_len = static_cast<uint32_t>(aligned_end - aligned_off);
                EXTENSA_ASSERT_MSG(read_len <= kMaxBounceBytes, "direct I/O read exceeds bounce slot size");

                uint8_t* bslot = bounce_pool_ + i * kMaxBounceBytes;
                slot.head_skip = head_skip;
                slot.expected_read = read_len;
                slot.bounce_ptr = bslot;
                read_buf = bslot;
                read_off = aligned_off;
            } else {
                slot.head_skip = 0;
                slot.expected_read = r.nbytes;
                slot.bounce_ptr = nullptr;
                read_buf = r.dst;
                read_off = r.file_offset;
                read_len = r.nbytes;
            }

            slot.ov.Offset = static_cast<DWORD>(read_off & 0xFFFFFFFFull);
            slot.ov.OffsetHigh = static_cast<DWORD>(read_off >> 32);

            HANDLE h = static_cast<HANDLE>(handles_[r.file_index]);
            const BOOL ok = ::ReadFile(h, read_buf, static_cast<DWORD>(read_len), nullptr, &slot.ov);
            if (!ok) {
                const DWORD gle = ::GetLastError();
                if (is_transient_read_error(gle)) continue;  // read again below
                if (gle != ERROR_IO_PENDING) {
                    err = "IOCP ReadFile failed: " + compat::win32_error_string(gle);
                    drain_inflight(submitted);
                    return false;
                }
            }
            // Note: without FILE_SKIP_COMPLETION_PORT_ON_SUCCESS, both synchronous TRUE and
            // ERROR_IO_PENDING post a completion packet to the IOCP.
            ++submitted;
        }

        size_t completed = 0;
        bool batch_ok = true;
        while (completed < submitted) {
            ULONG removed = 0;
            const BOOL gq_ok = ::GetQueuedCompletionStatusEx(
                iocp, entries.data(), static_cast<ULONG>(submitted - completed),
                &removed, static_cast<DWORD>(timeout_ms_), FALSE);
            if (!gq_ok) {
                const DWORD gle = ::GetLastError();
                drain_inflight(submitted - completed);
                if (gle == WAIT_TIMEOUT && batch_ok) {
                    fallback_to_pread_ = true;
                    ++pread_fallback_events_;
                    for (size_t i = 0; i < batch; ++i) {
                        if (!completed_[i]) {
                            if (!pread_one(reqs[offset + i], err)) return false;
                        }
                    }
                    return read_batch_pread(reqs + offset + batch, count - (offset + batch), err);
                }
                if (batch_ok) {
                    err = "GetQueuedCompletionStatusEx failed: " + compat::win32_error_string(gle);
                }
                return false;
            }
            for (ULONG e = 0; e < removed; ++e) {
                OVERLAPPED* lpov = entries[e].lpOverlapped;
                ++completed;
                if (lpov == nullptr) {
                    if (batch_ok) {
                        err = "IOCP returned null OVERLAPPED pointer";
                        batch_ok = false;
                    }
                    continue;
                }
                auto* slot = reinterpret_cast<OverlappedSlot*>(lpov);
                const size_t slot_idx = static_cast<size_t>(slot - slots.data());
                const auto& r = reqs[slot->req_idx];
                HANDLE h = static_cast<HANDLE>(handles_[r.file_index]);

                DWORD xfer = 0;
                if (!::GetOverlappedResult(h, lpov, &xfer, FALSE)) {
                    const DWORD gle = ::GetLastError();
                    if (is_transient_read_error(gle)) continue;  // read again below
                    if (batch_ok) {
                        err = "IOCP overlapped read failed: " + compat::win32_error_string(gle);
                        batch_ok = false;
                    }
                    continue;
                }
                if (direct_io_) {
                    if (static_cast<uint64_t>(xfer) < slot->head_skip + r.nbytes) {
                        if (batch_ok) {
                            err = "short direct IOCP read";
                            batch_ok = false;
                        }
                        continue;
                    }
                    std::memcpy(r.dst, slot->bounce_ptr + slot->head_skip, r.nbytes);
                } else if (static_cast<uint32_t>(xfer) != r.nbytes) {
                    if (batch_ok) {
                        err = "short buffered IOCP read";
                        batch_ok = false;
                    }
                    continue;
                }
                if (slot_idx < batch) completed_[slot_idx] = 1u;
            }
        }
        if (!batch_ok) return false;
        // Nothing else is in flight now, so refused reads go one at a time.
        for (size_t i = 0; i < batch; ++i) {
            for (uint32_t attempt = 0; !completed_[i]; ++attempt) {
                if (attempt) ::Sleep(1u << attempt);
                if (pread_one(reqs[offset + i], err)) {
                    completed_[i] = 1u;
                    err.clear();
                } else if (attempt == 8) {
                    return false;
                }
            }
        }
        offset += batch;
    }
    return true;
}

}  // namespace extensa

#else  // !_WIN32 (Linux liburing with timeout + pread fallback)

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <liburing.h>
#include <mutex>
#include <thread>
#include <unistd.h>

namespace extensa {

namespace {

bool io_prefill_v2_enabled() {
    if (const char* env = std::getenv("EXTENSA_PLE_MT_URING"); env && env[0] == '0' && env[1] == '\0') {
        return false;
    }
    return true;
}

uint32_t desired_io_workers() {
    if (const char* env = std::getenv("EXTENSA_IOURING_WORKERS"); env && env[0] != '\0') {
        const int v = std::atoi(env);
        if (v <= 1) return 1u;
        return static_cast<uint32_t>(std::min(v, 16));
    }
    const unsigned hw = std::thread::hardware_concurrency();
    if (hw <= 2u) return 1u;
    return std::clamp<uint32_t>(hw / 2u, 2u, 8u);
}

}  // namespace

struct IoUringStore::MtPool {
    struct alignas(64) Worker {
        std::thread th;
        std::atomic<uint32_t> wake_gen{0u};
        std::atomic<uint32_t> stop{0u};
        bool ok{true};
        bool timed_out{false};
        std::string err;
    };

    const IoUringStore* owner{nullptr};
    std::vector<int> fds;
    uint32_t qd{64u};
    bool direct_io{false};
    uint32_t num_workers{0u};

    // Active batch parameters (immutable during a generation while active workers run)
    const IoReadReq* reqs{nullptr};
    size_t count{0u};
    uint32_t active_workers{0u};
    uint32_t timeout_ms{kDefaultTimeoutMs};

    alignas(64) std::atomic<uint32_t> workers_done{0u};
    std::unique_ptr<Worker[]> workers;
    std::atomic<uint32_t> init_ready{0u};
    std::atomic<bool> init_failed{false};
    std::mutex init_err_mu;
    std::string init_err;

    ~MtPool() { shutdown(); }

    void shutdown() {
        if (!workers) return;
        for (uint32_t i = 0u; i < num_workers; ++i) {
            workers[i].stop.store(1u, std::memory_order_release);
            workers[i].wake_gen.fetch_add(1u, std::memory_order_release);
            workers[i].wake_gen.notify_one();
        }
        for (uint32_t i = 0u; i < num_workers; ++i) {
            if (workers[i].th.joinable()) workers[i].th.join();
        }
        workers.reset();
        num_workers = 0u;
    }

    void worker_main(uint32_t wid) {
        io_uring ring{};
        bool ring_alive = false;
        {
            io_uring_params params{};
#if defined(IORING_SETUP_SINGLE_ISSUER) && defined(IORING_SETUP_DEFER_TASKRUN)
            params.flags = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN;
#elif defined(IORING_SETUP_SINGLE_ISSUER) && defined(IORING_SETUP_COOP_TASKRUN)
            params.flags = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_COOP_TASKRUN;
#endif
            int rc = io_uring_queue_init_params(qd, &ring, &params);
            if (rc < 0) {
                rc = io_uring_queue_init(qd, &ring, 0);
            }
            if (rc < 0) {
                init_failed.store(true, std::memory_order_release);
                {
                    std::lock_guard<std::mutex> lk(init_err_mu);
                    if (init_err.empty()) {
                        init_err = std::string("worker io_uring_queue_init failed: ") + std::strerror(-rc);
                    }
                }
                init_ready.fetch_add(1u, std::memory_order_release);
                return;
            }
            ring_alive = true;
        }

        uint8_t* bounce_pool = nullptr;
        size_t bounce_bytes = 0u;
        bool fixed_buf = false;
        bool fixed_files = false;
        if (direct_io) {
            bounce_bytes = static_cast<size_t>(qd) * kMaxBounceBytes;
            void* p = nullptr;
            if (::posix_memalign(&p, kBlockAlign, bounce_bytes) != 0 || p == nullptr) {
                io_uring_queue_exit(&ring);
                init_failed.store(true, std::memory_order_release);
                {
                    std::lock_guard<std::mutex> lk(init_err_mu);
                    if (init_err.empty()) {
                        init_err = "posix_memalign failed for worker io_uring bounce pool";
                    }
                }
                init_ready.fetch_add(1u, std::memory_order_release);
                return;
            }
            bounce_pool = static_cast<uint8_t*>(p);
            iovec iov{bounce_pool, bounce_bytes};
            if (io_uring_register_buffers(&ring, &iov, 1u) == 0) {
                fixed_buf = true;
            }
        }
        if (!fds.empty() && io_uring_register_files(&ring, fds.data(), static_cast<unsigned>(fds.size())) == 0) {
            fixed_files = true;
        }

        std::vector<Pending> pend(qd);
        std::vector<uint32_t> free_slots(qd);
        std::vector<uint8_t> slot_inflight(qd, 0u);

        init_ready.fetch_add(1u, std::memory_order_release);

        uint32_t seen_gen = 0u;
        auto& w = workers[wid];
        for (;;) {
            w.wake_gen.wait(seen_gen, std::memory_order_acquire);
            if (w.stop.load(std::memory_order_acquire) != 0u) break;
            seen_gen = w.wake_gen.load(std::memory_order_acquire);

            const IoReadReq* cur_reqs = reqs;
            const size_t cur_count = count;
            const uint32_t cur_nw = active_workers;
            const uint32_t cur_timeout_ms = timeout_ms;

            w.ok = true;
            w.timed_out = false;
            w.err.clear();

            const size_t chunk = (cur_count + cur_nw - 1u) / cur_nw;
            const size_t s_idx = static_cast<size_t>(wid) * chunk;
            const size_t e_idx = std::min(cur_count, s_idx + chunk);

            if (s_idx < e_idx) {
                if (!ring_alive) {
                    for (size_t i = s_idx; i < e_idx; ++i) {
                        if (!owner->pread_one(cur_reqs[i], w.err)) {
                            w.ok = false;
                            break;
                        }
                    }
                } else {
                    for (uint32_t i = 0u; i < qd; ++i) free_slots[i] = i;
                    std::fill(slot_inflight.begin(), slot_inflight.end(), uint8_t{0});
                    uint32_t n_free = qd;
                    size_t next_sub = s_idx;
                    size_t completed = 0u;
                    const size_t total = e_idx - s_idx;
                    constexpr uint32_t kMinBatch = 16u;

                    while ((w.ok ? (completed < total) : (n_free < qd)) && !w.timed_out) {
                        while (w.ok && n_free > 0u && next_sub < e_idx) {
                            const size_t req_i = next_sub++;
                            const auto& r = cur_reqs[req_i];
                            if (r.nbytes == 0u) {
                                ++completed;
                                continue;
                            }
                            EXTENSA_ASSERT(r.file_index < fds.size());
                            EXTENSA_ASSERT(r.dst != nullptr);

                            const uint32_t slot = free_slots[--n_free];
                            io_uring_sqe* sqe = io_uring_get_sqe(&ring);
                            if (!sqe) {
                                w.err = "worker io_uring_get_sqe returned null";
                                w.ok = false;
                                free_slots[n_free++] = slot;
                                break;
                            }
                            const int fd_arg = fixed_files ? static_cast<int>(r.file_index) : fds[r.file_index];
                            if (direct_io) {
                                const uint64_t aligned_off =
                                    r.file_offset & ~(static_cast<uint64_t>(kBlockAlign) - 1ull);
                                const size_t head_skip = static_cast<size_t>(r.file_offset - aligned_off);
                                const uint64_t aligned_end =
                                    (r.file_offset + r.nbytes + kBlockAlign - 1ull) &
                                    ~(static_cast<uint64_t>(kBlockAlign) - 1ull);
                                const uint32_t read_len = static_cast<uint32_t>(aligned_end - aligned_off);
                                EXTENSA_ASSERT_MSG(read_len <= kMaxBounceBytes,
                                                   "O_DIRECT read exceeds bounce slot size");

                                uint8_t* bslot = bounce_pool + static_cast<size_t>(slot) * kMaxBounceBytes;
                                pend[slot] = {req_i, head_skip, read_len, bslot};
                                if (fixed_buf) {
                                    io_uring_prep_read_fixed(sqe, fd_arg, bslot, read_len, aligned_off, 0);
                                } else {
                                    io_uring_prep_read(sqe, fd_arg, bslot, read_len, aligned_off);
                                }
                            } else {
                                pend[slot] = {req_i, 0u, r.nbytes, nullptr};
                                io_uring_prep_read(sqe, fd_arg, r.dst, r.nbytes, r.file_offset);
                            }
                            if (fixed_files) sqe->flags |= IOSQE_FIXED_FILE;
                            io_uring_sqe_set_data64(sqe, static_cast<uint64_t>(slot));
                            slot_inflight[slot] = 1u;
                        }
                        const uint32_t inflight = qd - n_free;
                        if (inflight == 0u) break;

                        const uint32_t want =
                            (!w.ok || next_sub == e_idx) ? inflight : std::min<uint32_t>(kMinBatch, inflight);
                        __kernel_timespec ts{};
                        ts.tv_sec = static_cast<long long>(cur_timeout_ms / 1000u);
                        ts.tv_nsec = static_cast<long long>((cur_timeout_ms % 1000u) * 1000000ull);
                        io_uring_cqe* cqe_ptr = nullptr;
                        int rc = io_uring_submit_and_wait_timeout(&ring, &cqe_ptr, want, &ts, nullptr);
                        if (rc == -EINTR) {
                            const auto deadline =
                                std::chrono::steady_clock::now() + std::chrono::milliseconds(cur_timeout_ms);
                            while (rc == -EINTR) {
                                const auto now = std::chrono::steady_clock::now();
                                if (now >= deadline) {
                                    rc = -ETIME;
                                    break;
                                }
                                const auto rem_ns =
                                    std::chrono::duration_cast<std::chrono::nanoseconds>(deadline - now).count();
                                ts.tv_sec = static_cast<long long>(rem_ns / 1000000000ll);
                                ts.tv_nsec = static_cast<long long>(rem_ns % 1000000000ll);
                                rc = io_uring_submit_and_wait_timeout(&ring, &cqe_ptr, 1u, &ts, nullptr);
                            }
                        }

                        unsigned head = 0u;
                        unsigned drained = 0u;
                        io_uring_cqe* cqe = nullptr;
                        io_uring_for_each_cqe(&ring, head, cqe) {
                            const uint64_t slot_idx = io_uring_cqe_get_data64(cqe);
                            const int32_t res = cqe->res;
                            ++drained;
                            if (slot_idx >= qd) {
                                if (w.ok) {
                                    w.err = "worker io_uring returned out-of-range CQE slot index";
                                    w.ok = false;
                                }
                                continue;
                            }
                            const auto& p = pend[slot_idx];
                            const auto& r = cur_reqs[p.req_idx];
                            if (res < 0) {
                                if (w.ok) {
                                    w.err = std::string("worker io_uring read failed: ") + std::strerror(-res);
                                    w.ok = false;
                                }
                            } else if (direct_io) {
                                if (static_cast<uint64_t>(res) < p.head_skip + r.nbytes) {
                                    if (w.ok) {
                                        w.err = "short O_DIRECT worker io_uring read";
                                        w.ok = false;
                                    }
                                } else if (w.ok) {
                                    std::memcpy(r.dst, p.bounce_ptr + p.head_skip, r.nbytes);
                                }
                            } else if (static_cast<uint32_t>(res) != r.nbytes) {
                                if (w.ok) {
                                    w.err = "short buffered worker io_uring read";
                                    w.ok = false;
                                }
                            }
                            slot_inflight[slot_idx] = 0u;
                            free_slots[n_free++] = static_cast<uint32_t>(slot_idx);
                            ++completed;
                        }
                        if (drained > 0u) {
                            io_uring_cq_advance(&ring, drained);
                        }

                        if (rc == -ETIME && (drained == 0u || !w.ok || next_sub == e_idx) && completed < total) {
                            // Genuine stall: exit ring to cancel in-flight SQEs, then finish remaining reqs via pread.
                            io_uring_queue_exit(&ring);
                            ring_alive = false;
                            w.timed_out = true;
                            for (uint32_t s = 0u; s < qd && w.ok; ++s) {
                                if (slot_inflight[s]) {
                                    if (!owner->pread_one(cur_reqs[pend[s].req_idx], w.err)) {
                                        w.ok = false;
                                        break;
                                    }
                                }
                            }
                            for (size_t i = next_sub; i < e_idx && w.ok; ++i) {
                                if (!owner->pread_one(cur_reqs[i], w.err)) {
                                    w.ok = false;
                                    break;
                                }
                            }
                            break;
                        }
                        if (rc < 0 && rc != -ETIME) {
                            if (w.ok) {
                                w.err = std::string("worker io_uring_submit_and_wait_timeout failed: ") +
                                        std::strerror(-rc);
                                w.ok = false;
                            }
                            break;
                        }
                    }

                    // If an error occurred with SQEs still inflight, exit ring so bounce_pool stays safe.
                    if (!w.ok && ring_alive && n_free < qd) {
                        io_uring_queue_exit(&ring);
                        ring_alive = false;
                    }
                }
            }

            if (workers_done.fetch_add(1u, std::memory_order_release) + 1u == cur_nw) {
                workers_done.notify_one();
            }
        }

        if (ring_alive) {
            io_uring_queue_exit(&ring);
        }
        if (bounce_pool != nullptr) {
            std::free(bounce_pool);
        }
    }
};

IoUringStore::IoUringStore() = default;

IoUringStore::~IoUringStore() {
    close();
}

void IoUringStore::close() {
    if (active_mt_) {
        std::string ignored;
        (void) wait_batch_mt(ignored);
    }
    mt_pool_.reset();
    if (active_count_ != 0) cancel_and_drain(active_count_, 0);
    if (ring_ != nullptr) {
        io_uring_queue_exit(ring_);
        delete ring_;
        ring_ = nullptr;
    }
    fixed_buf_ = false;
    fixed_files_ = false;
    active_mt_ = false;
    for (int fd : fds_) {
        if (fd >= 0) ::close(fd);
    }
    fds_.clear();
    pending_.clear();
    completed_.clear();
    if (bounce_pool_ != nullptr) {
        std::free(bounce_pool_);
        bounce_pool_ = nullptr;
    }
    bounce_pool_bytes_ = 0;
    queue_depth_ = 0;
    timeout_ms_ = kDefaultTimeoutMs;
    direct_io_ = false;
    fallback_to_pread_ = false;
    pread_fallback_events_ = 0;
}

bool IoUringStore::init(const std::vector<std::string>& paths, uint32_t queue_depth, bool use_direct_io,
                        std::string& err) {
    close();
    if (paths.empty()) {
        err = "IoUringStore::init called with empty path list";
        return false;
    }
    if (queue_depth < 16) queue_depth = 16;
    // Allow full V<=16 decode PLE batches (up to 256 misses) to stay single-shot async without mid-batch sync.
    if (queue_depth >= 128u && queue_depth < 256u) queue_depth = 256u;

    timeout_ms_ = kDefaultTimeoutMs;
    if (const char* env_to = std::getenv("EXTENSA_IOURING_TIMEOUT_MS"); env_to && env_to[0] != '\0') {
        char* end = nullptr;
        const unsigned long v = std::strtoul(env_to, &end, 10);
        if (end != env_to && *end == '\0') {
            timeout_ms_ = static_cast<uint32_t>(std::min<unsigned long>(v, 600000ul));
        }
    }

    int flags = O_RDONLY | O_CLOEXEC | (use_direct_io ? O_DIRECT : 0);
    fds_.reserve(paths.size());
    bool actual_direct = use_direct_io;
    for (const auto& p : paths) {
        int fd = ::open(p.c_str(), flags);
        if (fd < 0 && use_direct_io && (errno == EINVAL || errno == EPERM)) {
            // Filesystem (e.g. tmpfs) rejected O_DIRECT; fall back cleanly to buffered io_uring.
            actual_direct = false;
            flags = O_RDONLY | O_CLOEXEC;
            fd = ::open(p.c_str(), flags);
        }
        if (fd < 0) {
            err = "IoUringStore open(" + p + ") failed: " + std::strerror(errno);
            close();
            return false;
        }
        fds_.push_back(fd);
    }

    ring_ = new io_uring{};
    int rc = -1;
    {
        io_uring_params params{};
#if defined(IORING_SETUP_COOP_TASKRUN) && defined(IORING_SETUP_TASKRUN_FLAG)
        params.flags = IORING_SETUP_COOP_TASKRUN | IORING_SETUP_TASKRUN_FLAG;
#elif defined(IORING_SETUP_COOP_TASKRUN)
        params.flags = IORING_SETUP_COOP_TASKRUN;
#endif
        if (params.flags != 0u) {
            rc = io_uring_queue_init_params(queue_depth, ring_, &params);
        }
        if (rc < 0) {
            rc = io_uring_queue_init(queue_depth, ring_, 0);
        }
    }
    if (rc < 0) {
        delete ring_;
        ring_ = nullptr;
        err = std::string("io_uring_queue_init failed: ") + std::strerror(-rc);
        close();
        return false;
    }
    queue_depth_ = queue_depth;
    direct_io_ = actual_direct;
    pending_.resize(queue_depth_);
    completed_.assign(queue_depth_, 0u);

    if (direct_io_) {
        bounce_pool_bytes_ = static_cast<size_t>(queue_depth_) * kMaxBounceBytes;
        void* p = nullptr;
        if (::posix_memalign(&p, kBlockAlign, bounce_pool_bytes_) != 0 || p == nullptr) {
            err = "posix_memalign failed for IoUringStore O_DIRECT bounce pool";
            close();
            return false;
        }
        bounce_pool_ = static_cast<uint8_t*>(p);
        iovec iov{bounce_pool_, bounce_pool_bytes_};
        if (io_uring_register_buffers(ring_, &iov, 1u) == 0) {
            fixed_buf_ = true;
        }
    }
    if (!fds_.empty() && io_uring_register_files(ring_, fds_.data(), static_cast<unsigned>(fds_.size())) == 0) {
        fixed_files_ = true;
    }
    // Size bounded io-wq workers for IOSQE_ASYNC direct decode batches (~64-112 concurrent 4 KiB reads):
    // btrfs/dm-crypt workers spend most of their time blocked on extent/NVMe I/O wait, so scaling up to
    // logical core count (clamped [8, 24]) doubles NVMe queue fill without starving AVX-VNNI MoE threads.
    {
        uint32_t nw = std::clamp<uint32_t>(std::max<uint32_t>(1u, std::thread::hardware_concurrency()), 8u, 24u);
        if (const char* env = std::getenv("EXTENSA_IOURING_WORKERS"); env && env[0] != '\0') {
            const int v = std::atoi(env);
            if (v >= 1) nw = static_cast<uint32_t>(std::clamp(v, 1, 32));
        }
        unsigned iowq_vals[2] = {nw, 0u};
        (void) io_uring_register_iowq_max_workers(ring_, iowq_vals);
    }

    // Pre-initialize multi-ring worker pool at load time (when queue_depth >= 128, i.e. real PLE store)
    // so zero io_uring_queue_init / register_buffers mmap_lock syscalls ever collide with Layer 0 cuBLASLt init!
    if (queue_depth_ >= 128u && timeout_ms_ > 0u && io_prefill_v2_enabled() && desired_io_workers() > 1u) {
        std::string mt_err;
        (void) ensure_mt_pool(mt_err);
    }
    return true;
}

bool IoUringStore::pread_one(const IoReadReq& r, std::string& err) const {
    EXTENSA_ASSERT(r.file_index < fds_.size());
    EXTENSA_ASSERT(r.dst != nullptr);
    if (r.nbytes == 0) return true;

    const int fd = fds_[r.file_index];
    if (direct_io_) {
        const uint64_t aligned_off = r.file_offset & ~(static_cast<uint64_t>(kBlockAlign) - 1);
        const size_t head_skip = static_cast<size_t>(r.file_offset - aligned_off);
        const uint64_t aligned_end =
            (r.file_offset + r.nbytes + kBlockAlign - 1) & ~(static_cast<uint64_t>(kBlockAlign) - 1);
        const size_t read_len = static_cast<size_t>(aligned_end - aligned_off);
        EXTENSA_ASSERT_MSG(read_len <= kMaxBounceBytes, "O_DIRECT pread fallback exceeds bounce slot size");

        alignas(kBlockAlign) uint8_t aligned_buf[kMaxBounceBytes];
        size_t got = 0;
        const size_t need = head_skip + r.nbytes;
        while (got < need) {
            const ssize_t n =
                ::pread(fd, aligned_buf + got, read_len - got, static_cast<off_t>(aligned_off + got));
            if (n < 0) {
                if (errno == EINTR) continue;
                err = std::string("O_DIRECT pread fallback failed: ") + std::strerror(errno);
                return false;
            }
            if (n == 0) break;
            got += static_cast<size_t>(n);
        }
        if (got < need) {
            err = "short O_DIRECT pread fallback read";
            return false;
        }
        std::memcpy(r.dst, aligned_buf + head_skip, r.nbytes);
        return true;
    }

    auto* dst_bytes = static_cast<uint8_t*>(r.dst);
    size_t got = 0;
    while (got < r.nbytes) {
        const ssize_t n =
            ::pread(fd, dst_bytes + got, r.nbytes - got, static_cast<off_t>(r.file_offset + got));
        if (n < 0) {
            if (errno == EINTR) continue;
            err = std::string("pread fallback failed: ") + std::strerror(errno);
            return false;
        }
        if (n == 0) {
            err = "short buffered pread fallback read";
            return false;
        }
        got += static_cast<size_t>(n);
    }
    return true;
}

bool IoUringStore::read_batch_pread(const IoReadReq* reqs, size_t count, std::string& err) const {
    for (size_t i = 0; i < count; ++i) {
        if (!pread_one(reqs[i], err)) return false;
    }
    return true;
}

bool IoUringStore::ensure_mt_pool(std::string& err) {
    if (mt_pool_) return true;
    const uint32_t nw = desired_io_workers();
    if (nw <= 1u) return false;

    auto pool = std::make_unique<MtPool>();
    pool->owner = this;
    pool->fds = fds_;
    pool->qd = std::clamp<uint32_t>(queue_depth_, 32u, 64u);
    pool->direct_io = direct_io_;
    pool->num_workers = nw;
    pool->workers = std::make_unique<MtPool::Worker[]>(nw);

    for (uint32_t i = 0u; i < nw; ++i) {
        pool->workers[i].th = std::thread([p = pool.get(), i]() { p->worker_main(i); });
    }
    while (pool->init_ready.load(std::memory_order_acquire) < nw) {
        std::this_thread::yield();
    }
    if (pool->init_failed.load(std::memory_order_acquire)) {
        err = pool->init_err;
        pool->shutdown();
        return false;
    }
    mt_pool_ = std::move(pool);
    return true;
}

bool IoUringStore::submit_batch_mt(const IoReadReq* reqs, size_t count, std::string& err) {
    std::string init_err;
    if (!ensure_mt_pool(init_err)) {
        return false;
    }
    MtPool& pool = *mt_pool_;
    const uint32_t nw = pool.num_workers;
    pool.reqs = reqs;
    pool.count = count;
    pool.active_workers = nw;
    pool.timeout_ms = timeout_ms_;
    pool.workers_done.store(0u, std::memory_order_relaxed);
    for (uint32_t i = 0u; i < nw; ++i) {
        pool.workers[i].wake_gen.fetch_add(1u, std::memory_order_release);
        pool.workers[i].wake_gen.notify_one();
    }
    active_mt_ = true;
    (void) err;
    return true;
}

bool IoUringStore::wait_batch_mt(std::string& err) {
    if (!active_mt_) return true;
    active_mt_ = false;
    MtPool& pool = *mt_pool_;
    const uint32_t nw = pool.active_workers;
    for (;;) {
        const uint32_t done = pool.workers_done.load(std::memory_order_acquire);
        if (done >= nw) break;
        pool.workers_done.wait(done, std::memory_order_acquire);
    }

    bool any_timeout = false;
    bool all_ok = true;
    for (uint32_t i = 0u; i < nw; ++i) {
        const auto& w = pool.workers[i];
        if (w.timed_out) any_timeout = true;
        if (!w.ok && all_ok) {
            all_ok = false;
            err = w.err;
        }
    }
    if (any_timeout) {
        mt_pool_.reset();
        if (ring_ != nullptr) {
            io_uring_queue_exit(ring_);
            delete ring_;
            ring_ = nullptr;
        }
        fixed_buf_ = false;
        fixed_files_ = false;
        fallback_to_pread_ = true;
        ++pread_fallback_events_;
        std::fprintf(stderr,
                     "[extensa] multi-ring io_uring wait timed out after %u ms; falling back to pread()\n",
                     timeout_ms_);
    }
    return all_ok;
}

void IoUringStore::fallback_to_sync() {
    io_uring_queue_exit(ring_);
    delete ring_;
    ring_ = nullptr;
    fixed_buf_ = false;
    fixed_files_ = false;
    fallback_to_pread_ = true;
    ++pread_fallback_events_;
}

// Closing a ring alone is not a buffer lifetime fence. Request cancellation,
// then consume both the original reads (including races) and the cancel CQEs.
// This ring has a single issuer and never uses SQPOLL.
void IoUringStore::cancel_and_drain(size_t submitted, size_t done) {
    size_t remaining = submitted - done;
    if (remaining && io_uring_sq_ready(ring_) == 0) {
        for (size_t i = 0; i < submitted; ++i) {
            if (completed_[i]) continue;
            io_uring_sqe* sqe = io_uring_get_sqe(ring_);
            EXTENSA_ASSERT(sqe != nullptr);
            io_uring_prep_cancel64(sqe, i, 0);
            // Outside the read slot range. UINT64_MAX is reserved by liburing.
            io_uring_sqe_set_data64(sqe, queue_depth_);
        }
        while (io_uring_sq_ready(ring_)) {
            const int rc = io_uring_submit(ring_);
            if (rc == -EINTR) continue;
            if (rc <= 0) break;
            remaining += static_cast<size_t>(rc);
        }
    }
    while (remaining) {
        io_uring_cqe* cqe = nullptr;
        const int rc = io_uring_wait_cqe(ring_, &cqe);
        if (rc == -EINTR) continue;
        EXTENSA_ASSERT_MSG(rc == 0, "cannot release buffers without draining io_uring");
        io_uring_cqe_seen(ring_, cqe);
        --remaining;
    }
    active_reqs_ = nullptr;
    active_count_ = 0;
}

bool IoUringStore::read_batch(const IoReadReq* reqs, size_t count, std::string& err) {
    return submit_batch(reqs, count, err) && wait_batch(err);
}

bool IoUringStore::submit_batch(const IoReadReq* reqs, size_t count, std::string& err) {
    EXTENSA_ASSERT(ring_ != nullptr || fallback_to_pread_);
    if (active_count_ || active_mt_) {
        err = "IoUringStore already has an outstanding batch";
        return false;
    }
    if (count == 0) return true;
    if (!fallback_to_pread_ && timeout_ms_ == 0) fallback_to_sync();
    if (fallback_to_pread_) return read_batch_pread(reqs, count, err);
    if (count >= 512u && io_prefill_v2_enabled() && desired_io_workers() > 1u) {
        std::string mt_err;
        if (ensure_mt_pool(mt_err)) return submit_batch_mt(reqs, count, err);
    }

    const bool use_async_iowq = direct_io_ && (count <= queue_depth_);

    size_t offset = 0;
    while (offset < count) {
        if (fallback_to_pread_) return read_batch_pread(reqs + offset, count - offset, err);
        const size_t batch = std::min(count - offset, static_cast<size_t>(queue_depth_));
        std::memset(completed_.data(), 0, batch);
        for (size_t i = 0; i < batch; ++i) {
            const auto& r = reqs[offset + i];
            EXTENSA_ASSERT(r.file_index < fds_.size());
            EXTENSA_ASSERT(r.dst != nullptr);
            io_uring_sqe* sqe = io_uring_get_sqe(ring_);
            if (!sqe) {
                err = "io_uring_get_sqe returned null";
                fallback_to_sync();
                return false;
            }
            const int fd_arg = fixed_files_ ? static_cast<int>(r.file_index) : fds_[r.file_index];
            if (direct_io_) {
                const uint64_t aligned_off = r.file_offset & ~(static_cast<uint64_t>(kBlockAlign) - 1);
                const size_t head_skip = static_cast<size_t>(r.file_offset - aligned_off);
                const size_t span = (head_skip + r.nbytes + kBlockAlign - 1) & ~(kBlockAlign - 1);
                EXTENSA_ASSERT_MSG(span <= kMaxBounceBytes, "O_DIRECT read exceeds bounce slot size");
                const auto read_len = static_cast<uint32_t>(span);
                uint8_t* slot = bounce_pool_ + i * kMaxBounceBytes;
                pending_[i] = {i, head_skip, read_len, slot};
                if (fixed_buf_) {
                    io_uring_prep_read_fixed(sqe, fd_arg, slot, read_len, aligned_off, 0);
                } else {
                    io_uring_prep_read(sqe, fd_arg, slot, read_len, aligned_off);
                }
            } else {
                io_uring_prep_read(sqe, fd_arg, r.dst, r.nbytes, r.file_offset);
            }
            if (fixed_files_) sqe->flags |= IOSQE_FIXED_FILE;
            if (use_async_iowq) sqe->flags |= IOSQE_ASYNC;
            io_uring_sqe_set_data64(sqe, i);
        }

        size_t submitted = 0;
        while (submitted < batch) {
            const int sub = io_uring_submit(ring_);
            if (sub == -EINTR) continue;
            if (sub <= 0) {
                cancel_and_drain(submitted, 0);
                fallback_to_sync();
                err = sub == 0 ? "io_uring_submit returned 0 with pending SQEs"
                               : std::string("io_uring_submit failed: ") + std::strerror(-sub);
                return false;
            }
            submitted += static_cast<size_t>(sub);
        }
        active_reqs_ = reqs + offset;
        active_count_ = batch;
        if (count <= queue_depth_) return true;
        if (!wait_batch(err)) return false;
        offset += batch;
    }
    return true;
}

bool IoUringStore::wait_batch(std::string& err) {
    if (active_mt_) return wait_batch_mt(err);
    if (!active_count_) return true;
    const auto* reqs = active_reqs_;
    const size_t batch = active_count_;
    active_reqs_ = nullptr;
    active_count_ = 0;
    bool batch_ok = true;
    std::string batch_err;
    size_t done = 0;

    auto drain_ready = [&]() -> unsigned {
        unsigned head = 0u;
        unsigned drained = 0u;
        unsigned completed_batch = 0u;
        io_uring_cqe* cqe = nullptr;
        io_uring_for_each_cqe(ring_, head, cqe) {
            const uint64_t slot_idx = io_uring_cqe_get_data64(cqe);
            const int32_t res = cqe->res;
            ++drained;
#ifdef LIBURING_UDATA_TIMEOUT
            if (slot_idx == LIBURING_UDATA_TIMEOUT) {
                continue;
            }
#endif
            ++completed_batch;
            if (slot_idx < batch) completed_[slot_idx] = 1u;
            if (res < 0) {
                if (batch_ok) {
                    batch_ok = false;
                    batch_err = std::string("io_uring read failed: ") + std::strerror(-res);
                }
                continue;
            }
            if (slot_idx >= batch) {
                if (batch_ok) {
                    batch_ok = false;
                    batch_err = "io_uring returned out-of-range CQE slot index";
                }
                continue;
            }
            const auto& p = pending_[slot_idx];
            const auto& r = reqs[slot_idx];
            if (direct_io_) {
                if (static_cast<uint64_t>(res) < p.head_skip + r.nbytes) {
                    if (batch_ok) {
                        batch_ok = false;
                        batch_err = "short O_DIRECT io_uring read";
                    }
                    continue;
                }
                if (batch_ok) {
                    std::memcpy(r.dst, p.bounce_ptr + p.head_skip, r.nbytes);
                }
            } else if (static_cast<uint32_t>(res) != r.nbytes) {
                if (batch_ok) {
                    batch_ok = false;
                    batch_err = "short buffered io_uring read";
                }
                continue;
            }
        }
        if (drained > 0u) {
            io_uring_cq_advance(ring_, drained);
            done += completed_batch;
        }
        return completed_batch;
    };

    while (done < batch) {
        if (drain_ready() > 0u && done >= batch) break;
        const unsigned want = static_cast<unsigned>(batch - done);
        __kernel_timespec ts{};
        ts.tv_sec = static_cast<long long>(timeout_ms_ / 1000u);
        ts.tv_nsec = static_cast<long long>((timeout_ms_ % 1000u) * 1000000ull);
        io_uring_cqe* cqe_ptr = nullptr;
        int rc = io_uring_wait_cqes(ring_, &cqe_ptr, want, &ts, nullptr);
        if (rc == -EINTR) {
            const auto deadline =
                std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms_);
            while (rc == -EINTR) {
                if (drain_ready() > 0u && done >= batch) {
                    rc = 0;
                    break;
                }
                const auto now = std::chrono::steady_clock::now();
                if (now >= deadline) {
                    rc = -ETIME;
                    break;
                }
                const auto rem_ns =
                    std::chrono::duration_cast<std::chrono::nanoseconds>(deadline - now).count();
                ts.tv_sec = static_cast<long long>(rem_ns / 1000000000ll);
                ts.tv_nsec = static_cast<long long>(rem_ns % 1000000000ll);
                rc = io_uring_wait_cqes(ring_, &cqe_ptr, static_cast<unsigned>(batch - done), &ts, nullptr);
            }
        }
        drain_ready();
        if (done >= batch) break;

        if (rc == -ETIME) {
            cancel_and_drain(batch, done);
            fallback_to_sync();
            if (!batch_ok) {
                err = batch_err;
                return false;
            }
            std::fprintf(stderr,
                         "[extensa] io_uring wait timed out after %u ms (%zu/%zu CQEs done); "
                         "falling back to pread()\n",
                         timeout_ms_, done, batch);
            for (size_t i = 0; i < batch; ++i) {
                if (!completed_[i]) {
                    if (!pread_one(reqs[i], err)) return false;
                }
            }
            return true;
        }

        if (rc < 0) {
            cancel_and_drain(batch, done);
            fallback_to_sync();
            err = batch_ok ? (std::string("io_uring_wait_cqes failed: ") + std::strerror(-rc)) : batch_err;
            return false;
        }
    }
    if (!batch_ok) {
        err = batch_err;
        return false;
    }
    return true;
}

}  // namespace extensa

#endif  // _WIN32
