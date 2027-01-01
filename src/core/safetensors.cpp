#include "extensa/core/safetensors.hpp"

#include "extensa/core/assert.hpp"
#include "extensa/core/json.hpp"
#include "extensa/core/win_compat.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <functional>
#include <thread>
#ifdef _WIN32
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace extensa {

namespace fs = std::filesystem;

constexpr uint64_t kMaxSafeTensorsHeaderBytes = 100ull * 1024ull * 1024ull;  // 100 MiB header cap

#ifdef _WIN32
namespace {
bool win32_pread_exact(HANDLE h, void* dst, uint64_t nbytes, uint64_t offset, std::string& err) {
    uint8_t* out = static_cast<uint8_t*>(dst);
    uint64_t done = 0;
    while (done < nbytes) {
        const uint64_t rem = nbytes - done;
        const DWORD chunk = static_cast<DWORD>(std::min<uint64_t>(rem, 1ull << 30));
        const uint64_t cur_off = offset + done;
        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(cur_off & 0xFFFFFFFFull);
        ov.OffsetHigh = static_cast<DWORD>(cur_off >> 32);
        DWORD got = 0;
        if (!::ReadFile(h, out + done, chunk, &got, &ov) || got == 0) {
            err = compat::win32_error_string(::GetLastError());
            return false;
        }
        done += static_cast<uint64_t>(got);
    }
    return true;
}
}  // namespace
#endif

const char* dtype_name(DType dt) {
    switch (dt) {
        case DType::BF16: return "BF16";
        case DType::F16: return "F16";
        case DType::F32: return "F32";
        case DType::F8_E8M0: return "F8_E8M0";
        case DType::F8_E5M2: return "F8_E5M2";
        case DType::F8_E4M3: return "F8_E4M3";
        case DType::U8: return "U8";
        case DType::I8: return "I8";
        case DType::I32: return "I32";
        case DType::I64: return "I64";
        default: return "UNKNOWN";
    }
}

size_t dtype_bytes(DType dt) {
    switch (dt) {
        case DType::BF16:
        case DType::F16: return 2;
        case DType::F32:
        case DType::I32: return 4;
        case DType::I64: return 8;
        case DType::F8_E8M0:
        case DType::F8_E5M2:
        case DType::F8_E4M3:
        case DType::U8:
        case DType::I8: return 1;
        default: return 0;
    }
}

DType parse_dtype(std::string_view s) {
    if (s == "BF16") return DType::BF16;
    if (s == "F16") return DType::F16;
    if (s == "F32") return DType::F32;
    if (s == "F8_E8M0") return DType::F8_E8M0;
    if (s == "F8_E5M2") return DType::F8_E5M2;
    if (s == "F8_E4M3") return DType::F8_E4M3;
    if (s == "U8") return DType::U8;
    if (s == "I8") return DType::I8;
    if (s == "I32") return DType::I32;
    if (s == "I64") return DType::I64;
    return DType::UNKNOWN;
}

struct SafeTensorsArchive::DirectIoPool {
    static constexpr uint32_t kMaxThreads = 6u;
    static constexpr uint64_t kAlign = 4096ull;
    static constexpr uint64_t kChunk = 1ull << 20;  // 1 MiB (optimal NVMe + dm-crypt throughput)

    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::vector<std::thread> workers;
    std::array<uint8_t*, kMaxThreads> bufs{};
    bool stop{false};
    uint64_t gen{0};
    uint32_t active_workers{0};
    uint32_t remaining{0};
    std::function<void(uint32_t, uint8_t*)> cur_fn;

    DirectIoPool() {
        for (uint32_t i = 0u; i < kMaxThreads; ++i) {
            bufs[i] = static_cast<uint8_t*>(compat::aligned_alloc_bytes(kAlign, kChunk));
            if (bufs[i]) std::memset(bufs[i], 0, kChunk);
        }
        workers.reserve(kMaxThreads - 1u);
        for (uint32_t tid = 1u; tid < kMaxThreads; ++tid) {
            workers.emplace_back([this, tid]() { worker_loop(tid); });
        }
    }

    ~DirectIoPool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
            ++gen;
        }
        cv_work.notify_all();
        for (auto& w : workers) {
            if (w.joinable()) w.join();
        }
        for (auto*& b : bufs) {
            if (b) {
                compat::aligned_free_bytes(b);
                b = nullptr;
            }
        }
    }

    void worker_loop(uint32_t tid) {
        uint64_t seen = 0;
        while (true) {
            std::unique_lock<std::mutex> lk(mu);
            cv_work.wait(lk, [&]() { return stop || gen != seen; });
            if (stop) return;
            seen = gen;
            const bool participate = (tid < active_workers);
            auto fn = participate ? cur_fn : std::function<void(uint32_t, uint8_t*)>{};
            lk.unlock();
            if (participate && fn) {
                fn(tid, bufs[tid]);
                lk.lock();
                if (--remaining == 0u) cv_done.notify_one();
                lk.unlock();
            }
        }
    }

    void run(uint32_t nt, const std::function<void(uint32_t, uint8_t*)>& fn) {
        const uint32_t clamped = std::clamp<uint32_t>(nt, 1u, kMaxThreads);
        if (clamped == 1u) {
            fn(0u, bufs[0]);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            cur_fn = fn;
            active_workers = clamped;
            remaining = clamped - 1u;
            ++gen;
        }
        cv_work.notify_all();
        fn(0u, bufs[0]);
        {
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [&]() { return remaining == 0u; });
            cur_fn = nullptr;
        }
    }
};

SafeTensorsArchive::SafeTensorsArchive() = default;

SafeTensorsArchive::~SafeTensorsArchive() {
    close();
}

void SafeTensorsArchive::close() {
    std::lock_guard<std::mutex> lk(io_mu_);
    io_pool_.reset();
    for (auto& s : shards_) {
#ifdef _WIN32
        if (s.mapped != nullptr) {
            ::UnmapViewOfFile(s.mapped);
            s.mapped = nullptr;
        }
        if (s.mapping_handle != nullptr) {
            ::CloseHandle(static_cast<HANDLE>(s.mapping_handle));
            s.mapping_handle = nullptr;
        }
        if (s.file_handle != nullptr && s.file_handle != INVALID_HANDLE_VALUE) {
            ::CloseHandle(static_cast<HANDLE>(s.file_handle));
            s.file_handle = nullptr;
        }
#else
        if (s.mapped != nullptr) {
            ::munmap(const_cast<uint8_t*>(s.mapped), s.file_size);
            s.mapped = nullptr;
        }
        if (s.direct_fd >= 0) {
            ::close(s.direct_fd);
            s.direct_fd = -1;
        }
        s.direct_failed = false;
        if (s.fd >= 0) {
            ::close(s.fd);
            s.fd = -1;
        }
#endif
    }
    shards_.clear();
    index_.clear();
    tensors_.clear();
    total_tensor_bytes_ = 0;
}

bool SafeTensorsArchive::open(const std::string& model_dir, std::string& err) {
    close();
    std::vector<std::string> files;
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(model_dir, ec)) {
        if (!entry.is_regular_file()) continue;
        const std::string fname = entry.path().filename().string();
        if (fname.ends_with(".safetensors")) {
            files.push_back(entry.path().string());
        }
    }
    if (ec) {
        err = "failed to list model directory " + model_dir + ": " + ec.message();
        return false;
    }
    if (files.empty()) {
        err = "no .safetensors files found in " + model_dir;
        return false;
    }
    std::sort(files.begin(), files.end());

    // First pass: parse all headers and collect TensorInfo without storing dangling string_views.
    for (uint32_t si = 0; si < files.size(); ++si) {
        uint64_t file_sz = 0;
        uint64_t hdr_len = 0;
        std::string hdr_str;
#ifdef _WIN32
        HANDLE h = ::CreateFileA(files[si].c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                 OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            err = "CreateFileA(" + files[si] + ") failed: " + compat::win32_error_string(::GetLastError());
            close();
            return false;
        }
        LARGE_INTEGER li{};
        if (!::GetFileSizeEx(h, &li) || li.QuadPart < 0) {
            err = "GetFileSizeEx(" + files[si] + ") failed: " + compat::win32_error_string(::GetLastError());
            ::CloseHandle(h);
            close();
            return false;
        }
        file_sz = static_cast<uint64_t>(li.QuadPart);
        std::string rerr;
        if (!win32_pread_exact(h, &hdr_len, sizeof(hdr_len), 0, rerr)) {
            err = "failed to read safetensors header length in " + files[si] + ": " + rerr;
            ::CloseHandle(h);
            close();
            return false;
        }
        if (file_sz < 8 || hdr_len == 0 || hdr_len > kMaxSafeTensorsHeaderBytes || hdr_len > file_sz - 8ull) {
            err = "corrupt or oversized safetensors header length in " + files[si];
            ::CloseHandle(h);
            close();
            return false;
        }
        hdr_str.resize(hdr_len, '\0');
        if (!win32_pread_exact(h, hdr_str.data(), hdr_len, 8, rerr)) {
            err = "short read on safetensors header in " + files[si] + ": " + rerr;
            ::CloseHandle(h);
            close();
            return false;
        }
#else
        const int fd = ::open(files[si].c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            err = "open(" + files[si] + ") failed: " + std::strerror(errno);
            close();
            return false;
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0) {
            err = "fstat(" + files[si] + ") failed: " + std::strerror(errno);
            ::close(fd);
            close();
            return false;
        }
        file_sz = static_cast<uint64_t>(st.st_size);
        {
            uint8_t* hp = reinterpret_cast<uint8_t*>(&hdr_len);
            size_t got_len = 0;
            while (got_len < sizeof(hdr_len)) {
                const ssize_t n = ::pread(fd, hp + got_len, sizeof(hdr_len) - got_len, static_cast<off_t>(got_len));
                if (n < 0) {
                    if (errno == EINTR) continue;
                    err = "failed to read safetensors header length in " + files[si];
                    ::close(fd);
                    close();
                    return false;
                }
                if (n == 0) {
                    err = "short read on safetensors header length in " + files[si];
                    ::close(fd);
                    close();
                    return false;
                }
                got_len += static_cast<size_t>(n);
            }
        }
        if (st.st_size < 8 || hdr_len == 0 || hdr_len > kMaxSafeTensorsHeaderBytes || hdr_len > file_sz - 8ull) {
            err = "corrupt or oversized safetensors header length in " + files[si];
            ::close(fd);
            close();
            return false;
        }
        hdr_str.resize(hdr_len, '\0');
        size_t got = 0;
        while (got < hdr_len) {
            const ssize_t n = ::pread(fd, hdr_str.data() + got, hdr_len - got, static_cast<off_t>(8 + got));
            if (n < 0) {
                if (errno == EINTR) continue;
                err = "pread failed on safetensors header in " + files[si] + ": " + std::strerror(errno);
                ::close(fd);
                close();
                return false;
            }
            if (n == 0) {
                err = "short read on safetensors header in " + files[si];
                ::close(fd);
                close();
                return false;
            }
            got += static_cast<size_t>(n);
        }
#endif

        const auto parsed = json::parse(hdr_str);
        if (!parsed.ok || !parsed.value.is_object()) {
            err = "JSON parse error in " + files[si] + ": " + parsed.error;
#ifdef _WIN32
            ::CloseHandle(h);
#else
            ::close(fd);
#endif
            close();
            return false;
        }

        ShardMapping sm;
        sm.path = files[si];
#ifdef _WIN32
        sm.file_handle = static_cast<void*>(h);
#else
        sm.fd = fd;
#endif
        sm.file_size = file_sz;
        sm.data_base_offset = 8 + hdr_len;
        shards_.push_back(std::move(sm));

        const uint64_t base = 8 + hdr_len;
        for (const auto& [name, val] : parsed.value.as_object()) {
            if (name == "__metadata__") continue;
            if (!val.is_object()) continue;
            const auto* dt_v = val.get("dtype");
            const auto* sh_v = val.get("shape");
            const auto* off_v = val.get("data_offsets");
            if (!dt_v || !sh_v || !off_v || !off_v->is_array() || off_v->as_array().size() != 2) {
                err = "malformed tensor entry '" + name + "' in " + files[si];
                close();
                return false;
            }
            const int64_t o0_s = off_v->as_array()[0].as_i64(-1);
            const int64_t o1_s = off_v->as_array()[1].as_i64(-1);
            const uint64_t o0 = static_cast<uint64_t>(o0_s);
            const uint64_t o1 = static_cast<uint64_t>(o1_s);
            if (o0_s < 0 || o1_s < 0 || o1 < o0 || o1 > file_sz - base) {
                err = "out-of-bounds data_offsets for '" + name + "' in " + files[si];
                close();
                return false;
            }
            TensorInfo ti;
            ti.name = name;
            ti.dtype = parse_dtype(dt_v->as_string_or(""));
            if (ti.dtype == DType::UNKNOWN) {
                err = "unknown tensor dtype for '" + name + "' in " + files[si];
                close();
                return false;
            }
            if (!sh_v->is_array()) {
                err = "non-array tensor shape for '" + name + "' in " + files[si];
                close();
                return false;
            }
            ti.shape.reserve(sh_v->as_array().size());
            uint64_t elems = 1;
            for (const auto& d : sh_v->as_array()) {
                const int64_t dim = d.as_i64(-1);
                if (dim < 0 || (dim > 0 && elems > (UINT64_MAX / static_cast<uint64_t>(dim)))) {
                    err = "invalid/overflow tensor shape for '" + name + "' in " + files[si];
                    close();
                    return false;
                }
                elems *= static_cast<uint64_t>(dim);
                ti.shape.push_back(dim);
            }
            ti.shard_index = si;
            ti.file_offset = base + o0;
            ti.nbytes = o1 - o0;
            const size_t db = dtype_bytes(ti.dtype);
            if (db == 0 || elems > (UINT64_MAX / db) || elems * db != ti.nbytes) {
                err = "tensor byte size mismatch (elems * dtype_bytes != nbytes) for '" + name + "' in " + files[si];
                close();
                return false;
            }
            total_tensor_bytes_ += ti.nbytes;
            tensors_.push_back(std::move(ti));
        }
    }

    // Build string_view index AFTER tensors_ is finalized so views never dangle.
    index_.reserve(tensors_.size());
    for (uint32_t i = 0; i < tensors_.size(); ++i) {
        index_.emplace(tensors_[i].name, i);
    }
    return true;
}

bool SafeTensorsArchive::open_preindexed(const std::vector<std::string>& shard_paths,
                                         std::vector<TensorInfo> tensors,
                                         std::string& err) {
    close();
    shards_.reserve(shard_paths.size());
    for (const auto& path : shard_paths) {
        ShardMapping sm;
        sm.path = path;
#ifdef _WIN32
        HANDLE h = ::CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                 FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            err = "CreateFileA(" + path + ") failed: " + compat::win32_error_string(::GetLastError());
            close();
            return false;
        }
        LARGE_INTEGER fsz{};
        if (!::GetFileSizeEx(h, &fsz) || fsz.QuadPart < 0) {
            const DWORD gle = ::GetLastError();
            ::CloseHandle(h);
            err = "GetFileSizeEx(" + path + ") failed: " + compat::win32_error_string(gle);
            close();
            return false;
        }
        sm.file_handle = static_cast<void*>(h);
        sm.file_size = static_cast<uint64_t>(fsz.QuadPart);
#else
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            err = "open(" + path + ") failed: " + std::strerror(errno);
            close();
            return false;
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0) {
            const int saved = errno;
            ::close(fd);
            err = "fstat(" + path + ") failed: " + std::strerror(saved);
            close();
            return false;
        }
        sm.fd = fd;
        sm.file_size = static_cast<uint64_t>(st.st_size);
#endif
        shards_.push_back(std::move(sm));
    }

    tensors_ = std::move(tensors);
    index_.reserve(tensors_.size());
    total_tensor_bytes_ = 0;
    for (uint32_t i = 0; i < static_cast<uint32_t>(tensors_.size()); ++i) {
        const auto& t = tensors_[i];
        if (t.shard_index >= shards_.size() || t.file_offset > shards_[t.shard_index].file_size ||
            t.nbytes > shards_[t.shard_index].file_size - t.file_offset) {
            err = "open_preindexed: tensor span out of range for " + t.name;
            close();
            return false;
        }
        index_.emplace(t.name, i);
        total_tensor_bytes_ += t.nbytes;
    }
    return true;
}

bool SafeTensorsArchive::map_shard(uint32_t shard_index, std::string& err, bool willneed) {
    EXTENSA_ASSERT(shard_index < shards_.size());
    auto& s = shards_[shard_index];
    if (s.mapped != nullptr) return true;
#ifdef _WIN32
    (void) willneed;
    HANDLE hm = ::CreateFileMappingA(static_cast<HANDLE>(s.file_handle), nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (hm == nullptr) {
        err = "CreateFileMappingA(" + s.path + ") failed: " + compat::win32_error_string(::GetLastError());
        return false;
    }
    void* p = ::MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
    if (p == nullptr) {
        const DWORD gle = ::GetLastError();
        ::CloseHandle(hm);
        err = "MapViewOfFile(" + s.path + ") failed: " + compat::win32_error_string(gle);
        return false;
    }
    s.mapping_handle = static_cast<void*>(hm);
    s.mapped = static_cast<const uint8_t*>(p);
    return true;
#else
    void* p = ::mmap(nullptr, s.file_size, PROT_READ, MAP_PRIVATE, s.fd, 0);
    if (p == MAP_FAILED) {
        err = "mmap(" + s.path + ") failed: " + std::strerror(errno);
        return false;
    }
    ::madvise(p, s.file_size, MADV_SEQUENTIAL);
    if (willneed) {
        ::madvise(p, s.file_size, MADV_WILLNEED);
    }
    s.mapped = static_cast<const uint8_t*>(p);
    return true;
#endif
}

void SafeTensorsArchive::unmap_shard(uint32_t shard_index, bool evict_page_cache) {
    EXTENSA_ASSERT(shard_index < shards_.size());
    auto& s = shards_[shard_index];
#ifdef _WIN32
    (void) evict_page_cache;
    if (s.mapped != nullptr) {
        ::UnmapViewOfFile(s.mapped);
        s.mapped = nullptr;
    }
    if (s.mapping_handle != nullptr) {
        ::CloseHandle(static_cast<HANDLE>(s.mapping_handle));
        s.mapping_handle = nullptr;
    }
#else
    if (s.mapped != nullptr) {
        ::munmap(const_cast<uint8_t*>(s.mapped), s.file_size);
        s.mapped = nullptr;
    }
    if (evict_page_cache && s.fd >= 0) {
        (void) ::posix_fadvise(s.fd, 0, 0, POSIX_FADV_DONTNEED);
    }
#endif
}

void SafeTensorsArchive::evict_range_dontneed(uint32_t shard_index, uint64_t offset, uint64_t length) const {
    if (shard_index >= shards_.size() || length == 0) return;
#ifdef _WIN32
    (void) offset;
#else
    const auto& s = shards_[shard_index];
    if (s.fd < 0 || offset >= s.file_size) return;
    const uint64_t clamped_len = std::min(length, s.file_size - offset);
    static const uint64_t kPage = []() -> uint64_t {
        const long p = ::sysconf(_SC_PAGESIZE);
        return (p > 0) ? static_cast<uint64_t>(p) : 4096ull;
    }();
    // Only evict full pages strictly inside [offset, offset + clamped_len) so neighboring tensors aren't evicted.
    const uint64_t start = (offset + kPage - 1ull) & ~(kPage - 1ull);
    const uint64_t end = (offset + clamped_len) & ~(kPage - 1ull);
    if (end > start) {
        (void) ::posix_fadvise(s.fd, static_cast<off_t>(start), static_cast<off_t>(end - start), POSIX_FADV_DONTNEED);
    }
#endif
}

const TensorInfo* SafeTensorsArchive::find(std::string_view name) const {
    auto it = index_.find(name);
    if (it == index_.end()) return nullptr;
    return &tensors_[it->second];
}

const uint8_t* SafeTensorsArchive::tensor_ptr(const TensorInfo& t, std::string& err) {
    if (!map_shard(t.shard_index, err)) return nullptr;
    return shards_[t.shard_index].mapped + t.file_offset;
}

bool SafeTensorsArchive::read_shard_range(uint32_t shard_index,
                                          uint64_t file_offset,
                                          uint64_t nbytes,
                                          void* dst,
                                          std::string& err) const {
    if (nbytes == 0u) return true;
    if (shard_index >= shards_.size()) {
        err = "read_shard_range: shard_index out of range";
        return false;
    }
    const auto& shard = shards_[shard_index];
    if (dst == nullptr) {
        err = "read_shard_range: null destination pointer";
        return false;
    }
    if (file_offset > shard.file_size || nbytes > shard.file_size - file_offset) {
        err = "read_shard_range: range exceeds shard file size";
        return false;
    }
#ifdef _WIN32
    std::string rerr;
    if (!win32_pread_exact(static_cast<HANDLE>(shard.file_handle), dst, nbytes, file_offset, rerr)) {
        err = "ReadFile failed on shard " + shard.path + ": " + rerr;
        return false;
    }
    return true;
#else
    const int fd = shard.fd;
    uint8_t* out = static_cast<uint8_t*>(dst);
    uint64_t done = 0u;
    while (done < nbytes) {
        const ssize_t n = ::pread(fd, out + done, nbytes - done, static_cast<off_t>(file_offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            err = "pread failed on shard " + shard.path + ": " + std::strerror(errno);
            return false;
        }
        if (n == 0) {
            err = "short pread on shard " + shard.path;
            return false;
        }
        done += static_cast<uint64_t>(n);
    }
    return true;
#endif
}

bool SafeTensorsArchive::read_tensor(const TensorInfo& t, void* dst, std::string& err) const {
    EXTENSA_ASSERT(t.shard_index < shards_.size());
    return read_shard_range(t.shard_index, t.file_offset, t.nbytes, dst, err);
}

bool SafeTensorsArchive::read_spans_parallel(uint32_t shard_index,
                                             bool allow_direct,
                                             std::vector<SafeTensorsCopySpan>& spans,
                                             uint32_t num_threads,
                                             std::string& err) const {
    if (spans.empty()) return true;
    if (shard_index >= shards_.size()) {
        err = "read_spans_parallel: shard_index out of range";
        return false;
    }
    const auto& shard = shards_[shard_index];
    const uint64_t file_size = shard.file_size;
    for (const auto& sp : spans) {
        if (!sp.dst && sp.nbytes > 0) {
            err = "read_spans_parallel: null destination pointer";
            return false;
        }
        if (sp.file_off > file_size || sp.nbytes > file_size - sp.file_off) {
            err = "read_spans_parallel: span exceeds shard file size";
            return false;
        }
    }

    std::sort(spans.begin(), spans.end(), [](const SafeTensorsCopySpan& a, const SafeTensorsCopySpan& b) {
        return a.file_off < b.file_off;
    });

#ifdef _WIN32
    (void) allow_direct;
    constexpr uint32_t kMaxWinThreads = 6u;
    const uint32_t nt = std::min<uint32_t>(
        std::min<uint32_t>(std::max<uint32_t>(1u, num_threads), kMaxWinThreads),
        static_cast<uint32_t>(spans.size()));
    HANDLE h = static_cast<HANDLE>(shard.file_handle);
    if (nt <= 1u) {
        for (const auto& sp : spans) {
            if (sp.nbytes == 0) continue;
            if (!win32_pread_exact(h, sp.dst, sp.nbytes, sp.file_off, err)) return false;
        }
        return true;
    }
    std::atomic<size_t> next_i{0};
    std::atomic<bool> failed{false};
    std::atomic<bool> err_taken{false};
    std::string first_err;
    auto worker = [&]() {
        HANDLE wh = ::CreateFileA(shard.path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                  FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (wh == INVALID_HANDLE_VALUE) {
            if (!err_taken.exchange(true, std::memory_order_acq_rel)) {
                first_err = "CreateFileA(" + shard.path + ") failed: " + compat::win32_error_string(::GetLastError());
            }
            failed.store(true, std::memory_order_release);
            return;
        }
        struct HandleGuard {
            HANDLE h;
            ~HandleGuard() { ::CloseHandle(h); }
        } guard{wh};
        while (!failed.load(std::memory_order_relaxed)) {
            const size_t i = next_i.fetch_add(1, std::memory_order_relaxed);
            if (i >= spans.size()) break;
            if (spans[i].nbytes == 0) continue;
            std::string lerr;
            if (!win32_pread_exact(wh, spans[i].dst, spans[i].nbytes, spans[i].file_off, lerr)) {
                if (!err_taken.exchange(true, std::memory_order_acq_rel)) first_err = std::move(lerr);
                failed.store(true, std::memory_order_release);
                return;
            }
        }
    };
    std::vector<std::thread> ws;
    ws.reserve(nt);
    for (uint32_t ti = 0; ti < nt; ++ti) ws.emplace_back(worker);
    for (auto& w : ws) w.join();
    if (failed.load(std::memory_order_acquire)) {
        err = first_err.empty() ? "read_spans_parallel failed on Windows" : first_err;
        return false;
    }
    return true;
#else
    auto align_up_u64 = [](uint64_t x, uint64_t a) -> uint64_t {
        return (x + (a - 1ull)) & ~(a - 1ull);
    };

    std::lock_guard<std::mutex> io_lk(io_mu_);
    if (allow_direct && shard.direct_fd < 0 && !shard.direct_failed) {
        const int dfd = ::open(shard.path.c_str(), O_RDONLY | O_DIRECT);
        if (dfd >= 0) {
            shard.direct_fd = dfd;
        } else {
            shard.direct_failed = true;
        }
    }
    const int fd_direct = allow_direct ? shard.direct_fd : -1;
    const bool using_direct = (fd_direct >= 0);
    const int fd_buf = shard.fd;

    constexpr uint64_t kAlign = DirectIoPool::kAlign;
    constexpr uint64_t kChunk = DirectIoPool::kChunk;       // 1 MiB (optimal LUKS + NVMe)
    constexpr uint64_t kMergeGap = 64ull << 10;             // 64 KiB (coalesce parts, never skip-read whole experts)

    std::vector<std::pair<uint64_t, uint64_t>> segs;
    {
        uint64_t cs = spans[0].file_off;
        uint64_t ce = spans[0].file_off + spans[0].nbytes;
        for (size_t i = 1; i < spans.size(); ++i) {
            const uint64_t ns = spans[i].file_off;
            const uint64_t ne = ns + spans[i].nbytes;
            if (ns <= ce + kMergeGap) {
                if (ne > ce) ce = ne;
            } else {
                segs.emplace_back(cs, ce);
                cs = ns;
                ce = ne;
            }
        }
        segs.emplace_back(cs, ce);
    }

    struct ChunkJob {
        uint64_t off;
        uint64_t len;
        size_t first_span;
    };
    std::vector<ChunkJob> jobs;
    size_t si = 0;
    for (const auto& [ss, se] : segs) {
        const uint64_t as = ss & ~(kAlign - 1ull);
        const uint64_t ae = std::min(file_size, align_up_u64(se, kAlign));
        for (uint64_t off = as; off < ae; off += kChunk) {
            const uint64_t len = std::min(kChunk, ae - off);
            while (si < spans.size() && spans[si].file_off + spans[si].nbytes <= off) ++si;
            jobs.push_back(ChunkJob{off, len, si});
        }
    }

    const uint32_t nt = std::min<uint32_t>(
        std::min<uint32_t>(std::max<uint32_t>(1u, num_threads), DirectIoPool::kMaxThreads),
        std::max<uint32_t>(1u, static_cast<uint32_t>(jobs.size())));
    if (!io_pool_) {
        io_pool_ = std::make_unique<DirectIoPool>();
    }

    std::atomic<size_t> next_job{0};
    std::atomic<bool> failed{false};
    std::atomic<bool> err_taken{false};
    std::string first_err;
    auto set_err = [&](const std::string& msg) {
        if (!err_taken.exchange(true, std::memory_order_acq_rel)) first_err = msg;
        failed.store(true, std::memory_order_release);
    };

    // Always issue O_DIRECT pread() into DirectIoPool's normal aligned_alloc 1 MiB bounce buffer
    // rather than directly into caller `dst`: callers frequently pass cudaHostAlloc pinned memory
    // (Vision host ring, lm_head tiles, startup banks), where Linux O_DIRECT hits EFAULT/FOLL_PIN
    // stalls and double syscalls.
    auto worker = [&](uint32_t /*tid*/, uint8_t* buf) {
        if (!buf) {
            set_err("aligned_alloc_bytes failed for shard reader");
            return;
        }
        while (!failed.load(std::memory_order_relaxed)) {
            const size_t ji = next_job.fetch_add(1, std::memory_order_relaxed);
            if (ji >= jobs.size()) break;
            const auto& job = jobs[ji];
            const uint64_t expect = std::min(job.len, file_size - job.off);
            uint64_t got = 0;
            bool ok = true;
            if (using_direct) {
                const uint64_t req = align_up_u64(expect, kAlign);
                while (got < expect) {
                    const uint64_t rem_req = (req > got) ? (req - got) : kAlign;
                    const ssize_t n = ::pread(fd_direct, buf + got, static_cast<size_t>(rem_req),
                                              static_cast<off_t>(job.off + got));
                    if (n > 0) {
                        got += static_cast<uint64_t>(n);
                        continue;
                    }
                    if (n < 0 && errno == EINTR) continue;
                    ok = false;
                    break;
                }
            } else {
                ok = false;
            }
            if (!ok) {
                got = 0;
                while (got < expect) {
                    const ssize_t n = ::pread(fd_buf, buf + got, static_cast<size_t>(expect - got),
                                              static_cast<off_t>(job.off + got));
                    if (n > 0) {
                        got += static_cast<uint64_t>(n);
                        continue;
                    }
                    if (n < 0 && errno == EINTR) continue;
                    set_err("pread failed on " + shard.path + ": " + std::strerror(errno));
                    return;
                }
            }
            const uint64_t got_end = job.off + std::min(got, expect);
            for (size_t i = job.first_span; i < spans.size(); ++i) {
                const auto& sp = spans[i];
                if (sp.file_off >= got_end) break;
                const uint64_t sp_end = sp.file_off + sp.nbytes;
                if (sp_end <= job.off) continue;
                const uint64_t ov_s = std::max(job.off, sp.file_off);
                const uint64_t ov_e = std::min(got_end, sp_end);
                std::memcpy(sp.dst + (ov_s - sp.file_off), buf + (ov_s - job.off),
                            static_cast<size_t>(ov_e - ov_s));
            }
        }
    };

    io_pool_->run(nt, worker);

    // Evict read ranges from OS page cache unconditionally (even when `using_direct` is true):
    // on Linux btrfs with `compress=zstd`, O_DIRECT silently falls back to buffered page-cache
    // reads inside the kernel; POSIX_FADV_DONTNEED is a ~2 us no-op on true O_DIRECT filesystems
    // (ext4/XFS) and prevents multi-GiB page-cache bloat + kswapd stalls on compressed btrfs!
    if (fd_buf >= 0) {
        for (const auto& [ss, se] : segs) {
            evict_range_dontneed(shard_index, ss, se - ss);
        }
    }
    if (failed.load(std::memory_order_acquire)) {
        err = first_err.empty() ? ("read_spans_parallel failed on " + shard.path) : first_err;
        return false;
    }
    return true;
#endif
}

}  // namespace extensa
