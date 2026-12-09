#include "extensa/core/memory.hpp"

#include "extensa/core/assert.hpp"
#include "extensa/core/win_compat.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace extensa {

namespace {
bool check_cuda(cudaError_t st, const char* op, std::string& err) {
    if (st == cudaSuccess) return true;
    err = std::string(op) + " failed: " + cudaGetErrorString(st);
    return false;
}
}  // namespace

bool query_device_info(int device_id, DeviceInfo& out, std::string& err) {
    int count = 0;
    if (!check_cuda(cudaGetDeviceCount(&count), "cudaGetDeviceCount", err)) return false;
    if (device_id < 0 || device_id >= count) {
        err = "invalid CUDA device id " + std::to_string(device_id) + " (count=" + std::to_string(count) + ")";
        return false;
    }
    if (!check_cuda(cudaSetDevice(device_id), "cudaSetDevice", err)) return false;

    cudaDeviceProp prop{};
    if (!check_cuda(cudaGetDeviceProperties(&prop, device_id), "cudaGetDeviceProperties", err)) return false;

    size_t free_b = 0, total_b = 0;
    if (!check_cuda(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo", err)) return false;

    out.device_id = device_id;
    out.name = prop.name;
    out.cc_major = prop.major;
    out.cc_minor = prop.minor;
    out.sm_count = prop.multiProcessorCount;
    out.vram_total_bytes = static_cast<uint64_t>(total_b);
    out.vram_free_bytes = static_cast<uint64_t>(free_b);
    out.l2_cache_bytes = static_cast<uint64_t>(prop.l2CacheSize);
    out.max_persisting_l2_bytes = static_cast<uint64_t>(prop.persistingL2CacheMaxSize);
    out.pcie_gen = 0;
    out.pcie_width = 0;
    return true;
}

bool query_vram_usage(uint64_t& free_bytes, uint64_t& total_bytes, std::string& err) {
    size_t f = 0, t = 0;
    if (!check_cuda(cudaMemGetInfo(&f, &t), "cudaMemGetInfo", err)) return false;
    free_bytes = static_cast<uint64_t>(f);
    total_bytes = static_cast<uint64_t>(t);
    return true;
}

VramArena::~VramArena() { release(); }

bool VramArena::init(uint64_t capacity_bytes, std::string& err) {
    release();
    capacity_bytes = align_up(capacity_bytes, 256);
    void* p = nullptr;
    if (!check_cuda(cudaMalloc(&p, capacity_bytes), "cudaMalloc(VramArena)", err)) return false;
    base_ = static_cast<uint8_t*>(p);
    capacity_ = capacity_bytes;
    used_ = 0;
    return true;
}

void VramArena::release() {
    if (base_ != nullptr) {
        cudaFree(base_);
        base_ = nullptr;
    }
    capacity_ = 0;
    used_ = 0;
}

void* VramArena::alloc(uint64_t bytes, uint64_t alignment) {
    EXTENSA_ASSERT(alignment >= 1 && (alignment & (alignment - 1)) == 0);
    const uint64_t off = align_up(used_, alignment);
    EXTENSA_ASSERT_MSG(off + bytes <= capacity_, "VramArena out of capacity");
    used_ = off + bytes;
    return base_ + off;
}

HostMemInfo query_host_mem_info() {
    HostMemInfo info{};
    compat::query_host_mem_bytes(info.total_bytes, info.available_bytes, info.swap_free_bytes);
    return info;
}

uint64_t query_host_mem_available() {
    return query_host_mem_info().available_bytes;
}

PartialPinPlan compute_partial_pin_plan(uint64_t capacity_bytes,
                                        uint64_t mem_avail_bytes,
                                        uint64_t ram_headroom_bytes,
                                        uint64_t slab_bytes,
                                        uint64_t max_pin_bytes) {
    constexpr uint64_t kThp = 2ull << 20;
    PartialPinPlan plan{};
    if (capacity_bytes == 0) return plan;

    const bool thp_eligible = (capacity_bytes >= (4ull << 20));
    const uint64_t total = thp_eligible ? align_up(capacity_bytes, kThp) : align_up(capacity_bytes, 4096);
    plan.total_bytes = total;

    if (!thp_eligible) {
        const bool fits = (mem_avail_bytes == 0) || (mem_avail_bytes >= total + ram_headroom_bytes);
        if (fits && max_pin_bytes >= total) {
            plan.target_pin_bytes = total;
            plan.slab_bytes = total;
            plan.num_slabs = 1u;
        }
        return plan;
    }

    uint64_t eff_slab = (slab_bytes >= kThp) ? (slab_bytes & ~(kThp - 1ull)) : kThp;
    if (eff_slab > total) eff_slab = total;

    uint64_t budget = total;
    if (mem_avail_bytes > 0) {
        if (mem_avail_bytes <= ram_headroom_bytes) {
            budget = 0;
        } else {
            budget = std::min(total, mem_avail_bytes - ram_headroom_bytes);
        }
    }
    if (max_pin_bytes < budget) budget = max_pin_bytes;

    // Round down to 2 MiB THP boundary so every cudaHostRegister slab is hugepage-aligned.
    budget &= ~(kThp - 1ull);
    if (budget == 0) return plan;

    plan.target_pin_bytes = budget;
    plan.slab_bytes = eff_slab;
    plan.num_slabs = static_cast<uint32_t>((budget + eff_slab - 1ull) / eff_slab);
    return plan;
}

namespace {

void fault_thp_range(void* base, uint64_t bytes) {
    const uint64_t n_pages = bytes >> 21;
    if (n_pages == 0) return;
    const uint32_t hw = std::max<uint32_t>(1u, std::thread::hardware_concurrency());
    const uint32_t nt = (n_pages >= 64u) ? std::min<uint32_t>(8u, hw) : 1u;
    auto* p = static_cast<volatile uint8_t*>(base);
    if (nt == 1u) {
        for (uint64_t i = 0; i < n_pages; ++i) p[i << 21] = 0;
        return;
    }
    std::vector<std::thread> ts;
    ts.reserve(nt);
    for (uint32_t ti = 0; ti < nt; ++ti) {
        const uint64_t b0 = (n_pages * ti) / nt;
        const uint64_t b1 = (n_pages * (ti + 1u)) / nt;
        ts.emplace_back([p, b0, b1]() {
            for (uint64_t i = b0; i < b1; ++i) p[i << 21] = 0;
        });
    }
    for (auto& t : ts) t.join();
}

}  // namespace

PinnedArena::~PinnedArena() { release(); }

bool PinnedArena::is_range_pinned(uint64_t offset, uint64_t bytes) const {
    if (file_backed_ || bytes == 0 || offset > capacity_ || bytes > capacity_ - offset) return false;
    if (pinned_ && registered_slabs_.size() <= 1u) return true;
    const uint64_t end = offset + bytes;
    if (end > pinned_bytes_ || registered_slabs_.empty()) return false;
    if (slab_bytes_ > 0) {
        const size_t idx = static_cast<size_t>(offset / slab_bytes_);
        if (idx < registered_slabs_.size()) {
            const auto& s = registered_slabs_[idx];
            if (offset >= s.offset && end <= s.offset + s.bytes) return true;
        }
        return false;
    }
    for (const auto& s : registered_slabs_) {
        if (offset >= s.offset && end <= s.offset + s.bytes) return true;
    }
    return false;
}

bool PinnedArena::is_range_fully_pinned(uint64_t offset, uint64_t bytes) const {
    if (file_backed_ || bytes == 0 || offset > pinned_bytes_ || bytes > pinned_bytes_ - offset) return false;
    return pinned_ || !registered_slabs_.empty();
}

bool PinnedArena::copy_h2d_async(void* dst_dev, uint64_t offset, uint64_t bytes, void* stream, std::string& err) const {
    if (bytes == 0) return true;
    if (host_base_ == nullptr || offset > capacity_ || bytes > capacity_ - offset) {
        err = "PinnedArena::copy_h2d_async range out of bounds";
        return false;
    }
    if (file_backed_ || registered_slabs_.empty() || (pinned_ && registered_slabs_.size() <= 1u)) {
        return cuda_copy_h2d_async(dst_dev, host_base_ + offset, bytes, stream, err);
    }
    auto* dst = static_cast<uint8_t*>(dst_dev);
    uint64_t cur = offset;
    const uint64_t end = offset + bytes;
    while (cur < end) {
        uint64_t seg_end = end;
        if (cur < pinned_bytes_) {
            uint64_t slab_end = pinned_bytes_;
            if (slab_bytes_ > 0) {
                const size_t idx = static_cast<size_t>(cur / slab_bytes_);
                if (idx < registered_slabs_.size()) {
                    const auto& s = registered_slabs_[idx];
                    if (cur >= s.offset && cur < s.offset + s.bytes) {
                        slab_end = s.offset + s.bytes;
                    }
                }
            } else {
                for (const auto& s : registered_slabs_) {
                    if (cur >= s.offset && cur < s.offset + s.bytes) {
                        slab_end = s.offset + s.bytes;
                        break;
                    }
                }
            }
            seg_end = std::min(end, slab_end);
        }
        const uint64_t seg_bytes = seg_end - cur;
        if (!cuda_copy_h2d_async(dst, host_base_ + cur, seg_bytes, stream, err)) return false;
        dst += seg_bytes;
        cur = seg_end;
    }
    return true;
}

namespace {

int read_dma_batch_mode() {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000
    static int s_mode = -1;
    if (s_mode < 0) {
        const char* env_v = std::getenv("EXTENSA_DMA_BATCH");
        if (env_v && env_v[0] != '\0') {
            const int v = std::atoi(env_v);
            s_mode = (v <= 0) ? 0 : ((v >= 2) ? 2 : 1);
        } else {
#if CUDART_VERSION >= 13040
            s_mode = 2;  // Batch + PreferOverlapWithCompute hint on CUDA 13.4+
#else
            s_mode = 1;  // Plain batch on CUDA 13.0..13.3
#endif
        }
    }
    return s_mode;
#else
    return 0;
#endif
}

}  // namespace

bool PinnedArena::copy_h2d_batch_async(const H2DBatchCopy* copies, size_t count, void* stream, std::string& err) const {
    if (count == 0u) return true;
    if (copies == nullptr || host_base_ == nullptr) {
        err = "PinnedArena::copy_h2d_batch_async invalid arguments";
        return false;
    }
    for (size_t i = 0; i < count; ++i) {
        const auto& c = copies[i];
        if (c.bytes == 0u) continue;
        if (c.dst_dev == nullptr || c.offset > capacity_ || c.bytes > capacity_ - c.offset) {
            err = "PinnedArena::copy_h2d_batch_async range out of bounds";
            return false;
        }
    }

    auto fallback_individual = [&]() -> bool {
        for (size_t i = 0; i < count; ++i) {
            if (copies[i].bytes == 0u) continue;
            if (!copy_h2d_async(copies[i].dst_dev, copies[i].offset, copies[i].bytes, stream, err)) return false;
        }
        return true;
    };

#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000
    const int mode = read_dma_batch_mode();
    static std::atomic<bool> s_batch_runtime_disabled{false};
    if (mode == 0 || stream == nullptr || file_backed_ ||
        (!pinned_ && registered_slabs_.empty()) ||
        s_batch_runtime_disabled.load(std::memory_order_relaxed)) {
        return fallback_individual();
    }

    // Expand copies into slab-boundary-safe pinned segments; if any copy touches unpinned memory,
    // fall back to individual copies (cudaMemcpyBatchAsync is only profitable for pinned H2D!).
    constexpr size_t kMaxBatchChunk = 128u;
    void* dst_arr[kMaxBatchChunk]{};
    const void* src_arr[kMaxBatchChunk]{};
    size_t sz_arr[kMaxBatchChunk]{};
    size_t n_seg = 0u;

    auto flush_chunk = [&]() -> bool {
        if (n_seg == 0u) return true;
        if (n_seg == 1u) {
            const bool ok = cuda_copy_h2d_async(dst_arr[0], src_arr[0], sz_arr[0], stream, err);
            n_seg = 0u;
            return ok;
        }
        cudaMemcpyAttributes attr{};
        attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
#if CUDART_VERSION >= 13040
        attr.flags = (mode >= 2) ? cudaMemcpyFlagPreferOverlapWithCompute : cudaMemcpyFlagDefault;
#else
        attr.flags = cudaMemcpyFlagDefault;
#endif
        size_t attr_idx = 0u;
        const cudaError_t st = cudaMemcpyBatchAsync(
            dst_arr, src_arr, sz_arr, n_seg, &attr, &attr_idx, 1u, static_cast<cudaStream_t>(stream));
        if (st == cudaErrorNotSupported || st == cudaErrorInvalidValue) {
            // Driver/runtime rejected batched copy (e.g. older driver or unsupported memory type):
            // gracefully fall back to individual copies for this chunk and disable batching.
            (void) cudaGetLastError();
            s_batch_runtime_disabled.store(true, std::memory_order_relaxed);
            for (size_t k = 0; k < n_seg; ++k) {
                if (!cuda_copy_h2d_async(dst_arr[k], src_arr[k], sz_arr[k], stream, err)) {
                    n_seg = 0u;
                    return false;
                }
            }
            n_seg = 0u;
            return true;
        }
        if (st != cudaSuccess) {
            err = std::string("cudaMemcpyBatchAsync(H2D) failed: ") + cudaGetErrorString(st);
            n_seg = 0u;
            return false;
        }
        n_seg = 0u;
        return true;
    };

    for (size_t i = 0; i < count; ++i) {
        if (copies[i].bytes == 0u) continue;
        if (!is_range_fully_pinned(copies[i].offset, copies[i].bytes)) {
            if (!flush_chunk()) return false;
            if (!copy_h2d_async(copies[i].dst_dev, copies[i].offset, copies[i].bytes, stream, err)) return false;
            continue;
        }
        auto* dst = static_cast<uint8_t*>(copies[i].dst_dev);
        uint64_t cur = copies[i].offset;
        const uint64_t end = copies[i].offset + copies[i].bytes;
        if (pinned_ && registered_slabs_.size() <= 1u) {
            if (n_seg >= kMaxBatchChunk && !flush_chunk()) return false;
            dst_arr[n_seg] = dst;
            src_arr[n_seg] = host_base_ + cur;
            sz_arr[n_seg] = static_cast<size_t>(end - cur);
            ++n_seg;
            continue;
        }
        while (cur < end) {
            uint64_t slab_end = pinned_bytes_;
            if (slab_bytes_ > 0) {
                const size_t idx = static_cast<size_t>(cur / slab_bytes_);
                if (idx < registered_slabs_.size()) {
                    const auto& s = registered_slabs_[idx];
                    if (cur >= s.offset && cur < s.offset + s.bytes) {
                        slab_end = s.offset + s.bytes;
                    }
                }
            } else {
                for (const auto& s : registered_slabs_) {
                    if (cur >= s.offset && cur < s.offset + s.bytes) {
                        slab_end = s.offset + s.bytes;
                        break;
                    }
                }
            }
            const uint64_t seg_end = std::min(end, slab_end);
            const uint64_t seg_bytes = seg_end - cur;
            if (n_seg >= kMaxBatchChunk && !flush_chunk()) return false;
            dst_arr[n_seg] = dst;
            src_arr[n_seg] = host_base_ + cur;
            sz_arr[n_seg] = static_cast<size_t>(seg_bytes);
            ++n_seg;
            dst += seg_bytes;
            cur = seg_end;
        }
    }
    return flush_chunk();
#else
    return fallback_individual();
#endif
}

bool PinnedArena::copy_h2d(void* dst_dev, uint64_t offset, uint64_t bytes, std::string& err) const {
    if (bytes == 0) return true;
    if (host_base_ == nullptr || offset > capacity_ || bytes > capacity_ - offset) {
        err = "PinnedArena::copy_h2d range out of bounds";
        return false;
    }
    if (file_backed_ || registered_slabs_.empty() || (pinned_ && registered_slabs_.size() <= 1u)) {
        return cuda_copy_h2d(dst_dev, host_base_ + offset, bytes, err);
    }
    auto* dst = static_cast<uint8_t*>(dst_dev);
    uint64_t cur = offset;
    const uint64_t end = offset + bytes;
    while (cur < end) {
        uint64_t seg_end = end;
        if (cur < pinned_bytes_) {
            uint64_t slab_end = pinned_bytes_;
            if (slab_bytes_ > 0) {
                const size_t idx = static_cast<size_t>(cur / slab_bytes_);
                if (idx < registered_slabs_.size()) {
                    const auto& s = registered_slabs_[idx];
                    if (cur >= s.offset && cur < s.offset + s.bytes) {
                        slab_end = s.offset + s.bytes;
                    }
                }
            } else {
                for (const auto& s : registered_slabs_) {
                    if (cur >= s.offset && cur < s.offset + s.bytes) {
                        slab_end = s.offset + s.bytes;
                        break;
                    }
                }
            }
            seg_end = std::min(end, slab_end);
        }
        const uint64_t seg_bytes = seg_end - cur;
        if (!cuda_copy_h2d(dst, host_base_ + cur, seg_bytes, err)) return false;
        dst += seg_bytes;
        cur = seg_end;
    }
    return true;
}

bool PinnedArena::init(uint64_t capacity_bytes,
                       bool gpu_mapped,
                       std::string& err,
                       uint64_t ram_headroom_bytes,
                       uint64_t max_pin_bytes,
                       uint64_t slab_bytes) {
    release();
    capacity_bytes = align_up(capacity_bytes, 4096);

    uint64_t eff_headroom = ram_headroom_bytes;
    uint64_t eff_max_pin = max_pin_bytes;
    uint64_t eff_slab = slab_bytes;
    if (max_pin_bytes == UINT64_MAX) {
        if (const char* env_hm = std::getenv("EXTENSA_PIN_HEADROOM_MIB")) {
            const long v = std::atol(env_hm);
            if (v >= 256l && v <= 16384l) eff_headroom = static_cast<uint64_t>(v) << 20;
        }
        if (const char* env_sl = std::getenv("EXTENSA_PIN_SLAB_MIB")) {
            const long v = std::atol(env_sl);
            if (v >= 2l && v <= 4096l) eff_slab = static_cast<uint64_t>(v) << 20;
        }
        if (const char* env_mp = std::getenv("EXTENSA_PIN_MAX_MIB")) {
            const long v = std::atol(env_mp);
            if (v >= 0l) eff_max_pin = std::min(eff_max_pin, static_cast<uint64_t>(v) << 20);
        }
        if (const char* env_cl = std::getenv("EXTENSA_PIN_CEILING_MIB")) {
            const long v = std::atol(env_cl);
            if (v >= 0l) eff_max_pin = std::min(eff_max_pin, static_cast<uint64_t>(v) << 20);
        }
    }

    const uint64_t mem_avail = query_host_mem_available();
    const PartialPinPlan plan = compute_partial_pin_plan(capacity_bytes, mem_avail, eff_headroom, eff_slab, eff_max_pin);

    // Stage 5A + Phase 3 zero-cliff partial 2 MiB THP pinning:
    // On large host arenas (>= 4 MiB), allocate ONE contiguous 2 MiB THP-backed buffer and register either
    // the entire arena (when it fits) or as many contiguous 2 MiB-aligned slabs (default 512 MiB) as safely
    // fit leaving ~2.5 GiB OS headroom!
    const bool disable_thp_pin = (std::getenv("EXTENSA_DISABLE_THP_PIN") != nullptr &&
                                  std::atoi(std::getenv("EXTENSA_DISABLE_THP_PIN")) != 0);
    if (!disable_thp_pin && capacity_bytes >= (4ull << 20)) {
        const uint64_t aligned_cap = plan.total_bytes;
        void* p = compat::aligned_alloc_bytes(2ull << 20, aligned_cap);
        if (p != nullptr) {
            compat::advise_hugepage(p, aligned_cap);
            host_base_ = static_cast<uint8_t*>(p);
            dev_base_ = nullptr;
            capacity_ = aligned_cap;
            pinned_ = false;
            registered_ = false;
            pinned_bytes_ = 0;
            slab_bytes_ = 0;
            registered_slabs_.clear();

            if (plan.target_pin_bytes > 0) {
                bool already_faulted = false;
                if (plan.target_pin_bytes == aligned_cap) {
                    // Fast single-registration path: 0 slab boundaries and full GPU-mapped VA when requested.
                    fault_thp_range(p, aligned_cap);
                    already_faulted = true;
                    const unsigned int rflags = gpu_mapped ? cudaHostRegisterMapped : cudaHostRegisterDefault;
                    if (cudaHostRegister(p, aligned_cap, rflags) == cudaSuccess) {
                        registered_slabs_.push_back(RegisteredSlab{0, aligned_cap});
                        slab_bytes_ = aligned_cap;
                        pinned_bytes_ = aligned_cap;
                        pinned_ = true;
                        registered_ = true;
                        if (gpu_mapped) {
                            void* dp = nullptr;
                            if (cudaHostGetDevicePointer(&dp, p, 0) == cudaSuccess) {
                                dev_base_ = static_cast<uint8_t*>(dp);
                            }
                        }
                        return true;
                    }
                    (void) cudaGetLastError();
                }

                // Zero-cliff slab-by-slab registration: pin contiguous 2 MiB THP slabs up to plan.target_pin_bytes.
                // If a large 512 MiB slab fails under OS THP fragmentation, step down to 64 MiB slabs
                // so pinned memory doesn't swing wildly by 1-2 GiB across runs!
                registered_slabs_.reserve(plan.num_slabs + 8u);
                bool uniform_slabs = true;
                uint64_t off = 0;
                uint64_t cur_slab = plan.slab_bytes;
                constexpr uint64_t kFallbackSlab = 64ull << 20;
                while (off < plan.target_pin_bytes) {
                    const uint64_t len = std::min(cur_slab, plan.target_pin_bytes - off);
                    if (!already_faulted) {
                        fault_thp_range(host_base_ + off, len);
                    }
                    if (cudaHostRegister(host_base_ + off, len, cudaHostRegisterDefault) == cudaSuccess) {
                        registered_slabs_.push_back(RegisteredSlab{off, len});
                        off += len;
                        pinned_bytes_ = off;
                    } else {
                        (void) cudaGetLastError();
                        if (cur_slab > kFallbackSlab) {
                            cur_slab = kFallbackSlab;
                            uniform_slabs = false;
                            continue;
                        }
                        break;
                    }
                }
                if (pinned_bytes_ > 0) {
                    slab_bytes_ = uniform_slabs ? plan.slab_bytes : 0ull;
                    registered_ = true;
                    pinned_ = (pinned_bytes_ >= aligned_cap);
                }
            }
            return true;
        }
    }

    if (plan.target_pin_bytes >= capacity_bytes) {
        void* p = nullptr;
        const unsigned int flags = gpu_mapped ? cudaHostAllocMapped : cudaHostAllocDefault;
        if (cudaHostAlloc(&p, capacity_bytes, flags) == cudaSuccess && p != nullptr) {
            host_base_ = static_cast<uint8_t*>(p);
            capacity_ = capacity_bytes;
            pinned_bytes_ = capacity_bytes;
            slab_bytes_ = capacity_bytes;
            pinned_ = true;
            registered_ = false;
            if (gpu_mapped) {
                void* dp = nullptr;
                if (cudaHostGetDevicePointer(&dp, p, 0) == cudaSuccess) {
                    dev_base_ = static_cast<uint8_t*>(dp);
                }
            }
            return true;
        }
        (void) cudaGetLastError();  // Clear CUDA error before pageable fallback
    }

    // Laptop-safe fallback: 2 MiB-aligned THP host RAM (huge pages cut CPU TLB misses on 17.6 GiB expert arena!).
    void* p = compat::aligned_alloc_bytes(2ull << 20, capacity_bytes);
    if (p == nullptr) {
        p = compat::aligned_alloc_bytes(4096, capacity_bytes);
        if (p == nullptr) {
            err = "aligned_alloc_bytes failed for host expert arena (" + std::to_string(capacity_bytes >> 20) + " MiB)";
            return false;
        }
    } else {
        compat::advise_hugepage(p, capacity_bytes);
    }
    host_base_ = static_cast<uint8_t*>(p);
    dev_base_ = nullptr;
    capacity_ = capacity_bytes;
    pinned_bytes_ = 0;
    slab_bytes_ = 0;
    pinned_ = false;
    registered_ = false;
    return true;
}

#ifndef _WIN32
bool PinnedArena::init_file_backed(const std::string& path, uint64_t file_offset, uint64_t capacity_bytes,
                                   MapAdvice advice, std::string& err) {
    release();
    const long page = ::sysconf(_SC_PAGESIZE);
    if (page <= 0 || file_offset % static_cast<uint64_t>(page) != 0 || capacity_bytes == 0) {
        err = "expert store offset is not page aligned";
        return false;
    }
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        err = "cannot open expert store " + path + ": " + std::strerror(errno);
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 0 ||
        file_offset > static_cast<uint64_t>(st.st_size) ||
        capacity_bytes > static_cast<uint64_t>(st.st_size) - file_offset) {
        ::close(fd);
        err = "expert store " + path + " is truncated";
        return false;
    }
    void* p = ::mmap(nullptr, capacity_bytes, PROT_READ, MAP_SHARED, fd, static_cast<off_t>(file_offset));
    const int map_errno = errno;
    ::close(fd);  // the mapping keeps the file referenced
    if (p == MAP_FAILED) {
        err = "mmap(expert store " + path + ") failed: " + std::strerror(map_errno);
        return false;
    }
    const int madv = advice == MapAdvice::Random       ? MADV_RANDOM
                     : advice == MapAdvice::Sequential ? MADV_SEQUENTIAL
                                                       : MADV_NORMAL;
    (void) ::madvise(p, capacity_bytes, madv);
    host_base_ = static_cast<uint8_t*>(p);
    dev_base_ = nullptr;
    capacity_ = capacity_bytes;
    pinned_bytes_ = 0;
    slab_bytes_ = 0;
    registered_slabs_.clear();
    pinned_ = false;
    registered_ = false;
    file_backed_ = true;
    return true;
}

void PinnedArena::advise_willneed(uint64_t offset, uint64_t bytes) const {
    if (!file_backed_ || bytes == 0 || offset >= capacity_) return;
    const uint64_t begin = offset & ~4095ull;
    const uint64_t end = offset + std::min(bytes, capacity_ - offset);
    (void) ::madvise(host_base_ + begin, end - begin, MADV_WILLNEED);
}
#else
bool PinnedArena::init_file_backed(const std::string& path, uint64_t, uint64_t, MapAdvice, std::string& err) {
    release();
    err = "--expert-store mmap is not supported on Windows yet (cannot map " + path + ")";
    return false;
}

void PinnedArena::advise_willneed(uint64_t, uint64_t) const {}
#endif

void PinnedArena::release() {
    if (host_base_ != nullptr) {
        if (file_backed_) {
#ifndef _WIN32
            (void) ::munmap(host_base_, capacity_);
#endif
        } else if (!registered_slabs_.empty()) {
            for (const auto& slab : registered_slabs_) {
                (void) cudaHostUnregister(host_base_ + slab.offset);
            }
            compat::aligned_free_bytes(host_base_);
        } else if (registered_) {
            (void) cudaHostUnregister(host_base_);
            compat::aligned_free_bytes(host_base_);
        } else if (pinned_) {
            cudaFreeHost(host_base_);
        } else {
            compat::aligned_free_bytes(host_base_);
        }
        host_base_ = nullptr;
    }
    dev_base_ = nullptr;
    capacity_ = 0;
    pinned_bytes_ = 0;
    slab_bytes_ = 0;
    registered_slabs_.clear();
    pinned_ = false;
    registered_ = false;
    file_backed_ = false;
}

bool cuda_copy_h2d(void* dst_dev, const void* src_host, uint64_t bytes, std::string& err) {
    return check_cuda(cudaMemcpy(dst_dev, src_host, bytes, cudaMemcpyHostToDevice), "cudaMemcpy(H2D)", err);
}

bool cuda_copy_d2h(void* dst_host, const void* src_dev, uint64_t bytes, std::string& err) {
    return check_cuda(cudaMemcpy(dst_host, src_dev, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy(D2H)", err);
}

bool cuda_copy_h2d_async(void* dst_dev, const void* src_host, uint64_t bytes, void* stream, std::string& err) {
    return check_cuda(cudaMemcpyAsync(dst_dev, src_host, bytes, cudaMemcpyHostToDevice,
                                      static_cast<cudaStream_t>(stream)),
                      "cudaMemcpyAsync(H2D)", err);
}

bool cuda_copy_d2h_async(void* dst_host, const void* src_dev, uint64_t bytes, void* stream, std::string& err) {
    return check_cuda(cudaMemcpyAsync(dst_host, src_dev, bytes, cudaMemcpyDeviceToHost,
                                      static_cast<cudaStream_t>(stream)),
                      "cudaMemcpyAsync(D2H)", err);
}

bool cuda_copy_d2d_async(void* dst_dev, const void* src_dev, uint64_t bytes, void* stream, std::string& err) {
    return check_cuda(cudaMemcpyAsync(dst_dev, src_dev, bytes, cudaMemcpyDeviceToDevice,
                                      static_cast<cudaStream_t>(stream)),
                      "cudaMemcpyAsync(D2D)", err);
}

bool cuda_memset_zero(void* dst_dev, uint64_t bytes, std::string& err) {
    return check_cuda(cudaMemset(dst_dev, 0, bytes), "cudaMemset", err);
}

bool cuda_memset_zero_async(void* dst_dev, uint64_t bytes, void* stream, std::string& err) {
    return check_cuda(cudaMemsetAsync(dst_dev, 0, bytes, static_cast<cudaStream_t>(stream)),
                      "cudaMemsetAsync", err);
}

bool cuda_sync(std::string& err) {
    return check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize", err);
}

bool cuda_stream_create(void*& out_stream, std::string& err) {
    cudaStream_t s = nullptr;
    if (!check_cuda(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "cudaStreamCreate", err)) return false;
    out_stream = static_cast<void*>(s);
    return true;
}

void cuda_stream_destroy(void* stream) {
    if (stream != nullptr) {
        cudaStreamDestroy(static_cast<cudaStream_t>(stream));
    }
}

bool cuda_stream_sync(void* stream, std::string& err) {
    return check_cuda(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)), "cudaStreamSynchronize", err);
}

bool cuda_alloc_pinned_small(void*& out_host, uint64_t bytes, std::string& err) {
    out_host = nullptr;
    return check_cuda(cudaHostAlloc(&out_host, bytes, cudaHostAllocDefault), "cudaHostAlloc(small)", err);
}

bool cuda_alloc_pinned_mapped(void*& out_host, void*& out_dev, uint64_t bytes, std::string& err) {
    out_host = nullptr;
    out_dev = nullptr;
    if (!check_cuda(cudaHostAlloc(&out_host, bytes, cudaHostAllocMapped), "cudaHostAlloc(mapped)", err)) return false;
    if (!check_cuda(cudaHostGetDevicePointer(&out_dev, out_host, 0), "cudaHostGetDevicePointer", err)) {
        cudaFreeHost(out_host);
        out_host = nullptr;
        return false;
    }
    return true;
}

void cuda_free_pinned_small(void* host_ptr) {
    if (host_ptr != nullptr) {
        cudaFreeHost(host_ptr);
    }
}

bool cuda_event_create(void*& out_event, std::string& err) {
    cudaEvent_t ev = nullptr;
    if (!check_cuda(cudaEventCreate(&ev), "cudaEventCreate", err)) return false;
    out_event = static_cast<void*>(ev);
    return true;
}

bool cuda_event_create_disable_timing(void*& out_event, std::string& err) {
    cudaEvent_t ev = nullptr;
    if (!check_cuda(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreateWithFlags", err)) return false;
    out_event = static_cast<void*>(ev);
    return true;
}

void cuda_event_destroy(void* event) {
    if (event != nullptr) cudaEventDestroy(static_cast<cudaEvent_t>(event));
}

bool cuda_event_record(void* event, void* stream, std::string& err) {
    return check_cuda(cudaEventRecord(static_cast<cudaEvent_t>(event), static_cast<cudaStream_t>(stream)),
                      "cudaEventRecord", err);
}

bool cuda_event_sync(void* event, std::string& err) {
    return check_cuda(cudaEventSynchronize(static_cast<cudaEvent_t>(event)), "cudaEventSynchronize", err);
}

bool cuda_event_query_ready(void* event) {
    return cudaEventQuery(static_cast<cudaEvent_t>(event)) == cudaSuccess;
}

float cuda_event_elapsed_ms(void* start_ev, void* end_ev) {
    float ms = 0.0f;
    cudaEventSynchronize(static_cast<cudaEvent_t>(end_ev));
    cudaEventElapsedTime(&ms, static_cast<cudaEvent_t>(start_ev), static_cast<cudaEvent_t>(end_ev));
    return ms;
}

bool cuda_stream_wait_event(void* stream, void* event, std::string& err) {
    return check_cuda(cudaStreamWaitEvent(static_cast<cudaStream_t>(stream), static_cast<cudaEvent_t>(event), 0),
                      "cudaStreamWaitEvent", err);
}

bool cuda_stream_begin_capture(void* stream, std::string& err) {
    return check_cuda(cudaStreamBeginCapture(static_cast<cudaStream_t>(stream), cudaStreamCaptureModeRelaxed),
                      "cudaStreamBeginCapture", err);
}

bool cuda_stream_end_capture_instantiate(void* stream, void*& out_graph_exec, std::string& err) {
    out_graph_exec = nullptr;
    cudaGraph_t graph = nullptr;
    if (!check_cuda(cudaStreamEndCapture(static_cast<cudaStream_t>(stream), &graph), "cudaStreamEndCapture", err)) {
        return false;
    }
    cudaGraphExec_t exec = nullptr;
    const cudaError_t st = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    cudaGraphDestroy(graph);
    if (!check_cuda(st, "cudaGraphInstantiate", err)) return false;
    out_graph_exec = static_cast<void*>(exec);
    return true;
}

bool cuda_graph_launch(void* graph_exec, void* stream, std::string& err) {
    return check_cuda(cudaGraphLaunch(static_cast<cudaGraphExec_t>(graph_exec), static_cast<cudaStream_t>(stream)),
                      "cudaGraphLaunch", err);
}

void cuda_graph_exec_destroy(void* graph_exec) {
    if (graph_exec != nullptr) {
        cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(graph_exec));
    }
}

bool cuda_get_device(int& out_device, std::string& err) {
    int dev = 0;
    if (!check_cuda(cudaGetDevice(&dev), "cudaGetDevice", err)) return false;
    out_device = dev;
    return true;
}

bool cuda_set_device(int device, std::string& err) {
    return check_cuda(cudaSetDevice(device), "cudaSetDevice", err);
}

void cuda_device_reset() {
    cudaDeviceSynchronize();
    cudaDeviceReset();
}

namespace {
std::atomic<int> g_pdl_override{-1};  // <0: env/default, 0: off, >0: on (if cc >= 9.0)
std::atomic<int> g_pdl_hw_cached{-1}; // -1: unknown, 0: unsupported, 1: supported
}  // namespace

bool pdl_supported() {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    int cached = g_pdl_hw_cached.load(std::memory_order_relaxed);
    if (cached >= 0) return cached != 0;
    int dev = 0;
    int cc_major = 0;
    bool ok = false;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
        ok = (cc_major >= 9);
    } else {
        (void) cudaGetLastError();
    }
    g_pdl_hw_cached.store(ok ? 1 : 0, std::memory_order_relaxed);
    return ok;
#else
    return false;
#endif
}

bool pdl_enabled() {
    if (!pdl_supported()) return false;
    const int ov = g_pdl_override.load(std::memory_order_relaxed);
    if (ov == 0) return false;
    if (ov > 0) return true;
    static const bool env_enabled = []() {
        if (const char* env = std::getenv("EXTENSA_PDL")) {
            return std::atoi(env) != 0;
        }
        return true;  // Default ON on cc >= 9.0 (Hopper / Blackwell sm_120a)
    }();
    return env_enabled;
}

void pdl_set_override(int mode) {
    g_pdl_override.store(mode, std::memory_order_relaxed);
}

}  // namespace extensa
