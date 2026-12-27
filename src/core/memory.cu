#include "extensa/core/memory.hpp"

#include "extensa/core/assert.hpp"
#include "extensa/core/win_compat.hpp"
#include "extensa/ops/cpu_nvfp4.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#if defined(_WIN32)
#include <windows.h>
#endif
#include <filesystem>
#include <fstream>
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
std::atomic<int> g_fatal_cuda_err{0};
std::atomic<HostPinPressureCallback> g_host_pin_pressure_cb{nullptr};
std::atomic<void*> g_host_pin_pressure_ctx{nullptr};

bool is_fatal_cuda_error(cudaError_t st) {
    switch (st) {
        case cudaErrorIllegalAddress:
        case cudaErrorIllegalInstruction:
        case cudaErrorMisalignedAddress:
        case cudaErrorInvalidAddressSpace:
        case cudaErrorInvalidPc:
        case cudaErrorLaunchFailure:
        case cudaErrorAssert:
        case cudaErrorHardwareStackError:
        case cudaErrorECCUncorrectable:
        case cudaErrorDevicesUnavailable:
        case cudaErrorUnknown:
            return true;
        default:
            return false;
    }
}

uint64_t cuda_wait_timeout_ms() {
    static const uint64_t kTimeoutMs = []() -> uint64_t {
        if (const char* env = std::getenv("EXTENSA_CUDA_SYNC_TIMEOUT_MS"); env && env[0] != '\0') {
            char* end = nullptr;
            const unsigned long long v = std::strtoull(env, &end, 10);
            if (end != env && *end == '\0') return static_cast<uint64_t>(v);
        }
        return 120000ull;  // 120s default WaitPkg GPU-hang guard (0 disables)
    }();
    return kTimeoutMs;
}

bool check_cuda(cudaError_t st, const char* op, std::string& err) {
    if (st == cudaSuccess) return true;
    if (is_fatal_cuda_error(st)) {
        g_fatal_cuda_err.store(static_cast<int>(st), std::memory_order_release);
    }
    err = std::string(op) + " failed: " + cudaGetErrorString(st);
    return false;
}

#ifdef _WIN32
PcieLinkSample query_pcie_link_nvml_win32(int device_id) {
    PcieLinkSample sample{};
    if (const char* env = std::getenv("EXTENSA_PCIE_SYSFS"); env != nullptr && env[0] == '0' && env[1] == '\0') {
        return sample;
    }
    char bus_id[64]{};
    if (cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), device_id) != cudaSuccess || bus_id[0] == '\0') {
        (void) cudaGetLastError();
        return sample;
    }

    // Zero-link-dependency runtime loader for nvml.dll (modern DCH System32 + legacy NVSMI path).
    HMODULE mod = ::LoadLibraryA("nvml.dll");
    if (mod == nullptr) {
        char sys_dir[MAX_PATH]{};
        const UINT n = ::GetSystemDirectoryA(sys_dir, static_cast<UINT>(sizeof(sys_dir)));
        if (n > 0u && n < sizeof(sys_dir)) {
            const std::string p = std::string(sys_dir, n) + "\\nvml.dll";
            mod = ::LoadLibraryA(p.c_str());
        } else {
            mod = ::LoadLibraryA("C:\\Windows\\System32\\nvml.dll");
        }
    }
    if (mod == nullptr) {
        const char* pf = std::getenv("ProgramFiles");
        const std::string base = (pf != nullptr && pf[0] != '\0') ? std::string(pf) : std::string("C:\\Program Files");
        const std::string p = base + "\\NVIDIA Corporation\\NVSMI\\nvml.dll";
        mod = ::LoadLibraryA(p.c_str());
    }
    if (mod == nullptr) {
        return sample;
    }

    using NvmlInitFn = int (__cdecl*)();
    using NvmlShutdownFn = int (__cdecl*)();
    using NvmlDeviceByPciBusIdFn = int (__cdecl*)(const char*, void**);
    using NvmlDeviceGetUintFn = int (__cdecl*)(void*, unsigned int*);

    struct NvmlGuard {
        HMODULE lib{nullptr};
        NvmlShutdownFn shutdown{nullptr};
        bool initialized{false};
        explicit NvmlGuard(HMODULE m) : lib(m) {}
        NvmlGuard(const NvmlGuard&) = delete;
        NvmlGuard& operator=(const NvmlGuard&) = delete;
        ~NvmlGuard() {
            if (initialized && shutdown != nullptr) {
                (void) shutdown();
            }
            if (lib != nullptr) {
                ::FreeLibrary(lib);
            }
        }
    };

    NvmlGuard guard(mod);
    auto p_init = reinterpret_cast<NvmlInitFn>(::GetProcAddress(mod, "nvmlInit_v2"));
    if (p_init == nullptr) {
        p_init = reinterpret_cast<NvmlInitFn>(::GetProcAddress(mod, "nvmlInit"));
    }
    guard.shutdown = reinterpret_cast<NvmlShutdownFn>(::GetProcAddress(mod, "nvmlShutdown"));
    auto p_by_pci = reinterpret_cast<NvmlDeviceByPciBusIdFn>(::GetProcAddress(mod, "nvmlDeviceGetHandleByPciBusId_v2"));
    if (p_by_pci == nullptr) {
        p_by_pci = reinterpret_cast<NvmlDeviceByPciBusIdFn>(::GetProcAddress(mod, "nvmlDeviceGetHandleByPciBusId"));
    }
    auto p_max_gen = reinterpret_cast<NvmlDeviceGetUintFn>(::GetProcAddress(mod, "nvmlDeviceGetMaxPcieLinkGeneration"));
    auto p_gpu_max_gen =
        reinterpret_cast<NvmlDeviceGetUintFn>(::GetProcAddress(mod, "nvmlDeviceGetGpuMaxPcieLinkGeneration"));
    auto p_cur_gen = reinterpret_cast<NvmlDeviceGetUintFn>(::GetProcAddress(mod, "nvmlDeviceGetCurrPcieLinkGeneration"));
    auto p_cur_width = reinterpret_cast<NvmlDeviceGetUintFn>(::GetProcAddress(mod, "nvmlDeviceGetCurrPcieLinkWidth"));
    auto p_max_width = reinterpret_cast<NvmlDeviceGetUintFn>(::GetProcAddress(mod, "nvmlDeviceGetMaxPcieLinkWidth"));

    if (p_init == nullptr || guard.shutdown == nullptr || p_by_pci == nullptr) {
        return sample;
    }
    if (p_init() != 0) {
        return sample;
    }
    guard.initialized = true;

    void* nvml_dev = nullptr;
    if (p_by_pci(bus_id, &nvml_dev) != 0 || nvml_dev == nullptr) {
        return sample;
    }

    unsigned int sys_max_gen = 0u;
    unsigned int gpu_max_gen = 0u;
    unsigned int cur_gen = 0u;
    unsigned int cur_width = 0u;
    unsigned int max_width = 0u;
    if (p_max_gen != nullptr && p_max_gen(nvml_dev, &sys_max_gen) != 0) sys_max_gen = 0u;
    if (p_gpu_max_gen != nullptr && p_gpu_max_gen(nvml_dev, &gpu_max_gen) != 0) gpu_max_gen = 0u;
    if (p_cur_gen != nullptr && p_cur_gen(nvml_dev, &cur_gen) != 0) cur_gen = 0u;
    if (p_cur_width != nullptr && p_cur_width(nvml_dev, &cur_width) != 0) cur_width = 0u;
    if (p_max_width != nullptr && p_max_width(nvml_dev, &max_width) != 0) max_width = 0u;

    const auto r = compat::resolve_pcie_link_from_nvml(sys_max_gen, gpu_max_gen, cur_gen, cur_width, max_width);
    sample.endpoint_max_gen = r.endpoint_max_gen;
    sample.upstream_max_gen = r.upstream_max_gen;
    sample.endpoint_cur_gen = r.endpoint_cur_gen;
    sample.endpoint_cur_width = r.endpoint_cur_width;
    sample.effective_gen = r.effective_gen;
    sample.effective_width = r.effective_width;
    return sample;
}
#else
std::string read_sysfs_line(const std::filesystem::path& path) {
    std::ifstream ifs(path);
    std::string line;
    if (ifs.is_open() && std::getline(ifs, line)) {
        return line;
    }
    return {};
}

PcieLinkSample query_pcie_link_sysfs(int device_id) {
    PcieLinkSample sample{};
    if (const char* env = std::getenv("EXTENSA_PCIE_SYSFS"); env != nullptr && env[0] == '0' && env[1] == '\0') {
        return sample;
    }
    char bus_id[32]{};
    if (cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), device_id) != cudaSuccess || bus_id[0] == '\0') {
        (void) cudaGetLastError();
        return sample;
    }
    std::string pci_id(bus_id);
    for (char& ch : pci_id) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    const std::filesystem::path ep_link = std::filesystem::path("/sys/bus/pci/devices") / pci_id;
    std::error_code ec;
    const std::filesystem::path ep_canon = std::filesystem::canonical(ep_link, ec);
    const std::filesystem::path ep_dir = ec ? ep_link : ep_canon;
    const std::filesystem::path up_dir = ec ? std::filesystem::path{} : ep_canon.parent_path();
    const bool has_upstream = !up_dir.empty() && up_dir != ep_dir;

    const std::string ep_max_speed = read_sysfs_line(ep_dir / "max_link_speed");
    const std::string ep_cur_speed = read_sysfs_line(ep_dir / "current_link_speed");
    const std::string ep_cur_width = read_sysfs_line(ep_dir / "current_link_width");
    const std::string ep_max_width = read_sysfs_line(ep_dir / "max_link_width");
    const std::string up_max_speed = has_upstream ? read_sysfs_line(up_dir / "max_link_speed") : std::string{};
    const std::string up_cur_width = has_upstream ? read_sysfs_line(up_dir / "current_link_width") : std::string{};
    const std::string up_max_width = has_upstream ? read_sysfs_line(up_dir / "max_link_width") : std::string{};

    sample = resolve_pcie_link_capability(
        ep_max_speed, up_max_speed, ep_cur_speed, ep_cur_width, up_cur_width, ep_max_width, up_max_width);
    return sample;
}
#endif
}  // namespace

bool cuda_is_healthy() {
    return g_fatal_cuda_err.load(std::memory_order_acquire) == 0;
}

std::string cuda_fatal_error_message() {
    const int code = g_fatal_cuda_err.load(std::memory_order_acquire);
    if (code == 0) return {};
    return std::string("sticky fatal CUDA error: ") + cudaGetErrorString(static_cast<cudaError_t>(code));
}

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
    out.pcie_ep_max_gen = 0;
    out.pcie_up_max_gen = 0;
    out.pcie_cur_gen = 0;
    {
#ifdef _WIN32
        const PcieLinkSample link = query_pcie_link_nvml_win32(device_id);
#else
        const PcieLinkSample link = query_pcie_link_sysfs(device_id);
#endif
        out.pcie_gen = link.effective_gen;
        out.pcie_width = link.effective_width;
        out.pcie_ep_max_gen = link.endpoint_max_gen;
        out.pcie_up_max_gen = link.upstream_max_gen;
        out.pcie_cur_gen = link.endpoint_cur_gen;
    }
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

uint64_t compute_wddm_pin_ceiling(uint64_t total_ram_bytes, uint64_t reserve_bytes) {
    const uint64_t quota = total_ram_bytes / 2;
    return quota > reserve_bytes ? quota - reserve_bytes : 0;
}

static uint64_t pin_mem_available(uint64_t& max_pin_bytes) {
    const auto info = query_host_mem_info();
#ifdef _WIN32
    if (max_pin_bytes == UINT64_MAX) {
        max_pin_bytes = compute_wddm_pin_ceiling(info.total_bytes);
    }
#endif
    return info.available_bytes;
}

size_t PinnedArena::slabs_to_keep_after_failure(const std::vector<RegisteredSlab>& slabs) {
    constexpr uint64_t kPostFailurePinReserveBytes = 256ull << 20;
    uint64_t remaining = kPostFailurePinReserveBytes;
    size_t keep = slabs.size();
    while (keep > 0 && remaining > 0) {
        remaining -= std::min(remaining, slabs[--keep].bytes);
    }
    return keep;
}

bool PinnedArena::unwind_failed_pin(std::string& err) {
    const size_t keep = slabs_to_keep_after_failure(registered_slabs_);
    while (registered_slabs_.size() > keep) {
        const auto& slab = registered_slabs_.back();
        if (!check_cuda(cudaHostUnregister(host_base_ + slab.offset), "cudaHostUnregister(reserve)", err)) {
            return false;
        }
        pinned_bytes_ = slab.offset;
        registered_slabs_.pop_back();
    }
    // Both registration loops publish the final flags and slab stride after unwinding.
    return true;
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
#if CUDART_VERSION >= 13040
    return 2;  // Batch + PreferOverlapWithCompute hint on CUDA 13.4+
#else
    return 1;  // Plain batch on CUDA 13.0..13.3
#endif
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

#if defined(_WIN32)
    // Avoid asynchronous batch-copy failures with registered host memory.
    if (!registered_slabs_.empty()) {
        return fallback_individual();
    }
#endif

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
    }

    const uint64_t mem_avail = pin_mem_available(eff_max_pin);
    const PartialPinPlan plan = compute_partial_pin_plan(capacity_bytes, mem_avail, eff_headroom, eff_slab, eff_max_pin);

    // Stage 5A + Phase 3 zero-cliff partial 2 MiB THP pinning:
    // On large host arenas (>= 4 MiB), allocate ONE contiguous 2 MiB THP-backed buffer and register either
    // the entire arena (when it fits) or as many contiguous 2 MiB-aligned slabs (default 512 MiB) as safely
    // fit leaving ~2.5 GiB OS headroom!
    const bool disable_thp_pin = (std::getenv("EXTENSA_DISABLE_THP_PIN") != nullptr &&
                                  std::atoi(std::getenv("EXTENSA_DISABLE_THP_PIN")) != 0);
    const bool want_thp = cpu_thp_enabled();
    if (!disable_thp_pin && capacity_bytes >= (4ull << 20)) {
        const uint64_t aligned_cap = plan.total_bytes;
        void* p = compat::aligned_alloc_bytes(2ull << 20, aligned_cap);
        if (p != nullptr) {
            if (want_thp) {
                compat::advise_hugepage(p, aligned_cap);
            } else {
#if !defined(_WIN32) && defined(MADV_NOHUGEPAGE)
                (void) ::madvise(p, static_cast<size_t>(aligned_cap), MADV_NOHUGEPAGE);
#endif
            }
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
                        if (!unwind_failed_pin(err)) return false;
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
    constexpr uint64_t kThpFallback = 2ull << 20;
    const uint64_t fallback_cap = (want_thp && capacity_bytes >= kThpFallback)
                                      ? align_up(capacity_bytes, kThpFallback)
                                      : capacity_bytes;
    void* p = compat::aligned_alloc_bytes(kThpFallback, fallback_cap);
    if (p == nullptr) {
        p = compat::aligned_alloc_bytes(4096, capacity_bytes);
        if (p == nullptr) {
            err = "aligned_alloc_bytes failed for host expert arena (" + std::to_string(capacity_bytes >> 20) + " MiB)";
            return false;
        }
    } else {
        capacity_bytes = fallback_cap;
        if (want_thp) {
            compat::advise_hugepage(p, capacity_bytes);
        } else {
#if !defined(_WIN32) && defined(MADV_NOHUGEPAGE)
            (void) ::madvise(p, static_cast<size_t>(capacity_bytes), MADV_NOHUGEPAGE);
#endif
        }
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

bool PinnedArena::transfer_unregistered_to(PinnedArena& dst) {
    // cudaHostAlloc and mmap have different deleters. Neither may enter the sleep cache.
    if (!host_base_ || dst.host_base_ || file_backed_ || (pinned_ && !registered_)) return false;
    if (registered_ && registered_slabs_.empty()) return false;
    // Pop successes so a failed detach leaves only outstanding slabs for release().
    while (!registered_slabs_.empty()) {
        if (cudaHostUnregister(host_base_ + registered_slabs_.back().offset) != cudaSuccess) return false;
        registered_slabs_.pop_back();
    }
    registered_ = pinned_ = false;
    dev_base_ = nullptr;
    pinned_bytes_ = slab_bytes_ = 0;
    std::swap(host_base_, dst.host_base_);
    std::swap(capacity_, dst.capacity_);
    std::swap(pre_fault_mem_avail_, dst.pre_fault_mem_avail_);
    return true;
}

bool PinnedArena::reserve_thp_host(uint64_t capacity_bytes, std::string& err) {
    release();
    if (capacity_bytes == 0) return true;
    constexpr uint64_t kThp = 2ull << 20;
    const bool want_thp = cpu_thp_enabled();
    const bool thp_eligible = (capacity_bytes >= (4ull << 20));
    const uint64_t aligned_cap = thp_eligible ? align_up(capacity_bytes, kThp) : align_up(capacity_bytes, 4096);
    pre_fault_mem_avail_ = query_host_mem_available();

    void* p = nullptr;
    if (thp_eligible) {
        p = compat::aligned_alloc_bytes(kThp, aligned_cap);
        if (p != nullptr) {
            if (want_thp) {
                compat::advise_hugepage(p, aligned_cap);
            } else {
#if !defined(_WIN32) && defined(MADV_NOHUGEPAGE)
                (void) ::madvise(p, static_cast<size_t>(aligned_cap), MADV_NOHUGEPAGE);
#endif
            }
        }
    }
    if (p == nullptr) {
        p = compat::aligned_alloc_bytes(4096, aligned_cap);
        if (p == nullptr) {
            err = "aligned_alloc_bytes failed for host expert arena (" + std::to_string(aligned_cap >> 20) + " MiB)";
            return false;
        }
    }
    host_base_ = static_cast<uint8_t*>(p);
    dev_base_ = nullptr;
    capacity_ = aligned_cap;
    pinned_bytes_ = 0;
    slab_bytes_ = 0;
    registered_slabs_.clear();
    pinned_ = false;
    registered_ = false;
    file_backed_ = false;
    return true;
}

bool PinnedArena::finalize_thp_pin(bool gpu_mapped,
                                   std::string& err,
                                   uint64_t ram_headroom_bytes,
                                   uint64_t max_pin_bytes,
                                   uint64_t slab_bytes,
                                   bool already_populated) {
    if (host_base_ == nullptr || capacity_ == 0 || file_backed_ || registered_ || pinned_) {
        return true;
    }
    const bool disable_thp_pin = (std::getenv("EXTENSA_DISABLE_THP_PIN") != nullptr &&
                                  std::atoi(std::getenv("EXTENSA_DISABLE_THP_PIN")) != 0);
    if (disable_thp_pin || capacity_ < (4ull << 20)) {
        return true;
    }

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
    }

    const uint64_t post_avail = pin_mem_available(eff_max_pin);
    uint64_t eff_avail = post_avail;
    if (already_populated) {
        const uint64_t credited = (post_avail > UINT64_MAX - capacity_) ? UINT64_MAX : (post_avail + capacity_);
        eff_avail = (pre_fault_mem_avail_ > 0) ? std::min(pre_fault_mem_avail_, credited) : credited;
    }
    const PartialPinPlan plan = compute_partial_pin_plan(capacity_, eff_avail, eff_headroom, eff_slab, eff_max_pin);
    if (plan.target_pin_bytes == 0) {
        return true;
    }

    bool already_faulted = already_populated;
    if (plan.target_pin_bytes >= capacity_) {
        if (!already_faulted) {
            fault_thp_range(host_base_, capacity_);
            already_faulted = true;
        }
        const unsigned int rflags = gpu_mapped ? cudaHostRegisterMapped : cudaHostRegisterDefault;
        if (cudaHostRegister(host_base_, capacity_, rflags) == cudaSuccess) {
            registered_slabs_.push_back(RegisteredSlab{0, capacity_});
            slab_bytes_ = capacity_;
            pinned_bytes_ = capacity_;
            pinned_ = true;
            registered_ = true;
            if (gpu_mapped) {
                void* dp = nullptr;
                if (cudaHostGetDevicePointer(&dp, host_base_, 0) == cudaSuccess) {
                    dev_base_ = static_cast<uint8_t*>(dp);
                }
            }
            return true;
        }
        (void) cudaGetLastError();
    }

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
            if (!unwind_failed_pin(err)) return false;
            break;
        }
    }
    if (pinned_bytes_ > 0) {
        slab_bytes_ = uniform_slabs ? plan.slab_bytes : 0ull;
        registered_ = true;
        pinned_ = (pinned_bytes_ >= capacity_);
    }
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
    if (p == MAP_FAILED) {
        ::close(fd);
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
    file_fd_ = fd;
    file_offset_ = file_offset;
    return true;
}

void PinnedArena::advise_willneed(uint64_t offset, uint64_t bytes) const {
    if (!file_backed_ || host_base_ == nullptr || bytes == 0 || offset >= capacity_) return;
    static const uint64_t page_mask = []() -> uint64_t {
        const long ps = ::sysconf(_SC_PAGESIZE);
        return (ps > 0 && (ps & (ps - 1)) == 0) ? (static_cast<uint64_t>(ps) - 1ull) : 4095ull;
    }();
    const uint64_t begin = offset & ~page_mask;
    const uint64_t end = offset + std::min(bytes, capacity_ - offset);
    (void) ::madvise(host_base_ + begin, end - begin, MADV_WILLNEED);
}

bool PinnedArena::is_range_resident(uint64_t offset, uint64_t bytes) const {
    if (!file_backed_) return true;
    if (host_base_ == nullptr || bytes == 0 || offset >= capacity_) return false;
    static const uint64_t page_size = []() -> uint64_t {
        const long ps = ::sysconf(_SC_PAGESIZE);
        return (ps > 0 && (ps & (ps - 1)) == 0) ? static_cast<uint64_t>(ps) : 4096ull;
    }();
    const uint64_t page_mask = page_size - 1ull;
    const uint64_t begin = offset & ~page_mask;
    const uint64_t end = align_up(offset + std::min(bytes, capacity_ - offset), page_size);
    const uint64_t n_pages = (end - begin) / page_size;
    if (n_pages == 0ull) return true;
    constexpr size_t kStackPages = 512u;
    unsigned char stack_vec[kStackPages];
    std::vector<unsigned char> heap_vec;
    unsigned char* vec = stack_vec;
    if (n_pages > kStackPages) {
        heap_vec.resize(static_cast<size_t>(n_pages));
        vec = heap_vec.data();
    }
    if (::mincore(host_base_ + begin, static_cast<size_t>(end - begin), vec) != 0) {
        return false;
    }
    for (uint64_t i = 0; i < n_pages; ++i) {
        if ((vec[i] & 1u) == 0u) return false;
    }
    return true;
}

void PinnedArena::advise_willneed_if_cold(uint64_t offset, uint64_t bytes) const {
    if (!file_backed_ || host_base_ == nullptr || bytes == 0 || offset >= capacity_) return;
    if (is_range_resident(offset, bytes)) return;
    advise_willneed(offset, bytes);
}

void PinnedArena::advise_dontneed(uint64_t offset, uint64_t bytes) const {
    if (!file_backed_ || host_base_ == nullptr || bytes == 0 || offset >= capacity_) return;
    static const uint64_t page_size = []() -> uint64_t {
        const long ps = ::sysconf(_SC_PAGESIZE);
        return (ps > 0 && (ps & (ps - 1)) == 0) ? static_cast<uint64_t>(ps) : 4096ull;
    }();
    const uint64_t page_mask = page_size - 1ull;
    const uint64_t begin = offset & ~page_mask;
    const uint64_t end = offset + std::min(bytes, capacity_ - offset);
    const uint64_t len = end - begin;
    if (len == 0ull) return;
    // Drop process PTEs first, then advise kernel page cache eviction on the backing file range.
    (void) ::madvise(host_base_ + begin, static_cast<size_t>(len), MADV_DONTNEED);
    if (file_fd_ >= 0) {
        (void) ::posix_fadvise(file_fd_, static_cast<off_t>(file_offset_ + begin),
                               static_cast<off_t>(len), POSIX_FADV_DONTNEED);
    }
}
#else
bool PinnedArena::init_file_backed(const std::string& path, uint64_t, uint64_t, MapAdvice, std::string& err) {
    release();
    err = "--expert-store mmap is not supported on Windows yet (cannot map " + path + ")";
    return false;
}

void PinnedArena::advise_willneed(uint64_t, uint64_t) const {}
void PinnedArena::advise_willneed_if_cold(uint64_t, uint64_t) const {}
void PinnedArena::advise_dontneed(uint64_t, uint64_t) const {}
bool PinnedArena::is_range_resident(uint64_t, uint64_t) const { return true; }
#endif

bool PinnedArena::apply_cpu_thp(bool enable) const {
    if (file_backed_ || host_base_ == nullptr || capacity_ == 0u) return false;
#if !defined(_WIN32) && defined(MADV_HUGEPAGE)
    const int advice = enable ? MADV_HUGEPAGE
#ifdef MADV_NOHUGEPAGE
                              : MADV_NOHUGEPAGE;
#else
                              : MADV_NORMAL;
#endif
    return ::madvise(host_base_, static_cast<size_t>(capacity_), advice) == 0;
#else
    (void) enable;
    return false;
#endif
}

void PinnedArena::release() {
    if (host_base_ != nullptr) {
        if (file_backed_) {
#ifndef _WIN32
            (void) ::munmap(host_base_, capacity_);
            if (file_fd_ >= 0) {
                ::close(file_fd_);
                file_fd_ = -1;
            }
            file_offset_ = 0;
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
    pre_fault_mem_avail_ = 0;
    registered_slabs_.clear();
    pinned_ = false;
    registered_ = false;
    file_backed_ = false;
}

uint64_t PinnedArena::release_trailing_pinned_slabs(uint64_t want_release_bytes,
                                                    uint64_t min_keep_pinned_bytes) {
    if (host_base_ == nullptr || file_backed_ || registered_slabs_.empty() || want_release_bytes == 0) {
        return 0;
    }
    uint64_t released = 0;
    bool synced = false;
    while (released < want_release_bytes && !registered_slabs_.empty()) {
        const auto s = registered_slabs_.back();
        // Only release a contiguous suffix so [0, pinned_bytes_) stays a contiguous pinned prefix.
        if (s.offset + s.bytes != pinned_bytes_) break;
        if (s.offset < min_keep_pinned_bytes) break;
        if (!synced) {
            (void) cudaStreamSynchronize(nullptr);
            synced = true;
        }
        (void) cudaHostUnregister(host_base_ + s.offset);
        registered_slabs_.pop_back();
        pinned_bytes_ = s.offset;
        released += s.bytes;
    }
    if (released > 0) {
        slab_bytes_ = 0;  // use generic slab-boundary scan in copy_h2d/copy_h2d_async
        dev_base_ = nullptr;
        pinned_ = (pinned_bytes_ >= capacity_ && pinned_bytes_ > 0);
        if (registered_slabs_.empty()) {
            // All slabs unpinned: host_base_ came from compat::aligned_alloc_bytes, not cudaHostAlloc.
            registered_ = false;
        }
    }
    return released;
}

uint64_t PinnedArena::restore_trailing_pinned_slabs(uint64_t target_pin_bytes) {
    if (host_base_ == nullptr || file_backed_ || pinned_ || !registered_ || registered_slabs_.empty()) {
        return 0;
    }
    constexpr uint64_t kThp = 2ull << 20;
    const uint64_t target = std::min(target_pin_bytes, capacity_) & ~(kThp - 1ull);
    if (target <= pinned_bytes_) return 0;
    const auto last = registered_slabs_.back();
    if (last.offset + last.bytes != pinned_bytes_) return 0;

    (void) cudaStreamSynchronize(nullptr);
    uint64_t restored = 0;
    uint64_t off = pinned_bytes_;
    while (off < target) {
        uint64_t len = std::min<uint64_t>(512ull << 20, target - off) & ~(kThp - 1ull);
        if (len < kThp) break;
        if (cudaHostRegister(host_base_ + off, len, cudaHostRegisterDefault) != cudaSuccess) {
            (void) cudaGetLastError();
            break;
        }
        registered_slabs_.push_back(RegisteredSlab{off, len});
        off += len;
        pinned_bytes_ = off;
        restored += len;
    }
    if (restored > 0) {
        slab_bytes_ = 0;
        dev_base_ = nullptr;
        registered_ = true;
        pinned_ = (pinned_bytes_ >= capacity_);
    }
    return restored;
}

bool cuda_copy_h2d(void* dst_dev, const void* src_host, uint64_t bytes, std::string& err) {
    if (!check_cuda(cudaMemcpy(dst_dev, src_host, bytes, cudaMemcpyHostToDevice), "cudaMemcpy(H2D)", err)) {
        return false;
    }
    // Pageable H2D cudaMemcpy returns once the host bytes reach the driver's pinned staging buffer,
    // before the DMA on stream 0 completes on the device (even well above 64 KiB on CUDA 12/13).
    // Sync stream 0 unconditionally so subsequent kernels on cudaStreamNonBlocking streams see the data.
    return check_cuda(cudaStreamSynchronize(nullptr), "cudaStreamSynchronize(H2D)", err);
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
    const auto s = static_cast<cudaStream_t>(stream);
    if (ops::cpu_low_power_cuda_wait_enabled()) {
        const uint64_t timeout_ms = cuda_wait_timeout_ms();
        const auto t0 = (timeout_ms > 0u) ? std::chrono::steady_clock::now()
                                          : std::chrono::steady_clock::time_point{};
        uint32_t poll_iter = 0u;
        while (true) {
            const cudaError_t st = cudaStreamQuery(s);
            if (st == cudaSuccess) return true;
            if (st != cudaErrorNotReady) {
                return check_cuda(st, "cudaStreamQuery", err);
            }
            if (timeout_ms > 0u && (poll_iter & 1023u) == 1023u) {
                const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t0).count();
                if (static_cast<uint64_t>(elapsed) >= timeout_ms) {
                    g_fatal_cuda_err.store(static_cast<int>(cudaErrorLaunchTimeout), std::memory_order_release);
                    err = "cudaStreamQuery WaitPkg sync timed out after " + std::to_string(timeout_ms) + " ms";
                    return false;
                }
            }
            ops::cpu_low_power_cuda_wait_step(poll_iter++);
        }
    }
    return check_cuda(cudaStreamSynchronize(s), "cudaStreamSynchronize", err);
}

void set_host_pin_pressure_callback(HostPinPressureCallback cb, void* ctx) {
    g_host_pin_pressure_ctx.store(ctx, std::memory_order_release);
    g_host_pin_pressure_cb.store(cb, std::memory_order_release);
}

bool cuda_alloc_pinned_small(void*& out_host, uint64_t bytes, std::string& err, bool* out_oom) {
    void* ptr = nullptr;
    cudaError_t status = cudaSuccess;
    for (int attempt = 0; ; ++attempt) {
        ptr = nullptr;
        status = cudaHostAlloc(&ptr, bytes, cudaHostAllocDefault);
        if (status == cudaSuccess) break;
        if (status != cudaErrorMemoryAllocation) break;
        (void) cudaGetLastError();
        const HostPinPressureCallback cb = g_host_pin_pressure_cb.load(std::memory_order_acquire);
        void* ctx = g_host_pin_pressure_ctx.load(std::memory_order_acquire);
        if (cb == nullptr || attempt >= 8) break;
        if (cb(bytes + (128ull << 20), ctx) == 0) break;
    }
    out_host = status == cudaSuccess ? ptr : nullptr;
    const bool oom = status == cudaErrorMemoryAllocation;
    if (out_oom) *out_oom = oom;
    if (oom) (void) cudaGetLastError();
    return check_cuda(status, "cudaHostAlloc(small)", err);
}

bool cuda_alloc_pinned_mapped(void*& out_host, void*& out_dev, uint64_t bytes, std::string& err) {
    out_host = nullptr;
    out_dev = nullptr;
    cudaError_t hs = cudaSuccess;
    for (int attempt = 0; ; ++attempt) {
        out_host = nullptr;
        hs = cudaHostAlloc(&out_host, bytes, cudaHostAllocMapped);
        if (hs == cudaSuccess && out_host != nullptr) break;
        out_host = nullptr;
        if (hs != cudaErrorMemoryAllocation) break;
        (void) cudaGetLastError();
        const HostPinPressureCallback cb = g_host_pin_pressure_cb.load(std::memory_order_acquire);
        void* ctx = g_host_pin_pressure_ctx.load(std::memory_order_acquire);
        if (cb == nullptr || attempt >= 16) break;
        if (cb(bytes + (256ull << 20), ctx) == 0) break;
    }
    if (hs != cudaSuccess || out_host == nullptr) {
        if (hs != cudaSuccess) (void) cudaGetLastError();
        err = std::string("cudaHostAlloc(mapped) failed: ") + cudaGetErrorString(hs);
        return false;
    }
    if (!check_cuda(cudaHostGetDevicePointer(&out_dev, out_host, 0), "cudaHostGetDevicePointer", err)) {
        cudaFreeHost(out_host);
        out_host = nullptr;
        out_dev = nullptr;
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

bool cuda_event_record_external(void* event, void* stream, std::string& err) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11010
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &cap_st) == cudaSuccess &&
        cap_st == cudaStreamCaptureStatusActive) {
        return check_cuda(cudaEventRecordWithFlags(static_cast<cudaEvent_t>(event),
                                                   static_cast<cudaStream_t>(stream),
                                                   cudaEventRecordExternal),
                          "cudaEventRecordWithFlags(External)", err);
    }
#endif
    return check_cuda(cudaEventRecord(static_cast<cudaEvent_t>(event), static_cast<cudaStream_t>(stream)),
                      "cudaEventRecord", err);
}

bool cuda_event_sync(void* event, std::string& err) {
    const auto ev = static_cast<cudaEvent_t>(event);
    if (ops::cpu_low_power_cuda_wait_enabled()) {
        const uint64_t timeout_ms = cuda_wait_timeout_ms();
        const auto t0 = (timeout_ms > 0u) ? std::chrono::steady_clock::now()
                                          : std::chrono::steady_clock::time_point{};
        uint32_t poll_iter = 0u;
        while (true) {
            const cudaError_t st = cudaEventQuery(ev);
            if (st == cudaSuccess) return true;
            if (st != cudaErrorNotReady) {
                return check_cuda(st, "cudaEventQuery", err);
            }
            if (timeout_ms > 0u && (poll_iter & 1023u) == 1023u) {
                const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t0).count();
                if (static_cast<uint64_t>(elapsed) >= timeout_ms) {
                    g_fatal_cuda_err.store(static_cast<int>(cudaErrorLaunchTimeout), std::memory_order_release);
                    err = "cudaEventQuery WaitPkg sync timed out after " + std::to_string(timeout_ms) + " ms";
                    return false;
                }
            }
            ops::cpu_low_power_cuda_wait_step(poll_iter++);
        }
    }
    return check_cuda(cudaEventSynchronize(ev), "cudaEventSynchronize", err);
}

bool cuda_event_query_ready(void* event) {
    return cudaEventQuery(static_cast<cudaEvent_t>(event)) == cudaSuccess;
}

float cuda_event_elapsed_ms(void* start_ev, void* end_ev) {
    float ms = 0.0f;
    std::string ignored_err;
    (void) cuda_event_sync(end_ev, ignored_err);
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

bool cuda_stream_recover_capture(void* stream, std::string& err) {
    // Consume the failed capture's last-error slot before an eager kernel checks it.
    const cudaError_t pending = cudaGetLastError();
    if (is_fatal_cuda_error(pending)) return check_cuda(pending, "cudaGetLastError", err);
    if (!cuda_is_healthy()) {
        err = cuda_fatal_error_message();
        return false;
    }
    cudaStreamCaptureStatus status{};
    if (!check_cuda(cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &status),
                    "cudaStreamIsCapturing", err)) return false;
    if (status != cudaStreamCaptureStatusNone) {
        err = "Cannot run eager tail while stream capture is active or invalidated";
        return false;
    }
    return cuda_stream_sync(stream, err);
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

namespace {
bool get_graph_leaf_nodes(cudaGraph_t graph, std::vector<cudaGraphNode_t>& out_leaves, std::string& err) {
    out_leaves.clear();
    size_t num_nodes = 0;
    if (!check_cuda(cudaGraphGetNodes(graph, nullptr, &num_nodes), "cudaGraphGetNodes(count)", err)) return false;
    if (num_nodes == 0) return true;
    std::vector<cudaGraphNode_t> nodes(num_nodes);
    if (!check_cuda(cudaGraphGetNodes(graph, nodes.data(), &num_nodes), "cudaGraphGetNodes", err)) return false;
    for (size_t i = 0; i < num_nodes; ++i) {
        size_t num_dep = 0;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000
        if (!check_cuda(cudaGraphNodeGetDependentNodes(nodes[i], nullptr, nullptr, &num_dep),
                        "cudaGraphNodeGetDependentNodes", err)) {
            return false;
        }
#else
        if (!check_cuda(cudaGraphNodeGetDependentNodes(nodes[i], nullptr, &num_dep),
                        "cudaGraphNodeGetDependentNodes", err)) {
            return false;
        }
#endif
        if (num_dep == 0) {
            out_leaves.push_back(nodes[i]);
        }
    }
    return true;
}

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
__global__ void cuda_graph_set_cond_from_u32_kernel(cudaGraphConditionalHandle handle,
                                                    const uint32_t* __restrict__ flag_u32) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    if (threadIdx.x == 0u && blockIdx.x == 0u) {
        const unsigned int v = (flag_u32 != nullptr && *flag_u32 != 0u) ? 1u : 0u;
        cudaGraphSetConditional(handle, v);
    }
#else
    (void) handle;
    (void) flag_u32;
#endif
}
#endif
}  // namespace

bool cuda_graph_conditionals_supported() {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    int dev = 0;
    int cc_major = 0;
    int drv_ver = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
    if (cudaDriverGetVersion(&drv_ver) != cudaSuccess) return false;
    return (cc_major >= 7 && drv_ver >= 12080);
#else
    return false;
#endif
}

bool cuda_graph_create(void*& out_graph, std::string& err) {
    out_graph = nullptr;
    cudaGraph_t g = nullptr;
    if (!check_cuda(cudaGraphCreate(&g, 0), "cudaGraphCreate", err)) return false;
    out_graph = static_cast<void*>(g);
    return true;
}

void cuda_graph_destroy(void* graph) {
    if (graph != nullptr) {
        cudaGraphDestroy(static_cast<cudaGraph_t>(graph));
    }
}

bool cuda_graph_instantiate(void* graph, void*& out_graph_exec, std::string& err) {
    out_graph_exec = nullptr;
    cudaGraphExec_t exec = nullptr;
    if (!check_cuda(cudaGraphInstantiate(&exec, static_cast<cudaGraph_t>(graph), nullptr, nullptr, 0),
                    "cudaGraphInstantiate", err)) {
        return false;
    }
    out_graph_exec = static_cast<void*>(exec);
    return true;
}

bool cuda_stream_begin_capture_to_graph(void* stream, void* graph, std::string& err) {
    auto g = static_cast<cudaGraph_t>(graph);
    std::vector<cudaGraphNode_t> leaves;
    if (!get_graph_leaf_nodes(g, leaves, err)) return false;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12030
    return check_cuda(cudaStreamBeginCaptureToGraph(static_cast<cudaStream_t>(stream),
                                                    g,
                                                    leaves.empty() ? nullptr : leaves.data(),
                                                    nullptr,
                                                    leaves.size(),
                                                    cudaStreamCaptureModeRelaxed),
                      "cudaStreamBeginCaptureToGraph", err);
#else
    (void) stream;
    (void) leaves;
    err = "cudaStreamBeginCaptureToGraph requires CUDA >= 12.3";
    return false;
#endif
}

bool cuda_stream_end_capture_to_graph(void* stream, std::string& err) {
    cudaGraph_t dummy = nullptr;
    return check_cuda(cudaStreamEndCapture(static_cast<cudaStream_t>(stream), &dummy),
                      "cudaStreamEndCapture(toGraph)", err);
}

bool cuda_graph_add_if_node(void* graph,
                            const uint32_t* flag_u32_dev,
                            bool want_else,
                            void*& out_if_graph,
                            void*& out_else_graph,
                            std::string& err) {
    out_if_graph = nullptr;
    out_else_graph = nullptr;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    if (!cuda_graph_conditionals_supported()) {
        err = "CUDA conditional graph nodes not supported on this device/driver";
        return false;
    }
    auto g = static_cast<cudaGraph_t>(graph);
    std::vector<cudaGraphNode_t> leaves;
    if (!get_graph_leaf_nodes(g, leaves, err)) return false;

    cudaGraphConditionalHandle handle{};
    if (!check_cuda(cudaGraphConditionalHandleCreate(&handle, g, 0u, cudaGraphCondAssignDefault),
                    "cudaGraphConditionalHandleCreate", err)) {
        return false;
    }

    const uint32_t* flag_arg = flag_u32_dev;
    void* kparams[2] = {&handle, &flag_arg};
    cudaKernelNodeParams kp{};
    kp.func = reinterpret_cast<void*>(cuda_graph_set_cond_from_u32_kernel);
    kp.gridDim = dim3(1u);
    kp.blockDim = dim3(1u);
    kp.sharedMemBytes = 0u;
    kp.kernelParams = kparams;
    kp.extra = nullptr;

    cudaGraphNode_t set_node = nullptr;
    if (!check_cuda(cudaGraphAddKernelNode(&set_node,
                                           g,
                                           leaves.empty() ? nullptr : leaves.data(),
                                           leaves.size(),
                                           &kp),
                    "cudaGraphAddKernelNode(set_cond)", err)) {
        return false;
    }

    cudaGraphNodeParams cnp{};
    cnp.type = cudaGraphNodeTypeConditional;
    cnp.conditional.handle = handle;
    cnp.conditional.type = cudaGraphCondTypeIf;
    cnp.conditional.size = want_else ? 2u : 1u;
    // cnp{} already zeroes ctx on toolkits that expose it. CUDA 13.0 lacks this field.

    cudaGraphNode_t cond_node = nullptr;
#if CUDART_VERSION >= 13000
    if (!check_cuda(cudaGraphAddNode(&cond_node, g, &set_node, nullptr, 1, &cnp),
                    "cudaGraphAddNode(ConditionalIf)", err)) {
        return false;
    }
#else
    if (!check_cuda(cudaGraphAddNode(&cond_node, g, &set_node, 1, &cnp),
                    "cudaGraphAddNode(ConditionalIf)", err)) {
        return false;
    }
#endif
    if (cnp.conditional.phGraph_out == nullptr) {
        err = "cudaGraphAddNode(ConditionalIf) returned null phGraph_out";
        return false;
    }
    out_if_graph = static_cast<void*>(cnp.conditional.phGraph_out[0]);
    if (want_else) {
        out_else_graph = static_cast<void*>(cnp.conditional.phGraph_out[1]);
    }
    return true;
#else
    (void) graph;
    (void) flag_u32_dev;
    (void) want_else;
    err = "CUDA conditional graph nodes require CUDA >= 12.8";
    return false;
#endif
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

bool cuda_device_reset() {
    const auto sync = cudaDeviceSynchronize();
    const auto reset = cudaDeviceReset();
    return sync == cudaSuccess && reset == cudaSuccess;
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

namespace {
std::atomic<int> g_cpu_thp_override{-1};  // <0: env/default, 0: off, >0: on
}  // namespace

bool cpu_thp_enabled() {
    const int ov = g_cpu_thp_override.load(std::memory_order_relaxed);
    if (ov == 0) return false;
    if (ov > 0) return true;
    if (const char* env = std::getenv("EXTENSA_CPU_THP"); env != nullptr && env[0] != '\0') {
        return std::atoi(env) != 0;
    }
    return true;  // Default ON (2 MiB Transparent Hugepages on CPU MoE expert arena)
}

void cpu_thp_set_override(int mode) {
    g_cpu_thp_override.store(mode, std::memory_order_relaxed);
}

}  // namespace extensa
