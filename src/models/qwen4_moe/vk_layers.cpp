#include "extensa/models/qwen4_moe/vk_layers.hpp"

#ifdef ENABLE_EXPERIMENTAL_VK_IGPU

#include "extensa/core/assert.hpp"
#include "extensa/core/io_uring_store.hpp"
#include "extensa/core/win_compat.hpp"
#include "extensa/models/qwen4_moe/lora.hpp"
#include "extensa/models/qwen4_moe/shape.hpp"
#include "../../ops/vk_api.hpp"
#include "vk_layers_spv.hpp"
#include "vk_read_ahead.hpp"

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <numbers>
#include <numeric>

namespace extensa::models::qwen4_moe {
using namespace ops::vk;
namespace {

using S = Qwen4A3BShape;
using Gpu = ops::VkIgpuNvfp4;
constexpr uint32_t B = VkLayers::kMaxBatch, W = VkLayers::kMaxWindow, H = S::kHiddenSize, R = S::kHcStreamDim;
constexpr uint32_t kGemmRows = 8, kGemmTokens = 8;       // outputs of one workgroup, as in gemm_*.comp
constexpr uint32_t kExpertBatch = 512;                   // tokens per pass of the routed experts, as in moe_plan.comp
constexpr uint32_t kLogitRows = 16;                      // tokens per pass of the output head
constexpr uint32_t kHeadTile = 8192;                     // lm_head rows per Q6 matrix
constexpr uint32_t kStagingSlots = 64;                   // experts copied by one or two submissions
constexpr uint32_t kStreamTokens = kStagingSlots / S::kTopK;  // longest window that runs as one stream
constexpr uint32_t kCopyBatches = 64;                    // submissions that may wait on the second queue
constexpr uint64_t kUnsent = UINT64_MAX;                 // time of a copy that waits for send_saves()
constexpr uint32_t kRamPoolSlots = 512;                 // experts per host memory buffer
constexpr uint64_t kReserveLeft = 2ull << 30;           // what the other programs can still reserve after us
constexpr uint32_t kUnrouted = 0xdead0000u;              // expert ID that the router never returns
constexpr uint32_t kDraftRing = 4096, kDraftWindow = 2048;  // positions kept and attended by the drafter, as in df_common.glsl
constexpr double kCacheDecayLog2 = 0.05889368905356862;  // -log2(0.96) per token, as in the CUDA engine
constexpr uint32_t kCacheDecayTokens = 16;               // most tokens of decay per window
constexpr size_t kPoolBytes = 256ull << 20, kUploadBytes = W * ((R + H) * sizeof(float) + sizeof(RopePos3D));
constexpr uint32_t kVitBlocks = 27, kVitDim = 1152, kVitInter = 4304, kVitGroup = 4 * kVitDim;  // vision encoder, 2 x 2 patches per group
constexpr uint32_t kVitRope = 72, kVitGrid = 48, kVitTile = 2048;  // cosines and sines per patch, side of the learned positions, rows per pass
constexpr size_t kKvRowBytes = VkLayers::kKvRowBytes;
constexpr uint32_t kIndexBlocks = S::kIdxBudget / S::kIdxCompressRatio;  // most blocks one token attends to
constexpr size_t kPlanBytes = 32 + S::kNumExperts * 16 + kExpertBatch * S::kTopK * sizeof(uint32_t);  // Plan in nvfp4_common.glsl
static_assert(kExpertBatch == 512 && W % kExpertBatch == 0 && kExpertBatch % B == 0 && S::kNumExperts == 256);

constexpr VkFlags kIndirect = 0x2u, kIndirectRead = 0x1u;
constexpr VkFlags kCompute = 0x800u, kTransfer = 0x1000u, kHost = 0x4000u, kHostWrite = 0x4000u;
constexpr VkFlags kShaderRead = 0x20u, kShaderWrite = 0x40u, kCopyRead = 0x800u, kCopyWrite = 0x1000u,
                  kHostRead = 0x2000u;

struct Region {
    VkBuffer buf{0};
    uint64_t offset{0}, addr{0}, bytes{0};
    uint32_t cols{0};  // of a dense matrix kept in BF16, 0 for Q6

    // The rows from token `t` on, with `floats` values per token.
    Region from(uint32_t t, uint32_t floats) const {
        const uint64_t skip = uint64_t(t) * floats * sizeof(float);
        return {buf, offset + skip, addr + skip, bytes - skip, 0};
    }
};
constexpr uint32_t kRouteWords = sizeof(VkLayers::Route) / sizeof(float);

enum Pipe : uint32_t {
    kBf16, kRouter, kQ6, kRms, kQsaPrep, kQsaDecode, kGdnPrep, kGdnRecurrent, kGdnOutput, kExpertUp, kExpertDown,
    kSilu, kMix, kResidual, kSwiglu, kPlan, kShared, kPleGate, kPleConv, kQsaIndex, kQsaScore, kQsaSelect,
    kGemmQ6, kGemmQ6Small, kGemmBf16, kExpertUpGemm, kExpertDownGemm, kExpertCopy, kDfConv, kDfPrep, kDfAttention,
    kVitNorm, kVitPrep, kVitAttention, kVitGelu, kVitAdd, kPipes
};

// Push constants. Buffer addresses first, matching the VK_LAYER blocks.
struct Bf16Push { uint64_t x, y, w; uint32_t pairs, batch; };
struct Q6Push { uint64_t x, y, w; uint32_t batch, pad; };
struct RmsPush { uint64_t x, y, gain; float eps; uint32_t pad; };
struct GdnPush {
    uint64_t params, qkv, z, alpha, beta, y, history, recurrent, prepared, factors;
    uint32_t batch, flags;
    float eps;
    uint32_t pad;
};
struct QsaPush {
    uint64_t params, query_gate, key, value, result, prepared, kv;
    uint64_t index_qk, index_q, index_k, index_tail, scores, selected;
    uint32_t position;
    float eps;
    uint32_t batch, stride, keep_tail, first;
};
struct PlanPush { uint64_t routes, table, plan; uint32_t batch, up_groups, down_groups, pad; };
struct DfConvPush { uint64_t x, dyn, base, y; uint32_t side, add; };
struct DfPush {
    uint64_t params, q, kv, rotated, ring, result;
    uint32_t position, from, first_head;
    float eps;
};
struct VitPrepPush { uint64_t qkv, bias, turns, heads; uint32_t first, patches; };
struct VitAttentionPush { uint64_t heads, result; uint32_t patches, pad; };
struct VitGeluPush { uint64_t x, bias; uint32_t dim, exact; };
struct ConvPush { uint64_t norm, conv, gated, history, residual; uint32_t batch, flags; };
template <size_t N> using Addrs = std::array<uint64_t, N>;
constexpr uint32_t kPushBytes = 128;

// What expert_copy moves for one layer of a stream, written by the host while
// the GPU waits: experts to load, and evicted experts to save.
struct CopyList {
    std::array<uint32_t, 4> groups{};  // indirect dispatch size
    struct { uint64_t from, to; } experts[2 * kStagingSlots]{};
};
struct CopyPush { uint64_t list; uint32_t vectors, pad; };
constexpr uint32_t kCopyGroup = 128;  // vectors moved by one workgroup, as in expert_copy.comp

// Where one expert's six arrays live on disk. The scales are read up front.
struct ExpertFile {
    std::array<uint64_t, 6> offset{};
    std::array<uint32_t, 6> shard{};
    std::array<float, 3> scale{};
};
constexpr std::array<uint64_t, 6> kPartOff{S::kGateDataOff, S::kGateScaleOff, S::kUpDataOff,
                                           S::kUpScaleOff, S::kDownDataOff, S::kDownScaleOff};
constexpr std::array<uint32_t, 6> kPartBytes{uint32_t(S::kGateDataBytes), uint32_t(S::kGateScaleBytes),
                                             uint32_t(S::kUpDataBytes), uint32_t(S::kUpScaleBytes),
                                             uint32_t(S::kDownDataBytes), uint32_t(S::kDownScaleBytes)};

// An expert that left VRAM and waits in host memory, which the GPU can read.
struct RamSlot {
    Region region;
    uint8_t* host{nullptr};
    int32_t expert{-1};
    uint64_t saved{0};  // value of `copies_done` once the content is there
};

struct CacheSlot {
    Region region;
    int32_t expert{-1};  // layer * 256 + id
    uint64_t epoch{0};   // window that last needed it
};

struct HcRegions { Region norm, down, up, inject; };
struct Layer {
    bool loaded{false};
    HcRegions attn_hc, mlp_hc;
    Region qkv, z, out, in_a, in_b, params;  // attention. QSA uses qkv, in_a, in_b, out for Q, K, V, O.
    Region index;                            // projection to the QSA index queries and key
    Region kept_qkv, kept_prepared, kept_factors;  // with a drafter, inputs that commit a provisional window. QSA uses kept_qkv for the index.
    Region state, history;                   // GDN recurrence and convolution. QSA keeps pending index keys in history.
    std::vector<Region> kv;                  // QSA, one per bank: KV rows, then normalized index keys
    Region router, gate, up, down, scalar;
    Region ple_key, ple_value, ple_conv, ple_norm_key, ple_norm_query, ple_norm_conv, ple_history;
    std::array<const uint8_t*, S::kNumExperts> host{};
    std::array<uint64_t, S::kNumExperts> resident{};
    std::vector<ExpertFile> files;  // empty, or one entry per expert
    uint32_t residents{0};
    uint32_t len{0};
};

// The DFlash2 drafter. Its norms have plain gains, without the offset of one.
struct Drafter {
    struct Layer {
        Region q, kv, o, gate, up, down;
        Region conv[2], base[2], norm[2];  // for attention, then for the MLP
        Region params, ring, tap_kv;
    };
    bool loaded{false};
    std::array<Layer, VkLayers::kDraftLayers> layers;
    Region fc, tap_norm, norm, select;
    Region taps;  // [token, tap, H] of one window
    Region context, xn, x, dyn, y, q, kv, rotated, gate, up, hidden, features;
    uint32_t from{0}, to{0}, bank{0};  // positions in the rings, and the bank that holds the same sequence
};

// The vision encoder, without its matrices.
struct Vision {
    struct Block { Region norm[2], qkv, proj, fc1, fc2; };  // norms, then biases
    VkLayers::Reader read;  // empty until loaded
    std::array<Block, kVitBlocks> blocks;
    Region patch, norm, fc1;
    std::vector<float> fc2, positions;  // bias of the last matrix, and [grid, grid, 1152]
};

}  // namespace

struct VkLayers::Impl {
    Gpu* gpu{nullptr};
    Context ctx;
    float eps{0};
    double theta{0};
    uint32_t context{0};

    std::vector<GpuBuf> pools;
    uint64_t pool_used{0}, pool_addr{0}, vram{0};
    GpuBuf upload{}, readback{}, table{}, staging{}, copies{}, head_readback{};
    uint64_t table_addr{0}, staging_addr{0}, copies_addr{0};

    // Expert cache. Host writes to the address table happen only while no
    // submission is in flight, or while a stream waits for the host.
    std::vector<CacheSlot> cache;   // kStagingSlots more than `cache_limit`, so that loads need not wait for saves
    std::vector<uint32_t> cache_free, cache_freed;  // slots free now, and free once the moves being planned are done
    uint32_t cached{0}, cache_limit{0};             // experts in `cache`
    std::vector<int32_t> slot_of;   // per expert, -1 when not cached
    std::vector<double> score;      // log2 of the decayed use count, comparable across time
    std::vector<uint64_t> seen;     // last window that looked the expert up
    std::vector<uint64_t> uses;     // per expert, never decayed
    std::vector<uint32_t> expected;  // experts to preload, most used first
    size_t next_expected{0};
    // Buffers of `pools` that hold only slots of `cache`, which can be lent.
    // The slots of a lent one have no buffer.
    struct Shelf { size_t pool; uint32_t first, count; };
    std::vector<Shelf> shelves;
    std::vector<IoReadReq> reads;
    // The GPU guesses the experts of the next layer by running its router early.
    ReadAhead ahead;
    uint64_t guess_routes_at{0};  // in `readback`
    Region guess_mixed, guess_routes;
    GpuBuf guess_staging{};
    uint64_t guess_staging_addr{0};
    std::vector<std::string> shard_paths;
    IoUringStore disk;
    uint64_t epoch{0}, clock{0};
    CacheStats stats;

    // Second level of the expert cache, in host memory. An expert is in one of
    // the two levels at most.
    std::vector<GpuBuf> ram_pools;
    std::vector<RamSlot> ram;
    std::vector<int32_t> ram_of;                // expert -> index in `ram`, or -1
    std::vector<uint32_t> ram_free, ram_freed;  // free now, and free once the moves being planned are done
    struct Move { Region from, to; };
    std::vector<Move> moves;

    // With a second queue, evicted experts go to host memory in the background.
    // Until then their VRAM slots stay closed. Saves slow down loads that run at
    // the same time, so they leave when the first queue is about to wait for the
    // disk. Both semaphores are timelines that only the GPU advances.
    std::vector<Move> saves;       // not sent yet
    std::vector<uint32_t> saving;  // their places in `ram`
    std::vector<Move> loads;       // to run in the background during a disk read
    struct Leaving { uint64_t ready; uint32_t slot; };
    std::vector<Leaving> leaving;  // closed slots of `cache`, the first to open in front
    std::array<VkCommandBuffer, kCopyBatches> copy_cmds{};
    uint64_t work_done{0}, work_value{0};                 // submissions to the first queue: semaphore, and last value sent
    uint64_t copies_done{0}, copies_sent{0}, copies_seen{0};  // submissions to the second one: the same, and the last value known to be reached
    VkPipelineLayout layout{0};
    std::array<VkPipeline, kPipes> pipes{};
    VkCommandPool cpool{0};
    VkCommandBuffer cmd{nullptr};
    VkFence fence{0};
    std::array<VkCommandBuffer, 1 + S::kNumLayers> cmds{};  // the first starts a stream and serves everything else
    uint64_t timeline{0}, timeline_value{0};                // semaphore that the parts of a stream wait for
    uint32_t submissions{0};
    bool pending{false}, lost{false};

    struct Snapshot {
        std::vector<Region> parts;  // in the order of state_regions()
        uint32_t len{0};            // 0 when empty
        uint32_t bank{0};
    };
    // Every snapshot in a bank is a prefix of the sequence that bank holds.
    std::vector<Snapshot> snapshots;
    std::vector<uint64_t> bank_used = std::vector<uint64_t>(1);
    uint32_t bank{0};
    uint64_t bank_clock{0};

    // Activations shared by all layers. The first group holds one full window,
    // the others one pass.
    Region residual, inject, mixed, routes, ple;
    Region rope;  // [token, 3]
    Region plan, inter, routed;  // one pass of the experts
    Region xn, lo, gate, block;
    Region qkv, z, alpha, beta, attn, prepared, factors;
    Region index_qk, index_q, scores, selected;
    Region logits, sh_gate, sh_up, sh_hidden, sh_out, sh_scalar, moe;
    Region ple_raw, ple_key, ple_value, ple_query, ple_gated, ple_norm;

    std::array<Layer, S::kNumLayers> layers{};
    HcRegions final_hc;  // no inject
    Drafter drafter;
    Vision vision;
    struct { uint32_t pos{0}, tokens{0}, kept{0}; } provisional;  // last provisional window. `kept` tokens wait for a commit.
    std::vector<Region> head;
    Region head_logits;

#define VK_FN(ret, name, ...) ret (*name)(__VA_ARGS__){nullptr}
    VK_FN(VkResult, vkCreateBuffer, VkDevice, const VkBufferCreateInfo*, const void*, VkBuffer*);
    VK_FN(void, vkDestroyBuffer, VkDevice, VkBuffer, const void*);
    VK_FN(void, vkGetBufferMemoryRequirements, VkDevice, VkBuffer, VkMemoryRequirements*);
    VK_FN(VkResult, vkAllocateMemory, VkDevice, const VkMemoryAllocateInfo*, const void*, VkDeviceMemory*);
    VK_FN(void, vkFreeMemory, VkDevice, VkDeviceMemory, const void*);
    VK_FN(VkResult, vkBindBufferMemory, VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize);
    VK_FN(VkResult, vkMapMemory, VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void**);
    VK_FN(uint64_t, vkGetBufferDeviceAddress, VkDevice, const VkBufferDeviceAddressInfo*);
    VK_FN(VkResult, vkCreatePipelineLayout, VkDevice, const VkPipelineLayoutCreateInfo*, const void*, VkPipelineLayout*);
    VK_FN(void, vkDestroyPipelineLayout, VkDevice, VkPipelineLayout, const void*);
    VK_FN(VkResult, vkCreateShaderModule, VkDevice, const VkShaderModuleCreateInfo*, const void*, VkShaderModule*);
    VK_FN(void, vkDestroyShaderModule, VkDevice, VkShaderModule, const void*);
    VK_FN(VkResult, vkCreateComputePipelines, VkDevice, uint64_t, uint32_t, const VkComputePipelineCreateInfo*,
          const void*, VkPipeline*);
    VK_FN(void, vkDestroyPipeline, VkDevice, VkPipeline, const void*);
    VK_FN(VkResult, vkCreateCommandPool, VkDevice, const VkCommandPoolCreateInfo*, const void*, VkCommandPool*);
    VK_FN(void, vkDestroyCommandPool, VkDevice, VkCommandPool, const void*);
    VK_FN(VkResult, vkAllocateCommandBuffers, VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer*);
    VK_FN(VkResult, vkBeginCommandBuffer, VkCommandBuffer, const VkCommandBufferBeginInfo*);
    VK_FN(VkResult, vkEndCommandBuffer, VkCommandBuffer);
    VK_FN(void, vkCmdBindPipeline, VkCommandBuffer, uint32_t, VkPipeline);
    VK_FN(void, vkCmdPushConstants, VkCommandBuffer, VkPipelineLayout, VkFlags, uint32_t, uint32_t, const void*);
    VK_FN(void, vkCmdDispatch, VkCommandBuffer, uint32_t, uint32_t, uint32_t);
    VK_FN(void, vkCmdDispatchIndirect, VkCommandBuffer, VkBuffer, VkDeviceSize);
    VK_FN(void, vkCmdCopyBuffer, VkCommandBuffer, VkBuffer, VkBuffer, uint32_t, const VkBufferCopy*);
    VK_FN(void, vkCmdPipelineBarrier, VkCommandBuffer, VkFlags, VkFlags, VkFlags, uint32_t, const VkMemoryBarrier*,
          uint32_t, const void*, uint32_t, const void*);
    VK_FN(VkResult, vkCreateFence, VkDevice, const VkFenceCreateInfo*, const void*, VkFence*);
    VK_FN(void, vkDestroyFence, VkDevice, VkFence, const void*);
    VK_FN(VkResult, vkResetFences, VkDevice, uint32_t, const VkFence*);
    VK_FN(VkResult, vkWaitForFences, VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t);
    VK_FN(VkResult, vkGetFenceStatus, VkDevice, VkFence);
    VK_FN(VkResult, vkCreateSemaphore, VkDevice, const VkFenceCreateInfo*, const void*, uint64_t*);
    VK_FN(void, vkDestroySemaphore, VkDevice, uint64_t, const void*);
    VK_FN(VkResult, vkSignalSemaphore, VkDevice, const VkSemaphoreSignalInfo*);
    VK_FN(VkResult, vkGetSemaphoreCounterValue, VkDevice, uint64_t, uint64_t*);
    VK_FN(VkResult, vkWaitSemaphores, VkDevice, const VkSemaphoreWaitInfo*, uint64_t);
    VK_FN(VkResult, vkQueueSubmit, VkQueue, uint32_t, const VkSubmitInfo*, VkFence);
    VK_FN(VkResult, vkDeviceWaitIdle, VkDevice);
#undef VK_FN

    bool load_functions(std::string& err) {
        bool ok = true;
        auto get = [&](auto& fn, const char* name) {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(ctx.proc(ctx.device, name));
            if (!fn && ok) {
                err = std::string("missing Vulkan function ") + name;
                ok = false;
            }
        };
#define GET(name) get(name, #name)
        GET(vkCreateBuffer); GET(vkDestroyBuffer); GET(vkGetBufferMemoryRequirements); GET(vkAllocateMemory);
        GET(vkFreeMemory); GET(vkBindBufferMemory); GET(vkMapMemory); GET(vkGetBufferDeviceAddress);
        GET(vkCreatePipelineLayout); GET(vkDestroyPipelineLayout); GET(vkCreateShaderModule);
        GET(vkDestroyShaderModule); GET(vkCreateComputePipelines); GET(vkDestroyPipeline);
        GET(vkCreateCommandPool); GET(vkDestroyCommandPool); GET(vkAllocateCommandBuffers);
        GET(vkBeginCommandBuffer); GET(vkEndCommandBuffer); GET(vkCmdBindPipeline); GET(vkCmdPushConstants);
        GET(vkCmdDispatch); GET(vkCmdDispatchIndirect); GET(vkCmdCopyBuffer); GET(vkCmdPipelineBarrier); GET(vkCreateFence);
        GET(vkDestroyFence); GET(vkResetFences); GET(vkWaitForFences); GET(vkQueueSubmit); GET(vkGetFenceStatus);
        GET(vkCreateSemaphore); GET(vkDestroySemaphore); GET(vkSignalSemaphore); GET(vkGetSemaphoreCounterValue);
        GET(vkWaitSemaphores); GET(vkDeviceWaitIdle);
#undef GET
        return ok;
    }

    // Memory type with all `want` flags, preferring one that also has `prefer`
    // and avoiding `avoid` when possible.
    uint32_t memory_type(uint32_t bits, VkFlags want, VkFlags prefer, VkFlags avoid) const {
        uint32_t best = UINT32_MAX;
        int best_score = -1;
        for (uint32_t i = 0; i < ctx.memory.memoryTypeCount; ++i) {
            const VkFlags flags = ctx.memory.memoryTypes[i].propertyFlags;
            if (!(bits & (1u << i)) || (flags & want) != want) continue;
            const int score = ((flags & prefer) == prefer ? 2 : 0) + ((flags & avoid) ? 0 : 1);
            if (score > best_score) {
                best = i;
                best_score = score;
            }
        }
        return best;
    }

    bool make_buffer(GpuBuf& out, size_t bytes, VkFlags want, VkFlags prefer, VkFlags avoid, uint64_t* addr) {
        // STORAGE | INDIRECT | SHADER_DEVICE_ADDRESS | TRANSFER_SRC | TRANSFER_DST
        const VkBufferCreateInfo info{12, nullptr, 0, bytes, 0x20u | 0x100u | 0x20000u | 0x3u, 0, 0, nullptr};
        if (vkCreateBuffer(ctx.device, &info, nullptr, &out.buf) != 0) return false;
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(ctx.device, out.buf, &req);
        const uint32_t type = memory_type(req.memoryTypeBits, want, prefer, avoid);
        if (type == UINT32_MAX) return false;
        const VkMemoryAllocateFlagsInfo flags{1000060000, nullptr, 0x2u, 0};
        const VkMemoryAllocateInfo alloc{5, &flags, req.size, type};
        if (vkAllocateMemory(ctx.device, &alloc, nullptr, &out.mem) != 0 ||
            vkBindBufferMemory(ctx.device, out.buf, out.mem, 0) != 0) return false;
        if ((want & 0x2u) && vkMapMemory(ctx.device, out.mem, 0, bytes, 0, &out.mapped) != 0) return false;
        out.bytes = bytes;
        if (ctx.memory.memoryTypes[type].propertyFlags & 0x1u) vram += req.size;
        if (addr) {
            const VkBufferDeviceAddressInfo info_addr{1000244001, nullptr, out.buf};
            *addr = vkGetBufferDeviceAddress(ctx.device, &info_addr);
            return *addr != 0;
        }
        return true;
    }

    void free_buffer(GpuBuf& b) {
        if (b.buf) vkDestroyBuffer(ctx.device, b.buf, nullptr);
        if (b.mem) vkFreeMemory(ctx.device, b.mem, nullptr);  // also unmaps
        b = {};
    }

    bool alloc(Region& out, uint64_t bytes, std::string& err) {
        const uint64_t size = (bytes + 255) & ~255ull;
        if (pools.empty() || pool_used + size > pools.back().bytes) {
            GpuBuf pool;
            uint64_t addr = 0;
            if (!make_buffer(pool, std::max<uint64_t>(kPoolBytes, size), 0x1u, 0, 0x2u, &addr)) {
                free_buffer(pool);
                err = "out of Vulkan device memory after " + std::to_string(vram >> 20) + " MiB";
                return false;
            }
            if (size > kPoolBytes / 2 && !pools.empty()) {  // keep filling the current pool
                pools.insert(pools.end() - 1, pool);
                out = {pool.buf, 0, addr, bytes, 0};
                return true;
            }
            pools.push_back(pool);
            pool_used = 0;
            pool_addr = addr;
        }
        out = {pools.back().buf, pool_used, pool_addr + pool_used, bytes, 0};
        pool_used += size;
        return true;
    }

    bool begin(std::string& err) {
        if (!wait(err)) return false;
        cmd = cmds[0];
        return open(err);
    }

    bool open(std::string& err) {
        const VkCommandBufferBeginInfo info{42, nullptr, 0x1u, nullptr};  // implicit reset
        if (vkBeginCommandBuffer(cmd, &info) == 0) return true;
        err = "vkBeginCommandBuffer failed";
        return false;
    }

    bool flush(std::string& err) { return submit(err) && wait(err); }

    // The last part of a stream, or any other submission, carries the fence. A
    // part starts once the timeline reaches `wait_for`.
    bool submit(std::string& err, bool last = true, uint64_t wait_for = 0) {
        const VkMemoryBarrier mb{46, nullptr, kShaderWrite | kCopyWrite, kHostRead};
        vkCmdPipelineBarrier(cmd, kCompute | kTransfer, kHost, 0, 1, &mb, 0, nullptr, 0, nullptr);
        const VkFlags all_commands = 0x10000u;
        const uint32_t waits = wait_for ? 1 : 0, signals = saves_apart() ? 1 : 0;
        const uint64_t reached = work_value + signals;
        const VkTimelineSemaphoreSubmitInfo ti{1000207003, nullptr, waits, &wait_for, signals, &reached};
        const VkSubmitInfo si{4, waits + signals ? &ti : nullptr, waits, &timeline, &all_commands, 1, &cmd, signals, &work_done};
        if (vkEndCommandBuffer(cmd) != 0 || (last && vkResetFences(ctx.device, 1, &fence) != 0) ||
            vkQueueSubmit(ctx.queue, 1, &si, last ? fence : 0) != 0) {
            err = "Vulkan layer submission failed";
            lost = true;
            return false;
        }
        work_value = reached;
        ++submissions;
        pending = last;
        return true;
    }

    bool saves_apart() const { return ctx.second && !ram.empty(); }

    // Copy experts in the background once the first queue has reached `after`.
    // Its commands up to there may still read the host slots.
    bool send_copies(std::vector<Move>& list, uint64_t after, std::string& err) {
        if (list.empty()) return true;
        const uint64_t value = copies_sent + 1;
        if (value > kCopyBatches && !await_copies(value - kCopyBatches, err)) return false;
        const VkCommandBuffer cb = copy_cmds[value % kCopyBatches];
        const VkCommandBufferBeginInfo info{42, nullptr, 0x1u, nullptr};
        const VkFlags all_commands = 0x10000u;
        const VkTimelineSemaphoreSubmitInfo ti{1000207003, nullptr, 1, &after, 1, &value};
        const VkSubmitInfo si{4, &ti, 1, &work_done, &all_commands, 1, &cb, 1, &copies_done};
        bool ok = vkBeginCommandBuffer(cb, &info) == 0;
        if (ok) {
            const VkMemoryBarrier mb{46, nullptr, kCopyWrite, kCopyRead | kCopyWrite};  // earlier copies may use the same slots
            vkCmdPipelineBarrier(cb, kTransfer, kTransfer, 0, 1, &mb, 0, nullptr, 0, nullptr);
            for (const auto& [from, to] : list) {
                const VkBufferCopy part{from.offset, to.offset, S::kExpertSlotBytes};
                vkCmdCopyBuffer(cb, from.buf, to.buf, 1, &part);
            }
            ok = vkEndCommandBuffer(cb) == 0 && vkQueueSubmit(ctx.second, 1, &si, 0) == 0;
        }
        if (!ok) {
            err = "Vulkan expert copy failed";
            lost = true;
            return false;
        }
        copies_sent = value;
        list.clear();
        return true;
    }

    bool send_saves(uint64_t after, std::string& err) {
        if (saves.empty()) return true;
        if (!send_copies(saves, after, err)) return false;
        for (const uint32_t r : saving) ram[r].saved = copies_sent;
        saving.clear();
        for (auto& l : leaving)
            if (l.ready == kUnsent) l.ready = copies_sent;
        return true;
    }

    bool await_copies(uint64_t value, std::string& err) {
        if (copies_seen >= value) return true;
        // Most copies are done, or nearly, and waking up takes longer than asking.
        for (uint32_t i = 0; i < 1024; ++i) {
            if (vkGetSemaphoreCounterValue(ctx.device, copies_done, &copies_seen) == 0 && copies_seen >= value) return true;
            _mm_pause();
        }
        const VkSemaphoreWaitInfo info{1000207004, nullptr, 0, 1, &copies_done, &value};
        if (vkWaitSemaphores(ctx.device, &info, 20'000'000'000ull) != 0) {
            err = "Vulkan expert copy failed";
            lost = true;
            return false;
        }
        copies_seen = value;
        return true;
    }

    // Wait for the copies up to `value` and until `count` VRAM slots are free.
    // There are enough, because the cache has kStagingSlots more than it may fill.
    bool open_slots(uint64_t value, size_t count, uint64_t after, std::string& err) {
        if (cache_free.size() < count) {
            const size_t absent = count - cache_free.size();
            EXTENSA_ASSERT_MSG(absent <= leaving.size(), "expert cache lost a slot");
            value = std::max(value, leaving[absent - 1].ready);
        }
        if (value == kUnsent) {
            if (!send_saves(after, err)) return false;
            value = copies_sent;
        }
        if (!await_copies(value, err)) return false;
        const auto closed = std::ranges::find_if(leaving, [&](const Leaving& l) { return l.ready > copies_seen; });
        for (auto l = leaving.begin(); l != closed; ++l) cache_free.push_back(l->slot);
        leaving.erase(leaving.begin(), closed);
        return true;
    }

    bool wait(std::string& err) {
        if (pending && vkWaitForFences(ctx.device, 1, &fence, 1, ~0ull) != 0) {
            err = "Vulkan layer submission failed";
            lost = true;
            return false;
        }
        pending = false;
        return true;
    }

    // Every step reads what the previous one wrote, so one global barrier
    // separates consecutive steps. It also covers in-place updates.
    void barrier() {
        const VkMemoryBarrier mb{46, nullptr, kShaderWrite | kCopyWrite,
                                 kShaderRead | kShaderWrite | kCopyRead | kCopyWrite | kIndirectRead};
        vkCmdPipelineBarrier(cmd, kCompute | kTransfer | kIndirect, kCompute | kTransfer | kIndirect, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    std::vector<Region> state_regions() const {
        std::vector<Region> out;
        for (const auto& l : layers)
            for (const auto* r : {&l.state, &l.history, &l.ple_history})
                if (r->buf) out.push_back(*r);
        return out;
    }

    // Pick the bank for a sequence that keeps the first `len` tokens of `from`,
    // and drop the snapshots it overwrites.
    uint32_t choose_bank(uint32_t from, uint32_t len) {
        std::vector<bool> used(bank_used.size());
        bool longer = false;
        for (const auto& s : snapshots) {
            if (!s.len) continue;
            used[s.bank] = true;
            longer = longer || (s.bank == from && s.len > len);
        }
        uint32_t to = from;
        if (longer && bank_used.size() > 1) {
            to = from ? 0 : 1;
            for (uint32_t b = 0; b < bank_used.size(); ++b)
                if (b != from && std::pair(bool(used[b]), bank_used[b]) < std::pair(bool(used[to]), bank_used[to])) to = b;
        }
        for (auto& s : snapshots)
            if (s.bank == to && (to != from || s.len > len)) s.len = 0;
        bank_used[to] = ++bank_clock;
        return to;
    }

    uint64_t index_offset() const { return uint64_t(context) * 2 * S::kQsaKvHeads * kKvRowBytes; }

    // The rows of one page in the bank in use, then its index keys, for each
    // attention layer: f(region, offset in the region, offset in the page, bytes).
    template <class F>
    void for_page(uint32_t page, F&& f) const {
        constexpr uint64_t row = 2 * S::kQsaKvHeads * kKvRowBytes, key = S::kIdxHeadDim * sizeof(float);
        constexpr uint32_t blocks = kPageTokens / S::kIdxCompressRatio;
        static_assert(kv_bytes(kPageTokens) <= kUploadBytes);
        const uint32_t room = std::min(kPageTokens, context - page * kPageTokens);  // the context may end in this page
        uint64_t at = 0;
        for (const auto& l : layers) {
            if (l.kv.empty()) continue;
            f(l.kv[bank], page * kPageTokens * row, at, room * row);
            f(l.kv[bank], index_offset() + uint64_t(page) * blocks * key, at + kPageTokens * row, room / S::kIdxCompressRatio * key);
            at += kPageTokens * row + blocks * key;
        }
    }

    // `from` is the bank to copy the attention cache of a loaded snapshot from.
    bool copy_snapshot(const Snapshot& s, bool to_snapshot, uint32_t from, std::string& err) {
        if (!begin(err)) return false;
        barrier();
        if (!to_snapshot && from != bank) {
            for (const auto& l : layers) {
                if (l.kv.empty()) continue;
                const Region &src = l.kv[from], &dst = l.kv[bank];
                copy(src.buf, src.offset, dst.buf, dst.offset, uint64_t(s.len) * 2 * S::kQsaKvHeads * kKvRowBytes);
                if (const uint64_t blocks = s.len / S::kIdxCompressRatio)
                    copy(src.buf, src.offset + index_offset(), dst.buf, dst.offset + index_offset(),
                         blocks * S::kIdxHeadDim * sizeof(float));
            }
        }
        if (to_snapshot) record_keep();
        else provisional = {};
        const auto live = state_regions();
        for (size_t i = 0; i < live.size(); ++i) {
            const Region &src = to_snapshot ? live[i] : s.parts[i], &dst = to_snapshot ? s.parts[i] : live[i];
            copy(src.buf, src.offset, dst.buf, dst.offset, src.bytes);
        }
        barrier();
        return flush(err);
    }

    template <class Push>
    void run(Pipe pipe, const Push& push, uint32_t x, uint32_t y = 1) {
        static_assert(sizeof(Push) <= kPushBytes && sizeof(Push) % 4 == 0);
        vkCmdBindPipeline(cmd, 1, pipes[pipe]);
        vkCmdPushConstants(cmd, layout, 0x20u, 0, sizeof(Push), &push);
        vkCmdDispatch(cmd, x, y, 1);
    }

    template <class Push>
    void run_indirect(Pipe pipe, const Push& push, const Region& args, uint64_t offset) {
        static_assert(sizeof(Push) <= kPushBytes && sizeof(Push) % 4 == 0);
        vkCmdBindPipeline(cmd, 1, pipes[pipe]);
        vkCmdPushConstants(cmd, layout, 0x20u, 0, sizeof(Push), &push);
        vkCmdDispatchIndirect(cmd, args.buf, args.offset + offset);
    }

    // A few tokens go one by one, more in groups that read the weights once.
    void bf16(const Region& w, const Region& x, const Region& y, uint32_t rows, uint32_t cols, uint32_t n) {
        const Bf16Push push{x.addr, y.addr, w.addr, cols / 2, n};
        if (n >= kGemmTokens / 2 && rows % kGemmRows == 0)
            run(kGemmBf16, push, rows / kGemmRows, (n + kGemmTokens - 1) / kGemmTokens);
        else run(kBf16, push, rows, n);
    }
    void q6(const Region& w, const Region& x, const Region& y, uint32_t rows, uint32_t n) {
        if (w.cols) return bf16(w, x, y, rows, w.cols, n);
        const Q6Push push{x.addr, y.addr, w.addr, n, 0};
        if (n > kGemmTokens) run(kGemmQ6, push, rows / kGemmRows, (n + kGemmTokens - 1) / kGemmTokens);
        else if (n >= kGemmTokens / 2) run(kGemmQ6Small, push, rows / kGemmRows, (n + kGemmTokens / 2 - 1) / (kGemmTokens / 2));
        else run(kQ6, push, rows, n);
    }
    void rms(const Region& gain, const Region& x, const Region& y, uint32_t n) {
        run(kRms, RmsPush{x.addr, y.addr, gain.addr, eps, 0}, S::kHcCount, n);
    }
    void copy_rows(const Region& src, uint64_t src_stride, const Region& dst, uint64_t dst_stride, uint64_t bytes, uint32_t n) {
        std::array<VkBufferCopy, B> rows;
        for (uint32_t t = 0; t < n; ++t) rows[t] = {src.offset + t * src_stride, dst.offset + t * dst_stride, bytes};
        vkCmdCopyBuffer(cmd, src.buf, dst.buf, n, rows.data());
    }
    void copy(VkBuffer src, uint64_t src_off, VkBuffer dst, uint64_t dst_off, uint64_t bytes) {
        const VkBufferCopy c{src_off, dst_off, bytes};
        vkCmdCopyBuffer(cmd, src, dst, 1, &c);
    }

    bool store(Region& out, const void* data, uint64_t bytes, std::string& err) {
        return alloc(out, bytes, err) && send(out, data, bytes, err);
    }

    bool send(const Region& out, const void* data, uint64_t bytes, std::string& err) {
        for (uint64_t at = 0, n; at < bytes; at += n) {
            n = std::min<uint64_t>(upload.bytes, bytes - at);
            std::memcpy(upload.mapped, static_cast<const uint8_t*>(data) + at, n);
            if (!begin(err)) return false;
            copy(upload.buf, 0, out.buf, out.offset + at, n);
            if (!flush(err)) return false;
        }
        return true;
    }

    // Quantize on the GPU with the existing packer, then keep a private copy.
    bool store_q6(Region& out, const Reader& read, const std::string& name, uint32_t rows, uint32_t cols,
                  std::string& err) {
        std::vector<uint16_t> w(size_t(rows) * cols);
        return read(name, rows, cols, Kind::Bf16, w.data(), err) && pack_q6(out, w, name, rows, cols, err);
    }

    bool pack_q6(Region& out, std::span<const uint16_t> w, const std::string& name, uint32_t rows, uint32_t cols,
                 std::string& err) {
        if (VkLayers::dense_bf16()) {
            if (!store(out, w.data(), w.size_bytes(), err)) return false;
            out.cols = cols;
            return true;
        }
        // A header, then the blocks and the scale of each row.
        constexpr uint64_t header = 32;
        const uint64_t blocks = w.size() / 1024 * 800;
        if (!alloc(out, header + blocks + rows * sizeof(float), err)) return false;
        const uint32_t tile = ops::VkIgpuNvfp4::q6_tile_rows(cols);
        for (uint32_t at = 0, n; at < rows; at += n) {
            n = std::min(tile, rows - at);
            if (!gpu->upload_bf16(w.subspan(size_t(at) * cols, size_t(n) * cols), n, cols) || !gpu->quantize_q6()) {
                err = "Q6 packing failed for " + name;
                return false;
            }
            const uint64_t part = blocks / rows * n;
            if (!begin(err)) return false;
            barrier();
            copy(ctx.packed_q6, 0, out.buf, out.offset, header);
            copy(ctx.packed_q6, header, out.buf, out.offset + header + blocks / rows * at, part);
            copy(ctx.packed_q6, header + part, out.buf, out.offset + header + blocks + at * sizeof(float), n * sizeof(float));
            if (!flush(err)) return false;
        }
        return true;
    }

    bool store_bf16(Region& out, const Reader& read, const std::string& name, uint32_t rows, uint32_t cols,
                    std::string& err) {
        std::vector<uint16_t> w(size_t(rows) * cols);
        return read(name, rows, cols, Kind::Bf16, w.data(), err) && store(out, w.data(), w.size() * 2, err);
    }

    // RMSNorm weights are stored as an offset from one.
    bool store_gain(Region& out, const Reader& read, const std::string& name, uint32_t n, std::string& err) {
        std::vector<float> g(n);
        if (!read(name, n, 1, Kind::F32, g.data(), err)) return false;
        for (auto& v : g) v += 1.0f;
        return store(out, g.data(), n * sizeof(float), err);
    }

    bool store_hc(HcRegions& hc, const Reader& read, const std::string& p, std::string& err) {
        return store_gain(hc.norm, read, p + ".hc_norm.weight", R, err) &&
               store_q6(hc.down, read, p + ".input_mix_weight_down.weight", S::kHcLowRank, R, err) &&
               store_bf16(hc.up, read, p + ".input_mix_weight_up.weight", R, S::kHcLowRank, err) &&
               store_bf16(hc.inject, read, p + ".block_inject_weight.weight", S::kHcCount, R, err);
    }

    // The functions below record one pass, tokens [t, t + n) of the window.
    void record_hc_read(const HcRegions& hc, uint32_t t, uint32_t n) {
        rms(hc.norm, residual.from(t, R), xn, n);
        barrier();
        q6(hc.down, xn, lo, S::kHcLowRank, n);
        if (hc.inject.buf) bf16(hc.inject, xn, inject.from(t, S::kHcCount), S::kHcCount, R, n);
        barrier();
        run(kSilu, Addrs<1>{lo.addr}, S::kHcLowRank / 128, n);
        barrier();
        bf16(hc.up, lo, gate, R, S::kHcLowRank, n);
        barrier();
        run(kMix, Addrs<3>{xn.addr, gate.addr, mixed.from(t, H).addr}, H / 128, n);
        barrier();
    }

    void record_hc_write(const Region& out, uint32_t t, uint32_t n) {
        run(kResidual, Addrs<3>{out.addr, inject.from(t, S::kHcCount).addr, residual.from(t, R).addr}, R / 128, n);
        barrier();
    }

    void record_ple(const Layer& l, uint32_t pos, uint32_t t, uint32_t n, bool commit) {
        const Region in = ple.from(t, H), res = residual.from(t, R);
        q6(l.ple_key, in, ple_raw, R, n);
        q6(l.ple_value, in, ple_value, H, n);
        rms(l.ple_norm_query, res, ple_query, n);
        barrier();
        rms(l.ple_norm_key, ple_raw, ple_key, n);
        barrier();
        run(kPleGate, Addrs<4>{ple_key.addr, ple_query.addr, ple_value.addr, ple_gated.addr}, S::kHcCount, n);
        barrier();
        rms(l.ple_norm_conv, ple_gated, ple_norm, n);
        barrier();
        run(kPleConv, ConvPush{ple_norm.addr, l.ple_conv.addr, ple_gated.addr, l.ple_history.addr, res.addr,
                               n, (pos == 0 ? 1u : 0u) | (commit ? 0u : 2u)}, R / 128);
        barrier();
    }

    void record_attention(const Layer& l, bool is_qsa, uint32_t pos, uint32_t t, uint32_t n, bool commit) {
        const Region in = mixed.from(t, H);
        const Region& index_in = commit ? index_qk : l.kept_qkv;
        if (is_qsa) {
            q6(l.qkv, in, qkv, S::kQsaQProjOut, n);
            q6(l.in_a, in, alpha, S::kQsaKvDim, n);
            q6(l.in_b, in, beta, S::kQsaKvDim, n);
            q6(l.index, in, index_in, S::kIdxProjOut, n);
            barrier();
            const QsaPush push = qsa_push(l, index_in, pos, t, n, commit);
            const bool sparse = pos + n > S::kIdxBudget;
            run(kQsaPrep, push, S::kQsaQHeads + 2 * S::kQsaKvHeads, n);
            run(kQsaIndex, push, 1 + (sparse ? n * S::kIdxQHeads : 0));
            barrier();
            if (sparse) {
                run(kQsaScore, push, ((pos + n) / S::kIdxCompressRatio + 31) / 32, n);
                barrier();
                run(kQsaSelect, push, n);
                barrier();
            }
            run(kQsaDecode, push, S::kQsaQHeads / 4, n);
            barrier();
            q6(l.out, attn, block, H, n);
        } else {
            const Region &raw = commit ? qkv : l.kept_qkv, &ready = commit ? prepared : l.kept_prepared, &f = commit ? factors : l.kept_factors;
            q6(l.qkv, in, raw, S::kGdnQkvDim, n);
            q6(l.z, in, z, S::kGdnValDim, n);
            bf16(l.in_a, in, alpha, S::kGdnValHeads, H, n);
            bf16(l.in_b, in, beta, S::kGdnValHeads, H, n);
            barrier();
            const uint32_t flags = (pos == 0 ? 1u : 0u) | (commit ? 2u : 0u) | (n <= kStreamTokens ? 4u : 0u);
            const GdnPush push{l.params.addr, raw.addr, z.addr, alpha.addr, beta.addr, attn.addr, l.history.addr,
                               l.state.addr, ready.addr, f.addr, n, flags, eps, 0};
            run(kGdnPrep, push, S::kGdnQkvDim / S::kGdnHeadDim);
            barrier();
            run(kGdnRecurrent, push, S::kGdnValDim);
            barrier();
            run(kGdnOutput, push, S::kGdnValHeads, n);
            barrier();
            q6(l.out, attn, block, H, n);
        }
        barrier();
    }

    QsaPush qsa_push(const Layer& l, const Region& index_in, uint32_t pos, uint32_t t, uint32_t n, bool commit) const {
        const uint64_t cache_addr = l.kv[bank].addr;
        return {l.params.addr, qkv.addr, alpha.addr, beta.addr, attn.addr, prepared.addr, cache_addr,
                index_in.addr, index_q.addr, cache_addr + index_offset(), l.history.addr, scores.addr,
                selected.addr, pos, eps, n, context / S::kIdxCompressRatio, commit ? 0u : 1u, t};
    }

    // Move every state past the kept tokens of the last provisional window.
    void record_keep() {
        const auto [pos, tokens, n] = provisional;
        provisional = {};
        if (!n) return;
        for (const auto& l : layers) {
            if (l.state.buf) {
                const GdnPush push{l.params.addr, l.kept_qkv.addr, 0, 0, 0, 0, l.history.addr,
                                   l.state.addr, l.kept_prepared.addr, l.kept_factors.addr, n, 2u | 4u | 8u, eps, 0};
                run(kGdnPrep, push, S::kGdnQkvDim / S::kGdnHeadDim);
                run(kGdnRecurrent, push, S::kGdnValDim);
            } else {
                run(kQsaIndex, qsa_push(l, l.kept_qkv, pos, 0, n, true), 1);
            }
            if (l.ple_history.buf)
                run(kPleConv, ConvPush{ple_norm.addr, l.ple_conv.addr, 0, l.ple_history.addr, 0, n, 4u}, R / 128);
        }
        record_taps(pos, 0, n);
        barrier();
    }

    // ---- DFlash2 drafter ----

    // Extend the rings with the activations of tokens [t, t + n) of a window,
    // which are at position `pos` and after.
    void record_taps(uint32_t pos, uint32_t t, uint32_t n) {
        auto& d = drafter;
        if (pos != d.to || bank != d.bank) d.from = pos;
        d.to = pos + n;
        d.bank = bank;
        for (const uint32_t end = t + n; t < end; t += B, pos += B) {
            const uint32_t k = std::min(B, end - t);
            q6(d.fc, d.taps.from(t, uint32_t(kDraftTaps.size()) * H), d.context, H, k);
            barrier();
            run(kRms, RmsPush{d.context.addr, d.xn.addr, d.tap_norm.addr, eps, 0}, 1, k);
            barrier();
            for (auto& l : d.layers) q6(l.kv, d.xn, l.tap_kv, 512, k);
            barrier();
            for (auto& l : d.layers) run(kDfPrep, DfPush{l.params.addr, 0, l.tap_kv.addr, 0, l.ring.addr, 0, pos, 0, 16, eps}, 2, k);
            barrier();
        }
    }

    // A block of `n` tokens through the drafter. Leaves the output of rows 1 and up in xn.
    void record_draft(uint32_t pos, uint32_t n) {
        constexpr uint32_t ff = 6144;
        auto& d = drafter;
        const auto conv = [&](const Region& x, const Region& base, const Region& y, uint32_t side) {
            const uint64_t taps = side * uint64_t(2 * H) * sizeof(float);
            run(kDfConv, DfConvPush{x.addr, d.dyn.addr, base.addr + taps, y.addr, side * 256, side}, H / 128, n);
        };
        const uint32_t from = std::max(d.to == pos && d.bank == bank ? d.from : pos, pos + n - std::min(pos + n, kDraftRing));
        for (uint32_t i = 0; i < kDraftLayers; ++i) {
            const auto& l = d.layers[i];
            for (uint32_t half = 0; half < 2; ++half) {
                run(kRms, RmsPush{d.x.addr, d.xn.addr, l.norm[half].addr, eps, 0}, 1, n);
                barrier();
                q6(l.conv[half], d.xn, d.dyn, 512, n);
                barrier();
                conv(d.xn, l.base[half], d.y, 0);
                barrier();
                if (half) {
                    q6(l.gate, d.y, d.gate, ff, n);
                    q6(l.up, d.y, d.up, ff, n);
                    barrier();
                    run(kSwiglu, Addrs<3>{d.gate.addr, d.up.addr, d.hidden.addr}, 4, n * ff / 512);
                    barrier();
                    q6(l.down, d.hidden, d.y, H, n);
                } else {
                    q6(l.q, d.y, d.q, H, n);
                    q6(l.kv, d.y, d.kv, 512, n);
                    barrier();
                    const DfPush push{l.params.addr, d.q.addr, d.kv.addr, d.rotated.addr, l.ring.addr, d.q.addr, pos, from, 0, eps};
                    run(kDfPrep, push, 18, n);
                    barrier();
                    run(kDfAttention, push, 4, n);
                    barrier();
                    q6(l.o, d.q, d.y, H, n);
                }
                barrier();
                conv(d.y, l.base[half], d.x, 1);
                barrier();
            }
        }
        run(kRms, RmsPush{d.x.addr, d.xn.addr, d.norm.addr, eps, 0}, 1, n);
        barrier();
    }

    // ---- Vision encoder ----

    // One block over `n` patches. `w` holds its four matrices one after the other.
    void record_vit_block(const Vision::Block& b, const Region& w, const Region& hidden, const Region& normed, const Region& turns,
                          const Region& heads, const Region& mid, const Region& out, uint32_t n) {
        auto matrix = [&, at = uint64_t(0)](uint32_t rows, uint32_t cols) mutable {
            Region r = w;
            r.addr += at;
            at += uint64_t(rows) * cols * sizeof(uint16_t);
            return r;
        };
        const Region qkv = matrix(3 * kVitDim, kVitDim), proj = matrix(kVitDim, kVitDim), fc1 = matrix(kVitInter, kVitDim), fc2 = matrix(kVitDim, kVitInter);
        const auto tiles = [&](auto&& body) {
            for (uint32_t t = 0; t < n; t += kVitTile) body(t, std::min(kVitTile, n - t));
        };
        const auto add = [&](const Region& bias, uint32_t t, uint32_t k) {
            run(kVitAdd, Addrs<3>{out.addr, hidden.from(t, kVitDim).addr, bias.addr}, kVitDim / 128, k);
            barrier();
        };
        run(kVitNorm, Addrs<3>{hidden.addr, normed.addr, b.norm[0].addr}, n);
        barrier();
        tiles([&](uint32_t t, uint32_t k) {
            bf16(qkv, normed.from(t, kVitDim), mid, 3 * kVitDim, kVitDim, k);
            barrier();
            run(kVitPrep, VitPrepPush{mid.addr, b.qkv.addr, turns.addr, heads.addr, t, n}, 5, k);
            barrier();
        });
        run(kVitAttention, VitAttentionPush{heads.addr, normed.addr, n, 0}, (n + 31) / 32, 16);
        barrier();
        tiles([&](uint32_t t, uint32_t k) {
            bf16(proj, normed.from(t, kVitDim), out, kVitDim, kVitDim, k);
            barrier();
            add(b.proj, t, k);
        });
        run(kVitNorm, Addrs<3>{hidden.addr, normed.addr, b.norm[1].addr}, n);
        barrier();
        tiles([&](uint32_t t, uint32_t k) {
            bf16(fc1, normed.from(t, kVitDim), mid, kVitInter, kVitDim, k);
            barrier();
            run(kVitGelu, VitGeluPush{mid.addr, b.fc1.addr, kVitInter / 4, 0}, (kVitInter / 4 + 31) / 32, k);
            barrier();
            bf16(fc2, mid, out, kVitDim, kVitInter, k);
            barrier();
            add(b.fc2, t, k);
        });
    }

    // Learned positions for a grid of `rows` x `cols` patches, stretched from
    // corner to corner, and the angles of the rotary ones.
    void place_patches(uint32_t rows, uint32_t cols, std::vector<float>& learned, std::vector<float>& turns) const {
        learned.resize(size_t(rows) * cols * kVitDim);
        turns.resize(size_t(rows) * cols * kVitRope);
        const auto stretch = [](uint32_t i, uint32_t size) {
            const float at = float(i) * float(kVitGrid - 1) / float(std::max(size - 1, 1u));
            const uint32_t low = std::min(uint32_t(at), kVitGrid - 1);
            return std::tuple(low, std::min(low + 1, kVitGrid - 1), at - float(low));
        };
        for (uint32_t p = 0; p < rows * cols; ++p) {
            const uint32_t group = p / 4, row = group / (cols / 2) * 2 + p / 2 % 2, col = group % (cols / 2) * 2 + p % 2;
            const auto [r0, r1, dr] = stretch(row, rows);
            const auto [c0, c1, dc] = stretch(col, cols);
            const float* from[4];
            for (uint32_t k = 0; k < 4; ++k) from[k] = vision.positions.data() + size_t((k / 2 ? r1 : r0) * kVitGrid + (k % 2 ? c1 : c0)) * kVitDim;
            const float weight[4]{(1 - dr) * (1 - dc), (1 - dr) * dc, dr * (1 - dc), dr * dc};
            float* to = learned.data() + size_t(p) * kVitDim;
            for (uint32_t i = 0; i < kVitDim; ++i)
                to[i] = weight[0] * from[0][i] + weight[1] * from[1][i] + weight[2] * from[2][i] + weight[3] * from[3][i];
            float* turn = turns.data() + size_t(p) * kVitRope;
            for (uint32_t i = 0; i < kVitRope / 2; ++i) {
                const double angle = (i < kVitRope / 4 ? row : col) * std::pow(10000.0, -double(i % (kVitRope / 4)) / (kVitRope / 4));
                turn[i] = float(std::cos(angle));
                turn[kVitRope / 2 + i] = float(std::sin(angle));
            }
        }
    }

    // [k, vocabulary] logits of consecutive rows, one tile of the head after another.
    void record_logits(const Region& in, uint32_t k) {
        Region out = head_logits;
        for (uint32_t at = 0; at < S::kVocabSize; at += kHeadTile) {
            const uint32_t rows = std::min(kHeadTile, S::kVocabSize - at);
            q6(head[at / kHeadTile], in, out, rows, k);
            out.addr += uint64_t(rows) * k * sizeof(float);
        }
        barrier();
        copy(head_logits.buf, head_logits.offset, head_readback.buf, 0, uint64_t(k) * S::kVocabSize * sizeof(float));
    }

    void record_router(const Layer& l, uint32_t t, uint32_t n) {
        bf16(l.router, mixed.from(t, H), logits, S::kNumExperts, H, n);
        barrier();
        run(kRouter, Addrs<2>{logits.addr, routes.from(t, kRouteWords).addr}, n);
        barrier();
    }

    // Each distinct expert reads its weights once for its tokens among
    // [t, t + n). `routed` receives one row per (token, rank) pair.
    void record_experts(uint32_t layer, uint32_t t, uint32_t n) {
        const bool gemm = n > kStreamTokens;  // enough tokens per expert
        const uint32_t up = S::kMoeInter / (gemm ? 16 : 4), down = H / (gemm ? 32 : 4);
        run(kPlan, PlanPush{routes.from(t, kRouteWords).addr, table_addr + uint64_t(layer) * S::kNumExperts * sizeof(uint64_t), plan.addr,
                            n, up, down, 0}, 1);
        barrier();
        run_indirect(gemm ? kExpertUpGemm : kExpertUp, Addrs<3>{mixed.from(t, H).addr, inter.addr, plan.addr}, plan, 0);
        barrier();
        run_indirect(gemm ? kExpertDownGemm : kExpertDown, Addrs<3>{inter.addr, routed.addr, plan.addr}, plan, 16);
        barrier();
    }

    // The shared expert. In a stream it runs while the host looks for the routed
    // ones, together with a guess: the router of the next layer, before this one
    // adds its MLP output, finds three quarters of the experts it will choose.
    void record_shared(const Layer& l, uint32_t t, uint32_t n, const Layer* next = nullptr) {
        const Region in = mixed.from(t, H);
        bf16(l.gate, in, sh_gate, S::kSharedInter, H, n);
        bf16(l.up, in, sh_up, S::kSharedInter, H, n);
        bf16(l.scalar, in, sh_scalar, 1, H, n);
        if (next) rms(next->mlp_hc.norm, residual, xn, n);
        barrier();
        run(kSwiglu, Addrs<3>{sh_gate.addr, sh_up.addr, sh_hidden.addr}, S::kSharedInter / 128, n);
        if (next) q6(next->mlp_hc.down, xn, lo, S::kHcLowRank, n);
        barrier();
        bf16(l.down, sh_hidden, sh_out, H, S::kSharedInter, n);
        if (next) run(kSilu, Addrs<1>{lo.addr}, S::kHcLowRank / 128, n);
        barrier();
        if (!next) return;
        bf16(next->mlp_hc.up, lo, gate, R, S::kHcLowRank, n);
        barrier();
        run(kMix, Addrs<3>{xn.addr, gate.addr, guess_mixed.addr}, H / 128, n);
        barrier();
        bf16(next->router, guess_mixed, logits, S::kNumExperts, H, n);
        barrier();
        run(kRouter, Addrs<2>{logits.addr, guess_routes.addr}, n);
        barrier();
    }

    // The sum over all experts.
    void record_moe(uint32_t t, uint32_t n) {
        run(kShared, Addrs<5>{sh_out.addr, sh_scalar.addr, routed.from(t % kExpertBatch, S::kTopK * H).addr,
                              routes.from(t, kRouteWords).addr, moe.addr}, H / 128, n);
        barrier();
    }

    uint64_t* table_entry(uint32_t expert) { return static_cast<uint64_t*>(table.mapped) + expert; }

    void uncache(uint32_t expert) {
        if (slot_of.empty() || slot_of[expert] < 0) return;
        cache[slot_of[expert]].expert = -1;
        cache_free.push_back(uint32_t(slot_of[expert]));
        --cached;
        slot_of[expert] = -1;
        *table_entry(expert) = 0;
    }

    void clear_cache() {
        std::string ignored;
        (void) await_copies(copies_sent, ignored);  // a lost device runs nothing more
        if (ahead.started()) ahead.clear();
        for (const auto& slot : cache)
            if (slot.expert >= 0) uncache(uint32_t(slot.expert));
        cache_free.clear();
        for (uint32_t s = uint32_t(cache.size()); s-- > 0;)
            if (cache[s].region.buf) cache_free.push_back(s);
        cache_freed.clear();
        leaving.clear();
        loads.clear();
        saves.clear();
        saving.clear();
        std::ranges::fill(ram_of, -1);
        ram_free.clear();
        ram_freed.clear();
        for (uint32_t r = 0; r < ram.size(); ++r) {
            ram[r].expert = -1;
            ram_free.push_back(r);
        }
    }

    uint64_t lent() const {
        return kPoolBytes * std::ranges::count_if(shelves, [&](const Shelf& s) { return !pools[s.pool].buf; });
    }

    // Drop what a buffer of the cache holds and give it back to the system. No
    // submission may still use it.
    void lend_shelf(const Shelf& s) {
        for (uint32_t i = s.first; i < s.first + s.count; ++i) {
            if (cache[i].expert >= 0) uncache(uint32_t(cache[i].expert));
            cache[i].region = {};
        }
        free_buffer(pools[s.pool]);
        vram -= kPoolBytes;
        cache_limit -= s.count;
    }

    bool take_shelf_back(const Shelf& s) {
        uint64_t addr = 0;
        if (!make_buffer(pools[s.pool], kPoolBytes, 0x1u, 0, 0x2u, &addr)) {
            free_buffer(pools[s.pool]);
            return false;
        }
        for (uint32_t i = 0; i < s.count; ++i) {
            const uint64_t at = i * ((S::kExpertSlotBytes + 255) & ~255ull);
            cache[s.first + i].region = {pools[s.pool].buf, at, addr + at, S::kExpertSlotBytes, 0};
            cache_free.push_back(s.first + i);
        }
        cache_limit += s.count;
        return true;
    }

    // The least valuable expert that this window does not need. Equal scores
    // differ by rounding noise, so the lower ID goes first.
    uint32_t find_victim() {
        CacheSlot* victim = nullptr;
        double lowest = 0;
        for (auto& s : cache) {
            if (s.expert < 0 || s.epoch == epoch) continue;
            const double gap = score[s.expert] - lowest;
            if (!victim || gap < -1e-9 || (gap <= 1e-9 && s.expert < victim->expert)) {
                lowest = score[s.expert];
                victim = &s;
            }
        }
        EXTENSA_ASSERT_MSG(victim, "expert cache smaller than one window");
        return uint32_t(victim->expert);
    }

    // Make room for one more expert. The next moves may write to the slot, or
    // the first ones after its save.
    void evict() {
        const uint32_t e = find_victim();
        const Region from = cache[slot_of[e]].region;
        uncache(e);
        const uint32_t slot = cache_free.back();
        cache_free.pop_back();
        RamSlot* s = ram.empty() ? nullptr : ram_slot_for(e);
        const bool apart = s && saves_apart();
        if (apart) leaving.push_back({kUnsent, slot});
        else cache_freed.push_back(slot);
        if (!s) return;
        s->expert = int32_t(e);
        s->saved = apart ? kUnsent : 0;
        ram_of[e] = int32_t(s - ram.data());
        // The slot may be that of an expert evicted a moment ago.
        auto& list = apart ? saves : moves;
        const auto same = std::ranges::find(list, s->region.addr, [](const Move& m) { return m.to.addr; });
        if (same != list.end()) {
            same->from = from;
            return;
        }
        list.push_back({from, s->region});
        if (apart) saving.push_back(uint32_t(ram_of[e]));
    }

    // Count the experts routed for `n` tokens, protect the cached ones from
    // eviction and list the others. Returns false on an invalid route.
    bool find_missing(uint32_t layer, const Route* routed, uint32_t n, std::array<uint32_t, S::kNumExperts>& missing,
                      uint32_t& misses, std::string& err) {
        const uint32_t base = layer * S::kNumExperts;
        misses = 0;
        ++epoch;
        // Uses decay from token to token, but never below the average use of
        // the window, which tells what the next long window will need.
        const double average = (1 - std::exp2(-kCacheDecayLog2 * n)) / (n * (1 - std::exp2(-kCacheDecayLog2)));
        for (uint32_t t = 0; t < n; ++t) {
            const double use_log2 = std::log2(std::max(average, std::exp2(-kCacheDecayLog2 * (n - 1 - t))));
            for (const uint32_t id : routed[t].ids) {
                if (id >= S::kNumExperts) {
                    err = "router returned an invalid expert";
                    return false;
                }
                const uint32_t e = base + id;
                ++uses[e];
                // log2(2^score + 2^now), which never needs rescaling.
                const double now = double(clock) * kCacheDecayLog2 + use_log2, hi = std::max(score[e], now);
                score[e] = hi + std::log2(1 + std::exp2(std::min(score[e], now) - hi));
                if (seen[e] == epoch) continue;
                seen[e] = epoch;
                ++stats.lookups;
                if (slot_of[e] >= 0) cache[slot_of[e]].epoch = epoch;
                else if (!layers[layer].resident[id]) missing[misses++] = e;
            }
        }
        stats.misses += misses;
        return true;
    }

    // Called after the router ran and its submission finished. Leaves a command
    // buffer open in which every expert routed by this window has an address.
    bool fetch_experts(uint32_t layer, uint32_t n, std::string& err) {
        std::array<uint32_t, S::kNumExperts> missing;
        uint32_t misses = 0;
        if (!find_missing(layer, static_cast<const Route*>(readback.mapped), n, missing, misses, err) ||
            !(misses ? load_experts(std::span(missing).first(misses), err) : begin(err))) return false;
        barrier();
        return true;
    }

    Route* stream_guesses(uint32_t layer) const {
        return reinterpret_cast<Route*>(static_cast<uint8_t*>(readback.mapped) + guess_routes_at) + layer * kStreamTokens;
    }

    bool guesses_after(uint32_t layer, uint32_t end) const {
        return ahead.started() && layer + 1 < end && layers[layer + 1].residents != S::kNumExperts && !layers[layer + 1].files.empty();
    }

    void expect_next(uint32_t layer, uint32_t n) {
        const Layer& next = layers[layer + 1];
        ReadAhead::Guesses g{reinterpret_cast<const uint32_t*>(stream_guesses(layer)), n, kRouteWords, S::kTopK, kUnrouted, (layer + 1) * S::kNumExperts, {}};
        for (uint32_t id = 0; id < S::kNumExperts; ++id)
            g.known[id] = slot_of[g.base + id] >= 0 || ram_of[g.base + id] >= 0 || next.resident[id] || next.host[id];
        ahead.expect(g);
    }

    // The scales of an expert are known. Everything else takes six reads.
    static void add_reads(const ExpertFile& f, uint8_t* to, std::vector<IoReadReq>& out) {
        for (uint32_t k = 0; k < 6; ++k) out.push_back({f.shard[k], f.offset[k], kPartBytes[k], to + kPartOff[k]});
        std::array<float, S::kScalesMetaBytes / sizeof(float)> scales{};
        for (uint32_t k = 0; k < 3; ++k) scales[1 + 2 * k] = f.scale[k];
        std::memcpy(to + S::kMetaOff, scales.data(), sizeof(scales));
    }

    // Read experts from host memory or the disk, each to its address in `to`.
    bool read_experts(std::span<const uint32_t> experts, std::span<uint8_t* const> to, std::string& err) {
        const auto start = std::chrono::steady_clock::now();
        reads.clear();
        for (uint32_t i = 0; i < experts.size(); ++i) {
            const uint32_t e = experts[i], id = e % S::kNumExperts;
            const Layer& l = layers[e / S::kNumExperts];
            if (l.host[id]) {
                std::memcpy(to[i], l.host[id], S::kExpertSlotBytes);
                continue;
            }
            add_reads(l.files[id], to[i], reads);
            stats.file_bytes += std::accumulate(kPartBytes.begin(), kPartBytes.end(), uint64_t(0));
        }
        if (!reads.empty() && !disk.read_batch(reads.data(), reads.size(), err)) return false;
        stats.load_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        return true;
    }

    // A slot of the second level for an expert that leaves VRAM, or null if
    // everything there is worth more.
    RamSlot* ram_slot_for(uint32_t expert) {
        if (!ram_free.empty()) {
            RamSlot* slot = &ram[ram_free.back()];
            ram_free.pop_back();
            return slot;
        }
        RamSlot* victim = nullptr;
        for (auto& s : ram)
            if (s.expert >= 0 && (!victim || score[s.expert] < score[victim->expert])) victim = &s;
        if (!victim || score[victim->expert] >= score[expert]) return nullptr;
        ram_of[victim->expert] = -1;
        return victim;
    }

    // Give each of up to kStagingSlots experts a cache slot and its content.
    // What is not in the second level is read to the staging buffer, from
    // `base_slot` on. The GPU can then run `moves` in any order. The first queue
    // has done, or will do without the host, its work up to `after`. Guesses
    // below expert `next` are no longer useful.
    bool plan_moves(std::span<const uint32_t> experts, uint32_t base_slot, uint64_t after, uint32_t next, std::string& err) {
        moves.clear();
        std::array<uint32_t, kStagingSlots> absent;
        std::array<uint8_t*, kStagingSlots> to;
        std::array<std::pair<uint32_t, uint32_t>, ReadAhead::kSlots> guessed;  // expert and its slot
        std::array<int32_t, kStagingSlots> placed;  // slot that receives the expert in the background, or -1
        uint32_t n = 0, guesses = 0, in_place = 0;
        uint64_t saved = 0;
        placed.fill(-1);
        for (const uint32_t e : experts) {
            Region from;
            if (const int32_t r = ram_of[e]; r >= 0) {
                from = ram[r].region;
                saved = std::max(saved, ram[r].saved);
                ram[r].expert = ram_of[e] = -1;
                ram_freed.push_back(uint32_t(r));
                ++stats.ram_hits;
            } else if (const int32_t g = ahead.started() ? ahead.take(e) : -1; g >= 0) {
                const uint64_t at = g * S::kExpertSlotBytes;
                from = {guess_staging.buf, at, guess_staging_addr + at, S::kExpertSlotBytes};
                guessed[guesses++] = {e, uint32_t(g)};
                ++stats.guess_hits;
            } else {
                const uint64_t at = (base_slot + n) * S::kExpertSlotBytes;
                from = {staging.buf, at, staging_addr + at, S::kExpertSlotBytes};
                absent[n] = e;
                to[n++] = static_cast<uint8_t*>(staging.mapped) + at;
            }
            moves.push_back({from, {}});
        }
        if (ahead.started()) ahead.drop_below(next);
        const auto arriving = [&](const Region& r) {
            return r.buf == staging.buf || (r.buf == guess_staging.buf && !ahead.ready(uint32_t(r.offset / S::kExpertSlotBytes)));
        };
        if (std::ranges::any_of(moves, arriving, &Move::from)) {
            // The disk takes a while, so the second queue loads what is here.
            if (saved == kUnsent && !send_saves(after, err)) return false;
            for (uint32_t i = 0; i < moves.size() && saves_apart() && !cache_free.empty(); ++i) {
                const Region from = moves[i].from;
                if (arriving(from)) continue;
                placed[i] = int32_t(cache_free.back());
                cache_free.pop_back();
                loads.push_back({from, cache[placed[i]].region});
                moves[i].from = {};
                ++in_place;
            }
            if (!send_copies(loads, after, err)) return false;
            saved = copies_sent;
            if (!send_saves(after, err)) return false;
        }
        if (n) {
            ahead.yield(true);
            const bool ok = read_experts(std::span(absent).first(n), std::span(to).first(n), err);
            ahead.yield(false);
            if (!ok) return false;
        }
        for (const auto& [e, g] : std::span(guessed).first(guesses)) {
            uint8_t* const host = ahead.data(g);
            if (!ahead.await(g) && !read_experts(std::span(&e, 1), std::span(&host, 1), err)) return false;
        }
        if (!open_slots(saved, experts.size() - in_place, after, err)) return false;
        for (uint32_t i = 0; i < experts.size(); ++i) {
            const uint32_t e = experts[i];
            if (cached == cache_limit) evict();
            slot_of[e] = placed[i];
            if (placed[i] < 0) {
                slot_of[e] = int32_t(cache_free.back());
                cache_free.pop_back();
            }
            ++cached;
            CacheSlot& slot = cache[slot_of[e]];
            slot.expert = int32_t(e);
            slot.epoch = epoch;
            *table_entry(e) = slot.region.addr;
            moves[i].to = slot.region;
        }
        if (in_place) std::erase_if(moves, [](const Move& m) { return !m.from.buf; });
        // The slots just read may be written by the next moves, not by these.
        ram_free.insert(ram_free.end(), ram_freed.begin(), ram_freed.end());
        ram_freed.clear();
        cache_free.insert(cache_free.end(), cache_freed.begin(), cache_freed.end());
        cache_freed.clear();
        return true;
    }

    // Copy experts to the cache, each named once and none cached yet. Leaves a
    // command buffer open.
    bool load_experts(std::span<const uint32_t> experts, std::string& err) {
        // While the GPU copies one half of the staging buffer, the disk fills the other.
        constexpr uint32_t half = kStagingSlots / 2;
        const uint32_t total = uint32_t(experts.size());
        for (uint32_t first = 0; first < total; first += half) {
            const uint32_t count = std::min(half, total - first), base_slot = first / half % 2 * half;
            if (first && !submit(err)) return false;
            if (!plan_moves(experts.subspan(first, count), base_slot, work_value, 0, err) || !begin(err)) return false;
            barrier();
            for (const auto& [from, to] : moves) copy(from.buf, from.offset, to.buf, to.offset, S::kExpertSlotBytes);
        }
        return true;
    }

    // ---- Streams ----
    // A short window runs as one stream of commands. After each router the GPU
    // hands the routes to the host, and the next part of the commands, already
    // submitted, waits until the host has found or read the experts. This
    // avoids a round trip per layer, which costs more than the layer itself.

    Route* stream_routes(uint32_t layer) const { return static_cast<Route*>(readback.mapped) + layer * kStreamTokens; }
    CopyList& copy_list(uint32_t layer) const { return static_cast<CopyList*>(copies.mapped)[layer]; }

    void record_stream_routes(const Region& from, uint64_t to, uint32_t layer, uint32_t n) {
        copy(from.buf, from.offset, readback.buf, to + layer * kStreamTokens * sizeof(Route), n * sizeof(Route));
        const VkMemoryBarrier out{46, nullptr, kCopyWrite, kHostRead};
        vkCmdPipelineBarrier(cmd, kTransfer, kHost, 0, 1, &out, 0, nullptr, 0, nullptr);
    }

    // The next part of the stream starts by moving the experts that the host chose.
    void record_stream_moves(uint32_t layer) {
        const VkMemoryBarrier in{46, nullptr, kHostWrite, kShaderRead | kIndirectRead};
        vkCmdPipelineBarrier(cmd, kHost, kCompute | kIndirect, 0, 1, &in, 0, nullptr, 0, nullptr);
        const uint64_t at = layer * sizeof(CopyList);
        run_indirect(kExpertCopy, CopyPush{copies_addr + at, uint32_t(S::kExpertSlotBytes / 16), 0}, {copies.buf, at, 0, 0}, 0);
        barrier();
    }

    // Wait until the GPU has written the routes of one layer.
    bool await_routes(uint32_t layer, uint32_t n, std::string& err) {
        const auto start = std::chrono::steady_clock::now();
        for (uint32_t t = 0, spins = 0; t < n; ++t) {
            for (uint32_t& id : stream_routes(layer)[t].ids) {
                while (std::atomic_ref(id).load(std::memory_order_acquire) == kUnrouted) {
                    _mm_pause();
                    if (++spins % 4096) continue;
                    if (vkGetFenceStatus(ctx.device, fence) < 0 || std::chrono::steady_clock::now() - start > std::chrono::seconds(20)) {
                        err = "Vulkan layer submission failed";
                        lost = true;
                        return false;
                    }
                }
            }
        }
        return true;
    }

    static void fill(CopyList& list, std::span<const Move> moves) {
        list.groups = {(uint32_t(S::kExpertSlotBytes / 16) + kCopyGroup - 1) / kCopyGroup, uint32_t(moves.size()), 1, 0};
        for (size_t k = 0; k < moves.size(); ++k) list.experts[k] = {moves[k].from.addr, moves[k].to.addr};
    }

    bool signal(uint64_t value, std::string& err) {
        const VkSemaphoreSignalInfo info{1000207005, nullptr, timeline, value};
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (vkSignalSemaphore(ctx.device, &info) == 0) return true;
        err = "vkSignalSemaphore failed";
        lost = true;
        return false;
    }

    // Give every waiting layer its experts. After a failure the GPU still has
    // to reach the end. The results are wrong, so absent experts get the
    // address of some cache slot.
    bool serve_stream(uint32_t first, uint32_t count, uint32_t n, std::string& err) {
        const uint64_t end = timeline_value;
        uint64_t value = end - std::ranges::count_if(std::span(layers).subspan(first, count), [](const Layer& l) { return l.residents != S::kNumExperts; });
        for (uint32_t i = first; i < first + count; ++i) {
            if (layers[i].residents == S::kNumExperts) continue;
            if (!await_routes(i, n, err)) return false;
            std::array<uint32_t, S::kNumExperts> missing;
            uint32_t misses = 0;
            const uint64_t routed = work_value - (end - value);  // the part that ended with these routes
            if (ahead.started()) ahead.forget_taken();  // that part has copied them
            const bool found = find_missing(i, stream_routes(i), n, missing, misses, err);
            if (found && guesses_after(i, first + count)) expect_next(i, n);
            if (!found || !plan_moves(std::span(missing).first(misses), 0, routed, (i + 1) * S::kNumExperts, err)) {
                for (uint32_t e = i * S::kNumExperts; e < (first + count) * S::kNumExperts; ++e)
                    if (uint64_t& entry = *table_entry(e); !entry) entry = cache[0].region.addr;
                for (uint32_t k = i; k < first + count; ++k) fill(copy_list(k), {});
                std::string ignored;
                signal(end, ignored);
                return false;
            }
            fill(copy_list(i), moves);
            if (!signal(++value, err)) return false;
        }
        return true;
    }
};

VkLayers::Reader VkLayers::safetensors(const SafeTensorsArchive& archive) {
    return [&archive](const std::string& name, uint64_t rows, uint64_t cols, Kind kind, void* dst, std::string& err) {
        const auto* t = archive.find(name);
        if (!t) {
            err = "missing tensor " + name;
            return false;
        }
        const uint64_t count = rows * cols;
        if (kind == Kind::Bytes) {
            if (t->nbytes == count) return archive.read_tensor(*t, dst, err);
        } else if (!t->shape.empty() && uint64_t(t->shape[0]) == rows && uint64_t(t->numel()) == count) {
            const size_t width = t->dtype == DType::BF16 ? 2 : 4;
            if (t->nbytes == count * width) {
                if (t->dtype == DType::BF16 && kind == Kind::Bf16) return archive.read_tensor(*t, dst, err);
                if (t->dtype == DType::F32 && kind == Kind::F32) return archive.read_tensor(*t, dst, err);
                if (t->dtype == DType::BF16 && kind == Kind::F32) {
                    std::vector<uint16_t> bits(count);
                    if (!archive.read_tensor(*t, bits.data(), err)) return false;
                    for (size_t i = 0; i < count; ++i)
                        static_cast<float*>(dst)[i] = std::bit_cast<float>(uint32_t(bits[i]) << 16);
                    return true;
                }
            }
        }
        err = "unexpected shape or type for " + name;
        return false;
    };
}

bool VkLayers::init(Gpu& gpu, std::string& err, float eps, double rope_theta, uint32_t context) {
    release();
    const Context* ctx = gpu.context();
    if (!ctx || !ctx->packed_q6) {
        err = "a discrete Vulkan device is required";
        return false;
    }
    if (!std::isfinite(eps) || eps <= 0 || !std::isfinite(rope_theta) || rope_theta < 1) {
        err = "invalid RMSNorm epsilon or RoPE theta";
        return false;
    }
    if (context < S::kIdxCompressRatio || context > kMaxContext || context % S::kIdxCompressRatio) {
        err = "the context must be a multiple of 4 up to " + std::to_string(kMaxContext);
        return false;
    }
    impl_ = new Impl();
    auto& m = *impl_;
    m.gpu = &gpu;
    m.ctx = *ctx;
    m.eps = eps;
    m.theta = rope_theta;
    m.context = context;
    if (!m.load_functions(err)) {
        // Some destroy functions may be missing, and nothing was created yet.
        delete impl_;
        impl_ = nullptr;
        return false;
    }
    auto fail = [&](const char* what) {
        if (err.empty()) err = what;
        release();
        return false;
    };
    err.clear();

    struct { VkFlags stages; uint32_t offset, size; } range{0x20u, 0, kPushBytes};
    const VkPipelineLayoutCreateInfo pl{30, nullptr, 0, 0, nullptr, 1, &range};
    if (m.vkCreatePipelineLayout(m.ctx.device, &pl, nullptr, &m.layout) != 0) return fail("Vulkan pipeline layout failed");
    const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg32{1000225001, nullptr, 32u};
    auto pipeline = [&](Pipe id, const auto& spv) {
        const VkShaderModuleCreateInfo info{16, nullptr, 0, sizeof(spv), spv};
        VkShaderModule shader{};
        if (m.vkCreateShaderModule(m.ctx.device, &info, nullptr, &shader) != 0) return false;
        const VkComputePipelineCreateInfo ci{
            29, nullptr, 0,
            {18, m.ctx.require_subgroup32 ? &sg32 : nullptr, 0, 0x20u, shader, "main", nullptr}, m.layout, 0, -1};
        const bool ok = m.vkCreateComputePipelines(m.ctx.device, 0, 1, &ci, nullptr, &m.pipes[id]) == 0;
        m.vkDestroyShaderModule(m.ctx.device, shader, nullptr);
        return ok;
    };
    if (!pipeline(kBf16, vk_spv::kSpvGemvBf16) || !pipeline(kRouter, vk_spv::kSpvRouterTop8) ||
        !pipeline(kQ6, vk_spv::kSpvGemvQ6) || !pipeline(kRms, vk_spv::kSpvRmsNorm) ||
        !pipeline(kQsaPrep, vk_spv::kSpvQsaPrep) || !pipeline(kQsaDecode, vk_spv::kSpvQsaDecode) ||
        !pipeline(kGdnPrep, vk_spv::kSpvGdnPrep) || !pipeline(kGdnRecurrent, vk_spv::kSpvGdnRecurrent) ||
        !pipeline(kGdnOutput, vk_spv::kSpvGdnOutput) || !pipeline(kExpertUp, vk_spv::kSpvExpertUp) ||
        !pipeline(kExpertDown, vk_spv::kSpvExpertDown) || !pipeline(kSilu, vk_spv::kSpvHcSilu) ||
        !pipeline(kMix, vk_spv::kSpvHcMix) || !pipeline(kResidual, vk_spv::kSpvHcResidual) ||
        !pipeline(kSwiglu, vk_spv::kSpvSwiglu) || !pipeline(kPlan, vk_spv::kSpvMoePlan) ||
        !pipeline(kShared, vk_spv::kSpvMoeShared) || !pipeline(kPleGate, vk_spv::kSpvPleGate) ||
        !pipeline(kPleConv, vk_spv::kSpvPleConv) || !pipeline(kQsaIndex, vk_spv::kSpvQsaIndex) ||
        !pipeline(kQsaScore, vk_spv::kSpvQsaScore) || !pipeline(kQsaSelect, vk_spv::kSpvQsaSelect) ||
        !pipeline(kGemmQ6, vk_spv::kSpvGemmQ6) || !pipeline(kGemmQ6Small, vk_spv::kSpvGemmQ6Small) || !pipeline(kGemmBf16, vk_spv::kSpvGemmBf16) ||
        !pipeline(kExpertUpGemm, vk_spv::kSpvExpertUpGemm) || !pipeline(kExpertDownGemm, vk_spv::kSpvExpertDownGemm) ||
        !pipeline(kExpertCopy, vk_spv::kSpvExpertCopy) || !pipeline(kDfConv, vk_spv::kSpvDfConv) ||
        !pipeline(kDfPrep, vk_spv::kSpvDfPrep) || !pipeline(kDfAttention, vk_spv::kSpvDfAttention) ||
        !pipeline(kVitNorm, vk_spv::kSpvVitNorm) || !pipeline(kVitPrep, vk_spv::kSpvVitPrep) ||
        !pipeline(kVitAttention, vk_spv::kSpvVitAttention) || !pipeline(kVitGelu, vk_spv::kSpvVitGelu) ||
        !pipeline(kVitAdd, vk_spv::kSpvVitAdd)) return fail("Vulkan layer pipeline creation failed");

    const VkCommandPoolCreateInfo cp{39, nullptr, 0x2u, m.ctx.queue_family};  // resettable buffers
    if (m.vkCreateCommandPool(m.ctx.device, &cp, nullptr, &m.cpool) != 0) return fail("Vulkan command pool failed");
    const VkCommandBufferAllocateInfo cb{40, nullptr, m.cpool, 0, uint32_t(m.cmds.size())};
    const VkFenceCreateInfo fi{8, nullptr, 0};
    if (m.vkAllocateCommandBuffers(m.ctx.device, &cb, m.cmds.data()) != 0 ||
        m.vkCreateFence(m.ctx.device, &fi, nullptr, &m.fence) != 0) return fail("Vulkan command buffer failed");
    const VkSemaphoreTypeCreateInfo type{1000207002, nullptr, 1, 0};
    const VkFenceCreateInfo semaphore{9, &type, 0};  // VkSemaphoreCreateInfo has the same layout
    if (m.vkCreateSemaphore(m.ctx.device, &semaphore, nullptr, &m.timeline) != 0) return fail("Vulkan semaphore failed");
    if (m.ctx.second) {
        const VkCommandBufferAllocateInfo batches{40, nullptr, m.cpool, 0, kCopyBatches};
        if (m.vkAllocateCommandBuffers(m.ctx.device, &batches, m.copy_cmds.data()) != 0 ||
            m.vkCreateSemaphore(m.ctx.device, &semaphore, nullptr, &m.work_done) != 0 ||
            m.vkCreateSemaphore(m.ctx.device, &semaphore, nullptr, &m.copies_done) != 0) return fail("Vulkan second queue failed");
    }

    // HOST_VISIBLE | HOST_COHERENT, with cached memory for reads.
    const size_t table_bytes = S::kTotalExperts * sizeof(uint64_t);
    m.guess_routes_at = W * (sizeof(Route) + R * sizeof(float)) + B * (4 * H + kIndexBlocks) * sizeof(float);
    const size_t readback_bytes = m.guess_routes_at + S::kNumLayers * kStreamTokens * sizeof(Route);
    if (!m.make_buffer(m.upload, kUploadBytes, 0x6u, 0, 0x1u, nullptr) ||
        !m.make_buffer(m.readback, readback_bytes, 0x6u, 0x8u, 0x1u, nullptr) ||
        !m.make_buffer(m.copies, S::kNumLayers * sizeof(CopyList), 0x6u, 0, 0x1u, &m.copies_addr) ||
        !m.make_buffer(m.table, table_bytes, 0x6u, 0, 0x1u, &m.table_addr))
        return fail("Vulkan staging allocation failed");
    std::memset(m.table.mapped, 0, table_bytes);

    const std::pair<Region*, uint32_t> scratch[] = {
        {&m.xn, R}, {&m.gate, R}, {&m.lo, S::kHcLowRank}, {&m.block, H}, {&m.qkv, S::kGdnQkvDim}, {&m.z, S::kGdnValDim},
        {&m.alpha, S::kQsaKvDim}, {&m.beta, S::kQsaKvDim}, {&m.attn, S::kGdnValDim},
        {&m.prepared, S::kGdnQkvDim}, {&m.factors, 2 * S::kGdnValHeads}, {&m.logits, S::kNumExperts},
        {&m.sh_gate, S::kSharedInter}, {&m.sh_up, S::kSharedInter},
        {&m.sh_hidden, S::kSharedInter}, {&m.sh_out, H}, {&m.sh_scalar, 1}, {&m.moe, H},
        {&m.ple_raw, R}, {&m.ple_key, R}, {&m.ple_value, H}, {&m.ple_query, R},
        {&m.ple_gated, R}, {&m.ple_norm, R}, {&m.index_qk, S::kIdxProjOut},
        {&m.index_q, S::kIdxQHeads * S::kIdxHeadDim}, {&m.scores, context / S::kIdxCompressRatio},
        {&m.selected, kIndexBlocks}};
    for (const auto& [region, floats] : scratch)
        if (!m.alloc(*region, uint64_t(floats) * B * sizeof(float), err)) return fail("");
    const std::pair<Region*, uint32_t> window[] = {
        {&m.residual, R}, {&m.inject, S::kHcCount}, {&m.mixed, H}, {&m.routes, kRouteWords}, {&m.ple, H}, {&m.rope, 3}};
    for (const auto& [region, floats] : window)
        if (!m.alloc(*region, uint64_t(floats) * W * sizeof(float), err)) return fail("");
    if (!m.alloc(m.plan, kPlanBytes, err) || !m.alloc(m.guess_mixed, uint64_t(kStreamTokens) * H * sizeof(float), err) ||
        !m.alloc(m.guess_routes, kStreamTokens * sizeof(Route), err) ||
        !m.alloc(m.inter, uint64_t(kExpertBatch) * S::kTopK * S::kMoeInter * sizeof(float), err) ||
        !m.alloc(m.routed, uint64_t(kExpertBatch) * S::kTopK * H * sizeof(float), err)) return fail("");
    return true;
}

void VkLayers::release() {
    if (!impl_) return;
    auto& m = *impl_;
    const VkDevice dev = m.ctx.device;
    m.ahead.stop();
    if (std::string ignored; m.lost && m.timeline) m.signal(m.timeline_value + 1, ignored);  // in case a stream was abandoned
    m.vkDeviceWaitIdle(dev);
    for (const uint64_t s : {m.timeline, m.work_done, m.copies_done})
        if (s) m.vkDestroySemaphore(dev, s, nullptr);
    if (m.fence) m.vkDestroyFence(dev, m.fence, nullptr);
    if (m.cpool) m.vkDestroyCommandPool(dev, m.cpool, nullptr);
    for (auto p : m.pipes) if (p) m.vkDestroyPipeline(dev, p, nullptr);
    if (m.layout) m.vkDestroyPipelineLayout(dev, m.layout, nullptr);
    for (auto& pool : m.pools) m.free_buffer(pool);
    for (auto& pool : m.ram_pools) m.free_buffer(pool);
    for (auto* b : {&m.upload, &m.readback, &m.table, &m.staging, &m.copies, &m.head_readback, &m.guess_staging}) m.free_buffer(*b);
    delete impl_;
    impl_ = nullptr;
}

bool VkLayers::init_snapshots(uint32_t count, uint32_t banks, std::string& err) {
    bool loaded = impl_ && banks && impl_->snapshots.empty() && impl_->bank_used.size() == 1;
    for (uint32_t i = 0; loaded && i < S::kNumLayers; ++i) loaded = impl_->layers[i].loaded;
    if (!loaded) {
        err = "snapshots need all layers and a single initialization";
        return false;
    }
    std::vector<Impl::Snapshot> all(count);
    for (auto& s : all) {
        s.parts = impl_->state_regions();
        for (auto& part : s.parts)
            if (!impl_->alloc(part, part.bytes, err)) return false;
    }
    for (auto& l : impl_->layers)
        while (!l.kv.empty() && l.kv.size() < banks) {
            Region r;
            if (!impl_->alloc(r, l.kv[0].bytes, err)) return false;
            l.kv.push_back(r);
        }
    impl_->bank_used.resize(banks);
    impl_->snapshots = std::move(all);
    return true;
}

bool VkLayers::save_snapshot(uint32_t index, std::string& err) {
    const uint32_t len = impl_ ? impl_->layers[0].len : 0;
    bool aligned = len && index < impl_->snapshots.size();
    for (uint32_t i = 0; aligned && i < S::kNumLayers; ++i) aligned = impl_->layers[i].len == len;
    if (!aligned) {
        err = "no complete sequence state to save";
        return false;
    }
    auto& s = impl_->snapshots[index];
    s.len = 0;
    if (!impl_->copy_snapshot(s, true, impl_->bank, err)) return false;
    s.len = len;
    s.bank = impl_->bank;
    return true;
}

bool VkLayers::load_snapshot(uint32_t index, std::string& err) {
    if (!impl_ || index >= impl_->snapshots.size() || !impl_->snapshots[index].len) {
        err = "empty snapshot";
        return false;
    }
    auto& s = impl_->snapshots[index];
    for (auto& l : impl_->layers) l.len = 0;  // until the copy succeeds
    const uint32_t from = s.bank;
    impl_->bank = impl_->choose_bank(from, s.len);
    if (!impl_->copy_snapshot(s, false, from, err)) return false;
    auto& d = impl_->drafter;
    d.from = std::max(d.from, d.to + kDraftBlock - std::min(d.to + kDraftBlock, kDraftRing));  // what later tokens overwrote
    if (d.bank != from || d.to < s.len || d.from > s.len) d.from = s.len;
    d.to = s.len;
    d.bank = impl_->bank;
    for (auto& l : impl_->layers) l.len = s.len;
    s.bank = impl_->bank;  // the most recent copy outlives the other one
    return true;
}

uint64_t VkLayers::state_bytes() const {
    uint64_t bytes = 0;
    if (impl_)
        for (const auto& r : impl_->state_regions()) bytes += r.bytes;
    return bytes;
}

bool VkLayers::read_state(std::span<uint8_t> out, std::string& err) {
    if (!impl_ || !impl_->layers[0].len || impl_->provisional.kept || out.size() != state_bytes()) {
        err = "no complete sequence state to read";
        return false;
    }
    auto& m = *impl_;
    for (const auto& r : m.state_regions()) {
        for (uint64_t at = 0, n; at < r.bytes; at += n) {
            n = std::min<uint64_t>(m.readback.bytes, r.bytes - at);
            if (!m.begin(err)) return false;
            m.barrier();
            m.copy(r.buf, r.offset + at, m.readback.buf, 0, n);
            if (!m.flush(err)) return false;
            std::memcpy(out.data() + at, m.readback.mapped, n);
        }
        out = out.subspan(r.bytes);
    }
    return true;
}

bool VkLayers::read_page(uint32_t page, std::span<uint8_t> out, std::string& err) {
    const uint32_t len = impl_ ? impl_->layers[0].len : 0;
    if (uint64_t(page) * kPageTokens >= len || out.size() != page_bytes() || impl_->readback.bytes < page_bytes()) {
        err = "no such page of the attention cache";
        return false;
    }
    auto& m = *impl_;
    if (!m.begin(err)) return false;
    m.barrier();
    m.for_page(page, [&](const Region& r, uint64_t from, uint64_t to, uint64_t n) { m.copy(r.buf, r.offset + from, m.readback.buf, to, n); });
    if (!m.flush(err)) return false;
    // Another sequence may have left something after the end of this one.
    std::ranges::fill(out, uint8_t(0));
    const uint64_t used = std::min<uint64_t>(kPageTokens, len - page * kPageTokens);
    bool keys = false;
    m.for_page(page, [&](const Region&, uint64_t, uint64_t to, uint64_t) {
        const uint64_t n = keys ? used / S::kIdxCompressRatio * S::kIdxHeadDim * sizeof(float) : used * 2 * S::kQsaKvHeads * kKvRowBytes;
        std::memcpy(out.data() + to, static_cast<const uint8_t*>(m.readback.mapped) + to, n);
        keys = !keys;
    });
    return true;
}

bool VkLayers::load_state(std::span<const uint8_t> state, std::string& err) {
    if (!impl_ || state.size() != state_bytes()) {
        err = "the saved state has another size";
        return false;
    }
    auto& m = *impl_;
    m.bank = m.choose_bank(m.bank, 0);
    m.provisional = {};
    for (auto& l : m.layers) l.len = 0;
    for (const auto& r : m.state_regions()) {
        if (!m.send(r, state.data(), r.bytes, err)) return false;
        state = state.subspan(r.bytes);
    }
    return true;
}

bool VkLayers::load_page(uint32_t page, std::span<const uint8_t> data, std::string& err) {
    if (!impl_ || uint64_t(page) * kPageTokens >= impl_->context || data.size() != page_bytes() || impl_->upload.bytes < page_bytes()) {
        err = "a saved page does not fit the attention cache";
        return false;
    }
    auto& m = *impl_;
    if (!m.wait(err)) return false;
    std::memcpy(m.upload.mapped, data.data(), data.size());
    if (!m.begin(err)) return false;
    m.barrier();
    m.for_page(page, [&](const Region& r, uint64_t to, uint64_t from, uint64_t n) { m.copy(m.upload.buf, from, r.buf, r.offset + to, n); });
    m.barrier();
    return m.flush(err);
}

bool VkLayers::finish_load(uint32_t len, std::string& err) {
    if (!impl_ || !len || len > impl_->context) {
        err = "the saved state does not fit the context";
        return false;
    }
    auto& d = impl_->drafter;  // it has not seen these tokens, as after a change of bank
    d.from = d.to = len;
    d.bank = impl_->bank;
    for (auto& l : impl_->layers) l.len = len;
    return true;
}

bool VkLayers::has_snapshot(uint32_t index) const {
    return impl_ && index < impl_->snapshots.size() && impl_->snapshots[index].len;
}

uint32_t VkLayers::context() const { return impl_ ? impl_->context : 0; }

bool VkLayers::healthy() const { return impl_ && !impl_->lost; }
uint64_t VkLayers::ram_bytes() const { return impl_ ? impl_->ram.size() * S::kExpertSlotBytes : 0; }
VkLayers::CacheStats VkLayers::cache_stats() const {
    CacheStats s = impl_ ? impl_->stats : CacheStats{};
    if (impl_) s.guess_reads = impl_->ahead.reads();
    return s;
}
uint64_t VkLayers::vram_bytes() const { return impl_ ? impl_->vram : 0; }
uint32_t VkLayers::last_submissions() const { return impl_ ? impl_->submissions : 0; }

bool VkLayers::load_layer(uint32_t layer, const Reader& read, std::string& err) {
    if (!impl_ || layer >= S::kNumLayers || impl_->layers[layer].loaded) {
        err = "layer index is invalid or already loaded";
        return false;
    }
    auto& m = *impl_;
    auto& l = m.layers[layer];
    const std::string p = "model.language_model.layers." + std::to_string(layer);
    auto q6 = [&](Region& out, const std::string& name, uint32_t rows, uint32_t cols) {
        return m.store_q6(out, read, name + ".weight", rows, cols, err);
    };
    auto bf16 = [&](Region& out, const std::string& name, uint32_t rows, uint32_t cols) {
        return m.store_bf16(out, read, name + ".weight", rows, cols, err);
    };
    if (!m.store_hc(l.attn_hc, read, p + ".attn_hyper_connection", err) ||
        !m.store_hc(l.mlp_hc, read, p + ".mlp_hyper_connection", err)) return false;

    if (S::is_qsa_layer(layer)) {
        const std::string a = p + ".self_attn.";
        constexpr uint32_t pairs = S::kQsaRopeDim / 2, gain_count = 2 * (S::kQsaHeadDim + S::kIdxHeadDim);
        std::vector<float> params(2 * pairs + gain_count);
        float* gains = params.data() + 2 * pairs;
        float* index_gains = gains + 2 * S::kQsaHeadDim;
        if (!q6(l.qkv, a + "q_proj", S::kQsaQProjOut, H) || !q6(l.in_a, a + "k_proj", S::kQsaKvDim, H) ||
            !q6(l.in_b, a + "v_proj", S::kQsaKvDim, H) || !q6(l.out, a + "o_proj", H, S::kQsaQDim) ||
            !q6(l.index, a + "indexer.index_qk_proj", S::kIdxProjOut, H) ||
            !read(a + "indexer.q_layernorm.weight", S::kIdxHeadDim, 1, Kind::F32, index_gains, err) ||
            !read(a + "indexer.k_layernorm.weight", S::kIdxHeadDim, 1, Kind::F32, index_gains + S::kIdxHeadDim, err) ||
            !read(a + "q_norm.weight", S::kQsaHeadDim, 1, Kind::F32, gains, err) ||
            !read(a + "k_norm.weight", S::kQsaHeadDim, 1, Kind::F32, gains + S::kQsaHeadDim, err)) return false;
        for (uint32_t j = 0; j < pairs; ++j) {  // RoPE frequency as a 64-bit fraction of a turn
            const double turns = std::pow(m.theta, -2.0 * j / S::kQsaRopeDim) / (2 * std::numbers::pi);
            const auto fixed = uint64_t(std::ldexp(turns, 64));
            params[j] = std::bit_cast<float>(uint32_t(fixed >> 32));
            params[pairs + j] = std::bit_cast<float>(uint32_t(fixed));
        }
        for (uint32_t j = 0; j < gain_count; ++j) gains[j] += 1.0f;
        params.push_back(std::bit_cast<float>(uint32_t(m.rope.addr)));
        params.push_back(std::bit_cast<float>(uint32_t(m.rope.addr >> 32)));
        if (!m.store(l.params, params.data(), params.size() * sizeof(float), err) ||
            !m.alloc(l.history, kIndexTail * sizeof(float), err) ||
            !m.alloc(l.kv.emplace_back(), kv_bytes(m.context) / S::kNumQsaLayers, err)) return false;
    } else {
        const std::string a = p + ".linear_attn.";
        constexpr uint32_t taps = S::kGdnQkvDim * S::kGdnConvKernel, heads = S::kGdnValHeads;
        std::vector<float> params(taps + 2 * heads + S::kGdnHeadDim);
        float* bias = params.data() + taps;
        float* neg = bias + heads;
        if (!q6(l.qkv, a + "in_proj_qkv", S::kGdnQkvDim, H) || !q6(l.z, a + "in_proj_z", S::kGdnValDim, H) ||
            !q6(l.out, a + "out_proj", H, S::kGdnValDim) || !bf16(l.in_a, a + "in_proj_a", heads, H) ||
            !bf16(l.in_b, a + "in_proj_b", heads, H) ||
            !read(a + "conv1d.weight", S::kGdnQkvDim, S::kGdnConvKernel, Kind::F32, params.data(), err) ||
            !read(a + "dt_bias", heads, 1, Kind::F32, bias, err) || !read(a + "A_log", heads, 1, Kind::F32, neg, err) ||
            !read(a + "norm.weight", S::kGdnHeadDim, 1, Kind::F32, neg + heads, err)) return false;
        for (uint32_t h = 0; h < heads; ++h) neg[h] = float(-std::exp(double(neg[h])));
        if (!m.store(l.params, params.data(), params.size() * sizeof(float), err) ||
            !m.alloc(l.history, uint64_t(S::kGdnConvKernel - 1) * S::kGdnQkvDim * sizeof(float), err) ||
            !m.alloc(l.state, uint64_t(S::kGdnValDim) * S::kGdnHeadDim * sizeof(uint16_t), err)) return false;
    }

    const std::string e = p + ".mlp.";
    if (!bf16(l.router, e + "gate", S::kNumExperts, H) ||
        !bf16(l.gate, e + "shared_expert.gate_proj", S::kSharedInter, H) ||
        !bf16(l.up, e + "shared_expert.up_proj", S::kSharedInter, H) ||
        !bf16(l.down, e + "shared_expert.down_proj", H, S::kSharedInter) ||
        !bf16(l.scalar, e + "shared_expert_gate", 1, H)) return false;

    if (layer == S::kPleLayerIndex) {
        const std::string q = p + ".ple.";
        std::vector<float> conv(R * 4);
        if (!q6(l.ple_key, q + "key_proj", R, H) || !q6(l.ple_value, q + "value_proj", H, H) ||
            !read(q + "conv1d.weight", R, 4, Kind::F32, conv.data(), err) ||
            !m.store(l.ple_conv, conv.data(), conv.size() * sizeof(float), err) ||
            !m.store_gain(l.ple_norm_conv, read, q + "norm_conv.weight", R, err) ||
            !m.store_gain(l.ple_norm_key, read, q + "norm_key.weight", R, err) ||
            !m.store_gain(l.ple_norm_query, read, q + "norm_query.weight", R, err) ||
            !m.alloc(l.ple_history, uint64_t(9) * R * sizeof(float), err)) return false;
    }
    l.loaded = true;
    return true;
}

bool VkLayers::load_head(const SafeTensorsArchive& archive, std::string& err, LoraAdapter* lora) {
    if (!impl_ || !impl_->head.empty()) {
        err = "output head already loaded";
        return false;
    }
    auto& m = *impl_;
    const std::string p = "model.language_model.hyper_connection_mixer.", name = "lm_head.weight";
    const auto read = safetensors(archive);
    const auto* t = archive.find(name);
    if (!t || t->dtype != DType::BF16 || t->nbytes != uint64_t(S::kVocabSize) * H * sizeof(uint16_t)) {
        err = "missing or invalid tensor " + name;
        return false;
    }
    if (!m.store_gain(m.final_hc.norm, read, p + "hc_norm.weight", R, err) ||
        !m.store_q6(m.final_hc.down, read, p + "input_mix_weight_down.weight", S::kHcLowRank, R, err) ||
        !m.store_bf16(m.final_hc.up, read, p + "input_mix_weight_up.weight", R, S::kHcLowRank, err)) return false;
    const LoraPair* add = lora ? lora->find(name) : nullptr;
    const uint8_t *a = nullptr, *b = nullptr;
    if (lora) {
        if (!add || lora->pair_count() != 1 || add->rows != S::kVocabSize || add->cols != H) {
            err = "the Vulkan build only supports LoRA adapters of lm_head alone";
            return false;
        }
        if (!(a = lora->archive().tensor_ptr(*add->a, err)) || !(b = lora->archive().tensor_ptr(*add->b, err))) return false;
    }
    const uint64_t bytes = uint64_t(kLogitRows) * S::kVocabSize * sizeof(float);
    if (!m.alloc(m.head_logits, bytes, err)) return false;
    if (!m.make_buffer(m.head_readback, bytes, 0x6u, 0x8u, 0x1u, nullptr)) {
        err = "Vulkan staging allocation failed";
        return false;
    }
    std::vector<uint16_t> w;
    std::vector<Region> tiles;
    TensorInfo part = *t;
    for (uint32_t at = 0; at < S::kVocabSize; at += kHeadTile) {
        const uint32_t rows = std::min(kHeadTile, S::kVocabSize - at);
        w.resize(size_t(rows) * H);
        part.shape = {rows, H};
        part.file_offset = t->file_offset + uint64_t(at) * H * sizeof(uint16_t);
        part.nbytes = w.size() * sizeof(uint16_t);
        if (!archive.read_tensor(part, w.data(), err) ||
            (add && !lora_merge_bf16_cpu_inplace(w.data(), a, add->a->dtype, b + uint64_t(at) * add->rank * dtype_bytes(add->b->dtype),
                                                 add->b->dtype, rows, H, add->rank, add->scale, err)) ||
            !m.pack_q6(tiles.emplace_back(), w, name, rows, H, err)) return false;
    }
    m.head = std::move(tiles);
    return true;
}

bool VkLayers::dense_bf16() {
    static const bool on = [] {
        const char* v = std::getenv("EXTENSA_DENSE_BF16");
        return v && std::atoi(v) != 0;
    }();
    return on;
}

bool VkLayers::read_expert(uint32_t layer, uint32_t id, const Reader& read, std::span<uint8_t> slot, std::string& err) {
    if (layer >= S::kNumLayers || id >= S::kNumExperts || slot.size() != S::kExpertSlotBytes) {
        err = "invalid expert index or slot size";
        return false;
    }
    const std::string p = "model.language_model.layers." + std::to_string(layer) + ".mlp.experts." + std::to_string(id);
    std::fill(slot.begin() + S::kMetaOff, slot.end(), uint8_t(0));
    auto projection = [&](const char* name, uint64_t data, uint64_t scales, uint32_t meta) {
        const std::string n = p + name;
        return read(n + ".weight", S::kGateDataBytes, 1, Kind::Bytes, slot.data() + data, err) &&
               read(n + ".weight_scale", S::kGateScaleBytes, 1, Kind::Bytes, slot.data() + scales, err) &&
               read(n + ".weight_scale_2", sizeof(float), 1, Kind::Bytes,
                    slot.data() + S::kMetaOff + meta * sizeof(float), err);
    };
    return projection(".gate_proj", S::kGateDataOff, S::kGateScaleOff, 1) &&
           projection(".up_proj", S::kUpDataOff, S::kUpScaleOff, 3) &&
           projection(".down_proj", S::kDownDataOff, S::kDownScaleOff, 5);
}

bool VkLayers::load_expert(uint32_t layer, uint32_t id, std::span<const uint8_t> slot, std::string& err) {
    if (!impl_ || layer >= S::kNumLayers || id >= S::kNumExperts || slot.size() != S::kExpertSlotBytes ||
        impl_->layers[layer].resident[id]) {
        err = "expert is invalid or already resident";
        return false;
    }
    auto& l = impl_->layers[layer];
    Region region;
    if (!impl_->store(region, slot.data(), slot.size(), err)) return false;
    impl_->uncache(layer * S::kNumExperts + id);
    l.resident[id] = region.addr;
    static_cast<uint64_t*>(impl_->table.mapped)[size_t(layer) * S::kNumExperts + id] = region.addr;
    ++l.residents;
    return true;
}

bool VkLayers::init_expert_cache(uint32_t slots, std::string& err, uint32_t ram_slots) {
    if (!impl_ || !impl_->cache.empty() || slots < kMinCacheSlots || slots > S::kTotalExperts) {
        err = "expert cache size is invalid or already set";
        return false;
    }
    auto& m = *impl_;
    // HOST_VISIBLE | HOST_COHERENT, outside VRAM.
    if (!m.staging.buf && !m.make_buffer(m.staging, kStagingSlots * S::kExpertSlotBytes, 0x6u, 0, 0x1u, &m.staging_addr)) {
        m.free_buffer(m.staging);
        err = "Vulkan staging allocation failed";
        return false;
    }
    std::vector<CacheSlot> cache(slots + kStagingSlots);
    for (uint32_t i = 0; i < cache.size(); ++i) {
        const size_t before = m.pools.size();
        if (!m.alloc(cache[i].region, S::kExpertSlotBytes, err)) return false;
        if (m.pools.size() > before) m.shelves.push_back({before, i, 0});
        if (!m.shelves.empty()) ++m.shelves.back().count;
    }
    if (!m.shelves.empty()) m.shelves.pop_back();  // the last buffer has room for other things
    m.cache = std::move(cache);
    m.cache_limit = slots;
    m.cache_freed.reserve(kStagingSlots);
    m.slot_of.assign(S::kTotalExperts, -1);
    m.score.assign(S::kTotalExperts, -INFINITY);
    m.seen.assign(S::kTotalExperts, 0);
    m.uses.assign(S::kTotalExperts, 0);
    m.reads.reserve(kStagingSlots * 6);
    m.moves.reserve(2 * kStagingSlots);
    m.saves.reserve(kStagingSlots);
    m.saving.reserve(kStagingSlots);
    m.leaving.reserve(kStagingSlots);
    m.loads.reserve(kStagingSlots);
    m.ram_of.assign(S::kTotalExperts, -1);
    // Host memory is a bonus, so take what the system gives, but not its last
    // gigabytes: without them, other programs fail.
    ram_slots = std::min(ram_slots, S::kTotalExperts - slots);
    while (m.ram.size() < ram_slots) {
        const uint32_t count = std::min<uint32_t>(ram_slots - uint32_t(m.ram.size()), kRamPoolSlots);
        GpuBuf pool;
        uint64_t addr = 0;
        if (!compat::can_reserve_bytes(count * S::kExpertSlotBytes + kReserveLeft) ||
            !m.make_buffer(pool, count * S::kExpertSlotBytes, 0x6u, 0x8u, 0x1u, &addr)) {
            m.free_buffer(pool);
            break;
        }
        m.ram_pools.push_back(pool);
        for (uint32_t i = 0; i < count; ++i) {
            const uint64_t at = i * S::kExpertSlotBytes;
            m.ram.push_back({{pool.buf, at, addr + at, S::kExpertSlotBytes}, static_cast<uint8_t*>(pool.mapped) + at});
        }
    }
    m.ram_free.reserve(m.ram.size());
    m.ram_freed.reserve(kStagingSlots);
    m.clear_cache();
    return true;
}

std::span<const uint64_t> VkLayers::expert_uses() const {
    return impl_ ? std::span<const uint64_t>(impl_->uses) : std::span<const uint64_t>{};
}

bool VkLayers::expect_experts(std::span<const float> uses, std::string& err) {
    if (!impl_ || impl_->cache.empty() || impl_->clock || uses.size() != S::kTotalExperts ||
        !std::ranges::all_of(uses, [](float u) { return std::isfinite(u) && u >= 0; })) {
        err = "expert uses are invalid, or the cache is missing or already used";
        return false;
    }
    auto& m = *impl_;
    m.expected.clear();
    m.next_expected = 0;
    // Every token uses kTopK experts per layer. An expert used at a steady rate
    // converges to the score rate / (1 - decay).
    const double total = std::accumulate(uses.begin(), uses.end(), 0.0);
    const double scale = double(S::kNumLayers * S::kTopK) / (total * (1 - std::exp2(-kCacheDecayLog2)));
    for (uint32_t e = 0; e < S::kTotalExperts; ++e) {
        if (uses[e] == 0) continue;
        m.score[e] = std::log2(double(uses[e]) * scale);
        const Layer& l = m.layers[e / S::kNumExperts];
        const uint32_t id = e % S::kNumExperts;
        if (!l.resident[id] && (l.host[id] || !l.files.empty())) m.expected.push_back(e);
    }
    std::ranges::stable_sort(m.expected, [&](uint32_t a, uint32_t b) { return uses[a] > uses[b]; });
    return true;
}

bool VkLayers::preload_experts(uint32_t& loaded, std::string& err) {
    loaded = 0;
    if (!impl_ || impl_->lost) {
        err = "Vulkan device lost or not initialized";
        return false;
    }
    auto& m = *impl_;
    const size_t room = std::min(m.cache_limit - m.cached, kStagingSlots);
    std::array<uint32_t, kStagingSlots> batch;
    uint32_t n = 0;
    while (n < room && m.next_expected < m.expected.size()) {
        const uint32_t e = m.expected[m.next_expected++];
        if (m.slot_of[e] < 0) batch[n++] = e;
    }
    if (!n) {
        // VRAM is full. The next experts go to the second level.
        std::array<uint8_t*, kStagingSlots> to;
        if (!m.wait(err)) return false;  // the last moves may still use the free slots
        const size_t ram_room = std::min<size_t>(m.ram_free.size(), kStagingSlots);
        while (n < ram_room && m.next_expected < m.expected.size()) {
            const uint32_t e = m.expected[m.next_expected++];
            if (m.slot_of[e] >= 0 || m.ram_of[e] >= 0) continue;
            to[n] = m.ram[m.ram_free[m.ram_free.size() - 1 - n]].host;
            batch[n++] = e;
        }
        if (!n || !m.read_experts(std::span(batch).first(n), std::span(to).first(n), err)) return !n;
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t r = m.ram_free.back();
            m.ram_free.pop_back();
            m.ram[r].expert = int32_t(batch[i]);
            m.ram_of[batch[i]] = int32_t(r);
        }
        loaded = n;
        return true;
    }
    ++m.epoch;
    if (!m.load_experts(std::span(batch).first(n), err) || !m.flush(err)) {
        // As in forward(), entries may name slots whose copy never ran.
        std::string ignored;
        (void) m.wait(ignored);
        m.clear_cache();
        return false;
    }
    loaded = n;
    return true;
}

uint64_t VkLayers::lent_bytes() const { return impl_ ? impl_->lent() : 0; }

bool VkLayers::lend(uint64_t bytes, uint64_t& lent, std::string& err) {
    lent = 0;
    if (!impl_ || impl_->lost || impl_->cache.empty()) {
        err = "Vulkan device lost or expert cache missing";
        return false;
    }
    auto& m = *impl_;
    lent = m.lent();
    if (bytes > lent) {
        if (!m.wait(err) || !m.send_saves(m.work_value, err) || !m.await_copies(m.copies_sent, err)) return false;
        for (const auto& l : m.leaving) m.cache_free.push_back(l.slot);
        m.leaving.clear();
        for (auto s = m.shelves.rbegin(); s != m.shelves.rend() && lent < bytes; ++s) {
            if (!m.pools[s->pool].buf || m.cache_limit - s->count < kMinCacheSlots) continue;
            m.lend_shelf(*s);
            lent += kPoolBytes;
        }
        std::erase_if(m.cache_free, [&](uint32_t slot) { return !m.cache[slot].region.buf; });
        // The spare slots may have gone. Some of the others must take their place.
        for (++m.epoch; m.cached > m.cache_limit;) m.uncache(m.find_victim());
    } else if (!bytes && lent) {
        for (const auto& s : m.shelves)
            if (!m.pools[s.pool].buf && m.take_shelf_back(s)) lent -= kPoolBytes;
        // The most valuable of the absent experts take the room, whether they had it before or not.
        m.expected.clear();
        m.next_expected = 0;
        for (uint32_t e = 0; e < S::kTotalExperts; ++e) {
            const Layer& l = m.layers[e / S::kNumExperts];
            const uint32_t id = e % S::kNumExperts;
            if (std::isfinite(m.score[e]) && m.slot_of[e] < 0 && !l.resident[id] && (l.host[id] || !l.files.empty())) m.expected.push_back(e);
        }
        std::ranges::stable_sort(m.expected, [&](uint32_t a, uint32_t b) { return m.score[a] > m.score[b]; });
    }
    return true;
}

bool VkLayers::set_expert_files(uint32_t layer, const SafeTensorsArchive& archive, std::string& err) {
    if (!impl_ || layer >= S::kNumLayers) {
        err = "invalid layer";
        return false;
    }
    auto& m = *impl_;
    std::vector<ExpertFile> files(S::kNumExperts);
    const std::string p = "model.language_model.layers." + std::to_string(layer) + ".mlp.experts.";
    constexpr const char* names[] = {".gate_proj.weight", ".up_proj.weight", ".down_proj.weight"};
    for (uint32_t id = 0; id < S::kNumExperts; ++id) {
        for (uint32_t k = 0; k < 6; ++k) {
            const std::string name = p + std::to_string(id) + names[k / 2] + (k % 2 ? "_scale" : "");
            const auto* t = archive.find(name);
            if (!t || t->nbytes != kPartBytes[k]) {
                err = "missing or invalid tensor " + name;
                return false;
            }
            files[id].shard[k] = t->shard_index;
            files[id].offset[k] = t->file_offset;
        }
        for (uint32_t k = 0; k < 3; ++k) {
            const std::string name = p + std::to_string(id) + names[k] + "_scale_2";
            const auto* t = archive.find(name);
            if (!t || t->nbytes != sizeof(float)) {
                err = "missing or invalid tensor " + name;
                return false;
            }
            if (!archive.read_tensor(*t, &files[id].scale[k], err)) return false;
        }
    }
    std::vector<std::string> paths;
    for (const auto& shard : archive.shards()) paths.push_back(shard.path);
    if (m.shard_paths.empty()) {
        if (!m.disk.init(paths, kStagingSlots * 6, false, err)) return false;
        m.shard_paths = std::move(paths);
        const auto read = [&m](IoUringStore& disk, uint32_t e, uint8_t* to) {
            thread_local std::vector<IoReadReq> reads;
            std::string ignored;
            reads.clear();
            Impl::add_reads(m.layers[e / S::kNumExperts].files[e % S::kNumExperts], to, reads);
            return disk.read_batch(reads.data(), reads.size(), ignored);
        };
        // Guesses are a bonus, so carry on without them if something is short.
        std::string ignored;
        if (!m.make_buffer(m.guess_staging, ReadAhead::kSlots * S::kExpertSlotBytes, 0x6u, 0, 0x1u, &m.guess_staging_addr) ||
            !m.ahead.start(m.shard_paths, static_cast<uint8_t*>(m.guess_staging.mapped), S::kExpertSlotBytes, read, ignored))
            m.free_buffer(m.guess_staging);
    } else if (paths != m.shard_paths) {
        err = "all layers must read experts from the same archive";
        return false;
    }
    m.ahead.settle();
    for (uint32_t id = 0; id < S::kNumExperts; ++id) m.uncache(layer * S::kNumExperts + id);
    m.layers[layer].files = std::move(files);
    m.layers[layer].host = {};
    return true;
}

bool VkLayers::set_host_expert(uint32_t layer, uint32_t id, std::span<const uint8_t> slot, std::string& err) {
    if (!impl_ || layer >= S::kNumLayers || id >= S::kNumExperts || slot.size() != S::kExpertSlotBytes ||
        impl_->layers[layer].resident[id]) {
        err = "expert is invalid or already resident";
        return false;
    }
    impl_->uncache(layer * S::kNumExperts + id);
    impl_->layers[layer].host[id] = slot.data();
    return true;
}

bool VkLayers::forward(uint32_t first, uint32_t count, uint32_t pos, std::span<float> x, std::span<const float> ple,
                       std::string& err, Trace* trace, std::span<float> logits, bool provisional, std::span<const RopePos3D> rope) {
    const uint32_t n = x.size() / R <= W ? uint32_t(x.size() / R) : 0;
    if (!impl_ || !n || (trace && n > B) || x.size() % R || !count || first >= S::kNumLayers || count > S::kNumLayers - first) {
        err = "invalid layer range or token window";
        return false;
    }
    auto& m = *impl_;
    if (!logits.empty() && (m.head.empty() || first + count != S::kNumLayers || logits.size() % S::kVocabSize ||
                            logits.size() / S::kVocabSize > n)) {
        err = "logits need the output head, the last layer and at most one row per token";
        return false;
    }
    const bool has_ple = first <= S::kPleLayerIndex && first + count > S::kPleLayerIndex;
    if (has_ple ? ple.size() != size_t(n) * H : !ple.empty()) {
        err = "PLE embeddings must match the window when layer 1 runs, and be empty otherwise";
        return false;
    }
    if (!rope.empty() && rope.size() != n) {
        err = "RoPE places must match the window";
        return false;
    }
    const bool whole = !first && count == S::kNumLayers;
    if (provisional ? !m.drafter.loaded || !whole || !pos || n > kDraftBlock || trace : m.provisional.kept && !whole) {
        err = "a provisional window needs a drafter, a started sequence and all layers";
        return false;
    }
    for (uint32_t i = first; i < first + count; ++i) {
        const auto& l = m.layers[i];
        const std::string name = "layer " + std::to_string(i);
        bool complete = l.residents == S::kNumExperts || (!m.cache.empty() && !l.files.empty());
        if (!complete && !m.cache.empty()) {
            complete = true;
            for (uint32_t id = 0; id < S::kNumExperts; ++id) complete = complete && (l.resident[id] || l.host[id]);
        }
        if (!l.loaded || !complete) {
            err = name + (l.loaded ? " is missing experts or an expert cache" : " is not loaded");
            return false;
        }
        if (pos && pos != l.len) {
            err = name + " expects position " + std::to_string(l.len) + " or 0";
            return false;
        }
        if (S::is_qsa_layer(i) ? pos + n > m.context : pos > UINT32_MAX - n) {
            err = name + " exceeds the context length";
            return false;
        }
    }
    if (!pos) {
        const uint32_t bank = m.choose_bank(m.bank, 0);
        if (bank != m.bank)
            for (auto& l : m.layers) l.len = 0;
        m.bank = bank;
        m.provisional = {};
    }
    for (uint32_t i = first; i < first + count; ++i) m.layers[i].len = 0;  // until every submission succeeds
    m.submissions = 0;
    // Layers take turns in a long window. Forgetting all previous ones would
    // evict the experts that the next layers are about to use.
    m.clock += std::min(n, kCacheDecayTokens);
    // Table entries may name slots whose copy never ran, so any failure empties the cache.
    struct Guard {
        Impl& m;
        bool ok{false};
        ~Guard() {
            if (!ok) m.clear_cache();
        }
    } guard{m};

    const uint64_t x_bytes = x.size_bytes(), h_bytes = uint64_t(n) * H * sizeof(float);
    const bool stream = n <= kStreamTokens && !trace && !m.cache.empty();
    const uint64_t tap_base = W * (sizeof(Route) + R * sizeof(float)), tap_bytes = uint64_t(B) * H * sizeof(float);
    std::memcpy(m.upload.mapped, x.data(), x_bytes);
    if (has_ple) std::memcpy(static_cast<uint8_t*>(m.upload.mapped) + x_bytes, ple.data(), ple.size_bytes());
    auto* places = reinterpret_cast<RopePos3D*>(static_cast<uint8_t*>(m.upload.mapped) + x_bytes + h_bytes);
    for (uint32_t t = 0; t < n; ++t) places[t] = rope.empty() ? RopePos3D{int32_t(pos + t), int32_t(pos + t), int32_t(pos + t)} : rope[t];
    uint32_t part = 0;
    uint64_t wait_for = 0;  // timeline value that starts the part being recorded
    if (stream) {
        for (uint32_t i = first; i < first + count; ++i)
            for (uint32_t t = 0; t < n; ++t) {
                std::ranges::fill(m.stream_routes(i)[t].ids, kUnrouted);
                std::ranges::fill(m.stream_guesses(i)[t].ids, kUnrouted);
            }
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
    if (!m.begin(err)) return false;
    m.barrier();  // the fence is enough, but the validation layers lose track of it after a stream
    m.record_keep();
    m.copy(m.upload.buf, 0, m.residual.buf, m.residual.offset, x_bytes);
    if (has_ple) m.copy(m.upload.buf, x_bytes, m.ple.buf, m.ple.offset, h_bytes);
    m.copy(m.upload.buf, x_bytes + h_bytes, m.rope.buf, m.rope.offset, n * sizeof(RopePos3D));
    m.barrier();

    for (uint32_t i = first; i < first + count; ++i) {
        const auto& l = m.layers[i];
        const bool traced = trace && i + 1 == first + count;
        auto tap = [&](const Region& r, uint32_t index) {
            if (traced) m.copy(r.buf, r.offset, m.readback.buf, tap_base + index * tap_bytes, h_bytes);
        };
        for (uint32_t t = 0; t < n; t += B) {
            const uint32_t k = std::min(B, n - t);
            if (i == S::kPleLayerIndex) m.record_ple(l, pos + t, t, k, !provisional);
            m.record_hc_read(l.attn_hc, t, k);
            tap(m.mixed, 0);
            if (const auto s = std::ranges::find(kDraftTaps, i); m.drafter.loaded && s != kDraftTaps.end()) {
                constexpr uint64_t row = H * sizeof(float);
                Region to = m.drafter.taps.from(t, uint32_t(kDraftTaps.size()) * H);
                to.offset += uint64_t(s - kDraftTaps.begin()) * row;
                m.copy_rows(m.mixed.from(t, H), row, to, kDraftTaps.size() * row, row, k);
            }
            m.record_attention(l, S::is_qsa_layer(i), pos + t, t, k, !provisional);
            tap(m.block, 1);
            m.record_hc_write(m.block, t, k);
            m.record_hc_read(l.mlp_hc, t, k);
            m.record_router(l, t, k);
        }
        tap(m.mixed, 2);
        if (traced && S::is_qsa_layer(i))
            m.copy(m.selected.buf, m.selected.offset, m.readback.buf, tap_base + 4 * tap_bytes,
                   uint64_t(n) * kIndexBlocks * sizeof(uint32_t));
        const bool all_resident = l.residents == S::kNumExperts;
        if (stream && !all_resident) {
            // The GPU starts on this part while the next one is recorded.
            m.record_stream_routes(m.routes, 0, i, n);
            const Layer* next = m.guesses_after(i, first + count) ? &m.layers[i + 1] : nullptr;
            m.record_shared(l, 0, n, next);
            if (next) m.record_stream_routes(m.guess_routes, m.guess_routes_at, i, n);
            const bool sent = m.submit(err, false, wait_for);
            wait_for = ++m.timeline_value;
            m.cmd = m.cmds[++part];
            if (!sent || !m.open(err)) {
                m.lost = true;  // the parts already submitted wait for the host
                return false;
            }
            m.record_stream_moves(i);
        }
        else if (traced || !all_resident)
            m.copy(m.routes.buf, m.routes.offset, m.readback.buf, 0, n * sizeof(Route));
        if (!stream && !all_resident) {
            if (!m.flush(err) || !m.fetch_experts(i, n, err)) return false;
        }
        for (uint32_t t = 0; t < n; t += B) {
            const uint32_t k = std::min(B, n - t);
            if (t % kExpertBatch == 0) m.record_experts(i, t, std::min(kExpertBatch, n - t));
            if (!stream || all_resident) m.record_shared(l, t, k);
            m.record_moe(t, k);
            tap(m.moe, 3);
            m.record_hc_write(m.moe, t, k);
        }
    }
    m.copy(m.residual.buf, m.residual.offset, m.readback.buf, W * sizeof(Route), x_bytes);
    if (m.drafter.loaded && whole && !provisional) m.record_taps(pos, 0, n);
    // The host serves a stream between its submission and its end.
    const auto finish = [&] {
        if (!m.submit(err, true, wait_for)) return false;
        const bool served = (!stream || m.serve_stream(first, count, n, err)) && m.send_saves(m.work_value, err);
        std::string late;
        const bool done = !m.lost && m.wait(served ? err : late);
        if (stream && m.ahead.started()) m.ahead.clear();
        if (!done) return false;
        if (served) return true;
        // Drop the addresses that stood in for missing experts.
        for (uint32_t e = 0; e < S::kTotalExperts; ++e)
            if (!m.layers[e / S::kNumExperts].resident[e % S::kNumExperts] && m.slot_of[e] < 0) *m.table_entry(e) = 0;
        return false;
    };
    if (logits.empty() && !finish()) return false;
    for (uint32_t t = n - uint32_t(logits.size() / S::kVocabSize), first_row = t; t < n;) {
        const uint32_t k = std::min(kLogitRows, n - t);
        if (t != first_row && !m.begin(err)) return false;
        m.record_hc_read(m.final_hc, t, k);
        m.record_logits(m.mixed.from(t, H), k);
        if (!finish()) return false;
        // Each tile holds [k, rows]. Put them back in vocabulary order.
        const auto* src = static_cast<const float*>(m.head_readback.mapped);
        for (uint32_t at = 0; at < S::kVocabSize; at += kHeadTile) {
            const uint32_t rows = std::min(kHeadTile, S::kVocabSize - at);
            for (uint32_t r = 0; r < k; ++r, src += rows)
                std::memcpy(logits.data() + size_t(t + r - first_row) * S::kVocabSize + at, src, rows * sizeof(float));
        }
        t += k;
    }

    const auto* host = static_cast<const uint8_t*>(m.readback.mapped);
    std::memcpy(x.data(), host + W * sizeof(Route), x_bytes);
    if (trace) {
        std::vector<float>* taps[] = {&trace->attn_mixed, &trace->attn_out, &trace->mlp_mixed, &trace->moe_out};
        for (uint32_t k = 0; k < 4; ++k) {
            taps[k]->resize(size_t(n) * H);
            std::memcpy(taps[k]->data(), host + tap_base + k * tap_bytes, h_bytes);
        }
        trace->blocks.resize(size_t(n) * kIndexBlocks);
        std::memcpy(trace->blocks.data(), host + tap_base + 4 * tap_bytes, trace->blocks.size() * sizeof(uint32_t));
        trace->routes.resize(n);
        std::memcpy(trace->routes.data(), host, n * sizeof(Route));
    }
    for (uint32_t i = first; i < first + count; ++i) m.layers[i].len = provisional ? pos : pos + n;
    if (provisional) m.provisional = {pos, n, 0};
    guard.ok = true;
    return true;
}

bool VkLayers::has_drafter() const { return impl_ && impl_->drafter.loaded; }

bool VkLayers::load_drafter(const SafeTensorsArchive& archive, std::string& err) {
    if (!impl_ || impl_->head.empty() || impl_->drafter.loaded || !impl_->snapshots.empty()) {
        err = "the drafter needs the output head, and comes before the snapshots";
        return false;
    }
    auto& m = *impl_;
    auto& d = m.drafter;
    const auto read = safetensors(archive);
    constexpr uint32_t taps = uint32_t(kDraftTaps.size()), ff = 6144, heads = 512, dim = 128;
    const auto gain = [&](Region& out, const std::string& name, uint32_t rows, uint32_t cols = 1) {
        std::vector<float> g(size_t(rows) * cols);
        return read(name, rows, cols, Kind::F32, g.data(), err) && m.store(out, g.data(), g.size() * sizeof(float), err);
    };
    const auto q6 = [&](Region& out, const std::string& name, uint32_t rows, uint32_t cols) {
        return m.store_q6(out, read, name + ".weight", rows, cols, err);
    };
    if (!q6(d.fc, "fc", H, taps * H) || !gain(d.tap_norm, "hidden_norm.weight", H) || !gain(d.norm, "norm.weight", H) ||
        !q6(d.select, "candidate_selector.hidden_projection", kDraftRank, H)) return false;
    for (uint32_t i = 0; i < kDraftLayers; ++i) {
        auto& l = d.layers[i];
        const std::string p = "layers." + std::to_string(i) + ".", a = p + "self_attn.";
        std::vector<uint16_t> kv(size_t(heads) * H);
        if (!q6(l.q, a + "q_proj", H, H) || !q6(l.o, a + "o_proj", H, H) ||
            !read(a + "k_proj.weight", heads / 2, H, Kind::Bf16, kv.data(), err) ||
            !read(a + "v_proj.weight", heads / 2, H, Kind::Bf16, kv.data() + kv.size() / 2, err) ||
            !m.pack_q6(l.kv, kv, a + "k_proj", heads, H, err) ||
            !q6(l.gate, p + "mlp.gate_proj", ff, H) || !q6(l.up, p + "mlp.up_proj", ff, H) || !q6(l.down, p + "mlp.down_proj", H, ff) ||
            !q6(l.conv[0], p + "attention_conv.kernel_projection", 512, H) || !q6(l.conv[1], p + "mlp_conv.kernel_projection", 512, H) ||
            !gain(l.base[0], p + "attention_conv.base_kernel", 2, 2 * H) || !gain(l.base[1], p + "mlp_conv.base_kernel", 2, 2 * H) ||
            !gain(l.norm[0], p + "input_layernorm.weight", H) || !gain(l.norm[1], p + "post_attention_layernorm.weight", H)) return false;
        std::array<float, 4 * dim> params;
        for (uint32_t j = 0; j < dim / 2; ++j) {  // as for the sparse attention layers
            const auto fixed = uint64_t(std::ldexp(std::pow(m.theta, -2.0 * j / dim) / (2 * std::numbers::pi), 64));
            params[j] = std::bit_cast<float>(uint32_t(fixed >> 32));
            params[dim / 2 + j] = std::bit_cast<float>(uint32_t(fixed));
        }
        if (!read(a + "q_norm.weight", dim, 1, Kind::F32, params.data() + dim, err) ||
            !read(a + "k_norm.weight", dim, 1, Kind::F32, params.data() + 2 * dim, err) ||
            !m.store(l.params, params.data(), 3 * dim * sizeof(float), err) ||
            !m.alloc(l.ring, uint64_t(kDraftRing) * heads * sizeof(uint16_t), err) ||
            !m.alloc(l.tap_kv, uint64_t(B) * heads * sizeof(float), err)) return false;
    }
    const std::pair<Region*, uint64_t> scratch[] = {
        {&d.taps, uint64_t(W) * taps * H}, {&d.context, B * H}, {&d.xn, B * H}, {&d.x, kDraftBlock * H}, {&d.dyn, kDraftBlock * 512},
        {&d.y, kDraftBlock * H}, {&d.q, kDraftBlock * H}, {&d.kv, kDraftBlock * heads}, {&d.rotated, kDraftBlock * H},
        {&d.gate, kDraftBlock * ff}, {&d.up, kDraftBlock * ff}, {&d.hidden, kDraftBlock * ff}, {&d.features, kDraftBlock * kDraftRank}};
    for (const auto& [region, floats] : scratch)
        if (!m.alloc(*region, floats * sizeof(float), err)) return false;
    for (auto& l : m.layers) {
        const uint64_t row = kDraftBlock * sizeof(float);
        if (!m.alloc(l.kept_qkv, row * (l.state.buf ? S::kGdnQkvDim : S::kIdxProjOut), err)) return false;
        if (l.state.buf && (!m.alloc(l.kept_prepared, row * S::kGdnQkvDim, err) || !m.alloc(l.kept_factors, row * 2 * S::kGdnValHeads, err))) return false;
    }
    d.loaded = true;
    return true;
}

bool VkLayers::has_vision() const { return impl_ && impl_->vision.read; }

bool VkLayers::load_vision(Reader read, std::string& err) {
    if (!impl_ || impl_->vision.read) {
        err = "vision encoder already loaded";
        return false;
    }
    auto& m = *impl_;
    auto& v = m.vision;
    const auto host = [&](std::vector<float>& out, const std::string& name, uint32_t rows, uint32_t cols = 1) {
        out.resize(size_t(rows) * cols);
        return read("model.visual." + name, rows, cols, Kind::F32, out.data(), err);
    };
    std::vector<float> a, b;
    const auto bias = [&](Region& out, const std::string& name, uint32_t n) {
        return host(a, name + ".bias", n) && m.store(out, a.data(), n * sizeof(float), err);
    };
    const auto norm = [&](Region& out, const std::string& name) {
        if (!host(a, name + ".weight", kVitDim) || !host(b, name + ".bias", kVitDim)) return false;
        a.insert(a.end(), b.begin(), b.end());
        return m.store(out, a.data(), a.size() * sizeof(float), err);
    };
    for (uint32_t i = 0; i < kVitBlocks; ++i) {
        auto& k = v.blocks[i];
        const std::string p = "blocks." + std::to_string(i) + ".";
        if (!norm(k.norm[0], p + "norm1") || !norm(k.norm[1], p + "norm2") || !bias(k.qkv, p + "attn.qkv", 3 * kVitDim) ||
            !bias(k.proj, p + "attn.proj", kVitDim) || !bias(k.fc1, p + "mlp.linear_fc1", kVitInter) ||
            !bias(k.fc2, p + "mlp.linear_fc2", kVitDim)) return false;
    }
    if (!bias(v.patch, "patch_embed.proj", kVitDim) || !norm(v.norm, "merger.norm") || !bias(v.fc1, "merger.linear_fc1", kVitGroup) ||
        !host(v.fc2, "merger.linear_fc2.bias", H) || !host(v.positions, "pos_embed.weight", kVitGrid * kVitGrid, kVitDim)) return false;
    v.read = std::move(read);
    return true;
}

bool VkLayers::encode_image(std::span<const float> patches, uint32_t rows, uint32_t cols, std::span<float> out, std::string& err) {
    const uint32_t n = rows <= kMaxPatches && cols <= kMaxPatches ? rows * cols : 0, groups = n / 4;
    if (!has_vision() || !n || n > kMaxPatches || rows % 2 || cols % 2 || patches.size() != size_t(n) * kPatchDim || out.size() != size_t(groups) * H) {
        err = "invalid image grid, or no vision encoder";
        return false;
    }
    auto& m = *impl_;
    auto& v = m.vision;
    constexpr uint64_t block_bytes = uint64_t(3 * kVitDim + kVitDim + 2 * kVitInter) * kVitDim * sizeof(uint16_t);
    constexpr uint64_t merger_bytes = uint64_t(kVitGroup + H) * kVitGroup * sizeof(uint16_t);
    static_assert(2 * block_bytes <= kUploadBytes && merger_bytes <= kUploadBytes);

    // One buffer for the time of this image.
    struct Lease {
        Impl& m;
        uint64_t vram;
        GpuBuf buf{};
        ~Lease() {
            std::string ignored;
            (void) m.wait(ignored);
            m.free_buffer(buf);
            m.vram = vram;
        }
    } lease{m, m.vram};
    Region w, hidden, normed, turns, heads, mid, tile;
    const uint32_t k = std::min(n, kVitTile);
    const std::pair<Region*, uint64_t> parts[] = {
        {&w, merger_bytes}, {&hidden, uint64_t(n) * kVitDim * 4}, {&normed, uint64_t(n) * kVitDim * 4}, {&turns, uint64_t(n) * kVitRope * 4},
        {&heads, uint64_t(n) * 3 * kVitDim * 4}, {&mid, uint64_t(k) * kVitInter * 4}, {&tile, uint64_t(k) * kVitDim * 4}};
    uint64_t bytes = 0, addr = 0;
    for (const auto& [region, size] : parts) {
        *region = {0, bytes, bytes, size, 0};
        bytes += (size + 255) & ~255ull;
    }
    if (!m.wait(err)) return false;
    if (!m.make_buffer(lease.buf, bytes, 0x1u, 0, 0x2u, &addr)) {
        err = "not enough video memory for the image";
        return false;
    }
    for (const auto& [region, size] : parts) {
        region->buf = lease.buf.buf;
        region->addr += addr;
    }

    std::vector<float> learned, angles;
    m.place_patches(rows, cols, learned, angles);
    std::vector<uint16_t> patch(size_t(kVitDim) * kPatchDim);
    if (!v.read("model.visual.patch_embed.proj.weight", kVitDim, kPatchDim, Kind::Bf16, patch.data(), err) ||
        !m.send(w, patch.data(), patch.size() * sizeof(uint16_t), err) || !m.send(heads, patches.data(), patches.size_bytes(), err) ||
        !m.send(normed, learned.data(), learned.size() * sizeof(float), err) || !m.send(turns, angles.data(), angles.size() * sizeof(float), err) ||
        !m.begin(err)) return false;
    m.barrier();
    m.bf16(w, heads, hidden, kVitDim, kPatchDim, n);
    m.barrier();
    m.run(kVitAdd, Addrs<3>{normed.addr, hidden.addr, v.patch.addr}, kVitDim / 128, n);
    if (!m.submit(err)) return false;

    // The files fill one half of the upload buffer while the GPU works from the other.
    const auto matrices = [&](const std::string& prefix, uint8_t* to, std::initializer_list<std::tuple<const char*, uint32_t, uint32_t>> all) {
        for (const auto& [name, r, c] : all) {
            if (!v.read("model.visual." + prefix + name + ".weight", r, c, Kind::Bf16, to, err)) return false;
            to += uint64_t(r) * c * sizeof(uint16_t);
        }
        return true;
    };
    auto* staging = static_cast<uint8_t*>(m.upload.mapped);
    for (uint32_t i = 0; i < kVitBlocks; ++i) {
        const uint64_t at = i % 2 * (kUploadBytes / 2 & ~255ull);
        if (!matrices("blocks." + std::to_string(i) + ".", staging + at,
                      {{"attn.qkv", 3 * kVitDim, kVitDim}, {"attn.proj", kVitDim, kVitDim}, {"mlp.linear_fc1", kVitInter, kVitDim}, {"mlp.linear_fc2", kVitDim, kVitInter}}) ||
            !m.begin(err)) return false;
        m.barrier();
        m.copy(m.upload.buf, at, w.buf, w.offset, block_bytes);
        m.barrier();
        m.record_vit_block(v.blocks[i], w, hidden, normed, turns, heads, mid, tile, n);
        if (!m.submit(err)) return false;
    }

    // Four neighbours become one embedding.
    if (!m.wait(err) || !matrices("merger.", staging, {{"linear_fc1", kVitGroup, kVitGroup}, {"linear_fc2", H, kVitGroup}}) || !m.begin(err)) return false;
    m.barrier();
    m.copy(m.upload.buf, 0, w.buf, w.offset, merger_bytes);
    m.run(kVitNorm, Addrs<3>{hidden.addr, normed.addr, v.norm.addr}, n);
    m.barrier();
    m.bf16(w, normed, heads, kVitGroup, kVitGroup, groups);
    m.barrier();
    m.run(kVitGelu, VitGeluPush{heads.addr, v.fc1.addr, kVitDim, 1}, kVitDim / 32, groups);
    m.barrier();
    Region last = w;
    last.addr += uint64_t(kVitGroup) * kVitGroup * sizeof(uint16_t);
    m.bf16(last, heads, normed, H, kVitGroup, groups);
    m.barrier();
    m.copy(normed.buf, normed.offset, m.readback.buf, 0, out.size_bytes());
    if (!m.flush(err)) return false;
    const auto* src = static_cast<const float*>(m.readback.mapped);
    for (size_t i = 0; i < out.size(); ++i) out[i] = src[i] + v.fc2[i % H];
    return true;
}

bool VkLayers::keep(uint32_t count, std::string& err) {
    if (!impl_ || !count || count > impl_->provisional.tokens || impl_->provisional.kept) {
        err = "no provisional window with that many tokens";
        return false;
    }
    impl_->provisional.kept = count;
    for (auto& l : impl_->layers) l.len += count;
    return true;
}

bool VkLayers::draft(std::span<const float> x, std::span<DraftRow> out, std::string& err) {
    const uint32_t pos = impl_ ? impl_->layers[0].len : 0;
    const uint32_t rows = uint32_t(out.size());
    if (!pos || !impl_->drafter.loaded || !rows || rows >= kDraftBlock || x.size() != size_t(rows + 1) * H) {
        err = "a draft needs a drafter, a started sequence and at most one block of embeddings";
        return false;
    }
    auto& m = *impl_;
    auto& d = m.drafter;
    const uint64_t logits_bytes = uint64_t(rows) * S::kVocabSize * sizeof(float);
    if (!m.wait(err)) return false;
    std::memcpy(m.upload.mapped, x.data(), x.size_bytes());
    if (!m.begin(err)) return false;
    m.barrier();
    m.record_keep();
    m.copy(m.upload.buf, 0, d.x.buf, d.x.offset, x.size_bytes());
    m.barrier();
    m.record_draft(pos, rows + 1);
    const Region last = d.xn.from(1, H);
    m.q6(d.select, last, d.features, kDraftRank, rows);
    m.record_logits(last, rows);
    m.copy(d.features.buf, d.features.offset, m.head_readback.buf, logits_bytes, rows * sizeof(DraftRow::features));
    if (!m.flush(err)) return false;
    const auto* src = static_cast<const float*>(m.head_readback.mapped);
    for (uint32_t r = 0; r < rows; ++r) {
        // Insertion into the short sorted list is rare after the first tiles.
        auto& [ids, best, features] = out[r];
        std::memcpy(features.data(), src + logits_bytes / sizeof(float) + r * features.size(), sizeof(features));
        best.fill(-INFINITY);
        ids.fill(0);
        __m128 low = _mm_set1_ps(best.back());
        for (uint32_t at = 0; at < S::kVocabSize; at += kHeadTile) {
            const uint32_t count = std::min(kHeadTile, S::kVocabSize - at);
            const float* v = src + uint64_t(at) * rows + uint64_t(r) * count;
            for (uint32_t i = 0; i < count; i += 8) {
                const __m128 a = _mm_cmpgt_ps(_mm_loadu_ps(v + i), low), b = _mm_cmpgt_ps(_mm_loadu_ps(v + i + 4), low);
                for (uint32_t mask = uint32_t(_mm_movemask_ps(a) | _mm_movemask_ps(b) << 4); mask; mask &= mask - 1) {
                    const uint32_t c = i + uint32_t(std::countr_zero(mask));
                    if (!(v[c] > best.back())) continue;
                    uint32_t k = kDraftTopK - 1;
                    for (; k && best[k - 1] < v[c]; --k) {
                        best[k] = best[k - 1];
                        ids[k] = ids[k - 1];
                    }
                    best[k] = v[c];
                    ids[k] = int32_t(at + c);
                    low = _mm_set1_ps(best.back());
                }
            }
        }
    }
    return true;
}

}  // namespace extensa::models::qwen4_moe

#endif  // ENABLE_EXPERIMENTAL_VK_IGPU
