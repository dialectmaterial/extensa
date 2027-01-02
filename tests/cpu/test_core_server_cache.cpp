#include "extensa/core/win_compat.hpp"
#include "../support/quant_helpers.hpp"
#include "extensa/core/assert.hpp"
#include "extensa/core/auto_config.hpp"
#include "extensa/core/expert_store.hpp"
#include "extensa/core/io_uring_store.hpp"
#include "extensa/core/json.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/core/os_compat.hpp"
#include "extensa/core/radix_prefix_cache.hpp"
#include "extensa/server/anthropic_protocol.hpp"
#include "extensa/server/http_server.hpp"
#include "extensa/server/json_grammar.hpp"
#include "extensa/server/stop_filter.hpp"
#include "extensa/server/tool_calling.hpp"
#include "extensa/server/tool_choice.hpp"
#include "extensa/core/safetensors.hpp"
#include "extensa/ops/cpu_nvfp4.hpp"
#include "extensa/ops/vk_igpu_nvfp4.hpp"
#include "extensa/ops/fp8_pack.hpp"
#include "extensa/ops/gemm.hpp"
#include "extensa/ops/gemv.hpp"
#include "extensa/ops/philox.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"

#ifdef EXTENSA_MODEL_QWEN4_MOE
#include "extensa/models/qwen4_moe/config.hpp"
#include "extensa/models/qwen4_moe/dflash2.hpp"
#include "extensa/models/qwen4_moe/engine.hpp"
#include "extensa/models/qwen4_moe/lora.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/models/qwen4_moe/ops_spec_fold.hpp"
#include "extensa/models/qwen4_moe/vision.hpp"
#include "extensa/models/qwen4_moe/vision_npu.hpp"
#include "extensa/models/qwen4_moe/weights.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string_view>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <sys/mman.h>
#endif

#include "extensa/core/detail/cache_paths.hpp"
#include "../support/scoped_env.hpp"
#include "../support/temp_dir.hpp"

#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#ifndef _WIN32
#include <sys/stat.h>
#include <unistd.h>
#endif

using extensa::tests::ScopedEnv;
using extensa::tests::TempDir;

void test_json() {
    const auto r = extensa::json::parse(
        R"({"a": 42, "b": -3.5, "c": [true, false, null, "hi\n\u0041"], "d": {"k": "v"}})");
    EXTENSA_ASSERT(r.ok && r.value.is_object());
    EXTENSA_ASSERT(r.value.get("a")->as_i64() == 42);
    EXTENSA_ASSERT(std::fabs(r.value.get("b")->as_f64() - (-3.5)) < 1e-9);
    EXTENSA_ASSERT(r.value.get("c")->as_array().size() == 4);
    EXTENSA_ASSERT(r.value.get("c")->as_array()[3].as_string() == "hi\nA");
    EXTENSA_ASSERT(r.value.get("d")->get("k")->as_string() == "v");
    std::printf("[PASS] json\n");
}


void test_stop_sequence_filter_and_host_mem() {
    using extensa::server::StopSequenceFilter;
    std::string out;

    // 1. Empty stop list: zero-holdback passthrough
    {
        StopSequenceFilter f({});
        EXTENSA_ASSERT(!f.push("hello world", out));
        EXTENSA_ASSERT(out == "hello world");
        f.flush(out);
        EXTENSA_ASSERT(out.empty());
    }

    // 2. Multi-token split stop sequence: never leaks prefix over SSE
    {
        StopSequenceFilter f({"\nUser:"});
        std::string streamed;
        EXTENSA_ASSERT(!f.push("Hello", out));
        streamed += out;
        EXTENSA_ASSERT(streamed == "Hello");
        EXTENSA_ASSERT(!f.push("\nUs", out));
        EXTENSA_ASSERT(out.empty());  // held back!
        EXTENSA_ASSERT(f.push("er: ignored", out));
        streamed += out;
        EXTENSA_ASSERT(streamed == "Hello");
    }

    // 3. False prefix recovery + inline stop preserves prefix before match
    {
        StopSequenceFilter f({"END", "STOP"});
        std::string streamed;
        EXTENSA_ASSERT(!f.push("EN", out));
        EXTENSA_ASSERT(out.empty());
        EXTENSA_ASSERT(!f.push("GINE ", out));
        streamed += out;
        EXTENSA_ASSERT(streamed == "ENGINE ");
        EXTENSA_ASSERT(f.push("done.STOP trailing", out));
        streamed += out;
        EXTENSA_ASSERT(streamed == "ENGINE done.");
    }

    // 4. Flush emits held non-matching tail at EOF
    {
        StopSequenceFilter f({"<|end|>"});
        std::string streamed;
        EXTENSA_ASSERT(!f.push("value <|", out));
        streamed += out;
        EXTENSA_ASSERT(streamed == "value ");
        f.flush(out);
        streamed += out;
        EXTENSA_ASSERT(streamed == "value <|");
    }

    constexpr uint64_t mib = 1ull << 20;
    constexpr uint64_t gib = 1ull << 30;
    using extensa::compute_wddm_pin_ceiling;
    EXTENSA_ASSERT(compute_wddm_pin_ceiling(16 * gib) == 8 * gib - 512 * mib);
    EXTENSA_ASSERT(compute_wddm_pin_ceiling(32 * gib) == 16 * gib - 512 * mib);
    EXTENSA_ASSERT(compute_wddm_pin_ceiling(64 * gib) == 32 * gib - 512 * mib);
    EXTENSA_ASSERT(compute_wddm_pin_ceiling(gib) == 0);
    EXTENSA_ASSERT(compute_wddm_pin_ceiling(64 * mib) == 0);
    EXTENSA_ASSERT(compute_wddm_pin_ceiling(0) == 0);

    using extensa::PinnedArena;
    std::vector<PinnedArena::RegisteredSlab> slabs;
    EXTENSA_ASSERT(PinnedArena::slabs_to_keep_after_failure(slabs) == 0);
    slabs.push_back({0, 64 * mib});
    EXTENSA_ASSERT(PinnedArena::slabs_to_keep_after_failure(slabs) == 0);
    slabs.clear();
    uint64_t offset = 0;
    for (unsigned i = 0; i < 33; ++i) {
        const uint64_t bytes = (i < 29 ? 512 : 64) * mib;
        slabs.push_back({offset, bytes});
        offset += bytes;
    }
    const size_t keep = PinnedArena::slabs_to_keep_after_failure(slabs);
    EXTENSA_ASSERT(keep == 29 && offset - slabs[keep].offset == 256 * mib);
    slabs.pop_back();  // Three small slabs require releasing one large slab too.
    EXTENSA_ASSERT(PinnedArena::slabs_to_keep_after_failure(slabs) == 28);
    std::printf("[PASS] WDDM pin ceiling and trailing slab reserve\n");

    const auto hmem = extensa::query_host_mem_info();
    EXTENSA_ASSERT(hmem.total_bytes > 0);
    EXTENSA_ASSERT(hmem.available_bytes > 0);
    std::printf("[PASS] stop_sequence_filter_and_host_mem (MemTotal=%.1f GiB, MemAvail=%.1f GiB)\n",
                static_cast<double>(hmem.total_bytes) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(hmem.available_bytes) / (1024.0 * 1024.0 * 1024.0));
}


void test_radix_prefix_cache() {
    using namespace extensa;
    RadixPrefixCache cache;

    auto make_page = [](uint8_t fill, size_t sz) {
        return std::make_shared<std::vector<uint8_t>>(sz, fill);
    };
    auto make_cp = [&](std::vector<int32_t> toks,
                       std::vector<std::shared_ptr<std::vector<uint8_t>>> pages,
                       size_t state_sz) {
        auto cp = std::make_unique<PrefixCheckpoint>();
        cp->tokens = std::move(toks);
        cp->pos = static_cast<int32_t>(cp->tokens.size());
        cp->state_bytes.assign(state_sz, 1);
        cp->kv_pages = static_cast<uint32_t>(pages.size());
        cp->kv_page_data = std::move(pages);
        return cp;
    };

    // Shared 2048-token system prompt with 2 shared immutable KV pages (4 MiB each -> 8 MiB shared)
    constexpr size_t kPageBytes = 4ull << 20;
    constexpr size_t kStateBytes = 1ull << 20;
    auto shared_p0 = make_page(0x11, kPageBytes);
    auto shared_p1 = make_page(0x22, kPageBytes);

    std::vector<int32_t> sys_toks(2048);
    std::iota(sys_toks.begin(), sys_toks.end(), 100);
    cache.insert(make_cp(sys_toks, {shared_p0, shared_p1}, kStateBytes));

    // Insert 4 distinct conversation branches sharing shared_p0 & shared_p1, plus 1 unique tail page each!
    for (int b = 0; b < 4; ++b) {
        std::vector<int32_t> branch_toks = sys_toks;
        for (int k = 0; k < 50; ++k) branch_toks.push_back(10000 + b * 1000 + k);
        auto tail_p = make_page(static_cast<uint8_t>(0xA0 + b), kPageBytes);
        cache.insert(make_cp(branch_toks, {shared_p0, shared_p1, tail_p}, kStateBytes));
    }
    // Also insert a deeper sub-branch under branch 2 (tests radix edge splitting!)
    std::vector<int32_t> sub_b2 = sys_toks;
    for (int k = 0; k < 25; ++k) sub_b2.push_back(10000 + 2 * 1000 + k);
    for (int k = 0; k < 10; ++k) sub_b2.push_back(99000 + k);
    auto sub_tail = make_page(0xEE, kPageBytes);
    cache.insert(make_cp(sub_b2, {shared_p0, shared_p1, sub_tail}, kStateBytes));

    // Verify longest-prefix lookup across branches
    std::vector<int32_t> q_b2 = sys_toks;
    for (int k = 0; k < 50; ++k) q_b2.push_back(10000 + 2 * 1000 + k);
    q_b2.push_back(77777);
    PrefixCheckpoint* hit_b2 = cache.find_longest_prefix(q_b2, /*allow_exact=*/false);
    EXTENSA_ASSERT(hit_b2 != nullptr && hit_b2->tokens.size() == 2098u);

    // Query diverging right after sys_toks -> must hit shared system checkpoint (2048 tokens)
    std::vector<int32_t> q_new = sys_toks;
    q_new.push_back(555555);
    PrefixCheckpoint* hit_sys = cache.find_longest_prefix(q_new, /*allow_exact=*/false);
    EXTENSA_ASSERT(hit_sys != nullptr && hit_sys->tokens.size() == 2048u);

    // Verify deduplicated RAM accounting: 6 checkpoints share 2x4 MiB pages (12 logical shared pages -> 2 unique!)
    const auto st = cache.stats();
    EXTENSA_ASSERT(st.checkpoints == 6u);
    EXTENSA_ASSERT(st.logical_kv_pages == 17u);  // 2 + 4*3 + 3 = 17
    EXTENSA_ASSERT(st.unique_kv_pages == 7u);    // 2 shared + 5 unique tails = 7!
    EXTENSA_ASSERT(st.unique_ram_bytes < st.logical_ram_bytes);

    // Touch shared ancestor so it's hot, then evict down to 3 checkpoints -> leaves evicted first, ancestor kept!
    cache.evict_to_budget(/*max_checkpoints=*/3u, /*max_ram_bytes=*/1024ull << 20);
    EXTENSA_ASSERT(cache.find_exact(sys_toks) != nullptr);
    const auto st2 = cache.stats();
    EXTENSA_ASSERT(st2.checkpoints == 3u && st2.evictions == 3u);

    {
        using Role = RadixPrefixCache::Role;
        constexpr auto cap = RadixPrefixCache::kLowMemoryCap;
        RadixPrefixCache ram;
        EXTENSA_ASSERT(ram.common_prefix({1}) == -1);
        auto shared = make_page(1, cap - (4ull << 20));
        auto* anchor = ram.insert(make_cp({1, 2, 3}, {shared}, 128));
        ram.protect(Role::System, anchor);
        auto* prompt = ram.insert(make_cp({1, 2, 3, 4, 5}, {shared}, 128));
        ram.protect(Role::Prompt, prompt);
        EXTENSA_ASSERT(ram.common_prefix({1, 2, 9}) == 2 && ram.common_prefix({0}) == 0);
        auto a = make_page(2, 2ull << 20), b = make_page(3, 2ull << 20);
        for (int i = 0; i < 100; ++i) {
            auto branch = make_cp({1, 2, 3, 4, 5, 6 + i}, {shared, i % 2 ? a : b}, 128);
            branch->dflash_ring_bytes.resize(1024);
            EXTENSA_ASSERT(ram.reserve(*branch, 0, Role::Optional, 64, cap));
            auto* leaf = ram.insert(std::move(branch));
            EXTENSA_ASSERT(ram.stats().unique_ram_bytes <= cap);
            auto ancestor = make_cp({1, 2, 3, 4}, {shared}, 128);
            EXTENSA_ASSERT(ram.reserve(*ancestor, 0, Role::Optional, 64, cap));
            ram.insert(std::move(ancestor));
            // Protect the leaf too, forcing the internal-node fallback pass.
            EXTENSA_ASSERT(ram.evict_to_budget(3, cap, leaf));
            EXTENSA_ASSERT(ram.find_exact({1, 2, 3}) == anchor && ram.find_exact({1, 2, 3, 4, 5}) == prompt);
            EXTENSA_ASSERT(ram.stats().unique_ram_bytes <= cap);
            EXTENSA_ASSERT(!ram.evict_to_budget(1, cap, leaf));
            EXTENSA_ASSERT(!ram.reserve(*make_cp({99}, {}, 0), 4ull << 20, Role::Optional, 64, cap));
        }
        auto next = make_cp({1, 2, 3, 7}, {shared}, 128);
        EXTENSA_ASSERT(ram.reserve(*next, 0, Role::Prompt, 2, cap));
        ram.protect(Role::Prompt, ram.insert(std::move(next)));
        EXTENSA_ASSERT(ram.find_exact({1, 2, 3, 7}) && !ram.find_exact({1, 2, 3, 4, 5}));
        EXTENSA_ASSERT(ram.stats().unique_ram_bytes <= cap);
        // Dynamic protect_cap scales on high-RAM budgets while preserving 384 MiB low-memory floor.
        EXTENSA_ASSERT(RadixPrefixCache::protect_cap_for(cap) == cap);
        EXTENSA_ASSERT(RadixPrefixCache::protect_cap_for(8192ull << 20) == (4096ull << 20));
        std::printf("[PASS] 100 radix branch/trim cycles under 384 MiB\n");
    }

    // Transactional RadixPrefixCache::reserve_transaction() rollback & safe weak_ptr pins_
    {
        using Role = RadixPrefixCache::Role;
        constexpr auto cap = RadixPrefixCache::kLowMemoryCap;
        RadixPrefixCache ram;
        auto shared = make_page(10, 64ull << 20);
        auto* sys = ram.insert(make_cp({10, 11}, {shared}, 64));
        ram.protect(Role::System, sys);
        auto* p1 = ram.insert(make_cp({10, 11, 12}, {shared}, 64));
        ram.protect(Role::Prompt, p1);
        EXTENSA_ASSERT(ram.pinned(Role::System) == sys && ram.pinned(Role::Prompt) == p1);

        // (a) Simulate D2H/NVMe failure after reserve_transaction(): prior prompt pin survives & is restored!
        {
            auto p2 = make_cp({10, 11, 13}, {shared}, 64);
            auto guard = ram.reserve_transaction(*p2, 0, Role::Prompt, 8, cap);
            EXTENSA_ASSERT(guard.ok());
            EXTENSA_ASSERT(ram.pinned(Role::Prompt) == nullptr);
            // Exit scope without guard.commit() -> rollback restores p1!
        }
        EXTENSA_ASSERT(ram.pinned(Role::System) == sys && ram.pinned(Role::Prompt) == p1);
        // Verify restored pin actually protects p1 from eviction!
        auto* extra = ram.insert(make_cp({10, 11, 99}, {shared}, 64));
        EXTENSA_ASSERT(extra != nullptr);
        EXTENSA_ASSERT(ram.evict_to_budget(2, cap));
        EXTENSA_ASSERT(ram.find_exact({10, 11}) == sys && ram.find_exact({10, 11, 12}) == p1 &&
                       ram.find_exact({10, 11, 99}) == nullptr);

        // (b) Failed reserve_transaction() leaves pins_ untouched.
        {
            auto too_big = make_cp({99}, {}, 0);
            auto guard = ram.reserve_transaction(*too_big, cap + 1, Role::Prompt, 8, cap);
            EXTENSA_ASSERT(!guard.ok());
        }
        EXTENSA_ASSERT(ram.pinned(Role::System) == sys && ram.pinned(Role::Prompt) == p1);

        // (c) Rollback when tight budget evicted the old prompt pin never creates a dangling pin!
        {
            auto p3 = make_cp({10, 11, 14}, {shared}, 64);
            auto guard = ram.reserve_transaction(*p3, 0, Role::Prompt, 2, cap);
            EXTENSA_ASSERT(guard.ok());
            EXTENSA_ASSERT(ram.find_exact({10, 11, 12}) == nullptr);
            // Exit without commit -> expired weak_ptr is NOT restored.
        }
        EXTENSA_ASSERT(ram.pinned(Role::System) == sys && ram.pinned(Role::Prompt) == nullptr);

        // (d) Committed transaction retains the new pin after guard destruction.
        PrefixCheckpoint* p4_ptr = nullptr;
        {
            auto p4 = make_cp({10, 11, 15}, {shared}, 64);
            auto guard = ram.reserve_transaction(*p4, 0, Role::Prompt, 8, cap);
            EXTENSA_ASSERT(guard.ok());
            p4_ptr = ram.insert(std::move(p4));
            ram.protect(Role::Prompt, p4_ptr);
            guard.commit();
        }
        EXTENSA_ASSERT(ram.pinned(Role::Prompt) == p4_ptr);
        std::printf("[PASS] radix_reserve_transaction (rollback, expired-pin safety, commit OK)\n");
    }

#ifdef EXTENSA_MODEL_QWEN4_MOE
    // ScopedBorrowedSlots RAII invariants
    {
        using Scoped = extensa::models::qwen4_moe::Qwen4Engine::ScopedBorrowedSlots;
        uint32_t deferred = 0xFFFFFFFFu;
        {
            Scoped g(deferred, 2400u);
            // Early exit without commit marks conservative uncertain boundary.
        }
        EXTENSA_ASSERT(deferred == 2400u);
        {
            Scoped g(deferred, 2500u);
            // Lower existing uncertain boundary is preserved (min).
        }
        EXTENSA_ASSERT(deferred == 2400u);
        {
            Scoped g(deferred, 2200u);
            g.commit_clean();
        }
        EXTENSA_ASSERT(deferred == 0xFFFFFFFFu);
        {
            Scoped g1(deferred, 2300u);
            Scoped g2(std::move(g1));
            g2.release_without_change();
        }
        EXTENSA_ASSERT(deferred == 0xFFFFFFFFu);
        std::printf("[PASS] scoped_borrowed_slots_raii\n");
    }
#endif

    // Multimodal ImageSpanKey prefix-matching invariants (exact match, new image after prefix, straddle/hash mismatch)
    {
        const ImageSpanKey img1{100u, 768u, 0x1111ull, 0x2222ull};
        const ImageSpanKey img2{1500u, 768u, 0x3333ull, 0x4444ull};
        const ImageSpanKey img1_diff{100u, 768u, 0x9999ull, 0x2222ull};
        EXTENSA_ASSERT(image_spans_match_prefix({img1}, {img1}, 1200u));
        EXTENSA_ASSERT(image_spans_match_prefix({img1}, {img1, img2}, 1200u));        // new image strictly after prefix
        EXTENSA_ASSERT(!image_spans_match_prefix({img1}, {img1, img2}, 1600u));       // img2 straddles prefix_len
        EXTENSA_ASSERT(!image_spans_match_prefix({img1}, {img1_diff}, 1200u));        // image content hash changed
        EXTENSA_ASSERT(!image_spans_match_prefix({img1, img2}, {img1}, 1200u));       // cached has extra image
        EXTENSA_ASSERT(!image_spans_match_prefix({}, {img1}, 1200u));                 // cached missing image in prefix
        EXTENSA_ASSERT(image_spans_match_prefix({}, {img1}, 100u));                   // pure-text prefix right before img1
    }

    std::printf("[PASS] radix_prefix_cache (6 branches, %u->%u unique KV pages dedup, leaf-LRU + multimodal spans OK)\n",
                st.logical_kv_pages, st.unique_kv_pages);
}


void test_disk_prefix_cache() {
    using namespace extensa;
    namespace fs = std::filesystem;
    std::string err;

    const TempDir temp("extensa-disk-prefix-cache-test");
    const auto& root = temp.path();

    // 1. CLI / env option resolution (default off, env vars, CLI precedence, XDG default, invalid rejection)
    {
        const ScopedEnv disk_mib("EXTENSA_PREFIX_CACHE_DISK_MIB", nullptr);
        const ScopedEnv disk_dir("EXTENSA_PREFIX_CACHE_DIR", nullptr);
        const ScopedEnv write_mode("EXTENSA_PREFIX_CACHE_WRITE_MODE", nullptr);
        const ScopedEnv xdg_home("XDG_CACHE_HOME", (root / "xdg-cache").string().c_str());

        DiskPrefixCacheOptions opts;
        EXTENSA_ASSERT(resolve_prefix_cache_options("", "", opts, err));
        EXTENSA_ASSERT(!opts.enabled() && opts.disk_budget_bytes == 0);
        EXTENSA_ASSERT(opts.min_free_disk_bytes == (4ull << 30));
        EXTENSA_ASSERT(opts.min_persist_tokens == 2048u);
        EXTENSA_ASSERT(opts.write_mode == DiskPrefixCacheWriteMode::Lazy);

        // EXTENSA_PREFIX_CACHE_WRITE_MODE=lazy|eager|invalid
        write_mode.set("eager");
        EXTENSA_ASSERT(resolve_prefix_cache_options("", "", opts, err));
        EXTENSA_ASSERT(opts.write_mode == DiskPrefixCacheWriteMode::Eager);
        write_mode.set("lazy");
        EXTENSA_ASSERT(resolve_prefix_cache_options("", "", opts, err));
        EXTENSA_ASSERT(opts.write_mode == DiskPrefixCacheWriteMode::Lazy);
        write_mode.set("invalid_mode");
        EXTENSA_ASSERT(!resolve_prefix_cache_options("", "", opts, err) && !err.empty());
        write_mode.set(nullptr);

        // Env sets budget -> XDG default directory resolved
        disk_mib.set("2048");
        EXTENSA_ASSERT(resolve_prefix_cache_options("", "", opts, err));
        EXTENSA_ASSERT(opts.enabled() && opts.disk_budget_bytes == (2048ull << 20));
        EXTENSA_ASSERT(opts.dir.find("extensa") != std::string::npos &&
                       opts.dir.find("prefix-cache") != std::string::npos);

        // CLI overrides env (including disabling with "0")
        disk_dir.set((root / "env-dir").string().c_str());
        EXTENSA_ASSERT(resolve_prefix_cache_options((root / "cli-dir").string(), "4096", opts, err));
        EXTENSA_ASSERT(opts.enabled() && opts.disk_budget_bytes == (4096ull << 20) &&
                       opts.dir == (root / "cli-dir").string());

        EXTENSA_ASSERT(resolve_prefix_cache_options("", "0", opts, err));
        EXTENSA_ASSERT(!opts.enabled() && opts.disk_budget_bytes == 0);

        // Invalid budget strings rejected
        EXTENSA_ASSERT(!resolve_prefix_cache_options("", "-10", opts, err) && !err.empty());
        EXTENSA_ASSERT(!resolve_prefix_cache_options("", "abc", opts, err) && !err.empty());

        // Restore original environment
    }

    // 2. FastHash64 streaming chunk-invariance + model fingerprint sensitivity
    {
        std::vector<uint8_t> buf(513);
        for (size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
        FastHash64 h_whole;
        h_whole.update(buf.data(), buf.size());
        FastHash64 h_chunked;
        const size_t chunks[] = {1, 7, 31, 32, 33, 64, 13, 100, 232};
        size_t off = 0;
        for (size_t c : chunks) {
            h_chunked.update(buf.data() + off, c);
            off += c;
        }
        EXTENSA_ASSERT(off == buf.size());
        EXTENSA_ASSERT(h_whole.finish() == h_chunked.finish());

        const fs::path mdir = root / "fake-model";
        fs::create_directories(mdir);
        {
            std::ofstream ofs(mdir / "config.json", std::ios::binary);
            ofs << R"({"model_type":"qwen4_moe"})";
        }
        {
            std::ofstream ofs(mdir / "model-00001-of-00001.safetensors", std::ios::binary);
            ofs << "dummy-safetensors-v1";
        }
        const uint64_t fp_base = compute_model_fingerprint("qwen4_moe", mdir.string(), "", 1.0f, "", false);
        const uint64_t fp_same = compute_model_fingerprint("qwen4_moe", mdir.string(), "", 1.0f, "", false);
        const uint64_t fp_bf16 = compute_model_fingerprint("qwen4_moe", mdir.string(), "", 1.0f, "", true);
        const uint64_t fp_lora = compute_model_fingerprint("qwen4_moe", mdir.string(), (root / "lora").string(), 1.0f, "", false);
        const uint64_t fp_dflash = compute_model_fingerprint("qwen4_moe", mdir.string(), "", 1.0f, (root / "dflash").string(), false);
        const uint64_t fp_pol_sh = compute_model_fingerprint("qwen4_moe", mdir.string(), "", 1.0f, "", false, (1u << 1));
        const uint64_t fp_pol_hcup = compute_model_fingerprint("qwen4_moe", mdir.string(), "", 1.0f, "", false, (1u << 3));
        const uint64_t fp_pol_both = compute_model_fingerprint("qwen4_moe", mdir.string(), "", 1.0f, "", false, (1u << 1) | (1u << 3));
        EXTENSA_ASSERT(fp_base == fp_same);
        EXTENSA_ASSERT(fp_base != fp_bf16);
        EXTENSA_ASSERT(fp_base != fp_lora);
        EXTENSA_ASSERT(fp_base != fp_dflash);
        EXTENSA_ASSERT(fp_base != fp_pol_sh);
        EXTENSA_ASSERT(fp_base != fp_pol_hcup);
        EXTENSA_ASSERT(fp_pol_sh != fp_pol_hcup);
        EXTENSA_ASSERT(fp_pol_sh != fp_pol_both);
        EXTENSA_ASSERT(fp_pol_hcup != fp_pol_both);
#ifdef EXTENSA_MODEL_QWEN4_MOE
        {
            const ScopedEnv shared_nvfp4("EXTENSA_SHARED_NVFP4", nullptr);
            const ScopedEnv hc_up_nvfp4("EXTENSA_HC_UP_NVFP4", nullptr);
            const ScopedEnv vram_reclaim("EXTENSA_VRAM_RECLAIM", nullptr);
            const ScopedEnv vram_reclaim_weights("EXTENSA_VRAM_RECLAIM_WEIGHTS", nullptr);

            DeviceInfo d120{};
            d120.cc_major = 12;
            d120.cc_minor = 0;
            DeviceInfo d61{};
            d61.cc_major = 6;
            d61.cc_minor = 1;

            const auto pol_def = models::qwen4_moe::resolve_dense_nvfp4_policy(d120, false);
            EXTENSA_ASSERT(!pol_def.any());
            const uint32_t b_def = models::qwen4_moe::dense_packing_fingerprint_bits(d120, false);
            const uint32_t b_bf16 = models::qwen4_moe::dense_packing_fingerprint_bits(d120, true);
            EXTENSA_ASSERT(b_def != b_bf16);

            shared_nvfp4.set("1");
            const auto pol_sh = models::qwen4_moe::resolve_dense_nvfp4_policy(d120, false);
            EXTENSA_ASSERT(pol_sh.shared_nvfp4 && !pol_sh.hc_up_nvfp4);
            EXTENSA_ASSERT(!models::qwen4_moe::resolve_dense_nvfp4_policy(d61, false).any());
            EXTENSA_ASSERT(!models::qwen4_moe::resolve_dense_nvfp4_policy(d120, true).any());
            const uint32_t b_sh = models::qwen4_moe::dense_packing_fingerprint_bits(d120, false);
            EXTENSA_ASSERT(b_sh != b_def);

            hc_up_nvfp4.set("1");
            const auto pol_both = models::qwen4_moe::resolve_dense_nvfp4_policy(d120, false);
            EXTENSA_ASSERT(pol_both.shared_nvfp4 && pol_both.hc_up_nvfp4);
            const uint32_t b_both = models::qwen4_moe::dense_packing_fingerprint_bits(d120, false);
            EXTENSA_ASSERT(b_both != b_sh && b_both != b_def);

            vram_reclaim.set("0");
            const uint32_t b_norec = models::qwen4_moe::dense_packing_fingerprint_bits(d120, false);
            EXTENSA_ASSERT(b_norec != b_both);

            vram_reclaim.set("1");
            vram_reclaim_weights.set("1");
            const uint32_t b_recw = models::qwen4_moe::dense_packing_fingerprint_bits(d120, false);
            EXTENSA_ASSERT(b_recw != b_both);
        }
#endif
    }

    auto make_cp = [](const std::vector<int32_t>& toks,
                      int32_t prev1,
                      int32_t prev2,
                      uint8_t state_seed,
                      uint8_t ring_seed,
                      uint32_t n_pages,
                      size_t page_bytes,
                      uint8_t page_seed) {
        auto cp = std::make_unique<PrefixCheckpoint>();
        cp->tokens = toks;
        cp->pos = static_cast<int32_t>(toks.size());
        cp->prev_tok1 = prev1;
        cp->prev_tok2 = prev2;
        cp->state_bytes.resize(4096);
        for (size_t i = 0; i < cp->state_bytes.size(); ++i) {
            cp->state_bytes[i] = static_cast<uint8_t>((state_seed + i * 13u) & 0xFFu);
        }
        cp->dflash_ring_bytes.resize(1024);
        for (size_t i = 0; i < cp->dflash_ring_bytes.size(); ++i) {
            cp->dflash_ring_bytes[i] = static_cast<uint8_t>((ring_seed + i * 7u) & 0xFFu);
        }
        cp->kv_pages = n_pages;
        cp->kv_page_data.resize(n_pages);
        for (uint32_t p = 0; p < n_pages; ++p) {
            auto pg = std::make_shared<std::vector<uint8_t>>(page_bytes);
            for (size_t i = 0; i < page_bytes; ++i) {
                (*pg)[i] = static_cast<uint8_t>((page_seed + p * 37u + i * 3u) & 0xFFu);
            }
            cp->kv_page_data[p] = std::move(pg);
        }
        return cp;
    };

    const auto abundant_space = [](const std::string&, uint64_t& avail) {
        avail = 64ull << 30;  // 64 GiB simulated free space
        return true;
    };

    // A9: replay after sleep can omit generated reasoning. P is then the
    // deepest reusable boundary, even though P+G is a valid checkpoint.
    {
        DiskPrefixCacheOptions opts;
        opts.disk_budget_bytes = 16ull << 20;
        opts.min_persist_tokens = 2048;
        DiskPrefixCacheContext ctx;
        ctx.model_fingerprint = 0xa9;
        ctx.state_bytes = 4096;
        ctx.kv_page_bytes = 8192;
        ctx.dflash_ring_bytes = 1024;
        DiskPrefixCache disk;
        auto open_cache = [&](const char* name) {
            disk.close();
            opts.dir = (root / name).string();
            EXTENSA_ASSERT_MSG(disk.open(opts, ctx, err, abundant_space), err.c_str());
        };
        std::vector<int32_t> prompt(37000);
        std::iota(prompt.begin(), prompt.end(), 1);
        auto generated = prompt;
        generated.insert(generated.end(), {101, 102, 103});
        auto stripped = prompt;
        stripped.push_back(999);
        auto preserved = generated;
        preserved.push_back(999);
        auto other = prompt;
        other.back() = 0;
        auto checkpoint = [&](const std::vector<int32_t>& tokens) {
            return make_cp(tokens, tokens.back(), tokens[tokens.size() - 2], 17, 18,
                           static_cast<uint32_t>((tokens.size() + 1023) / 1024), 8192, 19);
        };
        bool saved = false;
        uint32_t flushed = 0;
        uint64_t prompt_bytes = 0;
        for (bool existing_child : {false, true}) {
            const char* name = existing_child ? "a9-existing" : "a9-lazy";
            open_cache(name);
            RadixPrefixCache ram;
            // Deliberately leave P unpinned, like a checkpoint above the RAM retention floor.
            const auto* p = ram.insert(checkpoint(prompt));
            track_disk_prompt(disk, prompt);
            track_disk_prompt(disk, {1, 2});  // ineligible replacement
            const auto* pg = ram.insert(checkpoint(generated));
            if (existing_child) {
                EXTENSA_ASSERT_MSG(disk.save(*pg, err, &saved), err.c_str());
                EXTENSA_ASSERT(saved);
            }
            EXTENSA_ASSERT_MSG(flush_disk_prompt(ram, disk, err, saved), err.c_str());
            EXTENSA_ASSERT(saved);
            if (!existing_child) prompt_bytes = disk.total_disk_bytes();
            EXTENSA_ASSERT_MSG(flush_radix_leaves_to_disk(ram, disk, err, &flushed), err.c_str());
            EXTENSA_ASSERT(flushed == (existing_child ? 0u : 1u));
            EXTENSA_ASSERT_MSG(flush_disk_prompt(ram, disk, err, saved), err.c_str());
            EXTENSA_ASSERT(!saved && disk.saves_count() == 2);
#ifdef EXTENSA_MODEL_QWEN4_MOE
            models::qwen4_moe::PrefixLogitCache logits;
            const uint32_t kv_int8 = 0x100u;
            const uint32_t kv_int4 = 0x101u;
            const uint32_t kv_gdn_fp32 = 0x000u;
            const std::vector<float> boundary{1.25f, -2.0f, 3.75f};
            const std::vector<float> boundary_int4{-9.5f, 4.25f, 0.5f};
            EXTENSA_ASSERT_MSG(logits.save_to_disk(opts.dir, ctx.model_fingerprint, prompt,
                                                   boundary.data(), boundary.size(), err, kv_int8), err.c_str());
            // Saving INT4 logits for the same prompt & fingerprint in the same cache dir must not clobber INT8!
            EXTENSA_ASSERT_MSG(logits.save_to_disk(opts.dir, ctx.model_fingerprint, prompt,
                                                   boundary_int4.data(), boundary_int4.size(), err, kv_int4), err.c_str());
#endif
            open_cache(name);
            std::unique_ptr<PrefixCheckpoint> restored;
            EXTENSA_ASSERT_MSG(disk.load_longest_prefix(stripped, false, restored, err), err.c_str());
            EXTENSA_ASSERT(restored->tokens == prompt && restored->pos == 37000);
            EXTENSA_ASSERT(restored->state_bytes == p->state_bytes);
            EXTENSA_ASSERT(*restored->kv_page_data.back() == *p->kv_page_data.back());
            EXTENSA_ASSERT_MSG(disk.load_longest_prefix(preserved, false, restored, err), err.c_str());
            EXTENSA_ASSERT(restored->tokens == generated);
            EXTENSA_ASSERT_MSG(disk.load_longest_prefix(prompt, true, restored, err), err.c_str());
            EXTENSA_ASSERT(restored->tokens == prompt);
#ifdef EXTENSA_MODEL_QWEN4_MOE
            std::vector<float> retry;
            // INT8 -> INT4 -> INT8 isolation in a shared cache directory.
            EXTENSA_ASSERT(logits.load_from_disk(opts.dir, ctx.model_fingerprint, prompt, boundary.size(), retry, kv_int8));
            EXTENSA_ASSERT(retry == boundary);
            EXTENSA_ASSERT(logits.load_from_disk(opts.dir, ctx.model_fingerprint, prompt, boundary.size(), retry, kv_int4));
            EXTENSA_ASSERT(retry == boundary_int4);
            EXTENSA_ASSERT(!logits.load_from_disk(opts.dir, ctx.model_fingerprint, prompt, boundary.size(), retry, kv_gdn_fp32));
            EXTENSA_ASSERT(!logits.load_from_disk(opts.dir, ctx.model_fingerprint, other, boundary.size(), retry, kv_int8));
            // Swapping an INT4 sidecar file onto the INT8 path must still be rejected by header kv_mode + checksum.
            {
                const uint64_t th = hash_token_prefix(prompt.data(), prompt.size());
                char f_int8[96], f_int4[96];
                std::snprintf(f_int8, sizeof(f_int8), "logits_%016llx_%08x_%016llx_%zu.exlg",
                              static_cast<unsigned long long>(ctx.model_fingerprint), kv_int8,
                              static_cast<unsigned long long>(th), prompt.size());
                std::snprintf(f_int4, sizeof(f_int4), "logits_%016llx_%08x_%016llx_%zu.exlg",
                              static_cast<unsigned long long>(ctx.model_fingerprint), kv_int4,
                              static_cast<unsigned long long>(th), prompt.size());
                const fs::path p_int8 = fs::path(opts.dir) / f_int8;
                const fs::path p_int4 = fs::path(opts.dir) / f_int4;
                EXTENSA_ASSERT(fs::exists(p_int8) && fs::exists(p_int4));
                fs::copy_file(p_int4, p_int8, fs::copy_options::overwrite_existing);
                EXTENSA_ASSERT(!logits.load_from_disk(opts.dir, ctx.model_fingerprint, prompt, boundary.size(), retry, kv_int8));
            }
#endif
            // Equal length does not imply identity. Rotation releases the old prompt.
            track_disk_prompt(disk, prompt);
            EXTENSA_ASSERT(disk.prune_superseded_ancestors(generated) == 0);
            track_disk_prompt(disk, other);
            EXTENSA_ASSERT(disk.prune_superseded_ancestors(generated) == 1);
        }

        open_cache("a9-eviction");
        auto p = checkpoint(prompt);
        auto pg = checkpoint(generated);
        track_disk_prompt(disk, prompt);
        EXTENSA_ASSERT_MSG(persist_evicted_ram_leaf(*p, false, &generated, disk, err, &saved), err.c_str());
        EXTENSA_ASSERT(saved);
        EXTENSA_ASSERT_MSG(persist_evicted_ram_leaf(*pg, true, nullptr, disk, err, &saved), err.c_str());
        EXTENSA_ASSERT(saved && disk.touch_if_present(prompt));
        EXTENSA_ASSERT_MSG(disk.save(*checkpoint(stripped), err, &saved), err.c_str());
        track_disk_prompt(disk, other);
        EXTENSA_ASSERT(disk.prune_superseded_ancestors(generated) == 0);  // shared root

        open_cache("a9-stream");
        track_disk_prompt(disk, prompt);
        auto stream = [&](const PrefixCheckpoint& cp) {
            DiskCheckpointMeta meta;
            meta.tokens = &cp.tokens;
            meta.pos = cp.pos;
            meta.prev_tok1 = cp.prev_tok1;
            meta.prev_tok2 = cp.prev_tok2;
            meta.state_bytes = &cp.state_bytes;
            meta.dflash_ring_bytes = &cp.dflash_ring_bytes;
            meta.kv_pages = cp.kv_pages;
            meta.kv_page_bytes = ctx.kv_page_bytes;
            EXTENSA_ASSERT_MSG(disk.save_streaming(meta, [&](uint32_t page, uint8_t* dst, uint64_t n, std::string&) {
                std::memcpy(dst, cp.kv_page_data[page]->data(), static_cast<size_t>(n));
                return true;
            }, err, &saved), err.c_str());
            EXTENSA_ASSERT(saved);
            EXTENSA_ASSERT(disk.prune_superseded_ancestors(cp.tokens) == 0);
        };
        stream(*p);
        stream(*pg);
        open_cache("a9-stream");
        EXTENSA_ASSERT(disk.find_longest_prefix_len(stripped) == prompt.size());

        RadixPrefixCache ram;
        ram.insert(checkpoint(prompt));
        opts.disk_budget_bytes = prompt_bytes + 128;
        open_cache("a9-budget");
        track_disk_prompt(disk, prompt);
        EXTENSA_ASSERT_MSG(flush_disk_prompt(ram, disk, err, saved), err.c_str());
        EXTENSA_ASSERT(saved);
        EXTENSA_ASSERT_MSG(disk.save(*pg, err, &saved), err.c_str());
        EXTENSA_ASSERT(!saved && disk.touch_if_present(prompt));
        EXTENSA_ASSERT(disk.total_disk_bytes() <= opts.disk_budget_bytes);
        opts.disk_budget_bytes = prompt_bytes - 1;
        open_cache("a9-oversize");
        track_disk_prompt(disk, prompt);
        EXTENSA_ASSERT_MSG(flush_disk_prompt(ram, disk, err, saved), err.c_str());
        EXTENSA_ASSERT(!saved && disk.total_disk_bytes() == 0);

        // Preflight: protected P plus unrelated U fit, C fits alone, P + C never fits. Neither save
        // path may evict U before discovering that.
        const auto unique_cp = [&](int32_t base, size_t n, uint8_t tag) {
            std::vector<int32_t> toks(n);
            std::iota(toks.begin(), toks.end(), base);
            auto cp = checkpoint(toks);
            for (uint32_t pidx = 0; pidx < cp->kv_pages; ++pidx) {
                (*cp->kv_page_data[pidx])[0] = tag;
                (*cp->kv_page_data[pidx])[1] = static_cast<uint8_t>(pidx);
            }
            return cp;
        };
        const auto cp_p = unique_cp(1, 37000, 0xA1);
        const auto cp_u = unique_cp(1000000, 3000, 0xB2);
        const auto cp_c = unique_cp(2000000, 20000, 0xC3);
        opts.disk_budget_bytes = 16ull << 20;
        open_cache("a9-measure");
        uint64_t sizes[3] = {};
        const PrefixCheckpoint* measured[3] = {cp_p.get(), cp_u.get(), cp_c.get()};
        for (int i = 0; i < 3; ++i) {
            const uint64_t before = disk.total_disk_bytes();
            EXTENSA_ASSERT_MSG(disk.save(*measured[i], err, &saved), err.c_str());
            EXTENSA_ASSERT(saved);
            sizes[i] = disk.total_disk_bytes() - before;
        }
        opts.disk_budget_bytes = sizes[0] + sizes[1] + 64;
        EXTENSA_ASSERT(sizes[2] <= opts.disk_budget_bytes && sizes[0] + sizes[2] > opts.disk_budget_bytes);
        const auto stream_save = [&](const PrefixCheckpoint& cp) {
            DiskCheckpointMeta meta;
            meta.tokens = &cp.tokens;
            meta.pos = cp.pos;
            meta.prev_tok1 = cp.prev_tok1;
            meta.prev_tok2 = cp.prev_tok2;
            meta.state_bytes = &cp.state_bytes;
            meta.dflash_ring_bytes = &cp.dflash_ring_bytes;
            meta.kv_pages = cp.kv_pages;
            meta.kv_page_bytes = ctx.kv_page_bytes;
            bool ok_saved = false;
            EXTENSA_ASSERT_MSG(disk.save_streaming(meta, [&](uint32_t page, uint8_t* dst, uint64_t n, std::string&) {
                std::memcpy(dst, cp.kv_page_data[page]->data(), static_cast<size_t>(n));
                return true;
            }, err, &ok_saved), err.c_str());
            return ok_saved;
        };
        for (const char* name : {"a9-preflight", "a9-preflight-stream", "a9-preflight-free"}) {
            const bool streaming = std::strcmp(name, "a9-preflight-stream") == 0;
            const bool protect = std::strcmp(name, "a9-preflight-free") != 0;
            open_cache(name);
            if (protect) track_disk_prompt(disk, cp_p->tokens);
            EXTENSA_ASSERT_MSG(disk.save(*cp_p, err, &saved), err.c_str());
            EXTENSA_ASSERT(saved);
            EXTENSA_ASSERT_MSG(disk.save(*cp_u, err, &saved), err.c_str());
            EXTENSA_ASSERT(saved);
            if (streaming) {
                saved = stream_save(*cp_c);
            } else {
                EXTENSA_ASSERT_MSG(disk.save(*cp_c, err, &saved), err.c_str());
            }
            if (protect) {
                EXTENSA_ASSERT(!saved && disk.evictions_count() == 0);
                EXTENSA_ASSERT(disk.touch_if_present(cp_u->tokens) && disk.touch_if_present(cp_p->tokens));
                EXTENSA_ASSERT(disk.total_disk_bytes() == sizes[0] + sizes[1]);
            } else {
                EXTENSA_ASSERT(saved && disk.touch_if_present(cp_c->tokens));  // feasible saves still evict
            }
        }

        // Pending vs committed: a prompt rejected by RAM and disk keeps the prior prompt protected.
        opts.disk_budget_bytes = 16ull << 20;
        open_cache("a9-pending");
        track_disk_prompt(disk, prompt);
        EXTENSA_ASSERT_MSG(disk.save(*checkpoint(prompt), err, &saved), err.c_str());
        EXTENSA_ASSERT_MSG(disk.save(*checkpoint(generated), err, &saved), err.c_str());
        disk.track_pending_prompt(other);
        EXTENSA_ASSERT(disk.is_protected_prompt(prompt) && disk.is_protected_prompt(other));
        disk.drop_pending_prompt(other);
        EXTENSA_ASSERT(disk.committed_prompt() == prompt && disk.pending_prompt().empty());
        EXTENSA_ASSERT(disk.prune_superseded_ancestors(generated) == 0);
        // Admission on disk commits the pending prompt and releases the old one.
        disk.track_pending_prompt(other);
        EXTENSA_ASSERT_MSG(disk.save(*checkpoint(other), err, &saved), err.c_str());
        EXTENSA_ASSERT(saved && disk.committed_prompt() == other && disk.pending_prompt().empty());
        EXTENSA_ASSERT(disk.prune_superseded_ancestors(generated) == 1);
        // A pending prompt found in RAM is flushed first and committed.
        open_cache("a9-pending-flush");
        disk.track_pending_prompt(prompt);
        EXTENSA_ASSERT_MSG(flush_disk_prompt(ram, disk, err, saved), err.c_str());
        EXTENSA_ASSERT(saved && disk.committed_prompt() == prompt && disk.pending_prompt().empty());
        std::printf("[PASS] A9 idle-sleep prompt persistence\n");
    }

    // Cache root resolver and private warm-cache directories.
    {
        using extensa::extensa_cache_root;
        const fs::path croot = fs::absolute(root / "cache-root");
        const std::string xdg = (croot / "xdg").string();
        const std::string home = (croot / "home").string();
        const std::string local = (croot / "local").string();
        EXTENSA_ASSERT(extensa_cache_root({xdg.c_str(), home.c_str(), local.c_str()}) == fs::path(xdg));
        EXTENSA_ASSERT(extensa_cache_root({"relative", home.c_str(), local.c_str()}) == fs::path(local));
        EXTENSA_ASSERT(extensa_cache_root({"relative", home.c_str(), nullptr}) == fs::path(home) / ".cache");
        EXTENSA_ASSERT(extensa_cache_root({nullptr, "relative", nullptr}).empty());
        EXTENSA_ASSERT(extensa_cache_root({nullptr, nullptr, nullptr}).empty());

        const fs::path model = croot / "model";
        const fs::path lora = croot / "adapters" / "pi";
        fs::create_directories(model);
        fs::create_directories(lora);
        const extensa::WarmCacheEnv env{xdg.c_str(), home.c_str(), nullptr};
        using enum extensa::WarmAccess;
        const auto base = extensa::warm_cache_path(model.string(), "", Read, env);
        const auto with_lora = extensa::warm_cache_path(model.string(), "", Read, env, lora.string());
        EXTENSA_ASSERT(with_lora != base && fs::path(with_lora).parent_path() == fs::path(base).parent_path());
        EXTENSA_ASSERT(extensa::warm_cache_path(model.string(), "", Read, env, (lora / ".").string()) == with_lora);
        EXTENSA_ASSERT(fs::path(with_lora).filename().string().starts_with("model_pi-"));

        // First write seeds the new profile from the legacy one, keeping the legacy file.
        { std::ofstream(model / ".extensa-warm-cache.bin", std::ios::binary) << "legacy-history"; }
        const auto seeded = extensa::warm_cache_path(model.string(), "", Write, env, lora.string());
        EXTENSA_ASSERT(seeded == with_lora && fs::exists(model / ".extensa-warm-cache.bin"));
        std::ifstream sin(seeded, std::ios::binary);
        const std::string seeded_body((std::istreambuf_iterator<char>(sin)), std::istreambuf_iterator<char>());
        EXTENSA_ASSERT(seeded_body == "legacy-history");
        { std::ofstream(seeded, std::ios::binary | std::ios::trunc) << "new"; }
        (void) extensa::warm_cache_path(model.string(), "", Write, env, lora.string());
        std::ifstream sin2(seeded, std::ios::binary);
        const std::string kept((std::istreambuf_iterator<char>(sin2)), std::istreambuf_iterator<char>());
        EXTENSA_ASSERT(kept == "new");  // an existing profile is never overwritten by the legacy one
#ifndef _WIN32
        for (const fs::path& d : {fs::path(xdg), fs::path(xdg) / "extensa", fs::path(xdg) / "extensa" / "warm-cache"}) {
            struct stat st{};
            EXTENSA_ASSERT(::stat(d.c_str(), &st) == 0 && (st.st_mode & 0777) == 0700);
        }
#endif
        std::printf("[PASS] cache root resolver, LoRA warm profiles, legacy seeding\n");
    }

    // 3. Round-trip save/restore across simulated --idle-sleep / restart + min-token threshold + mismatch/corruption rejection
    {
        const fs::path cdir = root / "cache-roundtrip";
        DiskPrefixCacheOptions opts;
        opts.dir = cdir.string();
        opts.disk_budget_bytes = 32ull << 20;
        opts.min_free_disk_bytes = 4ull << 30;
        opts.min_persist_tokens = 2048u;

        DiskPrefixCacheContext ctx;
        ctx.model_fingerprint = 0x1122334455667788ull;
        ctx.kv_mode = 0u;  // int8
        ctx.state_bytes = 4096u;
        ctx.kv_page_bytes = 8192u;
        ctx.dflash_ring_bytes = 1024u;
        ctx.check_dflash_bytes = true;

        std::vector<int32_t> short_toks(1024);
        std::iota(short_toks.begin(), short_toks.end(), 1);
        std::vector<int32_t> sys_toks(2048);
        std::iota(sys_toks.begin(), sys_toks.end(), 100);
        std::vector<int32_t> turn_toks = sys_toks;
        for (int i = 0; i < 1024; ++i) turn_toks.push_back(50000 + i);

        auto cp_short = make_cp(short_toks, 1023, 1022, 0x10, 0x20, 1, 8192, 0x30);
        auto cp_sys = make_cp(sys_toks, 2147, 2146, 0x41, 0x51, 2, 8192, 0x61);
        auto cp_turn = make_cp(turn_toks, 51023, 51022, 0x72, 0x82, 3, 8192, 0x92);

        {
            DiskPrefixCache dc;
            EXTENSA_ASSERT_MSG(dc.open(opts, ctx, err, abundant_space), err.c_str());

            // Below 2,048-token threshold -> NOT persisted
            bool saved = true;
            EXTENSA_ASSERT_MSG(dc.save(*cp_short, err, &saved), err.c_str());
            EXTENSA_ASSERT(!saved && dc.saves_count() == 0 && dc.total_file_count() == 0);

            // >= 2,048 tokens -> persisted atomically
            EXTENSA_ASSERT_MSG(dc.save(*cp_sys, err, &saved), err.c_str());
            EXTENSA_ASSERT(saved && dc.saves_count() == 1);
            EXTENSA_ASSERT_MSG(dc.save(*cp_turn, err, &saved), err.c_str());
            EXTENSA_ASSERT(saved && dc.saves_count() == 2);

            // Re-saving exact same checkpoint touches LRU without redundant NVMe write
            EXTENSA_ASSERT_MSG(dc.save(*cp_sys, err, &saved), err.c_str());
            EXTENSA_ASSERT(!saved && dc.saves_count() == 2);

            // Verify zero leftover .tmp files
            size_t ecpk_count = 0, tmp_count = 0;
            for (const auto& ent : fs::directory_iterator(cdir)) {
                const std::string nm = ent.path().filename().string();
                if (nm.find(".tmp.") != std::string::npos) ++tmp_count;
                if (nm.size() > 5 && nm.compare(nm.size() - 5, 5, ".ecpk") == 0) ++ecpk_count;
            }
            EXTENSA_ASSERT(ecpk_count == 2 && tmp_count == 0);
        }

        // Simulate --idle-sleep wake / server restart: open a brand-new DiskPrefixCache on the same dir
        {
            DiskPrefixCache dc2;
            EXTENSA_ASSERT_MSG(dc2.open(opts, ctx, err, abundant_space), err.c_str());
            EXTENSA_ASSERT(dc2.matching_checkpoint_count() == 2u);

            // Continuation of 3,072-token turn -> restores 3,072-token checkpoint bit-exact
            std::vector<int32_t> q_turn = turn_toks;
            q_turn.push_back(999999);
            std::unique_ptr<PrefixCheckpoint> restored;
            EXTENSA_ASSERT(dc2.load_longest_prefix(q_turn, /*allow_exact=*/false, restored, err));
            EXTENSA_ASSERT(restored != nullptr);
            EXTENSA_ASSERT(restored->tokens == cp_turn->tokens);
            EXTENSA_ASSERT(restored->pos == cp_turn->pos);
            EXTENSA_ASSERT(restored->prev_tok1 == cp_turn->prev_tok1);
            EXTENSA_ASSERT(restored->prev_tok2 == cp_turn->prev_tok2);
            EXTENSA_ASSERT(restored->state_bytes == cp_turn->state_bytes);
            EXTENSA_ASSERT(restored->dflash_ring_bytes == cp_turn->dflash_ring_bytes);
            EXTENSA_ASSERT(restored->kv_pages == cp_turn->kv_pages);
            for (uint32_t p = 0; p < cp_turn->kv_pages; ++p) {
                EXTENSA_ASSERT(*restored->kv_page_data[p] == *cp_turn->kv_page_data[p]);
            }

            // Diverging after system prompt -> restores 2,048-token checkpoint bit-exact
            std::vector<int32_t> q_sys = sys_toks;
            q_sys.push_back(888888);
            EXTENSA_ASSERT(dc2.load_longest_prefix(q_sys, /*allow_exact=*/false, restored, err));
            EXTENSA_ASSERT(restored && restored->tokens == cp_sys->tokens &&
                           restored->state_bytes == cp_sys->state_bytes);

            // Exact match respects allow_exact flag
            EXTENSA_ASSERT(dc2.find_longest_prefix_len(sys_toks, /*allow_exact=*/false) == 0u);
            EXTENSA_ASSERT(dc2.find_longest_prefix_len(sys_toks, /*allow_exact=*/true) == 2048u);
        }

        // Context mismatch rejection (model fingerprint, kv_mode, dflash_ring_bytes) — cleanly ignored, files preserved!
        {
            DiskPrefixCacheContext wrong_fp = ctx;
            wrong_fp.model_fingerprint ^= 1ull;
            DiskPrefixCache dc_fp;
            EXTENSA_ASSERT_MSG(dc_fp.open(opts, wrong_fp, err, abundant_space), err.c_str());
            EXTENSA_ASSERT(dc_fp.matching_checkpoint_count() == 0u && dc_fp.total_file_count() == 2u);
            EXTENSA_ASSERT(dc_fp.corrupt_deleted_count() == 0u);
            std::vector<int32_t> q_sys = sys_toks;
            q_sys.push_back(777);
            std::unique_ptr<PrefixCheckpoint> restored;
            EXTENSA_ASSERT(!dc_fp.load_longest_prefix(q_sys, false, restored, err));
            dc_fp.close();

            DiskPrefixCacheContext wrong_kv = ctx;
            wrong_kv.kv_mode = 1u;  // int4 vs int8
            DiskPrefixCache dc_kv;
            EXTENSA_ASSERT_MSG(dc_kv.open(opts, wrong_kv, err, abundant_space), err.c_str());
            EXTENSA_ASSERT(dc_kv.matching_checkpoint_count() == 0u && dc_kv.total_file_count() == 2u);
            EXTENSA_ASSERT(!dc_kv.load_longest_prefix(q_sys, false, restored, err));
            dc_kv.close();

            DiskPrefixCacheContext wrong_df = ctx;
            wrong_df.dflash_ring_bytes = 0u;
            DiskPrefixCache dc_df;
            EXTENSA_ASSERT_MSG(dc_df.open(opts, wrong_df, err, abundant_space), err.c_str());
            EXTENSA_ASSERT(dc_df.matching_checkpoint_count() == 0u && dc_df.total_file_count() == 2u);
            dc_df.close();
        }

        // Corrupt payload byte in 3,072-token file -> rejected, deleted, AND falls back to intact 2,048-token file!
        {
            fs::path turn_file;
            for (const auto& ent : fs::directory_iterator(cdir)) {
                if (ent.path().filename().string().find("-n3072-") != std::string::npos) {
                    turn_file = ent.path();
                    break;
                }
            }
            EXTENSA_ASSERT(!turn_file.empty());
            {
                std::fstream fs_io(turn_file, std::ios::binary | std::ios::in | std::ios::out);
                EXTENSA_ASSERT(fs_io.is_open());
                // Flip a byte inside the manifest state/dflash payload (before trailing v3 page hash table)
                fs_io.seekg(-64, std::ios::end);
                char b = 0;
                fs_io.read(&b, 1);
                b ^= 0x5A;
                fs_io.seekp(-64, std::ios::end);
                fs_io.write(&b, 1);
            }

            // Also drop a corrupted/truncated .ecpk and a stale .tmp file from a dead PID
            {
                std::ofstream bad(cdir / "bad-truncated.ecpk", std::ios::binary);
                bad << "not-a-valid-checkpoint";
                std::ofstream stale(cdir / "ckpt-dead.ecpk.tmp.99999999.1", std::ios::binary);
                stale << "partial";
            }

            DiskPrefixCache dc3;
            EXTENSA_ASSERT_MSG(dc3.open(opts, ctx, err, abundant_space), err.c_str());
            EXTENSA_ASSERT(dc3.corrupt_deleted_count() == 1u);  // bad-truncated.ecpk deleted on open
            EXTENSA_ASSERT(!fs::exists(cdir / "bad-truncated.ecpk"));
            EXTENSA_ASSERT(!fs::exists(cdir / "ckpt-dead.ecpk.tmp.99999999.1"));

            // Query 3,072 continuation -> detects corrupted 3,072 payload, deletes it, falls back to intact 2,048!
            std::vector<int32_t> q_turn = turn_toks;
            q_turn.push_back(424242);
            std::unique_ptr<PrefixCheckpoint> restored;
            EXTENSA_ASSERT(dc3.load_longest_prefix(q_turn, false, restored, err));
            EXTENSA_ASSERT(restored != nullptr && restored->tokens == cp_sys->tokens);
            EXTENSA_ASSERT(!fs::exists(turn_file));
            EXTENSA_ASSERT(dc3.corrupt_deleted_count() == 2u);

            // Corrupt a token byte in the remaining 2,048 file -> open() detects token hash mismatch and deletes it
            fs::path sys_file;
            for (const auto& ent : fs::directory_iterator(cdir)) {
                if (ent.path().filename().string().find("-n2048-") != std::string::npos) {
                    sys_file = ent.path();
                    break;
                }
            }
            EXTENSA_ASSERT(!sys_file.empty());
            {
                std::fstream fs_io(sys_file, std::ios::binary | std::ios::in | std::ios::out);
                fs_io.seekg(128 + 16, std::ios::beg);  // inside tokens payload
                char b = 0;
                fs_io.read(&b, 1);
                b ^= 0xFF;
                fs_io.seekp(128 + 16, std::ios::beg);
                fs_io.write(&b, 1);
            }
            dc3.close();
            DiskPrefixCache dc4;
            EXTENSA_ASSERT_MSG(dc4.open(opts, ctx, err, abundant_space), err.c_str());
            EXTENSA_ASSERT(dc4.corrupt_deleted_count() == 1u);
            EXTENSA_ASSERT(dc4.total_file_count() == 0u && !fs::exists(sys_file));
        }
    }

    // 4. LRU eviction under disk budget (refreshes LRU on hit so cold entry is evicted first)
    {
        const fs::path lru_dir = root / "cache-lru";
        // Each 2048-token checkpoint = 128 + 8192 + 4096 + 1024 + 2*8192 = 29,824 bytes.
        // Budget of 64 KiB fits 2 checkpoints (59,648 B), NOT 3 (89,472 B)!
        DiskPrefixCacheOptions opts;
        opts.dir = lru_dir.string();
        opts.disk_budget_bytes = 64ull << 10;
        opts.min_free_disk_bytes = 4ull << 30;
        opts.min_persist_tokens = 2048u;

        DiskPrefixCacheContext ctx;
        ctx.model_fingerprint = 0xAABBCCDDEEFF0011ull;
        ctx.kv_mode = 1u;  // int4
        ctx.state_bytes = 4096u;
        ctx.kv_page_bytes = 8192u;
        ctx.dflash_ring_bytes = 1024u;

        auto make_branch = [&](int32_t base_id) {
            std::vector<int32_t> t(2048);
            std::iota(t.begin(), t.end(), base_id);
            const uint8_t pseed = static_cast<uint8_t>(((base_id / 100) * 19 + 0x22) & 0xFF);
            return make_cp(t, base_id + 2047, base_id + 2046, static_cast<uint8_t>(base_id & 0xFF), 0x11, 2, 8192, pseed);
        };
        auto cpA = make_branch(10000);
        auto cpB = make_branch(20000);
        auto cpC = make_branch(30000);
        auto cpD = make_branch(40000);

        DiskPrefixCache dc;
        EXTENSA_ASSERT_MSG(dc.open(opts, ctx, err, abundant_space), err.c_str());

        bool saved = false;
        EXTENSA_ASSERT_MSG(dc.save(*cpA, err, &saved), err.c_str());
        EXTENSA_ASSERT(saved && dc.total_file_count() == 1u && dc.evictions_count() == 0u);

        EXTENSA_ASSERT_MSG(dc.save(*cpB, err, &saved), err.c_str());
        EXTENSA_ASSERT(saved && dc.total_file_count() == 2u && dc.evictions_count() == 0u);

        // Save C -> evicts A (oldest); B and C remain
        EXTENSA_ASSERT_MSG(dc.save(*cpC, err, &saved), err.c_str());
        EXTENSA_ASSERT(saved && dc.total_file_count() == 2u && dc.evictions_count() == 1u);
        EXTENSA_ASSERT(dc.total_disk_bytes() <= opts.disk_budget_bytes);

        std::vector<int32_t> qA = cpA->tokens;
        qA.push_back(1);
        std::vector<int32_t> qB = cpB->tokens;
        qB.push_back(1);
        std::vector<int32_t> qC = cpC->tokens;
        qC.push_back(1);
        std::vector<int32_t> qD = cpD->tokens;
        qD.push_back(1);
        EXTENSA_ASSERT(dc.find_longest_prefix_len(qA) == 0u);
        EXTENSA_ASSERT(dc.find_longest_prefix_len(qB) == 2048u);
        EXTENSA_ASSERT(dc.find_longest_prefix_len(qC) == 2048u);

        // Touch/load B so B becomes newer than C, then save D -> C must be evicted, B & D kept!
        std::unique_ptr<PrefixCheckpoint> hitB;
        EXTENSA_ASSERT(dc.load_longest_prefix(qB, false, hitB, err));
        EXTENSA_ASSERT(hitB && hitB->tokens == cpB->tokens);

        EXTENSA_ASSERT_MSG(dc.save(*cpD, err, &saved), err.c_str());
        EXTENSA_ASSERT(saved && dc.total_file_count() == 2u && dc.evictions_count() == 2u);
        EXTENSA_ASSERT(dc.find_longest_prefix_len(qC) == 0u);
        EXTENSA_ASSERT(dc.find_longest_prefix_len(qB) == 2048u);
        EXTENSA_ASSERT(dc.find_longest_prefix_len(qD) == 2048u);
        EXTENSA_ASSERT(dc.total_disk_bytes() <= opts.disk_budget_bytes);
    }

    // 5. Free disk-space guard (always leaves >= 4 GiB free on target filesystem)
    {
        const fs::path guard_dir = root / "cache-space-guard";
        DiskPrefixCacheOptions opts;
        opts.dir = guard_dir.string();
        opts.disk_budget_bytes = 16ull << 20;
        opts.min_free_disk_bytes = 4ull << 30;
        opts.min_persist_tokens = 2048u;

        DiskPrefixCacheContext ctx;
        ctx.model_fingerprint = 0x5566778899AABBCCull;
        ctx.kv_mode = 0u;
        ctx.state_bytes = 4096u;
        ctx.kv_page_bytes = 8192u;
        ctx.dflash_ring_bytes = 1024u;

        std::vector<int32_t> t1(2048), t2(2048);
        std::iota(t1.begin(), t1.end(), 1000);
        std::iota(t2.begin(), t2.end(), 5000);
        auto cp1 = make_cp(t1, 3047, 3046, 0x01, 0x02, 2, 8192, 0x03);
        auto cp2 = make_cp(t2, 7047, 7046, 0x04, 0x05, 2, 8192, 0x06);

        // Case A: Disk reports 4 GiB + 8 KiB free (less than 4 GiB + ~29.8 KiB needed) -> save refused cleanly!
        {
            DiskPrefixCache dc;
            auto tight_fs = [](const std::string&, uint64_t& avail) {
                avail = (4ull << 30) + 8192ull;
                return true;
            };
            EXTENSA_ASSERT_MSG(dc.open(opts, ctx, err, tight_fs), err.c_str());
            bool saved = true;
            EXTENSA_ASSERT_MSG(dc.save(*cp1, err, &saved), err.c_str());
            EXTENSA_ASSERT(!saved && dc.saves_count() == 0u && dc.skipped_low_space_count() == 1u);
            EXTENSA_ASSERT(dc.total_file_count() == 0u);
        }

        // Case B: Simulated filesystem capacity where writing cp2 requires evicting cp1 to keep >= 4 GiB free
        {
            // v3 2048-token 2-page checkpoint = 128 + 8192 + 4096 + 1024 + 2*8 manifest + 2*8192 kvpg = 29,840 bytes.
            const uint64_t ckpt_bytes = 29840ull;
            // Free space when directory is empty = 4 GiB + ckpt_bytes + 4096 -> fits 1 checkpoint while leaving >= 4 GiB,
            // but adding a 2nd without evicting would drop free space below 4 GiB!
            const uint64_t base_empty_free = (4ull << 30) + ckpt_bytes + 4096ull;
            auto dynamic_fs = [&](const std::string& d, uint64_t& avail) {
                uint64_t used = 0;
                std::error_code ec;
                for (const auto& ent : fs::recursive_directory_iterator(d, ec)) {
                    if (ent.is_regular_file(ec)) used += ent.file_size(ec);
                }
                avail = (base_empty_free > used) ? (base_empty_free - used) : 0ull;
                return true;
            };
            DiskPrefixCache dc;
            EXTENSA_ASSERT_MSG(dc.open(opts, ctx, err, dynamic_fs), err.c_str());
            bool saved = false;
            EXTENSA_ASSERT_MSG(dc.save(*cp1, err, &saved), err.c_str());
            EXTENSA_ASSERT(saved && dc.total_file_count() == 1u && dc.evictions_count() == 0u);

            // Saving cp2 must evict cp1 to stay >= 4 GiB free, then succeed!
            EXTENSA_ASSERT_MSG(dc.save(*cp2, err, &saved), err.c_str());
            EXTENSA_ASSERT(saved && dc.total_file_count() == 1u && dc.evictions_count() == 1u);
            EXTENSA_ASSERT(dc.skipped_low_space_count() == 0u);
            uint64_t final_avail = 0;
            EXTENSA_ASSERT(dynamic_fs(guard_dir.string(), final_avail));
            EXTENSA_ASSERT(final_avail >= (4ull << 30));
        }
    }

    // 6. Lazy write-back policy: 10 growing turns in RAM -> 0 SSD writes; flush -> 1 leaf .ecpk only;
    //    RAM-eviction leaf persistence; oversized streaming throttle policy.
    {
        const fs::path lazy_dir = root / "cache-lazy";
        DiskPrefixCacheOptions opts;
        opts.dir = lazy_dir.string();
        opts.disk_budget_bytes = 64ull << 20;
        opts.min_free_disk_bytes = 4ull << 30;
        opts.min_persist_tokens = 2048u;
        opts.write_mode = DiskPrefixCacheWriteMode::Lazy;

        DiskPrefixCacheContext ctx;
        ctx.model_fingerprint = 0x778899AABBCCDDEEull;
        ctx.kv_mode = 0x101u;
        ctx.state_bytes = 4096u;
        ctx.kv_page_bytes = 8192u;
        ctx.dflash_ring_bytes = 1024u;
        ctx.check_dflash_bytes = true;

        DiskPrefixCache dc;
        EXTENSA_ASSERT_MSG(dc.open(opts, ctx, err, abundant_space), err.c_str());
        EXTENSA_ASSERT(dc.is_lazy_write_mode());

        RadixPrefixCache ram;
        std::vector<std::shared_ptr<std::vector<uint8_t>>> shared_pages;
        for (uint32_t p = 0; p < 11u; ++p) {
            auto pg = std::make_shared<std::vector<uint8_t>>(8192u);
            for (size_t i = 0; i < pg->size(); ++i) {
                (*pg)[i] = static_cast<uint8_t>((0x31u + p * 41u + i * 7u) & 0xFFu);
            }
            shared_pages.push_back(std::move(pg));
        }

        auto count_ext = [](const fs::path& dir, const std::string& ext) -> size_t {
            size_t n = 0;
            std::error_code ec;
            if (!fs::is_directory(dir, ec)) return 0;
            for (const auto& ent : fs::directory_iterator(dir, ec)) {
                if (!ent.is_regular_file(ec)) continue;
                const std::string nm = ent.path().filename().string();
                if (nm.size() > ext.size() && nm.compare(nm.size() - ext.size(), ext.size(), ext) == 0) ++n;
            }
            return n;
        };

        // Simulate 10 growing turns in RAM (2,048 -> 11,264 tokens): 0 SSD writes during active chat!
        std::vector<int32_t> conv_toks;
        for (uint32_t turn = 0; turn < 10u; ++turn) {
            const uint32_t target_len = (turn + 2u) * 1024u;
            while (conv_toks.size() < target_len) {
                conv_toks.push_back(static_cast<int32_t>(1000u + conv_toks.size()));
            }
            auto cp = std::make_unique<PrefixCheckpoint>();
            cp->tokens = conv_toks;
            cp->pos = static_cast<int32_t>(conv_toks.size());
            cp->prev_tok1 = conv_toks.back();
            cp->prev_tok2 = conv_toks[conv_toks.size() - 2u];
            cp->last_used_seq = ram.next_lru();
            cp->state_bytes.assign(4096u, static_cast<uint8_t>(0x10u + turn));
            cp->dflash_ring_bytes.assign(1024u, static_cast<uint8_t>(0x20u + turn));
            cp->kv_pages = turn + 2u;
            cp->kv_page_data.assign(shared_pages.begin(), shared_pages.begin() + static_cast<ptrdiff_t>(cp->kv_pages));
            EXTENSA_ASSERT(ram.insert(std::move(cp)) != nullptr);
        }
        EXTENSA_ASSERT(ram.stats().checkpoints == 10u);
        EXTENSA_ASSERT(dc.saves_count() == 0u && dc.pages_written_count() == 0u && dc.bytes_written_total() == 0u);
        EXTENSA_ASSERT(count_ext(lazy_dir, ".ecpk") == 0u && count_ext(lazy_dir / "pages", ".kvpg") == 0u);

        // Flush on --idle-sleep / shutdown: ONLY the 1 deepest leaf (11,264 tokens) is written; 9 ancestors skipped!
        uint32_t flushed = 0u;
        EXTENSA_ASSERT_MSG(flush_radix_leaves_to_disk(ram, dc, err, &flushed), err.c_str());
        EXTENSA_ASSERT(flushed == 1u);
        EXTENSA_ASSERT(dc.saves_count() == 1u && dc.matching_checkpoint_count() == 1u);
        EXTENSA_ASSERT(count_ext(lazy_dir, ".ecpk") == 1u);
        EXTENSA_ASSERT(count_ext(lazy_dir / "pages", ".kvpg") == 11u);
        EXTENSA_ASSERT(dc.pages_written_count() == 11u);

        // Second flush is a zero-write no-op (leaf already on disk!)
        const uint64_t bytes_after_first_flush = dc.bytes_written_total();
        EXTENSA_ASSERT_MSG(flush_radix_leaves_to_disk(ram, dc, err, &flushed), err.c_str());
        EXTENSA_ASSERT(flushed == 0u && dc.bytes_written_total() == bytes_after_first_flush);

        // RAM-eviction write-back: evicting an unpersisted leaf persists it; evicting a superseded ancestor does NOT!
        std::vector<int32_t> branch_b(3072);
        std::iota(branch_b.begin(), branch_b.end(), 80000);
        auto cp_b = make_cp(branch_b, 83071, 83070, 0xB1, 0xB2, 3, 8192, 0xB3);
        cp_b->last_used_seq = 1u;  // oldest leaf so it gets evicted first!
        PrefixCheckpoint* stored_b = ram.insert(std::move(cp_b));
        EXTENSA_ASSERT(stored_b != nullptr);
        EXTENSA_ASSERT(dc.find_longest_prefix_len(branch_b, /*allow_exact=*/true) == 0u);

        std::vector<int32_t> branch_c(3072);
        std::iota(branch_c.begin(), branch_c.end(), 90000);
        auto cp_c = make_cp(branch_c, 93071, 93070, 0xC1, 0xC2, 3, 8192, 0xC3);
        cp_c->last_used_seq = ram.next_lru();
        PrefixCheckpoint* stored_c = ram.insert(std::move(cp_c));
        EXTENSA_ASSERT(stored_c != nullptr);

        // Evict down to 2 checkpoints (evicts branch_b leaf AND all 9 ancestors of conv_toks):
        // ONLY branch_b leaf should be persisted to disk (9 ancestors are non-leaves -> skipped!).
        uint32_t evict_persisted = 0u;
        ram.evict_to_budget(2u, 1024ull << 20, stored_c, [&](const PrefixCheckpoint& evicted, bool is_leaf) {
            bool saved = false;
            std::string eerr;
            EXTENSA_ASSERT_MSG(persist_evicted_ram_leaf(evicted, is_leaf, nullptr, dc, eerr, &saved), eerr.c_str());
            if (saved) ++evict_persisted;
        });
        EXTENSA_ASSERT(evict_persisted == 1u);
        EXTENSA_ASSERT(dc.find_longest_prefix_len(branch_b, /*allow_exact=*/true) == 3072u);
        EXTENSA_ASSERT(dc.matching_checkpoint_count() == 2u);

        // Oversized streaming throttle policy checks (lazy: >= 16,384 new tokens AND >= 60s; eager/force: never throttled)
        EXTENSA_ASSERT(!should_throttle_streaming_disk_save(DiskPrefixCacheWriteMode::Eager, false, true, 300000u, 299990u, 1));
        EXTENSA_ASSERT(!should_throttle_streaming_disk_save(DiskPrefixCacheWriteMode::Lazy, true, true, 300000u, 299990u, 1));
        EXTENSA_ASSERT(!should_throttle_streaming_disk_save(DiskPrefixCacheWriteMode::Lazy, false, false, 260000u, 0u, 0));
        EXTENSA_ASSERT(should_throttle_streaming_disk_save(DiskPrefixCacheWriteMode::Lazy, false, true, 268192u, 260000u, 120));   // < 16384 toks
        EXTENSA_ASSERT(should_throttle_streaming_disk_save(DiskPrefixCacheWriteMode::Lazy, false, true, 280000u, 260000u, 59));    // < 60s
        EXTENSA_ASSERT(!should_throttle_streaming_disk_save(DiskPrefixCacheWriteMode::Lazy, false, true, 276384u, 260000u, 60));   // exact threshold!
    }

    // 6b. Ring buffer: caps at 8, dedups a re-pushed member (so a duplicate cannot evict an older
    // prompt), and resets on close().
    {
        // Cap at 8 + close() reset.
        {
            const fs::path cap_dir = root / "cache-ring-cap";
            DiskPrefixCacheOptions opts;
            opts.dir = cap_dir.string();
            opts.disk_budget_bytes = 10ull << 20;  // 10 MiB
            opts.min_free_disk_bytes = 4ull << 30;
            opts.min_persist_tokens = 1024u;
            DiskPrefixCacheContext ctx{123, 0, 0, 0, 0, false};
            std::string err;
            DiskPrefixCache dc;
            EXTENSA_ASSERT(dc.open(opts, ctx, err));

            // Track 10 distinct prompts: the ring caps at 8, so the oldest (P0) loses protection while
            // P1..P8 stay protected as ring members and P9 is the committed prompt.
            std::vector<std::vector<int32_t>> prompts;
            for (uint32_t i = 0; i < 10; ++i) {
                prompts.push_back(std::vector<int32_t>(2048, static_cast<int32_t>(i)));
                dc.track_prompt(prompts.back());
            }
            EXTENSA_ASSERT(!dc.is_protected_prompt(prompts[0]));
            for (uint32_t i = 1; i < 10; ++i) EXTENSA_ASSERT(dc.is_protected_prompt(prompts[i]));

            // close() clears the ring: nothing stays protected.
            dc.close();
            for (uint32_t i = 0; i < 10; ++i) EXTENSA_ASSERT(!dc.is_protected_prompt(prompts[i]));
        }
        // Dedup: with the ring full (8), re-pushing a member must not take a second slot. Without dedup
        // the duplicate rp[6] would push rp[0] out of the ring, losing its protection.
        {
            const fs::path dedup_dir = root / "cache-ring-dedup";
            DiskPrefixCacheOptions opts;
            opts.dir = dedup_dir.string();
            opts.disk_budget_bytes = 10ull << 20;
            opts.min_free_disk_bytes = 4ull << 30;
            opts.min_persist_tokens = 1024u;
            DiskPrefixCacheContext ctx{123, 0, 0, 0, 0, false};
            std::string err;
            DiskPrefixCache dc;
            EXTENSA_ASSERT(dc.open(opts, ctx, err));

            std::vector<std::vector<int32_t>> rp;
            for (uint32_t i = 0; i < 8; ++i) {
                rp.push_back(std::vector<int32_t>(2048, static_cast<int32_t>(i)));
                dc.track_prompt(rp.back());
            }
            // committed = rp[7]; ring = [rp[6] .. rp[0]] (7 entries).
            dc.track_prompt(rp[6]);  // pushes rp[7] -> ring full (8 entries); committed = rp[6]
            dc.track_prompt(rp[7]);  // pushes rp[6] (already in ring) -> dedup, no duplicate slot
            EXTENSA_ASSERT(dc.is_protected_prompt(rp[0]));
            dc.close();
        }
    }

    // 6c. Ring protection with persisted prompts: ring members survive LRU eviction that drops
    // unprotected saves, and the ring's own floor is bounded to half the disk budget.
    {
        // Each 2048-token checkpoint = 128 + 8192 + 4096 + 1024 + 2*8192 = 29,824 bytes (distinct pages).
        auto mk = [&](int32_t base, uint8_t pseed) {
            std::vector<int32_t> t(2048);
            std::iota(t.begin(), t.end(), base);
            return make_cp(t, base + 2047, base + 2046, static_cast<uint8_t>(base & 0xFF), 0x11, 2, 8192, pseed);
        };
        auto ring_ctx = [] {
            DiskPrefixCacheContext ctx;
            ctx.model_fingerprint = 0xC0FFEEull;
            ctx.kv_mode = 1u;
            ctx.state_bytes = 4096u;
            ctx.kv_page_bytes = 8192u;
            ctx.dflash_ring_bytes = 1024u;
            return ctx;
        };
        auto probe = [](const std::unique_ptr<PrefixCheckpoint>& cp) {
            std::vector<int32_t> t = cp->tokens;
            t.push_back(1);
            return t;
        };

        // Eviction protection: a tight budget forces eviction; ring members + committed survive while the
        // oldest unprotected save is evicted instead (P0 is oldest overall, so only protection saves it).
        {
            const fs::path evict_dir = root / "cache-ring-evict";
            DiskPrefixCacheOptions opts;
            opts.dir = evict_dir.string();
            opts.disk_budget_bytes = 160000;  // fits 5 checkpoints (149,120 B), not 6
            opts.min_free_disk_bytes = 4ull << 30;
            opts.min_persist_tokens = 2048u;
            auto ctx = ring_ctx();
            std::string err;
            DiskPrefixCache dc;
            EXTENSA_ASSERT_MSG(dc.open(opts, ctx, err, abundant_space), err.c_str());

            auto p0 = mk(10000, 0x21), p1 = mk(20000, 0x22), p2 = mk(30000, 0x23);
            bool saved = false;
            EXTENSA_ASSERT_MSG(dc.save(*p0, err, &saved), err.c_str()); EXTENSA_ASSERT(saved);
            dc.track_prompt(p0->tokens);
            EXTENSA_ASSERT_MSG(dc.save(*p1, err, &saved), err.c_str()); EXTENSA_ASSERT(saved);
            dc.track_prompt(p1->tokens);
            EXTENSA_ASSERT_MSG(dc.save(*p2, err, &saved), err.c_str()); EXTENSA_ASSERT(saved);
            dc.track_prompt(p2->tokens);  // committed = P2; ring = [P1, P0]

            // Untracked saves fill the disk; the 6th save must evict an unprotected entry, never a ring member.
            auto p3 = mk(40000, 0x24), p4 = mk(50000, 0x25), p5 = mk(60000, 0x26);
            EXTENSA_ASSERT_MSG(dc.save(*p3, err, &saved), err.c_str()); EXTENSA_ASSERT(saved);
            EXTENSA_ASSERT_MSG(dc.save(*p4, err, &saved), err.c_str()); EXTENSA_ASSERT(saved);
            EXTENSA_ASSERT_MSG(dc.save(*p5, err, &saved), err.c_str()); EXTENSA_ASSERT(saved);

            EXTENSA_ASSERT(dc.find_longest_prefix_len(probe(p0)) == 2048u);  // ring-protected: survived
            EXTENSA_ASSERT(dc.find_longest_prefix_len(probe(p1)) == 2048u);  // ring-protected: survived
            EXTENSA_ASSERT(dc.find_longest_prefix_len(probe(p2)) == 2048u);  // committed: survived
            EXTENSA_ASSERT(dc.find_longest_prefix_len(probe(p3)) == 0u);     // unprotected: evicted first (LRU)
            EXTENSA_ASSERT(dc.total_disk_bytes() <= opts.disk_budget_bytes);
        }

        // Budget bound: under a tight budget the ring trims its oldest persisted member so the protected
        // floor stays <= budget/2 and new saves are not starved.
        {
            const fs::path bound_dir = root / "cache-ring-bound";
            DiskPrefixCacheOptions opts;
            opts.dir = bound_dir.string();
            opts.disk_budget_bytes = 64ull << 10;  // ring_cap = 32 KiB ~ one 29,824 B checkpoint
            opts.min_free_disk_bytes = 4ull << 30;
            opts.min_persist_tokens = 2048u;
            auto ctx = ring_ctx();
            std::string err;
            DiskPrefixCache dc;
            EXTENSA_ASSERT_MSG(dc.open(opts, ctx, err, abundant_space), err.c_str());

            auto p0 = mk(70000, 0x31), p1 = mk(80000, 0x32), p2 = mk(90000, 0x33);
            bool saved = false;
            EXTENSA_ASSERT_MSG(dc.save(*p0, err, &saved), err.c_str()); EXTENSA_ASSERT(saved);
            dc.track_prompt(p0->tokens);
            EXTENSA_ASSERT_MSG(dc.save(*p1, err, &saved), err.c_str()); EXTENSA_ASSERT(saved);
            dc.track_prompt(p1->tokens);
            // Tracking P2 rotates P1 into the ring; the ring floor (P1+P0 = 59,648 B) now exceeds the
            // 32 KiB cap, so the oldest member P0 is trimmed and loses protection.
            dc.track_prompt(p2->tokens);

            EXTENSA_ASSERT(!dc.is_protected_prompt(p0->tokens));  // trimmed by the budget-aware cap
            EXTENSA_ASSERT(dc.is_protected_prompt(p1->tokens));   // newest ring member kept
            EXTENSA_ASSERT(dc.is_protected_prompt(p2->tokens));   // committed
        }

        // Lazy-flush gap: ring members persisted only after the rotation (lazy prompts) push the ring
        // floor above the cap with no rotation to trim it. The next floor-blocked save re-trims the
        // oldest ring entries and proceeds instead of staying blocked until another rotation.
        {
            const fs::path lazy_dir = root / "cache-ring-lazy";
            DiskPrefixCacheOptions opts;
            opts.dir = lazy_dir.string();
            opts.disk_budget_bytes = 96ull << 10;  // ring_cap = 48 KiB; 3 checkpoints (89,472 B) fit
            opts.min_free_disk_bytes = 4ull << 30;
            opts.min_persist_tokens = 2048u;
            auto ctx = ring_ctx();
            std::string err;
            DiskPrefixCache dc;
            EXTENSA_ASSERT_MSG(dc.open(opts, ctx, err, abundant_space), err.c_str());

            auto p0 = mk(100000, 0x41), p1 = mk(110000, 0x42), p2 = mk(120000, 0x43);
            bool saved = false;
            // Rotate first while nothing is persisted: the rotation-time trim sees ring_floor == 0.
            dc.track_prompt(p0->tokens);
            dc.track_prompt(p1->tokens);
            dc.track_prompt(p2->tokens);  // committed = P2; ring = [P1, P0], floor still 0
            // Lazy flush: the ring members land on disk only now, pushing the ring floor to 59,648 B —
            // above the 48 KiB cap — with no rotation left to trim it.
            EXTENSA_ASSERT_MSG(dc.save(*p0, err, &saved), err.c_str()); EXTENSA_ASSERT(saved);
            EXTENSA_ASSERT_MSG(dc.save(*p1, err, &saved), err.c_str()); EXTENSA_ASSERT(saved);
            EXTENSA_ASSERT_MSG(dc.save(*p2, err, &saved), err.c_str()); EXTENSA_ASSERT(saved);

            // A fresh save is floor-blocked (floor 89,472 + incoming 29,824 > 96 KiB) until the re-trim
            // drops the oldest ring member; it must proceed instead of being skipped.
            auto p3 = mk(130000, 0x44);
            EXTENSA_ASSERT_MSG(dc.save(*p3, err, &saved), err.c_str());
            EXTENSA_ASSERT(saved);
            EXTENSA_ASSERT(dc.skipped_floor_blocked_count() == 0u);  // rescued by the re-trim, never skipped
            EXTENSA_ASSERT(!dc.is_protected_prompt(p0->tokens));     // oldest ring member trimmed
            EXTENSA_ASSERT(dc.find_longest_prefix_len(probe(p3)) == 2048u);
            EXTENSA_ASSERT(dc.total_disk_bytes() <= opts.disk_budget_bytes);
        }

        // Streaming floor blocks are accounted: when even a re-trim cannot make room, the streaming
        // path must skip and count the floor block (previously only save() counted it).
        {
            const fs::path stream_dir = root / "cache-ring-stream";
            DiskPrefixCacheOptions opts;
            opts.dir = stream_dir.string();
            opts.disk_budget_bytes = 40000;  // committed checkpoint (29,824 B) + incoming cannot fit
            opts.min_free_disk_bytes = 4ull << 30;
            opts.min_persist_tokens = 2048u;
            auto ctx = ring_ctx();
            std::string err;
            DiskPrefixCache dc;
            EXTENSA_ASSERT_MSG(dc.open(opts, ctx, err, abundant_space), err.c_str());

            auto p2 = mk(140000, 0x51);
            bool saved = false;
            dc.track_prompt(p2->tokens);
            EXTENSA_ASSERT_MSG(dc.save(*p2, err, &saved), err.c_str()); EXTENSA_ASSERT(saved);

            // Streaming save of a fresh prompt: the committed checkpoint alone plus the incoming
            // checkpoint cannot fit in 40,000 B even with an empty ring, so the streaming path must
            // skip and count the floor block.
            std::vector<int32_t> st_tokens(2048);
            std::iota(st_tokens.begin(), st_tokens.end(), 150000);
            std::vector<uint8_t> st_state(4096, 0x5A);
            std::vector<uint8_t> st_dflash(1024, 0x33);
            std::vector<uint8_t> page(8192, 0x77);
            DiskCheckpointMeta meta;
            meta.tokens = &st_tokens;
            meta.pos = 2048;
            meta.prev_tok1 = st_tokens.back();
            meta.prev_tok2 = st_tokens[2046];
            meta.state_bytes = &st_state;
            meta.dflash_ring_bytes = &st_dflash;
            meta.kv_pages = 2;
            meta.kv_page_bytes = 8192;
            EXTENSA_ASSERT_MSG(dc.save_streaming(
                meta,
                [&](uint32_t, uint8_t* dst, uint64_t n, std::string&) {
                    std::memcpy(dst, page.data(), static_cast<size_t>(n));
                    return true;
                },
                err, &saved), err.c_str());
            EXTENSA_ASSERT(!saved);
            EXTENSA_ASSERT(dc.skipped_floor_blocked_count() == 1u);
        }
    }

    // 7. v3 Content-addressed page deduplication (10-page -> 12-page writes ONLY 2 new .kvpg, existing 10 untouched!),
    //    bit-exact restore (external + trailing inline page), lineage pruning, and orphan .kvpg GC under max_bytes.
    {
        const fs::path dedup_dir = root / "cache-v3-dedup";
        constexpr uint64_t kPageBytes = 8192ull;
        // Budget of 220 KiB fits cp10 + cp12 with shared pages (~203.6 KiB),
        // but NOT cp12 + disjoint cp_other (~290.4 KiB) so saving cp_other must evict cp12 & GC all 12 orphan .kvpg!
        DiskPrefixCacheOptions opts;
        opts.dir = dedup_dir.string();
        opts.disk_budget_bytes = 220ull << 10;
        opts.min_free_disk_bytes = 4ull << 30;
        opts.min_persist_tokens = 2048u;

        DiskPrefixCacheContext ctx;
        ctx.model_fingerprint = 0xCAFEBABE12345678ull;
        ctx.kv_mode = 0x101u;
        ctx.state_bytes = 4096u;
        ctx.kv_page_bytes = kPageBytes;
        ctx.dflash_ring_bytes = 1024u;
        ctx.check_dflash_bytes = true;

        DiskPrefixCache dc;
        EXTENSA_ASSERT_MSG(dc.open(opts, ctx, err, abundant_space), err.c_str());

        auto make_page = [&](uint32_t seed) {
            auto pg = std::make_shared<std::vector<uint8_t>>(static_cast<size_t>(kPageBytes));
            for (size_t i = 0; i < static_cast<size_t>(kPageBytes); ++i) {
                (*pg)[i] = static_cast<uint8_t>(((seed * 97u) ^ (i * 29u + (i >> 6))) & 0xFFu);
            }
            return pg;
        };

        std::vector<std::shared_ptr<std::vector<uint8_t>>> pages12;
        for (uint32_t p = 0; p < 12u; ++p) pages12.push_back(make_page(100u + p));
        auto trailing_partial = make_page(999u);

        // Save 10-page checkpoint (10,240 tokens -> 10 external .kvpg pages, 0 inline)
        std::vector<int32_t> tok10(10u * 1024u);
        std::iota(tok10.begin(), tok10.end(), 1);
        auto cp10 = std::make_unique<PrefixCheckpoint>();
        cp10->tokens = tok10;
        cp10->pos = static_cast<int32_t>(tok10.size());
        cp10->prev_tok1 = tok10.back();
        cp10->prev_tok2 = tok10[tok10.size() - 2u];
        cp10->state_bytes.assign(4096u, 0x41);
        cp10->dflash_ring_bytes.assign(1024u, 0x42);
        cp10->kv_pages = 10u;
        cp10->kv_page_data.assign(pages12.begin(), pages12.begin() + 10);

        bool saved = false;
        EXTENSA_ASSERT_MSG(dc.save(*cp10, err, &saved), err.c_str());
        EXTENSA_ASSERT(saved && dc.pages_written_count() == 10u && dc.unique_page_count() == 10u);

        // Record exact filenames + mtimes of all 10 .kvpg files
        std::vector<std::pair<fs::path, fs::file_time_type>> orig_pages;
        for (const auto& ent : fs::directory_iterator(dedup_dir / "pages")) {
            if (ent.is_regular_file() && ent.path().extension() == ".kvpg") {
                orig_pages.emplace_back(ent.path(), fs::last_write_time(ent.path()));
            }
        }
        EXTENSA_ASSERT(orig_pages.size() == 10u);
        const uint64_t bytes_after_10 = dc.bytes_written_total();

        // Save 12-page + 300-token extension (12,588 tokens -> 12 external .kvpg + 1 inline partial page!)
        std::vector<int32_t> tok12 = tok10;
        for (int32_t i = 0; i < 2 * 1024 + 300; ++i) tok12.push_back(50000 + i);
        auto cp12 = std::make_unique<PrefixCheckpoint>();
        cp12->tokens = tok12;
        cp12->pos = static_cast<int32_t>(tok12.size());
        cp12->prev_tok1 = tok12.back();
        cp12->prev_tok2 = tok12[tok12.size() - 2u];
        cp12->state_bytes.assign(4096u, 0x51);
        cp12->dflash_ring_bytes.assign(1024u, 0x52);
        cp12->kv_pages = 13u;
        cp12->kv_page_data = pages12;
        cp12->kv_page_data.push_back(trailing_partial);

        EXTENSA_ASSERT_MSG(dc.save(*cp12, err, &saved), err.c_str());
        EXTENSA_ASSERT(saved);
        // CRITICAL: ONLY 2 new .kvpg files written (10 existing .kvpg files completely untouched!)
        EXTENSA_ASSERT(dc.pages_written_count() == 12u);
        EXTENSA_ASSERT(dc.unique_page_count() == 12u);
        for (const auto& op : orig_pages) {
            EXTENSA_ASSERT(fs::exists(op.first));
            EXTENSA_ASSERT(fs::last_write_time(op.first) == op.second);
        }
        const uint64_t expected_manifest12 =
            128ull + tok12.size() * sizeof(int32_t) + 4096ull + 1024ull + 12ull * sizeof(uint64_t) + kPageBytes;
        EXTENSA_ASSERT(dc.bytes_written_total() - bytes_after_10 == 2ull * kPageBytes + expected_manifest12);

        // Restore 12-page + trailing partial checkpoint -> 100% bit-exact!
        std::vector<int32_t> q12 = tok12;
        q12.push_back(777777);
        std::unique_ptr<PrefixCheckpoint> restored12;
        EXTENSA_ASSERT_MSG(dc.load_longest_prefix(q12, false, restored12, err), err.c_str());
        EXTENSA_ASSERT(restored12 && restored12->tokens == cp12->tokens && restored12->pos == cp12->pos);
        EXTENSA_ASSERT(restored12->state_bytes == cp12->state_bytes && restored12->dflash_ring_bytes == cp12->dflash_ring_bytes);
        EXTENSA_ASSERT(restored12->kv_pages == 13u && restored12->kv_page_data.size() == 13u);
        for (uint32_t p = 0; p < 13u; ++p) {
            EXTENSA_ASSERT(*restored12->kv_page_data[p] == *cp12->kv_page_data[p]);
        }

        // Prune superseded 10-page ancestor -> manifest removed, all 12 shared .kvpg preserved!
        EXTENSA_ASSERT(dc.prune_superseded_ancestors(cp12->tokens) == 1u);
        EXTENSA_ASSERT(dc.matching_checkpoint_count() == 1u && dc.unique_page_count() == 12u);

        // Save a disjoint 10-page checkpoint -> evicts cp12 AND garbage-collects all 12 orphaned .kvpg files!
        std::vector<int32_t> tok_other(10u * 1024u);
        std::iota(tok_other.begin(), tok_other.end(), 200000);
        auto cp_other = make_cp(tok_other, 210239, 210238, 0x91, 0x92, 10u, kPageBytes, 0xD5);
        EXTENSA_ASSERT_MSG(dc.save(*cp_other, err, &saved), err.c_str());
        EXTENSA_ASSERT(saved && dc.evictions_count() == 1u);
        EXTENSA_ASSERT(dc.total_disk_bytes() <= opts.disk_budget_bytes);
        EXTENSA_ASSERT(dc.unique_page_count() == 10u);
        EXTENSA_ASSERT(dc.pages_gc_deleted_count() >= 12u);

        // Verify actual filesystem bytes match total_disk_bytes() exactly (0 leaked orphan .kvpg!)
        uint64_t actual_disk_bytes = 0;
        size_t actual_kvpg = 0;
        for (const auto& ent : fs::recursive_directory_iterator(dedup_dir)) {
            if (ent.is_regular_file()) {
                actual_disk_bytes += ent.file_size();
                if (ent.path().extension() == ".kvpg") ++actual_kvpg;
            }
        }
        EXTENSA_ASSERT(actual_kvpg == 10u);
        EXTENSA_ASSERT(actual_disk_bytes == dc.total_disk_bytes());
        EXTENSA_ASSERT(actual_disk_bytes <= opts.disk_budget_bytes);
    }

    // 7b. Streaming longest-prefix restore with parallel prefetch ring (>8 pages wraps ring multiple times),
    //     strict ordered delivery 0..N-1, inline trailing page, and consumer-failure safety (never deletes manifest).
    {
        const fs::path sp_dir = root / "cache-v3-stream-prefetch";
        constexpr uint64_t kPageBytes = 8192ull;
        DiskPrefixCacheOptions opts;
        opts.dir = sp_dir.string();
        opts.disk_budget_bytes = 64ull << 20;
        opts.min_free_disk_bytes = 4ull << 30;
        opts.min_persist_tokens = 2048u;

        DiskPrefixCacheContext ctx;
        ctx.model_fingerprint = 0x123456789ABCDEF0ull;
        ctx.kv_mode = 0x100u;
        ctx.state_bytes = 4096u;
        ctx.kv_page_bytes = kPageBytes;
        ctx.dflash_ring_bytes = 1024u;
        ctx.check_dflash_bytes = true;

        DiskPrefixCache dc;
        EXTENSA_ASSERT_MSG(dc.open(opts, ctx, err, abundant_space), err.c_str());

        std::vector<std::shared_ptr<std::vector<uint8_t>>> pages;
        for (uint32_t p = 0; p < 25u; ++p) {
            auto pg = std::make_shared<std::vector<uint8_t>>(static_cast<size_t>(kPageBytes));
            for (size_t i = 0; i < static_cast<size_t>(kPageBytes); ++i) {
                (*pg)[i] = static_cast<uint8_t>(((p * 131u) ^ (i * 17u + (i >> 5))) & 0xFFu);
            }
            pages.push_back(pg);
        }
        std::vector<int32_t> toks(24u * 1024u + 300u);
        std::iota(toks.begin(), toks.end(), 7000);
        auto cp = std::make_unique<PrefixCheckpoint>();
        cp->tokens = toks;
        cp->pos = static_cast<int32_t>(toks.size());
        cp->prev_tok1 = toks.back();
        cp->prev_tok2 = toks[toks.size() - 2u];
        cp->state_bytes.assign(4096u, 0x63);
        cp->dflash_ring_bytes.assign(1024u, 0x64);
        cp->kv_pages = 25u;
        cp->kv_page_data = pages;

        bool saved = false;
        EXTENSA_ASSERT_MSG(dc.save(*cp, err, &saved), err.c_str());
        EXTENSA_ASSERT(saved);

        std::vector<int32_t> q_prompt = toks;
        for (int32_t i = 0; i < 512; ++i) q_prompt.push_back(900000 + i);

        // (a) Successful streaming restore: prepare called once, 25 pages delivered strictly in order 0..24.
        DiskCheckpointHeaderInfo info;
        uint64_t file_bytes = 0;
        bool prep_called = false;
        uint32_t next_page = 0u;
        const bool ok_stream = dc.load_longest_prefix_streaming(
            q_prompt, /*allow_exact=*/false,
            [&](const DiskCheckpointHeaderInfo& hi, std::string& perr) -> bool {
                (void) perr;
                prep_called = true;
                return hi.tokens == cp->tokens && hi.kv_pages == 25u;
            },
            [&](uint32_t page_idx, const uint8_t* src, uint64_t page_bytes, std::string& cerr) -> bool {
                (void) cerr;
                if (page_idx != next_page || page_idx >= 25u || page_bytes != kPageBytes) return false;
                const bool eq = std::memcmp(src, pages[page_idx]->data(), static_cast<size_t>(kPageBytes)) == 0;
                ++next_page;
                return eq;
            },
            info, err, &file_bytes);
        EXTENSA_ASSERT_MSG(ok_stream, err.c_str());
        EXTENSA_ASSERT(prep_called && next_page == 25u);
        EXTENSA_ASSERT(info.tokens == cp->tokens && info.pos == cp->pos);
        EXTENSA_ASSERT(info.state_bytes == cp->state_bytes && info.dflash_ring_bytes == cp->dflash_ring_bytes);
        EXTENSA_ASSERT(file_bytes > 0u);

        // (b) Consumer abort mid-stream must fail cleanly, preserve manifest file and index entry.
        DiskCheckpointHeaderInfo info2;
        uint32_t seen_pages = 0u;
        err.clear();
        const bool ok_abort = dc.load_longest_prefix_streaming(
            q_prompt, /*allow_exact=*/false,
            [](const DiskCheckpointHeaderInfo&, std::string&) -> bool { return true; },
            [&](uint32_t page_idx, const uint8_t*, uint64_t, std::string& cerr) -> bool {
                ++seen_pages;
                if (page_idx == 7u) {
                    cerr = "simulated consumer abort";
                    return false;
                }
                return true;
            },
            info2, err);
        EXTENSA_ASSERT(!ok_abort);
        EXTENSA_ASSERT(err == "simulated consumer abort");
        EXTENSA_ASSERT(seen_pages >= 8u && seen_pages < 25u);
        size_t manifest_files = 0u;
        for (const auto& ent : fs::directory_iterator(sp_dir)) {
            if (ent.is_regular_file() && ent.path().extension() == ".ecpk") ++manifest_files;
        }
        EXTENSA_ASSERT(manifest_files == 1u);
        EXTENSA_ASSERT(dc.matching_checkpoint_count() == 1u);

        // (c) Subsequent restore after consumer abort still succeeds 100% bit-exact (no leaked worker state),
        //     and repeated rapid wraparound trials never deliver stale ring slots.
        for (int trial = 0; trial < 20; ++trial) {
            uint32_t next_after_abort = 0u;
            err.clear();
            const bool ok_after = dc.load_longest_prefix_streaming(
                q_prompt, false,
                [](const DiskCheckpointHeaderInfo&, std::string&) -> bool { return true; },
                [&](uint32_t page_idx, const uint8_t* src, uint64_t, std::string&) -> bool {
                    if (page_idx != next_after_abort) return false;
                    ++next_after_abort;
                    return std::memcmp(src, pages[page_idx]->data(), static_cast<size_t>(kPageBytes)) == 0;
                },
                info2, err);
            EXTENSA_ASSERT_MSG(ok_after, err.c_str());
            EXTENSA_ASSERT(next_after_abort == 25u);
        }

#ifndef _WIN32
        // (d) Transient page open failure (EACCES) must NOT delete manifest, drop index entry, or unlink .kvpg files
        //     on either streaming or non-streaming restore, and retry after recovery must succeed bit-exact.
        if (::geteuid() != 0) {
            fs::path locked_pg;
            size_t kvpg_before = 0u;
            for (const auto& ent : fs::directory_iterator(sp_dir / "pages")) {
                if (ent.is_regular_file() && ent.path().extension() == ".kvpg") {
                    ++kvpg_before;
                    if (locked_pg.empty()) locked_pg = ent.path();
                }
            }
            EXTENSA_ASSERT(kvpg_before >= 24u && !locked_pg.empty());
            std::error_code pec;
            fs::permissions(locked_pg, fs::perms::none, fs::perm_options::replace, pec);
            EXTENSA_ASSERT(!pec);

            DiskCheckpointHeaderInfo info_t;
            err.clear();
            const bool ok_stream_t = dc.load_longest_prefix_streaming(
                q_prompt, false,
                [](const DiskCheckpointHeaderInfo&, std::string&) -> bool { return true; },
                [](uint32_t, const uint8_t*, uint64_t, std::string&) -> bool { return true; },
                info_t, err);
            EXTENSA_ASSERT(!ok_stream_t);
            EXTENSA_ASSERT(dc.matching_checkpoint_count() == 1u);

            std::unique_ptr<PrefixCheckpoint> cp_t;
            err.clear();
            const bool ok_load_t = dc.load_longest_prefix(q_prompt, false, cp_t, err);
            EXTENSA_ASSERT(!ok_load_t);
            EXTENSA_ASSERT(dc.matching_checkpoint_count() == 1u);

            size_t kvpg_after = 0u;
            for (const auto& ent : fs::directory_iterator(sp_dir / "pages")) {
                if (ent.is_regular_file() && ent.path().extension() == ".kvpg") ++kvpg_after;
            }
            EXTENSA_ASSERT(kvpg_after == kvpg_before);

            fs::permissions(locked_pg, fs::perms::owner_read | fs::perms::owner_write, fs::perm_options::replace, pec);
            EXTENSA_ASSERT(!pec);

            uint32_t next_recovered = 0u;
            err.clear();
            const bool ok_rec = dc.load_longest_prefix_streaming(
                q_prompt, false,
                [](const DiskCheckpointHeaderInfo&, std::string&) -> bool { return true; },
                [&](uint32_t page_idx, const uint8_t* src, uint64_t, std::string&) -> bool {
                    if (page_idx != next_recovered) return false;
                    ++next_recovered;
                    return std::memcmp(src, pages[page_idx]->data(), static_cast<size_t>(kPageBytes)) == 0;
                },
                info_t, err);
            EXTENSA_ASSERT_MSG(ok_rec, err.c_str());
            EXTENSA_ASSERT(next_recovered == 25u);
        }
#endif
        dc.close();
    }

    // 8. Corrupt/missing .kvpg recovery (graceful miss + cleanup + fallback), legacy v1/v2 auto-purge & orphan .kvpg GC on open()
    {
        const fs::path rec_dir = root / "cache-v3-recovery";
        constexpr uint64_t kPageBytes = 8192ull;
        DiskPrefixCacheOptions opts;
        opts.dir = rec_dir.string();
        opts.disk_budget_bytes = 64ull << 20;
        opts.min_free_disk_bytes = 4ull << 30;
        opts.min_persist_tokens = 2048u;

        DiskPrefixCacheContext ctx;
        ctx.model_fingerprint = 0xDEADBEEFCAFE0001ull;
        ctx.kv_mode = 0x100u;
        ctx.state_bytes = 4096u;
        ctx.kv_page_bytes = kPageBytes;
        ctx.dflash_ring_bytes = 1024u;
        ctx.check_dflash_bytes = true;

        std::vector<int32_t> tok_base(2048);
        std::iota(tok_base.begin(), tok_base.end(), 500);
        auto cp_base = make_cp(tok_base, 2547, 2546, 0x11, 0x12, 2, kPageBytes, 0x13);

        std::vector<int32_t> tok_ext = tok_base;
        for (int32_t i = 0; i < 2048; ++i) tok_ext.push_back(40000 + i);
        auto cp_ext = make_cp(tok_ext, 42047, 42046, 0x21, 0x22, 4, kPageBytes, 0x77);
        // Share pages 0 & 1 with cp_base; pages 2 & 3 are unique to cp_ext
        cp_ext->kv_page_data[0] = cp_base->kv_page_data[0];
        cp_ext->kv_page_data[1] = cp_base->kv_page_data[1];

        auto kvpg_path_for = [&](const std::vector<uint8_t>& pg) -> fs::path {
            char nm[96];
            std::snprintf(nm, sizeof(nm), "%016llx-%llu.kvpg",
                          static_cast<unsigned long long>(hash_kv_page(pg.data(), pg.size())),
                          static_cast<unsigned long long>(pg.size()));
            return rec_dir / "pages" / nm;
        };

        {
            DiskPrefixCache dc;
            EXTENSA_ASSERT_MSG(dc.open(opts, ctx, err, abundant_space), err.c_str());
            bool saved = false;
            EXTENSA_ASSERT_MSG(dc.save(*cp_base, err, &saved), err.c_str());
            EXTENSA_ASSERT(saved);
            EXTENSA_ASSERT_MSG(dc.save(*cp_ext, err, &saved), err.c_str());
            EXTENSA_ASSERT(saved && dc.unique_page_count() == 4u);

            // Case A: Delete one unique .kvpg of cp_ext -> load falls back cleanly to cp_base & GCs the other unique .kvpg!
            const fs::path ext_pg2 = kvpg_path_for(*cp_ext->kv_page_data[2]);
            const fs::path ext_pg3 = kvpg_path_for(*cp_ext->kv_page_data[3]);
            EXTENSA_ASSERT(fs::exists(ext_pg2) && fs::exists(ext_pg3));
            fs::remove(ext_pg2);

            std::vector<int32_t> q_ext = tok_ext;
            q_ext.push_back(999);
            std::unique_ptr<PrefixCheckpoint> restored;
            EXTENSA_ASSERT(dc.load_longest_prefix(q_ext, false, restored, err));
            EXTENSA_ASSERT(restored && restored->tokens == cp_base->tokens);
            EXTENSA_ASSERT(dc.corrupt_deleted_count() == 1u);
            EXTENSA_ASSERT(!fs::exists(ext_pg3));  // orphan unique page GC'd!
            EXTENSA_ASSERT(dc.unique_page_count() == 2u);

            // Case B: Re-save cp_ext, flip 1 byte inside ext_pg3 -> hash mismatch detected, corrupt .kvpg + .ecpk deleted, falls back!
            EXTENSA_ASSERT_MSG(dc.save(*cp_ext, err, &saved), err.c_str());
            EXTENSA_ASSERT(saved && fs::exists(ext_pg3));
            {
                std::fstream fio(ext_pg3, std::ios::binary | std::ios::in | std::ios::out);
                EXTENSA_ASSERT(fio.is_open());
                fio.seekg(128, std::ios::beg);
                char b = 0;
                fio.read(&b, 1);
                b ^= 0x3C;
                fio.seekp(128, std::ios::beg);
                fio.write(&b, 1);
            }
            EXTENSA_ASSERT(dc.load_longest_prefix(q_ext, false, restored, err));
            EXTENSA_ASSERT(restored && restored->tokens == cp_base->tokens);
            EXTENSA_ASSERT(dc.corrupt_deleted_count() == 2u);
            EXTENSA_ASSERT(!fs::exists(ext_pg3) && !fs::exists(ext_pg2));
            EXTENSA_ASSERT(dc.unique_page_count() == 2u);
        }

        // Case C: Legacy v1 & v2 monolithic .ecpk auto-purge + orphan .kvpg + stale pages/.tmp sweep on open()!
        {
            auto write_legacy_ecpk = [](const fs::path& p, uint32_t ver) {
                uint8_t hdr[128]{};
                std::memcpy(hdr, "EXPC0001", 8);
                std::memcpy(hdr + 8, &ver, sizeof(ver));
                const uint32_t hbytes = 128u;
                std::memcpy(hdr + 12, &hbytes, sizeof(hbytes));
                std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
                ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
                const std::string payload(512, 'Z');
                ofs.write(payload.data(), static_cast<std::streamsize>(payload.size()));
            };
            const fs::path v1_file = rec_dir / "ckpt-legacy-v1.ecpk";
            const fs::path v2_file = rec_dir / "ckpt-legacy-v2.ecpk";
            const fs::path orphan_kvpg = rec_dir / "pages" / "0123456789abcdef-8192.kvpg";
            const fs::path stale_pg_tmp = rec_dir / "pages" / "0123456789abcdef-8192.kvpg.tmp.99999999.1";
            write_legacy_ecpk(v1_file, 1u);
            write_legacy_ecpk(v2_file, 2u);
            {
                std::ofstream ofs(orphan_kvpg, std::ios::binary);
                std::vector<char> junk(kPageBytes, 'O');
                ofs.write(junk.data(), static_cast<std::streamsize>(junk.size()));
            }
            {
                std::ofstream ofs(stale_pg_tmp, std::ios::binary);
                ofs << "partial";
            }

            DiskPrefixCache dc_reopen;
            EXTENSA_ASSERT_MSG(dc_reopen.open(opts, ctx, err, abundant_space), err.c_str());
            EXTENSA_ASSERT(!fs::exists(v1_file) && !fs::exists(v2_file));
            EXTENSA_ASSERT(!fs::exists(orphan_kvpg) && !fs::exists(stale_pg_tmp));
            EXTENSA_ASSERT(dc_reopen.legacy_deleted_count() == 2u);
            EXTENSA_ASSERT(dc_reopen.pages_gc_deleted_count() >= 1u);
            EXTENSA_ASSERT(dc_reopen.matching_checkpoint_count() == 1u);
            EXTENSA_ASSERT(dc_reopen.unique_page_count() == 2u);

            std::vector<int32_t> q_base = tok_base;
            q_base.push_back(42);
            std::unique_ptr<PrefixCheckpoint> restored;
            EXTENSA_ASSERT_MSG(dc_reopen.load_longest_prefix(q_base, false, restored, err), err.c_str());
            EXTENSA_ASSERT(restored && restored->tokens == cp_base->tokens && restored->state_bytes == cp_base->state_bytes);
            dc_reopen.close();
        }

        // Case D: Unrelated files (including unrelated .tmp.* files) in cache root and pages/ MUST be preserved
        // across open(), loaded clear(), unloaded clear (open+clear+close), and clear_directory_recognized_files();
        // genuine stale cache temp files (.ecpk/.exlg/.kvpg + .tmp.<pid>.<seq>) ARE cleaned up on open().
        {
            // Direct unit test of os_compat::parse_recognized_tmp_filename (shared Linux + Windows matching logic).
            {
                static constexpr std::string_view kRootSfx[] = {".ecpk", ".exlg"};
                static constexpr std::string_view kPageSfx[] = {".kvpg"};
                int64_t parsed_pid = -1;

                // Recognized root & page temp files match strictly.
                EXTENSA_ASSERT(os_compat::parse_recognized_tmp_filename(
                    "ckpt-dead.ecpk.tmp.99999999.1", kRootSfx, &parsed_pid));
                EXTENSA_ASSERT(parsed_pid == 99999999);
                EXTENSA_ASSERT(os_compat::parse_recognized_tmp_filename(
                    "logits_dead.exlg.tmp.99999999.42", kRootSfx, &parsed_pid));
                EXTENSA_ASSERT(parsed_pid == 99999999);
                EXTENSA_ASSERT(os_compat::parse_recognized_tmp_filename(
                    "ckpt-zero.ecpk.tmp.0.1", kRootSfx, &parsed_pid));
                EXTENSA_ASSERT(parsed_pid == 0);
                EXTENSA_ASSERT(os_compat::parse_recognized_tmp_filename(
                    "0123456789abcdef-8192.kvpg.tmp.99999999.1", kPageSfx, &parsed_pid));
                EXTENSA_ASSERT(parsed_pid == 99999999);

                // Unrelated user files containing ".tmp." MUST NEVER match (Windows or Linux).
                EXTENSA_ASSERT(!os_compat::parse_recognized_tmp_filename("keep.tmp.txt", kRootSfx));
                EXTENSA_ASSERT(!os_compat::parse_recognized_tmp_filename("keep.tmp.txt", kPageSfx));
                EXTENSA_ASSERT(!os_compat::parse_recognized_tmp_filename("keep.tmp.99999999.1", kRootSfx));
                EXTENSA_ASSERT(!os_compat::parse_recognized_tmp_filename("keep.tmp.99999999.1", kPageSfx));
                EXTENSA_ASSERT(!os_compat::parse_recognized_tmp_filename("notes.txt.tmp.99999999.1", kRootSfx));

                // Wrong directory suffix, missing stem, malformed pid/seq, trailing chars, or empty suffix list fail.
                EXTENSA_ASSERT(!os_compat::parse_recognized_tmp_filename(
                    "0123456789abcdef-8192.kvpg.tmp.99999999.1", kRootSfx));
                EXTENSA_ASSERT(!os_compat::parse_recognized_tmp_filename(
                    "ckpt-dead.ecpk.tmp.99999999.1", kPageSfx));
                EXTENSA_ASSERT(!os_compat::parse_recognized_tmp_filename(".ecpk.tmp.99999999.1", kRootSfx));
                EXTENSA_ASSERT(!os_compat::parse_recognized_tmp_filename(".exlg.tmp.99999999.1", kRootSfx));
                EXTENSA_ASSERT(!os_compat::parse_recognized_tmp_filename(".kvpg.tmp.99999999.1", kPageSfx));
                EXTENSA_ASSERT(!os_compat::parse_recognized_tmp_filename("ckpt-dead.ecpk.tmp.99999999", kRootSfx));
                EXTENSA_ASSERT(!os_compat::parse_recognized_tmp_filename("ckpt-dead.ecpk.tmp.99999999.", kRootSfx));
                EXTENSA_ASSERT(!os_compat::parse_recognized_tmp_filename("ckpt-dead.ecpk.tmp..1", kRootSfx));
                EXTENSA_ASSERT(!os_compat::parse_recognized_tmp_filename("ckpt-dead.ecpk.tmp.99999999.1.bak", kRootSfx));
                EXTENSA_ASSERT(!os_compat::parse_recognized_tmp_filename("ckpt-dead.ecpk.tmp.-1.1", kRootSfx));
                EXTENSA_ASSERT(!os_compat::parse_recognized_tmp_filename("ckpt-dead.ecpk.tmp.abc.1", kRootSfx));
                EXTENSA_ASSERT(!os_compat::parse_recognized_tmp_filename(
                    "ckpt-dead.ecpk.tmp.999999999999999999999999999.1", kRootSfx));
                EXTENSA_ASSERT(!os_compat::parse_recognized_tmp_filename(
                    "foo.tmp.bar.ecpk.tmp.99999999.1", kRootSfx));
                EXTENSA_ASSERT(!os_compat::parse_recognized_tmp_filename("ckpt-dead.ecpk", kRootSfx));
                EXTENSA_ASSERT(!os_compat::parse_recognized_tmp_filename(
                    "ckpt-dead.ecpk.tmp.99999999.1", std::span<const std::string_view>{}));
            }

            const fs::path keep_root = rec_dir / "keep.txt";
            const fs::path keep_page = rec_dir / "pages" / "keep.txt";
            const fs::path keep_root_tmp_txt = rec_dir / "keep.tmp.txt";
            const fs::path keep_root_tmp_num = rec_dir / "keep.tmp.99999999.1";
            const fs::path keep_page_tmp_txt = rec_dir / "pages" / "keep.tmp.txt";
            const fs::path keep_page_tmp_num = rec_dir / "pages" / "keep.tmp.99999999.1";
            const fs::path stale_ecpk_tmp = rec_dir / "ckpt-stale.ecpk.tmp.99999999.1";
            const fs::path stale_exlg_tmp = rec_dir / "logits-stale.exlg.tmp.99999999.1";
            const fs::path stale_kvpg_tmp = rec_dir / "pages" / "0123456789abcdef-8192.kvpg.tmp.99999999.1";
            const fs::path sidecar_exlg = rec_dir / "sidecar-test.exlg";
#ifndef _WIN32
            const fs::path live_ecpk_tmp =
                rec_dir / ("ckpt-live.ecpk.tmp." + std::to_string(compat::current_pid()) + ".1");
            const fs::path sym_target = root / "tmp-symlink-target.txt";
            const fs::path sym_ecpk_tmp = rec_dir / "ckpt-sym.ecpk.tmp.99999999.1";
#endif
            {
                std::ofstream(keep_root, std::ios::binary) << "do-not-delete-root";
                std::ofstream(keep_page, std::ios::binary) << "do-not-delete-page";
                std::ofstream(keep_root_tmp_txt, std::ios::binary) << "keep-root-tmp-txt";
                std::ofstream(keep_root_tmp_num, std::ios::binary) << "keep-root-tmp-num";
                std::ofstream(keep_page_tmp_txt, std::ios::binary) << "keep-page-tmp-txt";
                std::ofstream(keep_page_tmp_num, std::ios::binary) << "keep-page-tmp-num";
                std::ofstream(stale_ecpk_tmp, std::ios::binary) << "stale-ecpk";
                std::ofstream(stale_exlg_tmp, std::ios::binary) << "stale-exlg";
                std::ofstream(stale_kvpg_tmp, std::ios::binary) << "stale-kvpg";
                std::ofstream(sidecar_exlg, std::ios::binary) << "sidecar-data";
#ifndef _WIN32
                std::ofstream(live_ecpk_tmp, std::ios::binary) << "live-pid-ecpk";
                std::ofstream(sym_target, std::ios::binary) << "outside-symlink-target";
                fs::create_symlink(sym_target, sym_ecpk_tmp);
#endif
            }

            // open() sweeps genuine stale cache temp files while preserving unrelated .tmp.* files,
            // live-PID temp files, and symlinks!
            DiskPrefixCache dc_safe;
            EXTENSA_ASSERT_MSG(dc_safe.open(opts, ctx, err, abundant_space), err.c_str());
            EXTENSA_ASSERT(fs::exists(keep_root) && fs::exists(keep_page));
            EXTENSA_ASSERT(fs::exists(keep_root_tmp_txt) && fs::exists(keep_root_tmp_num));
            EXTENSA_ASSERT(fs::exists(keep_page_tmp_txt) && fs::exists(keep_page_tmp_num));
            EXTENSA_ASSERT(!fs::exists(stale_ecpk_tmp));
            EXTENSA_ASSERT(!fs::exists(stale_exlg_tmp));
            EXTENSA_ASSERT(!fs::exists(stale_kvpg_tmp));
#ifndef _WIN32
            EXTENSA_ASSERT(fs::exists(live_ecpk_tmp));
            EXTENSA_ASSERT(fs::is_symlink(fs::symlink_status(sym_ecpk_tmp)) && fs::exists(sym_target));
#endif
            EXTENSA_ASSERT(dc_safe.matching_checkpoint_count() == 1u);

            // Loaded clear() deletes recognized .ecpk, .exlg, and pages/*.kvpg, preserving all keep.* files.
            err.clear();
            EXTENSA_ASSERT_MSG(dc_safe.clear(&err), err.c_str());
            EXTENSA_ASSERT(fs::exists(keep_root) && fs::exists(keep_page));
            EXTENSA_ASSERT(fs::exists(keep_root_tmp_txt) && fs::exists(keep_root_tmp_num));
            EXTENSA_ASSERT(fs::exists(keep_page_tmp_txt) && fs::exists(keep_page_tmp_num));
            EXTENSA_ASSERT(!fs::exists(sidecar_exlg));
            EXTENSA_ASSERT(dc_safe.matching_checkpoint_count() == 0u && dc_safe.unique_page_count() == 0u);
            for (const auto& ent : fs::directory_iterator(rec_dir)) {
                const auto ext = ent.path().extension();
                EXTENSA_ASSERT(ext != ".ecpk" && ext != ".exlg");
            }
            for (const auto& ent : fs::directory_iterator(rec_dir / "pages")) {
                EXTENSA_ASSERT(ent.path().extension() != ".kvpg");
            }
            dc_safe.close();

            // Unloaded clear (open + clear + close) & direct clear_directory_recognized_files() also preserve
            // keep.tmp.txt and keep.tmp.99999999.1 in both root and pages/, while removing recognized files.
            const fs::path extra_ecpk = rec_dir / "orphan.ecpk";
            const fs::path extra_exlg = rec_dir / "orphan.exlg";
            const fs::path extra_kvpg = rec_dir / "pages" / "0123456789abcdef-16.kvpg";
            {
                std::ofstream(extra_ecpk, std::ios::binary) << "ecpk";
                std::ofstream(extra_exlg, std::ios::binary) << "exlg";
                std::ofstream(extra_kvpg, std::ios::binary) << "kvpg";
                std::ofstream(stale_ecpk_tmp, std::ios::binary) << "stale-ecpk-2";
                std::ofstream(stale_exlg_tmp, std::ios::binary) << "stale-exlg-2";
                std::ofstream(stale_kvpg_tmp, std::ios::binary) << "stale-kvpg-2";
            }
            {
                DiskPrefixCache dc_unloaded;
                DiskPrefixCacheContext any_ctx{};
                any_ctx.check_dflash_bytes = false;
                err.clear();
                EXTENSA_ASSERT_MSG(dc_unloaded.open(opts, any_ctx, err, abundant_space), err.c_str());
                EXTENSA_ASSERT_MSG(dc_unloaded.clear(&err), err.c_str());
                dc_unloaded.close();
            }
            EXTENSA_ASSERT(!fs::exists(extra_ecpk) && !fs::exists(extra_exlg) && !fs::exists(extra_kvpg));
            EXTENSA_ASSERT(!fs::exists(stale_ecpk_tmp) && !fs::exists(stale_exlg_tmp) && !fs::exists(stale_kvpg_tmp));
            EXTENSA_ASSERT(fs::exists(keep_root) && fs::exists(keep_page));
            EXTENSA_ASSERT(fs::exists(keep_root_tmp_txt) && fs::exists(keep_root_tmp_num));
            EXTENSA_ASSERT(fs::exists(keep_page_tmp_txt) && fs::exists(keep_page_tmp_num));

            {
                std::ofstream(extra_ecpk, std::ios::binary) << "ecpk";
                std::ofstream(extra_exlg, std::ios::binary) << "exlg";
                std::ofstream(extra_kvpg, std::ios::binary) << "kvpg";
            }
            uint64_t pages_removed = 0u;
            err.clear();
            EXTENSA_ASSERT_MSG(DiskPrefixCache::clear_directory_recognized_files(rec_dir.string(), err, &pages_removed),
                               err.c_str());
            EXTENSA_ASSERT(pages_removed == 1u);
            EXTENSA_ASSERT(!fs::exists(extra_ecpk) && !fs::exists(extra_exlg) && !fs::exists(extra_kvpg));
            EXTENSA_ASSERT(fs::exists(keep_root) && fs::exists(keep_page));
            EXTENSA_ASSERT(fs::exists(keep_root_tmp_txt) && fs::exists(keep_root_tmp_num));
            EXTENSA_ASSERT(fs::exists(keep_page_tmp_txt) && fs::exists(keep_page_tmp_num));
#ifndef _WIN32
            fs::remove(live_ecpk_tmp);
            fs::remove(sym_ecpk_tmp);
#endif
        }

        // Case F (cross-platform): Failed DiskPrefixCache::clear(&err) MUST return false with non-empty err AND still
        // reset all in-memory index/refcount/byte counters to 0, and a subsequent retry via clear(&err) MUST succeed!
        {
            const fs::path fail_xplat = root / "cache-clear-fail-xplat";
            DiskPrefixCacheOptions xopts = opts;
            xopts.dir = fail_xplat.string();
            DiskPrefixCache dc_xfail;
            err.clear();
            EXTENSA_ASSERT_MSG(dc_xfail.open(xopts, ctx, err, abundant_space), err.c_str());

            bool saved_x = false;
            EXTENSA_ASSERT_MSG(dc_xfail.save(*cp_base, err, &saved_x) && saved_x, err.c_str());
            dc_xfail.track_prompt(tok_base);
            EXTENSA_ASSERT(dc_xfail.matching_checkpoint_count() == 1u && dc_xfail.unique_page_count() == 2u &&
                           dc_xfail.total_disk_bytes() > 0u);

            const fs::path saved_xpages = root / "cache-clear-fail-xplat-pages-bak";
            fs::rename(fail_xplat / "pages", saved_xpages);
            {
                std::ofstream(fail_xplat / "pages", std::ios::binary) << "not-a-directory";
            }
            err.clear();
            EXTENSA_ASSERT(!dc_xfail.clear(&err));
            EXTENSA_ASSERT(!err.empty());
            EXTENSA_ASSERT(dc_xfail.enabled());
            EXTENSA_ASSERT(dc_xfail.matching_checkpoint_count() == 0u && dc_xfail.total_file_count() == 0u);
            EXTENSA_ASSERT(dc_xfail.unique_page_count() == 0u);
            EXTENSA_ASSERT(dc_xfail.manifest_disk_bytes() == 0u && dc_xfail.page_disk_bytes() == 0u &&
                           dc_xfail.total_disk_bytes() == 0u);
            EXTENSA_ASSERT(dc_xfail.committed_prompt().empty() && dc_xfail.pending_prompt().empty());

            fs::remove(fail_xplat / "pages");
            fs::rename(saved_xpages, fail_xplat / "pages");
            const uint64_t gc_before = dc_xfail.pages_gc_deleted_count();
            err.clear();
            EXTENSA_ASSERT_MSG(dc_xfail.clear(&err), err.c_str());
            EXTENSA_ASSERT(dc_xfail.pages_gc_deleted_count() == gc_before + 2u);
            dc_xfail.close();
        }

#ifndef _WIN32
        // Case E: Symlinked pages/ directory is rejected by open(), clear(), and clear_directory_recognized_files()
        // without traversing or deleting any file inside the symlink target!
        {
            const fs::path outside_dir = root / "outside-victim-dir";
            const fs::path sym_cache = root / "cache-symlink-pages";
            fs::create_directories(outside_dir);
            fs::create_directories(sym_cache);
            const fs::path victim_kvpg = outside_dir / "0123456789abcdef-16.kvpg";
            const fs::path victim_txt = outside_dir / "victim.txt";
            const fs::path root_ecpk = sym_cache / "sample.ecpk";
            {
                std::ofstream(victim_kvpg, std::ios::binary) << "victim-page";
                std::ofstream(victim_txt, std::ios::binary) << "victim-note";
                std::ofstream(root_ecpk, std::ios::binary) << "sample-ecpk";
            }
            fs::create_directory_symlink(outside_dir, sym_cache / "pages");

            DiskPrefixCacheOptions sym_opts = opts;
            sym_opts.dir = sym_cache.string();
            DiskPrefixCache dc_sym;
            err.clear();
            EXTENSA_ASSERT(!dc_sym.open(sym_opts, ctx, err, abundant_space));
            EXTENSA_ASSERT(!err.empty());
            EXTENSA_ASSERT(fs::exists(victim_kvpg) && fs::exists(victim_txt) && fs::exists(root_ecpk));

            err.clear();
            EXTENSA_ASSERT(!DiskPrefixCache::clear_directory_recognized_files(sym_cache.string(), err));
            EXTENSA_ASSERT(!err.empty());
            EXTENSA_ASSERT(fs::exists(victim_kvpg) && fs::exists(victim_txt) && fs::exists(root_ecpk));

            // Also verify swapping pages/ to a symlink after open() fails closed on clear().
            const fs::path live_sym_cache = root / "cache-live-symlink-pages";
            DiskPrefixCacheOptions live_opts = opts;
            live_opts.dir = live_sym_cache.string();
            DiskPrefixCache dc_live;
            err.clear();
            EXTENSA_ASSERT_MSG(dc_live.open(live_opts, ctx, err, abundant_space), err.c_str());
            fs::remove_all(live_sym_cache / "pages");
            fs::create_directory_symlink(outside_dir, live_sym_cache / "pages");
            err.clear();
            EXTENSA_ASSERT(!dc_live.clear(&err));
            EXTENSA_ASSERT(!err.empty());
            EXTENSA_ASSERT(fs::exists(victim_kvpg) && fs::exists(victim_txt));
            // Also verify symlinked cache root (even with trailing slash) is rejected by open() and
            // remove_stale_tmp_files_in_dir() without deleting anything inside the symlink target!
            const fs::path sym_root = root / "cache-symlink-root";
            const fs::path outside_tmp = outside_dir / "victim.ecpk.tmp.99999999.1";
            {
                std::ofstream(outside_tmp, std::ios::binary) << "victim-tmp";
            }
            fs::create_directory_symlink(outside_dir, sym_root);
            {
                DiskPrefixCacheOptions sym_root_opts = opts;
                sym_root_opts.dir = sym_root.string() + "/";
                DiskPrefixCache dc_sym_root;
                err.clear();
                EXTENSA_ASSERT(!dc_sym_root.open(sym_root_opts, ctx, err, abundant_space));
                EXTENSA_ASSERT(!err.empty());
                EXTENSA_ASSERT(fs::exists(outside_tmp) && fs::exists(victim_kvpg) && fs::exists(victim_txt));

                static constexpr std::string_view kRootSfx[] = {".ecpk", ".exlg"};
                os_compat::remove_stale_tmp_files_in_dir(sym_root.string(), kRootSfx);
                os_compat::remove_stale_tmp_files_in_dir(sym_root.string() + "/", kRootSfx);
                EXTENSA_ASSERT(fs::exists(outside_tmp));
            }

            // Case F: Failed DiskPrefixCache::clear(&err) MUST return false with non-empty err AND still reset
            // all in-memory index/refcount/byte counters to 0 (preventing stale bookkeeping on partial clear),
            // and a subsequent retry via clear(&err) MUST succeed once the obstacle is resolved!
            {
                const fs::path fail_cache = root / "cache-clear-fail-retry";
                DiskPrefixCacheOptions fail_opts = opts;
                fail_opts.dir = fail_cache.string();
                DiskPrefixCache dc_fail;
                err.clear();
                EXTENSA_ASSERT_MSG(dc_fail.open(fail_opts, ctx, err, abundant_space), err.c_str());

                bool saved_fail = false;
                EXTENSA_ASSERT_MSG(dc_fail.save(*cp_base, err, &saved_fail) && saved_fail, err.c_str());
                dc_fail.track_prompt(tok_base);
                std::vector<int32_t> pend_toks = tok_base;
                pend_toks.push_back(77777);
                dc_fail.track_pending_prompt(pend_toks);
                EXTENSA_ASSERT(dc_fail.matching_checkpoint_count() == 1u);
                EXTENSA_ASSERT(dc_fail.total_file_count() == 1u);
                EXTENSA_ASSERT(dc_fail.unique_page_count() == 2u);
                EXTENSA_ASSERT(dc_fail.manifest_disk_bytes() > 0u);
                EXTENSA_ASSERT(dc_fail.page_disk_bytes() > 0u);
                EXTENSA_ASSERT(dc_fail.total_disk_bytes() > 0u);
                EXTENSA_ASSERT(!dc_fail.committed_prompt().empty() && !dc_fail.pending_prompt().empty());

                // F1: Swap pages/ to a symlink -> clear(&err) fails closed on filesystem, resets all in-memory state.
                const fs::path saved_pages = root / "cache-clear-fail-retry-pages-bak";
                fs::rename(fail_cache / "pages", saved_pages);
                fs::create_directory_symlink(outside_dir, fail_cache / "pages");
                err.clear();
                EXTENSA_ASSERT(!dc_fail.clear(&err));
                EXTENSA_ASSERT(!err.empty());
                EXTENSA_ASSERT(dc_fail.enabled());
                EXTENSA_ASSERT(dc_fail.matching_checkpoint_count() == 0u);
                EXTENSA_ASSERT(dc_fail.total_file_count() == 0u);
                EXTENSA_ASSERT(dc_fail.unique_page_count() == 0u);
                EXTENSA_ASSERT(dc_fail.manifest_disk_bytes() == 0u);
                EXTENSA_ASSERT(dc_fail.page_disk_bytes() == 0u);
                EXTENSA_ASSERT(dc_fail.total_disk_bytes() == 0u);
                EXTENSA_ASSERT(dc_fail.committed_prompt().empty() && dc_fail.pending_prompt().empty());
                EXTENSA_ASSERT(fs::exists(victim_kvpg) && fs::exists(victim_txt));

                // Restore real pages/ and retry clear(&err) -> succeeds and removes remaining on-disk files.
                fs::remove(fail_cache / "pages");
                fs::rename(saved_pages, fail_cache / "pages");
                const uint64_t gc_before_retry = dc_fail.pages_gc_deleted_count();
                err.clear();
                EXTENSA_ASSERT_MSG(dc_fail.clear(&err), err.c_str());
                EXTENSA_ASSERT(dc_fail.pages_gc_deleted_count() == gc_before_retry + 2u);
                for (const auto& ent : fs::directory_iterator(fail_cache)) {
                    EXTENSA_ASSERT(ent.path().extension() != ".ecpk");
                }
                for (const auto& ent : fs::directory_iterator(fail_cache / "pages")) {
                    EXTENSA_ASSERT(ent.path().extension() != ".kvpg");
                }

                // F2: Partial deletion failure (non-root only): make pages/ read-only so root .ecpk is deleted
                // while pages/*.kvpg fails with EACCES -> clear() returns false, resets in-memory bookkeeping,
                // and retry after chmod 0700 removes the residual .kvpg files cleanly!
                if (::geteuid() != 0) {
                    saved_fail = false;
                    EXTENSA_ASSERT_MSG(dc_fail.save(*cp_base, err, &saved_fail) && saved_fail, err.c_str());
                    EXTENSA_ASSERT(dc_fail.matching_checkpoint_count() == 1u && dc_fail.unique_page_count() == 2u);
                    EXTENSA_ASSERT(::chmod((fail_cache / "pages").c_str(), 0500) == 0);
                    err.clear();
                    EXTENSA_ASSERT(!dc_fail.clear(&err));
                    EXTENSA_ASSERT(!err.empty());
                    EXTENSA_ASSERT(dc_fail.matching_checkpoint_count() == 0u);
                    EXTENSA_ASSERT(dc_fail.total_file_count() == 0u);
                    EXTENSA_ASSERT(dc_fail.unique_page_count() == 0u);
                    EXTENSA_ASSERT(dc_fail.manifest_disk_bytes() == 0u && dc_fail.page_disk_bytes() == 0u &&
                                   dc_fail.total_disk_bytes() == 0u);
                    // Root .ecpk was already removed during the partial clear while pages/*.kvpg remain.
                    size_t remaining_ecpk = 0u, remaining_kvpg = 0u;
                    for (const auto& ent : fs::directory_iterator(fail_cache)) {
                        if (ent.path().extension() == ".ecpk") ++remaining_ecpk;
                    }
                    for (const auto& ent : fs::directory_iterator(fail_cache / "pages")) {
                        if (ent.path().extension() == ".kvpg") ++remaining_kvpg;
                    }
                    EXTENSA_ASSERT(remaining_ecpk == 0u && remaining_kvpg == 2u);

                    EXTENSA_ASSERT(::chmod((fail_cache / "pages").c_str(), 0700) == 0);
                    const uint64_t gc_before_f2 = dc_fail.pages_gc_deleted_count();
                    err.clear();
                    EXTENSA_ASSERT_MSG(dc_fail.clear(&err), err.c_str());
                    EXTENSA_ASSERT(dc_fail.pages_gc_deleted_count() == gc_before_f2 + 2u);
                    remaining_kvpg = 0u;
                    for (const auto& ent : fs::directory_iterator(fail_cache / "pages")) {
                        if (ent.path().extension() == ".kvpg") ++remaining_kvpg;
                    }
                    EXTENSA_ASSERT(remaining_kvpg == 0u);
                }
                dc_fail.close();
            }
            dc_live.close();
        }
#endif

        // Case G: Shared os_compat::strip_trailing_path_separators unit test + POSIX sibling "cache" vs "cache\\"
        // regression (trailing backslash is a valid POSIX filename char and must never redirect to sibling "cache").
        {
            EXTENSA_ASSERT(os_compat::strip_trailing_path_separators("").empty());
            EXTENSA_ASSERT(os_compat::strip_trailing_path_separators("/") == "/");
            EXTENSA_ASSERT(os_compat::strip_trailing_path_separators("///") == "/");
            EXTENSA_ASSERT(os_compat::strip_trailing_path_separators("/tmp/cache") == "/tmp/cache");
            EXTENSA_ASSERT(os_compat::strip_trailing_path_separators("/tmp/cache/") == "/tmp/cache");
            EXTENSA_ASSERT(os_compat::strip_trailing_path_separators("/tmp/cache///") == "/tmp/cache");
            EXTENSA_ASSERT(os_compat::strip_trailing_path_separators("cache/") == "cache");
#ifndef _WIN32
            EXTENSA_ASSERT(os_compat::strip_trailing_path_separators("cache\\") == "cache\\");
            EXTENSA_ASSERT(os_compat::strip_trailing_path_separators("/tmp/cache\\") == "/tmp/cache\\");
            EXTENSA_ASSERT(os_compat::strip_trailing_path_separators("/tmp/cache\\\\") == "/tmp/cache\\\\");
            EXTENSA_ASSERT(os_compat::strip_trailing_path_separators("/tmp/cache\\/") == "/tmp/cache\\");
            EXTENSA_ASSERT(os_compat::strip_trailing_path_separators("/tmp/cache\\///") == "/tmp/cache\\");
            EXTENSA_ASSERT(os_compat::strip_trailing_path_separators("\\") == "\\");
            EXTENSA_ASSERT(os_compat::strip_trailing_path_separators("\\/") == "\\");

            // POSIX regression: sibling directories "cache" and "cache\\" with recognized files in BOTH.
            const fs::path bs_root = root / "backslash-sibling-regression";
            const fs::path sib_plain = bs_root / "cache";
            const fs::path sib_bs = bs_root / "cache\\";
            fs::create_directories(sib_plain / "pages");
            fs::create_directories(sib_bs / "pages");
            EXTENSA_ASSERT(!fs::equivalent(sib_plain, sib_bs));

            const fs::path plain_ecpk = sib_plain / "keep-sib.ecpk";
            const fs::path plain_exlg = sib_plain / "keep-sib.exlg";
            const fs::path plain_kvpg = sib_plain / "pages" / "0123456789abcdef-8192.kvpg";
            const fs::path plain_stale_ecpk = sib_plain / "stale-sib.ecpk.tmp.99999999.1";
            const fs::path plain_stale_kvpg = sib_plain / "pages" / "0123456789abcdef-8192.kvpg.tmp.99999999.1";
            {
                std::ofstream(plain_ecpk, std::ios::binary) << "plain-ecpk";
                std::ofstream(plain_exlg, std::ios::binary) << "plain-exlg";
                std::ofstream(plain_kvpg, std::ios::binary) << "plain-kvpg";
                std::ofstream(plain_stale_ecpk, std::ios::binary) << "plain-stale-ecpk";
                std::ofstream(plain_stale_kvpg, std::ios::binary) << "plain-stale-kvpg";
            }

            const auto assert_sibling_plain_untouched = [&]() {
                auto read_all = [](const fs::path& p) {
                    std::ifstream ifs(p, std::ios::binary);
                    return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
                };
                EXTENSA_ASSERT(fs::exists(plain_ecpk) && read_all(plain_ecpk) == "plain-ecpk");
                EXTENSA_ASSERT(fs::exists(plain_exlg) && read_all(plain_exlg) == "plain-exlg");
                EXTENSA_ASSERT(fs::exists(plain_kvpg) && read_all(plain_kvpg) == "plain-kvpg");
                EXTENSA_ASSERT(fs::exists(plain_stale_ecpk) && read_all(plain_stale_ecpk) == "plain-stale-ecpk");
                EXTENSA_ASSERT(fs::exists(plain_stale_kvpg) && read_all(plain_stale_kvpg) == "plain-stale-kvpg");
                EXTENSA_ASSERT(!fs::exists(sib_plain / ".extensa-cache.lock"));
            };

            const fs::path bs_stale_ecpk = sib_bs / "stale-bs.ecpk.tmp.99999999.1";
            const fs::path bs_stale_kvpg = sib_bs / "pages" / "0123456789abcdef-8192.kvpg.tmp.99999999.1";
            const fs::path bs_sidecar = sib_bs / "sidecar-bs.exlg";
            const fs::path bs_keep = sib_bs / "keep-unrelated.txt";
            {
                std::ofstream(bs_stale_ecpk, std::ios::binary) << "bs-stale-ecpk";
                std::ofstream(bs_stale_kvpg, std::ios::binary) << "bs-stale-kvpg";
                std::ofstream(bs_sidecar, std::ios::binary) << "bs-sidecar";
                std::ofstream(bs_keep, std::ios::binary) << "bs-keep";
            }

            // (1) DiskPrefixCache::open() + save() + clear() on "cache\\" locks/cleans/clears ONLY "cache\\".
            DiskPrefixCacheOptions bs_opts = opts;
            bs_opts.dir = sib_bs.string();
            DiskPrefixCache dc_bs;
            err.clear();
            EXTENSA_ASSERT_MSG(dc_bs.open(bs_opts, ctx, err, abundant_space), err.c_str());
            EXTENSA_ASSERT(fs::exists(sib_bs / ".extensa-cache.lock"));
            EXTENSA_ASSERT(!fs::exists(bs_stale_ecpk));
            EXTENSA_ASSERT(!fs::exists(bs_stale_kvpg));
            assert_sibling_plain_untouched();

            // Second concurrent open() on "cache\\" fails as locked on "cache\\", still never touching "cache".
            {
                DiskPrefixCache dc_bs_dup;
                std::string dup_err;
                EXTENSA_ASSERT(!dc_bs_dup.open(bs_opts, ctx, dup_err, abundant_space));
                EXTENSA_ASSERT(!dup_err.empty());
                assert_sibling_plain_untouched();
            }

            bool saved_bs = false;
            EXTENSA_ASSERT_MSG(dc_bs.save(*cp_base, err, &saved_bs) && saved_bs, err.c_str());
            EXTENSA_ASSERT(dc_bs.matching_checkpoint_count() == 1u && dc_bs.unique_page_count() == 2u);
            err.clear();
            EXTENSA_ASSERT_MSG(dc_bs.clear(&err), err.c_str());
            EXTENSA_ASSERT(!fs::exists(bs_sidecar) && fs::exists(bs_keep));
            for (const auto& ent : fs::directory_iterator(sib_bs)) {
                const auto ext = ent.path().extension();
                EXTENSA_ASSERT(ext != ".ecpk" && ext != ".exlg");
            }
            for (const auto& ent : fs::directory_iterator(sib_bs / "pages")) {
                EXTENSA_ASSERT(ent.path().extension() != ".kvpg");
            }
            assert_sibling_plain_untouched();
            dc_bs.close();

            // (2) Direct clear_directory_recognized_files() and remove_stale_tmp_files_in_dir() on "cache\\"
            //     and "cache\\/" clean ONLY "cache\\", leaving sibling "cache" 100% untouched.
            for (const std::string& target_dir : {sib_bs.string(), sib_bs.string() + "/"}) {
                const fs::path bs_ecpk = sib_bs / "direct-bs.ecpk";
                const fs::path bs_exlg = sib_bs / "direct-bs.exlg";
                const fs::path bs_kvpg = sib_bs / "pages" / "fedcba9876543210-16.kvpg";
                const fs::path bs_tmp = sib_bs / "direct-stale.ecpk.tmp.99999999.1";
                {
                    std::ofstream(bs_ecpk, std::ios::binary) << "direct-ecpk";
                    std::ofstream(bs_exlg, std::ios::binary) << "direct-exlg";
                    std::ofstream(bs_kvpg, std::ios::binary) << "direct-kvpg";
                    std::ofstream(bs_tmp, std::ios::binary) << "direct-tmp";
                }
                static constexpr std::string_view kRootSfx[] = {".ecpk", ".exlg"};
                os_compat::remove_stale_tmp_files_in_dir(target_dir, kRootSfx);
                EXTENSA_ASSERT(!fs::exists(bs_tmp));
                assert_sibling_plain_untouched();

                uint64_t pages_removed_bs = 0u;
                err.clear();
                EXTENSA_ASSERT_MSG(DiskPrefixCache::clear_directory_recognized_files(target_dir, err, &pages_removed_bs),
                                   err.c_str());
                EXTENSA_ASSERT(pages_removed_bs == 1u);
                EXTENSA_ASSERT(!fs::exists(bs_ecpk) && !fs::exists(bs_exlg) && !fs::exists(bs_kvpg));
                EXTENSA_ASSERT(fs::exists(bs_keep));
                assert_sibling_plain_untouched();
            }

            // (3) Symlinked "cache\\" next to real sibling "cache" must be rejected as a symlink (never redirected).
            {
                const fs::path sym_bs_parent = bs_root / "sym-case";
                const fs::path real_plain = sym_bs_parent / "cache";
                const fs::path sym_bs_dir = sym_bs_parent / "cache\\";
                const fs::path outside_target = bs_root / "outside-bs-target";
                fs::create_directories(real_plain / "pages");
                fs::create_directories(outside_target / "pages");
                const fs::path outside_ecpk = outside_target / "victim.ecpk";
                const fs::path outside_kvpg = outside_target / "pages" / "0123456789abcdef-16.kvpg";
                const fs::path plain_file = real_plain / "real.ecpk";
                {
                    std::ofstream(outside_ecpk, std::ios::binary) << "victim-ecpk";
                    std::ofstream(outside_kvpg, std::ios::binary) << "victim-kvpg";
                    std::ofstream(plain_file, std::ios::binary) << "real-ecpk";
                }
                fs::create_directory_symlink(outside_target, sym_bs_dir);

                DiskPrefixCacheOptions sym_bs_opts = opts;
                sym_bs_opts.dir = sym_bs_dir.string();
                DiskPrefixCache dc_sym_bs;
                err.clear();
                EXTENSA_ASSERT(!dc_sym_bs.open(sym_bs_opts, ctx, err, abundant_space));
                EXTENSA_ASSERT(!err.empty());
                err.clear();
                EXTENSA_ASSERT(!DiskPrefixCache::clear_directory_recognized_files(sym_bs_dir.string(), err));
                EXTENSA_ASSERT(!err.empty());
                EXTENSA_ASSERT(fs::exists(outside_ecpk) && fs::exists(outside_kvpg) && fs::exists(plain_file));
            }
#else
            EXTENSA_ASSERT(os_compat::strip_trailing_path_separators("\\") == "\\");
            EXTENSA_ASSERT(os_compat::strip_trailing_path_separators("\\\\") == "\\\\");
            EXTENSA_ASSERT(os_compat::strip_trailing_path_separators("C:\\") == "C:\\");
            EXTENSA_ASSERT(os_compat::strip_trailing_path_separators("C:/") == "C:/");
            EXTENSA_ASSERT(os_compat::strip_trailing_path_separators("C:\\\\") == "C:\\");
            EXTENSA_ASSERT(os_compat::strip_trailing_path_separators("C:///") == "C:/");
            EXTENSA_ASSERT(os_compat::strip_trailing_path_separators("C:\\/") == "C:\\");
            EXTENSA_ASSERT(os_compat::strip_trailing_path_separators("C:\\cache\\") == "C:\\cache");
            EXTENSA_ASSERT(os_compat::strip_trailing_path_separators("C:\\cache\\\\") == "C:\\cache");
            EXTENSA_ASSERT(os_compat::strip_trailing_path_separators("C:/cache//") == "C:/cache");
            EXTENSA_ASSERT(os_compat::strip_trailing_path_separators("C:\\cache\\/") == "C:\\cache");
            EXTENSA_ASSERT(os_compat::strip_trailing_path_separators("cache\\") == "cache");
            EXTENSA_ASSERT(os_compat::strip_trailing_path_separators("\\\\server\\share\\dir\\") ==
                           "\\\\server\\share\\dir");
            EXTENSA_ASSERT(os_compat::strip_trailing_path_separators("\\\\?\\C:\\") == "\\\\?\\C:\\");
            EXTENSA_ASSERT(os_compat::strip_trailing_path_separators("\\\\?\\C:\\\\") == "\\\\?\\C:\\");
            EXTENSA_ASSERT(os_compat::strip_trailing_path_separators("\\\\?\\C:\\cache\\") == "\\\\?\\C:\\cache");
#endif
        }
    }

    std::printf("[PASS] disk_prefix_cache (v3 dedup, lazy write-back, leaf flush, orphan GC, v1/v2 auto-purge, corrupt .kvpg recovery, safe clear & symlink guard OK)\n");
}


#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_adaptive_pin_budget_and_elastic_eviction_cpu() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    using KV = kernels::QsaKvView;

    // 1. Adaptive WDDM pin budget: monotonic sizing, zero oscillation at mid-prefill, and safe floor/ceiling clamping.
    {
        constexpr uint64_t kPageBytes = KV::kI8Fp8PageBytes;
        const uint64_t kWddmCeiling = (32ull << 30) / 2ull - (512ull << 20);
        const uint64_t kCurPin = 14500ull << 20;
        const uint64_t kPinFloor = 5ull << 30;
        const uint64_t kAvail = 11ull << 30;

        const auto b150 = compute_adaptive_pin_budget(
            150000u, 1024u, kPageBytes, 78u, 0u, kCurPin, kCurPin, kPinFloor, kWddmCeiling, kAvail);
        const auto b200 = compute_adaptive_pin_budget(
            200000u, 1024u, kPageBytes, 78u, 0u, kCurPin, kCurPin, kPinFloor, kWddmCeiling, kAvail);
        const auto b400 = compute_adaptive_pin_budget(
            400000u, 1024u, kPageBytes, 78u, 0u, kCurPin, kCurPin, kPinFloor, kWddmCeiling, kAvail);
        EXTENSA_ASSERT(b150.max_host_kv_pages < b200.max_host_kv_pages);
        EXTENSA_ASSERT(b200.max_host_kv_pages < b400.max_host_kv_pages);
        EXTENSA_ASSERT(b150.target_expert_pin_bytes > b200.target_expert_pin_bytes);
        EXTENSA_ASSERT(b200.target_expert_pin_bytes > b400.target_expert_pin_bytes);
        EXTENSA_ASSERT(b400.target_expert_pin_bytes >= kPinFloor);
        EXTENSA_ASSERT(b400.max_host_kv_pages == 313u);

        // Regression: mid-prefill with 300 resident host pages must NOT double-count lock quota or oscillate!
        const auto b400_mid = compute_adaptive_pin_budget(
            400000u, 1024u, kPageBytes, 78u, 300u, b400.target_expert_pin_bytes, kCurPin, kPinFloor,
            kWddmCeiling, kAvail - 300ull * kPageBytes);
        EXTENSA_ASSERT(b400_mid.max_host_kv_pages == b400.max_host_kv_pages);
        EXTENSA_ASSERT(b400_mid.target_expert_pin_bytes == b400.target_expert_pin_bytes);

        // Tight physical RAM caps host pages and preserves already-pinned pages on mid-prefill calls.
        const auto bTight = compute_adaptive_pin_budget(
            400000u, 1024u, kPageBytes, 78u, 0u, kCurPin, kCurPin, kPinFloor, kWddmCeiling, 4ull << 30);
        EXTENSA_ASSERT(bTight.max_host_kv_pages < 120u);
        const auto bTightMid = compute_adaptive_pin_budget(
            400000u, 1024u, kPageBytes, 78u, bTight.max_host_kv_pages, bTight.target_expert_pin_bytes,
            kCurPin, kPinFloor, kWddmCeiling, 4ull << 30);
        EXTENSA_ASSERT(bTightMid.max_host_kv_pages >= bTight.max_host_kv_pages);

        // Regression: floor > ceiling_target (e.g. partial pin < 5 GiB) and tiny WDDM ceilings must never UB/clamp-invert.
        const auto bSmallPin = compute_adaptive_pin_budget(
            400000u, 1024u, kPageBytes, 78u, 0u, 2ull << 30, 2ull << 30, kPinFloor, kWddmCeiling, kAvail);
        EXTENSA_ASSERT(bSmallPin.target_expert_pin_bytes <= (2ull << 30));
        const auto bTinyCeil = compute_adaptive_pin_budget(
            400000u, 1024u, kPageBytes, 78u, 0u, 2ull << 30, 2ull << 30, kPinFloor, 512ull << 20, kAvail);
        EXTENSA_ASSERT(bTinyCeil.target_expert_pin_bytes <= (512ull << 20));
        EXTENSA_ASSERT(bTinyCeil.max_host_kv_pages == 0u);
    }

    // 2. Regression: acquiring shared ancestor pages before reserve() eviction prevents use-after-free
    //    when an unprotected ancestor is evicted to make room for an oversized descendant.
    {
        RadixPrefixCache rc;
        constexpr uint64_t kPgBytes = 4096ull;
        auto anc = std::make_unique<PrefixCheckpoint>();
        anc->tokens = {1, 2, 3, 4};
        anc->pos = 2048;
        anc->kv_pages = 2u;
        anc->state_bytes.assign(64u, 0x11);
        for (uint32_t i = 0; i < 2u; ++i) {
            anc->kv_page_data.push_back(std::make_shared<std::vector<uint8_t>>(kPgBytes, static_cast<uint8_t>(0xA0 + i)));
        }
        PrefixCheckpoint* anc_ptr = rc.insert(std::move(anc));
        EXTENSA_ASSERT(anc_ptr != nullptr);

        // Descendant shares 2 ancestor pages and needs 2 new pages; cap only fits the descendant (evicts ancestor).
        auto desc = std::make_unique<PrefixCheckpoint>();
        desc->tokens = {1, 2, 3, 4, 5, 6};
        desc->pos = 4096;
        desc->kv_pages = 4u;
        desc->kv_page_data.resize(4u);
        for (uint32_t i = 0; i < 2u; ++i) desc->kv_page_data[i] = anc_ptr->kv_page_data[i];
        const uint64_t new_bytes = 64u + 2ull * kPgBytes;
        const uint64_t cap = desc->metadata_bytes() + 4ull * kPgBytes + 128u;
        EXTENSA_ASSERT(rc.reserve(*desc, new_bytes, RadixPrefixCache::Role::Prompt, 8u, cap));
        desc->state_bytes.assign(64u, 0x22);
        for (uint32_t i = 2; i < 4u; ++i) {
            desc->kv_page_data[i] = std::make_shared<std::vector<uint8_t>>(kPgBytes, static_cast<uint8_t>(0xB0 + i));
        }
        PrefixCheckpoint* stored = rc.insert(std::move(desc));
        EXTENSA_ASSERT(stored != nullptr && stored->kv_page_data.size() == 4u);
        EXTENSA_ASSERT((*stored->kv_page_data[0])[0] == 0xA0u);
        EXTENSA_ASSERT((*stored->kv_page_data[1])[0] == 0xA1u);
        EXTENSA_ASSERT((*stored->kv_page_data[2])[0] == 0xB2u);
        EXTENSA_ASSERT((*stored->kv_page_data[3])[0] == 0xB3u);
    }

    std::printf("[PASS] adaptive_pin_budget_and_elastic_eviction_cpu\n");
}
#endif

void test_auto_config() {
    using namespace extensa;
    namespace fs = std::filesystem;

    // 1. Hardware-aware KV mode auto-selection
    {
        const uint64_t vram_8g = 8ull << 30;
        const uint64_t vram_10g = 10ull << 30;
        const uint64_t vram_16g = 16ull << 30;
        const uint64_t vram_24g = 24ull << 30;

        // Default 16K context on 8 GB card stays INT8 (backwards compatible)
        const auto s_8g_16k = auto_select_kv_mode(false, false, vram_8g, 16384u);
        EXTENSA_ASSERT(!s_8g_16k.q4_kv && !s_8g_16k.auto_selected);

        // >= 32K context on <= 10 GB card auto-selects INT4
        const auto s_8g_32k = auto_select_kv_mode(false, false, vram_8g, 32768u);
        EXTENSA_ASSERT(s_8g_32k.q4_kv && s_8g_32k.auto_selected);

        const auto s_8g_128k = auto_select_kv_mode(false, false, vram_8g, 131072u);
        EXTENSA_ASSERT(s_8g_128k.q4_kv && s_8g_128k.auto_selected);

        const auto s_10g_32k = auto_select_kv_mode(false, false, vram_10g, 32768u);
        EXTENSA_ASSERT(s_10g_32k.q4_kv && s_10g_32k.auto_selected);

        // > 10 GB cards stay INT8 even at 128K
        const auto s_16g_128k = auto_select_kv_mode(false, false, vram_16g, 131072u);
        EXTENSA_ASSERT(!s_16g_128k.q4_kv && !s_16g_128k.auto_selected);

        const auto s_24g_128k = auto_select_kv_mode(false, false, vram_24g, 131072u);
        EXTENSA_ASSERT(!s_24g_128k.q4_kv && !s_24g_128k.auto_selected);

        // Unknown/zero VRAM never triggers auto INT4
        const auto s_zero = auto_select_kv_mode(false, false, 0ull, 131072u);
        EXTENSA_ASSERT(!s_zero.q4_kv && !s_zero.auto_selected);

        // Explicit user flags always win
        const auto s_exp_int8 = auto_select_kv_mode(true, false, vram_8g, 131072u);
        EXTENSA_ASSERT(!s_exp_int8.q4_kv && !s_exp_int8.auto_selected);

        const auto s_exp_int4 = auto_select_kv_mode(true, true, vram_24g, 4096u);
        EXTENSA_ASSERT(s_exp_int4.q4_kv && !s_exp_int4.auto_selected);
    }

    // 2. Serve-mode persistent NVMe prefix cache auto-selection
    {
        const uint64_t free_64g = 64ull << 30;
        const uint64_t free_16g = 16ull << 30;
        const uint64_t free_15g = (16ull << 30) - 1ull;

        const auto d_serve_64g = auto_select_prefix_cache_disk_mib(false, 0ull, true, free_64g);
        EXTENSA_ASSERT(d_serve_64g.disk_budget_mib == 2048ull && d_serve_64g.auto_selected);

        const auto d_serve_16g = auto_select_prefix_cache_disk_mib(false, 0ull, true, free_16g);
        EXTENSA_ASSERT(d_serve_16g.disk_budget_mib == 2048ull && d_serve_16g.auto_selected);

        const auto d_serve_low = auto_select_prefix_cache_disk_mib(false, 0ull, true, free_15g);
        EXTENSA_ASSERT(d_serve_low.disk_budget_mib == 0ull && !d_serve_low.auto_selected);

        // Explicit 0 disables auto-enable; explicit custom budget is preserved
        const auto d_exp_off = auto_select_prefix_cache_disk_mib(true, 0ull, true, free_64g);
        EXTENSA_ASSERT(d_exp_off.disk_budget_mib == 0ull && !d_exp_off.auto_selected);

        const auto d_exp_4g = auto_select_prefix_cache_disk_mib(true, 4096ull, true, free_15g);
        EXTENSA_ASSERT(d_exp_4g.disk_budget_mib == 4096ull && !d_exp_4g.auto_selected);

        // Non-serve commands (generate, etc.) stay off unless explicitly enabled
        const auto d_gen = auto_select_prefix_cache_disk_mib(false, 0ull, false, free_64g);
        EXTENSA_ASSERT(d_gen.disk_budget_mib == 0ull && !d_gen.auto_selected);
    }

    // 3. Cross-platform free-space probe (existing path + non-existent nested cache subdir)
    {
        uint64_t avail = 0;
        EXTENSA_ASSERT(!query_free_disk_bytes_for_path("", avail));
        const TempDir temp("extensa-disk-space-test");
        const auto& tmp = temp.path();
        EXTENSA_ASSERT(query_free_disk_bytes_for_path(tmp.string(), avail) && avail > 0);
        const fs::path nested = tmp / "extensa-nonexistent-cache-probe-xyz" / "prefix-cache";
        uint64_t avail_nested = 0;
        EXTENSA_ASSERT(query_free_disk_bytes_for_path(nested.string(), avail_nested) && avail_nested > 0);
    }

    std::printf("[PASS] auto_config (KV mode <=10GiB/>=32K auto-int4, serve >=16GiB auto-disk-cache, explicit overrides)\n");

    // Phase 13A: Native 1M Elastic Memory, Zero Small-Job VRAM Tax, Full Reclamation, NVMe Cold-KV Spill & Streaming Disk Cache
    {
        using namespace extensa;
        namespace fs = std::filesystem;
        std::string err;

        // 1. Direct-to-disk streaming DiskPrefixCache (>1.5 GiB bypass, 0 RAM doubling, bit-identical .ecpk, corruption guard)
        {
            const TempDir temp("extensa-p13a-stream-cache");
            const auto& cache_dir = temp.path();

            constexpr uint64_t kPageBytes = 16384ull;
            constexpr uint32_t kNumPages = 12u;
            constexpr uint32_t kTokens = 2048u;
            constexpr uint64_t kStateBytes = 1024ull;

            DiskPrefixCacheContext ctx;
            ctx.model_fingerprint = 0x13A013A013A013A0ull;
            ctx.kv_mode = 0x101u;
            ctx.state_bytes = kStateBytes;
            ctx.kv_page_bytes = kPageBytes;
            ctx.dflash_ring_bytes = 0ull;
            ctx.check_dflash_bytes = true;

            DiskPrefixCacheOptions opts;
            opts.dir = cache_dir.string();
            opts.disk_budget_bytes = 64ull << 20;
            opts.min_free_disk_bytes = 4ull << 30;
            opts.min_persist_tokens = 2048u;

            uint64_t mock_free = 16ull << 30;
            auto free_fn = [&](const std::string&, uint64_t& out) {
                out = mock_free;
                return true;
            };

            DiskPrefixCache dpc;
            EXTENSA_ASSERT_MSG(dpc.open(opts, ctx, err, free_fn), err.c_str());

            std::vector<int32_t> tokens(kTokens);
            for (uint32_t i = 0; i < kTokens; ++i) tokens[i] = static_cast<int32_t>(100u + (i * 17u) % 50000u);
            std::vector<uint8_t> state(kStateBytes);
            for (size_t i = 0; i < state.size(); ++i) state[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
            std::vector<uint8_t> dflash_empty;
            std::vector<std::vector<uint8_t>> expected_pages(kNumPages, std::vector<uint8_t>(kPageBytes));
            for (uint32_t p = 0; p < kNumPages; ++p) {
                for (uint64_t j = 0; j < kPageBytes; ++j) {
                    expected_pages[p][static_cast<size_t>(j)] = static_cast<uint8_t>((p * 53u + j * 13u + 7u) & 0xFFu);
                }
            }

            // Free-disk < 4 GiB guard skips streaming save cleanly
            mock_free = 2ull << 30;
            DiskCheckpointMeta meta;
            meta.tokens = &tokens;
            meta.pos = static_cast<int32_t>(kTokens);
            meta.prev_tok1 = tokens[kTokens - 1u];
            meta.prev_tok2 = tokens[kTokens - 2u];
            meta.state_bytes = &state;
            meta.dflash_ring_bytes = &dflash_empty;
            meta.kv_pages = kNumPages;
            meta.kv_page_bytes = kPageBytes;
            bool saved = false;
            EXTENSA_ASSERT_MSG(dpc.save_streaming(
                meta,
                [&](uint32_t p, uint8_t* dst, uint64_t n, std::string&) {
                    std::memcpy(dst, expected_pages[p].data(), static_cast<size_t>(n));
                    return true;
                },
                err, &saved), err.c_str());
            EXTENSA_ASSERT(!saved && dpc.skipped_low_space_count() == 1u);

            // With ample disk space, streaming save succeeds
            mock_free = 16ull << 30;
            EXTENSA_ASSERT_MSG(dpc.save_streaming(
                meta,
                [&](uint32_t p, uint8_t* dst, uint64_t n, std::string&) {
                    std::memcpy(dst, expected_pages[p].data(), static_cast<size_t>(n));
                    return true;
                },
                err, &saved), err.c_str());
            EXTENSA_ASSERT(saved && dpc.saves_count() == 1u && dpc.matching_checkpoint_count() == 1u);
            EXTENSA_ASSERT(dpc.pages_written_count() == 2u && dpc.unique_page_count() == 2u);  // 2048 toks -> 2 external .kvpg + 10 inline!

            // Streaming v3 dedup extension: 4096 tokens + 128 trailing (5 pages: 2 shared + 2 new external .kvpg + 1 inline)
            // MUST write ONLY 2 new .kvpg files (reusing the 2 already on disk!) and stream-restore 100% bit-exact!
            {
                std::vector<int32_t> ext_tokens = tokens;
                for (uint32_t i = 0; i < 2048u + 128u; ++i) ext_tokens.push_back(static_cast<int32_t>(70000u + i));
                std::vector<std::vector<uint8_t>> ext_pages(5u, std::vector<uint8_t>(kPageBytes));
                ext_pages[0] = expected_pages[0];
                ext_pages[1] = expected_pages[1];
                for (uint32_t p = 2u; p < 5u; ++p) {
                    for (uint64_t j = 0; j < kPageBytes; ++j) {
                        ext_pages[p][static_cast<size_t>(j)] = static_cast<uint8_t>((0xA0u + p * 31u + j * 11u) & 0xFFu);
                    }
                }
                DiskCheckpointMeta ext_meta = meta;
                ext_meta.tokens = &ext_tokens;
                ext_meta.pos = static_cast<int32_t>(ext_tokens.size());
                ext_meta.prev_tok1 = ext_tokens.back();
                ext_meta.prev_tok2 = ext_tokens[ext_tokens.size() - 2u];
                ext_meta.kv_pages = 5u;
                bool ext_saved = false;
                EXTENSA_ASSERT_MSG(dpc.save_streaming(
                    ext_meta,
                    [&](uint32_t p, uint8_t* dst, uint64_t n, std::string&) {
                        std::memcpy(dst, ext_pages[p].data(), static_cast<size_t>(n));
                        return true;
                    },
                    err, &ext_saved), err.c_str());
                EXTENSA_ASSERT(ext_saved && dpc.pages_written_count() == 4u && dpc.unique_page_count() == 4u);

                std::vector<int32_t> q_ext = ext_tokens;
                q_ext.push_back(12345);
                DiskCheckpointHeaderInfo ext_info{};
                uint32_t ext_recv = 0u;
                EXTENSA_ASSERT_MSG(dpc.load_longest_prefix_streaming(
                    q_ext, false,
                    [&](const DiskCheckpointHeaderInfo& hi, std::string&) {
                        EXTENSA_ASSERT(hi.tokens == ext_tokens && hi.kv_pages == 5u);
                        return true;
                    },
                    [&](uint32_t p, const uint8_t* src, uint64_t n, std::string&) {
                        EXTENSA_ASSERT(p == ext_recv && n == kPageBytes);
                        EXTENSA_ASSERT(std::memcmp(src, ext_pages[p].data(), static_cast<size_t>(n)) == 0);
                        ++ext_recv;
                        return true;
                    },
                    ext_info, err), err.c_str());
                EXTENSA_ASSERT(ext_recv == 5u);

                // Delete one unique .kvpg of ext_tokens -> streaming load gracefully cleans up broken ext & falls back to 2048-tok!
                char pg3_name[96];
                std::snprintf(pg3_name, sizeof(pg3_name), "%016llx-%llu.kvpg",
                              static_cast<unsigned long long>(hash_kv_page(ext_pages[3].data(), kPageBytes)),
                              static_cast<unsigned long long>(kPageBytes));
                const fs::path ext_pg3_path = cache_dir / "pages" / pg3_name;
                EXTENSA_ASSERT(fs::exists(ext_pg3_path));
                fs::remove(ext_pg3_path);
                DiskCheckpointHeaderInfo fb_info{};
                uint32_t fb_recv = 0u;
                EXTENSA_ASSERT_MSG(dpc.load_longest_prefix_streaming(
                    q_ext, false,
                    [](const DiskCheckpointHeaderInfo&, std::string&) { return true; },
                    [&](uint32_t, const uint8_t*, uint64_t, std::string&) {
                        ++fb_recv;
                        return true;
                    },
                    fb_info, err), err.c_str());
                EXTENSA_ASSERT(fb_info.tokens == tokens && fb_recv == kNumPages);
                EXTENSA_ASSERT(dpc.matching_checkpoint_count() == 1u && dpc.unique_page_count() == 2u);
            }

            std::vector<int32_t> query = tokens;
            query.push_back(99999);
            EXTENSA_ASSERT(dpc.find_longest_prefix_len(query, false) == kTokens);
            EXTENSA_ASSERT(dpc.find_longest_prefix_file_bytes(query, false) > kNumPages * kPageBytes);

            // Bit-identical compatibility with standard load_longest_prefix
            std::unique_ptr<PrefixCheckpoint> loaded_std;
            EXTENSA_ASSERT_MSG(dpc.load_longest_prefix(query, false, loaded_std, err), err.c_str());
            EXTENSA_ASSERT(loaded_std && loaded_std->kv_pages == kNumPages && loaded_std->state_bytes == state);
            for (uint32_t p = 0; p < kNumPages; ++p) {
                EXTENSA_ASSERT(*loaded_std->kv_page_data[p] == expected_pages[p]);
            }

            // Streaming restore verifies every single page bit-exactly without allocating all pages at once
            DiskCheckpointHeaderInfo info{};
            uint32_t pages_received = 0u;
            bool prepared = false;
            uint64_t file_bytes = 0ull;
            EXTENSA_ASSERT_MSG(dpc.load_longest_prefix_streaming(
                query, false,
                [&](const DiskCheckpointHeaderInfo& hi, std::string&) {
                    prepared = true;
                    EXTENSA_ASSERT(hi.tokens == tokens && hi.state_bytes == state && hi.kv_pages == kNumPages);
                    return true;
                },
                [&](uint32_t p, const uint8_t* src, uint64_t n, std::string&) {
                    EXTENSA_ASSERT(p == pages_received && n == kPageBytes);
                    EXTENSA_ASSERT(std::memcmp(src, expected_pages[p].data(), static_cast<size_t>(n)) == 0);
                    ++pages_received;
                    return true;
                },
                info, err, &file_bytes), err.c_str());
            EXTENSA_ASSERT(prepared && pages_received == kNumPages && file_bytes > kNumPages * kPageBytes);
            EXTENSA_ASSERT(info.tokens == tokens && info.pos == static_cast<int32_t>(kTokens));

            // Flip 1 byte inside the final KV page on disk -> streaming restore detects corruption and deletes file
            std::string ecpk_path;
            for (const auto& ent : fs::directory_iterator(cache_dir)) {
                if (ent.path().extension() == ".ecpk") ecpk_path = ent.path().string();
            }
            EXTENSA_ASSERT(!ecpk_path.empty());
            {
                std::fstream fs_corrupt(ecpk_path, std::ios::binary | std::ios::in | std::ios::out);
                EXTENSA_ASSERT(fs_corrupt.is_open());
                fs_corrupt.seekg(-16, std::ios::end);
                char b = 0;
                fs_corrupt.read(&b, 1);
                b ^= 0x5A;
                fs_corrupt.seekp(-16, std::ios::end);
                fs_corrupt.write(&b, 1);
            }
            DiskCheckpointHeaderInfo bad_info{};
            EXTENSA_ASSERT(!dpc.load_longest_prefix_streaming(
                query, false,
                [](const DiskCheckpointHeaderInfo&, std::string&) { return true; },
                [](uint32_t, const uint8_t*, uint64_t, std::string&) { return true; },
                bad_info, err));
            EXTENSA_ASSERT(dpc.corrupt_deleted_count() == 2u && !fs::exists(ecpk_path));

            dpc.close();
            std::printf("[PASS] phase13a_streaming_disk_prefix_cache (0-RAM-doubling save/restore, bit-exact, 4GiB guard, corrupt delete)\n");
        }

        // 1b. Linear O(N) PCRE2_NO_UTF_CHECK + JIT tokenizer: valid UTF-8, invalid UTF-8 safety, and 500 KB speed check
        {
            const TempDir temp("extensa-p13a-tok-test");
            const auto& tok_dir = temp.path();

            auto b64_enc = [](const std::string& raw) -> std::string {
                static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
                std::string out;
                size_t i = 0;
                while (i < raw.size()) {
                    const uint32_t a = static_cast<uint8_t>(raw[i++]);
                    const bool has_b = (i < raw.size());
                    const uint32_t b = has_b ? static_cast<uint8_t>(raw[i++]) : 0u;
                    const bool has_c = (i < raw.size());
                    const uint32_t c = has_c ? static_cast<uint8_t>(raw[i++]) : 0u;
                    const uint32_t v = (a << 16) | (b << 8) | c;
                    out.push_back(kTab[(v >> 18) & 63u]);
                    out.push_back(kTab[(v >> 12) & 63u]);
                    out.push_back(has_b ? kTab[(v >> 6) & 63u] : '=');
                    out.push_back(has_c ? kTab[v & 63u] : '=');
                }
                return out;
            };

            {
                std::ofstream mf(tok_dir / "tiktoken.model");
                EXTENSA_ASSERT(mf.is_open());
                for (uint32_t b = 0; b < 256u; ++b) {
                    const std::string s(1, static_cast<char>(b));
                    mf << b64_enc(s) << ' ' << b << '\n';
                }
                const char* merges[] = {"th", "he", "the", " the", "in", "er", "on", "at", "an", "es", "re", "or",
                                        "is", "it", "en", "to", " to", "of", " of", "and", " and", "hello", " world"};
                uint32_t rank = 256u;
                for (const char* m : merges) {
                    mf << b64_enc(std::string(m)) << ' ' << rank++ << '\n';
                }
                std::ofstream cf(tok_dir / "tokenizer_config.json");
                EXTENSA_ASSERT(cf.is_open());
                cf << R"({"added_tokens_decoder":{"248044":{"content":"<|endoftext|>"},"248046":{"content":"<|im_end|>"}}})";
            }

            extensa::tokenizer::TiktokenTokenizer tok;
            EXTENSA_ASSERT_MSG(tok.load(tok_dir.string(), err), err.c_str());

            // Valid ASCII + multi-byte UTF-8 (2/3/4-byte, CJK, emoji, contractions, whitespace)
            const std::string valid_utf8 =
                "hello world! Don't stop: caf\xC3\xA9 \xCE\xB1\xCE\xB2\xCE\xB3 \xE4\xBD\xA0\xE5\xA5\xBD\xE4\xB8\x96\xE7\x95\x8C \xF0\x9F\x9A\x80\xF0\x9F\x8E\x89 12345\r\n  \t";
            const auto ids_valid = tok.encode(valid_utf8, false);
            EXTENSA_ASSERT(!ids_valid.empty());
            EXTENSA_ASSERT(tok.decode(ids_valid) == valid_utf8);

            // Invalid UTF-8 edge cases: overlong, surrogates, >U+10FFFF, lone continuations, truncated tails
            const std::string invalid_utf8 =
                std::string("pre ") +
                std::string("\x80\xBF\xC0\xAF\xC1\xBF", 6) +
                std::string(" mid\xC3\xA9 ") +
                std::string("\xE0\x80\xAF\xED\xA0\x80\xED\xBF\xBF", 9) +
                std::string(" emoji\xF0\x9F\x9A\x80 ") +
                std::string("\xF0\x80\x80\xAF\xF4\x90\x80\x80\xF5\x80\x80\x80\xFF", 13) +
                std::string(" tail\xE4\xBD", 7);
            const auto ids_invalid = tok.encode(invalid_utf8, false);
            EXTENSA_ASSERT(!ids_invalid.empty());
            EXTENSA_ASSERT(tok.decode(ids_invalid) == invalid_utf8);

            // Linear O(N) performance check on a 500 KB prompt (old O(N^2) took >30s; fixed runs in < 200 ms!)
            std::string big;
            big.reserve(520000u);
            const std::string line = "The quick brown fox jumps over the lazy dog and hello world 2026 caf\xC3\xA9.\n";
            while (big.size() < 500000u) big += line;
            const auto t0 = std::chrono::steady_clock::now();
            const auto big_ids = tok.encode(big, false);
            const double encode_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            EXTENSA_ASSERT(!big_ids.empty());
            EXTENSA_ASSERT(tok.decode(big_ids) == big);
            EXTENSA_ASSERT_MSG(encode_ms < 2000.0, "O(N^2) tokenizer regression detected");

            std::printf("[PASS] phase13a_tokenizer_linear_utf8 (valid+invalid UTF-8 exact, 500KB -> %zu toks in %.1f ms)\n",
                        big_ids.size(), encode_ms);
        }

    }
}


void test_json_schema_grammar() {
    using namespace extensa;
    using namespace extensa::server;

    // 1. Generic json_object grammar
    {
        auto g = JsonSchemaGrammar::make_json_object();
        auto st = g.initial_state();
        EXTENSA_ASSERT(g.step_bytes(st, R"({"a": 1, "b": [true, false, null, -3.14e+2, "hi\n\u0041"], "c": {}})"));
        EXTENSA_ASSERT(st.is_complete());

        auto bad = g.initial_state();
        EXTENSA_ASSERT(!g.step_bytes(bad, R"([1, 2, 3])"));  // must be object, not array
        auto bad2 = g.initial_state();
        EXTENSA_ASSERT(!g.step_bytes(bad2, R"({"a": 01})"));  // leading zero illegal in JSON

        // Deep nesting cap: opening a 63rd nested container is disallowed so scalars + clean close still succeed.
        auto deep = g.initial_state();
        std::string prefix = "{\"k\":";
        for (int i = 0; i < 61; ++i) prefix += "[";
        EXTENSA_ASSERT(g.step_bytes(deep, prefix));
        EXTENSA_ASSERT(!g.step_bytes(deep, "["));
        EXTENSA_ASSERT(!g.step_bytes(deep, "{"));
        std::string close_tail = "1";
        for (int i = 0; i < 61; ++i) close_tail += "]";
        close_tail += "}";
        EXTENSA_ASSERT(g.step_bytes(deep, close_tail));
        EXTENSA_ASSERT(deep.is_complete());
    }

    // 2. Strict JSON Schema with nested object, enum, array, nullable + forced_literal() jumps!
    const std::string schema_str = R"({
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"},
            "role": {"type": "string", "enum": ["admin", "user"]},
            "tags": {"type": "array", "items": {"type": "string"}},
            "meta": {
                "type": "object",
                "properties": {
                    "active": {"type": "boolean"},
                    "note": {"type": ["string", "null"]}
                },
                "required": ["active", "note"],
                "additionalProperties": false
            }
        },
        "required": ["name", "age", "role", "tags", "meta"],
        "additionalProperties": false
    })";
    const auto parsed = json::parse(schema_str);
    EXTENSA_ASSERT(parsed.ok);
    JsonSchemaGrammar sg;
    std::string err;
    EXTENSA_ASSERT_MSG(JsonSchemaGrammar::from_json_schema(parsed.value, sg, err), err.c_str());

    auto st = sg.initial_state();
    // Forced literal from start MUST be `{"name":"`!
    const std::string f0 = sg.forced_literal(st);
    EXTENSA_ASSERT(f0 == "{\"name\":\"");
    EXTENSA_ASSERT(sg.step_bytes(st, f0));
    EXTENSA_ASSERT(sg.step_bytes(st, "Alice\""));
    // Forced literal after `"Alice"` MUST be `,"age":`!
    const std::string f1 = sg.forced_literal(st);
    EXTENSA_ASSERT(f1 == ",\"age\":");
    EXTENSA_ASSERT(sg.step_bytes(st, f1));
    // Reject float for integer field!
    {
        auto bad_int = st;
        EXTENSA_ASSERT(!sg.step_bytes(bad_int, "30.5"));
    }
    EXTENSA_ASSERT(sg.step_bytes(st, "30,"));
    // After `,`, forced literal is `"role":"`!
    EXTENSA_ASSERT(sg.forced_literal(st) == "\"role\":\"");
    EXTENSA_ASSERT(sg.step_bytes(st, "\"role\":\"ad"));
    // Unique enum suffix `"min"` + `","tags":[` MUST be forced!
    const std::string f_enum = sg.forced_literal(st);
    EXTENSA_ASSERT(f_enum == "min\",\"tags\":[");
    EXTENSA_ASSERT(sg.step_bytes(st, f_enum));
    EXTENSA_ASSERT(sg.step_bytes(st, "\"fast\",\"gpu\"]"));
    EXTENSA_ASSERT(sg.forced_literal(st) == ",\"meta\":{\"active\":");
    EXTENSA_ASSERT(sg.step_bytes(st, ",\"meta\":{\"active\":t"));
    EXTENSA_ASSERT(sg.forced_literal(st) == "rue,\"note\":");
    EXTENSA_ASSERT(sg.step_bytes(st, "rue,\"note\":null"));
    EXTENSA_ASSERT(sg.forced_literal(st) == "}}");
    EXTENSA_ASSERT(sg.step_bytes(st, "}}"));
    EXTENSA_ASSERT(st.is_complete());

    // 3. Test JsonGrammarRunner + real Qwen4Tokenizer forced_draft_tokens() if model dir available
    std::string model_dir;
    if (const char* env_dir = std::getenv("EXTENSA_TEST_MODEL_DIR"); env_dir && env_dir[0] != '\0') {
        model_dir = env_dir;
    } else if (const char* home = extensa::compat::user_home_dir()) {
        model_dir = std::string(home) + "/.local/share/models/qwen4-35b-a3b-nvfp4";
    }
    size_t tok_forced = 0;
    if (!model_dir.empty() && std::filesystem::exists(model_dir + "/config.json")) {
        tokenizer::Qwen4Tokenizer tok;
        EXTENSA_ASSERT_MSG(tok.load(model_dir, err), err.c_str());
        JsonGrammarRunner runner(sg, &tok, tok.eos_token_id(), tok.eot_token_id());
        // Verify activate_after (<think>...</think> pass-through -> instant lock on </think>)
        const int32_t think_end = tok.special_id("</think>");
        if (think_end >= 0) {
            runner.set_activate_after(think_end);
            EXTENSA_ASSERT(!runner.is_active());
            EXTENSA_ASSERT(runner.forced_draft_tokens(7).empty());
            EXTENSA_ASSERT(runner.accept_token(think_end));
            EXTENSA_ASSERT(runner.is_active());
        }
        const auto drafts = runner.forced_draft_tokens(7);
        EXTENSA_ASSERT(!drafts.empty());
        tok_forced = drafts.size();
        std::string decoded;
        for (int32_t id : drafts) {
            EXTENSA_ASSERT(runner.accept_token(id));
            decoded += tok.decode_token(id);
        }
        EXTENSA_ASSERT(decoded == "{\"name\":\"");
    }
    std::printf("[PASS] json_schema_grammar (object+schema+enum+forced_literal, tok_forced=%zu)\n", tok_forced);
}

void test_safetensors_fp8_dtypes() {
    for (const auto& [name, dt] : {std::pair{"F8_E8M0", extensa::DType::F8_E8M0},
                                  std::pair{"F8_E5M2", extensa::DType::F8_E5M2}}) {
        EXTENSA_ASSERT(extensa::parse_dtype(name) == dt);
        EXTENSA_ASSERT(extensa::dtype_bytes(dt) == 1);
        EXTENSA_ASSERT(std::string_view(extensa::dtype_name(dt)) == name);
    }
}

void test_safetensors_parallel_read_preserves_mapping() {
    const TempDir temp("extensa-st-parallel-map");
    const std::string shard_path = (temp.path() / "model.safetensors").string();

    std::vector<uint8_t> t0(17777u), t1(65536u), t2(3333u);
    for (size_t i = 0; i < t0.size(); ++i) t0[i] = static_cast<uint8_t>((i * 13u + 5u) & 0xFFu);
    for (size_t i = 0; i < t1.size(); ++i) t1[i] = static_cast<uint8_t>((i * 29u + 11u) & 0xFFu);
    for (size_t i = 0; i < t2.size(); ++i) t2[i] = static_cast<uint8_t>((i * 41u + 3u) & 0xFFu);

    const uint64_t o0 = 0u, o1 = t0.size(), o2 = o1 + t1.size(), o3 = o2 + t2.size();
    const std::string hdr =
        "{\"t0\":{\"dtype\":\"U8\",\"shape\":[" + std::to_string(t0.size()) + "],\"data_offsets\":[" +
        std::to_string(o0) + "," + std::to_string(o1) + "]},"
        "\"t1\":{\"dtype\":\"U8\",\"shape\":[" + std::to_string(t1.size()) + "],\"data_offsets\":[" +
        std::to_string(o1) + "," + std::to_string(o2) + "]},"
        "\"t2\":{\"dtype\":\"U8\",\"shape\":[" + std::to_string(t2.size()) + "],\"data_offsets\":[" +
        std::to_string(o2) + "," + std::to_string(o3) + "]}}";
    {
        std::ofstream ofs(shard_path, std::ios::binary);
        const uint64_t hlen = hdr.size();
        ofs.write(reinterpret_cast<const char*>(&hlen), 8);
        ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        ofs.write(reinterpret_cast<const char*>(t0.data()), static_cast<std::streamsize>(t0.size()));
        ofs.write(reinterpret_cast<const char*>(t1.data()), static_cast<std::streamsize>(t1.size()));
        ofs.write(reinterpret_cast<const char*>(t2.data()), static_cast<std::streamsize>(t2.size()));
    }

    extensa::SafeTensorsArchive ar;
    std::string err;
    EXTENSA_ASSERT_MSG(ar.open(temp.path().string(), err), err.c_str());
    const auto* i0 = ar.find("t0");
    const auto* i1 = ar.find("t1");
    const auto* i2 = ar.find("t2");
    EXTENSA_ASSERT(i0 && i1 && i2);

    // Map shard 0 on the main thread (mirrors dense fallback tensor_ptr()), then run
    // read_spans_parallel() concurrently on a worker thread (both single-span and multi-span).
    // Regression guard for #62: read_spans_parallel() must never map/unmap shards_[0].mapped.
    const uint8_t* const mapped_t0 = ar.tensor_ptr(*i0, err);
    EXTENSA_ASSERT_MSG(mapped_t0 != nullptr, err.c_str());
    const uint8_t* const mapped_base = ar.shards()[0].mapped;
    EXTENSA_ASSERT(mapped_base != nullptr);

    std::vector<uint8_t> r1(t1.size()), r2(t2.size()), r1_single(t1.size());
    std::string bg_err;
    bool bg_ok = false;
    std::thread bg([&]() {
        std::vector<extensa::SafeTensorsCopySpan> multi = {
            {i2->file_offset, i2->nbytes, r2.data()},
            {i1->file_offset, i1->nbytes, r1.data()},
        };
        if (!ar.read_spans_parallel(0u, /*allow_direct=*/true, multi, 4u, bg_err)) return;
        std::vector<extensa::SafeTensorsCopySpan> single = {
            {i1->file_offset, i1->nbytes, r1_single.data()},
        };
        bg_ok = ar.read_spans_parallel(0u, /*allow_direct=*/true, single, 1u, bg_err);
    });

    // Concurrently read through the mapped pointer on the main thread while bg reads spans.
    for (int iter = 0; iter < 64; ++iter) {
        EXTENSA_ASSERT(std::memcmp(mapped_t0, t0.data(), t0.size()) == 0);
    }
    bg.join();

    EXTENSA_ASSERT_MSG(bg_ok, bg_err.c_str());
    EXTENSA_ASSERT(ar.shards()[0].mapped == mapped_base);
    EXTENSA_ASSERT(std::memcmp(mapped_t0, t0.data(), t0.size()) == 0);
    EXTENSA_ASSERT(r1 == t1 && r2 == t2 && r1_single == t1);
    ar.close();
    std::printf("[PASS] safetensors_parallel_read_preserves_mapping\n");
}
