#include "test_common.hpp"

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


void test_fp8_quant_gpu() {
    using namespace extensa;
    constexpr uint32_t R = 64, C = 256;
    std::vector<uint16_t> h_bf16(R * C);
    for (uint32_t r = 0; r < R; ++r) {
        for (uint32_t c = 0; c < C; ++c) {
            const float val = std::sin(static_cast<float>(r * 13 + c * 7) * 0.1f) * (1.0f + 0.05f * r);
            uint32_t bits = 0;
            std::memcpy(&bits, &val, sizeof(bits));
            h_bf16[r * C + c] = static_cast<uint16_t>(bits >> 16);
        }
    }

    VramArena vram;
    std::string err;
    EXTENSA_ASSERT_MSG(vram.init(1ull << 20, err), err.c_str());
    void* d_src = vram.alloc(R * C * 2, 256);
    auto* d_dst = static_cast<uint8_t*>(vram.alloc(R * C, 256));
    auto* d_sc = static_cast<float*>(vram.alloc(R * sizeof(float), 256));

    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_src, h_bf16.data(), R * C * 2, err), err.c_str());
    EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_src, d_dst, d_sc, R, C, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

    std::vector<float> h_sc(R);
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_sc.data(), d_sc, R * sizeof(float), err), err.c_str());
    for (uint32_t r = 0; r < R; ++r) {
        EXTENSA_ASSERT(h_sc[r] > 0.0f && std::isfinite(h_sc[r]));
    }
    std::printf("[PASS] fp8_quant_gpu\n");
}


void test_expert_store_file_backed_arena() {
#ifdef _WIN32
    using namespace extensa;
    ExpertStoreMode mode = ExpertStoreMode::Ram;
    EXTENSA_ASSERT(parse_expert_store_mode("mmap", mode) && mode == ExpertStoreMode::Mmap);
    EXTENSA_ASSERT(parse_expert_store_mode("ram", mode) && mode == ExpertStoreMode::Ram);
    EXTENSA_ASSERT(!parse_expert_store_mode("auto", mode));
    ExpertStoreOptions opts;
    std::string err;
    EXTENSA_ASSERT(resolve_expert_store_options("ram", "", opts, err) && opts.mode == ExpertStoreMode::Ram);
    EXTENSA_ASSERT(!resolve_expert_store_options("mmap", "", opts, err) && !err.empty());
    std::printf("[PASS] expert_store_file_backed_arena (Windows option guard verified; mmap is Linux-only)\n");
#else
    using namespace extensa;
    namespace fs = std::filesystem;
    std::string err;

    const fs::path dir = fs::temp_directory_path() / ("extensa-expert-store-test-" + std::to_string(compat::current_pid()));
    fs::remove_all(dir);
    fs::create_directories(dir);

    // Two "shards" of pseudo-random bytes; each slot gathers unaligned ranges from both and keeps a zero tail.
    const uint64_t shard_bytes[2] = {3ull << 20, 2ull << 20};
    std::vector<std::vector<uint8_t>> shard_data(2);
    ExpertStoreSpec spec;
    uint64_t rng = 0x243F6A8885A308D3ull;
    auto next = [&rng]() {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        return rng;
    };
    for (int s = 0; s < 2; ++s) {
        shard_data[s].resize(shard_bytes[s]);
        for (auto& b : shard_data[s]) b = static_cast<uint8_t>(next());
        const fs::path p = dir / ("model-0000" + std::to_string(s + 1) + "-of-00002.safetensors");
        FILE* f = std::fopen(p.string().c_str(), "wb");
        EXTENSA_ASSERT(f != nullptr);
        EXTENSA_ASSERT(std::fwrite(shard_data[s].data(), 1, shard_data[s].size(), f) == shard_data[s].size());
        std::fclose(f);
        spec.shard_paths.push_back(p.string());
    }
    spec.slot_bytes = 3u * 4096u;
    spec.num_slots = 40;  // > one 32-slot build group, last group partial
    spec.layout_version = 1;
    std::vector<uint8_t> ref(spec.payload_bytes(), 0);
    for (uint64_t slot = 0; slot < spec.num_slots; ++slot) {
        const uint64_t base = slot * spec.slot_bytes;
        const ExpertStoreCopyOp slot_ops[3] = {
            {0u, 4096u, ((next() % (shard_bytes[0] - 8192u)) & ~63ull) | 8u, base},
            {1u, 5000u, (next() % (shard_bytes[1] - 8192u)) | 16u, base + 4096u},
            {static_cast<uint32_t>(slot & 1u), 4u, next() % 4096u, base + 9096u},
        };
        for (const auto& op : slot_ops) {
            spec.ops.push_back(op);
            std::memcpy(ref.data() + op.dst_off, shard_data[op.shard].data() + op.src_off, op.nbytes);
        }
    }

    uint64_t fp = 0;
    EXTENSA_ASSERT_MSG(expert_store_fingerprint(spec, fp, err), err.c_str());
    const std::string store = (dir / ".extensa-expert-store.bin").string();
    EXTENSA_ASSERT(expert_store_default_path(dir.string(), fp) == store);
    std::string why;
    EXTENSA_ASSERT(!expert_store_is_valid(store, spec, fp, why));

    // A partial file left by a dead build process is cleaned up; a valid store appears only after rename().
    const std::string stale = store + ".tmp.999999999";
    { FILE* f = std::fopen(stale.c_str(), "wb"); EXTENSA_ASSERT(f != nullptr); std::fclose(f); }
    EXTENSA_ASSERT_MSG(expert_store_build(store, spec, fp, 3, err), err.c_str());
    EXTENSA_ASSERT(!fs::exists(stale));
    for (const auto& ent : fs::directory_iterator(dir)) {
        EXTENSA_ASSERT(ent.path().filename().string().find(".tmp.") == std::string::npos);
    }
    EXTENSA_ASSERT(fs::file_size(store) == kExpertStoreHeaderBytes + spec.payload_bytes());
    EXTENSA_ASSERT_MSG(expert_store_is_valid(store, spec, fp, why), why.c_str());

    // Mapped view is byte-identical to the in-RAM packing (copy ops + zero tail) and usable as an H2D source.
    {
        PinnedArena pa;
        EXTENSA_ASSERT_MSG(pa.init_file_backed(store, kExpertStoreHeaderBytes, spec.payload_bytes(), MapAdvice::Normal, err),
                           err.c_str());
        EXTENSA_ASSERT(pa.is_file_backed() && !pa.is_pinned() && pa.dev_base() == nullptr);
        pa.advise_willneed(0, 0);
        pa.advise_willneed(spec.payload_bytes(), 4096);
        pa.advise_willneed(0, spec.slot_bytes);
        EXTENSA_ASSERT(std::memcmp(pa.host_base(), ref.data(), ref.size()) == 0);
        VramArena va;
        EXTENSA_ASSERT_MSG(va.init(spec.slot_bytes, err), err.c_str());
        const uint8_t* last = pa.host_base() + (spec.num_slots - 1) * spec.slot_bytes;
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(va.base(), last, spec.slot_bytes, err), err.c_str());
        std::vector<uint8_t> back(spec.slot_bytes);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(back.data(), va.base(), spec.slot_bytes, err), err.c_str());
        EXTENSA_ASSERT(std::memcmp(back.data(), ref.data() + (spec.num_slots - 1) * spec.slot_bytes, back.size()) == 0);
        pa.release();
        EXTENSA_ASSERT(!pa.is_file_backed() && pa.host_base() == nullptr);
    }

    // Changed model files (mtime) invalidate the store; corrupted content fails the spot-check.
    {
        uint64_t fp2 = 0;
        fs::last_write_time(spec.shard_paths[0], fs::last_write_time(spec.shard_paths[0]) + std::chrono::hours(1));
        EXTENSA_ASSERT_MSG(expert_store_fingerprint(spec, fp2, err), err.c_str());
        EXTENSA_ASSERT(fp2 != fp && !expert_store_is_valid(store, spec, fp2, why));
        FILE* f = std::fopen(store.c_str(), "r+b");
        EXTENSA_ASSERT(f != nullptr);
        std::fseek(f, static_cast<long>(kExpertStoreHeaderBytes + spec.ops[0].dst_off), SEEK_SET);
        const uint8_t flipped = static_cast<uint8_t>(~ref[spec.ops[0].dst_off]);
        std::fwrite(&flipped, 1, 1, f);
        std::fclose(f);
        EXTENSA_ASSERT(!expert_store_is_valid(store, spec, fp, why));
        ExpertStoreSpec empty_spec;
        EXTENSA_ASSERT(!expert_store_is_valid(store, empty_spec, fp, why));
    }

    ExpertStoreMode mode = ExpertStoreMode::Ram;
    EXTENSA_ASSERT(parse_expert_store_mode("mmap", mode) && mode == ExpertStoreMode::Mmap);
    EXTENSA_ASSERT(parse_expert_store_mode("ram", mode) && mode == ExpertStoreMode::Ram);
    EXTENSA_ASSERT(!parse_expert_store_mode("auto", mode));
    ExpertStoreOptions opts;
    EXTENSA_ASSERT(resolve_expert_store_options("mmap", "/tmp/x.bin", opts, err));
    EXTENSA_ASSERT(opts.mode == ExpertStoreMode::Mmap && opts.path == "/tmp/x.bin");
    EXTENSA_ASSERT(!resolve_expert_store_options("bogus", "", opts, err));

    fs::remove_all(dir);
    std::printf("[PASS] expert_store_file_backed_arena (%llu slots, build/validate/map/H2D parity)\n",
                static_cast<unsigned long long>(spec.num_slots));
#endif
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

    const auto hmem = extensa::query_host_mem_info();
    EXTENSA_ASSERT(hmem.total_bytes > 0);
    EXTENSA_ASSERT(hmem.available_bytes > 0);
    std::printf("[PASS] stop_sequence_filter_and_host_mem (MemTotal=%.1f GiB, MemAvail=%.1f GiB)\n",
                static_cast<double>(hmem.total_bytes) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(hmem.available_bytes) / (1024.0 * 1024.0 * 1024.0));
}


void test_stage1_fixes() {
    using namespace extensa;
    std::string err;

    // 1. F1 tiny-row overflow guard: BF16 1e-38 row + zeros must never produce NaN/Inf in FP8, NVFP4 4/6, or Q6_32!
    constexpr uint32_t R = 4u, C = 1024u;
    std::vector<uint16_t> h_bf16(R * C, 0u);
    const uint16_t tiny_bf16 = f32_to_bf16(1.5e-38f);
    const uint16_t norm_bf16 = f32_to_bf16(0.5f);
    h_bf16[0 * C + 0] = tiny_bf16;      // tiny positive normal + 1023 zeros
    h_bf16[1 * C + 17] = 0x0001u;       // smallest positive BF16 subnormal (~9.18e-41) + zeros
    // row 2: all zeros
    h_bf16[3 * C + 3] = norm_bf16;      // normal row

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(16ull << 20, err), err.c_str());
    auto* d_bf16 = static_cast<uint16_t*>(arena.alloc(R * C * sizeof(uint16_t), 256));
    auto* d_fp8 = static_cast<uint8_t*>(arena.alloc(R * C, 256));
    auto* d_fp8_sc = static_cast<float*>(arena.alloc(R * sizeof(float), 256));
    auto* d_fp4_data = static_cast<uint8_t*>(arena.alloc(R * (C >> 1), 256));
    auto* d_fp4_gs = static_cast<uint8_t*>(arena.alloc(R * (C >> 4), 256));
    auto* d_fp4_rs = static_cast<float*>(arena.alloc(R * sizeof(float), 256));
    auto* d_q6_blks = static_cast<uint8_t*>(arena.alloc(R * (C >> 10) * 800ull, 256));
    auto* d_q6_rs = static_cast<float*>(arena.alloc(R * sizeof(float), 256));

    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_bf16, h_bf16.data(), h_bf16.size() * sizeof(uint16_t), err), err.c_str());
    EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_bf16, d_fp8, d_fp8_sc, R, C, err), err.c_str());
    EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_nvfp4_46(d_bf16, d_fp4_data, d_fp4_gs, d_fp4_rs, R, C, err), err.c_str());
    EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_q6_32(d_bf16, d_q6_blks, d_q6_rs, R, C, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

    std::vector<uint8_t> h_fp8(R * C);
    std::vector<float> h_fp8_sc(R), h_fp4_rs(R), h_q6_rs(R);
    std::vector<uint8_t> h_fp4_gs(R * (C >> 4));
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_fp8.data(), d_fp8, h_fp8.size(), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_fp8_sc.data(), d_fp8_sc, R * sizeof(float), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_fp4_rs.data(), d_fp4_rs, R * sizeof(float), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_fp4_gs.data(), d_fp4_gs, h_fp4_gs.size(), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_q6_rs.data(), d_q6_rs, R * sizeof(float), err), err.c_str());

    for (uint32_t r = 0; r < R; ++r) {
        EXTENSA_ASSERT(std::isfinite(h_fp8_sc[r]) && h_fp8_sc[r] > 0.0f);
        EXTENSA_ASSERT(std::isfinite(h_fp4_rs[r]) && h_fp4_rs[r] > 0.0f);
        EXTENSA_ASSERT(std::isfinite(h_q6_rs[r]) && h_q6_rs[r] > 0.0f);
    }
    // FP8 E4M3 NaN is 0x7F or 0xFF — ensure zero NaNs produced on tiny/subnormal rows!
    for (uint8_t b : h_fp8) {
        EXTENSA_ASSERT((b & 0x7Fu) != 0x7Fu);
    }
    for (uint8_t b : h_fp4_gs) {
        EXTENSA_ASSERT((b & 0x7Fu) != 0x7Fu);
    }
    std::printf("[PASS] stage1_f1_tiny_row_quant_guards (FP8, NVFP4-4/6, Q6_32 zero NaN/Inf on 1e-38/subnormal)\n");
}


void test_top3_radix_prefix_cache() {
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
    std::printf("[PASS] top3_radix_prefix_cache (6 branches, %u->%u unique KV pages dedup, leaf-LRU evict OK)\n",
                st.logical_kv_pages, st.unique_kv_pages);
}


void test_phase6_disk_prefix_cache() {
    using namespace extensa;
    namespace fs = std::filesystem;
    std::string err;

    const fs::path root =
        fs::temp_directory_path() / ("extensa-disk-prefix-cache-test-" + std::to_string(compat::current_pid()));
    fs::remove_all(root);
    fs::create_directories(root);

    // 1. CLI / env option resolution (default off, env vars, CLI precedence, XDG default, invalid rejection)
    {
        auto save_env = [](const char* name) -> std::pair<bool, std::string> {
            const char* v = std::getenv(name);
            return v ? std::make_pair(true, std::string(v)) : std::make_pair(false, std::string());
        };
        auto set_env = [](const char* name, const char* val) {
#ifdef _WIN32
            _putenv_s(name, val ? val : "");
#else
            if (val) {
                ::setenv(name, val, 1);
            } else {
                ::unsetenv(name);
            }
#endif
        };
        const auto orig_mib = save_env("EXTENSA_PREFIX_CACHE_DISK_MIB");
        const auto orig_dir = save_env("EXTENSA_PREFIX_CACHE_DIR");
        const auto orig_xdg = save_env("XDG_CACHE_HOME");

        set_env("EXTENSA_PREFIX_CACHE_DISK_MIB", nullptr);
        set_env("EXTENSA_PREFIX_CACHE_DIR", nullptr);
        set_env("XDG_CACHE_HOME", (root / "xdg-cache").string().c_str());

        DiskPrefixCacheOptions opts;
        EXTENSA_ASSERT(resolve_prefix_cache_options("", "", opts, err));
        EXTENSA_ASSERT(!opts.enabled() && opts.disk_budget_bytes == 0);
        EXTENSA_ASSERT(opts.min_free_disk_bytes == (4ull << 30));
        EXTENSA_ASSERT(opts.min_persist_tokens == 2048u);

        // Env sets budget -> XDG default directory resolved
        set_env("EXTENSA_PREFIX_CACHE_DISK_MIB", "2048");
        EXTENSA_ASSERT(resolve_prefix_cache_options("", "", opts, err));
        EXTENSA_ASSERT(opts.enabled() && opts.disk_budget_bytes == (2048ull << 20));
        EXTENSA_ASSERT(opts.dir.find("extensa") != std::string::npos &&
                       opts.dir.find("prefix-cache") != std::string::npos);

        // CLI overrides env (including disabling with "0")
        set_env("EXTENSA_PREFIX_CACHE_DIR", (root / "env-dir").string().c_str());
        EXTENSA_ASSERT(resolve_prefix_cache_options((root / "cli-dir").string(), "4096", opts, err));
        EXTENSA_ASSERT(opts.enabled() && opts.disk_budget_bytes == (4096ull << 20) &&
                       opts.dir == (root / "cli-dir").string());

        EXTENSA_ASSERT(resolve_prefix_cache_options("", "0", opts, err));
        EXTENSA_ASSERT(!opts.enabled() && opts.disk_budget_bytes == 0);

        // Invalid budget strings rejected
        EXTENSA_ASSERT(!resolve_prefix_cache_options("", "-10", opts, err) && !err.empty());
        EXTENSA_ASSERT(!resolve_prefix_cache_options("", "abc", opts, err) && !err.empty());

        // Restore original environment
        set_env("EXTENSA_PREFIX_CACHE_DISK_MIB", orig_mib.first ? orig_mib.second.c_str() : nullptr);
        set_env("EXTENSA_PREFIX_CACHE_DIR", orig_dir.first ? orig_dir.second.c_str() : nullptr);
        set_env("XDG_CACHE_HOME", orig_xdg.first ? orig_xdg.second.c_str() : nullptr);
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
        EXTENSA_ASSERT(fp_base == fp_same);
        EXTENSA_ASSERT(fp_base != fp_bf16);
        EXTENSA_ASSERT(fp_base != fp_lora);
        EXTENSA_ASSERT(fp_base != fp_dflash);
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

            DiskPrefixCacheContext wrong_kv = ctx;
            wrong_kv.kv_mode = 1u;  // int4 vs int8
            DiskPrefixCache dc_kv;
            EXTENSA_ASSERT_MSG(dc_kv.open(opts, wrong_kv, err, abundant_space), err.c_str());
            EXTENSA_ASSERT(dc_kv.matching_checkpoint_count() == 0u && dc_kv.total_file_count() == 2u);
            EXTENSA_ASSERT(!dc_kv.load_longest_prefix(q_sys, false, restored, err));

            DiskPrefixCacheContext wrong_df = ctx;
            wrong_df.dflash_ring_bytes = 0u;
            DiskPrefixCache dc_df;
            EXTENSA_ASSERT_MSG(dc_df.open(opts, wrong_df, err, abundant_space), err.c_str());
            EXTENSA_ASSERT(dc_df.matching_checkpoint_count() == 0u && dc_df.total_file_count() == 2u);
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
                fs_io.seekg(-16, std::ios::end);
                char b = 0;
                fs_io.read(&b, 1);
                b ^= 0x5A;
                fs_io.seekp(-16, std::ios::end);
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
            return make_cp(t, base_id + 2047, base_id + 2046, static_cast<uint8_t>(base_id & 0xFF), 0x11, 2, 8192, 0x22);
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
            const uint64_t ckpt_bytes = 29824ull;
            // Free space when directory is empty = 4 GiB + ckpt_bytes + 4096 -> fits 1 checkpoint while leaving >= 4 GiB,
            // but adding a 2nd without evicting would drop free space below 4 GiB!
            const uint64_t base_empty_free = (4ull << 30) + ckpt_bytes + 4096ull;
            auto dynamic_fs = [&](const std::string& d, uint64_t& avail) {
                uint64_t used = 0;
                std::error_code ec;
                for (const auto& ent : fs::directory_iterator(d, ec)) {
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

    fs::remove_all(root);
    std::printf("[PASS] phase6_disk_prefix_cache (round-trip, mismatch/corrupt reject, LRU evict, 4 GiB guard OK)\n");
}


void test_phase11_auto_config() {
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
        const fs::path tmp = fs::temp_directory_path();
        EXTENSA_ASSERT(query_free_disk_bytes_for_path(tmp.string(), avail) && avail > 0);
        const fs::path nested = tmp / "extensa-nonexistent-cache-probe-xyz" / "prefix-cache";
        uint64_t avail_nested = 0;
        EXTENSA_ASSERT(query_free_disk_bytes_for_path(nested.string(), avail_nested) && avail_nested > 0);
    }

    std::printf("[PASS] phase11_auto_config (KV mode <=10GiB/>=32K auto-int4, serve >=16GiB auto-disk-cache, explicit overrides)\n");
}


void test_top3_json_schema_grammar() {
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
    std::printf("[PASS] top3_json_schema_grammar (object+schema+enum+forced_literal, tok_forced=%zu)\n", tok_forced);
}


void test_tool_calling() {
    using namespace extensa::server;
    // py_json: Python spacing, order and string bytes kept
    EXTENSA_ASSERT(py_json("{\"b\":1,\"a\":[1,2], \"s\":\"x, y: z\"}") == "{\"b\": 1, \"a\": [1, 2], \"s\": \"x, y: z\"}");
    // raw array elements keep the client's key order (json::Value would sort them)
    std::vector<std::string> el;
    EXTENSA_ASSERT(raw_top_level_array(R"({"model":"m","tools":[{"type":"function"},{"z":1,"a":2}],"x":1})", "tools", el));
    EXTENSA_ASSERT(el.size() == 2 && el[1] == R"({"z":1,"a":2})");
    std::vector<std::string> none;
    EXTENSA_ASSERT(!raw_top_level_array(R"({"model":"m"})", "tools", none));
    // history arguments: strings unquoted, other values as json.dumps text, invalid/trailing rejected
    std::vector<std::pair<std::string, std::string>> args;
    EXTENSA_ASSERT(tool_call_prompt_args(R"({"city":"Istanbul","days":3,"o":{"a":true}})", args));
    EXTENSA_ASSERT(args.size() == 3 && args[0].second == "Istanbul" && args[1].second == "3" &&
                   args[2].second == "{\"a\": true}");
    std::vector<std::pair<std::string, std::string>> bad;
    EXTENSA_ASSERT(!tool_call_prompt_args("not json", bad));
    EXTENSA_ASSERT(!tool_call_prompt_args(R"({"a":1} trailing)", bad));
    EXTENSA_ASSERT(!tool_call_prompt_args(R"({"a":bogus})", bad));
    EXTENSA_ASSERT(!tool_call_prompt_args(R"({"a":{]})", bad));
    // model output -> tool calls (untyped fallback + strict RFC 8259 JSON validation)
    std::vector<ParsedToolCall> calls;
    EXTENSA_ASSERT(parse_tool_calls(
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nIstanbul\n</parameter>\n"
        "<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=ping>\n</function>\n</tool_call>", calls));
    EXTENSA_ASSERT(calls.size() == 2 && calls[0].name == "get_weather" &&
                   calls[0].arguments_json == R"({"city":"Istanbul","days":3})" &&
                   calls[1].name == "ping" && calls[1].arguments_json == "{}");
    // Strict RFC 8259: leading-zero numbers, trailing dots, and raw newlines inside quotes stay valid JSON strings
    EXTENSA_ASSERT(parse_tool_calls(
        "<tool_call>\n<function=check>\n"
        "<parameter=zip>\n01234\n</parameter>\n"
        "<parameter=ver>\n1.\n</parameter>\n"
        "<parameter=raw_nl>\n\"a\nb\"\n</parameter>\n"
        "</function>\n</tool_call>", calls));
    EXTENSA_ASSERT(calls.size() == 1);
    {
        const auto reparsed = extensa::json::parse(calls[0].arguments_json);
        EXTENSA_ASSERT_MSG(reparsed.ok && reparsed.value.is_object(), calls[0].arguments_json.c_str());
        EXTENSA_ASSERT(reparsed.value.get("zip")->is_string() && reparsed.value.get("zip")->as_string() == "01234");
        EXTENSA_ASSERT(reparsed.value.get("ver")->is_string() && reparsed.value.get("ver")->as_string() == "1.");
        EXTENSA_ASSERT(reparsed.value.get("raw_nl")->is_string() && reparsed.value.get("raw_nl")->as_string() == "\"a\nb\"");
    }
    // Schema-aware parameter typing (mirrors qwen4_detector.py): JSON-looking strings stay strings!
    {
        const auto tools_json = extensa::json::parse(R"([
            {"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{
                "path":{"type":"string"},
                "content":{"type":"string"},
                "count":{"type":["integer","null"]},
                "flag":{"anyOf":[{"type":"boolean"},{"type":"null"}]},
                "meta":{"type":"object"}
            }}}}
        ])");
        EXTENSA_ASSERT(tools_json.ok);
        const ToolParamSchemas schemas = extract_tool_param_schemas(tools_json.value);
        EXTENSA_ASSERT(parse_tool_calls(
            "<tool_call>\n<function=write>\n"
            "<parameter=path>\npackage.json\n</parameter>\n"
            "<parameter=content>\n{\"name\": \"extensa\", \"v\": 1}\n</parameter>\n"
            "<parameter=count>\n4.0\n</parameter>\n"
            "<parameter=flag>\ntrue\n</parameter>\n"
            "<parameter=meta>\n{\"z\": 1, \"a\": 2}\n</parameter>\n"
            "</function>\n</tool_call>", calls, &schemas));
        EXTENSA_ASSERT(calls.size() == 1);
        const auto obj = extensa::json::parse(calls[0].arguments_json);
        EXTENSA_ASSERT_MSG(obj.ok && obj.value.is_object(), calls[0].arguments_json.c_str());
        EXTENSA_ASSERT(obj.value.get("content")->is_string() &&
                       obj.value.get("content")->as_string() == R"({"name": "extensa", "v": 1})");
        EXTENSA_ASSERT(obj.value.get("count")->is_int() && obj.value.get("count")->as_i64() == 4);
        EXTENSA_ASSERT(obj.value.get("flag")->is_bool() && obj.value.get("flag")->as_bool());
        EXTENSA_ASSERT(obj.value.get("meta")->is_object());
        // Token-ID-delimited parse_tool_call_body preserves literal "</tool_call>" inside code/file arguments!
        ParsedToolCall lit_call;
        EXTENSA_ASSERT(parse_tool_call_body(
            "\n<function=write>\n<parameter=path>\ntool_calling.cpp\n</parameter>\n"
            "<parameter=content>\nconst char* k = \"</tool_call>\";\n</parameter>\n</function>\n",
            lit_call, &schemas));
        const auto lit_obj = extensa::json::parse(lit_call.arguments_json);
        EXTENSA_ASSERT(lit_obj.ok && lit_obj.value.get("content")->is_string() &&
                       lit_obj.value.get("content")->as_string() == "const char* k = \"</tool_call>\";");
    }
    std::vector<ParsedToolCall> broken;
    EXTENSA_ASSERT(!parse_tool_calls("<tool_call>\n<function=f>\n<parameter=a>\n1\n", broken));
    EXTENSA_ASSERT(!parse_tool_calls("no calls here", broken));
    EXTENSA_ASSERT(!parse_tool_calls("<tool_call>\n<function=>\n</function>\n</tool_call>", broken));
    EXTENSA_ASSERT(!parse_tool_calls("<tool_call>\n<function=f>\n</function>\n</tool_call>\ntrailing text", broken));
    EXTENSA_ASSERT(!parse_tool_calls("<tool_call>\n<function=f>\ngarbage\n</function>\n</tool_call>", broken));
    std::printf("[PASS] tool_calling helpers (ordered JSON, schema typing, strict RFC 8259, token body)\n");

    // Rendered prompt text must equal encoding_qwen4.py's render_string for the same conversation.
    std::string model_dir;
    if (const char* env_dir = std::getenv("EXTENSA_TEST_MODEL_DIR"); env_dir && env_dir[0] != '\0') {
        model_dir = env_dir;
    } else if (const char* home = extensa::compat::user_home_dir(); home && home[0] != '\0') {
        model_dir = std::string(home) + "/.local/share/models/qwen4-35b-a3b-nvfp4";
    }
    if (model_dir.empty() || !std::filesystem::exists(model_dir + "/tiktoken.model")) {
        std::printf("[SKIP] tool_calling prompt parity (set EXTENSA_TEST_MODEL_DIR to enable)\n");
        return;
    }
    extensa::tokenizer::Qwen4Tokenizer tok;
    std::string err;
    EXTENSA_ASSERT_MSG(tok.load(model_dir, err), err.c_str());
    extensa::tokenizer::ChatMessage user;
    user.role = "user";
    user.content = "Weather in Istanbul?";
    extensa::tokenizer::ChatMessage asst;
    asst.role = "assistant";
    extensa::tokenizer::ToolCall tc;
    tc.name = "get_weather";
    tc.id = "c1";
    tc.has_id = true;
    EXTENSA_ASSERT(tool_call_prompt_args(R"({"city":"Istanbul","days":3})", tc.args));
    asst.tool_calls.push_back(tc);
    extensa::tokenizer::ChatMessage tool_msg;
    tool_msg.role = "tool";
    tool_msg.content = "sunny";
    tool_msg.tool_call_id = "c1";
    tool_msg.has_tool_call_id = true;
    extensa::tokenizer::ChatOptions opts;
    opts.reasoning_effort = "low";
    opts.tools.push_back(py_json(
        R"({"type":"function","function":{"name":"get_weather","description":"Get current weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}})"));
    const auto with_tools_ids = tok.encode_chat({user, asst, tool_msg}, opts);
    const std::string with_tools = tok.decode(with_tools_ids);
    const std::string expected_tools = "<|im_start|>system\nReasoning effort is set to low.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Get current weather for a city\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}\n</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\nWeather in Istanbul?<|im_end|>\n<|im_start|>assistant\n<think></think><tool_call>\n<function=get_weather>\n<parameter=city>\nIstanbul\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>tool\nsunny\n<|im_end|>\n<|im_start|>assistant\n<think>";
    if (with_tools != expected_tools) {
        std::fprintf(stderr, "--- got\n%s\n--- expected\n%s\n", with_tools.c_str(), expected_tools.c_str());
    }
    EXTENSA_ASSERT_MSG(with_tools == expected_tools, "tool prompt differs from encoding_qwen4.py");
    // Verify <tool_call> and </tool_call> are emitted as true control tokens (248058 / 248059), twice each
    const int32_t tc_open_id = tok.special_id("<tool_call>");
    const int32_t tc_close_id = tok.special_id("</tool_call>");
    EXTENSA_ASSERT(tc_open_id == 248058 && tc_close_id == 248059);
    EXTENSA_ASSERT(std::count(with_tools_ids.begin(), with_tools_ids.end(), tc_open_id) == 2);
    EXTENSA_ASSERT(std::count(with_tools_ids.begin(), with_tools_ids.end(), tc_close_id) == 2);

    // Verify tool result reordering matches encoding_qwen4.py (_reorder_tool_results)
    {
        extensa::tokenizer::ChatMessage a2;
        a2.role = "assistant";
        a2.tool_calls.push_back({"lookup", {{"key", "A"}}, "A", true});
        a2.tool_calls.push_back({"lookup", {{"key", "B"}}, "B", true});
        extensa::tokenizer::ChatMessage tb;
        tb.role = "tool"; tb.content = "resB"; tb.tool_call_id = "B"; tb.has_tool_call_id = true;
        extensa::tokenizer::ChatMessage ta;
        ta.role = "tool"; ta.content = "resA"; ta.tool_call_id = "A"; ta.has_tool_call_id = true;
        extensa::tokenizer::ChatOptions ro;
        ro.reasoning_effort = "low";
        ro.add_generation_prompt = false;
        const std::string reordered = tok.decode(tok.encode_chat({a2, tb, ta}, ro));
        const size_t posA = reordered.find("<|im_start|>tool\nresA\n<|im_end|>");
        const size_t posB = reordered.find("<|im_start|>tool\nresB\n<|im_end|>");
        EXTENSA_ASSERT(posA != std::string::npos && posB != std::string::npos && posA < posB);
        // Unresolved ID in a run preserves the entire run untouched
        extensa::tokenizer::ChatMessage tu;
        tu.role = "tool"; tu.content = "resU"; tu.tool_call_id = "unknown"; tu.has_tool_call_id = true;
        const std::string untouched = tok.decode(tok.encode_chat({a2, tb, tu, ta}, ro));
        EXTENSA_ASSERT(untouched.find("resB") < untouched.find("resU") &&
                       untouched.find("resU") < untouched.find("resA"));
    }

    opts.tools.clear();
    const std::string plain = tok.decode(tok.encode_chat({user}, opts));
    EXTENSA_ASSERT_MSG(plain == "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n<|im_start|>user\nWeather in Istanbul?<|im_end|>\n<|im_start|>assistant\n<think>", "plain prompt differs from encoding_qwen4.py");
    std::printf("[PASS] tool_calling prompt parity + control IDs + tool result reordering\n");
}


void test_streaming_tool_call_parser() {
    using namespace extensa::server;

    const auto tools_json = extensa::json::parse(R"([
        {"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{
            "path":{"type":"string"},
            "content":{"type":"string"},
            "count":{"type":"integer"},
            "ratio":{"type":"number"},
            "flag":{"type":"boolean"},
            "meta":{"type":"object"},
            "items":{"type":"array"},
            "empty":{"type":"null"}
        }}}},
        {"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{}}}}
    ])");
    EXTENSA_ASSERT(tools_json.ok);
    const ToolParamSchemas schemas = extract_tool_param_schemas(tools_json.value);

    // Helper: run StreamingToolCallParser on a sequence of (is_open, is_close, text) steps with arbitrary chunk size
    auto collect_stream_json = [](const std::vector<ToolStreamEvent>& evs, size_t idx) {
        std::string s;
        for (const auto& e : evs) {
            if (e.index == idx && e.kind == ToolStreamEvent::Kind::ArgsDelta) s += e.json_delta;
        }
        return s;
    };

    // 1. Live string parameter streaming across 1-byte and 3-byte chunk boundaries, CRLF + LF + false-alarm suffix + bare \r
    for (size_t step : {size_t{1}, size_t{3}, size_t{7}, size_t{64}}) {
        StreamingToolCallParser p(&schemas);
        std::vector<ToolStreamEvent> all_evs;
        p.on_tool_open(all_evs);
        EXTENSA_ASSERT(all_evs.empty());

        const std::string body =
            "\n<function=write>\n"
            "<parameter=path>\nfile.txt\n</parameter>\n"
            "<parameter=content>\nhello \"world\"\n</paramX\rkept\nline2\r\n</parameter>\n"
            "</function>\n";

        bool saw_start_early = false;
        std::string live_args_before_close;
        const size_t last_param_close = body.rfind("</parameter>");
        for (size_t i = 0; i < body.size(); i += step) {
            std::vector<ToolStreamEvent> chunk_evs;
            p.on_text(std::string_view(body).substr(i, std::min(step, body.size() - i)), chunk_evs);
            for (const auto& e : chunk_evs) {
                if (e.kind == ToolStreamEvent::Kind::ToolStart && i < body.find("<parameter=")) {
                    saw_start_early = true;
                }
                if (e.kind == ToolStreamEvent::Kind::ArgsDelta && i < last_param_close) {
                    live_args_before_close += e.json_delta;
                }
                all_evs.push_back(e);
            }
        }
        p.on_tool_close(all_evs);
        p.finish(all_evs);

        EXTENSA_ASSERT(p.emitted_any_tool() && p.all_valid() && p.tool_count() == 1);
        EXTENSA_ASSERT(p.completed_calls().size() == 1);
        if (step <= 3) {
            EXTENSA_ASSERT(saw_start_early);
            EXTENSA_ASSERT(live_args_before_close.find("hello") != std::string::npos);
        }
        const std::string streamed = collect_stream_json(all_evs, 0);
        EXTENSA_ASSERT(streamed == p.completed_calls()[0].arguments_json);
        const auto obj = extensa::json::parse(streamed);
        EXTENSA_ASSERT_MSG(obj.ok && obj.value.is_object(), streamed.c_str());
        EXTENSA_ASSERT(obj.value.get("path")->as_string() == "file.txt");
        EXTENSA_ASSERT(obj.value.get("content")->as_string() == "hello \"world\"\n</paramX\rkept\nline2");
    }

    // 2. Literal "</tool_call>" inside string value + UTF-8 multibyte chars (emoji, CJK, Turkish)
    {
        StreamingToolCallParser p(&schemas);
        std::vector<ToolStreamEvent> evs;
        p.on_tool_open(evs);
        const std::string chunks[] = {
            "\n<function=write>\n<parameter=content>\n",
            "const char* k = \"</tool_call>\"; ",
            "🚀 ",
            "你好世界 ",
            "İstanbul",
            "\r\n</param",
            "eter>\n</function>\n",
        };
        for (const auto& c : chunks) p.on_text(c, evs);
        p.on_tool_close(evs);
        p.finish(evs);

        EXTENSA_ASSERT(p.all_valid() && p.completed_calls().size() == 1);
        const std::string streamed = collect_stream_json(evs, 0);
        EXTENSA_ASSERT(streamed == p.completed_calls()[0].arguments_json);
        const auto obj = extensa::json::parse(streamed);
        EXTENSA_ASSERT_MSG(obj.ok && obj.value.is_object(), streamed.c_str());
        EXTENSA_ASSERT(obj.value.get("content")->as_string() ==
                       "const char* k = \"</tool_call>\"; 🚀 你好世界 İstanbul");
    }

    // 3. Typed non-string params (integer, number, boolean, object, array, null) + untyped RFC 8259 strict fallback
    {
        StreamingToolCallParser p(&schemas);
        std::vector<ToolStreamEvent> evs;
        p.on_tool_open(evs);
        const std::string body =
            "\n<function=write>\n"
            "<parameter=count>\n4.0\n</parameter>\n"
            "<parameter=ratio>\n-3.25\n</parameter>\n"
            "<parameter=flag>\ntrue\n</parameter>\n"
            "<parameter=meta>\n{\"z\": 1, \"a\": [2, 3]}\n</parameter>\n"
            "<parameter=items>\n[\"x\", 2, false]\n</parameter>\n"
            "<parameter=empty>\nnull\n</parameter>\n"
            "<parameter=zip>\n01234\n</parameter>\n"
            "<parameter=ver>\n1.\n</parameter>\n"
            "</function>\n";
        for (size_t i = 0; i < body.size(); i += 2) {
            p.on_text(std::string_view(body).substr(i, std::min<size_t>(2, body.size() - i)), evs);
        }
        p.on_tool_close(evs);
        p.finish(evs);

        EXTENSA_ASSERT(p.all_valid() && p.completed_calls().size() == 1);
        const std::string streamed = collect_stream_json(evs, 0);
        EXTENSA_ASSERT(streamed == p.completed_calls()[0].arguments_json);
        const auto obj = extensa::json::parse(streamed);
        EXTENSA_ASSERT_MSG(obj.ok && obj.value.is_object(), streamed.c_str());
        EXTENSA_ASSERT(obj.value.get("count")->is_int() && obj.value.get("count")->as_i64() == 4);
        EXTENSA_ASSERT(obj.value.get("ratio")->is_double() && std::fabs(obj.value.get("ratio")->as_f64() + 3.25) < 1e-9);
        EXTENSA_ASSERT(obj.value.get("flag")->is_bool() && obj.value.get("flag")->as_bool());
        EXTENSA_ASSERT(obj.value.get("meta")->is_object() && obj.value.get("meta")->get("z")->as_i64() == 1);
        EXTENSA_ASSERT(obj.value.get("items")->is_array() && obj.value.get("items")->as_array().size() == 3);
        EXTENSA_ASSERT(obj.value.get("empty")->is_null());
        EXTENSA_ASSERT(obj.value.get("zip")->is_string() && obj.value.get("zip")->as_string() == "01234");
        EXTENSA_ASSERT(obj.value.get("ver")->is_string() && obj.value.get("ver")->as_string() == "1.");
    }

    // 4. Multiple tool calls + zero-arg tool
    {
        StreamingToolCallParser p(&schemas);
        std::vector<ToolStreamEvent> evs;
        p.on_tool_open(evs);
        p.on_text("\n<function=ping>\n</function>\n", evs);
        p.on_tool_close(evs);
        p.on_text("\n", evs);
        p.on_tool_open(evs);
        p.on_text("\n<function=write>\n<parameter=path>\na.txt\n</parameter>\n</function>\n", evs);
        p.on_tool_close(evs);
        p.finish(evs);

        EXTENSA_ASSERT(p.all_valid() && p.tool_count() == 2 && p.completed_calls().size() == 2);
        EXTENSA_ASSERT(p.completed_calls()[0].name == "ping" && p.completed_calls()[0].arguments_json == "{}");
        EXTENSA_ASSERT(p.completed_calls()[1].name == "write" && p.completed_calls()[1].arguments_json == R"({"path":"a.txt"})");
        EXTENSA_ASSERT(collect_stream_json(evs, 0) == "{}");
        EXTENSA_ASSERT(collect_stream_json(evs, 1) == R"({"path":"a.txt"})");
    }

    // 5. Malformed-before-start fallback (raw_text preserved, emitted_any_tool == false)
    {
        StreamingToolCallParser p(&schemas);
        std::vector<ToolStreamEvent> evs;
        p.on_tool_open(evs);
        p.on_text("\nnot a valid function tag\n", evs);
        p.on_tool_close(evs);
        p.finish(evs);
        EXTENSA_ASSERT(!p.emitted_any_tool() && !p.all_valid() && p.completed_calls().empty());
        EXTENSA_ASSERT(evs.empty());
        EXTENSA_ASSERT(p.raw_text() == "<tool_call>\nnot a valid function tag\n</tool_call>");
    }

    // 6. Cutoff at finish() mid-string-param (and after a prior completed tool call)
    {
        StreamingToolCallParser p(&schemas);
        std::vector<ToolStreamEvent> evs;
        p.on_tool_open(evs);
        p.on_text("\n<function=ping>\n</function>\n", evs);
        p.on_tool_close(evs);
        p.on_tool_open(evs);
        p.on_text("\n<function=write>\n<parameter=content>\npartial\n</pa", evs);
        p.finish(evs);

        EXTENSA_ASSERT(p.emitted_any_tool() && !p.all_valid() && p.tool_count() == 2);
        EXTENSA_ASSERT(p.completed_calls().size() == 1 && p.completed_calls()[0].name == "ping");
        const std::string trunc_json = collect_stream_json(evs, 1);
        const auto obj = extensa::json::parse(trunc_json);
        EXTENSA_ASSERT_MSG(obj.ok && obj.value.is_object(), trunc_json.c_str());
        EXTENSA_ASSERT(obj.value.get("content")->as_string() == "partial\n</pa");
        bool saw_end_1 = false;
        for (const auto& e : evs) {
            if (e.index == 1 && e.kind == ToolStreamEvent::Kind::ToolEnd) saw_end_1 = true;
        }
        EXTENSA_ASSERT(saw_end_1);
    }

    std::printf("[PASS] streaming_tool_call_parser (live 1B/3B split, CRLF, literal tag, types, multi, zero-arg, fallback, cutoff, UTF-8)\n");
}


void test_tool_choice_runner() {
    using namespace extensa::server;

    // 1. Tokenizer-independent tests: Auto / None / disable_parallel
    {
        ToolChoiceSpec spec;
        spec.mode = ToolChoiceMode::None;
        ToolChoiceRunner runner(spec, nullptr, 248058, 248059);
        EXTENSA_ASSERT(runner.is_active() && !runner.is_constraining());
        EXTENSA_ASSERT(!runner.is_token_allowed(runner.state(), 248058));
        EXTENSA_ASSERT(runner.is_token_allowed(runner.state(), 100));
        EXTENSA_ASSERT(!runner.should_stop_after_tool());
    }
    {
        ToolChoiceSpec spec;
        spec.mode = ToolChoiceMode::Auto;
        spec.disable_parallel = true;
        ToolChoiceRunner runner(spec, nullptr, 248058, 248059);
        runner.set_activate_after(248069);  // </think>
        EXTENSA_ASSERT(!runner.is_active());
        // </tool_call> inside <think> must NOT trigger saw_first_tool_close!
        EXTENSA_ASSERT(runner.accept_token(248059));
        EXTENSA_ASSERT(!runner.saw_first_tool_close() && !runner.should_stop_after_tool());
        // Accepting </think> activates runner
        EXTENSA_ASSERT(runner.accept_token(248069));
        EXTENSA_ASSERT(runner.is_active() && !runner.should_stop_after_tool());
        // First </tool_call> after activation triggers should_stop_after_tool()
        EXTENSA_ASSERT(runner.accept_token(248059));
        EXTENSA_ASSERT(runner.saw_first_tool_close() && runner.should_stop_after_tool());
    }

    // 2. Real Qwen4Tokenizer tests: Named, Required (multi-tool + prefix overlap), activate_after </think> vs immediate
    std::string model_dir;
    if (const char* env_dir = std::getenv("EXTENSA_TEST_MODEL_DIR"); env_dir && env_dir[0] != '\0') {
        model_dir = env_dir;
    } else if (const char* home = extensa::compat::user_home_dir(); home && home[0] != '\0') {
        model_dir = std::string(home) + "/.local/share/models/qwen4-35b-a3b-nvfp4";
    }
    if (model_dir.empty() || !std::filesystem::exists(model_dir + "/tiktoken.model")) {
        std::printf("[PASS] tool_choice_runner (basic; set EXTENSA_TEST_MODEL_DIR for tokenizer checks)\n");
        return;
    }

    extensa::tokenizer::Qwen4Tokenizer tok;
    std::string err;
    EXTENSA_ASSERT_MSG(tok.load(model_dir, err), err.c_str());
    const int32_t tc_open = tok.special_id("<tool_call>");
    const int32_t tc_close = tok.special_id("</tool_call>");
    const int32_t think_end = tok.special_id("</think>");
    EXTENSA_ASSERT(tc_open >= 0 && tc_close >= 0 && think_end >= 0);

    // 2a. Named forced prefix — immediate activation (effort=off)
    {
        ToolChoiceSpec spec;
        spec.mode = ToolChoiceMode::Named;
        spec.forced_name = "get_weather";
        spec.disable_parallel = true;
        ToolChoiceRunner runner(spec, &tok, tc_open, tc_close);
        runner.set_activate_after(-1);
        EXTENSA_ASSERT(runner.is_active() && runner.is_constraining());
        const auto drafts = runner.forced_draft_tokens(16);
        EXTENSA_ASSERT(!drafts.empty() && drafts[0] == tc_open);
        std::string decoded;
        for (int32_t id : drafts) {
            EXTENSA_ASSERT(runner.is_token_allowed(runner.state(), id));
            EXTENSA_ASSERT(!runner.is_token_allowed(runner.state(), id == 10 ? 11 : 10));
            EXTENSA_ASSERT(runner.accept_token(id));
            decoded += tok.decode_token(id);
        }
        EXTENSA_ASSERT(!runner.is_constraining());
        EXTENSA_ASSERT(decoded == "<tool_call>\n<function=get_weather>\n");
        EXTENSA_ASSERT(!runner.should_stop_after_tool());
        EXTENSA_ASSERT(runner.accept_token(tc_close));
        EXTENSA_ASSERT(runner.should_stop_after_tool());
    }

    // 2b. Named forced prefix — deferred activation after </think>
    {
        ToolChoiceSpec spec;
        spec.mode = ToolChoiceMode::Named;
        spec.forced_name = "ping";
        ToolChoiceRunner runner(spec, &tok, tc_open, tc_close);
        runner.set_activate_after(think_end);
        EXTENSA_ASSERT(!runner.is_active() && runner.is_constraining());
        EXTENSA_ASSERT(runner.forced_draft_tokens(8).empty());
        EXTENSA_ASSERT(runner.accept_token(42));
        EXTENSA_ASSERT(!runner.is_active());
        EXTENSA_ASSERT(runner.accept_token(think_end));
        EXTENSA_ASSERT(runner.is_active());
        const auto drafts = runner.forced_draft_tokens(16);
        EXTENSA_ASSERT(!drafts.empty() && drafts[0] == tc_open);
    }

    // 2c. Required forced prefix + NameSpan constraint + single-match forced suffix + full-vocab selection
    {
        ToolChoiceSpec spec;
        spec.mode = ToolChoiceMode::Required;
        spec.allowed_names = {"get_weather", "search", "search_web"};
        ToolChoiceRunner runner(spec, &tok, tc_open, tc_close);
        runner.set_activate_after(-1);
        const auto pfx = runner.forced_draft_tokens(16);
        EXTENSA_ASSERT(!pfx.empty() && pfx[0] == tc_open);
        std::string decoded_pfx;
        for (int32_t id : pfx) {
            EXTENSA_ASSERT(runner.accept_token(id));
            decoded_pfx += tok.decode_token(id);
        }
        EXTENSA_ASSERT(decoded_pfx == "<tool_call>\n<function=");
        EXTENSA_ASSERT(runner.is_constraining() && runner.state().phase == ToolChoiceRunner::Phase::NameSpan);
        // Multiple targets match empty name_buf -> no forced draft yet
        EXTENSA_ASSERT(runner.forced_draft_tokens(8).empty());
        // Control tokens and non-matching pieces rejected
        EXTENSA_ASSERT(!runner.is_token_allowed(runner.state(), tc_open));
        EXTENSA_ASSERT(!runner.is_token_allowed(runner.state(), tc_close));
        const auto bad_ids = tok.encode("delete", false);
        EXTENSA_ASSERT(!bad_ids.empty() && !runner.is_token_allowed(runner.state(), bad_ids[0]));

        // Test full-vocab selector ignores high-logit invalid token and picks valid name prefix token
        const auto get_ids = tok.encode("get", false);
        EXTENSA_ASSERT(get_ids.size() == 1);
        EXTENSA_ASSERT(runner.is_token_allowed(runner.state(), get_ids[0]));
        std::vector<float> logits(tok.vocab_size(), -10.0f);
        logits[static_cast<size_t>(bad_ids[0])] = 100.0f;
        logits[static_cast<size_t>(get_ids[0])] = 5.0f;
        const int32_t best = runner.select_best_allowed_full_vocab_state(runner.state(), logits.data(), tok.vocab_size());
        EXTENSA_ASSERT(best == get_ids[0]);

        // Accept "get" -> uniquely narrows to "get_weather>", so forced_draft_tokens completes "_weather>"!
        EXTENSA_ASSERT(runner.accept_token(get_ids[0]));
        EXTENSA_ASSERT(runner.is_constraining());
        const auto tail_forced = runner.forced_draft_tokens(16);
        EXTENSA_ASSERT(!tail_forced.empty());
        std::string tail_str;
        for (int32_t id : tail_forced) {
            EXTENSA_ASSERT(runner.accept_token(id));
            tail_str += tok.decode_token(id);
        }
        EXTENSA_ASSERT(tail_str == "_weather>");
        EXTENSA_ASSERT(!runner.is_constraining());
    }

    // 2d. Required with prefix-overlapping names ("search" vs "search_web") + ">\n" completion
    {
        ToolChoiceSpec spec;
        spec.mode = ToolChoiceMode::Required;
        spec.allowed_names = {"search", "search_web"};
        ToolChoiceRunner runner(spec, &tok, tc_open, tc_close);
        runner.set_activate_after(-1);
        for (int32_t id : runner.forced_draft_tokens(16)) EXTENSA_ASSERT(runner.accept_token(id));
        const auto search_ids = tok.encode("search", false);
        for (int32_t id : search_ids) EXTENSA_ASSERT(runner.accept_token(id));
        // Still ambiguous between "search>" and "search_web>"
        EXTENSA_ASSERT(runner.is_constraining());
        EXTENSA_ASSERT(runner.forced_draft_tokens(8).empty());
        const auto gt_nl = tok.encode(">\n", false);
        EXTENSA_ASSERT(!gt_nl.empty());
        // Accepting ">\n" (or ">") closes "search>" and exits constraining!
        for (int32_t id : gt_nl) {
            if (runner.is_constraining()) EXTENSA_ASSERT(runner.accept_token(id));
        }
        EXTENSA_ASSERT(!runner.is_constraining());
    }

    std::printf("[PASS] tool_choice_runner (Named, Required, NameSpan, overlap, </think> defer, disable_parallel, full-vocab)\n");
}


void test_anthropic_protocol() {
    using namespace extensa::server;

    AnthropicDefaults defs;
    defs.model_id = "extensa-qwen4";
    defs.reasoning_effort = "low";
    defs.temperature = 0.7f;
    defs.top_p = 0.95f;
    defs.top_k = 40;

    AnthropicRequest req;
    std::string etype, emsg;

    // 1. Validation errors: missing/non-positive max_tokens, missing/empty messages
    EXTENSA_ASSERT(!parse_anthropic_messages_request(R"({"messages":[{"role":"user","content":"hi"}]})", defs, req, etype, emsg));
    EXTENSA_ASSERT(etype == "invalid_request_error");
    EXTENSA_ASSERT(!parse_anthropic_messages_request(R"({"max_tokens":0,"messages":[{"role":"user","content":"hi"}]})", defs, req, etype, emsg));
    EXTENSA_ASSERT(!parse_anthropic_messages_request(R"({"max_tokens":-5,"messages":[{"role":"user","content":"hi"}]})", defs, req, etype, emsg));
    EXTENSA_ASSERT(!parse_anthropic_messages_request(R"({"max_tokens":16,"messages":[]})", defs, req, etype, emsg));
    EXTENSA_ASSERT(!parse_anthropic_messages_request(R"({"max_tokens":16,"messages":[{"role":"system","content":"x"}]})", defs, req, etype, emsg));

    // 2. system string & block array + thinking modes + output_config.effort
    {
        const std::string body = R"({
            "model": "claude-sonnet-4-5",
            "max_tokens": 512,
            "system": "Be concise.",
            "thinking": {"type": "disabled"},
            "output_config": {"effort": "high"},
            "messages": [{"role": "user", "content": "Hi"}]
        })";
        EXTENSA_ASSERT_MSG(parse_anthropic_messages_request(body, defs, req, etype, emsg), emsg.c_str());
        EXTENSA_ASSERT(req.model == "claude-sonnet-4-5" && req.max_tokens == 512);
        EXTENSA_ASSERT(req.chat_opts.reasoning_effort == "off");  // disabled wins over output_config.effort
        EXTENSA_ASSERT(req.messages.size() == 2 && req.messages[0].role == "system" && req.messages[0].content == "Be concise.");
    }
    {
        const std::string body = R"({
            "max_tokens": 256,
            "system": [
                {"type": "text", "text": "Part 1.", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "Part 2."}
            ],
            "thinking": {"type": "enabled", "budget_tokens": 1024},
            "messages": [{"role": "user", "content": "Hi"}]
        })";
        EXTENSA_ASSERT_MSG(parse_anthropic_messages_request(body, defs, req, etype, emsg), emsg.c_str());
        EXTENSA_ASSERT(req.model == "extensa-qwen4");
        EXTENSA_ASSERT(req.chat_opts.reasoning_effort == "low");
        EXTENSA_ASSERT(req.messages.size() == 2 && req.messages[0].content == "Part 1.\n\nPart 2.");
    }
    {
        const std::string body = R"({
            "max_tokens": 256,
            "thinking": {"type": "enabled", "budget_tokens": 24000},
            "messages": [{"role": "user", "content": "Hi"}]
        })";
        EXTENSA_ASSERT_MSG(parse_anthropic_messages_request(body, defs, req, etype, emsg), emsg.c_str());
        EXTENSA_ASSERT(req.chat_opts.reasoning_effort == "xhigh");
    }
    {
        const std::string body = R"({
            "max_tokens": 256,
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "low"},
            "messages": [{"role": "user", "content": "Hi"}]
        })";
        EXTENSA_ASSERT_MSG(parse_anthropic_messages_request(body, defs, req, etype, emsg), emsg.c_str());
        EXTENSA_ASSERT(req.chat_opts.reasoning_effort == "low");
    }

    // 3. Full multi-turn tool_use (ordered object input) + tool_result mixed with user text + tools + tool_choice
    {
        const std::string body = R"({
            "model": "claude-opus-4-6",
            "max_tokens": 1024,
            "temperature": 0.2,
            "top_p": 0.9,
            "top_k": 20,
            "stream": true,
            "stop_sequences": ["STOP1", "STOP2"],
            "tools": [
                {
                    "name": "get_weather",
                    "description": "Get weather",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "z_city": {"type": "string"},
                            "a_days": {"type": "integer"}
                        },
                        "required": ["z_city"]
                    }
                }
            ],
            "tool_choice": {"type": "tool", "name": "get_weather", "disable_parallel_tool_use": true},
            "messages": [
                {"role": "user", "content": "Weather in Istanbul?"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "Need weather tool."},
                    {"type": "redacted_thinking", "data": "abc"},
                    {"type": "text", "text": "Checking..."},
                    {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"z_city": "Istanbul", "a_days": 3}}
                ]},
                {"role": "user", "content": [
                    {"type": "text", "text": "Also check tomorrow."},
                    {"type": "tool_result", "tool_use_id": "toolu_1", "is_error": false, "content": [
                        {"type": "text", "text": "Sunny 22C"},
                        {"type": "text", "text": "Wind 5kt"}
                    ]}
                ]}
            ]
        })";
        EXTENSA_ASSERT_MSG(parse_anthropic_messages_request(body, defs, req, etype, emsg), emsg.c_str());
        EXTENSA_ASSERT(req.stream && req.stop_sequences.size() == 2 && req.stop_sequences[0] == "STOP1");
        EXTENSA_ASSERT(req.tool_choice.type == AnthropicToolChoiceType::Tool &&
                       req.tool_choice.name == "get_weather" && req.tool_choice.disable_parallel_tool_use);
        EXTENSA_ASSERT(req.tool_names.size() == 1 && req.tool_names[0] == "get_weather");
        EXTENSA_ASSERT(req.chat_opts.tools.size() == 1);
        // Key order in input_schema preserved ("z_city" before "a_days")
        EXTENSA_ASSERT(req.chat_opts.tools[0].find("\"z_city\"") < req.chat_opts.tools[0].find("\"a_days\""));
        EXTENSA_ASSERT(req.tool_schemas.at("get_weather").at("z_city") == ParamType::String);
        EXTENSA_ASSERT(req.tool_schemas.at("get_weather").at("a_days") == ParamType::Integer);

        // Messages: user, assistant, tool (emitted before interleaved user text!), user
        EXTENSA_ASSERT(req.messages.size() == 4);
        EXTENSA_ASSERT(req.messages[1].role == "assistant" &&
                       req.messages[1].reasoning_content == "Need weather tool." &&
                       req.messages[1].content == "Checking..." &&
                       req.messages[1].tool_calls.size() == 1 &&
                       req.messages[1].tool_calls[0].id == "toolu_1" &&
                       req.messages[1].tool_calls[0].args.size() == 2 &&
                       req.messages[1].tool_calls[0].args[0].first == "z_city" &&
                       req.messages[1].tool_calls[0].args[0].second == "Istanbul" &&
                       req.messages[1].tool_calls[0].args[1].first == "a_days" &&
                       req.messages[1].tool_calls[0].args[1].second == "3");
        EXTENSA_ASSERT(req.messages[2].role == "tool" && req.messages[2].tool_call_id == "toolu_1" &&
                       req.messages[2].content == "Sunny 22C\nWind 5kt");
        EXTENSA_ASSERT(req.messages[3].role == "user" && req.messages[3].content == "Also check tomorrow.");
    }

    // 4. tool_choice none / any / validation errors
    {
        const std::string tc_none = R"({
            "max_tokens": 32,
            "tools": [{"name":"t","input_schema":{"type":"object"}}],
            "tool_choice": {"type": "none"},
            "messages": [{"role": "user", "content": "hi"}]
        })";
        EXTENSA_ASSERT_MSG(parse_anthropic_messages_request(tc_none, defs, req, etype, emsg), emsg.c_str());
        EXTENSA_ASSERT(req.tool_choice.type == AnthropicToolChoiceType::None);
        EXTENSA_ASSERT(req.chat_opts.tools.empty() && req.tool_names.empty());

        const std::string tc_any_ok = R"({
            "max_tokens": 32,
            "tools": [{"name":"t","input_schema":{"type":"object"}}],
            "tool_choice": {"type": "any"},
            "messages": [{"role": "user", "content": "hi"}]
        })";
        EXTENSA_ASSERT_MSG(parse_anthropic_messages_request(tc_any_ok, defs, req, etype, emsg), emsg.c_str());
        EXTENSA_ASSERT(req.tool_choice.type == AnthropicToolChoiceType::Any);

        // Errors: any with no tools, tool with unknown name
        EXTENSA_ASSERT(!parse_anthropic_messages_request(
            R"({"max_tokens":32,"tool_choice":{"type":"any"},"messages":[{"role":"user","content":"hi"}]})",
            defs, req, etype, emsg));
        EXTENSA_ASSERT(!parse_anthropic_messages_request(
            R"({"max_tokens":32,"tools":[{"name":"t","input_schema":{"type":"object"}}],"tool_choice":{"type":"tool","name":"missing"},"messages":[{"role":"user","content":"hi"}]})",
            defs, req, etype, emsg));
    }

    // 5. Non-streaming JSON response + error JSON formatting
    {
        const std::string err_json = format_anthropic_error("authentication_error", "bad key");
        const auto ep = extensa::json::parse(err_json);
        EXTENSA_ASSERT(ep.ok && ep.value.get("type")->as_string() == "error" &&
                       ep.value.get("error")->get("type")->as_string() == "authentication_error" &&
                       ep.value.get("error")->get("message")->as_string() == "bad key");

        AnthropicResponseData resp;
        resp.id = "msg_test_1";
        resp.model = "extensa-qwen4";
        resp.thinking = "Let me check.";
        resp.text = "Calling tool.";
        resp.tool_uses.push_back({"toolu_0", "get_weather", R"({"city":"Istanbul","days":3})"});
        resp.stop_reason = "tool_use";
        resp.usage = {120, 45, 80, 0};

        const std::string json_str = format_anthropic_response(resp);
        const auto rp = extensa::json::parse(json_str);
        EXTENSA_ASSERT_MSG(rp.ok && rp.value.is_object(), json_str.c_str());
        EXTENSA_ASSERT(rp.value.get("id")->as_string() == "msg_test_1");
        EXTENSA_ASSERT(rp.value.get("type")->as_string() == "message");
        EXTENSA_ASSERT(rp.value.get("role")->as_string() == "assistant");
        EXTENSA_ASSERT(rp.value.get("stop_reason")->as_string() == "tool_use");
        EXTENSA_ASSERT(rp.value.get("stop_sequence")->is_null());
        const auto& content = rp.value.get("content")->as_array();
        EXTENSA_ASSERT(content.size() == 3);
        EXTENSA_ASSERT(content[0].get("type")->as_string() == "thinking" && content[0].get("thinking")->as_string() == "Let me check.");
        EXTENSA_ASSERT(content[1].get("type")->as_string() == "text" && content[1].get("text")->as_string() == "Calling tool.");
        EXTENSA_ASSERT(content[2].get("type")->as_string() == "tool_use" &&
                       content[2].get("id")->as_string() == "toolu_0" &&
                       content[2].get("name")->as_string() == "get_weather" &&
                       content[2].get("input")->is_object() &&
                       content[2].get("input")->get("city")->as_string() == "Istanbul" &&
                       content[2].get("input")->get("days")->as_i64() == 3);
        EXTENSA_ASSERT(rp.value.get("usage")->get("input_tokens")->as_i64() == 120 &&
                       rp.value.get("usage")->get("output_tokens")->as_i64() == 45 &&
                       rp.value.get("usage")->get("cache_read_input_tokens")->as_i64() == 80);
    }

    // 6. Full AnthropicSseFormatter event sequence
    {
        AnthropicSseFormatter sse;
        std::string stream_out;
        stream_out += sse.message_start("msg_sse_1", "extensa-qwen4", {100, 0, 50, 0});
        stream_out += sse.thinking_delta("Step 1. ");
        stream_out += sse.thinking_delta("Step 2.");
        stream_out += sse.text_delta("Hello ");
        stream_out += sse.text_delta("world");
        stream_out += sse.tool_use_start("toolu_0", "get_weather");
        stream_out += sse.tool_use_delta("{\"city\":");
        stream_out += sse.tool_use_delta("\"Istanbul\"}");
        stream_out += sse.close_current_block();
        stream_out += sse.finish("tool_use", {100, 33, 50, 0});

        // Parse every SSE frame ("event: X\ndata: Y\n\n")
        struct Frame { std::string event; extensa::json::Value data; };
        std::vector<Frame> frames;
        size_t pos = 0;
        while (pos < stream_out.size()) {
            const size_t sep = stream_out.find("\n\n", pos);
            EXTENSA_ASSERT(sep != std::string::npos);
            const std::string block = stream_out.substr(pos, sep - pos);
            pos = sep + 2;
            const size_t nl = block.find('\n');
            EXTENSA_ASSERT(nl != std::string::npos);
            EXTENSA_ASSERT(block.rfind("event: ", 0) == 0);
            EXTENSA_ASSERT(block.substr(nl + 1, 6) == "data: ");
            const std::string ev_name = block.substr(7, nl - 7);
            const std::string data_str = block.substr(nl + 7);
            const auto jp = extensa::json::parse(data_str);
            EXTENSA_ASSERT_MSG(jp.ok && jp.value.is_object(), data_str.c_str());
            EXTENSA_ASSERT(jp.value.get("type")->as_string() == ev_name);
            frames.push_back({ev_name, jp.value});
        }

        // Exact expected event sequence:
        // 0: message_start
        // 1: content_block_start (idx 0, thinking)
        // 2: content_block_delta (idx 0, thinking_delta)
        // 3: content_block_delta (idx 0, thinking_delta)
        // 4: content_block_stop  (idx 0)
        // 5: content_block_start (idx 1, text)
        // 6: content_block_delta (idx 1, text_delta)
        // 7: content_block_delta (idx 1, text_delta)
        // 8: content_block_stop  (idx 1)
        // 9: content_block_start (idx 2, tool_use)
        // 10: content_block_delta (idx 2, input_json_delta)
        // 11: content_block_delta (idx 2, input_json_delta)
        // 12: content_block_stop  (idx 2)
        // 13: message_delta (stop_reason="tool_use", output_tokens=33)
        // 14: message_stop
        EXTENSA_ASSERT(frames.size() == 15);
        EXTENSA_ASSERT(frames[0].event == "message_start" &&
                       frames[0].data.get("message")->get("id")->as_string() == "msg_sse_1");
        EXTENSA_ASSERT(frames[1].event == "content_block_start" && frames[1].data.get("index")->as_i64() == 0 &&
                       frames[1].data.get("content_block")->get("type")->as_string() == "thinking");
        EXTENSA_ASSERT(frames[2].event == "content_block_delta" && frames[2].data.get("delta")->get("type")->as_string() == "thinking_delta");
        EXTENSA_ASSERT(frames[4].event == "content_block_stop" && frames[4].data.get("index")->as_i64() == 0);
        EXTENSA_ASSERT(frames[5].event == "content_block_start" && frames[5].data.get("index")->as_i64() == 1 &&
                       frames[5].data.get("content_block")->get("type")->as_string() == "text");
        EXTENSA_ASSERT(frames[8].event == "content_block_stop" && frames[8].data.get("index")->as_i64() == 1);
        EXTENSA_ASSERT(frames[9].event == "content_block_start" && frames[9].data.get("index")->as_i64() == 2 &&
                       frames[9].data.get("content_block")->get("type")->as_string() == "tool_use" &&
                       frames[9].data.get("content_block")->get("id")->as_string() == "toolu_0");
        EXTENSA_ASSERT(frames[10].event == "content_block_delta" &&
                       frames[10].data.get("delta")->get("type")->as_string() == "input_json_delta" &&
                       frames[10].data.get("delta")->get("partial_json")->as_string() == "{\"city\":");
        EXTENSA_ASSERT(frames[12].event == "content_block_stop" && frames[12].data.get("index")->as_i64() == 2);
        EXTENSA_ASSERT(frames[13].event == "message_delta" &&
                       frames[13].data.get("delta")->get("stop_reason")->as_string() == "tool_use" &&
                       frames[13].data.get("delta")->get("stop_sequence")->is_null() &&
                       frames[13].data.get("usage")->get("output_tokens")->as_i64() == 33);
        EXTENSA_ASSERT(frames[14].event == "message_stop");
        EXTENSA_ASSERT(!sse.has_open_block() && sse.next_block_index() == 3);

        // Verify stop_sequence serialization in finish()
        AnthropicSseFormatter sse2;
        const std::string fin = sse2.finish("stop_sequence", {10, 5, 0, 0}, "END_TAG", true);
        EXTENSA_ASSERT(fin.find("\"stop_sequence\":\"END_TAG\"") != std::string::npos);
    }

    std::printf("[PASS] anthropic_protocol (parse, thinking/effort, tool_use/tool_result, tool_choice, JSON & SSE formatter)\n");
}


void test_http_transport_helpers() {
    using namespace extensa::server;

    // 1. Transfer-Encoding: chunked decoder (multi-chunk, hex upper/lower, extensions, trailers, malformed, size cap)
    {
        std::string out, err;
        size_t consumed = 0;
        const std::string raw =
            "5;ext=1\r\nHello\r\n"
            "a\r\n, chunked \r\n"
            "6\r\nworld!\r\n"
            "0\r\nX-Trailer: ok\r\n\r\n";
        const auto st = decode_chunked_body(raw, out, 1024, &consumed, &err);
        EXTENSA_ASSERT_MSG(st == HttpReadStatus::Ok, err.c_str());
        EXTENSA_ASSERT(out == "Hello, chunked world!" && consumed == raw.size());

        // Zero-length body
        EXTENSA_ASSERT(decode_chunked_body("0\r\n\r\n", out, 1024, &consumed) == HttpReadStatus::Ok &&
                       out.empty() && consumed == 5);
        // Incomplete cases
        EXTENSA_ASSERT(decode_chunked_body("5\r\nHel", out, 1024) == HttpReadStatus::Incomplete);
        EXTENSA_ASSERT(decode_chunked_body("5\r\nHello\r", out, 1024) == HttpReadStatus::Incomplete);
        EXTENSA_ASSERT(decode_chunked_body("0\r\n", out, 1024) == HttpReadStatus::Incomplete);
        // Malformed cases
        EXTENSA_ASSERT(decode_chunked_body("zz\r\nhi\r\n0\r\n\r\n", out, 1024) == HttpReadStatus::BadRequest);
        EXTENSA_ASSERT(decode_chunked_body("5\r\nHelloXX0\r\n\r\n", out, 1024) == HttpReadStatus::BadRequest);
        // PayloadTooLarge (normal + overflow guard)
        EXTENSA_ASSERT(decode_chunked_body("10\r\n0123456789abcdef\r\n0\r\n\r\n", out, 8) == HttpReadStatus::PayloadTooLarge);
        EXTENSA_ASSERT(decode_chunked_body("ffffffffffffffff\r\n", out, 1024) == HttpReadStatus::PayloadTooLarge);
    }

    // 2. parse_http_headers & is_http_authorized (x-api-key + Bearer)
    {
        HttpRequest req;
        std::string err;
        const std::string hdrs =
            "POST /v1/messages?beta=true HTTP/1.1\r\n"
            "Host: 127.0.0.1:8087\r\n"
            "X-Api-Key: secret-123\r\n"
            "Anthropic-Version: 2023-06-01\r\n"
            "Anthropic-Beta: prompt-caching-2024-07-31\r\n"
            "Transfer-Encoding: gzip, chunked\r\n"
            "Expect: 100-continue";
        EXTENSA_ASSERT_MSG(parse_http_headers(hdrs, req, &err), err.c_str());
        EXTENSA_ASSERT(req.method == "POST" && req.path == "/v1/messages" && req.http_version == "HTTP/1.1");
        EXTENSA_ASSERT(req.x_api_key == "secret-123" && req.anthropic_version == "2023-06-01" &&
                       req.anthropic_beta == "prompt-caching-2024-07-31");
        EXTENSA_ASSERT(req.chunked && req.expect_continue);

        ServerConfig cfg;
        EXTENSA_ASSERT(is_http_authorized(req, cfg));  // auth off
        cfg.api_key = "secret-123";
        EXTENSA_ASSERT(is_http_authorized(req, cfg));  // x-api-key match
        req.x_api_key = "secret-124";
        EXTENSA_ASSERT(!is_http_authorized(req, cfg));
        req.authorization = "bearer secret-123";
        EXTENSA_ASSERT(is_http_authorized(req, cfg));  // Bearer match (case-insensitive scheme)
        req.authorization = "Bearer secret-12";
        EXTENSA_ASSERT(!is_http_authorized(req, cfg));

        // Malformed headers
        HttpRequest bad;
        EXTENSA_ASSERT(!parse_http_headers("BADLINE", bad));
        EXTENSA_ASSERT(!parse_http_headers("POST /x HTTP/1.1\r\nContent-Length: abc", bad));
        EXTENSA_ASSERT(!parse_http_headers("POST /x HTTP/1.1\r\nContent-Length: 5\r\nContent-Length: 6", bad));
    }

    // 3. Socketpair tests: Expect: 100-continue, chunked read_http_request, 413 without 100-continue, is_client_disconnected
    {
        socket_t fds[2] = {kInvalidSocket, kInvalidSocket};
        EXTENSA_ASSERT(extensa::compat::create_socket_pair(fds));
        EXTENSA_ASSERT(!is_client_disconnected(fds[0]));

        std::string continue_reply;
        std::thread cli([&]() {
            const std::string h =
                "POST /v1/messages HTTP/1.1\r\n"
                "Content-Length: 13\r\n"
                "Expect: 100-continue\r\n\r\n";
            EXTENSA_ASSERT(extensa::compat::socket_send(fds[1], h.data(), h.size()) ==
                           static_cast<extensa::compat::ssize_t>(h.size()));
            char buf[64]{};
            const extensa::compat::ssize_t n = extensa::compat::socket_recv(fds[1], buf, sizeof(buf), 0);
            if (n > 0) continue_reply.assign(buf, static_cast<size_t>(n));
            const std::string body = "{\"hello\":123}";
            EXTENSA_ASSERT(extensa::compat::socket_send(fds[1], body.data(), body.size()) ==
                           static_cast<extensa::compat::ssize_t>(body.size()));
        });
        HttpRequest req;
        std::string err;
        const auto st = read_http_request(fds[0], req, /*idle_timeout_ms=*/5000, /*max_body_bytes=*/1024, &err);
        cli.join();
        EXTENSA_ASSERT_MSG(st == HttpReadStatus::Ok, err.c_str());
        EXTENSA_ASSERT(continue_reply == "HTTP/1.1 100 Continue\r\n\r\n");
        EXTENSA_ASSERT(req.body == "{\"hello\":123}");
        extensa::compat::close_socket(fds[1]);
        EXTENSA_ASSERT(is_client_disconnected(fds[0]));
        extensa::compat::close_socket(fds[0]);
    }
    {
        // Oversized Content-Length + Expect: 100-continue -> immediate PayloadTooLarge without sending 100 Continue
        socket_t fds[2] = {kInvalidSocket, kInvalidSocket};
        EXTENSA_ASSERT(extensa::compat::create_socket_pair(fds));
        const std::string h =
            "POST /v1/messages HTTP/1.1\r\n"
            "Content-Length: 2048\r\n"
            "Expect: 100-continue\r\n\r\n";
        EXTENSA_ASSERT(extensa::compat::socket_send(fds[1], h.data(), h.size()) ==
                       static_cast<extensa::compat::ssize_t>(h.size()));
        HttpRequest req;
        const auto st = read_http_request(fds[0], req, /*idle_timeout_ms=*/2000, /*max_body_bytes=*/128);
        EXTENSA_ASSERT(st == HttpReadStatus::PayloadTooLarge && req.path == "/v1/messages");
        extensa::compat::close_socket(fds[0]);
        extensa::compat::close_socket(fds[1]);
    }
    {
        // Chunked request streamed in tiny pieces over socketpair
        socket_t fds[2] = {kInvalidSocket, kInvalidSocket};
        EXTENSA_ASSERT(extensa::compat::create_socket_pair(fds));
        std::thread cli([&]() {
            const std::string full =
                "POST /v1/chat/completions HTTP/1.1\r\n"
                "Transfer-Encoding: chunked\r\n\r\n"
                "4\r\n{\"a\"\r\n"
                "3\r\n:1}\r\n"
                "0\r\n\r\n";
            for (size_t i = 0; i < full.size(); i += 5) {
                const size_t n = std::min<size_t>(5, full.size() - i);
                EXTENSA_ASSERT(extensa::compat::socket_send(fds[1], full.data() + i, n) ==
                               static_cast<extensa::compat::ssize_t>(n));
            }
        });
        HttpRequest req;
        const auto st = read_http_request(fds[0], req, /*idle_timeout_ms=*/5000, /*max_body_bytes=*/1024);
        cli.join();
        EXTENSA_ASSERT(st == HttpReadStatus::Ok && req.chunked && req.body == "{\"a\":1}");
        extensa::compat::close_socket(fds[0]);
        extensa::compat::close_socket(fds[1]);
    }

    // 4. StopSequenceFilter::matched() / matched_stop()
    {
        StopSequenceFilter sf({"STOP_B", "STOP_A"});
        EXTENSA_ASSERT(!sf.matched());
        std::string emit;
        EXTENSA_ASSERT(!sf.push("hello ST", emit) && emit == "hello ");
        EXTENSA_ASSERT(sf.push("OP_A world", emit) && emit.empty());
        EXTENSA_ASSERT(sf.matched() && sf.matched_stop() == "STOP_A");
    }

    std::printf("[PASS] http_transport_helpers (chunked, auth Bearer+x-api-key, 100-continue, 413, disconnect, stop_filter)\n");
}


void test_p1_cpu_topology_physical_cores() {
    using namespace extensa::ops;

    // 1. CPU list string parsing
    {
        EXTENSA_ASSERT(parse_cpu_list_string("").empty());
        EXTENSA_ASSERT((parse_cpu_list_string("0") == std::vector<uint32_t>{0}));
        EXTENSA_ASSERT((parse_cpu_list_string("0,8\n") == std::vector<uint32_t>{0, 8}));
        EXTENSA_ASSERT((parse_cpu_list_string("0-5") == std::vector<uint32_t>{0, 1, 2, 3, 4, 5}));
        EXTENSA_ASSERT((parse_cpu_list_string("0, 2-4, 7-8\r\n") == std::vector<uint32_t>{0, 2, 3, 4, 7, 8}));
    }

    // 2. Non-hybrid 8C/16T AMD Ryzen 5700G (sibling pairs (0,8)..(7,15))
    {
        std::vector<std::vector<uint32_t>> sibs(16);
        for (uint32_t c = 0; c < 8; ++c) {
            sibs[c] = {c, c + 8};
            sibs[c + 8] = {c, c + 8};
        }
        const auto plan = build_cpu_topology_plan(16, {}, {}, sibs);
        EXTENSA_ASSERT((plan.physical_cpus == std::vector<uint32_t>{0, 1, 2, 3, 4, 5, 6, 7}));
        EXTENSA_ASSERT(plan.default_threads == 8u);
        EXTENSA_ASSERT(plan.all_cpus.size() == 16u);
        for (uint32_t i = 0; i < 8; ++i) EXTENSA_ASSERT(plan.all_cpus[i] == i);
    }

    // 3. Non-hybrid 8C/16T interleaved SMT (sibling pairs (0,1), (2,3), ..., (14,15))
    {
        std::vector<std::vector<uint32_t>> sibs(16);
        for (uint32_t c = 0; c < 16; c += 2) {
            sibs[c] = {c, c + 1};
            sibs[c + 1] = {c, c + 1};
        }
        const auto plan = build_cpu_topology_plan(16, {}, {}, sibs);
        EXTENSA_ASSERT((plan.physical_cpus == std::vector<uint32_t>{0, 2, 4, 6, 8, 10, 12, 14}));
        EXTENSA_ASSERT(plan.default_threads == 8u);
        EXTENSA_ASSERT(plan.all_cpus.size() == 16u);
    }

    // 4. Non-hybrid 6C/12T Intel i5-10500H (sibling pairs (0,6)..(5,11))
    {
        std::vector<std::vector<uint32_t>> sibs(12);
        for (uint32_t c = 0; c < 6; ++c) {
            sibs[c] = {c, c + 6};
            sibs[c + 6] = {c, c + 6};
        }
        const auto plan = build_cpu_topology_plan(12, {}, {}, sibs);
        EXTENSA_ASSERT((plan.physical_cpus == std::vector<uint32_t>{0, 1, 2, 3, 4, 5}));
        EXTENSA_ASSERT(plan.default_threads == 6u);
        EXTENSA_ASSERT(plan.all_cpus.size() == 12u);
    }

    // 5. Intel hybrid Core Ultra 7 255H (6P + 8E + 2 LP-E, no HT)
    {
        const auto p = parse_cpu_list_string("0-5");
        const auto e = parse_cpu_list_string("6-13");
        std::vector<std::vector<uint32_t>> sibs(16);
        for (uint32_t c = 0; c < 16; ++c) sibs[c] = {c};
        const auto plan = build_cpu_topology_plan(16, p, e, sibs);
        EXTENSA_ASSERT(plan.physical_cpus.size() == 14u);
        EXTENSA_ASSERT(plan.default_threads == 14u);
        EXTENSA_ASSERT(plan.all_cpus.size() == 16u);
        // LP-E cores 14, 15 must appear last (outside physical_cpus)
        EXTENSA_ASSERT(plan.all_cpus[14] == 14u && plan.all_cpus[15] == 15u);
    }

    // 6. Intel hybrid with HT P-cores (8P/16T + 16E = 24 physical, hw=32)
    {
        const auto p = parse_cpu_list_string("0-15");
        const auto e = parse_cpu_list_string("16-31");
        std::vector<std::vector<uint32_t>> sibs(32);
        for (uint32_t c = 0; c < 16; c += 2) {
            sibs[c] = {c, c + 1};
            sibs[c + 1] = {c, c + 1};
        }
        for (uint32_t c = 16; c < 32; ++c) sibs[c] = {c};
        const auto plan = build_cpu_topology_plan(32, p, e, sibs);
        EXTENSA_ASSERT(plan.physical_cpus.size() == 24u);
        EXTENSA_ASSERT(plan.physical_cpus[0] == 0u && plan.physical_cpus[1] == 2u && plan.physical_cpus[7] == 14u);
        EXTENSA_ASSERT(plan.physical_cpus[8] == 16u);
        EXTENSA_ASSERT(plan.default_threads == 16u);  // capped sanely at 16
        EXTENSA_ASSERT(plan.all_cpus.size() == 32u);
    }

    // 7. Non-SMT non-hybrid 8C/8T leaves 1 core OS/CUDA headroom
    {
        std::vector<std::vector<uint32_t>> sibs(8);
        for (uint32_t c = 0; c < 8; ++c) sibs[c] = {c};
        const auto plan = build_cpu_topology_plan(8, {}, {}, sibs);
        EXTENSA_ASSERT(plan.physical_cpus.size() == 8u);
        EXTENSA_ASSERT(plan.default_threads == 7u);
    }

    // 8. Live host discovery & CpuNvfp4Pool default vs explicit override
    {
        const auto live = discover_cpu_topology();
        EXTENSA_ASSERT(live.default_threads >= 1u && live.default_threads <= live.all_cpus.size());
        CpuNvfp4Pool pool;
        pool.init(0);
        EXTENSA_ASSERT(pool.num_threads() == live.default_threads);
        const uint32_t hw = std::max<uint32_t>(1u, std::thread::hardware_concurrency());
        pool.init(hw);
        EXTENSA_ASSERT(pool.num_threads() == hw);
        pool.shutdown();
    }

    std::printf("[PASS] p1_cpu_topology_physical_cores (SMT sibling dedup, hybrid P+E, headroom, override)\n");
}


void test_p1_iouring_timeout_and_pread_fallback() {
    using namespace extensa;

    const std::string tmp_path =
        (std::filesystem::temp_directory_path() /
         ("extensa-test-iouring-fallback-" + std::to_string(compat::current_pid()) + ".bin"))
            .string();
    constexpr size_t kFileBytes = 65536u;
    std::vector<uint8_t> ref(kFileBytes);
    for (size_t i = 0; i < kFileBytes; ++i) {
        ref[i] = static_cast<uint8_t>((i * 131u + 17u) ^ (i >> 5));
    }
    {
        FILE* f = std::fopen(tmp_path.c_str(), "wb");
        EXTENSA_ASSERT(f != nullptr);
        EXTENSA_ASSERT(std::fwrite(ref.data(), 1, ref.size(), f) == ref.size());
        std::fclose(f);
    }

    const char* prev_env = std::getenv("EXTENSA_IOURING_TIMEOUT_MS");
    const std::string saved_env = prev_env ? std::string(prev_env) : std::string();
    const bool had_env = (prev_env != nullptr);
    auto restore_env = [&]() {
        if (had_env) {
            compat::set_env("EXTENSA_IOURING_TIMEOUT_MS", saved_env.c_str());
        } else {
            compat::unset_env("EXTENSA_IOURING_TIMEOUT_MS");
        }
    };

    auto build_requests = [&](std::vector<IoReadReq>& reqs, std::vector<std::vector<uint8_t>>& bufs) {
        // 24 spans (> queue_depth=16) mixing aligned, unaligned, and 4 KiB-boundary-crossing reads
        const std::pair<uint64_t, uint32_t> spans[] = {
            {0, 128},      {13, 128},     {4090, 128},   {4096, 256},
            {8191, 512},   {12000, 128},  {16384, 4096}, {20479, 128},
            {24576, 64},   {28670, 1024}, {32768, 128},  {36000, 777},
            {40950, 200},  {45056, 128},  {49152, 5000}, {55000, 128},
            {57344, 256},  {60000, 128},  {61430, 300},  {62000, 128},
            {63000, 128},  {64000, 512},  {65000, 400},  {65408, 128},
        };
        reqs.clear();
        bufs.clear();
        bufs.resize(std::size(spans));
        for (size_t i = 0; i < std::size(spans); ++i) {
            bufs[i].assign(spans[i].second, 0xA5u);
            reqs.push_back(IoReadReq{0u, spans[i].first, spans[i].second, bufs[i].data()});
        }
    };
    auto verify_buffers = [&](const std::vector<IoReadReq>& reqs, const std::vector<std::vector<uint8_t>>& bufs) {
        for (size_t i = 0; i < reqs.size(); ++i) {
            EXTENSA_ASSERT(std::memcmp(bufs[i].data(), ref.data() + reqs[i].file_offset, reqs[i].nbytes) == 0);
        }
    };

    std::string err;

    // A. Happy path with configured env timeout
    compat::set_env("EXTENSA_IOURING_TIMEOUT_MS", "5000");
    {
        IoUringStore io;
        EXTENSA_ASSERT_MSG(io.init({tmp_path}, 16, /*use_direct_io=*/false, err), err.c_str());
        EXTENSA_ASSERT(io.timeout_ms() == 5000u);
        std::vector<IoReadReq> reqs;
        std::vector<std::vector<uint8_t>> bufs;
        build_requests(reqs, bufs);
        EXTENSA_ASSERT_MSG(io.read_batch(reqs.data(), reqs.size(), err), err.c_str());
        EXTENSA_ASSERT(!io.used_pread_fallback() && io.pread_fallback_events() == 0u);
        verify_buffers(reqs, bufs);
    }

    // B. Timeout -> pread() fallback (buffered) + subsequent calls stay on pread()
    compat::set_env("EXTENSA_IOURING_TIMEOUT_MS", "0");
    {
        IoUringStore io;
        EXTENSA_ASSERT_MSG(io.init({tmp_path}, 16, /*use_direct_io=*/false, err), err.c_str());
        EXTENSA_ASSERT(io.timeout_ms() == 0u);
        std::vector<IoReadReq> reqs;
        std::vector<std::vector<uint8_t>> bufs;
        build_requests(reqs, bufs);
        EXTENSA_ASSERT_MSG(io.read_batch(reqs.data(), reqs.size(), err), err.c_str());
        EXTENSA_ASSERT(io.used_pread_fallback() && io.pread_fallback_events() == 1u);
        verify_buffers(reqs, bufs);

        // Second call uses pread() directly with byte-exact parity
        build_requests(reqs, bufs);
        EXTENSA_ASSERT_MSG(io.read_batch(reqs.data(), reqs.size(), err), err.c_str());
        EXTENSA_ASSERT(io.used_pread_fallback() && io.pread_fallback_events() == 1u);
        verify_buffers(reqs, bufs);
    }

    // C. Timeout -> pread() fallback (O_DIRECT if supported by temp dir, else buffered)
    compat::set_env("EXTENSA_IOURING_TIMEOUT_MS", "0");
    {
        IoUringStore io;
        EXTENSA_ASSERT_MSG(io.init({tmp_path}, 16, /*use_direct_io=*/true, err), err.c_str());
        std::vector<IoReadReq> reqs;
        std::vector<std::vector<uint8_t>> bufs;
        build_requests(reqs, bufs);
        EXTENSA_ASSERT_MSG(io.read_batch(reqs.data(), reqs.size(), err), err.c_str());
        EXTENSA_ASSERT(io.used_pread_fallback() && io.pread_fallback_events() == 1u);
        verify_buffers(reqs, bufs);
    }

#ifndef _WIN32
    // D. Genuine stalled kernel CQE on an empty pipe times out in ~50 ms instead of hanging forever
    compat::set_env("EXTENSA_IOURING_TIMEOUT_MS", "50");
    {
        int pfd[2] = {-1, -1};
        EXTENSA_ASSERT(::pipe(pfd) == 0);
        const std::string fd_path = "/proc/self/fd/" + std::to_string(pfd[0]);
        IoUringStore io;
        if (io.init({fd_path}, 16, /*use_direct_io=*/false, err)) {
            uint8_t dst[16]{};
            IoReadReq req{0u, 0u, 16u, dst};
            const auto t0 = std::chrono::steady_clock::now();
            const bool ok = io.read_batch(&req, 1, err);
            const double elapsed_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            EXTENSA_ASSERT(!ok);  // pipe pread returns ESPIPE after timeout
            EXTENSA_ASSERT(io.used_pread_fallback() && io.pread_fallback_events() == 1u);
            EXTENSA_ASSERT(elapsed_ms >= 30.0 && elapsed_ms < 2000.0);
        }
        ::close(pfd[0]);
        ::close(pfd[1]);
    }
#endif

    restore_env();
    std::filesystem::remove(tmp_path);
    std::printf("[PASS] p1_iouring_timeout_and_pread_fallback (happy path, 0ms fallback buffered+direct, 50ms stalled pipe)\n");
}


#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_p1_ple_cache_layout() {
    using namespace extensa::models::qwen4_moe;

    // Clamping and power-of-2 floor rounding across [0 .. 1024] MiB
    struct Case {
        uint32_t req_mb;
        uint32_t exp_mb;
        uint32_t exp_entries;
        uint32_t exp_shift;
    };
    const Case cases[] = {
        {0, 1, 8192, 51},
        {1, 1, 8192, 51},
        {2, 2, 16384, 50},
        {3, 2, 16384, 50},
        {7, 4, 32768, 49},
        {8, 8, 65536, 48},
        {12, 8, 65536, 48},
        {16, 16, 131072, 47},
        {48, 32, 262144, 46},
        {64, 64, 524288, 45},
        {200, 128, 1048576, 44},
        {256, 256, 2097152, 43},
        {1024, 256, 2097152, 43},
    };
    for (const auto& c : cases) {
        const PleCacheLayout lay = compute_ple_cache_layout(c.req_mb);
        EXTENSA_ASSERT(lay.cache_mb == c.exp_mb);
        EXTENSA_ASSERT(lay.entries == c.exp_entries);
        EXTENSA_ASSERT((lay.entries & (lay.entries - 1u)) == 0u);
        EXTENSA_ASSERT(lay.mask == lay.entries - 1u);
        EXTENSA_ASSERT(lay.hash_shift == c.exp_shift);

        // Verify indexing covers both lower and upper halves of the table (no truncated hash bits!)
        uint32_t upper_hits = 0;
        for (uint64_t gid = 0; gid < 4096u; ++gid) {
            const uint32_t idx = lay.index(gid * 97u + 13u);
            EXTENSA_ASSERT(idx < lay.entries);
            if (idx >= (lay.entries >> 1)) ++upper_hits;
        }
        EXTENSA_ASSERT(upper_hits > 1500u && upper_hits < 2600u);
    }

    // Verify default 8 MiB matches legacy ((gid * golden) >> 48) & 65535 bit-for-bit
    const PleCacheLayout def = compute_ple_cache_layout(PleCacheLayout::kDefaultMb);
    for (uint64_t gid = 0; gid < 10000u; ++gid) {
        const uint32_t legacy = static_cast<uint32_t>((gid * 0x9E3779B97F4A7C15ull) >> 48) & 65535u;
        EXTENSA_ASSERT(def.index(gid) == legacy);
    }

    std::printf("[PASS] p1_ple_cache_layout (power-of-2 rounding 1..256 MiB, full-width hash shift & mask)\n");
}

#endif  // EXTENSA_MODEL_QWEN4_MOE

void test_platform_compat_and_async_store() {
    using namespace extensa;

    // 1. Aligned allocation (4 KiB and 2 MiB)
    void* p4k = compat::aligned_alloc_bytes(4096, 16384);
    EXTENSA_ASSERT(p4k != nullptr && (reinterpret_cast<uintptr_t>(p4k) % 4096u) == 0);
    std::memset(p4k, 0xA5, 16384);
    compat::aligned_free_bytes(p4k);

    void* p2m = compat::aligned_alloc_bytes(2ull << 20, 4ull << 20);
    EXTENSA_ASSERT(p2m != nullptr && (reinterpret_cast<uintptr_t>(p2m) % (2ull << 20)) == 0);
    compat::advise_hugepage(p2m, 4ull << 20);
    compat::aligned_free_bytes(p2m);

    // 2. Host memory and disk space queries
    uint64_t mem_tot = 0, mem_avail = 0, swap_free = 0;
    compat::query_host_mem_bytes(mem_tot, mem_avail, swap_free);
    EXTENSA_ASSERT(mem_tot > 0 && mem_avail > 0);

    const auto tmp_dir = std::filesystem::temp_directory_path();
    uint64_t free_disk = 0;
    EXTENSA_ASSERT(compat::query_free_disk_bytes(tmp_dir.string().c_str(), free_disk));
    EXTENSA_ASSERT(free_disk > 0);

    // 3. IoUringStore (io_uring on Linux, IOCP on Windows): unaligned multi-read batch + EOF tail read
    const auto tmp_file = tmp_dir / "extensa_async_store_test.bin";
    constexpr size_t kFileBytes = 65536u + 333u;  // Deliberately non-sector-aligned EOF!
    std::vector<uint8_t> golden(kFileBytes);
    for (size_t i = 0; i < kFileBytes; ++i) {
        golden[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
    }
    {
        std::ofstream ofs(tmp_file, std::ios::binary | std::ios::trunc);
        EXTENSA_ASSERT(ofs.is_open());
        ofs.write(reinterpret_cast<const char*>(golden.data()), static_cast<std::streamsize>(golden.size()));
        EXTENSA_ASSERT(ofs.good());
    }

    const uint64_t offsets[] = {0u, 17u, 4095u, 4096u, 12345u, 32768u - 64u, kFileBytes - 128u};
    const uint32_t lengths[] = {128u, 256u, 512u, 128u, 1024u, 300u, 128u};
    constexpr size_t kNumReqs = sizeof(offsets) / sizeof(offsets[0]);

    for (bool try_direct : {true, false}) {
        IoUringStore store;
        std::string err;
        EXTENSA_ASSERT_MSG(store.init({tmp_file.string()}, 32, try_direct, err), err.c_str());
        EXTENSA_ASSERT(store.file_count() == 1);

        std::vector<std::vector<uint8_t>> bufs(kNumReqs);
        std::vector<IoReadReq> reqs(kNumReqs);
        for (size_t i = 0; i < kNumReqs; ++i) {
            bufs[i].assign(lengths[i], 0u);
            reqs[i] = IoReadReq{0u, offsets[i], lengths[i], bufs[i].data()};
        }
        EXTENSA_ASSERT_MSG(store.read_batch(reqs.data(), reqs.size(), err), err.c_str());
        for (size_t i = 0; i < kNumReqs; ++i) {
            EXTENSA_ASSERT(std::memcmp(bufs[i].data(), golden.data() + offsets[i], lengths[i]) == 0);
        }
    }

    std::error_code ec;
    std::filesystem::remove(tmp_file, ec);
    std::printf("[PASS] platform_compat_and_async_store (aligned alloc, mem/disk, async batch+EOF parity)\n");
}


void test_mxfp8_shared_expert_gpu() {
    using namespace extensa;
    std::string err;
    DeviceInfo dev;
    EXTENSA_ASSERT_MSG(query_device_info(0, dev, err), err.c_str());

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(64ull << 20, err), err.c_str());

    auto to_bf16 = [](float v) -> uint16_t {
        uint32_t bits;
        std::memcpy(&bits, &v, 4);
        // Round-to-nearest-even BF16
        bits += 0x7FFFu + ((bits >> 16) & 1u);
        return static_cast<uint16_t>(bits >> 16);
    };
    auto from_bf16 = [](uint16_t h) -> float {
        uint32_t bits = static_cast<uint32_t>(h) << 16;
        float v;
        std::memcpy(&v, &bits, 4);
        return v;
    };
    auto compute_rmse = [](const std::vector<float>& a, const std::vector<float>& b, double& rel_rmse) -> double {
        double mse = 0.0, ref_sq = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            mse += d * d;
            ref_sq += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        const double rmse = std::sqrt(mse / std::max<size_t>(1, a.size()));
        rel_rmse = std::sqrt(mse / std::max(ref_sq, 1e-18));
        return rmse;
    };

    ops::BlasContext blas;
    EXTENSA_ASSERT_MSG(blas.init(nullptr, err), err.c_str());

    // 1. Quant/Dequant accuracy: normal vs outlier-heavy rows + all-zero & tiny-magnitude (1e-5) edge blocks
    {
        constexpr uint32_t M = 512, K = 2048;
        std::vector<uint16_t> h_bf16(M * K);
        std::vector<float> h_ref(M * K);
        for (uint32_t r = 0; r < M; ++r) {
            for (uint32_t c = 0; c < K; ++c) {
                // Realistic extreme-outlier row (bulk ~0.0015, outlier 256.0, ratio ~170,000x):
                // pushes bulk weights into E4M3 subnormal/zero underflow under per-row FP8 (min normal = 256/28672 = 0.0089,
                // min subnormal = 0.00112), while Block-32 MXFP8 isolates the outlier to 1 of 64 blocks!
                float v = 0.0015f * std::sin(static_cast<float>(r * 131 + c) * 0.0173f)
                        + 0.0008f * std::cos(static_cast<float>(r * 59 + c * 3) * 0.0291f);
                if (c == ((r * 37u) % K)) v = (r & 1u) ? 256.0f : -256.0f;
                // Edge cases on row 0: block 1 all-zero, block 2 tiny 1e-5 magnitude (tests zero FP16 underflow)
                if (r == 0 && c >= 32u && c < 64u) v = 0.0f;
                if (r == 0 && c >= 64u && c < 96u) v = 1.5e-5f * std::sin(static_cast<float>(c - 64u) * 0.25f + 0.1f);
                const uint16_t b = to_bf16(v);
                h_bf16[r * K + c] = b;
                h_ref[r * K + c] = from_bf16(b);
            }
        }

        arena.reset();
        auto* d_src = static_cast<uint16_t*>(arena.alloc(M * K * 2, 256));
        auto* d_deq_mx = static_cast<uint16_t*>(arena.alloc(M * K * 2, 256));
        auto* d_deq_fp8 = static_cast<uint16_t*>(arena.alloc(M * K * 2, 256));
        ops::MxFp8Matrix mx{nullptr, nullptr, M, K};
        mx.data = static_cast<uint8_t*>(arena.alloc(mx.data_bytes(), 256));
        mx.scales = static_cast<uint8_t*>(arena.alloc(mx.scale_bytes(), 256));
        ops::Fp8Matrix fp8{nullptr, nullptr, M, K};
        fp8.data = static_cast<uint8_t*>(arena.alloc(fp8.data_bytes(), 256));
        fp8.row_scales = static_cast<float*>(arena.alloc(fp8.scale_bytes(), 256));

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_src, h_bf16.data(), M * K * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_mxfp8_block32(d_src, mx.data, mx.scales, M, K, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_src, fp8.data, fp8.row_scales, M, K, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.dequant_mxfp8_to_bf16(mx, d_deq_mx, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.dequant_fp8_to_bf16(fp8, d_deq_fp8, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        std::vector<uint16_t> h_dmx(M * K), h_dfp8(M * K);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_dmx.data(), d_deq_mx, M * K * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_dfp8.data(), d_deq_fp8, M * K * 2, err), err.c_str());

        std::vector<float> f_dmx(M * K), f_dfp8(M * K);
        for (size_t i = 0; i < M * K; ++i) {
            f_dmx[i] = from_bf16(h_dmx[i]);
            f_dfp8[i] = from_bf16(h_dfp8[i]);
        }

        // Verify zero block exact 0.0 and tiny 1e-5 block no underflow
        for (uint32_t c = 32u; c < 64u; ++c) EXTENSA_ASSERT(f_dmx[c] == 0.0f);
        double tiny_err_sq = 0.0, tiny_ref_sq = 0.0;
        for (uint32_t c = 64u; c < 96u; ++c) {
            const double d = f_dmx[c] - h_ref[c];
            tiny_err_sq += d * d;
            tiny_ref_sq += static_cast<double>(h_ref[c]) * h_ref[c];
        }
        const double tiny_rel = std::sqrt(tiny_err_sq / tiny_ref_sq);
        EXTENSA_ASSERT(tiny_rel < 0.06);

        // Compare non-outlier weight RMSE (excluding the single outlier per row, where per-row FP8 loses precision)
        std::vector<float> ref_bg, mx_bg, fp8_bg;
        ref_bg.reserve(M * K);
        mx_bg.reserve(M * K);
        fp8_bg.reserve(M * K);
        for (uint32_t r = 0; r < M; ++r) {
            const uint32_t out_c = (r * 37u) % K;
            for (uint32_t c = 0; c < K; ++c) {
                if (c == out_c) continue;
                ref_bg.push_back(h_ref[r * K + c]);
                mx_bg.push_back(f_dmx[r * K + c]);
                fp8_bg.push_back(f_dfp8[r * K + c]);
            }
        }
        double rel_mx_bg = 0.0, rel_fp8_bg = 0.0;
        const double rmse_mx_bg = compute_rmse(mx_bg, ref_bg, rel_mx_bg);
        const double rmse_fp8_bg = compute_rmse(fp8_bg, ref_bg, rel_fp8_bg);
        double rel_mx_all = 0.0, rel_fp8_all = 0.0;
        (void) compute_rmse(f_dmx, h_ref, rel_mx_all);
        (void) compute_rmse(f_dfp8, h_ref, rel_fp8_all);
        std::printf("[PASS] mxfp8_quant_dequant_outlier (bg_rmse mx=%.5f vs fp8=%.5f [%.2fx better], "
                    "all_rel mx=%.5f vs fp8=%.5f, tiny_blk_rel=%.4f)\n",
                    rmse_mx_bg, rmse_fp8_bg, rmse_fp8_bg / std::max(rmse_mx_bg, 1e-12),
                    rel_mx_all, rel_fp8_all, tiny_rel);
        EXTENSA_ASSERT(rmse_mx_bg * 3.0 < rmse_fp8_bg);
    }

    // 2. Shared Expert Fused Block-32 MXFP8 vs BF16 vs per-row FP8 for B=1, 8, 16 (normal & outlier-heavy)
    //    plus prefill dequant_mxfp8_to_bf16 + gemm_mxfp8_batch parity and dense_bf16 fallback!
    auto prng_f = [](uint32_t seed) -> float {
        // Deterministic centered pseudo-Gaussian in [-1, 1] (sum of 3 hashed uniforms, no harmonic cancellation)
        auto h = [](uint32_t x) -> float {
            x ^= x >> 16; x *= 0x7feb352du;
            x ^= x >> 15; x *= 0x846ca68bu;
            x ^= x >> 16;
            return static_cast<float>(x & 0xFFFFu) * (1.0f / 32768.0f) - 1.0f;
        };
        return (h(seed) + h(seed * 3u + 17u) + h(seed * 7u + 101u)) * (1.0f / 3.0f);
    };
    for (int mode = 0; mode < 2; ++mode) {
        const bool outlier_mode = (mode == 1);
        constexpr uint32_t H = 2048, INTER = 512;
        std::vector<uint16_t> h_g(INTER * H), h_u(INTER * H), h_d(H * INTER), h_eg(H);
        for (uint32_t r = 0; r < INTER; ++r) {
            for (uint32_t c = 0; c < H; ++c) {
                const float base_scale = outlier_mode ? 0.002f : 0.08f;
                const uint32_t idx = r * H + c;
                float vg = base_scale * prng_f(idx + 1u);
                float vu = base_scale * prng_f(idx + 2000003u);
                if (outlier_mode && c == 0u) {
                    vg = (r & 1u) ? 256.0f : -256.0f;
                    vu = (r & 2u) ? 256.0f : -256.0f;
                }
                h_g[idx] = to_bf16(vg);
                h_u[idx] = to_bf16(vu);
            }
        }
        for (uint32_t r = 0; r < H; ++r) {
            for (uint32_t c = 0; c < INTER; ++c) {
                const float base_scale = outlier_mode ? 0.002f : 0.08f;
                const uint32_t idx = r * INTER + c;
                float vd = base_scale * prng_f(idx + 4000037u);
                if (outlier_mode && c == 0u) {
                    vd = (r & 1u) ? 256.0f : -256.0f;
                }
                h_d[idx] = to_bf16(vd);
            }
        }
        for (uint32_t c = 0; c < H; ++c) h_eg[c] = to_bf16(prng_f(c + 9000011u) * 0.5f);

        arena.reset();
        auto* d_g_bf16 = static_cast<uint16_t*>(arena.alloc(INTER * H * 2, 256));
        auto* d_u_bf16 = static_cast<uint16_t*>(arena.alloc(INTER * H * 2, 256));
        auto* d_d_bf16 = static_cast<uint16_t*>(arena.alloc(H * INTER * 2, 256));
        auto* d_eg = static_cast<uint16_t*>(arena.alloc(H * 2, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_g_bf16, h_g.data(), INTER * H * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_u_bf16, h_u.data(), INTER * H * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_d_bf16, h_d.data(), H * INTER * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_eg, h_eg.data(), H * 2, err), err.c_str());

        ops::MxFp8Matrix mxg{nullptr, nullptr, INTER, H}, mxu{nullptr, nullptr, INTER, H}, mxd{nullptr, nullptr, H, INTER};
        mxg.data = static_cast<uint8_t*>(arena.alloc(mxg.data_bytes(), 256));
        mxg.scales = static_cast<uint8_t*>(arena.alloc(mxg.scale_bytes(), 256));
        mxu.data = static_cast<uint8_t*>(arena.alloc(mxu.data_bytes(), 256));
        mxu.scales = static_cast<uint8_t*>(arena.alloc(mxu.scale_bytes(), 256));
        mxd.data = static_cast<uint8_t*>(arena.alloc(mxd.data_bytes(), 256));
        mxd.scales = static_cast<uint8_t*>(arena.alloc(mxd.scale_bytes(), 256));

        ops::Fp8Matrix fpg{nullptr, nullptr, INTER, H}, fpu{nullptr, nullptr, INTER, H}, fpd{nullptr, nullptr, H, INTER};
        fpg.data = static_cast<uint8_t*>(arena.alloc(fpg.data_bytes(), 256));
        fpg.row_scales = static_cast<float*>(arena.alloc(fpg.scale_bytes(), 256));
        fpu.data = static_cast<uint8_t*>(arena.alloc(fpu.data_bytes(), 256));
        fpu.row_scales = static_cast<float*>(arena.alloc(fpu.scale_bytes(), 256));
        fpd.data = static_cast<uint8_t*>(arena.alloc(fpd.data_bytes(), 256));
        fpd.row_scales = static_cast<float*>(arena.alloc(fpd.scale_bytes(), 256));

        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_mxfp8_block32(d_g_bf16, mxg.data, mxg.scales, INTER, H, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_mxfp8_block32(d_u_bf16, mxu.data, mxu.scales, INTER, H, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_mxfp8_block32(d_d_bf16, mxd.data, mxd.scales, H, INTER, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_g_bf16, fpg.data, fpg.row_scales, INTER, H, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_u_bf16, fpu.data, fpu.row_scales, INTER, H, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_d_bf16, fpd.data, fpd.row_scales, H, INTER, err), err.c_str());

        constexpr uint32_t kMaxB = 16;
        auto* d_x = static_cast<float*>(arena.alloc(kMaxB * H * 4, 256));
        auto* d_xf16 = static_cast<uint16_t*>(arena.alloc(kMaxB * H * 2, 256));
        auto* d_if16 = static_cast<uint16_t*>(arena.alloc(kMaxB * INTER * 2, 256));
        auto* d_tg = static_cast<float*>(arena.alloc(kMaxB * INTER * 4, 256));
        auto* d_tu = static_cast<float*>(arena.alloc(kMaxB * INTER * 4, 256));
        auto* d_ti = static_cast<float*>(arena.alloc(kMaxB * INTER * 4, 256));
        auto* d_out_bf16 = static_cast<float*>(arena.alloc(kMaxB * H * 4, 256));
        auto* d_out_mx_ref = static_cast<float*>(arena.alloc(kMaxB * H * 4, 256));
        auto* d_out_mx_fus = static_cast<float*>(arena.alloc(kMaxB * H * 4, 256));
        auto* d_out_fp8 = static_cast<float*>(arena.alloc(kMaxB * H * 4, 256));
        auto* d_out_pf = static_cast<float*>(arena.alloc(kMaxB * H * 4, 256));
        auto* d_gs_ref = static_cast<float*>(arena.alloc(kMaxB * 4, 256));
        auto* d_gs_fus = static_cast<float*>(arena.alloc(kMaxB * 4, 256));
        auto* d_w_deq = static_cast<uint16_t*>(arena.alloc(H * INTER * 2, 256));
        auto* d_x_bf16 = static_cast<uint16_t*>(arena.alloc(kMaxB * H * 2, 256));

        const uint32_t test_batches[3] = {1u, 8u, 16u};
        for (uint32_t B : test_batches) {
            std::vector<float> h_x(B * H);
            for (size_t i = 0; i < h_x.size(); ++i) {
                const uint32_t c = static_cast<uint32_t>(i % H);
                float v = prng_f(static_cast<uint32_t>(i) + B * 100003u + 700001u);
                // Realistic SmoothQuant-style small activation on the outlier weight channel (c==0)
                // and normal activation on the bulk channels.
                if (outlier_mode && c == 0u) v = 1e-4f;
                else if (outlier_mode) v *= 4.0f;
                h_x[i] = v;
            }
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), B * H * 4, err), err.c_str());

            // Unquantized BF16 ground-truth reference
            EXTENSA_ASSERT_MSG(ops::gemv_bf16_batch(d_g_bf16, d_x, d_tg, B, INTER, H, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(ops::gemv_bf16_batch(d_u_bf16, d_x, d_tu, B, INTER, H, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(models::qwen4_moe::kernels::swiglu(d_tg, d_tu, d_ti, B * INTER, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(ops::gemv_bf16_batch(d_d_bf16, d_ti, d_out_bf16, B, H, INTER, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(ops::gemv_bf16_batch(d_eg, d_x, d_gs_ref, B, 1, H, nullptr, err), err.c_str());

            // Block-32 MXFP8 5-kernel W8A32 reference
            EXTENSA_ASSERT_MSG(ops::gemv_mxfp8_batch(mxg, d_x, d_tg, B, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(ops::gemv_mxfp8_batch(mxu, d_x, d_tu, B, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(models::qwen4_moe::kernels::swiglu(d_tg, d_tu, d_ti, B * INTER, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(ops::gemv_mxfp8_batch(mxd, d_ti, d_out_mx_ref, B, nullptr, err), err.c_str());

            // Block-32 MXFP8 fused W8A16 TC (single call for B=1, 8, 16!)
            EXTENSA_ASSERT_MSG(ops::shared_expert_fused_mxfp8_batch(
                mxg, mxu, mxd, d_eg, d_x, d_xf16, d_if16, d_out_mx_fus, d_gs_fus, B, nullptr, err), err.c_str());

            // Per-row FP8 fused comparison (chunked by 8 for B=16)
            for (uint32_t off = 0; off < B; off += 8u) {
                const uint32_t bc = std::min<uint32_t>(8u, B - off);
                EXTENSA_ASSERT_MSG(ops::shared_expert_fused_fp8_batch(
                    fpg, fpu, fpd, d_eg,
                    d_x + static_cast<size_t>(off) * H,
                    d_xf16 + static_cast<size_t>(off) * H,
                    d_if16,
                    d_out_fp8 + static_cast<size_t>(off) * H,
                    d_gs_ref + off, bc, nullptr, err), err.c_str());
            }
            // Recompute d_gs_ref cleanly after FP8 call
            EXTENSA_ASSERT_MSG(ops::gemv_bf16_batch(d_eg, d_x, d_gs_ref, B, 1, H, nullptr, err), err.c_str());

            // Prefill dequant_mxfp8_to_bf16 + cuBLAS BF16 GEMM path
            EXTENSA_ASSERT_MSG(blas.gemm_mxfp8_batch(mxg, d_x, d_tg, B, d_w_deq, d_x_bf16, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(blas.gemm_mxfp8_batch(mxu, d_x, d_tu, B, d_w_deq, d_x_bf16, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(models::qwen4_moe::kernels::swiglu(d_tg, d_tu, d_ti, B * INTER, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(blas.gemm_mxfp8_batch(mxd, d_ti, d_out_pf, B, d_w_deq, d_x_bf16, nullptr, err), err.c_str());

            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

            std::vector<float> h_bf(B * H), h_mxr(B * H), h_mxf(B * H), h_fp8(B * H), h_pf(B * H), h_gr(B), h_gf(B);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_bf.data(), d_out_bf16, B * H * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_mxr.data(), d_out_mx_ref, B * H * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_mxf.data(), d_out_mx_fus, B * H * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_fp8.data(), d_out_fp8, B * H * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_pf.data(), d_out_pf, B * H * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_gr.data(), d_gs_ref, B * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_gf.data(), d_gs_fus, B * 4, err), err.c_str());

            double rel_mx_vs_bf = 0.0, rel_fp8_vs_bf = 0.0, rel_fus_vs_ref = 0.0, rel_pf_vs_ref = 0.0;
            const double rmse_mx = compute_rmse(h_mxf, h_bf, rel_mx_vs_bf);
            const double rmse_fp8 = compute_rmse(h_fp8, h_bf, rel_fp8_vs_bf);
            (void) compute_rmse(h_mxf, h_mxr, rel_fus_vs_ref);
            (void) compute_rmse(h_pf, h_mxr, rel_pf_vs_ref);
            float max_gd = 0.0f;
            for (uint32_t b = 0; b < B; ++b) max_gd = std::max(max_gd, std::fabs(h_gr[b] - h_gf[b]));

            std::printf("[PASS] shared_expert_fused_mxfp8_batch (%s, B=%2u): "
                        "rmse_vs_bf16 mx=%.5f (rel=%.4f) vs fp8=%.5f (rel=%.4f), "
                        "fus_vs_w8a32=%.5f, pf_vs_w8a32=%.5f, gate_diff=%.2e\n",
                        outlier_mode ? "outlier" : "normal ", B,
                        rmse_mx, rel_mx_vs_bf, rmse_fp8, rel_fp8_vs_bf,
                        rel_fus_vs_ref, rel_pf_vs_ref, max_gd);
            EXTENSA_ASSERT(rel_fus_vs_ref < 2e-3);
            EXTENSA_ASSERT(rel_pf_vs_ref < 1.5e-2);
            EXTENSA_ASSERT(max_gd < 1e-3f);
            if (outlier_mode) {
                EXTENSA_ASSERT(rmse_mx * 2.0 < rmse_fp8);
            } else {
                EXTENSA_ASSERT(rel_mx_vs_bf < 0.06);
            }
        }

        // Verify dense_bf16 fallback (bf16_ref != nullptr) for B=16 and prefill dequant
        if (!outlier_mode) {
            ops::MxFp8Matrix bfg{nullptr, nullptr, INTER, H, d_g_bf16};
            ops::MxFp8Matrix bfu{nullptr, nullptr, INTER, H, d_u_bf16};
            ops::MxFp8Matrix bfd{nullptr, nullptr, H, INTER, d_d_bf16};
            EXTENSA_ASSERT_MSG(ops::shared_expert_fused_mxfp8_batch(
                bfg, bfu, bfd, d_eg, d_x, d_xf16, d_if16, d_out_mx_fus, d_gs_fus, 16u, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(blas.gemm_mxfp8_batch(bfg, d_x, d_tg, 16u, d_w_deq, d_x_bf16, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(blas.gemm_mxfp8_batch(bfu, d_x, d_tu, 16u, d_w_deq, d_x_bf16, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(models::qwen4_moe::kernels::swiglu(d_tg, d_tu, d_ti, 16u * INTER, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(blas.gemm_mxfp8_batch(bfd, d_ti, d_out_pf, 16u, d_w_deq, d_x_bf16, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

            std::vector<float> h_bf(16u * H), h_fb(16u * H), h_pf(16u * H);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_bf.data(), d_out_bf16, 16u * H * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_fb.data(), d_out_mx_fus, 16u * H * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_pf.data(), d_out_pf, 16u * H * 4, err), err.c_str());
            double rel_fb = 0.0, rel_pf = 0.0;
            (void) compute_rmse(h_fb, h_bf, rel_fb);
            (void) compute_rmse(h_pf, h_bf, rel_pf);
            std::printf("[PASS] mxfp8_dense_bf16_fallback (B=16, fused_rel=%.5f, prefill_rel=%.5f)\n", rel_fb, rel_pf);
            EXTENSA_ASSERT(rel_fb < 2e-3 && rel_pf < 5e-3);
        }
    }

#ifdef EXTENSA_MODEL_QWEN4_MOE
    // 3. Verify exact +3.75 MiB VRAM calculation in compute_memory_plan
    {
        using S = models::qwen4_moe::Qwen4A3BShape;
        models::qwen4_moe::Qwen4Config cfg{};
        const auto plan = models::qwen4_moe::compute_memory_plan(cfg, dev, 4096u, /*fp8_dense=*/true, /*q4_kv=*/false);
        const uint64_t expected_shared_mxfp8 =
            (static_cast<uint64_t>(S::kNumLayers) * (3ull * S::kSharedInter * S::kHiddenSize) * 33ull) / 32ull;
        const uint64_t expected_shared_fp8 =
            static_cast<uint64_t>(S::kNumLayers) * (3ull * S::kSharedInter * S::kHiddenSize);
        EXTENSA_ASSERT(expected_shared_mxfp8 - expected_shared_fp8 == 3932160ull);  // exact +3.75 MiB
        EXTENSA_ASSERT(plan.dense_vram_bytes > expected_shared_mxfp8);
        std::printf("[PASS] mxfp8_vram_plan (shared_mxfp8=%.2f MiB, delta=+%.2f MiB, dense_vram=%.2f GiB)\n",
                    static_cast<double>(expected_shared_mxfp8) / (1024.0 * 1024.0),
                    static_cast<double>(expected_shared_mxfp8 - expected_shared_fp8) / (1024.0 * 1024.0),
                    static_cast<double>(plan.dense_vram_bytes) / (1024.0 * 1024.0 * 1024.0));
    }
#endif
}

