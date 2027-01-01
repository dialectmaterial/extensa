#include "extensa/core/assert.hpp"
#include "extensa/kit/spec_lookup.hpp"

#include <atomic>
#include <cstdio>
#include <numeric>
#include <thread>
#include <vector>

namespace {

using extensa::kit::CrossRequestSuffixCache;

std::vector<int32_t> iota_tokens(int32_t first, size_t n) {
    std::vector<int32_t> v(n);
    std::iota(v.begin(), v.end(), first);
    return v;
}

std::vector<int32_t> propose(CrossRequestSuffixCache& cache, uint32_t group, const std::vector<int32_t>& ctx,
                             uint32_t max_out = 16u, int32_t eos = -1, int32_t eot = -1) {
    int32_t out[64]{};
    const auto p = cache.propose_for_group(group, ctx.data(), ctx.size(), out, max_out, eos, eot);
    EXTENSA_ASSERT(p.count <= max_out);
    return {out, out + p.count};
}

}  // namespace

void test_spec_rl_suffix() {
    // 1. n=8 sibling rollouts share a boilerplate span recorded one token at a time,
    //    interleaved across slots (the way a batched decoder commits tokens).
    {
        CrossRequestSuffixCache cache;
        cache.set_enabled_override(1);
        const auto boiler = iota_tokens(1000, 40);  // e.g. a shared function header
        constexpr uint32_t kSlots = 8u;
        // Slots 0..6 emit a unique prefix, then the boilerplate; slot 7 is still behind.
        for (uint32_t slot = 0; slot + 1u < kSlots; ++slot) {
            const int32_t head = static_cast<int32_t>(5000 + slot);
            cache.record_group_tokens(1u, slot, &head, 1u);
        }
        for (size_t i = 0; i < boiler.size(); ++i) {
            for (uint32_t slot = 0; slot + 1u < kSlots; ++slot) {
                cache.record_group_tokens(1u, slot, &boiler[i], 1u);
            }
        }
        // Slot 7 has emitted the first 10 tokens of the span: the group proposes the rest.
        std::vector<int32_t> ctx = {77, 78};
        ctx.insert(ctx.end(), boiler.begin(), boiler.begin() + 10);
        cache.record_group_tokens(1u, 7u, ctx.data(), ctx.size());
        auto got = propose(cache, 1u, ctx, 16u);
        EXTENSA_ASSERT(got.size() == 16u);
        for (size_t i = 0; i < got.size(); ++i) EXTENSA_ASSERT(got[i] == boiler[10 + i]);
        // Window-4 matches work too (short context).
        const std::vector<int32_t> short_ctx(boiler.begin() + 20, boiler.begin() + 24);
        got = propose(cache, 1u, short_ctx, 4u);
        EXTENSA_ASSERT(got == std::vector<int32_t>(boiler.begin() + 24, boiler.begin() + 28));
        // Proposal metadata.
        int32_t out[8]{};
        const auto p = cache.propose_for_group(1u, ctx.data(), ctx.size(), out, 8u);
        EXTENSA_ASSERT(p.count == 8u && p.match_len >= 10u && p.window_idx == 0);
        EXTENSA_ASSERT(p.token_prob > 0.0f && p.expected_accepted > 0.0f);

        // No cross-group bleed: group 2 falls back to the (empty) global ring.
        EXTENSA_ASSERT(propose(cache, 2u, ctx).empty());
        // Group tokens never reach the global ring.
        EXTENSA_ASSERT(cache.total_recorded() == 0u);
        int32_t g_out[8]{};
        EXTENSA_ASSERT(cache.propose(ctx.data(), ctx.size(), g_out, 8u).count == 0u);

        // clear_group reclaims the table.
        cache.clear_group(1u);
        EXTENSA_ASSERT(propose(cache, 1u, ctx).empty());
        cache.clear_group(1u);  // idempotent
    }

    // 2. Slot boundaries: interleaved slots never stitch, sentinels cut chains.
    {
        CrossRequestSuffixCache cache;
        cache.set_enabled_override(1);
        const auto a = iota_tokens(100, 6);  // slot 0
        const auto b = iota_tokens(200, 6);  // slot 1
        for (size_t i = 0; i < a.size(); ++i) {
            cache.record_group_tokens(3u, 0u, &a[i], 1u);
            cache.record_group_tokens(3u, 1u, &b[i], 1u);
        }
        // a's last four tokens are followed by nothing in slot 0, even though b's tokens
        // were written right after them in the ring.
        EXTENSA_ASSERT(propose(cache, 3u, {102, 103, 104, 105}).empty());
        EXTENSA_ASSERT(propose(cache, 3u, {100, 101, 102, 103}) == std::vector<int32_t>({104, 105}));
        EXTENSA_ASSERT(propose(cache, 3u, {200, 201, 202, 203}) == std::vector<int32_t>({204, 205}));
        // A context mixing two slots matches neither.
        EXTENSA_ASSERT(propose(cache, 3u, {100, 200, 101, 201}).empty());

        // Explicit sentinel inside one slot's stream.
        const std::vector<int32_t> cut = {300, 301, 302, 303, CrossRequestSuffixCache::kSentinel, 304, 305, 306};
        cache.record_group_tokens(3u, 2u, cut.data(), cut.size());
        EXTENSA_ASSERT(propose(cache, 3u, {300, 301, 302, 303}).empty());
        EXTENSA_ASSERT(propose(cache, 3u, {300, 301, 302}).empty());  // shorter than window 4

        // Continuation across calls of the same slot is preserved.
        const std::vector<int32_t> tail = {307, 308};
        cache.record_group_tokens(3u, 2u, tail.data(), tail.size());
        EXTENSA_ASSERT(propose(cache, 3u, {304, 305, 306, 307}) == std::vector<int32_t>({308}));
    }

    // 3. EOS/EOT truncation, max_out and longest-match selection.
    {
        CrossRequestSuffixCache cache;
        cache.set_enabled_override(1);
        constexpr int32_t kEos = 9001, kEot = 9002;
        const std::vector<int32_t> s0 = {1, 2, 3, 4, 50, 51, kEos, 52, 53};
        const std::vector<int32_t> s1 = {9, 9, 1, 2, 3, 4, 60, kEot, 61};
        cache.record_group_tokens(4u, 0u, s0.data(), s0.size());
        cache.record_group_tokens(4u, 1u, s1.data(), s1.size());
        EXTENSA_ASSERT(propose(cache, 4u, {1, 2, 3, 4}, 16u, kEos, kEot).size() <= 2u);
        const auto longer = propose(cache, 4u, {9, 9, 1, 2, 3, 4}, 16u, kEos, kEot);
        EXTENSA_ASSERT(longer == std::vector<int32_t>({60}));
        EXTENSA_ASSERT(propose(cache, 4u, {7, 1, 2, 3, 4}, 16u, kEos, kEot) == std::vector<int32_t>({60}) ||
                       propose(cache, 4u, {7, 1, 2, 3, 4}, 16u, kEos, kEot) == std::vector<int32_t>({50, 51}));
        EXTENSA_ASSERT(propose(cache, 4u, {8, 0, 1, 2, 3, 4, 50}, 16u, kEos, kEot) == std::vector<int32_t>({51}));
        EXTENSA_ASSERT(propose(cache, 4u, {9, 9, 1, 2, 3, 4}, 0u, kEos, kEot).empty());
        // Without EOS ids the stream continues past them.
        EXTENSA_ASSERT(propose(cache, 4u, {2, 3, 4, 50, 51}, 2u) == std::vector<int32_t>({kEos, 52}));
    }

    // 4. Global fallback, group 0 routing, disabled cache.
    {
        CrossRequestSuffixCache cache;
        cache.set_enabled_override(1);
        const auto global = iota_tokens(7000, 64);
        cache.record_group_tokens(0u, 0u, global.data(), global.size());  // group 0 -> global ring
        EXTENSA_ASSERT(cache.total_recorded() > 0u);
        const std::vector<int32_t> ctx(global.begin() + 8, global.begin() + 24);
        const auto fallback = propose(cache, 11u, ctx, 4u);
        EXTENSA_ASSERT(fallback == std::vector<int32_t>(global.begin() + 24, global.begin() + 28));
        EXTENSA_ASSERT(propose(cache, 0u, ctx, 4u) == fallback);

        CrossRequestSuffixCache off;
        off.set_enabled_override(0);
        off.record_group_tokens(1u, 0u, global.data(), global.size());
        EXTENSA_ASSERT(propose(off, 1u, ctx).empty());
        // Null / empty inputs are no-ops.
        cache.record_group_tokens(5u, 0u, nullptr, 4u);
        cache.record_group_tokens(5u, 0u, global.data(), 0u);
        EXTENSA_ASSERT(cache.propose_for_group(5u, nullptr, 8u, nullptr, 4u).count == 0u);

        // clear() drops group tables too.
        cache.record_group_tokens(6u, 0u, global.data(), 16u);
        EXTENSA_ASSERT(!propose(cache, 6u, {7000, 7001, 7002, 7003}).empty());
        cache.clear();
        EXTENSA_ASSERT(propose(cache, 6u, {7000, 7001, 7002, 7003}).empty());
    }

    // 5. Bounded group LRU and ring wrap-around.
    {
        CrossRequestSuffixCache cache;
        cache.set_enabled_override(1);
        const auto span = iota_tokens(1, 12);
        for (uint32_t g = 1; g <= 64u; ++g) cache.record_group_tokens(g, 0u, span.data(), span.size());
        // Touch group 1 so group 2 is the least recently used.
        EXTENSA_ASSERT(!propose(cache, 1u, {1, 2, 3, 4}).empty());
        cache.record_group_tokens(65u, 0u, span.data(), span.size());
        EXTENSA_ASSERT(propose(cache, 2u, {1, 2, 3, 4}).empty());
        EXTENSA_ASSERT(!propose(cache, 1u, {1, 2, 3, 4}).empty());
        EXTENSA_ASSERT(!propose(cache, 3u, {1, 2, 3, 4}).empty());
        EXTENSA_ASSERT(!propose(cache, 65u, {1, 2, 3, 4}).empty());

        // Overwrite a group's ring several times: old spans age out, recent ones match.
        const auto old_span = iota_tokens(40000, 16);
        cache.record_group_tokens(70u, 0u, old_span.data(), old_span.size());
        const auto filler = iota_tokens(100000, 3 * 4096);
        cache.record_group_tokens(70u, 1u, filler.data(), filler.size());
        EXTENSA_ASSERT(propose(cache, 70u, {40000, 40001, 40002, 40003}).empty());
        const std::vector<int32_t> recent(filler.end() - 20, filler.end() - 16);
        EXTENSA_ASSERT(propose(cache, 70u, recent, 4u) ==
                       std::vector<int32_t>(filler.end() - 16, filler.end() - 12));
    }

    // 6. Concurrent recording and proposing from many threads.
    {
        CrossRequestSuffixCache cache;
        cache.set_enabled_override(1);
        std::atomic<uint64_t> proposals{0}, bleed{0};
        std::vector<std::thread> pool;
        for (uint32_t t = 0; t < 8u; ++t) {
            pool.emplace_back([&, t] {
                const uint32_t group = 1u + (t & 1u);
                const int32_t base = group == 1u ? 10000 : 20000;
                const auto span = iota_tokens(base, 64);
                int32_t out[16]{};
                for (int iter = 0; iter < 300; ++iter) {
                    const size_t at = static_cast<size_t>(iter) % 56u;
                    cache.record_group_tokens(group, t, &span[at], 8u);
                    const auto p = cache.propose_for_group(group, &span[at], 8u, out, 16u);
                    proposals += p.count ? 1u : 0u;
                    for (uint32_t i = 0; i < p.count; ++i) {
                        if (out[i] < base || out[i] >= base + 64) ++bleed;
                    }
                    if (iter % 97 == 0) cache.clear_group(group);
                }
            });
        }
        for (auto& th : pool) th.join();
        EXTENSA_ASSERT(bleed.load() == 0u);
        EXTENSA_ASSERT(proposals.load() > 0u);
        std::printf("[PASS] spec_rl_suffix (n=8 shared spans, slot/group isolation, EOS cut, LRU 64, "
                    "%llu concurrent proposals)\n",
                    static_cast<unsigned long long>(proposals.load()));
    }
}
