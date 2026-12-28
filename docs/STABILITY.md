# Stability contract

This page defines what Extensa promises to keep stable from `v1.0.0` on. Anything listed under **Frozen** changes only in a new major version, and only after a deprecation that lasts at least one minor release. Additive changes are allowed in minor releases: new verbs, new flags, new optional request fields, new response or metrics keys. Anything listed under **Experimental** may change in any release.

Clients should ignore JSON keys they do not recognise. Extensa may add keys to any response.

## Frozen at `v1.0.0`

### CLI

These verbs, and the flags listed in the table below, keep their names and meanings. The table is authoritative: flags shown in `extensa --help` that do not appear in this table (such as `--spec-relaxed` and `--deterministic-promotions`) are experimental and listed under **Experimental and unstable**.

| Verb | Frozen flags |
|---|---|
| `inspect <model_dir>` | `--ctx`, `--kv-mode auto\|int8\|int4` |
| `tokenize <model_dir>` | `--prompt`, `--prompt-file`, `--effort` |
| `load-test <model_dir>` | `--lora`, `--lora-scale`, `--lora-allow-unapplied`, `--ctx`, `--kv-mode`, `--buffered-ple`, `--direct-ple` |
| `generate <model_dir>` | `--prompt`, `--prompt-file`, `--prompt-ids-file`, `--image`, `--lora`, `--lora-scale`, `--lora-allow-unapplied`, `--dflash`, `--spec-window`, `--max-tokens`, `--temp`, `--top-p`, `--top-k`, `--rep-penalty`, `--seed`, `--effort`, `--ctx`, `--kv-mode`, `--vram-headroom`, `--ple-cache-mb`, `--buffered-ple`, `--direct-ple`, `--raw`, `--profile`, `--prefix-cache-dir`, `--prefix-cache-disk-mib`, `--json-object`, `--json-schema`, `--expert-profile` |
| `dump-logits <model_dir>` | `--prompt`, `--prompt-file`, `--prompt-ids-file`, `--out`, `--lora`, `--lora-scale`, `--lora-allow-unapplied`, `--ctx`, `--kv-mode`, `--ple-cache-mb`, `--rows-from`, `--prefill-stride` |
| `serve <model_dir>` | `--lora`, `--lora-scale`, `--lora-allow-unapplied`, `--dflash`, `--spec-window`, `--host`, `--port`, `--model-name`, `--api-key-file`, `--cors-origin`, `--idle-sleep`, `--lazy-start`, `--sse-keepalive-ms`, `--temp`, `--top-p`, `--top-k`, `--ctx`, `--kv-mode`, `--vram-headroom`, `--ple-cache-mb`, `--effort`, `--buffered-ple`, `--direct-ple`, `--prefix-cache-dir`, `--prefix-cache-disk-mib` |
| `doctor` | No flags. Diagnostic text can change between releases. |
| `setup` | `--list`, `<agent>` (`pi`, `omp`, `claude-code`, `codex`, `opencode`), `--dry-run`, `--apply`, `--check`, `--uninstall`, `--force`, `--url`, `--model`, `--provider`, `--api-key`, `--ctx`, `--config-path` |
| `--help`, `--version` | |

`--buffered-ple` selects buffered PLE reads and `--direct-ple` selects direct reads. Without an explicit mode, Qwen4 uses buffered reads for RAM-backed experts on hosts with at least 48 GiB total and 32 GiB available RAM. These hosts default to a 256 MiB row cache when eligible. Direct reads use the standard 8 or 64 MiB default. An explicit `--ple-cache-mb` overrides automatic sizing. `dump-logits` retains direct reads by default for fidelity comparisons.

`setup` and `serve` default to a 16,384-token context. Pass the same `--ctx` to both when changing it.

A failed `--dflash` load prints a warning and generation continues without speculation. LoRA loading is strict by default. With `--lora-allow-unapplied`, Extensa warns and skips routed-expert tensors. All remaining targets must validate and merge, and at least one pair must remain.

Also frozen:

- Exit status `0` on success, `2` on a usage error, and non-zero on any other failure.
- `serve` defaults: binds `127.0.0.1:8087`; `--host` takes an IPv4 literal or `localhost`.
- `--effort` levels: `off`/`none`/`disabled`, `minimal`, `low`, `medium`, `high`, `xhigh`/`max`, or a number in `[0, 1]`.
- The `dump-logits` output format: headerless native `float32` (little-endian on every supported platform), one row per token from `--rows-from` onward by default, or one row per [prefill probe](#prefill-fidelity).

Human-readable output on stdout and stderr (progress lines, warnings, `inspect` and `load-test` reports) is not frozen. Do not parse it.

### HTTP API (`serve`)

v1.0.0 is single-client for inference. Concurrent requests queue and the server processes them one at a time.

`--lazy-start` defers model loading until the first inference POST. During that load or a wake after `--idle-sleep`, streaming clients receive early SSE headers and keepalive comments at the configured interval. After headers are sent, errors arrive in the stream. Non-streaming clients receive HTTP 503 on load failure.

| Route | Protocol |
|---|---|
| `POST /v1/chat/completions` | OpenAI Chat Completions, streaming and non-streaming, tools, `response_format` |
| `POST /v1/responses` | OpenAI Responses, streaming and non-streaming |
| `POST /v1/messages` | Anthropic Messages, streaming and non-streaming, tools |
| `POST /v1/messages/count_tokens` | Anthropic token counting |
| `GET /v1/models` | OpenAI model list |
| `GET /health`, `GET /` | Liveness; unauthenticated |
| `GET /metrics` | Runtime state as JSON |

Each protocol route accepts the subset of its upstream request schema that Extensa implements, and returns errors in that protocol's error shape. Auth (`Authorization: Bearer <key>` or `x-api-key: <key>`) applies to every route except `/health`, `/` and `OPTIONS` preflight once `--api-key-file` is given.

### Response keys

`GET /v1/models`: each entry in `data` carries `id`, `object` (`"model"`), `owned_by` (`"extensa"`), `max_model_len`, `kv_vram_cap_pages`, and `capabilities`.

`capabilities` is a versioned object, also present in `/metrics`:

```json
"capabilities": {"version": 1, "kv_vram_cap_pages": 123, "kv_page_tokens": 1024}
```

- `version` is an integer. It increases only when an existing `capabilities` key changes meaning; new keys do not bump it.
- `kv_vram_cap_pages` and `kv_page_tokens` are integers, or `null` while the engine is asleep, unhealthy or not loaded.

`GET /metrics` always carries `status` (`"awake"`, `"sleeping"` or `"error"`), `model`, `max_ctx`, `requests_total`, `kv_vram_cap_pages` and `capabilities`. When `status` is `"awake"` it also carries `cuda_healthy`, `current_pos`, `tokens_processed` and `prefix_cache_hit_ratio` (a number, or `null`). A failed CUDA teardown answers `/metrics` and `/health` with HTTP 503 and `status: "error"`. Every other `/metrics` key (cache counters, spill and pinning figures, speculation statistics) is diagnostic and not frozen.

### Numerical fidelity gate

A release, and any change to numerics, must pass `tools/eval_kld.py` against a BF16 weights + INT8 KV gold run of `dump-logits` on the same prompts:

- mean KL divergence `<= 0.025`, the tool's default `--limit`;
- per-row `p95` and `max` KL reported alongside the mean, so a regression in the tail is visible even when the mean passes.

The threshold and the gold configuration are part of the contract. Tightening the threshold is allowed in a minor release; loosening it is a major change.

## Experimental and unstable

These may change or disappear in any release, with no deprecation period:

- **Every `EXTENSA_*` environment variable.** They are tuning and diagnostic knobs; [ENV.md](ENV.md) lists all of them. Use a frozen CLI flag where one exists.
- **The standalone Vulkan 1.3 backend** (`--vulkan`, `--vulkan-test-only`), **the Intel NPU vision backend** (`--enable-npu-vision`, `EXTENSA_NPU_VISION*`), and **the Vulkan iGPU MoE co-processor** (`--enable-vk-igpu`, `EXTENSA_IGPU*`). All are off by default, and none have GPU CI hardware coverage.
- **`--spec-relaxed TAU[/H]`** (and `EXTENSA_SPEC_RELAXED`). Relaxed acceptance trades exactness for speed: output no longer follows the target distribution exactly, and the flag's syntax and presets may change.
- **`--deterministic-promotions`.** Drains async expert-cache promotions synchronously at fixed boundaries to remove promotion-timing races (the same mechanism `dump-logits` uses); it does not guarantee byte-identical `generate` text, because serving prefill (unless `EXTENSA_DETERMINISTIC_PREFILL=1`), chunked decode and speculative verify GPU kernels use floating-point `atomicAdd` reductions and dynamic VRAM cache sizing can vary across runs. Its semantics may change.
- **`--expert-store`, `--expert-store-path`**, other flags not in the frozen table above, and any flag that only exists for one model.
- **`/metrics` diagnostic keys** beyond those listed above.
- **Performance figures.** Throughput, latency and memory use are not part of the contract.
- **On-disk formats**: the prefix cache, the warm expert profile, the KV spill file and the NPU vision cache. These may be invalidated by any release; Extensa rebuilds them.

### Reserved namespaces

The `extensa.*` name prefix (in request and response JSON, such as an `extensa` extension object or `extensa.`-prefixed fields) and the `X-Extensa-*` HTTP header prefix are reserved for Extensa extensions planned for `v1.1` (DeLaForge). Nothing in `v1.0.0` defines keys in them. Clients must not send fields or headers in these namespaces, because their meaning will be assigned later.

## Prefill fidelity

By default, `dump-logits` runs each token through decode, and the [decode gate](#numerical-fidelity-gate) above (`<= 0.025`) applies to that. Batched prefill is checked against the same full BF16 + INT8 KV decode gold with identical prompt IDs and matching strides, but under its own two-part gate. The 0.025 decode limit is not achievable for prefill on this release, for two measured reasons:

- **W4A4 MoE prefill.** On Blackwell the grouped MoE prefill kernels quantize activations to FP4 as well as weights. This is the largest systematic part of the prefill gap: with FP16 MoE activations the same probe scores 0.034–0.037 instead of about 0.052.
- **A chaotic 51-row metric.** The stride-64 sweep of the gate corpus has 51 rows, and a few rows at 0.1–0.4 dominate the mean. Bit-level arithmetic changes that do not change accuracy (two exact-sum designs that differ only in sub-ULP rounding) moved it between 0.052 and 0.075. Decode at the same 51 positions already scores about 0.031.

The prefill gate is therefore:

1. **Repeatability (exact).** `dump-logits` enables `EXTENSA_DETERMINISTIC_PREFILL` by default, so on an all-VRAM GPU two runs of the probe below must agree to mean KLD `<= 1e-6` against each other. Every row with a prefix of at least 96 tokens must be bitwise identical. The RTX 5090 reference measured 2.8e-8 with 50 of 51 rows identical; the one differing row is the 64-token probe, which runs through chunked decode. Hybrid CPU/GPU expert layouts are exempt because their CPU share is timing-paced.
2. **Accuracy against gold (tolerance).** Mean KLD `<= 0.10`, and at most `0.07` above decode KLD at the same rows (the mean of rows 63, 127, ... in the decode gate's `--per-row-out` file). The RTX 5090 reference measured 0.075 (p95 0.314, max 0.467) against decode 0.031 at the same rows, an excess of 0.044. Report `p95` and `max` alongside the mean.

Both parts are pass/fail only when every check below exits 0. `eval_kld.py` enforces only a mean, so the bitwise and excess checks are separate commands. `dec.f32` is the decode gate's `dump-logits` output, and a row is 248,320 float32 values (993,280 bytes).

```sh
C=tools/suites/kld_gate_corpus.txt
./build/extensa dump-logits M --prompt-file $C --kv-mode int8 --prefill-stride 64 --out pf.f32
./build/extensa dump-logits M --prompt-file $C --kv-mode int8 --prefill-stride 64 --out pf2.f32
# 1. Repeatability: mean KLD, then bitwise rows (row 0 is the 64-token chunked-decode probe).
python3 tools/eval_kld.py pf.f32 pf2.f32 --limit 1e-6
cmp <(tail -c +993281 pf.f32) <(tail -c +993281 pf2.f32)
# 2. Accuracy: absolute mean, then excess over decode at the same rows (gold rows 63, 127, ...).
python3 tools/eval_kld.py gold.f32 dec.f32 --per-row-out dec_rows.txt
python3 tools/eval_kld.py gold.f32 pf.f32 --gold-stride 64 --limit 0.10 --per-row-out pf_rows.txt
python3 -c 'import sys; d=[float(x) for x in open("dec_rows.txt")][63::64]; p=[float(x) for x in open("pf_rows.txt")]
e=sum(p)/len(p)-sum(d[:len(p)])/len(p); print(f"prefill excess over decode {e:.4f}"); sys.exit(e > 0.07)'
```

The determinism guarantee applies specifically to `dump-logits` all-VRAM batched prefill. Hybrid execution, decode and speculative verification can vary across runs.

These are the v1.0.0 baselines. Like the decode gate, tightening them is allowed in a minor release and loosening them is a major change. Serving keeps float-atomic MoE prefill by default because the exact sum costs about 13% prefill throughput. The exact path rounds each routed-expert contribution to a multiple of 2^-26 before an order-independent fixed-point sum, and falls back to float atomics for split tails under 64 tokens and for NaN, Inf or contributions of magnitude 2^15 or more. Its results therefore differ from the default path by that rounding as well as by summation order.

With `--rows-from R` (default 0) and `--prefill-stride N` (N >= 1), each probe resets sequence state and prefills from token zero without prefix cache reuse. It writes the last row at prefix lengths R+N, R+2N, ... up to the prompt length. Pass `--gold-offset R` to select zero-based gold rows R+N-1, R+2N-1, and so on. The candidate must contain exactly one row per selected gold row.

Prefixes shorter than 96 tokens use chunked decode, including the first probe above. Longer prefixes use GPU prefill when the engine's memory and expert layout permit it.
