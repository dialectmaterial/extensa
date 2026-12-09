#!/usr/bin/env python3
"""Interleaved A/B/B/A benchmark judge for Extensa (dev-only, stdlib-only).

Runs paired interleaved (A, B, B, A) benchmarks of two `extensa` binaries (or A/A
noise-floor runs via --aa) with GPU idle/thermal cooldown checks, parses per-stage
prefill and decode timings + pinned host RAM, computes paired B - A median/min/max
deltas (canceling linear thermal drift), and enforces optional kill-line exit codes.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple


DEFAULT_MODEL = os.path.expanduser("~/.local/share/models/qwen4-35b-a3b-nvfp4")

# Regexes matching Extensa stderr telemetry (src/main.cpp, engine_prefill.cpp, weights.cpp)
RE_PREFILL = re.compile(
    r"\[extensa\]\s+prefill:\s+(\d+)\s+tok\s+in\s+([0-9.]+)s\s+\(([0-9.]+)\s+tok/s"
)
RE_PREFILL_GPU = re.compile(
    r"\[prefill-gpu\s+B=(\d+)\s+borrow=(\d+)\s+streamed=([0-9.]+)GB([^\]]*)\]\s+"
    r"setup=([0-9.]+)ms\s+pref=([0-9.]+)ms\s+ple=([0-9.]+)ms\s+hc=([0-9.]+)ms\s+"
    r"gdn=([0-9.]+)ms\s+qsa=([0-9.]+)ms\s+moe=([0-9.]+)ms\s+restore=([0-9.]+)ms"
)
RE_DECODE = re.compile(
    r"\[extensa\]\s+decode:\s+(\d+)\s+tok\s+in\s+([0-9.]+)s\s+\(([0-9.]+)\s+tok/s"
)
RE_DFLASH_ROUND = re.compile(
    r"\[dflash2\s+ms/round\]\s+draft=([0-9.]+)\s+verify=([0-9.]+)\s+"
    r"rollback=([0-9.]+)\s+commit=([0-9.]+)\s+total=([0-9.]+)"
)
RE_VERIFY_ROUND = re.compile(
    r"\[verify\s+ms/round\]\s+hc=([0-9.]+)\s+gdn=([0-9.]+)\s+qsa=([0-9.]+)\s+"
    r"moe_all=([0-9.]+)\s+lm_head=([0-9.]+)\s+ple_gpu=([0-9.]+)\s+miss_cpu=([0-9.]+)"
)
RE_PARTIAL_PIN = re.compile(
    r"partial 2 MiB THP expert pin active:\s+([0-9.]+)\s*/\s*([0-9.]+)\s+GiB\s+pinned"
)
RE_PARTIAL_PIN_NOTE = re.compile(
    r"using partial 2 MiB THP pinning \(([0-9.]+)\s+GiB\s*/\s*([0-9.]+)\s+GiB\s+pinned"
)
RE_PAGEABLE_NOTE = re.compile(r"using laptop-safe pageable THP expert arena")

STAGE_KEYS = ("setup", "pref", "ple", "hc", "gdn", "qsa", "moe", "restore")


@dataclass
class RunMetrics:
    label: str
    run_idx: int
    exit_code: int = 0
    wall_sec: float = 0.0
    gpu_temp_pre_c: Optional[int] = None
    gpu_mem_pre_mib: Optional[int] = None
    prefill_tokens: int = 0
    prefill_wall_ms: Optional[float] = None
    prefill_tok_s: Optional[float] = None
    prefill_stage_sum_ms: Optional[float] = None
    prefill_stage_tok_s: Optional[float] = None
    stages_ms: Dict[str, float] = field(default_factory=dict)
    streamed_gb: float = 0.0
    pageable_flag: bool = False
    decode_tokens: int = 0
    decode_wall_ms: Optional[float] = None
    decode_tok_s: Optional[float] = None
    dflash_total_ms: Optional[float] = None
    verify_lm_head_ms: Optional[float] = None
    pinned_gib: Optional[float] = None
    pinned_total_gib: Optional[float] = None
    pin_status: str = "full"

    def effective_prefill_ms(self) -> Optional[float]:
        if self.prefill_stage_sum_ms is not None and self.prefill_stage_sum_ms > 0.0:
            return self.prefill_stage_sum_ms
        return self.prefill_wall_ms

    def get_metric(self, name: str) -> Optional[float]:
        if name == "prefill_total_ms":
            return self.effective_prefill_ms()
        if name == "prefill_wall_ms":
            return self.prefill_wall_ms
        if name == "prefill_tok_s":
            return self.prefill_stage_tok_s if self.prefill_stage_tok_s is not None else self.prefill_tok_s
        if name == "decode_tok_s":
            return self.decode_tok_s
        if name == "dflash_total_ms":
            return self.dflash_total_ms
        if name == "verify_lm_head_ms":
            return self.verify_lm_head_ms
        if name == "pinned_gib":
            return self.pinned_gib
        key = name[:-3] if name.endswith("_ms") else name
        if key in self.stages_ms:
            return self.stages_ms[key]
        return None


def parse_extensa_output(stderr_text: str, label: str = "A", run_idx: int = 0) -> RunMetrics:
    m = RunMetrics(label=label, run_idx=run_idx)

    pf = RE_PREFILL.search(stderr_text)
    if pf:
        m.prefill_tokens = int(pf.group(1))
        m.prefill_wall_ms = float(pf.group(2)) * 1000.0
        m.prefill_tok_s = float(pf.group(3))

    stage_totals: Dict[str, float] = {k: 0.0 for k in STAGE_KEYS}
    gpu_matches = list(RE_PREFILL_GPU.finditer(stderr_text))
    if gpu_matches:
        for gm in gpu_matches:
            m.streamed_gb += float(gm.group(3))
            if "pageable" in gm.group(4):
                m.pageable_flag = True
            vals = [float(gm.group(i)) for i in range(5, 13)]
            for k, v in zip(STAGE_KEYS, vals):
                stage_totals[k] += v
        m.stages_ms = stage_totals
        m.prefill_stage_sum_ms = sum(stage_totals.values())
        if m.prefill_tokens > 0 and m.prefill_stage_sum_ms > 0.0:
            m.prefill_stage_tok_s = m.prefill_tokens / (m.prefill_stage_sum_ms / 1000.0)

    dec = RE_DECODE.search(stderr_text)
    if dec:
        m.decode_tokens = int(dec.group(1))
        m.decode_wall_ms = float(dec.group(2)) * 1000.0
        m.decode_tok_s = float(dec.group(3))

    df = RE_DFLASH_ROUND.search(stderr_text)
    if df:
        m.dflash_total_ms = float(df.group(5))

    vf = RE_VERIFY_ROUND.search(stderr_text)
    if vf:
        m.verify_lm_head_ms = float(vf.group(5))

    pm = RE_PARTIAL_PIN.search(stderr_text) or RE_PARTIAL_PIN_NOTE.search(stderr_text)
    if pm:
        m.pinned_gib = float(pm.group(1))
        m.pinned_total_gib = float(pm.group(2))
        m.pin_status = f"{m.pinned_gib:.2f}/{m.pinned_total_gib:.2f} GiB"
    elif RE_PAGEABLE_NOTE.search(stderr_text) or m.pageable_flag:
        m.pinned_gib = 0.0
        m.pin_status = "pageable (0.00 GiB)"
    else:
        m.pin_status = "full"

    return m


def query_gpu_state() -> Tuple[Optional[int], Optional[int], List[str]]:
    """Return (temp_c, mem_used_mib, compute_pids) via nvidia-smi."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        first = out.splitlines()[0].split(",")
        temp_c = int(first[0].strip())
        mem_mib = int(first[1].strip())
    except Exception:
        return None, None, []

    pids: List[str] = []
    try:
        pout = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name",
                "--format=csv,noheader",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        for line in pout.splitlines():
            s = line.strip()
            if s:
                pids.append(s)
    except Exception:
        pass
    return temp_c, mem_mib, pids


def wait_for_gpu_ready(
    max_temp_c: int,
    max_mem_mib: int,
    timeout_s: float,
    min_pause_s: float,
) -> Tuple[Optional[int], Optional[int]]:
    if min_pause_s > 0.0:
        time.sleep(min_pause_s)
    deadline = time.monotonic() + max(timeout_s, 1.0)
    last_temp: Optional[int] = None
    last_mem: Optional[int] = None
    warned = False
    while True:
        temp_c, mem_mib, pids = query_gpu_state()
        last_temp, last_mem = temp_c, mem_mib
        if temp_c is None:
            return None, None
        temp_ok = temp_c <= max_temp_c
        mem_ok = (mem_mib is None or mem_mib <= max_mem_mib) and len(pids) == 0
        if temp_ok and mem_ok:
            return temp_c, mem_mib
        if time.monotonic() >= deadline:
            print(
                f"[bench_ab] warning: cooldown timeout reached "
                f"(temp={temp_c}C, mem={mem_mib}MiB, apps={pids}); proceeding",
                file=sys.stderr,
            )
            return temp_c, mem_mib
        if not warned:
            print(
                f"[bench_ab] waiting for GPU cooldown/idle "
                f"(temp={temp_c}C <= {max_temp_c}C, mem={mem_mib}MiB <= {max_mem_mib}MiB, apps={len(pids)})...",
                file=sys.stderr,
            )
            warned = True
        time.sleep(2.0)


def parse_env_overrides(items: List[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"invalid env override '{item}' (expected KEY=VAL)")
        k, v = item.split("=", 1)
        out[k] = v
    return out


def build_command(bin_path: str, args: argparse.Namespace) -> List[str]:
    cmd = [bin_path, "generate", args.model]
    if args.dflash:
        cmd += ["--dflash", args.dflash]
    if args.prompt_ids_file:
        cmd += ["--prompt-ids-file", args.prompt_ids_file]
    elif args.prompt is not None:
        cmd += ["--prompt", args.prompt]
    else:
        cmd += ["--prompt-file", args.prompt_file]
    cmd += [
        "--kv-mode",
        args.kv_mode,
        "--ctx",
        str(args.ctx),
        "--effort",
        args.effort,
        "--temp",
        str(args.temp),
        "--max-tokens",
        str(args.max_tokens),
        "--seed",
        str(args.seed),
        "--profile",
    ]
    if args.extra_args:
        cmd += shlex.split(args.extra_args)
    return cmd


def run_once(
    label: str,
    run_idx: int,
    bin_path: str,
    args: argparse.Namespace,
    env_extra: Dict[str, str],
) -> RunMetrics:
    temp_pre, mem_pre = (None, None)
    if not args.no_gpu_wait:
        temp_pre, mem_pre = wait_for_gpu_ready(
            args.max_gpu_temp,
            args.max_gpu_mem_mib,
            args.cooldown_timeout_s,
            args.cooldown_sec if run_idx > 0 else 0.0,
        )

    env = os.environ.copy()
    if args.cuda_lib_dir and os.path.isdir(args.cuda_lib_dir):
        cur_ld = env.get("LD_LIBRARY_PATH", "")
        parts = [p for p in cur_ld.split(":") if p]
        if args.cuda_lib_dir not in parts:
            env["LD_LIBRARY_PATH"] = f"{args.cuda_lib_dir}:{cur_ld}" if cur_ld else args.cuda_lib_dir
    env.update(env_extra)

    cmd = build_command(bin_path, args)
    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    wall = time.monotonic() - t0
    metrics = parse_extensa_output(proc.stderr, label=label, run_idx=run_idx)
    metrics.exit_code = proc.returncode
    metrics.wall_sec = wall
    metrics.gpu_temp_pre_c = temp_pre
    metrics.gpu_mem_pre_mib = mem_pre
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.splitlines()[-15:])
        raise RuntimeError(f"run {run_idx} ({label}) failed with exit code {proc.returncode}:\n{tail}")
    return metrics


def pair_abba_runs(runs: List[RunMetrics]) -> List[Tuple[RunMetrics, RunMetrics]]:
    """Pair interleaved [A1, B1, B2, A2, ...] quads into [(A1, B1), (A2, B2), ...].

    In each ABBA quad, (B1 - A1) and (B2 - A2) have opposite linear time-drift signs
    (+dt and -dt), so their average/median cancels linear thermal or cache drift.
    """
    if len(runs) % 4 != 0:
        raise ValueError(f"expected a multiple of 4 ABBA runs, got {len(runs)}")
    pairs: List[Tuple[RunMetrics, RunMetrics]] = []
    for base in range(0, len(runs), 4):
        a1, b1, b2, a2 = runs[base : base + 4]
        if a1.label != "A" or b1.label != "B" or b2.label != "B" or a2.label != "A":
            raise ValueError(
                f"expected ABBA quad at index {base}, got {[r.label for r in (a1, b1, b2, a2)]}"
            )
        pairs.append((a1, b1))
        pairs.append((a2, b2))
    return pairs


def summarize_paired_metric(
    pairs: List[Tuple[RunMetrics, RunMetrics]],
    metric_name: str,
) -> Optional[Dict[str, float]]:
    a_vals: List[float] = []
    b_vals: List[float] = []
    deltas: List[float] = []
    pct_deltas: List[float] = []
    for a_run, b_run in pairs:
        av = a_run.get_metric(metric_name)
        bv = b_run.get_metric(metric_name)
        if av is None or bv is None:
            continue
        a_vals.append(av)
        b_vals.append(bv)
        d = bv - av
        deltas.append(d)
        if av != 0.0:
            pct_deltas.append(100.0 * d / av)
    if not deltas:
        return None
    return {
        "n_pairs": float(len(deltas)),
        "a_med": statistics.median(a_vals),
        "b_med": statistics.median(b_vals),
        "delta_med": statistics.median(deltas),
        "delta_mean": statistics.mean(deltas),
        "delta_min": min(deltas),
        "delta_max": max(deltas),
        "abs_delta_med": statistics.median(abs(d) for d in deltas),
        "abs_delta_max": max(abs(d) for d in deltas),
        "pct_med": statistics.median(pct_deltas) if pct_deltas else 0.0,
    }


def format_report(
    pairs: List[Tuple[RunMetrics, RunMetrics]],
    runs: List[RunMetrics],
    aa_mode: bool,
) -> Tuple[str, Dict[str, Dict[str, float]]]:
    lines: List[str] = []
    header = "A/A Noise Floor Report (Interleaved A, A, A, A)" if aa_mode else "Interleaved A/B/B/A Paired Report"
    lines.append(f"\n=== {header} ({len(pairs)} pairs, {len(runs)} runs) ===")
    lines.append("Per-run summary:")
    for r in runs:
        pf_ms = r.effective_prefill_ms()
        pf_str = f"{pf_ms:7.1f}ms" if pf_ms is not None else "    n/a"
        pft_str = f"{r.get_metric('prefill_tok_s'):7.1f}" if r.get_metric("prefill_tok_s") is not None else "    n/a"
        dec_str = f"{r.decode_tok_s:6.2f}" if r.decode_tok_s is not None else "   n/a"
        t_str = f"{r.gpu_temp_pre_c}C" if r.gpu_temp_pre_c is not None else "n/a"
        lines.append(
            f"  #{r.run_idx:02d} [{r.label}] prefill={pf_str} ({pft_str} tok/s) "
            f"decode={dec_str} tok/s | pin={r.pin_status} | pre_temp={t_str}"
        )

    # Check for pinning drift between A and B
    pin_warnings: List[str] = []
    for idx, (ar, br) in enumerate(pairs):
        if ar.pinned_gib is not None and br.pinned_gib is not None:
            if abs(ar.pinned_gib - br.pinned_gib) > 0.5:
                pin_warnings.append(
                    f"pair {idx}: pinned GiB drifted ({ar.pinned_gib:.2f} vs {br.pinned_gib:.2f} GiB)"
                )
        elif (ar.pinned_gib is None) != (br.pinned_gib is None):
            pin_warnings.append(f"pair {idx}: pin mode changed ({ar.pin_status} vs {br.pin_status})")
    for w in pin_warnings:
        lines.append(f"  WARNING: {w}")

    metrics_spec = [
        ("prefill_total_ms", "prefill_total", "ms"),
        ("ple", "ple", "ms"),
        ("hc", "hc", "ms"),
        ("gdn", "gdn", "ms"),
        ("qsa", "qsa", "ms"),
        ("moe", "moe", "ms"),
        ("restore", "restore", "ms"),
        ("setup", "setup", "ms"),
        ("pref", "pref", "ms"),
        ("prefill_tok_s", "prefill_tok/s", "tok/s"),
        ("decode_tok_s", "decode_tok/s", "tok/s"),
        ("dflash_total_ms", "dflash_round", "ms"),
        ("verify_lm_head_ms", "verify_lm_head", "ms"),
    ]

    lines.append("")
    lines.append(
        f"{'Metric':<16} {'A med':>10} {'B med':>10} {'B-A med':>11} "
        f"{'[min, max]':>21} {'% delta':>9}"
    )
    lines.append("-" * 82)
    summaries: Dict[str, Dict[str, float]] = {}
    for key, label, unit in metrics_spec:
        s = summarize_paired_metric(pairs, key)
        if s is None:
            continue
        summaries[key] = s
        rng = f"[{s['delta_min']:+.1f}, {s['delta_max']:+.1f}]"
        lines.append(
            f"{label + ' (' + unit + ')':<16} "
            f"{s['a_med']:>10.2f} {s['b_med']:>10.2f} {s['delta_med']:>+11.2f} "
            f"{rng:>21} {s['pct_med']:>+8.2f}%"
        )

    if aa_mode and "prefill_total_ms" in summaries:
        s = summaries["prefill_total_ms"]
        lines.append(
            f"\nA/A Noise Floor (prefill_total): median |B-A| = {s['abs_delta_med']:.2f} ms, "
            f"max |B-A| = {s['abs_delta_max']:.2f} ms"
        )
        if "decode_tok_s" in summaries:
            ds = summaries["decode_tok_s"]
            lines.append(
                f"A/A Noise Floor (decode_tok/s):  median |B-A| = {ds['abs_delta_med']:.2f} tok/s, "
                f"max |B-A| = {ds['abs_delta_max']:.2f} tok/s"
            )
    return "\n".join(lines), summaries


def evaluate_kill_lines(
    summaries: Dict[str, Dict[str, float]],
    stage_metric: str,
    min_gain_ms: Optional[float],
    min_decode_gain_pct: Optional[float],
    max_decode_regress_pct: Optional[float],
    aa_mode: bool,
) -> Tuple[bool, List[str]]:
    if aa_mode:
        return True, ["A/A noise-floor run complete (no kill line applied)."]

    ok = True
    reasons: List[str] = []

    if min_gain_ms is not None:
        s = summaries.get(stage_metric)
        if s is None:
            ok = False
            reasons.append(f"KILL: metric '{stage_metric}' missing from parsed output")
        else:
            gain_ms = -s["delta_med"]  # lower ms is faster -> positive gain = A - B
            if gain_ms >= min_gain_ms:
                reasons.append(
                    f"PASS: {stage_metric} gain {gain_ms:+.2f} ms >= min-gain {min_gain_ms:.2f} ms"
                )
            else:
                ok = False
                reasons.append(
                    f"KILL: {stage_metric} gain {gain_ms:+.2f} ms < min-gain {min_gain_ms:.2f} ms"
                )

    if min_decode_gain_pct is not None:
        ds = summaries.get("decode_tok_s")
        if ds is None:
            ok = False
            reasons.append("KILL: metric 'decode_tok_s' missing from parsed output")
        elif ds["pct_med"] >= min_decode_gain_pct:
            reasons.append(
                f"PASS: decode_tok_s delta {ds['pct_med']:+.2f}% >= min-decode-gain {min_decode_gain_pct:.2f}%"
            )
        else:
            ok = False
            reasons.append(
                f"KILL: decode_tok_s delta {ds['pct_med']:+.2f}% < min-decode-gain {min_decode_gain_pct:.2f}%"
            )

    if max_decode_regress_pct is not None:
        ds = summaries.get("decode_tok_s")
        if ds is not None and ds["pct_med"] < -abs(max_decode_regress_pct):
            ok = False
            reasons.append(
                f"KILL: decode_tok_s regressed {ds['pct_med']:+.2f}% "
                f"(exceeds -{abs(max_decode_regress_pct):.2f}% guard)"
            )

    if not reasons:
        reasons.append("DONE: no kill line specified (informational A/B/B/A).")
    return ok, reasons


def run_self_test() -> int:
    sample_a1 = """
[extensa] partial 2 MiB THP expert pin active: 14.50 / 16.90 GiB pinned (29 slabs)
[prefill-gpu B=8406 borrow=512 streamed=9.81GB fp8tc fp4tc] setup=45.0ms pref=12.0ms ple=240.0ms hc=293.0ms gdn=540.0ms qsa=700.0ms moe=640.0ms restore=60.0ms
[extensa] prefill: 8406 tok in 2.53s (3322.5 tok/s, cache hit 28.4%)
[extensa] decode: 64 tok in 0.45s (142.22 tok/s | cache hit 78.0% | ple_io 1.0ms | miss_cpu 12.0ms) | dflash2=4.10 tok/round (accept 52.0%, 15 rounds)
[dflash2 ms/round] draft=1.72 verify=21.40 rollback=0.05 commit=0.12 total=23.29
[verify  ms/round] hc=1.20 gdn=3.10 qsa=2.40 moe_all=12.50 lm_head=1.14 ple_gpu=0.40 miss_cpu=5.20 decode_hit=78.0% pcie_split=0.5/r inplace=0.2/r
"""
    # Simulate linear thermal drift (+20ms per run) + true -200ms QSA speedup in B!
    sample_b1 = sample_a1.replace("qsa=700.0ms", "qsa=520.0ms").replace("2.53s (3322.5 tok/s", "2.35s (3577.0 tok/s").replace("142.22 tok/s", "144.00 tok/s")
    sample_b2 = sample_a1.replace("qsa=700.0ms", "qsa=540.0ms").replace("2.53s (3322.5 tok/s", "2.37s (3546.8 tok/s").replace("142.22 tok/s", "143.50 tok/s")
    sample_a2 = sample_a1.replace("qsa=700.0ms", "qsa=760.0ms").replace("2.53s (3322.5 tok/s", "2.59s (3245.6 tok/s").replace("142.22 tok/s", "141.50 tok/s")

    runs = [
        parse_extensa_output(sample_a1, "A", 0),
        parse_extensa_output(sample_b1, "B", 1),
        parse_extensa_output(sample_b2, "B", 2),
        parse_extensa_output(sample_a2, "A", 3),
    ]
    assert runs[0].pinned_gib == 14.50 and runs[0].pinned_total_gib == 16.90
    assert abs(runs[0].stages_ms["qsa"] - 700.0) < 1e-6
    assert abs((runs[0].prefill_stage_sum_ms or 0.0) - 2530.0) < 1e-6
    assert abs((runs[0].verify_lm_head_ms or 0.0) - 1.14) < 1e-6

    pairs = pair_abba_runs(runs)
    # Pair 0: 520 - 700 = -180ms; Pair 1: 540 - 760 = -220ms; mean/median = -200.0ms (linear +20ms/run drift canceled!)
    qsa_summary = summarize_paired_metric(pairs, "qsa")
    assert qsa_summary is not None
    assert abs(qsa_summary["delta_med"] - (-200.0)) < 1e-6
    assert abs(qsa_summary["delta_min"] - (-220.0)) < 1e-6
    assert abs(qsa_summary["delta_max"] - (-180.0)) < 1e-6

    _, summaries = format_report(pairs, runs, aa_mode=False)
    ok_pass, _ = evaluate_kill_lines(summaries, "prefill_total_ms", 150.0, None, 2.0, False)
    assert ok_pass
    ok_kill, _ = evaluate_kill_lines(summaries, "prefill_total_ms", 250.0, None, 2.0, False)
    assert not ok_kill

    print("[PASS] bench_ab.py self-test (parser, ABBA linear-drift cancellation, kill-line verdicts)")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Interleaved A/B/B/A benchmark judge for Extensa (stdlib-only, dev-only)."
    )
    ap.add_argument("--bin-a", help="Incumbent extensa binary path")
    ap.add_argument("--bin-b", help="Candidate extensa binary path (omitted in --aa mode)")
    ap.add_argument("--aa", action="store_true", help="Run A/A noise-floor measurement using --bin-a")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Model directory path")
    ap.add_argument("--dflash", default="", help="Optional DFlash2 drafter directory")
    ap.add_argument("--prompt-file", default="prompt_8k.txt", help="Prompt file path")
    ap.add_argument("--prompt-ids-file", default="", help="Optional pre-tokenized IDs file")
    ap.add_argument("--prompt", default=None, help="Optional inline prompt text")
    ap.add_argument("--kv-mode", default="int4", choices=("int4", "int8", "auto"))
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--effort", default="off")
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--pairs",
        type=int,
        default=1,
        help="Number of ABBA quads (1 quad = A,B,B,A = 2 paired measurements; default 1)",
    )
    ap.add_argument("--warmup", action="store_true", help="Run one discarded A warmup before ABBA")
    ap.add_argument(
        "--stage-metric",
        default="prefill_total_ms",
        help="Metric checked by --min-gain-ms (prefill_total_ms, qsa, gdn, moe, hc, ple, restore, dflash_total_ms, verify_lm_head_ms)",
    )
    ap.add_argument(
        "--min-gain-ms",
        type=float,
        default=None,
        help="Kill line: require median (A - B) >= X ms on --stage-metric (exit 1 if missed)",
    )
    ap.add_argument(
        "--min-decode-gain-pct",
        type=float,
        default=None,
        help="Kill line: require median decode tok/s gain >= X%% (exit 1 if missed)",
    )
    ap.add_argument(
        "--max-decode-regress-pct",
        type=float,
        default=None,
        help="Regression guard: fail if median decode tok/s drops by more than X%%",
    )
    ap.add_argument("--max-gpu-temp", type=int, default=60, help="Wait until GPU temp <= C before each run")
    ap.add_argument("--max-gpu-mem-mib", type=int, default=600, help="Wait until GPU mem <= MiB and 0 compute apps")
    ap.add_argument("--cooldown-timeout-s", type=float, default=90.0, help="Max wait seconds for GPU cooldown")
    ap.add_argument("--cooldown-sec", type=float, default=3.0, help="Min pause seconds between runs")
    ap.add_argument("--no-gpu-wait", action="store_true", help="Skip nvidia-smi cooldown/idle wait")
    ap.add_argument("--cuda-lib-dir", default="/opt/cuda/lib64", help="Prepended to LD_LIBRARY_PATH if present")
    ap.add_argument("--env-a", action="append", default=[], help="Extra KEY=VAL env for A (repeatable)")
    ap.add_argument("--env-b", action="append", default=[], help="Extra KEY=VAL env for B (repeatable)")
    ap.add_argument("--extra-args", default="", help="Extra CLI args forwarded to both binaries")
    ap.add_argument("--json-out", default="", help="Optional path to write full JSON results")
    ap.add_argument("--self-test", action="store_true", help="Run built-in non-GPU parser/math self-test and exit")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if not args.bin_a:
        ap.error("--bin-a is required")
    bin_b = args.bin_a if args.aa else args.bin_b
    if not bin_b:
        ap.error("--bin-b is required unless --aa is set")
    if args.pairs < 1:
        ap.error("--pairs must be >= 1")

    env_a = parse_env_overrides(args.env_a)
    env_b = env_a if args.aa else parse_env_overrides(args.env_b)

    if args.warmup:
        print("[bench_ab] running discarded warmup (A)...", file=sys.stderr)
        run_once("W", -1, args.bin_a, args, env_a)

    schedule: List[Tuple[str, str, Dict[str, str]]] = []
    for _ in range(args.pairs):
        schedule.extend(
            [
                ("A", args.bin_a, env_a),
                ("B", bin_b, env_b),
                ("B", bin_b, env_b),
                ("A", args.bin_a, env_a),
            ]
        )

    runs: List[RunMetrics] = []
    for idx, (lbl, bpath, eovr) in enumerate(schedule):
        print(f"[bench_ab] run {idx + 1}/{len(schedule)} [{lbl}] ({os.path.basename(bpath)})...", file=sys.stderr)
        runs.append(run_once(lbl, idx, bpath, args, eovr))

    pairs = pair_abba_runs(runs)
    report_txt, summaries = format_report(pairs, runs, aa_mode=args.aa)
    print(report_txt)

    ok, reasons = evaluate_kill_lines(
        summaries,
        stage_metric=args.stage_metric,
        min_gain_ms=args.min_gain_ms,
        min_decode_gain_pct=args.min_decode_gain_pct,
        max_decode_regress_pct=args.max_decode_regress_pct,
        aa_mode=args.aa,
    )
    print("\nVerdict:")
    for r in reasons:
        print(f"  {r}")

    if args.json_out:
        payload = {
            "aa_mode": args.aa,
            "bin_a": args.bin_a,
            "bin_b": bin_b,
            "model": args.model,
            "dflash": args.dflash,
            "prompt_file": args.prompt_file,
            "kv_mode": args.kv_mode,
            "ctx": args.ctx,
            "effort": args.effort,
            "temp": args.temp,
            "max_tokens": args.max_tokens,
            "runs": [asdict(r) for r in runs],
            "summaries": summaries,
            "verdict_pass": ok,
            "verdict_reasons": reasons,
        }
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
