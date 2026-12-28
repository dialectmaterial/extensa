#!/usr/bin/env python3
"""Generate build.ninja for Extensa (C++20 + CUDA sm_61/sm_86/sm_89/sm_120a) on Linux & Windows (MSVC + Ninja)."""
import argparse
import glob
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path


def git_revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


CORE_CXX = [
    "src/core/json.cpp",
    "src/core/agent_setup.cpp",
    "src/core/safetensors.cpp",
    "src/core/expert_store.cpp",
    "src/core/io_uring_store.cpp",
    "src/core/radix_prefix_cache.cpp",
    "src/ops/cpu_nvfp4.cpp",
    "src/ops/cpu_nvfp4_kernels.cpp",
    "src/tokenizer/tiktoken_bpe.cpp",
    "src/server/json_grammar.cpp",
    "src/server/http_server.cpp",
    "src/server/tool_calling.cpp",
    "src/server/anthropic_protocol.cpp",
    "src/server/gemini_protocol.cpp",
]

CORE_CU = [
    "src/core/memory.cu",
    "src/ops/fp8_pack.cu",
    "src/ops/gemv_fp8_bf16.cu",
    "src/ops/gemv_dense_nvfp4.cu",
    "src/ops/gemv_moe_nvfp4_decode.cu",
    "src/ops/gemv_moe_nvfp4_prefill.cu",
    "src/ops/gemv_q6.cu",
    "src/ops/gemv_q6_lmhead.cu",
    "src/ops/gemv_sm61.cu",
    "src/ops/gemm.cu",
    "src/ops/gemm_blackwell.cu",
]

TEST_CXX = [
    "tests/test_main.cpp",
    "tests/test_core_server_cache.cpp",
    "tests/test_core_server_protocol.cpp",
    "tests/test_core_server_serve.cpp",
    "tests/test_qwen4_kernels_phase.cpp",
    "tests/test_qwen4_kernels_graph.cpp",
    "tests/test_qwen4_phases_vision_lora.cpp",
    "tests/test_qwen4_phases_decode.cpp",
    "tests/test_qwen4_phases_prefill.cpp",
    "tests/test_qwen4_phases_track.cpp",
]

TEST_CU_BY_MODEL = {
    "qwen4_moe": [
        "tests/test_prefill_qsa.cu",
    ],
}

MODEL_SOURCES = {
    "qwen4_moe": {
        "cxx": [
            "src/models/qwen4_moe/config.cpp",
            "src/models/qwen4_moe/lora.cpp",
            "src/models/qwen4_moe/weights.cpp",
            "src/models/qwen4_moe/vision.cpp",
            "src/models/qwen4_moe/spec_tree.cpp",
            "src/models/qwen4_moe/dflash2.cpp",
            "src/models/qwen4_moe/decode_graph.cpp",
            "src/models/qwen4_moe/engine_init.cpp",
            "src/models/qwen4_moe/engine_cache.cpp",
            "src/models/qwen4_moe/engine_decode.cpp",
            "src/models/qwen4_moe/engine_decode_spec.cpp",
            "src/models/qwen4_moe/engine_prefill.cpp",
            "src/models/qwen4_moe/engine_prefill_cache.cpp",
        ],
        "cu": [
            "src/models/qwen4_moe/ops_hc_ple.cu",
            "src/models/qwen4_moe/ops_gdn.cu",
            "src/models/qwen4_moe/ops_qsa_indexer.cu",
            "src/models/qwen4_moe/ops_qsa_decode.cu",
            "src/models/qwen4_moe/ops_qsa_prefill.cu",
            "src/models/qwen4_moe/ops_spec_fold.cu",
            "src/models/qwen4_moe/lora_ops.cu",
            "src/models/qwen4_moe/vision_ops.cu",
            "src/models/qwen4_moe/dflash2_ops.cu",
        ],
        "define": "EXTENSA_MODEL_QWEN4_MOE=1",
    },
}


def _version_key(path):
    m = re.search(r"v(\d+)\.(\d+)", os.path.basename(path))
    if m:
        return (int(m.group(1)), int(m.group(2)))
    return (0, 0)


def _is_windows_host():
    return sys.platform in ("win32", "msys", "cygwin")


def _normalize_win_path(path):
    """Convert MSYS/Git-Bash paths like /c/Program Files/... to C:\\Program Files\\..."""
    if not path:
        return path
    m = re.match(r"^/([a-zA-Z])(?:/(.*))?$", path)
    if m:
        drive = m.group(1).upper()
        rest = (m.group(2) or "").replace("/", "\\")
        return f"{drive}:\\{rest}" if rest else f"{drive}:\\"
    return path.replace("/", "\\")


def _win_path_exists(path):
    if not path:
        return False
    if os.path.exists(path):
        return True
    norm = _normalize_win_path(path)
    if norm != path and os.path.exists(norm):
        return True
    if sys.platform != "win32":
        posix = norm.replace("\\", "/")
        if os.path.exists(posix):
            return True
        m = re.match(r"^([a-zA-Z]):/(.*)$", posix)
        if m and os.path.exists(f"/{m.group(1).lower()}/{m.group(2)}"):
            return True
    return False


def _win_dir_exists(path):
    if not path:
        return False
    if os.path.isdir(path):
        return True
    norm = _normalize_win_path(path)
    if norm != path and os.path.isdir(norm):
        return True
    if sys.platform != "win32":
        posix = norm.replace("\\", "/")
        if os.path.isdir(posix):
            return True
        m = re.match(r"^([a-zA-Z]):/(.*)$", posix)
        if m and os.path.isdir(f"/{m.group(1).lower()}/{m.group(2)}"):
            return True
    return False


def detect_cuda_path(target_os="linux"):
    host_is_win = _is_windows_host()
    if target_os == "windows":
        env_home = os.environ.get("CUDA_PATH") or os.environ.get("CUDA_HOME")
        if env_home:
            env_norm = _normalize_win_path(env_home).rstrip("\\/")
            if host_is_win and _win_path_exists(_win_join(env_norm, "bin", "nvcc.exe")):
                return env_norm
            if not host_is_win and (not env_home.startswith("/") or re.match(r"^/[a-zA-Z]/", env_home)):
                return env_norm
        if host_is_win:
            nvcc_bin = shutil.which("nvcc.exe") or shutil.which("nvcc")
            if nvcc_bin:
                cand = _normalize_win_path(os.path.dirname(os.path.dirname(os.path.realpath(nvcc_bin)))).rstrip("\\/")
                if _win_path_exists(_win_join(cand, "include", "cuda_runtime.h")):
                    return cand
            prog_files = _normalize_win_path(os.environ.get("ProgramFiles", r"C:\Program Files"))
            cuda_root = _win_join(prog_files, "NVIDIA GPU Computing Toolkit", "CUDA")
            search_root = cuda_root
            if sys.platform in ("msys", "cygwin"):
                m = re.match(r"^([a-zA-Z]):\\(.*)$", cuda_root)
                if m:
                    search_root = f"/{m.group(1).lower()}/{m.group(2).replace(chr(92), '/')}"
            versions = sorted(glob.glob(os.path.join(search_root, "v*")), key=_version_key, reverse=True)
            for cand in versions:
                cand_win = _normalize_win_path(cand).rstrip("\\/")
                if _win_path_exists(_win_join(cand_win, "bin", "nvcc.exe")):
                    return cand_win
        return r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0"

    env_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if env_home and os.path.exists(os.path.join(env_home, "bin", "nvcc")):
        return env_home.rstrip("/")
    nvcc_bin = shutil.which("nvcc")
    if nvcc_bin:
        cand = os.path.dirname(os.path.dirname(os.path.realpath(nvcc_bin)))
        if os.path.exists(os.path.join(cand, "include", "cuda_runtime.h")):
            return cand.rstrip("/")
    for candidate in ("/opt/cuda", "/usr/local/cuda"):
        if os.path.exists(os.path.join(candidate, "bin", "nvcc")):
            return candidate
    return "/opt/cuda"


def detect_pcre2_windows(pcre2_dir=None, pcre2_static=False, static_crt=False):
    """Locate PCRE2 include/lib prefix, library filename, static-PCRE2 flag, and /MT CRT flag on Windows."""
    host_is_win = _is_windows_host()
    want_static = bool(pcre2_static or static_crt)
    candidates = []
    if pcre2_dir:
        candidates.append(_normalize_win_path(pcre2_dir))
    if os.environ.get("PCRE2_DIR"):
        candidates.append(_normalize_win_path(os.environ["PCRE2_DIR"]))
    triplet = "x64-windows-static" if want_static else "x64-windows"
    for env_var in ("VCPKG_ROOT", "VCPKG_INSTALLATION_ROOT"):
        root = os.environ.get(env_var)
        if root:
            root_w = _normalize_win_path(root)
            candidates.append(_win_join(root_w, "installed", triplet))
            if not want_static:
                candidates.append(_win_join(root_w, "installed", "x64-windows-static"))
    if host_is_win:
        candidates.append(_win_join(r"C:\vcpkg\installed", triplet))
        if not want_static:
            candidates.append(r"C:\vcpkg\installed\x64-windows-static")

    chosen = None
    explicit_norm = _normalize_win_path(pcre2_dir).rstrip("\\/") if pcre2_dir else None
    for cand in candidates:
        cand = cand.rstrip("\\/")
        if not cand:
            continue
        if explicit_norm and cand == explicit_norm:
            chosen = cand
            break
        if _win_path_exists(_win_join(cand, "include", "pcre2.h")):
            chosen = cand
            break

    chosen_lower = (chosen or "").lower()
    is_static_triplet = ("-static" in chosen_lower)
    is_static_md_triplet = ("-static-md" in chosen_lower)

    is_static = bool(want_static or is_static_triplet)
    use_mt = bool(static_crt or (is_static and not is_static_md_triplet))

    lib_name = "pcre2-8-static.lib" if is_static else "pcre2-8.lib"
    if chosen and _win_dir_exists(_win_join(chosen, "lib")):
        lib_dir = _win_join(chosen, "lib")
        has_static_name = _win_path_exists(_win_join(lib_dir, "pcre2-8-static.lib"))
        has_plain_name = _win_path_exists(_win_join(lib_dir, "pcre2-8.lib"))
        if is_static:
            # vcpkg x64-windows-static installs static library as pcre2-8.lib (or pcre2-8-static.lib in some builds)
            if has_static_name:
                lib_name = "pcre2-8-static.lib"
            elif has_plain_name:
                lib_name = "pcre2-8.lib"
        else:
            if has_plain_name:
                lib_name = "pcre2-8.lib"
            elif has_static_name:
                lib_name = "pcre2-8-static.lib"
                is_static = True
                if not is_static_md_triplet:
                    use_mt = True

    return chosen, lib_name, is_static, use_mt


def detect_cuda_arch():
    cc_map = {
        "6.1": "61",
        "7.5": "75",
        "8.0": "80",
        "8.6": "86",
        "8.9": "89",
        "9.0": "90a",
        "10.0": "100a",
        "10.3": "103a",
        "12.0": "120a",
        "12.1": "121a",
    }
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip().splitlines()
        if out:
            cc = out[0].strip()
            if cc in cc_map:
                return cc_map[cc]
            reason = f"unsupported GPU compute capability '{cc}'"
        else:
            reason = "nvidia-smi returned no GPUs"
    except (OSError, subprocess.SubprocessError) as exc:
        reason = f"nvidia-smi failed ({exc})"
    sys.exit(f"Cannot detect CUDA architecture: {reason}. Pass --cuda-arch=... explicitly for the target GPU.")


def detect_cpu_flags(portable=False):
    flags = ["-O3"]
    if not portable:
        flags.append("-march=native")
    cpu_features = set()
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("flags"):
                    cpu_features.update(line.split(":", 1)[1].split())
                    break
    except Exception:
        pass
    # AVX2 + FMA + F16C are required for CPU MoE miss kernels (portable across AMD Zen & Intel Haswell+).
    # AVX-VNNI is auto-enabled only when supported by the host CPU (clean AVX2 fallback otherwise!).
    for feat, flag in (("avx2", "-mavx2"), ("fma", "-mfma"), ("f16c", "-mf16c")):
        if not cpu_features or feat in cpu_features:
            flags.append(flag)
    if not portable and "avx_vnni" in cpu_features:
        flags.append("-mavxvnni")
    return " ".join(flags)


def _win_join(base, *rest):
    parts = [base.rstrip("\\/")]
    for p in rest:
        if p:
            parts.append(p.strip("\\/"))
    return "\\".join(parts)


def generate_windows_ninja(args, models, cxx_sources, cu_sources, defines, experimental=()):
    pcre2_dir, pcre2_lib, pcre2_is_static, use_mt = detect_pcre2_windows(
        pcre2_dir=args.pcre2_dir, pcre2_static=args.pcre2_static, static_crt=args.static
    )

    cuda_root = _normalize_win_path(args.cuda_path).rstrip("\\/")
    cuda_inc = _win_join(cuda_root, "include")
    cuda_lib = _win_join(cuda_root, "lib", "x64")
    nvcc = _win_join(cuda_root, "bin", "nvcc.exe")
    gencode = f"arch=compute_{args.cuda_arch},code=sm_{args.cuda_arch}"
    crt_flag = "/MT" if use_mt else "/MD"

    msvc_defs = ["NOMINMAX", "WIN32_LEAN_AND_MEAN", "_CRT_SECURE_NO_WARNINGS"] + defines
    if pcre2_is_static:
        msvc_defs.append("PCRE2_STATIC")

    cxx_opt = "/Od /Zi /FS /Fd\"build/extensa_cxx.pdb\" /arch:AVX2" if args.debug else "/O2 /arch:AVX2 /GS /guard:cf"
    cu_opt = "-O1 -g" if args.debug else "-O3 --use_fast_math"
    cu_host_opt = "/Od,/Zi,/FS" if args.debug else "/O2"

    def_cxx = " ".join(f"/D{d}" for d in msvc_defs)
    def_cu = " ".join(f"-D{d}" for d in defines + (["PCRE2_STATIC"] if pcre2_is_static else []))
    inc_flags = f'/Iinclude /I"{cuda_inc}"'
    cu_inc_flags = f'-Iinclude -I"{cuda_inc}"'
    libpath_flags = f'/LIBPATH:"{cuda_lib}"'
    if pcre2_dir:
        pcre2_inc = _win_join(pcre2_dir, "include")
        pcre2_lib_dir = _win_join(pcre2_dir, "lib")
        inc_flags += f' /I"{pcre2_inc}"'
        cu_inc_flags += f' -I"{pcre2_inc}"'
        libpath_flags += f' /LIBPATH:"{pcre2_lib_dir}"'

    link_debug = "/DEBUG " if args.debug else "/GUARD:CF "
    xcompiler = (
        f"/std:c++20,/utf-8,{cu_host_opt},/EHsc,/GR-,{crt_flag},"
        "/DNOMINMAX,/DWIN32_LEAN_AND_MEAN,/D_CRT_SECURE_NO_WARNINGS"
    )

    lines = [
        "# Generated by configure.py (target=windows, MSVC + NVCC + Ninja) — do not edit by hand",
        "ninja_required_version = 1.7",
        "",
        "cxx = cl.exe",
        f"nvcc = {nvcc}",
        "link = link.exe",
        f"cxxflags = /nologo /std:c++20 /utf-8 {cxx_opt} /EHsc /GR- {crt_flag} /W3 {inc_flags} {def_cxx}",
        f"nvccflags = -std=c++20 {cu_opt} -gencode {gencode} --expt-relaxed-constexpr -allow-unsupported-compiler -Xcompiler {xcompiler} {cu_inc_flags} {def_cu}",
        f"ldflags = /STACK:8388608 {link_debug}{libpath_flags} cudart.lib cublas.lib cublasLt.lib {pcre2_lib} ws2_32.lib kernel32.lib",
        "",
        "rule cxx",
        "  deps = msvc",
        '  command = $cxx $cxxflags /showIncludes /c "$in" /Fo"$out"',
        "  description = CXX $out",
        "",
        "rule cu",
        '  command = "$nvcc" $nvccflags -c "$in" -o "$out"',
        "  description = NVCC $out",
        "",
        "rule link",
        '  command = $link /nologo /OUT:"$out" $in $ldflags',
        "  description = LINK $out",
        "",
    ]

    lib_objs = []
    for src in cxx_sources:
        obj = f"build/obj/{src}.obj"
        lib_objs.append(obj)
        lines.append(f"build {obj}: cxx {src}")
    for src in cu_sources:
        obj = f"build/obj/{src}.obj"
        lib_objs.append(obj)
        lines.append(f"build {obj}: cu {src}")

    main_obj = "build/obj/src/main.cpp.obj"
    lines.append(f"build {main_obj}: cxx src/main.cpp")
    lines.append(f'  cxxflags = $cxxflags /DEXTENSA_REVISION=\\"{git_revision()}\\"')
    test_objs = []
    for src in TEST_CXX:
        obj = f"build/obj/{src}.obj"
        test_objs.append(obj)
        lines.append(f"build {obj}: cxx {src}")
    for m in models:
        for src in TEST_CU_BY_MODEL.get(m, []):
            obj = f"build/obj/{src}.obj"
            test_objs.append(obj)
            lines.append(f"build {obj}: cu {src}")
    lines.append("")
    lines.append(f"build build/extensa.exe: link {main_obj} {' '.join(lib_objs)}")
    lines.append(f"build build/extensa-test.exe: link {' '.join(test_objs)} {' '.join(lib_objs)}")
    lines.append("")
    lines.append("default build/extensa.exe build/extensa-test.exe")
    lines.append("")

    summary = (
        f"Configured {args.out}: target=windows, models={models}, cuda='{cuda_root}', "
        f"arch=sm_{args.cuda_arch}, pcre2='{pcre2_dir or 'env'}' ({pcre2_lib}, static={pcre2_is_static}), "
        f"crt={crt_flag}, cxx='{cxx_opt}', experimental={list(experimental)}"
    )
    return lines, summary


def generate_linux_ninja(args, models, cxx_sources, cu_sources, defines, experimental=()):
    launcher = cu_launcher = ""
    if args.launcher == "ccache":
        root = Path(__file__).resolve().parent
        home = Path.home()
        base = args.ccache_base_dir or (home if home in root.parents else root.parent)
        # Escape for both Ninja variable expansion and the Linux shell.
        quoted = shlex.quote(str(base.resolve())).replace("$", "$$")
        launcher = f"CCACHE_BASEDIR={quoted} ccache "
        # ccache hashes nvcc's working directory even without debug info.
        # Keep it for -g so cached debug paths point at this checkout.
        cu_launcher = launcher if args.debug else f"CCACHE_NOHASHDIR=1 {launcher}"

    sanitizers = []
    if args.asan:
        sanitizers.append("address")
    if args.ubsan:
        sanitizers.append("undefined")
    if args.tsan:
        sanitizers.append("thread")
    if "address" in sanitizers and "thread" in sanitizers:
        sys.exit("Error: --asan and --tsan cannot be combined")

    san_cxx = ""
    san_ld = ""
    if sanitizers:
        san_list = ",".join(sanitizers)
        san_cxx = f" -fsanitize={san_list} -fno-omit-frame-pointer -g"
        san_ld = f"-fsanitize={san_list} "

    use_debug_opt = args.debug or bool(sanitizers)
    opt_cxx = "-O1 -g -mavx2 -mfma -mf16c" if use_debug_opt else detect_cpu_flags(portable=args.portable)
    opt_cu = "-O1 -g" if args.debug else "-O3 --use_fast_math"
    lto_cxx = " -flto=auto" if (args.lto and not use_debug_opt) else ""
    lto_ld = f"-flto=auto {opt_cxx} " if (args.lto and not use_debug_opt) else ""

    # Default binary hardening flags on Linux Release builds (skip _FORTIFY_SOURCE under ASan/TSan).
    harden_cxx = "" if use_debug_opt else " -fstack-protector-strong -D_FORTIFY_SOURCE=2"
    harden_ld = "" if args.debug else "-Wl,-z,relro,-z,now "

    def_flags = " ".join(f"-D{d}" for d in defines)

    cuda_inc = f"{args.cuda_path}/include"
    cuda_lib = f"{args.cuda_path}/lib64"
    nvcc = f"{args.cuda_path}/bin/nvcc"
    gencode = f"arch=compute_{args.cuda_arch},code=sm_{args.cuda_arch}"

    lines = [
        "# Generated by configure.py — do not edit by hand",
        "ninja_required_version = 1.7",
        "",
        f"cxx = {args.cxx}",
        f"nvcc = {nvcc}",
        f"cxxflags = -std=c++20 {opt_cxx}{harden_cxx}{san_cxx}{lto_cxx} -Wall -Wextra -Wno-unused-parameter -fno-rtti -Iinclude -I{cuda_inc} {def_flags}",
        f"nvccflags = -std=c++20 {opt_cu} -gencode {gencode} --expt-relaxed-constexpr -Iinclude -I{cuda_inc} {def_flags}",
        f"ldflags = {san_ld}{harden_ld}{lto_ld}-L{cuda_lib} -Wl,-rpath,{cuda_lib} -lcudart -lcublas -lcublasLt -luring -lpcre2-8 -lpthread -ldl -lm",
        "",
        "rule cxx",
        "  depfile = $out.d",
        "  deps = gcc",
        f"  command = {launcher}$cxx $cxxflags -MMD -MF $out.d -c $in -o $out",
        "  description = CXX $out",
        "",
        "rule cu",
        "  depfile = $out.d",
        "  deps = gcc",
        f"  command = {cu_launcher}$nvcc $nvccflags -MD -MF $out.d -c $in -o $out",
        "  description = NVCC $out",
        "",
        "rule link",
        "  command = $cxx $in -o $out $ldflags",
        "  description = LINK $out",
        "",
    ]

    lib_objs = []
    for src in cxx_sources:
        obj = f"build/obj/{src}.o"
        lib_objs.append(obj)
        lines.append(f"build {obj}: cxx {src}")
    for src in cu_sources:
        obj = f"build/obj/{src}.o"
        lib_objs.append(obj)
        lines.append(f"build {obj}: cu {src}")

    main_obj = "build/obj/src/main.cpp.o"
    lines.append(f"build {main_obj}: cxx src/main.cpp")
    lines.append(f'  cxxflags = $cxxflags -DEXTENSA_REVISION=\\"{git_revision()}\\"')
    test_objs = []
    for src in TEST_CXX:
        obj = f"build/obj/{src}.o"
        test_objs.append(obj)
        lines.append(f"build {obj}: cxx {src}")
    for m in models:
        for src in TEST_CU_BY_MODEL.get(m, []):
            obj = f"build/obj/{src}.o"
            test_objs.append(obj)
            lines.append(f"build {obj}: cu {src}")
    lines.append("")
    lines.append(f"build build/extensa: link {main_obj} {' '.join(lib_objs)}")
    lines.append(f"build build/extensa-test: link {' '.join(test_objs)} {' '.join(lib_objs)}")
    lines.append("")
    lines.append("default build/extensa build/extensa-test")
    lines.append("")

    summary = (
        f"Configured {args.out}: models={models}, cuda={args.cuda_path}, "
        f"arch=sm_{args.cuda_arch}, cxx={args.cxx} '{opt_cxx}', sanitizers={sanitizers}, lto={bool(lto_cxx)}, "
        f"experimental={list(experimental)}"
    )
    return lines, summary


def generate_vulkan(args, target_os):
    """Build the Vulkan parity tests and, with --vulkan, the extensa command, without CUDA or Vulkan headers.

    Only the command needs PCRE2, for the tokenizer.
    """
    windows = target_os == "windows"
    exe = ".exe" if windows else ""
    engine = [
        "src/ops/vk_igpu_nvfp4.cpp",
        "src/models/qwen4_moe/vk_layers.cpp",
        "src/models/qwen4_moe/vk_model.cpp",
        "src/models/qwen4_moe/lora.cpp",
        "src/models/qwen4_moe/vision.cpp",
        "src/core/safetensors.cpp",
        "src/core/json.cpp",
        "src/core/io_uring_store.cpp",
    ]
    targets = {
        "extensa-vulkan-test": [
            "tests/test_vulkan_nvfp4.cpp",
            "tests/test_vulkan_attention.cpp",
            "tests/test_vulkan_gdn.cpp",
            "tests/test_vulkan_layer.cpp",
            "tests/test_vulkan_model.cpp",
            "tests/test_vulkan_vision.cpp",
        ] + engine,
    }
    if args.vulkan:
        targets["extensa"] = [
            "src/main_vulkan.cpp",
            "src/tokenizer/tiktoken_bpe.cpp",
            "src/models/qwen4_moe/vk_engine.cpp",
            "src/server/http_server.cpp",
            "src/server/anthropic_protocol.cpp",
            "src/server/gemini_protocol.cpp",
            "src/server/json_grammar.cpp",
            "src/server/tool_calling.cpp",
            "src/core/radix_prefix_cache.cpp",
        ] + engine
    binaries = [f"build/{name}{exe}" for name in targets]
    if windows:
        opt = "/Od /Z7" if args.debug else "/O2"
        # Explicit headers avoid depending on the localized MSVC /showIncludes prefix.
        headers = (
            "tests/vulkan_test.hpp include/extensa/core/assert.hpp include/extensa/core/json.hpp "
            "include/extensa/core/io_uring_store.hpp include/extensa/core/safetensors.hpp "
            "include/extensa/core/sampling.hpp include/extensa/core/win_compat.hpp "
            "include/extensa/models/qwen4_moe/shape.hpp include/extensa/ops/vk_igpu_nvfp4.hpp "
            "include/extensa/ops/detail/fp16_scalar.hpp include/extensa/ops/philox.hpp "
            "include/extensa/tokenizer/tiktoken_bpe.hpp include/extensa/core/memory.hpp "
            "include/extensa/core/radix_prefix_cache.hpp include/extensa/server/anthropic_protocol.hpp "
            "include/extensa/server/gemini_protocol.hpp src/server/protocol_common.hpp "
            "include/extensa/server/engine_iface.hpp include/extensa/server/http_server.hpp "
            "include/extensa/server/json_grammar.hpp include/extensa/server/stop_filter.hpp "
            "include/extensa/server/tool_calling.hpp include/extensa/server/tool_choice.hpp "
            "include/extensa/models/qwen4_moe/vk_engine.hpp include/extensa/models/qwen4_moe/lora.hpp "
            "src/ops/vk_api.hpp src/ops/vk_igpu_nvfp4_spv.hpp src/ops/vk_router_spv.hpp "
            "include/extensa/models/qwen4_moe/vk_layers.hpp include/extensa/models/qwen4_moe/vk_model.hpp "
            "src/models/qwen4_moe/vk_layers_spv.hpp src/models/qwen4_moe/vk_read_ahead.hpp "
            "src/core/cache_paths.hpp include/extensa/models/qwen4_moe/vision.hpp src/extensa.manifest"
        )
        rules = [
            "# Generated by configure.py (target=windows, Vulkan, no CUDA) — do not edit by hand",
            "ninja_required_version = 1.7",
            "",
            "rule vulkan",
            f"  command = cl.exe /nologo /std:c++20 /utf-8 /EHsc /MP {opt} /W3 /Iinclude "
            "/D_CRT_SECURE_NO_WARNINGS /DENABLE_EXPERIMENTAL_VK_IGPU=1 /DEXTENSA_NO_CUDA=1 $flags "
            "/Fo$objdir/ /Fe$out $in $libs /link /STACK:8388608 $link"
            + (" /DEBUG" if args.debug else ""),
        ]
        for (name, sources), binary in zip(targets.items(), binaries):
            objdir = f"build/obj/{name}"
            os.makedirs(objdir, exist_ok=True)  # cl.exe does not create it
            rules += [f"build {binary}: vulkan {' '.join(sources)} | {headers}", f"  objdir = {objdir}"]
            if name == "extensa":
                pcre2, lib, static, use_mt = detect_pcre2_windows(
                    pcre2_dir=args.pcre2_dir, pcre2_static=args.pcre2_static, static_crt=args.static)
                if not pcre2:
                    raise SystemExit("PCRE2 not found: pass --pcre2-dir (see README)")
                rules += [
                    f'  flags = {"/MT" if use_mt else "/MD"} {"/DPCRE2_STATIC " if static else ""}'
                    f'"/I{_win_join(pcre2, "include")}"'.replace(":", "$:"),
                    f'  libs = "{_win_join(pcre2, "lib", lib)}" shell32.lib ws2_32.lib'.replace(":", "$:"),
                    r"  link = /MANIFEST:EMBED /MANIFESTINPUT:src\extensa.manifest",
                ]
    else:
        launcher = ""
        if getattr(args, "launcher", "none") == "ccache":
            root = Path(__file__).resolve().parent
            home = Path.home()
            base = getattr(args, "ccache_base_dir", None) or (home if home in root.parents else root.parent)
            quoted = shlex.quote(str(base.resolve())).replace("$", "$$")
            launcher = f"CCACHE_BASEDIR={quoted} ccache "
        opt = "-O0 -g" if args.debug else "-O3"
        rules = [
            "# Generated by configure.py (target=linux, Vulkan, no CUDA) — do not edit by hand",
            "ninja_required_version = 1.7",
            "",
            "rule cxx",
            "  deps = gcc",
            "  depfile = $out.d",
            f"  command = {launcher}{args.cxx} -std=c++20 {opt} -Wall -Iinclude -DENABLE_EXPERIMENTAL_VK_IGPU=1 -DEXTENSA_NO_CUDA=1 "
            "-MMD -MF $out.d -c $in -o $out",
            "  description = CXX $out",
            "rule link",
            f"  command = {args.cxx} $in $libs -luring -lpthread -ldl -lm -o $out",
            "  description = LINK $out",
        ]
        objects = {src: f"build/obj/vulkan/{src}.o" for sources in targets.values() for src in sources}
        rules += [f"build {obj}: cxx {src}" for src, obj in objects.items()]
        for (name, sources), binary in zip(targets.items(), binaries):
            rules.append(f"build {binary}: link {' '.join(objects[src] for src in sources)}")
            if name == "extensa":
                rules.append("  libs = -lpcre2-8")
    rules.extend([f"default {' '.join(binaries)}", ""])
    return rules, f"Configured {args.out}: {', '.join(binaries)} (Vulkan, no CUDA)"


def main():
    ap = argparse.ArgumentParser(description="Configure Extensa ninja build")
    ap.add_argument("--models", default="qwen4_moe", help="Comma-separated model modules (default: qwen4_moe)")
    ap.add_argument("--target-os", choices=["auto", "linux", "windows"], default="auto",
                    help="Target OS for generated Ninja rules (default: auto-detect)")
    ap.add_argument("--launcher", choices=["none", "ccache"], default="none",
                    help="Compiler launcher for Linux C++ and CUDA builds (default: none)")
    ap.add_argument("--ccache-base-dir", type=Path,
                    help="Override the shared base directory for ccache across worktrees")
    ap.add_argument("--out", default="build.ninja", help="Output Ninja file path (default: build.ninja)")
    ap.add_argument("--cuda-arch", default=None,
                    help="CUDA SM architecture: 61 (Pascal), 75 (Turing), 80 (A100), 86 (RTX 30xx), 89 (RTX 40xx), 90a (H100), 100a/103a (B200), 120a (RTX 50xx), 121a (default: auto)")
    ap.add_argument("--cuda-path", default=None, help="CUDA toolkit root (default: auto-detect)")
    ap.add_argument("--pcre2-dir", default=None,
                    help="PCRE2 prefix containing include/ and lib/ on Windows (e.g. C:\\vcpkg\\installed\\x64-windows)")
    ap.add_argument("--pcre2-static", action="store_true",
                    help="Link against static PCRE2 (+ /DPCRE2_STATIC, /MT unless x64-windows-static-md) on Windows")
    ap.add_argument("--static", action="store_true",
                    help="Build Windows binaries with static MSVC runtime (/MT) and static PCRE2 (x64-windows-static)")
    ap.add_argument("--portable", action="store_true", help="Build portable x86_64 AVX2 binary (no -march=native/-mavxvnni)")
    ap.add_argument("--lto", action="store_true", help="Enable GCC link-time optimization (-flto=auto) for C++ translation units on Linux")
    ap.add_argument("--debug", action="store_true", help="Build with debug symbols")
    ap.add_argument("--cxx", default="g++", help="C++ compiler on Linux (default: g++, e.g. clang++)")
    ap.add_argument("--asan", action="store_true", help="Enable AddressSanitizer on Linux C++ targets")
    ap.add_argument("--ubsan", action="store_true", help="Enable UndefinedBehaviorSanitizer on Linux C++ targets")
    ap.add_argument("--tsan", action="store_true", help="Enable ThreadSanitizer on Linux C++ targets (mutually exclusive with --asan)")
    ap.add_argument("--enable-npu-vision", action="store_true", help="Enable experimental Intel NPU vision backend (OpenVINO C API)")
    ap.add_argument("--enable-vk-igpu", action="store_true", help="Enable experimental Vulkan iGPU NVFP4 MoE co-processor")
    ap.add_argument("--vulkan", action="store_true",
                    help="Build the standalone Vulkan extensa binary (generate/serve/dump-logits/tokenize/check) and tests (no CUDA)")
    ap.add_argument("--vulkan-test-only", action="store_true",
                    help="Build only the standalone Vulkan kernel and Qwen4 layer tests (no CUDA)")
    args = ap.parse_args()

    target_os = ("windows" if _is_windows_host() else "linux") if args.target_os == "auto" else args.target_os
    if args.launcher == "ccache":
        if target_os == "windows":
            ap.error("--launcher=ccache is unsupported on Windows (MSVC+nvcc is untested)")
        if not shutil.which("ccache"):
            ap.error("--launcher=ccache requires ccache on PATH")
    if args.vulkan or args.vulkan_test_only:
        lines, summary = generate_vulkan(args, target_os)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        print(summary)
        return
    if args.cuda_path is None:
        args.cuda_path = detect_cuda_path(target_os=target_os)
    if args.cuda_arch is None:
        args.cuda_arch = detect_cuda_arch()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    for m in models:
        if m not in MODEL_SOURCES:
            sys.exit(f"Unknown model module: {m} (available: {', '.join(MODEL_SOURCES)})")

    cxx_sources = list(CORE_CXX)
    cu_sources = list(CORE_CU)
    defines = [MODEL_SOURCES[m]["define"] for m in models]
    experimental = []
    for m in models:
        cxx_sources.extend(MODEL_SOURCES[m]["cxx"])
        cu_sources.extend(MODEL_SOURCES[m]["cu"])
    if args.enable_npu_vision:
        experimental.append("npu-vision")
        defines.append("ENABLE_EXPERIMENTAL_NPU_VISION=1")
        if "qwen4_moe" in models:
            cxx_sources.append("src/models/qwen4_moe/vision_npu.cpp")
    if args.enable_vk_igpu:
        experimental.append("vk-igpu")
        defines.append("ENABLE_EXPERIMENTAL_VK_IGPU=1")
        cxx_sources.append("src/ops/vk_igpu_nvfp4.cpp")

    if target_os == "windows":
        lines, summary = generate_windows_ninja(args, models, cxx_sources, cu_sources, defines, experimental=experimental)
    else:
        lines, summary = generate_linux_ninja(args, models, cxx_sources, cu_sources, defines, experimental=experimental)

    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"{summary}, launcher={args.launcher}")


if __name__ == "__main__":
    main()
