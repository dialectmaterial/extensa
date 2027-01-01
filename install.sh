#!/usr/bin/env bash
# Install the Linux release and raw weights. No root privileges required.
set -euo pipefail
export LC_ALL=C

die() { printf 'extensa: %s\n' "$*" >&2; exit 1; }
usage() {
    cat <<'HELP'
Usage: ./install.sh [--preset coding] [--binary-only]
       ./install.sh --fetch base|lora|dflash2-b8    (curl only, no binary or GPU probe)
Installs ~/.local/bin/extensa and the base model under ~/.local/share/extensa.
Select a release containing your GPU build (sm_86, sm_89 or sm_120a).
Override the model directory with EXTENSA_MODEL_DIR and tag with EXTENSA_TAG.
The coding preset adds the Extensa LoRA and matched DFlash2 drafter.
Override the coding adapter with EXTENSA_LORA_REPO.
Override the base and drafter with EXTENSA_BASE_REPO and EXTENSA_DRAFT_REPO.
--binary-only (or EXTENSA_SKIP_WEIGHTS=1) installs only the binary.
Weights download with `hf` (huggingface_hub) when present, else with plain curl,
so no Python is needed. Set HF_TOKEN for gated repositories.
HELP
}

artifact=
coding=0
binary_only=0
[[ ${EXTENSA_SKIP_WEIGHTS:-0} == 1 ]] && binary_only=1
while (( $# )); do
    case $1 in
        --fetch) artifact=${2:?missing artifact}; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        --preset)
            [[ ${2:-} == coding ]] || { usage >&2; exit 2; }
            coding=1
            shift 2 ;;
        --binary-only) binary_only=1; shift ;;
        *) usage >&2; exit 2 ;;
    esac
done

base=${EXTENSA_BASE_REPO:-RadixArk/Qwen4-35B-A3B-NVFP4}
draft=${EXTENSA_DRAFT_REPO:-dialectmaterial/Qwen4-35B-A3B-Extensa-DFlash2}
lora=${EXTENSA_LORA_REPO:-dialectmaterial/Qwen4-35B-A3B-Extensa-LoRA}
# Python-free download of one Hugging Face repository with curl (resumable, -C -).
curl_download() {
    local repo=$1 dest=$2 repo_lc auth=() files file
    [[ $repo =~ ^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$ ]] || die "Invalid repository ID $repo."
    repo_lc=$(printf '%s' "$repo" | tr '[:upper:]' '[:lower:]')
    [[ $repo_lc != owner/* ]] || die "Repository ID '$repo' is a placeholder; set a published Hugging Face repository."
    [[ -n ${HF_TOKEN:-} ]] && auth=(-H "Authorization: Bearer $HF_TOKEN")
    files=$(curl -fsSL --proto '=https' --retry 2 "${auth[@]}" "https://huggingface.co/api/models/$repo" |
        grep -o '"rfilename":"[^"]*"' | sed 's/^"rfilename":"//; s/"$//') ||
        return 1
    [[ -n $files ]] || return 1
    mkdir -p "$dest"
    while IFS= read -r file; do
        [[ $file == .gitattributes || $file == */.gitattributes ]] && continue
        # Refuse absolute paths and parent traversal from the listing.
        [[ $file != /* && $file != *..* ]] || die "Refusing unsafe file name in $repo."
        mkdir -p "$dest/$(dirname "$file")"
        printf 'Downloading %s/%s\n' "$repo" "$file"
        curl -fL --proto '=https' --retry 3 -C - "${auth[@]}" -o "$dest/$file" \
            "https://huggingface.co/$repo/resolve/main/$file" || return 1
    done <<< "$files"
}
if [[ -n $artifact ]]; then
    case $artifact in
        base) repo=$base ;;
        lora) repo=$lora ;;
        dflash2-b8) repo=$draft ;;
        *) usage >&2; exit 2 ;;
    esac
    curl_download "$repo" "${EXTENSA_MODEL_DIR:-$HOME/.local/share/extensa}/$artifact" ||
        die "Cannot fetch $repo. Check publication/access or supply a local checkpoint."
    exit 0
fi
if (( coding && binary_only )); then
    die '--preset coding downloads weights; drop --binary-only or the preset.'
fi
[[ $(uname -sm) == 'Linux x86_64' ]] || die 'Prebuilt releases require Linux x86_64.'
for tool in nvidia-smi getconf awk df curl tar gzip sha256sum mv grep sed mktemp sort wc dirname; do
    command -v "$tool" >/dev/null || die "Missing $tool. Install it first."
done
use_hf=0
command -v hf >/dev/null && use_hf=1
glibc=$(getconf GNU_LIBC_VERSION) || die 'Requires glibc 2.39 or newer.'
if ! [[ $glibc =~ ^glibc\ ([0-9]+)\.([0-9]+) ]] ||
    ! (( BASH_REMATCH[1] > 2 || (BASH_REMATCH[1] == 2 && BASH_REMATCH[2] >= 39) )); then
    die "Found $glibc. Requires glibc 2.39 or newer."
fi
flags=$(awk '/^flags/ {print; exit}' /proc/cpuinfo)
for feature in avx2 fma f16c; do
    [[ " $flags " == *" $feature "* ]] || die "CPU lacks $feature."
done

# CUDA's device 0 need not be nvidia-smi's GPU 0 (CUDA_VISIBLE_DEVICES, fastest-first ordering), so
# query every visible GPU and refuse a mix of architectures instead of guessing.
gpus=$(nvidia-smi ${CUDA_VISIBLE_DEVICES:+-i "$CUDA_VISIBLE_DEVICES"} \
    --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader,nounits) ||
    die 'Cannot query the GPU. Check the NVIDIA driver and CUDA_VISIBLE_DEVICES.'
[[ -n $gpus ]] || die 'No visible NVIDIA GPU.'
if (( $(awk -F, '{gsub(/ /, "", $2); print $2}' <<< "$gpus" | sort -u | wc -l) > 1 )); then
    die 'GPUs of different architectures are visible. Set CUDA_VISIBLE_DEVICES to the one Extensa should use.'
fi
IFS=, read -r name cap vram driver <<< "${gpus%%$'\n'*}"
cap=${cap// /}
vram=${vram// /}
driver=${driver// /}
printf '%s, compute %s, %s MiB VRAM, driver %s\n' "$name" "$cap" "$vram" "$driver"
case $cap in
    8.6) arch=86; minimum=570 ;;
    8.9) arch=89; minimum=570 ;;
    12.0) arch=120a; minimum=580 ;;
    *) die "No release for compute $cap. Build from source." ;;
esac
if ! [[ ${driver%%.*} =~ ^[0-9]+$ ]] || (( ${driver%%.*} < minimum )); then
    die "sm_$arch requires NVIDIA driver $minimum or newer."
fi
# Allow for memory reserved by firmware and the driver on 8 GB / 16 GB systems.
if ! [[ $vram =~ ^[0-9]+$ ]] || (( vram < 7600 )); then
    die 'Requires an 8 GB GPU or larger.'
fi
ram=$(awk '/^MemTotal:/ {print $2}' /proc/meminfo)
(( ram >= 15000000 )) || die 'Requires at least 16 GB system RAM.'

bin=$HOME/.local/bin
models=${EXTENSA_MODEL_DIR:-$HOME/.local/share/extensa}
mkdir -p "$bin" "$models"
models=$(cd "$models" && pwd -P)
free_kb=$(df -Pk "$models" | awk 'NR == 2 {print $4}')
printf '%s MiB RAM, %s MiB free in %s, %s\n' "$((ram / 1024))" "$((free_kb / 1024))" "$models" "$glibc"
# Base weights and cache: 55 GB. Hosts under 30 GB RAM serve with --expert-store mmap, whose
# expert file (~18.1 GB) is written next to the weights on first start. The coding preset adds ~1 GB.
need_gb=55
mmap=0
if (( ram < 30000000 )); then mmap=1; need_gb=$((need_gb + 19)); fi
if (( coding )); then need_gb=$((need_gb + 1)); fi
if (( binary_only )); then need_gb=1; fi
(( free_kb * 1024 >= need_gb * 1000000000 )) || die "Free at least $need_gb GB in $models for weights and cache."

pkg=extensa-linux-x86_64-sm_$arch
tag=${EXTENSA_TAG:-v1.2.0}
url=https://github.com/dialectmaterial/extensa/releases/download/$tag
tmp=$(mktemp -d "$bin/.extensa.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
(
    cd "$tmp"
    for file in "$pkg.tar.gz.sha256" "$pkg.tar.gz"; do
        curl -fsSL --proto '=https' --retry 2 -o "$file" "$url/$file" ||
            die "Cannot download $file from release $tag. Check the network, or set EXTENSA_TAG to a release with sm_$arch, or build from source."
    done
    read -r digest _ < "$pkg.tar.gz.sha256"
    [[ $digest =~ ^[[:xdigit:]]{64}$ ]] || die 'Invalid SHA-256 file.'
    printf '%s  %s\n' "$digest" "$pkg.tar.gz" | sha256sum -c - || die 'Release checksum mismatch.'
    tar -xzf "$pkg.tar.gz" "$pkg/extensa"
    # Let the dynamic loader check the actual release, including RPATH and LD_LIBRARY_PATH.
    LD_BIND_NOW=1 "./$pkg/extensa" --version ||
        die 'Check the library error above. Install liburing2, libpcre2-8-0 and matching CUDA runtime and cuBLAS.'
)

fetch() {
    if (( use_hf )); then
        hf download "$1" --local-dir "$2"
    else
        curl_download "$1" "$2"
    fi || die "Downloading $1 failed. Rerun to resume."
}

if (( binary_only )); then
    mv -fT "$tmp/$pkg/extensa" "$bin/extensa"
    printf 'Installed %s (binary only; no weights downloaded).\n' "$bin/extensa"
    printf '%q serve MODEL_DIR\n' "$bin/extensa"
    exit 0
fi

# Download (resumably) every weight first; replace an installed binary only once all succeeded.
(( use_hf )) || printf 'hf not found; downloading weights with curl.\n'
serve=("$bin/extensa" serve "$models/base" --ctx 131072 --lazy-start --idle-sleep 300)
if (( mmap )); then serve+=(--expert-store mmap); fi
if (( coding )); then
    fetch "$lora" "$models/lora"
    fetch "$draft" "$models/dflash2-b8"
    serve+=(--lora "$models/lora" --dflash "$models/dflash2-b8")
fi
fetch "$base" "$models/base"
mv -fT "$tmp/$pkg/extensa" "$bin/extensa"
printf '%q' "${serve[0]}"
printf ' %q' "${serve[@]:1}"
printf '\n'
printf '%q doctor\n' "$bin/extensa"
printf '%q setup --list\n' "$bin/extensa"
printf '%q setup claude-code --ctx 131072 --apply\n' "$bin/extensa"
