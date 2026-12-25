#!/usr/bin/env bash
# build.sh — builds libavifgpu.so: the pinned av1gpu v0.14.0 static libraries
# (shared CUDA runtime, two small patches — see patches/) plus the wrapper in
# wrapper/.
#
# Usage: build.sh <source-dir> <build-dir> <install-dir>
#
#   <source-dir>   where the tarball is extracted (created if missing; an
#                  already-extracted, already-patched tree is reused)
#   <build-dir>    the CMake/Ninja build tree
#   <install-dir>  where libavifgpu.so is copied (mode 0644)
#
# Environment:
#   AV1GPU_CUDA_ARCHITECTURES  CUDA architectures for BOTH the av1gpu build
#                              and the wrapper's kernels.  Default (unset, empty
#                              or "all-major", with "all" as an alias): CMake's
#                              `all-major` — one cubin per major architecture the
#                              toolkit supports plus PTX for the newest major for
#                              forward compatibility.  On CUDA 13.5 that is sm_75,
#                              sm_80, sm_90, sm_100, sm_110, sm_120 cubins plus
#                              compute_120 PTX.  Non-`a`/non-`f` cubins are
#                              binary-compatible within a major for equal or
#                              higher minor, so this covers Turing, Ampere, Ada,
#                              Hopper and Blackwell.  An explicit list overrides
#                              it (spaces, commas or semicolons, e.g. "80 89" or
#                              "80,89") and may use CMake's architecture suffixes:
#                              N / N-real build a cubin for sm_N, N-virtual embeds
#                              PTX for compute_N.  An explicit list cannot be
#                              mixed with all-major/all.  For local/dev builds a
#                              single arch such as "89" or "120" is much faster.
#   AV1GPU_BUILD_JOBS          parallel compile jobs (default: 3 — k_recon's
#                              files peak at ~18 GB RSS each)
#   AV1GPU_CACHE_DIR           tarball cache (default: /tmp/av1gpu-cache)
#   CUDA_HOME                  toolkit root (default: /usr/local/cuda)
#
# Fatbins are compressed with nvcc's `--compress-mode=size` when the installed
# toolkit supports it (probed via `nvcc --help`; CUDA 13.5 does); otherwise the
# build continues uncompressed and says so.
set -euo pipefail

AV1GPU_COMMIT=a35d0d135228bc6bbfaf1135b0907fe8d87260df
AV1GPU_SHA256=3d8685f00a31be866d0e51b7a291813a6d961a633a9eb93aea4316ea322926ed
AV1GPU_URL="https://github.com/maddog107/av1gpu/archive/${AV1GPU_COMMIT}.tar.gz"
AV1GPU_TOPDIR="av1gpu-${AV1GPU_COMMIT}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="${1:?usage: build.sh <source-dir> <build-dir> <install-dir>}"
BUILD_DIR="${2:?usage: build.sh <source-dir> <build-dir> <install-dir>}"
INSTALL_DIR="${3:?usage: build.sh <source-dir> <build-dir> <install-dir>}"

JOBS="${AV1GPU_BUILD_JOBS:-3}"
CACHE_DIR="${AV1GPU_CACHE_DIR:-/tmp/av1gpu-cache}"
CUDA_ROOT="${CUDA_HOME:-/usr/local/cuda}"

NVCC="$CUDA_ROOT/bin/nvcc"
if [ ! -x "$NVCC" ]; then
    echo "build.sh: FATAL: '$NVCC' not found; set CUDA_HOME" >&2
    exit 1
fi

ARCH="${AV1GPU_CUDA_ARCHITECTURES:-all-major}"
# Normalize the architecture list: spaces, commas and semicolons are all
# accepted as separators; CMake wants a semicolon-separated list and the
# wrapper's nvcc -gencode loop reuses the same parsed list.
ARCH_LIST=""
for a in $(printf '%s' "$ARCH" | tr ' ,;' '   ' | tr -s ' ' '\n' | sed '/^$/d'); do
    ARCH_LIST="${ARCH_LIST:+$ARCH_LIST;}$a"
done
if [ -z "$ARCH_LIST" ]; then
    echo "build.sh: FATAL: no architectures in AV1GPU_CUDA_ARCHITECTURES='$ARCH'" >&2
    exit 1
fi
ARCH_LC="$(printf '%s' "$ARCH_LIST" | tr '[:upper:]' '[:lower:]')"
ALL_MAJOR=0
if [ "$ARCH_LC" = "all-major" ] || [ "$ARCH_LC" = "all" ]; then
    # CMake's `all-major` special value: one cubin per major architecture the
    # toolkit supports plus PTX for the newest major for forward compatibility.
    ALL_MAJOR=1
    ARCH_LIST="all-major"
else
    # Validate explicit overrides: N, N-real or N-virtual (CMake's suffixes).
    for a in $(printf '%s' "$ARCH_LIST" | tr ';' ' '); do
        if [[ "$a" =~ ^[0-9]+(-(real|virtual))?$ ]]; then
            continue
        fi
        if [ "$(printf '%s' "$a" | tr '[:upper:]' '[:lower:]')" = "all" ] \
            || [ "$(printf '%s' "$a" | tr '[:upper:]' '[:lower:]')" = "all-major" ]; then
            echo "build.sh: FATAL: 'all-major' cannot be mixed with explicit architectures (got '$ARCH')" >&2
        else
            echo "build.sh: FATAL: invalid architecture '$a' in AV1GPU_CUDA_ARCHITECTURES='$ARCH' (expected N, N-real, N-virtual or all-major)" >&2
        fi
        exit 1
    done
fi

# Fatbin compression: nvcc's --compress-mode=size needs a toolkit that knows the
# flag (probed via `nvcc --help`; CUDA 13.5 supports it); probe the help text and
# skip it gracefully when absent.
COMPRESS_FLAG=""
if "$NVCC" --help 2>&1 | grep -q -- '--compress-mode'; then
    COMPRESS_FLAG="--compress-mode=size"
    echo "build.sh: fatbin compression enabled (--compress-mode=size)"
else
    echo "build.sh: nvcc does not support --compress-mode; building uncompressed fatbins"
fi

START_S=$SECONDS
echo "build.sh: av1gpu v0.14.0 (${AV1GPU_COMMIT:0:12}...), archs '$ARCH_LIST', jobs $JOBS"

# ---------------------------------------------------------------------------
# 1. tarball: cached, SHA-256 verified (the pin is the commit above)
# ---------------------------------------------------------------------------
mkdir -p "$CACHE_DIR"
TARBALL="$CACHE_DIR/av1gpu-${AV1GPU_COMMIT}.tar.gz"
verify_tarball() { echo "${AV1GPU_SHA256}  ${1}" | sha256sum --status -c; }
if [ -f "$TARBALL" ] && ! verify_tarball "$TARBALL"; then
    echo "build.sh: cached tarball failed its SHA-256 check; re-downloading"
    rm -f "$TARBALL"
fi
if [ ! -f "$TARBALL" ]; then
    echo "build.sh: downloading $AV1GPU_URL"
    curl -fsSL --retry 3 -o "$TARBALL.part" "$AV1GPU_URL"
    if ! verify_tarball "$TARBALL.part"; then
        echo "build.sh: FATAL: downloaded tarball's SHA-256 does not match the pin (${AV1GPU_SHA256}) — refusing to build" >&2
        rm -f "$TARBALL.part"
        exit 1
    fi
    mv "$TARBALL.part" "$TARBALL"
fi

# ---------------------------------------------------------------------------
# 2. extract (idempotent) and patch (idempotent)
# ---------------------------------------------------------------------------
mkdir -p "$SRC_DIR"
if [ ! -f "$SRC_DIR/$AV1GPU_TOPDIR/CMakeLists.txt" ]; then
    echo "build.sh: extracting into $SRC_DIR"
    tar xzf "$TARBALL" -C "$SRC_DIR"
fi
SRC="$SRC_DIR/$AV1GPU_TOPDIR"
if [ ! -f "$SRC/CMakeLists.txt" ]; then
    echo "build.sh: FATAL: $SRC/CMakeLists.txt missing after extraction" >&2
    exit 1
fi
cd "$SRC"
for p in "$SCRIPT_DIR"/patches/*.patch; do
    [ -e "$p" ] || continue
    # -R --dry-run succeeds exactly when the patch is already applied.
    if patch -p1 -R --dry-run --silent <"$p" >/dev/null 2>&1; then
        echo "build.sh: $(basename "$p") already applied"
    else
        echo "build.sh: applying $(basename "$p")"
        patch -p1 --forward <"$p"
    fi
done

# ---------------------------------------------------------------------------
# 3. av1gpu static libraries (CMake + Ninja)
# ---------------------------------------------------------------------------
echo "build.sh: cmake configure"
cmake -S "$SRC" -B "$BUILD_DIR" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="$ARCH_LIST" \
    -DCMAKE_CUDA_FLAGS="$COMPRESS_FLAG" \
    -DAV1GPU_TESTS=OFF \
    -DAV1GPU_RECON_JOBS=1
echo "build.sh: building av1gpu (jobs $JOBS)"
cmake --build "$BUILD_DIR" -j "$JOBS"

find_lib() {
    local f
    f=$(find "$BUILD_DIR" -name "$1" -print -quit)
    if [ -z "$f" ]; then
        echo "build.sh: FATAL: $1 not found under $BUILD_DIR" >&2
        exit 1
    fi
    echo "$f"
}
ENC_LIB=$(find_lib libav1gpu_encoder.a)
AV1F_LIB=$(find_lib libav1f.a)
AV1CORE_GPU_LIB=$(find_lib libav1core_gpu.a)
AV1CORE_LIB=$(find_lib libav1core.a)

# ---------------------------------------------------------------------------
# 4. the wrapper: kernels with nvcc, host with g++, one shared library
# ---------------------------------------------------------------------------
# nvcc architecture flags for the wrapper kernels: either the portable
# `-arch=all-major` (matching CMake's `all-major`), or one -gencode pair per
# explicit architecture, translating CMake's architecture suffixes (N / N-real
# -> sm_N cubin, N-virtual -> compute_N PTX) from the same normalized list.
if [ "$ALL_MAJOR" -eq 1 ]; then
    KERNEL_ARCH_FLAGS="-arch=all-major"
else
    KERNEL_ARCH_FLAGS=""
    for a in $(printf '%s' "$ARCH_LIST" | tr ';' ' '); do
        case "$a" in
            *-virtual)
                num="${a%-virtual}"
                KERNEL_ARCH_FLAGS="$KERNEL_ARCH_FLAGS -gencode arch=compute_${num},code=compute_${num}"
                ;;
            *-real)
                num="${a%-real}"
                KERNEL_ARCH_FLAGS="$KERNEL_ARCH_FLAGS -gencode arch=compute_${num},code=sm_${num}"
                ;;
            *)
                KERNEL_ARCH_FLAGS="$KERNEL_ARCH_FLAGS -gencode arch=compute_${a},code=sm_${a}"
                ;;
        esac
    done
fi

mkdir -p "$BUILD_DIR/wrapper"
echo "build.sh: compiling wrapper kernels (nvcc) $KERNEL_ARCH_FLAGS $COMPRESS_FLAG"
"$NVCC" -O3 -std=c++17 -Xcompiler=-fPIC \
    $KERNEL_ARCH_FLAGS $COMPRESS_FLAG \
    -I"$SCRIPT_DIR/wrapper" -I"$CUDA_ROOT/include" \
    -c "$SCRIPT_DIR/wrapper/avifgpu_kernels.cu" -o "$BUILD_DIR/wrapper/avifgpu_kernels.o"

echo "build.sh: linking libavifgpu.so"
# -ffp-contract=off: the blend-weight computation must stay in C#'s exact
# float operand order (no FMA contraction); the kernels use explicit rounding
# intrinsics and are compiled without fast-math for the same reason.
g++ -O2 -std=c++17 -fPIC -ffp-contract=off -shared \
    -I"$SCRIPT_DIR/wrapper" \
    -I"$SRC/av1core/include" -I"$SRC/av1core/src" \
    -I"$SRC/encoder/src" -I"$SRC/av1f/include" -I"$SRC/ingest/src" \
    -I"$CUDA_ROOT/include" \
    "$SCRIPT_DIR/wrapper/avifgpu.cpp" "$BUILD_DIR/wrapper/avifgpu_kernels.o" \
    -o "$BUILD_DIR/libavifgpu.so" \
    -Wl,-soname,libavifgpu.so -Wl,-z,defs \
    -Wl,--start-group \
    "$ENC_LIB" "$AV1F_LIB" "$AV1CORE_GPU_LIB" "$AV1CORE_LIB" \
    -Wl,--end-group \
    -L"$CUDA_ROOT/lib64" -lcudart -lpthread -ldl

mkdir -p "$INSTALL_DIR"
cp "$BUILD_DIR/libavifgpu.so" "$INSTALL_DIR/libavifgpu.so"
chmod 0644 "$INSTALL_DIR/libavifgpu.so"

echo "build.sh: done in $((SECONDS - START_S))s"
echo "build.sh: ldd $INSTALL_DIR/libavifgpu.so:"
ldd "$INSTALL_DIR/libavifgpu.so"