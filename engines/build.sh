#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
base=$PWD
jobs=${JOBS:-8}
build_target() (
  name=$1
  case "$name" in
    pascal|turing|helper|dispatch|vega) archive=strata-f73230dbdb18.tar.gz; sub=engine; target=strata ;;
    blackwell) archive=basalt-3548683.tar.gz; sub=.; target=basalt ;;
    *) echo "Choose pascal, turing, blackwell or vega" >&2; exit 2 ;;
  esac
  case "$name" in
    helper|dispatch) patch="shared/$name.patch" ;;
    *) patch="$name/engine.patch" ;;
  esac
  archive="shared/$archive"
  root="$base/build/$name"
  src="$root/src"
  mkdir -p "$root"
  exec 9>"$root/.lock"
  flock 9
  sha256sum "$archive" "$patch" > "$root/input.new"
  if [[ ! -e "$root/input" ]]; then
    mkdir "$src"
    tar -xzf "$archive" -C "$src"
    (cd "$src/$sub"; GIT_CEILING_DIRECTORIES="$root" git apply --no-index --whitespace=nowarn "$base/$patch")
    mv "$root/input.new" "$root/input"
  elif ! cmp -s "$root/input.new" "$root/input"; then
    echo "Move $root aside before rebuilding changed sources" >&2; exit 1
  fi
  flags=(-G Ninja -DCMAKE_BUILD_TYPE=Release)
  case "$name" in
    blackwell)
      export PATH="${CUDA13:-/usr/local/cuda-13}/bin:$PATH"
      flags+=(-DCMAKE_CUDA_COMPILER="$(command -v nvcc)" -DCMAKE_CUDA_ARCHITECTURES=120 -DBASALT_MODELS=qwen4exp -DBASALT_BUILD_BENCH=OFF) ;;
    vega)
      export ROCM_PATH=${ROCM_PATH:-/opt/rocm-6.3.4}
      export HIP_PATH="$ROCM_PATH" HIP_PLATFORM=amd LD_LIBRARY_PATH="$ROCM_PATH/lib:$ROCM_PATH/llvm/lib:${LD_LIBRARY_PATH:-}" PATH="$ROCM_PATH/llvm/bin:$ROCM_PATH/bin:$PATH"
      flags+=(-DSTRATA_GEOMETRY=q4_lite -DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx900 -DCMAKE_PREFIX_PATH="$ROCM_PATH" -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH" -DCMAKE_C_COMPILER="$ROCM_PATH/llvm/bin/clang" -DCMAKE_CXX_COMPILER="$ROCM_PATH/llvm/bin/clang++" -DCMAKE_HIP_COMPILER="$ROCM_PATH/llvm/bin/clang++" -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_INKLING=OFF -DSTRATA_BUILD_INKLING2=OFF "-DCMAKE_HIP_FLAGS=--rocm-path=$ROCM_PATH -include hip/hip_runtime.h") ;;
    *)
      export PATH="${CUDA12:-/usr/local/cuda-12}/bin:$PATH"
      arch='50-real;75-real'
      if [[ $name == pascal ]]; then arch='50-real;61-real'; fi
      flags+=(-DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_BUILD_HY4_FLASH=OFF -DSTRATA_GEOMETRY=q4_lite -DCMAKE_CUDA_COMPILER="$(command -v nvcc)" -DSTRATA_EXPERIMENTAL_SM60=ON -DSTRATA_WINDOW_MAX_T=16 -DCMAKE_CXX_FLAGS=-DSTRATA_REMOTE_CAP_T=128 -DCMAKE_CUDA_FLAGS=-DSTRATA_REMOTE_CAP_T=128 "-DCMAKE_CUDA_ARCHITECTURES=$arch") ;;
  esac
  cmake -S "$src/$sub" -B "$root/out" "${flags[@]}"
  cmake --build "$root/out" --target "$target" -j "$jobs"
  exe=$(find "$root" -type f -name "$target" -executable ! -path '*/terminal/*' -print -quit)
  test -n "$exe"
  ln -sfn "$exe" "$root/engine"
  echo "Built $root/engine"
  if [[ $name == pascal || $name == turing ]]; then
    python3 "$base/shared/one.py" "$root"
  fi
)
sha256sum -c SHA256SUMS
case ${1:-} in
  vega) build_target helper ;;
  blackwell) build_target dispatch ;;
esac
build_target "${1:-}"
