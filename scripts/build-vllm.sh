#!/bin/bash
# Build vLLM (checkout in ./vllm) for sm86 only, into ./venv.
#   VLLM_DIR / VENV: another checkout or venv (e.g. a rebase beside production);
#   BUILD_CPUS (default 0-30): the CPUs the build is pinned to.
set -euo pipefail
cd "$(dirname "$0")/.."
VLLM_DIR=${VLLM_DIR:-vllm} VENV=${VENV:-venv} BUILD_CPUS=${BUILD_CPUS:-0-30}
# Pin the whole build (nvcc, cc1plus, cargo, which sizes its job count from this
# affinity); the default leaves one of the 32 hardware threads free.
if [ -z "${HYPERINKLING_PINNED:-}" ]; then
	HYPERINKLING_PINNED=1 exec taskset -c "$BUILD_CPUS" "$0" "$@"
fi
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-$(nproc)}"
[ -d "$VENV" ] || uv venv "$VENV" --python 3.14
source "$VENV/bin/activate"
cd "$VLLM_DIR"
uv pip install -r requirements/build/cuda.txt
uv pip install -r requirements/cuda.txt
export TORCH_CUDA_ARCH_LIST="8.6" MAX_JOBS="${MAX_JOBS:-16}" NVCC_THREADS=${NVCC_THREADS:-2} CUDA_HOME=/usr/local/cuda
# nvcc 13.3 rejects gcc 16 (the Fedora 44 default); gcc-15 is installed alongside.
export CC=gcc-15 CXX=g++-15 CUDAHOSTCXX=g++-15 NVCC_CCBIN=g++-15
uv pip install -e . --no-build-isolation -v
python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, torch.cuda.get_device_capability())"
