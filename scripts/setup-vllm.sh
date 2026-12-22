#!/bin/bash
# Recreate ./vllm: vllm-project/vllm main at the commit in patches/BASE, plus one commit per
# patch on branch hyperinkling/sm86: vllm-71067-dflash2.patch (vLLM PR #71067, Inkling 2
# DFlash2 drafts, still open) and HyperInkling's sm86 port, vllm-hyperinkling-sm86.patch.
# Then build with scripts/build-vllm.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
base=$(cat patches/BASE)
if [ ! -d vllm/.git ]; then
	git clone --filter=blob:none https://github.com/vllm-project/vllm.git vllm
fi
cd vllm
git cat-file -e "$base^{commit}" 2>/dev/null || git fetch --filter=blob:none origin "$base"
git checkout -B hyperinkling/sm86 "$base"
git am --3way --keep-non-patch ../patches/vllm-71067-dflash2.patch \
	../patches/vllm-hyperinkling-sm86.patch
git log --oneline -3
