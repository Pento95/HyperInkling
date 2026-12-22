# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A port of Inkling 2 Mini (upstream vLLM runs it on Ampere since #69165, but its checkpoint leaves little room for context on 24 GiB) to
one RTX 3090 Ti (sm86, 24 GiB), plus a requantized checkpoint that fits. Three parts: a pinned
vLLM with two patches, a model-preparation pipeline (`prepare/`), and a server with measured
defaults (`start.sh`). README.md has the numbers, NOTES.md the reasons behind every choice and
the gotchas already met, FOLLOWUPS.md what comes next, by phase. Read NOTES.md
before changing a design decision: most alternatives were already tried and measured.

## The vLLM checkout and the patch (most important workflow)

`vllm/` is not in git here. It is a clone of vllm-project/vllm at the commit in `patches/BASE`,
with two commits on branch `hyperinkling/sm86`: `patches/vllm-71067-dflash2.patch` (our open PR
#71067; drop it once merged) and, on top, the port as **one commit**,
`patches/vllm-hyperinkling-sm86.patch` (`scripts/setup-vllm.sh` recreates it). It is an editable install in
`venv/`, so Python/Triton edits under `vllm/` take effect on the next server start, no rebuild.

All the real model code lives in `vllm/vllm/models/inkling2/nvidia/` (`model.py`, `loop.py`,
`moe.py`, `attention.py`, `ops/*.py`). Changes made there exist only in `vllm/` until the patch
is regenerated. Keep it a single commit:

```bash
cd vllm && git add -A && git commit --amend --no-edit   # update the commit message if scope changed
git format-patch -1 --stdout > ../patches/vllm-hyperinkling-sm86.patch
```

The commit message is the authoritative list of what the port changes; keep it current.

Key mechanisms of the port (spread across several files):
- `patches/BASE` is a commit of vLLM main, which runs
  Inkling 2 on SM80/86/89 (#69165) with a software FP8 KV (#70581). On top, sm8x takes
  the SM12x (consumer Blackwell) Triton path (`use_sm12x_path`, PDL compiled out: `ops/pdl.py`).
- Routed experts: INT4 g128 asymmetric in AWQ layout (quant format `int4_awq`), GPTQ-calibrated,
  run by Marlin MoE (`ops/moe_marlin.py`).
- Attention, LM head and token embeddings are converted to INT8 **at load time**
  (`ops/linear_w8.py`, `model.py`), toggled by `HYPERINKLING_{ATTN,HEAD,EMBED}_W8` and
  `HYPERINKLING_EMBED_UVA` (embeddings in pinned host RAM).
- FP8 E4M3 KV cache in software on sm8x: upstream's encoder and prefill tiling (#70581); the
  decode is ours (`_load_fp8_kv`, `ops/attention_sm90.py`): one byte per element into fp16
  as value·2⁻⁸, fp16 MMAs, the 2⁸ in the softmax scale / output (faster than upstream's
  pair decode with bf16 MMAs at several requests).
- sconv conv-state cache: only each step's tail has real blocks (vLLM's
  `SparseSlidingWindowManager`, on while the prefix-cache retention interval is 0, the default);
  the conv skips stores into the null block.
- Loop controllers and sconv taps on Triton batched GEMVs (`ops/bgemv.py`).
- Marlin rows in a fixed order per expert (`order_rows`, `HYPERINKLING_MOE_ORDER`): the same
  prefill alone gives the same numbers bit for bit (generation with DSpark does not repeat).
- Tool calls: `HYPERINKLING_TOOL_GRAMMAR` (`vllm/parser/inkling.py`), xgrammar on the tool blocks.
- `HYPERINKLING_CAPTURE_DIR` enables the MoE input/routing capture hook used by GPTQ.
- DFlash2 speculative decoding (the default, `SPEC=dflash2`, drafter in `DFLASH2_MODEL`):
  `Inkling2DFlash2SpeculatorConfig`/`Inkling2DFlash2Speculator` (`models/inkling2/speculator*.py`,
  vllm#71067, its own patch); on sm8x the draft's attention is
  `BlockDraftImpl` (`dspark.py`, `block_decode_attention`, full CUDA graphs), the draft linears
  INT4, the lookup claims its point masses in DFlash2's sparse draft-logits cache.
- DSpark speculative decoding (`SPEC=dspark`): the block drafter always drafts 7;
  `SPEC_K` sets how many the target verifies per batch size (vLLM dynamic speculative
  decoding). Drafter layers and Markov fold INT4 (`ops/linear_w4.py`), base logits from the
  shared INT8 head, draft KV FP8 through a KV-write-only FlashAttention impl (`dspark.py`).
  Online verify length (`HYPERINKLING_SPEC_ADAPTIVE`, default 2,4,7):
  `vllm/v1/core/sched/adaptive_k.py`. Context lookup drafts (`HYPERINKLING_LOOKUP`,
  default on): `ops/lookup.py`.
- KV pool sized from the memory free after warmup, less `KEEP_FREE_GB` (default 2 GiB, never
  below the measured activation peak) instead of vLLM's ~3.25 GiB margin
  (`HYPERINKLING_KV_KEEP_FREE_GIB`, `v1/worker/extensible_kv_cache.py`).
- Images over the profiled page are scaled down in `processing.py` (`fit_to_budget`);
  `HYPERINKLING_VISION_HOST=1` streams the vision tower from host RAM per layer (`model.py`).
- The small loop kernels carry the reference numerics (fixed summation orders, no FMA
  contraction): any fusion must be checked bitwise against the unfused path.

## Commands

The machine needs `CC=gcc-15 CXX=g++-15 NVCC_PREPEND_FLAGS="-ccbin /usr/bin/g++-15"` for
anything that compiles CUDA (nvcc 13.3 rejects Fedora 44's gcc 16); the scripts set it.
Long-running work is pinned to CPUs 0-30 with `taskset`.

```bash
scripts/setup-vllm.sh                 # recreate vllm/ from BASE + patches
scripts/build-vllm.sh                 # build into venv/ (sm86 only, ~30-60 min)
./start.sh                            # production server, port 8080; every knob is an env var
PORT=18030 ./start.sh                 # test instance on another port
PROFILE=<name> ./start.sh             # Nsight Systems; POST /start_profile, /stop_profile
scripts/serve-try.sh <log> [args]     # short-context eager boot of the original checkpoint, :18030

venv/bin/python -m pytest -q tests/                          # needs the GPU, except test_{auth,status_page,tool_grammar,json_whitespace,adaptive_k,conv_state_cache}.py
venv/bin/python -m pytest -q -s tests/test_bgemv.py -k <name>  # one test, with timings
ruff check bench prepare tests scripts                        # lint: ruff 0.17.6 (as CI), rules in ruff.toml
```

CI (`.github/workflows/checks.yml`, no GPU): the patches apply to BASE, ruff, shell syntax,
the wizard. Release side: `scripts/status_page.py` (+ `.html`, the dashboard `start.sh` runs), `scripts/wizard.py` (questions -> `.env`, from `docs/memory_matrix.tsv`),
`Dockerfile` + `docker-compose.yml` + `scripts/build-image.sh` (vLLM's own Dockerfile on
`./vllm`, sm86 only),
`bench/memory_matrix.sh` (longest request per knob combination: one boot each with
`MAX_LEN=auto`, which vLLM fits after warmup). Benches that boot `start.sh` pass `ENV_FILE=`
(measure the defaults, not the `.env`) and `WARMUP=0`.

Benchmarks and quality (all need a running server):
- `bench/context_bench.sh <name>`: the README speed table (8k/32k context, 1 and 6 requests,
  with and without DSpark; prefill on unseen prompts, decode on prefix hits).
- `bench/metrics_window.py [seconds] [port]`: server-side throughput/TTFT; use this, not
  client-side numbers (client TTFT hides prefix-cache hits).
- `scripts/quick_bench.py [concurrency] [max_tokens]`: quick client-side decode check.
- `bench/kl_eval.py gen|score|compare`, `bench/kl_sweep.sh`: teacher-forced KL against the
  original checkpoint (`data/calib/eval.jsonl`, 22 held-out transcripts), one request at a
  time so runs are comparable.
- `bench/spec_bench.py [port] [max_tokens] [temp|user]`: decode and draft acceptance per kind
  of text, at concurrency 1 and 6 (`user` = 0.2 for structured output, 0.5 otherwise).
  Sampling noise is about +-5%: decide on temperature 0 and step times.
- `bench/loop_eval.py cases.jsonl out.json`: share of answers in a repetition loop per
  sampling setting; cases are chat requests (tools are declared, never run).
- `bench/evalscope_perf.sh <name> [port]`: 10 minutes of AA-LCR prompts (256-64k tokens) with
  `metrics_window.py` alongside. `bench/profile_spec.sh`: kernel time per step under nsys.
- `bench/quality_battery.py download|run`: GSM8K, Hermes tool calls, DocVQA as strict JSON,
  on public data (`bench/quality-data/`, not in git); compare two servers at the same settings
  (`--effort` sets reasoning_effort; output tokens per task are reported).
- `bench/tool_json.py [port] [repeats]`: validity of nested, strict, forced and long streamed
  tool calls.
- `bench/extract_bench.py`: document extraction on public data (shared Italian system
  prompt, 1-3 DocVQA pages, JSON or summary), closed loop with `metrics_window.py` alongside;
  `--save-cut DIR` keeps the replies cut at max_tokens (reasoning loops) with their token ids.
- `bench/greedy_ref.py save|compare`, `bench/copy_test.py`: output and acceptance checks.
- `bench/prefix_hit.py [port]`: prefix hits of requests sharing only a system prompt, and warm
  answers against cold ones.
- `bench/diverge.py`: first layer visit where two runs of a request differ (capture hook).
- `bench/memory_stress.py [port] [burst]`: peak GPU memory under waves of long requests (run
  `quality_battery.py run docvqa` alongside); how `KEEP_FREE_GB` was chosen.
- `bench/w4_gemv.py`, `bench/w8_gemv.py`: W4/W8 GEMV tiles against a grid search (no server).
- `bench/long_decode.py`, `bench/offload_test.py`, `bench/moe_kernels.py`.

Model preparation (`prepare/`): `build_calib.py` → `replay_capture.py` → `gptq_experts.py`
(see README "Model preparation"); `quantize_experts.py` is the round-to-nearest baseline,
`int4_awq.py` the packing shared by both.

## Operational rules

Machine-specific rules (other engines on the GPU, who runs the server, ...) are in
CLAUDE.local.md, not in git.

- Servers started from a Claude session die with it: run long-lived ones in tmux.
- `start.sh` refuses to start if the port is taken. Two engines cannot share the 24 GiB.
- `--uvicorn-log-level warning` hides "Application startup complete": wait on
  `GET /health` with a deadline. `GET /` is 404 by design.
- Scripts that boot a server use `scripts/server-lib.sh`: it refuses a busy GPU or port and
  stops only its own server.
- Never `pkill -f '<pattern>'` (it matches and kills the calling shell); use
  `pgrep -f '[v]env/bin/vllm serve'`.
- After killing a server (especially under nsys), check `nvidia-smi --query-compute-apps`
  and the port owner before trusting a restart.
- Not in git: `vllm/`, `venv/`, `models/`, `data/` (~70 GB of captures), `.local/` (logs,
  profiles). Pushing to GitHub or Hugging Face needs the owner's go-ahead.
