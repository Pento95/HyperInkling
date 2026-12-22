# Notes

Facts, gotchas and the reasons behind the choices, so they are not re-derived.

## Machine

- RTX 3090 Ti (sm86), 24 GiB, undervolted to 350 W; bf16 tensor cores unlocked: 102 TFLOPS
  measured on a cuBLAS GEMM (stock ~40), 904 GB/s copy bandwidth. Decode is
  bandwidth-bound; the unlock helps prefill.
- 16 cores / 32 threads: builds and servers are pinned to CPUs 0-30 (`taskset`).
- Fedora 44: gcc 16 is the default and nvcc 13.3 rejects it; everything that compiles
  CUDA (the vLLM build, FlashInfer's JIT at first use) needs `CC=gcc-15 CXX=g++-15
  NVCC_PREPEND_FLAGS="-ccbin /usr/bin/g++-15"` (set in `start.sh` and the scripts).
- `/dev/shm` is 52 GB, enough for the 36 GiB KV CPU tier. RAM 62 GB.
- The GPU drives no display: all 24 GiB are free when nothing runs.

## Model (config.json, vLLM's inkling2 code)

- 24 layers, layers 6-17 run 3 passes with shared weights: 48 layer visits per token.
  Each pass has its own KV and conv-state caches; passes 2-3 blend the previous pass's
  messages through rank-64 controllers.
- 20 sliding-window layers (1024) + 4 global (5, 11, 17, 23): 8 global layer visits
  hold the long-context KV, 16 KiB/token in FP8.
- 128 experts, top 8, hidden 2304, expert intermediate 1152 (w13 interleaves gate/up
  rows). Released experts: NVFP4 layers 0-19, MXFP8 layers 20-23.
- Reasoning is always on to some degree (`reasoning_effort`, minimum "none" in the
  chat template still reasons a little); the model reasons in English even for
  Italian prompts. Tool calls: `--tool-call-parser inkling`; reasoning:
  `--reasoning-parser inkling`.
- Images: 20 px patches merged 2x2, one token per 40 px square: ceil(w/40) x ceil(h/40).
  A4 at 147 ppi ~1.3k tokens, at 300 ppi 5,456.

## Why these choices

- **GPTQ, not AWQ**, for the experts: AWQ's input-channel scaling cannot be folded on
  this architecture (w13's input is shared by all 128 experts and all 3 passes behind
  one norm; w2's would fold into the up rows through a tanh softcap). The format is
  still AWQ-layout INT4 g128 asymmetric for Marlin. No bf16 master exists: GPTQ runs on
  the dequantized NVFP4/MXFP8 weights, ~10-13% weight-space error, judged by output KL.
- **FP8 E4M3 KV, emulated, instead of int8 per-token-head**: the model is built for a
  unit-scale FP8 cache (K L2-clipped, V RMS-normalized), the authors' own default on
  DGX Spark; reuses their layout and numerics. The decode trick that made it cheap:
  E4M3 bits shifted into FP16 fields are exactly value * 2^-8 (subnormals too), so the
  attention MMAs run in fp16 and the 2^8 goes into the softmax scale (K) and the
  output (V). Two earlier decodes (via fp32, via integer bf16 bits) were 2-7x slower.
  Upstream (vllm#70581) now has the same encoder and scale with a pair decode and bf16 MMAs:
  we keep its encoder and prefill tiling (BLOCK_M <= 64, one stage: -27% prefill attention time)
  and our decode (-10 to -25% decode attention time at 6 requests; end to end +7% at 32k x 6,
  within noise elsewhere). fp16 MMAs round less than bf16: upstream's exact-equality test
  against the bf16 path differs by up to 8e-4 here (2e-3 tolerance in our patch).
- **Where a decode step goes** (nsys, `bench/profile_spec.sh`, 6 requests, 22.4 ms): Marlin experts 12.0 ms (at bandwidth: ~60 of 128 experts per layer visit, measured
  on captured routing; same-domain requests share only ~7% more), `_w8_kernel` 3.6 ms
  (qkvr, o, the LM head: the small matrices stay at 300-500 GB/s whatever the tile),
  drafter W4 1.4 ms, attention 0.8 ms, the loop's small kernels ~3 ms. The GPU is never
  idle (wall within 1 ms of kernel time) except the 1.5 ms per step of synchronous
  scheduling at one request (async off at 262k).
- **Decode attention, full layers: at least two CTAs per SM.** One request (8 KV heads) had
  10 splits, one CTA per SM, ~570 GB/s on the KV; 21 splits: +3% decode at 32k, +10% at
  128k. 40 or 80 splits gain nothing more.
- **Warm-up requests at boot** (`scripts/warmup.py`, `WARMUP=1`): vLLM's warmup leaves out
  prefills of 65-256 tokens, over 256 not a multiple of 16, a full chunk, and the LM head at
  verify row counts (outside the graphs). Requests at those shapes after `/health`: 14 s on a
  cold Triton cache, 4 s warm; afterwards real traffic compiled one small kernel.
- **INT8 attention on a Triton GEMV, not Marlin**: Marlin W8A16 at one token reached
  ~45% of bandwidth on these small matrices, slower than the bf16 GEMV it replaced.
  The Triton kernel (`ops/linear_w8.py`) reaches 80-90%, and
  projects a full layer's q/k/v (three different inputs) in one launch.
- **Marlin for the experts**: the best MoE W4A16 kernel available here; at decode it reads
  ~900 GB/s.
- **The sconv conv-state cache holds only each step's tail** (vLLM's `SparseSlidingWindowManager`): the
  conv reads cached taps only for a step's first 3 tokens, so a step needs real blocks for
  the window and the drafts in flight, not for its whole prefill chunk. Plus the window below
  each position a later request can resume at: the prompt's end and the shared-prefix junction
  (where requests with the same system prompt diverge; `bench/prefix_hit.py`). It needs the
  prefix-cache retention interval at 0 (vLLM's default), else whole chunks are backed.
- **Host memory in the KV's address range**: `cuMemCreate` with a `HOST_NUMA` location maps
  beside device pages (VMM), and Triton kernels read it unchanged at ~25 GB/s. Decode reads a
  block once per step; prefill attention reads the KV once per query tile, so host pages must
  be staged on the GPU first (FOLLOWUPS, "Tried and dropped").
- **Embeddings via UVA** (HyperQwen's `qwen3_5-embed-uva` mechanism): only the looked-up
  rows cross PCIe; frees ~23k tokens of KV.

## Status page (scripts/status_page.py)

- **A second process in the engine's container**, not a compose service: a service would need
  the GPU (to run `nvidia-smi`), and the launch settings come from the engine's command line.
  `start.sh` execs the engine, so the page's parent is the engine and it exits with it.
- Rates use a 10 s window: vLLM counts a prompt's tokens when its prefill ends.
- It listens where the server does. It reads `/metrics` with `VLLM_API_KEY`, so it asks its own
  visitors for that key: the page never shows more than the API would.
- `vllm:tool_call_parser_invocations` counts streaming deltas, not tool calls: not shown.

## DSpark (speculative decoding)

- **It is a block drafter: it always drafts 7 tokens** (`num_speculative_tokens` must be
  the checkpoint's block size - 1). How many the target *verifies* is set separately with
  vLLM's dynamic speculative decoding, `num_speculative_tokens_per_batch_size`
  (`start.sh` `SPEC_K`); the runner truncates the drafts.
- **A verify step is expensive on this MoE**: 1 + k tokens per request touch far more
  experts than one token (k=7 at one request: Marlin 6.5 ms vs 2.3 ms; the whole step
  15.2 ms vs 7.5). Long windows only pay on predictable text (struct, quoting); chat and
  prose want k=2-3. Hence the per-batch-size schedule.
- **Drafter cost, one request, before the HyperInkling changes: ~2.5 ms of a 7.5 ms
  step.** Base logits over the full bf16 head (0.93 GB, ~1 ms), seven Markov steps each
  reading the folded `(vocab, 256)` projection (7 x 103 MB, 0.85 ms), three dense bf16
  layers (~0.6 ms). Now: base logits through the shared INT8 head, the fold in INT4
  (`HYPERINKLING_DSPARK_FOLD=w4`), the layers in INT4 g128 RTN (`HYPERINKLING_DRAFT_W4`,
  `ops/linear_w4.py`). The bf16 head is no longer kept (0.86 GiB back).
- **Drafter quantization only moves acceptance, never output** (the target verifies every
  draft). Measured on counting (bench/copy_test.py): 6.7 tokens/step all-bf16, 6.6 with
  INT8 head + INT4 layers + INT4 fold.
- **Do not screen the Markov head on the base logits' top-k.** The base logits of later
  block positions are weak; the right token comes from the Markov bias and is often
  outside the base top-64 (counting fell from 6.6 to 2.9 tokens/step). And the head has
  pad rows past `vocab_size` (200,058 of 201,024) that the full path slices off.
- **Acceptance on free text is low by nature**, not a port bug: the original NVFP4
  checkpoint with everything bf16 gives the same 2.3 tokens/step at k=7 as ours, and
  counting reaches 6.7 of 8. Most served tokens are reasoning (English, free text).
- **Memory with DSpark**: +0.3 GiB of weights (INT4 drafter and fold; its Markov
  embedding goes to host RAM) and the draft's global layer in the KV (+2 KiB/token in
  FP8 on the target's 16).
- **Decode CUDA graphs must be given in requests**, `decode_cudagraph_capture_request_sizes`:
  the deprecated token sizes `[1..6]` cover no 8-token speculative decode batch, and vLLM
  then silently runs decode without graphs. A batch larger than every captured size runs
  eagerly too: `start.sh` derives the sizes from `MAX_SEQS` (every count to 8, then steps).
  At 12 requests that is 650 vs 381 tok/s against sizes 1-6, for ~1.5k tokens of KV.
- **A drafter-only INT4 copy of the LM head for the base logits does not pay**:
  393 vs 550 us at 7 rows, worse from 21 rows up (the W4 kernel reaches
  ~500 GB/s against INT8's ~900 on this 201k x 2304 shape), -1.5% step time at one
  request for 0.23 GiB (~12k tokens of context). Revisit only with a faster W4 GEMV.
- **Drafter KV in FP8 needed the drafter's `Attention` to get a cache config** (without
  one it is always bf16, whatever `kv_cache_dtype` the speculative config says) and a
  FlashAttention impl that only writes KV (FlashAttention refuses fp8 on SM8x; the draft
  attention runs in `block_decode_attention`, which reads the emulated E4M3 cache). Its
  pages then pack with the target's instead of being padded to them: a BF16 draft KV costs
  ~18% of the context (258k against 315k tokens). Upstream forces BF16 for the DSpark draft
  (vllm#70581); `HYPERINKLING_DRAFT_KV_FP8=1` (default) keeps it FP8. For DFlash2 it costs no
  acceptance: the draft's |K| stays under 14 and |V| under 72 (E4M3 saturates at 448), offline
  3.35 tokens per step against 3.34 exact.
- **Longest request** (DSpark, vision tower on the GPU, 8 requests, FP8 KV): 364k,
  378k with async off (`docs/memory_matrix.tsv`). The global layers hold almost all of it; async scheduling costs
  ~14k tokens (two in-flight tails) for +3-4% decode.
- **The KV pool keeps `KEEP_FREE_GB` (2 GiB) free after warmup, not vLLM's ~3.25.** With `MAX_LEN=auto` vLLM
  sizes the extensible KV cache from the memory free after warmup, less the larger of the activation peak T (1.57
  GiB) and torch's reservation growth G (2.07), plus a margin `max(1 GiB, 0.75 T)` (`measure_kv_cache_bytes`).
  Under load (the longest request, then 8 x ~40k, 8 x 30k, 16 x 6k, a wave as wide as `MAX_SEQS` and 80 DocVQA
  pages, together; `bench/memory_stress.py` with `bench/quality_battery.py`), 2.0 held at 8, 16 and 64 requests, with the
  vision tower in host RAM and with 1240x1760 pages and the CPU tier; 1.5 held at 8 and 64; 1.0 ran out of memory
  (`torch.OutOfMemoryError`). The amount never goes below T. 2.0 is +27% of pool at 8 requests, +37% at 64.
  `GPU_UTIL` between 0.95 and 0.98 changes nothing: the headroom binds, not the budget. Upstream: vllm#68184.
- **Measure the context limit with `MAX_LEN=auto`.** vLLM checks a fixed limit before the
  warmup (without the transient activations and CUDA graphs, ~1.5 GiB here, so its estimate
  is optimistic) and again after it; `--max-model-len -1` fits the limit after warmup in one
  boot. That needs nothing sized by `max_model_len`: the drafter computes its RoPE angles
  instead of a table (a 1M table would cost ~25k tokens).
- **Vision tower in host RAM** (`HYPERINKLING_VISION_HOST=1`, each layer copied in before
  it runs): +27 ms per A4 page at 150 ppi, and as much context as no vision at all.
- **vLLM's adaptive verification does not run on Inkling**: it needs decode graphs with
  per-request query lengths, and `InklingSconvBackend` declares none. What would have to
  change (sconv builder, the decode combine kernel's row bound, ...) is mapped in a code
  investigation (docs/varlen-decode-investigation.md, FOLLOWUPS 7). `adaptive_k.py` chooses one length per step instead,
  on by default with candidates 2,4,7 (~5k tokens of decode graphs; 1,2,3,4,5,7 costs
  ~14k, for little more speed).
- basalt (jesdga95/basalt, MIT, Blackwell only) runs the same drafter: its draft policy
  picks each window by expected tokens per ms, from stated per-draft chances
  (`include/basalt/spec/draft_policy.hpp`); vLLM's `enable_adaptive_verification` is the
  same idea.

## DFlash2 (the default drafter)

- **`incoai/Inkling-2-Mini-DFlash2`, 5 layers with a 2048-token window, 16 candidates per
  position and a selector that walks them.** vLLM's generic DFlash2 path got three things wrong
  for Inkling 2 (vllm#71067 and #70442): the capture ids (DFlash
  adds 1; Inkling 2 captures each visit's input and appends the final-norm output), the
  target's `embed_norm` on the shared embeddings (without it no draft is accepted), and the soft
  cap on the selector's summed scores (`selector_softcap_mode`). The drafter's own SGLang patch
  and an independent llama.cpp port make the same three fixes.
- **On SM8x the draft's attention runs in `block_decode_attention`** (`BlockDraftImpl`,
  `dspark.py`): vLLM picked FlashInfer for the fp8 cache (FlashAttention 2 has no fp8 kernel), which
  has no full CUDA graphs for the draft, so the draft ran eagerly: 191 tok/s at one request
  against 268-271 with the graphs, and FlashInfer's workspace cost ~64k tokens of KV. The window is
  `sliding_window - 1` keys before the block, as the draft was trained.
- **Draft linears INT4, LM head INT8 shared with the target**, as for DSpark: acceptance unchanged
  (4.02 tokens per step against 3.86-3.95 in bf16), +15% speed, +61k tokens of KV.
- **Where each drafter wins** (one RTX 3090 Ti, `bench/spec_bench.py`, `extract_bench.py`,
  `context_bench.py`, `scripts/quick_bench.py`): DFlash2 +30-45% on chat, code and structured
  output at 0.2-0.5, +12% decode on document extraction with pages, +20-40% at 8-64 requests (it
  still beats no speculation at 64, where DSpark loses 23%). DSpark +10-30% on 8-32k-token documents
  summarized whole: its global layer sees the whole document, DFlash2's window 2048 tokens. A 3090
  field report (issue #3) puts the crossover between ~1k and ~3k tokens of prompt, whatever the
  number of requests. At 128k they are even, both ~1.8x no speculation. The context lookup adds
  2-3% to DFlash2.
- **The lookup's point masses on DFlash2's sparse draft-logits cache**: the cache clears only the
  candidates it wrote last, so a point mass would leave its token at 0 the next step and rejection
  sampling would no longer be exact. `ContextLookup.claim_candidates` records the token as the
  step's candidates (`tests/test_lookup_dflash2.py`).

## Gotchas met

- **`git am` drops a bracketed subject prefix**: `scripts/setup-vllm.sh` uses
  `--keep-non-patch`, or the commit loses `[hyperinkling]` and `build-image.sh` refuses it.

- **Images above the profiled size hang forever.** vLLM accepts an image only if it fits
  the encoder compute budget, max(prefill chunk, largest profiled image). Inkling
  profiled 2048 px squares (2704 tokens) and `--limit-mm-per-prompt` width/height can
  only shrink that, so an A4 page at 300 ppi (5,456 tokens) passed validation and then
  waited with no error. Fixed in `processing.py` (the override can grow the profiled
  page up to 4096 px); `start.sh` sets `IMAGE_MAX_W`/`_H` and `--encoder-cache-size`.
  Upstream: vllm#71169, which also cuts the profiled page to the largest grid within
  `seq_len`; ours does not (our `MAX_LEN` is far above a page).
- **`disable_any_whitespace` did nothing for Inkling**: its parser wraps JSON in a structural
  tag, where the xgrammar backend ignores the flag (vllm#68990; drop our part when it merges).
- **Inkling tool calls have no grammar upstream** (`structural_tag_model = None`): `strict` and
  `tool_choice: required` change nothing, and on arguments with an array of objects the model
  can write `}` for `]` at p ~ 1 (prefill and decode agree, DSpark or not, the original checkpoint too).
  `HYPERINKLING_TOOL_GRAMMAR` constrains the tool blocks from the first token (the triggers are
  token ids) and makes `required`, a named tool and `parallel_tool_calls: false` hold. vLLM rewrites invalid arguments in the
  history to `{}`, so a model cannot see its own broken call.
- **The model calls tools the request never offered** (issue #4: one `write_file` tool, "save that
  to a file": 9 of 12 answers call `list_directory` or `bash`; its reasoning lists tools that are
  not there). A grammar only moves the failure: the name forced in the payload gives `write_file`
  with made-up arguments (6 of 6); a grammar from the block header (only declared tools at all)
  gives no bad call but loops reasoning and text to `max_tokens` (7 of 12); reasoning only before
  text cuts the loops (2) but brings made-up calls back (3). So the name stays free and the client
  rejects it, as upstream does for other models (vllm#67684). With any strict tool in the request
  every call keeps a declared name (the strict schemas need it), so an undeclared tool comes out as
  a declared one there.
- **Streamed tool arguments were quadratic** (fixed upstream by vllm#69297): the parser
  re-read the whole call at every delta and stalled the API server; 5,000 characters cost
  1.6 s of CPU, now 0.04 s.
- **A prefix hit answers slightly differently from a recompute** (`bench/prefix_hit.py`: mean total
  variation 0.03-0.06, cold against cold 0.002-0.015), except when the hit is at a multiple
  of the prefill chunk. Likely the chunk split (another batch, another Marlin block); not proven.
- **`/dev/shm` leaks**: a stopped server can leave `vllm_offload_*` and `vllm_mm_*` files (6 GB each for the
  image cache); `start.sh` removes them, and the tier needs the previous server's memory back first.
- **The KV CPU tier needs prefix caching on**; it worked first time with Inkling's
  hybrid groups.
- **Greedy output depends on the verify length.** Each `SPEC_K` runs different kernel
  shapes, so near-ties resolve differently: compare a speculative change against `SPEC=off`
  (or the same `SPEC_K`), never across k.
- **Run-to-run repeatability**: `moe_align_block_size` puts an expert's rows in atomic order;
  past `block_m` rows a row lands in another Marlin block and its result moves by 1 bf16 ulp,
  which flips experts down the sequence. `order_rows` (`ops/moe_marlin.py`,
  `HYPERINKLING_MOE_ORDER`, 0.44% of a step at 6 requests, nothing at 1) sorts them: the
  original against itself is KL 0 at every position (prefill, one request at a time, no
  speculation, no prefix cache). Generation with the served defaults is not repeatable, even
  one request at a time (8 greedy prompts twice: 2 with the same tokens): the adaptive verify
  length follows wall time and the drafts are sampled, so kernel shapes change. Not isolated. `bench/diverge.py` finds the first differing layer visit.
- **A test chain must not `wait` with no argument** while `start_server` has a server in the background: it waits for
  the server too (`server-lib.sh`). Check a long chain on a timer; a stalled one looks like a busy GPU in `nvidia-smi`.
- **KL on long contexts**: the 22 transcripts average 1.5k tokens (2.7k at most); a KV format is judged at 64k-128k
  against bf16 KV on the same weights (the original does not fit), with prefill chunks that read the cache.
- **KL: compare medians.** A small numeric difference flips an expert and the rest of the
  sequence follows, so a few positions dominate the mean. Image-pad positions must be excluded
  (token id 200054; prompt_logprobs are keyed by token id).
- **Doubling calibration (332k tokens) changed nothing** measurable vs 166k.
- **`--uvicorn-log-level warning` hides "Application startup complete"**: wait on
  `GET /health` instead. Every wait gets a deadline.
- **`pkill -f '<pattern>'` kills the calling shell** when the pattern is in its own
  command line: use `pgrep -f '[v]env/bin/vllm serve'`.
- **Nsight `stop_profile` blocks for a minute or more** while the report is written; the
  server keeps serving. A killed API server under nsys can linger without the GPU:
  check `nvidia-smi --query-compute-apps` and the port owner before trusting a restart.
- **Client-side benchmarks with a shared prefix under-report prefill**: most of the prompt
  is served by the cache. Use `bench/metrics_window.py` for server-side numbers.
- **Mean TTFT under 6-way load is mostly queueing** when more than `MAX_SEQS` requests
  are offered.

## Data

- Calibration sources (one file each, `data/calib-src`): NousResearch/hermes-function-
  calling-v1 (Apache-2.0), pixparse/docvqa-single-page-questions (MIT),
  ise-uiuc/Magicoder-Evol-Instruct-110K (Apache-2.0), wikimedia/wikipedia 20231101.it
  (CC-BY-SA), HuggingFaceH4/ultrachat_200k (MIT).
- `bench/quality_battery.py` and `bench/extract_bench.py` run on public data
  (`bench/quality-data/`, downloaded by `quality_battery.py download`).
