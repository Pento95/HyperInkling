# Per-request verify length in one decode batch (FOLLOWUPS 7)

vLLM's adaptive verification replays FULL decode graphs whose requests have different query
lengths (1 to `L` tokens; the device `query_start_loc` holds them, the host only an upper
bound). On Inkling 2 it fails with "InklingSconvBackend allows none". Paths below are under
`vllm/vllm/models/`. `dev_total` is `query_start_loc[num_reqs]` on the device, `CPU_total`
`query_start_loc_cpu[-1]`; with trimming `dev_total <= CPU_total <= padded`.

## Where it fails

`InklingSconvMetadataBuilder` (`inkling/nvidia/sconv_swa_attn.py`) declares `UNIFORM_BATCH` and
does not override `get_varlen_cudagraph_max_query_len`, so its bound is `None`. Its kernels need
no uniform batch: the conv and the attention prologue read each token's request, start and slot
from the device, skip writes where `slot < 0`, and treat padding rows (start 0) as harmless.

## Changes needed, smallest first

1. `InklingSconvMetadataBuilder`: return the largest decode query length from
   `get_varlen_cudagraph_max_query_len`.
2. Decode combine kernel and single-split path (`inkling2/nvidia/ops/attention.py`): rows past
   the host's `num_actual_tokens` are zeroed today; use the device `cu_seqlens_q[num_reqs]`
   instead, so partials of trimmed rows are never read.
3. The host `max_query_len` given to the Inkling 2 builder must be an upper bound (`1 + k_max`),
   the same at capture and replay: it sizes `plan_decode_attention`, the verify block and the
   SM90 grid. Assert it.
4. A test: requests of 3 and 8 tokens in one graph captured at the uniform maximum, against
   per-request eager runs.

## To check before writing it

- Does the runner set the device `seq_lens` to computed + trimmed query length? Every kernel takes
  `past = seq_lens - q_len` from the device.
- Are `positions`, `input_ids` and the `slot_mapping` tail (-1 from `dev_total`) compacted to the
  device `query_start_loc` before the builders run?
- `InklingSconvMetadataBuilder.build` reads `int(query_start_loc_cpu[-1])` as `num_actual_tokens`:
  under trimming that is `CPU_total`, not `dev_total`.
