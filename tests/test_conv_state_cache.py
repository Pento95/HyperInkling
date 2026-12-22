"""The KV groups of the served model (full, window 1024, conv state, drafter) in vLLM's KV
cache manager: a prefill chunk backs only the conv-state tail, and prefix hits land on the
shared-prefix junction and at the end of an extended prompt. No GPU.

    venv/bin/python -m pytest -q tests/test_conv_state_cache.py
"""

import pytest
import torch

from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import (
    DFlashSlidingWindowManager,
    FullAttentionManager,
    SlidingWindowManager,
    SparseSlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
from vllm.v1.request import Request

BLOCK, WINDOW, DRAFTS, ALIGN = 8, 4, 7, 64
CONV = 2  # the conv state's group


class _Cache:
    def __init__(self, chunk):
        init_none_hash(sha256)
        self.chunk, self.hasher = chunk, get_request_block_hasher(BLOCK, sha256)

        def spec(block):
            return AttentionSpec(block_size=block, num_kv_heads=1, head_size=1, dtype=torch.float32)

        drafts = {"num_speculative_tokens": DRAFTS, "max_in_flight_steps": 2, "num_lookahead_tokens": DRAFTS}
        layers = [
            FullAttentionManager.layer_config(spec(ALIGN)),
            SlidingWindowManager.layer_config(spec(ALIGN), sliding_window=1024),
            SparseSlidingWindowManager.layer_config(  # as InklingConvState asks for
                spec(BLOCK), sliding_window=WINDOW, same_step_hits=False, **drafts),
            DFlashSlidingWindowManager.layer_config(spec(ALIGN), sliding_window=1024, **drafts),
        ]
        groups = [KVCacheGroup({f"l{i}": c.spec}, c.manager_config, c.spec.block_size, False)
                  for i, c in enumerate(layers)]
        self.manager = KVCacheManager(
            KVCacheConfig(num_blocks=20000, kv_cache_tensors=[], kv_cache_groups=groups,
                          prefix_cache_retention_interval=0, hash_block_size=BLOCK),
            max_model_len=100000, scheduler_block_size=ALIGN, hash_block_size=BLOCK,
            enable_caching=True, max_in_flight_tokens=2 * chunk,
        )

    def prefill(self, req_id, ids):
        """Prefill in chunks; returns the prefix hit and the most conv blocks held."""
        manager = self.manager
        free = manager.block_pool.get_num_free_blocks()
        request = Request(request_id=req_id, prompt_token_ids=ids, pooling_params=None,
                          sampling_params=SamplingParams(max_tokens=1), block_hasher=self.hasher)
        manager.new_step_starts()
        blocks, hit, request.shared_prefix_boundary = manager.get_computed_blocks(request)
        pos, first, held = hit, {"num_new_computed_tokens": hit, "new_computed_blocks": blocks}, 0
        while pos < len(ids):
            step = min(self.chunk, len(ids) - pos)
            assert manager.allocate_slots(
                request, step, num_lookahead_tokens=DRAFTS, **first) is not None
            first, pos = {}, pos + step
            request.num_computed_tokens = pos
            conv = manager.get_blocks(req_id).blocks[CONV]
            held = max(held, sum(not b.is_null for b in conv))
        assert not any(b.is_null for b in conv[(pos - WINDOW + 1) // BLOCK :])  # the next step's taps
        # Two decode steps in flight, 1 + DRAFTS tokens each; then every draft is rejected.
        for _ in range(2):
            request.append_output_token_ids([0] * (1 + DRAFTS))
            assert manager.allocate_slots(
                request, 1 + DRAFTS, num_lookahead_tokens=DRAFTS) is not None
            request.num_computed_tokens += 1 + DRAFTS
            request.num_in_flight_tokens += 1 + DRAFTS  # as the scheduler does
        conv = manager.get_blocks(req_id).blocks[CONV]
        accepted = request.num_computed_tokens - 2 * DRAFTS
        assert not any(b.is_null for b in conv[(accepted - WINDOW + 1) // BLOCK :])
        manager.free(request)
        assert manager.block_pool.get_num_free_blocks() == free  # nothing leaks
        return hit, held


@pytest.mark.parametrize("chunk", [1024, 2000, 2048])
@pytest.mark.parametrize("shared,total", [(1000, 6052), (2344, 3076), (3000, 6052), (4090, 6052)])
def test_shared_prefix_hit_away_from_a_step_end(shared, total, chunk):
    """Requests sharing only their first tokens (a system prompt, then different pages)
    resume at the junction from the third on."""
    cache = _Cache(chunk)
    runs = [cache.prefill(str(k), [*range(shared),
                                   *range(10**6 * (k + 1), 10**6 * (k + 1) + total - shared)])
            for k in range(4)]
    assert [hit for hit, _ in runs[2:]] == [shared // ALIGN * ALIGN] * 2
    assert max(held for _, held in runs) <= 24  # a whole chunk would be 128 or more


@pytest.mark.parametrize("chunk", [1024, 2048])
@pytest.mark.parametrize("prompt_len", [3000, 3008, 2049])
def test_follow_up_hits_at_the_end_of_the_prompt(prompt_len, chunk):
    cache = _Cache(chunk)
    cache.prefill("a", list(range(prompt_len)))
    hit, _ = cache.prefill("b", list(range(prompt_len + 500)))
    assert hit == prompt_len // ALIGN * ALIGN
