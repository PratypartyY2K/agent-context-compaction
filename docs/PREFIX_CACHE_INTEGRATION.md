# Prefix-cache integration

Status: implemented and experimentally evaluated on feature/prefix-cache-integration (PR #24). Default disabled; not merged into the frozen final-submission branch.

## Architecture

The existing 4-bit NF4 MiroThinker-v1.0-8B server retains its thinking, sampling, temperature, top-p and finalization controls. Agent orchestration, retrieval, evidence validation and off/native/sync/async/truly_async compaction policies are unchanged. Do not merge the historical prefix-cache server wholesale: it predates these controls.

The server uses one process-local DynamicCache slot protected by the existing generation lock. It tokenizes the complete request with the current chat template, compares exact token IDs against the retained prompt, and crops to the longest matching prefix, leaving at least one input token uncached. Transformers 4.53.3 receives the full logical prompt and past_key_values; its generation preparation slices the actual forward input to the suffix and derives cache positions. Generated output is sliced at the full prompt length.

After generation, retain only prompt KV entries up to the configured cap, not generated tokens. Clone cropped tensors when their backing storage exceeds their logical size. Disabling caching clears the slot; mismatches, incompatible returned cache state and exceptions handled by the completion endpoint invalidate it. Framework-level validation errors before endpoint entry are not covered by this invalidation. There is no automatic uncached retry on generation failure.

## Configuration

| Setting | Default | Meaning |
|---|---|---|
| MIRO_PREFIX_CACHE | 0 | Enable by default with 1 |
| MIRO_PREFIX_CACHE_MAX_TOKENS | 4096 | Maximum retained prompt tokens; 0 disables retention |
| MIRO_PREFIX_CACHE_VERIFY | 0 | Enable experimental forward/storage assertions and local numerical diagnostic endpoint |
| Request prefix_cache | null | Boolean override; null uses server default |

Run from agent/apps/miroflow-agent in the existing inference environment:

```bash
export MIRO_PREFIX_CACHE=0
export MIRO_PREFIX_CACHE_MAX_TOKENS=4096
export MIRO_PREFIX_CACHE_VERIFY=0
python -m uvicorn inference.miro_server:app --host 127.0.0.1 --port 61002
```

Use prefix_cache=true in individual chat completion requests to opt in. usage.prompt_tokens counts the full logical prompt; usage.prompt_tokens_details.cached_tokens reports reused tokens for cache-enabled requests. Newly processed prompt tokens equal the difference. Disable verification for timed experiments. The debug/prefix-numerics endpoint is intended only for local diagnostics.

## Compatibility and limits

Validated on Python 3.11.13, PyTorch 2.5.1+cu124, Transformers 4.53.3, RTX A4500, with the SLM service resident. Other Transformers versions are not validated; the implementation depends on DynamicCache internals and generation preparation behavior.

The 36-layer model with 8 KV heads, head dimension 128 and FP16 KV uses 147456 bytes per retained token. At 4096 tokens the retained tensor storage is 603979776 bytes (576 MiB), verified experimentally. This is not a bound on peak generation memory or allocator reservation. The slot is shared across requests, not tenant-isolated; use only in trusted local experimental serving. Exact greedy output equivalence is not guaranteed because finite-precision KV values can vary with prefill shape.

## Validation and reproduction

From the application directory run python -m pytest tests/ -q -o addopts= in the existing agent test environment. Final user-reported result: 156 passed; all three inference scripts passed syntax compilation. GPU diagnostics verified actual suffix forwarding, full attention mask, cache positions, retention and sampling controls. See [evaluation](PREFIX_CACHE_EVALUATION.md) for reported results and limitations.

Use inference/bench_prefix_cache.py for synthetic A/B runs and inference/bench_compaction_prefix_cache.py for frozen primary-study replay. The replay requires original local snapshots and manifest; run with --source PATH --dry-run before --source PATH --out NEW_FILE.jsonl. Keep raw results outside the repository and never commit restricted GAIA data.

The frozen GAIA results remain attributed to their original cache-disabled runs. No new GAIA accuracy claim is made. Keep the feature opt-in and PR separate pending maintainer review.
