# Live two-task engineering validation (December 18, 2026)

**Status:** completed targeted sync/async live run; engineering mechanisms observed, **no Pass@1 improvement**.

## Run provenance

Evidence source: user-uploaded private `gaia2-engineering-fix-debug.tar.gz`; do not commit raw logs, GAIA questions/answers, or tool outputs.

- Study root: `/absolute/path/to/private-research/gaia_accuracy/gaia2_engineering_fix_v1/`
- Both modes' `run_config.json` and top-level `engineering_validation_config.txt`: `cd37f5c5f7c575d5e78bdbef59cbb5b492f5175b` (`fix/retrieval-truncation-recovery`).
- Finalization: `MIRO_FINALIZATION_MODE=robust` (recorded in the top-level validation config and confirmed by sampled final requests).
- Task count: two GAIA validation tasks with matching subset/reference hashes and ordered task IDs in both modes.
- Method B and schema-constrained SLM JSON enabled; retrieval intervention flags `MIRO_SEARCH_TO_DOCUMENT_GUIDANCE`, `MIRO_RETRIEVAL_LEAD_PRESERVATION`, `MIRO_RETRIEVAL_RECOVERY_FEEDBACK` all `0`.
- Main model output budget unchanged at 2,048 tokens. No GAIA answer records or private tool-output text are stored here.

## Official Pass@1

| Task | Sync | Async |
|---|---|---|
| `case_01` retrieval | Incorrect: boxed insufficient-evidence response | Incorrect: boxed insufficient-evidence response |
| `case_03` reasoning task | No boxed answer | No boxed answer |
| **Total** | **0/2** | **0/2** |

Both benchmark-mode Pass@1 files contain `0.00%`. A boxed but unsubstantiated response is a format recovery, not a correct benchmark answer.

## Google search de-duplication

For task `case_01`:

| Observation | Sync | Async |
|---|---:|---:|
| Executed Google searches | 5 | 3 |
| Exact duplicate Google executions | 0 | 0 |
| Model requests containing transient rejected-search feedback | 7 | 0 |
| Logged Google duplicate-search rollbacks | 7 | 0 |
| Duplicate-search-limit stop | 1 | 0 |
| Executed `scrape_website` calls | 0 | 7 |

**Validated behavior in sync:** all five executed Google searches had distinct `q` strings. Seven model requests contained the one-shot rejected-search corrective instruction in `llm_requests.jsonl`. The model still repeated previously rejected searches, and the existing bounded rollback exit stopped the agent after exhausting retries. This validates duplicate execution prevention and delivery of feedback; it does **not** demonstrate a successful strategy change or a correct answer.

**Async limitation:** three distinct Google searches were followed by seven webpage scraping calls. The agent encountered source website browser-verification and failed-access pages, and then four duplicate-`scrape_website` rollbacks. The original non-Google duplicate policy eventually allowed the repeated scrape URL after its threshold. This behavior is outside the intentionally Google-only PR #19 change. The agent lacked independently verified recommendation evidence.

For context, the **different-trajectory old sync run** at commit `4c0c913` executed 10 Google searches with four exact repeat executions and 16 duplicate-search rollbacks on this task. The new sync run had five executions, zero exact repeats, and seven duplicate rollbacks. These are descriptive, non-causal comparisons, not paired fixed-history tests.

## Truncation and finalization

For `case_01`, first final-answer attempts ended at the 2,048-token output cap in both modes. Subsequent robust finalization requests contained the **new concise, no-tools prompt** and set `do_sample=true`. The second attempt terminated with `finish_reason=stop` and produced a boxed answer:

| Final attempt | Sync tokens / finish | Async tokens / finish |
|---|---|---|
| First | 2,048 / `length` | 2,048 / `length` |
| Second concise | 693 / `stop` | 329 / `stop` |

**Validated behavior:** prompt switching and successfully completed, boxed second responses. **Not validated:** answer correctness; both returned insufficient-evidence answers.

For `case_03`, both modes generated **six** length-terminated requests each: initial main-agent generation, the two recovery attempts (the second using the distinct new prompt), first final-answer attempt, and two sampled concise finalization attempts. Every request ended at `max_tokens=2048`; no boxed answer was produced. The last model response remained inside an unfinished `<think>` section. No tools and no SLM compactions ran for this task. The prompt-only fix did not break persistent reasoning/truncation here.

Additional telemetry: sync 21 main-model requests overall (7 with `finish_reason=length`), async 23 requests (8 with `length`). On `case_01`, sync committed 5/5 SLM launches; async committed 4/4. These totals describe this particular run and do not establish effects of async scheduling.

## Interpretation and next engineering decision

1. **Observed improvement (mechanism):** exact repeated Google executions prevented in the sync trace; feedback reached the actual model requests. The model still repeated query *proposals* and exhausted the bounded retry limit. No claim of improved retrieval accuracy.
2. **Observed improvement (mechanism):** concise finalization completed and recovered boxed responses on `case_01` in both modes. These boxed responses remained incorrect.
3. **Persisting failure:** `case_03` remained stuck generating long `<think>` content despite both recovery-prompt variants and sampling, all at 2,048 tokens.
4. **Persisting source access:** async hit source website browser verification, failed-access pages, and duplicate scrape attempts. This is distinct from Google query deduplication and from SLM summary safety.
5. **Follow-up engineering hypotheses, not implemented:** a bounded task-specific/tool-independent final-answer decoding control (possibly using a separate short-answer system message or reasoning-output control, if supported by the local model server) and structurally handling duplicate failed scrape attempts. Investigate in isolated offline tests first, with no global token/context budget change or expensive GAIA rerun.
6. The existing frozen 12-task `6880ee24` results, completed four-task `4c0c913` results and this two-task `cd37f5c5` result are **three distinct datasets/runs**. Do not combine denominators or retrofit later fixes into historical measurements.

All findings are grounded in the uploaded run configs, GAIA benchmark-results files, `llm_requests.jsonl`, tool-call JSONL, Hydra step logs, and compaction-event JSONL. The raw archive remains private.
