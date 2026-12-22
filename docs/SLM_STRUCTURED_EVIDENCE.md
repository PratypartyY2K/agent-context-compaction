# Structured SLM generation and evidence retention

This branch isolates compaction reliability and evidence-preservation work.
It is NOT an additional GAIA retrieval experiment.

## 1. JSON structure

Enable `MIRO_SLM_STRUCTURED_JSON=1` to send a strict JSON Schema
`response_format` in the local OpenAI-compatible chat completion request.
The bundled server uses Transformers (not vLLM). With lm-format-enforcer\ninstalled, it constrains decoding to the schema, addressing the
malformed-JSON generation problem at the source rather than trying to repair
arbitrary malformed text afterward. The client also validates the object
shape before the existing source evidence guard. Truncated output remains
fail-closed; server rejection of `response_format` is an explicit error and
must not be silently retried without constraints.

The flag defaults to 0 until compatibility has been verified against the
actual 1.5B SLM endpoint. A zero-malformed-output sample is NOT proof of
compatibility.

## 2. Evidence guard

The task-aware bounded view can now require up to two highest-matching
`structured_quote` ledger entries from prior verified original tool outputs
when they overlap the task in at least two terms. These are quotations from
previously validated tool messages, not free-form SLM claims. Other structured
excerpts remain optional. Mandatory evidence that does not fit is rejected
instead of being silently dropped; total ledger retention and view size
remain separate concerns. The policy is intentionally conservative, not a
guarantee that all historical evidence fits any fixed token budget.

## 3. Offline tests

From `agent/apps/miroflow-agent`, with the project Python environment active:

```bash
(
  for var in $(compgen -e | grep '^MIRO_'); do unset "$var"; done
  python -m pytest tests/ -q -o addopts=
)
```

Then test the new features explicitly, independently of unrelated settings:

```bash
MIRO_SLM_STRUCTURED_JSON=1 python -m pytest \
  tests/test_slm_structured_evidence.py -q -o addopts=
```

## 4. Server capability test (no GAIA run)

After starting the SLM vLLM server, send a minimal chat completion using
`response_format` and the production schema. Confirm HTTP 200 and that the
returned content parses and satisfies the schema. If it rejects this request
or does not enforce the schema, do not enable the flag in GAIA evaluation:
check the installed vLLM version and its supported structured-output API.

Only AFTER the server capability and offline checks pass should we run a
short SLM-only replay over saved compaction snapshots. Report malformed
JSON, truncation, schema and provenance rejection separately, and compare
required source coverage over two or more successive compactions.

Do not change search tools, recovery prompts, model turn limits, compaction
mode, or reference answers in the same change.

## 5. Bundled Transformers server

The endpoint `async_slm_bundle/slm_server.py` does not use vLLM. Previously,
Pydantic ignored the three structured-output request parameters, and ordinary
`model.generate` produced free-form text despite HTTP 200. The Method B
server now explicitly recognizes `response_format.json_schema`,
`structured_outputs.json`, and `guided_json`, using `lm-format-enforcer`
with Transformers' `prefix_allowed_tokens_fn` to constrain token selection.
Postgeneration `jsonschema.validate` is an additional safety check.

Install the two extra dependencies **in the interpreter running the SLM server**:

```bash
python -m pip install lm-format-enforcer jsonschema
```

Check the running process's interpreter and environment before installation.
Because the SLM model is loaded on startup, restart only the SLM server after
installing, preserving its current startup environment and model settings.
Installing in the main agent's venv will not help if the server uses a different
Python executable. The server now responds 503 if the enforcer is unavailable,
and 422 for invalid schemas, truncated outputs or schema-invalid completions.
Do not silently retry without constraints. Verify a real inference request via
`/v1/chat/completions` before enabling the production Method B flag.
