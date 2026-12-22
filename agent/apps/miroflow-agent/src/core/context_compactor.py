"""Asynchronous snapshot summarization and auditable per-turn context tracing.

MiroFlow addition; only activated with MIRO_ASYNC_SLM_ENABLED=1.
The SLM uses a separate OpenAI-compatible server and does NOT write to main LLM traces.
"""
import asyncio
import copy
import hashlib
import json
import os
import re
import time
import uuid
from pathlib import Path

import httpx

MARKER = '[SLM COMPACTED CONTEXT]'


def enabled():
    return os.getenv('MIRO_ASYNC_SLM_ENABLED', '0') == '1'


def _path(category, task_id):
    root = Path(os.getenv('MIRO_CONTEXT_TRACE_DIR', '../../logs/context_traces')) / 'async_slm'
    safe = re.sub(r'[^a-zA-Z0-9_.-]', '_', str(task_id))[:160]
    folder = root / safe
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    return folder / category


def save_json(category, task_id, content):
    path = _path(category, task_id)
    tmp = path.with_suffix(path.suffix + '.' + uuid.uuid4().hex + '.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(content, f, ensure_ascii=False, indent=2, default=str)
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def append_event(task_id, event):
    path = _path('compaction_events.jsonl', task_id)
    blob = (json.dumps(event, ensure_ascii=False, default=str) + '\n').encode()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(fd, blob)
    finally:
        os.close(fd)



def record_slm_generation_failure(task_id, run_id, *, raw, finish_reason,
                                  usage, model, summary_max, error):
    """Record bounded failure diagnostics without changing compaction semantics.

    Raw SLM output may contain task or tool data and is opt-in. Never persist
    request prompts, authorization headers, or API keys in this diagnostic.
    """
    raw = raw if isinstance(raw, str) else str(raw)
    diagnostic = {
        'event': 'slm_generation_diagnostic',
        'run_id': run_id,
        'timestamp': time.time(),
        'error_type': type(error).__name__,
        'error': str(error),
        'finish_reason': finish_reason,
        'slm_usage': usage,
        'slm_model': model,
        'summary_max_tokens': summary_max,
        'raw_chars': len(raw),
        'raw_sha256': hashlib.sha256(raw.encode('utf-8')).hexdigest(),
        'raw_starts_with': raw.lstrip()[:1],
        'raw_ends_with': raw.rstrip()[-1:],
    }
    # EvidenceBudgetExceeded provides exact, actionable budget measurements.
    for field in ('required_chars', 'budget_chars', 'required_quotes',
                  'required_error_excerpts'):
        if hasattr(error, field):
            diagnostic[field] = getattr(error, field)
    # On shared machines, do not write full model output unless explicitly enabled.
    if os.getenv('MIRO_ASYNC_SLM_LOG_FAILED_RAW', '0') == '1':
        diagnostic['raw_output'] = raw[:8192]
        diagnostic['raw_output_truncated'] = len(raw) > 8192
    append_event(task_id, diagnostic)


class ContextRecorder:
    def __init__(self, task_id, llm_client, system_prompt):
        self.task_id = task_id
        self.client = llm_client
        self.system_prompt = system_prompt
        self.run_id = str(uuid.uuid4())
        self.started = time.time()
        try:
            import tiktoken
            self.encoder = tiktoken.get_encoding('o200k_base')
        except Exception:
            self.encoder = None

    def tokens(self, value):
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
        return len(self.encoder.encode(text)) if self.encoder else max(1, len(text) // 4)

    def effective(self, history):
        msgs = copy.deepcopy(history)
        if msgs and msgs[0].get('role') in ('system', 'developer'):
            msgs[0] = {'role': 'system', 'content': self.system_prompt}
        else:
            msgs.insert(0, {'role': 'system', 'content': self.system_prompt})
        return self.client._remove_tool_result_from_messages(msgs, self.client.keep_tool_result)

    def classify(self, messages):
        cats = {k: 0 for k in (
            'system_tokens', 'user_task_tokens', 'reasoning_tokens',
            'tool_call_tokens', 'tool_result_tokens', 'summary_tokens',
            'assistant_other_tokens', 'other_tokens')}
        first_user = True
        # Approximate segmentation. No visibility into hidden reasoning or server tokenizer internals.
        tool_re = re.compile(r'<(?:use_mcp_tool|tool_call|function_call)\b[^>]*>.*?</(?:use_mcp_tool|tool_call|function_call)>', re.S | re.I)
        think_re = re.compile(r'<think>.*?</think>', re.S | re.I)
        for msg in messages:
            role = msg.get('role')
            content = msg.get('content', '')
            val = content if isinstance(content, str) else json.dumps(content, default=str)
            if role in ('system', 'developer'):
                cats['system_tokens'] += self.tokens(val)
            elif MARKER in val:
                cats['summary_tokens'] += self.tokens(val)
            elif role == 'tool':
                cats['tool_result_tokens'] += self.tokens(val)
            elif role == 'user':
                key = 'user_task_tokens' if first_user else 'tool_result_tokens'
                first_user = False
                cats[key] += self.tokens(val)
            elif role == 'assistant':
                calls = tool_re.findall(val)
                thoughts = think_re.findall(val)
                cats['tool_call_tokens'] += sum(self.tokens(x) for x in calls)
                cats['reasoning_tokens'] += sum(self.tokens(x) for x in thoughts)
                remainder = tool_re.sub('', think_re.sub('', val))
                cats['assistant_other_tokens'] += self.tokens(remainder) if remainder.strip() else 0
            else:
                cats['other_tokens'] += self.tokens(val)
        cats['classified_total_estimate'] = sum(cats.values())
        return cats

    def record(self, turn, phase, history, timing=None, extra=None):
        effective = self.effective(history)
        content = {
            'task_id': self.task_id, 'run_id': self.run_id,
            'turn': turn, 'phase': phase, 'timestamp': time.time(),
            'active_context_version': extra.get('context_version') if extra else None,
            'active_message_history': copy.deepcopy(history),
            'effective_llm_messages': effective,
            'active_classification': self.classify(history),
            'effective_classification': self.classify(effective),
            'estimated_effective_tokens': sum(self.tokens(m.get('content', '')) for m in effective),
            'timing_ms': timing or {}, 'extra': extra or {},
            'kv_cache': {'cross_request_reuse': 'not_instrumented', 'eviction': 'not_supported_by_current_server'},
        }
        save_json(f'{self.run_id}_turn_{turn:03d}_{phase}.json', self.task_id, content)
        return content


class AsyncSLMCompactor:
    def __init__(self, recorder):
        self.rec = recorder
        self.pending = None
        self.trusted_evidence = []
        self.threshold = int(os.getenv('MIRO_ASYNC_SLM_TRIGGER_TOKENS', '4200'))
        self.hard_limit = int(os.getenv('MIRO_ASYNC_SLM_HARD_INPUT_LIMIT', '6900'))
        self.output_reserve = int(os.getenv('MIRO_ASYNC_SLM_OUTPUT_RESERVE', '900'))
        self.summary_max = int(os.getenv('MIRO_ASYNC_SLM_SUMMARY_MAX_TOKENS', '512'))
        # Distinct from the SLM output-token cap. Leave legacy behavior unchanged
        # unless explicitly configured for the evidence-preserving renderer.
        self.evidence_max_chars = int(os.getenv(
            'MIRO_ASYNC_SLM_EVIDENCE_MAX_CHARS', str(self.summary_max * 3)
        ))
        if self.evidence_max_chars <= 0:
            raise ValueError('MIRO_ASYNC_SLM_EVIDENCE_MAX_CHARS must be positive')
        self.rendered_max_tokens = int(os.getenv(
            'MIRO_ASYNC_SLM_RENDERED_MAX_TOKENS', str(self.summary_max)
        ))
        if self.rendered_max_tokens <= 0:
            raise ValueError('MIRO_ASYNC_SLM_RENDERED_MAX_TOKENS must be positive')
        self.timeout = float(os.getenv('MIRO_ASYNC_SLM_TIMEOUT_SECONDS', '180'))
        self.min_saving = int(os.getenv('MIRO_ASYNC_SLM_MIN_SAVING_TOKENS', '100'))
        self.method_b_enabled = (
            os.getenv('MIRO_ASYNC_SLM_METHOD_B_ENABLED', '0') == '1'
        )
        self.method_b_evidence_chars = int(
            os.getenv('MIRO_ASYNC_SLM_METHOD_B_EVIDENCE_CHARS', '450')
        )
        self.exact_evidence_dedup = (
            self.method_b_enabled
            and os.getenv('MIRO_ASYNC_SLM_EXACT_EVIDENCE_DEDUP', '0') == '1'
        )
        self.task_aware_bounded_view = (
            self.method_b_enabled
            and os.getenv('MIRO_ASYNC_SLM_TASK_AWARE_VIEW', '0') == '1'
        )

    def count(self, history):
        return self.rec.record_estimate(history) if hasattr(self.rec, 'record_estimate') else sum(
            self.rec.tokens(m.get('content', '')) for m in self.rec.effective(history)
        )

    def exceeds_hard_limit(self, history):
        """Whether another main-model call lacks the configured input/output budget.

        This is an estimate based on the recorder's tokenizer; it is not a
        server-side guarantee about actual context usage.
        """
        return self.count(history) + self.output_reserve > self.hard_limit


    def _method_b_sources(self, snapshot):
        """Stage exact source observations without publishing them."""
        if not self.method_b_enabled:
            return []

        import hashlib
        from .structured_evidence import select, to_ledger

        selected, _ = select(
            snapshot,
            budget_chars=self.method_b_evidence_chars,
            max_units=4,
        )

        # Stable provenance identity for an immutable snapshot.
        encoded = json.dumps(
            snapshot, sort_keys=True, ensure_ascii=False,
            default=str,
        ).encode("utf-8")
        fingerprint = hashlib.sha256(encoded).hexdigest()[:12]

        return to_ledger(
            snapshot,
            selected,
            version="b" + fingerprint,
        )


    def _prepare_committed_sources(self, snapshot, version):
        """Prepare trusted evidence without modifying committed state."""
        from src.core.evidence_guard import task_critical_tool_observations

        next_ledger = copy.deepcopy(self.trusted_evidence)

        seen = {
            (item["source_id"], item["quote"], item["key"])
            for item in next_ledger
        }

        for idx, quote, key in task_critical_tool_observations(snapshot):
            source_id = f"v{version}/m{idx}"
            identity = (source_id, quote, key)

            if identity not in seen:
                next_ledger.append({
                    "source_id": source_id,
                    "quote": quote,
                    "key": key,
                })
                seen.add(identity)

        # Only the successful commit path publishes this staged ledger.
        for record in self._method_b_sources(snapshot):
            identity = (
                record["source_id"],
                record["quote"],
                record["key"],
            )
            if identity not in seen:
                next_ledger.append(record)
                seen.add(identity)

        return next_ledger


    async def _summarize(self, snapshot):
        from .evidence_guard import build_prompt, validate_and_render
        url = os.environ.get('MIRO_ASYNC_SLM_BASE_URL', 'http://127.0.0.1:61003/v1').rstrip('/')
        model = os.environ.get('MIRO_ASYNC_SLM_MODEL', 'local-slm-1.5b')
        key = os.environ.get('MIRO_ASYNC_SLM_API_KEY', 'local')
        body = {
            'model': model,
            'messages': [
                {'role': 'system', 'content': 'You are a factual, JSON-only state-compaction component.'},
                {'role': 'user', 'content': build_prompt(snapshot)},
            ],
            'max_tokens': self.summary_max,
            'temperature': 0,
            'stream': False,
        }
        # Optional server-enforced structured output; fail closed on unsupported
        # servers rather than silently returning to instruction-only JSON.
        from .slm_json_contract import add_contract, check_shape, enabled as structured_enabled
        body = add_contract(body)
        t0 = time.perf_counter()
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(url + '/chat/completions', json=body,
                                         headers={'Authorization': 'Bearer ' + key})
            response.raise_for_status()
            obj = response.json()
        choice = obj['choices'][0]
        raw = choice['message'].get('content') or ''
        finish_reason = choice.get('finish_reason')
        try:
            if finish_reason == 'length':
                raise ValueError('SLM structured summary truncated; refusing to commit')
            if structured_enabled():
                check_shape(raw)
            # Stage evidence for validation; publish only after a successful merge.
            method_b_sources = self._method_b_sources(snapshot)
            checked_evidence = (
                copy.deepcopy(self.trusted_evidence) + method_b_sources
            )

            summary, validation = validate_and_render(
                raw,
                snapshot,
                max_summary_chars=self.evidence_max_chars,
                trusted_prior_evidence=checked_evidence,
                collapse_identical_evidence=self.exact_evidence_dedup,
                task_aware_bounded_view=self.task_aware_bounded_view,
            )
        except ValueError as exc:
            # Preserve the original exception and fail-closed behavior.
            record_slm_generation_failure(
                self.rec.task_id, self.rec.run_id,
                raw=raw, finish_reason=finish_reason,
                usage=obj.get('usage'), model=model,
                summary_max=self.summary_max, error=exc,
            )
            raise
        validation["evidence_max_chars"] = self.evidence_max_chars
        validation["exact_evidence_dedup"] = self.exact_evidence_dedup
        validation["task_aware_bounded_view"] = self.task_aware_bounded_view
        validation["method_b_enabled"] = self.method_b_enabled
        validation["method_b_new_source_records"] = len(
            method_b_sources
        )
        estimated_summary_tokens = self.rec.tokens(summary)
        if estimated_summary_tokens > self.rendered_max_tokens:
            error = ValueError(
                f'Rendered summary exceeds budget: {estimated_summary_tokens} '
                f'> {self.rendered_max_tokens} estimated tokens'
            )
            record_slm_generation_failure(
                self.rec.task_id, self.rec.run_id,
                raw=raw, finish_reason=finish_reason,
                usage=obj.get('usage'), model=model,
                summary_max=self.summary_max, error=error,
            )
            raise error
        validation['rendered_summary_estimated_tokens'] = estimated_summary_tokens
        validation['rendered_max_tokens'] = self.rendered_max_tokens
        return {
            'summary': summary,
            'validation': validation,
            'latency_ms': round((time.perf_counter() - t0) * 1000, 2),
            'usage': obj.get('usage'),
            'model': model,
        }

    def launch(self, history, turn, version, mode=None):
        # mode is None for the original "async" path so its events stay unchanged.
        if self.pending is not None:
            return False
        token_count = self.count(history)
        if token_count < self.threshold:
            return False
        # Exactly ONE more main-model call must fit in its context window.
        # If it does not, fail safe instead of sending a doomed oversized call.
        if token_count + self.output_reserve > self.hard_limit:
            append_event(self.rec.task_id, {
                'event': 'slm_launch_skipped', 'reason': 'hard_input_limit', 'turn': turn,
                'context_estimated_tokens': token_count, 'timestamp': time.time(),
                'run_id': self.rec.run_id})
            return False
        snapshot = copy.deepcopy(history)
        self.pending = {
            'snapshot': snapshot, 'boundary': len(snapshot), 'launch_after_turn': turn,
            'snapshot_version': version, 'launch_ts': time.time(),
            'snapshot_tokens': token_count,
            'task': asyncio.create_task(self._summarize(snapshot)),
        }
        launch_event = {'event': 'slm_launch', 'run_id': self.rec.run_id,
            'after_turn': turn, 'snapshot_version': version,
            'snapshot_messages': len(snapshot), 'snapshot_tokens': token_count,
            'timestamp': self.pending['launch_ts']}
        if mode is not None:
            self.pending['mode'] = mode
            launch_event['mode'] = mode
        append_event(self.rec.task_id, launch_event)
        return True

    async def commit_after_extra_turn(self, history, turn, version):
        pending = self.pending
        if pending is None or turn != pending['launch_after_turn'] + 1:
            return history, None
        self.pending = None
        t0 = time.perf_counter()
        delta = copy.deepcopy(history[pending['boundary']:])
        # A rollback or other history rewriting makes positional merge unsafe.
        if history[:pending['boundary']] != pending['snapshot'] or not delta:
            pending['task'].cancel()
            append_event(self.rec.task_id, {'event': 'slm_discarded', 'reason': 'history_changed_or_empty_delta',
                'run_id': self.rec.run_id, 'turn': turn, 'timestamp': time.time()})
            return history, None
        try:
            result = await asyncio.wait_for(pending['task'], timeout=self.timeout)
            candidate = [
                copy.deepcopy(history[0]),
                {
                    "role": "user",
                    "content": MARKER + "\n" + result["summary"],
                },
                *delta,
            ]
            before = self.count(history)
            after = self.count(candidate)
            if before - after < self.min_saving:
                append_event(self.rec.task_id, {'event':'slm_discarded', 'reason':'insufficient_savings',
                    'turn':turn, 'run_id':self.rec.run_id, 'before_tokens':before,
                    'after_tokens':after, 'timestamp':time.time()})
                return history, None
            if after + self.output_reserve > self.hard_limit:
                append_event(self.rec.task_id, {
                    "event": "slm_discarded",
                    "mode": "async",
                    "run_id": self.rec.run_id,
                    "turn": turn,
                    "reason": "compacted_context_over_limit",
                    "before_tokens": before,
                    "after_tokens": after,
                    "timestamp": time.time(),
                })
                return history, None
            info = {'event':'slm_committed', 'run_id':self.rec.run_id, 'turn':turn,
                'snapshot_version':pending['snapshot_version'],
                'snapshot_tokens':pending['snapshot_tokens'],
                'before_tokens':before, 'after_tokens':after,
                'slm_latency_ms':result['latency_ms'],
                'merge_wait_ms':round((time.perf_counter()-t0)*1000,2),
                'slm_usage':result['usage'], 'slm_model':result['model'],
                'delta_messages':len(delta), 'summary':result['summary'],
                'validation':result.get('validation'),
                'timestamp':time.time()}

            # stage evidence from the original launch snapshot and never from an unverified or rewritten history
            next_ledger = self._prepare_committed_sources(pending["snapshot"], pending["snapshot_version"])
            append_event(self.rec.task_id, info)
            self.trusted_evidence = next_ledger
            return candidate, info
        except Exception as exc:
            append_event(self.rec.task_id, {'event':'slm_failed', 'run_id':self.rec.run_id,
                'turn':turn, 'error':str(exc), 'timestamp':time.time()})
            return history, None

    async def commit_when_ready(self, history, turn, version, wait=False):
        """truly_async merge: never block unless asked to.

        Unlike commit_after_extra_turn (the "async" mode), this may commit at
        ANY later turn. With wait=False it returns immediately while the SLM is
        still running, leaving the summary pending for a later turn. The
        orchestrator passes wait=True only when the next main-model turn would
        not fit, so blocking on the summary is the alternative to stopping.
        """
        pending = self.pending
        if pending is None or turn <= pending['launch_after_turn']:
            return history, None
        task = pending['task']
        if not wait and not task.done():
            return history, None
        forced_wait = not task.done()
        self.pending = None
        t0 = time.perf_counter()
        base = {
            'mode': 'truly_async',
            'run_id': self.rec.run_id,
            'turn': turn,
            'launch_after_turn': pending['launch_after_turn'],
            'turns_overlapped': turn - pending['launch_after_turn'],
            'forced_wait': forced_wait,
        }
        delta = copy.deepcopy(history[pending['boundary']:])
        # Same safety rule as "async": positional merge only on an unchanged prefix.
        if history[:pending['boundary']] != pending['snapshot'] or not delta:
            task.cancel()
            append_event(self.rec.task_id, {**base, 'event': 'slm_discarded',
                'reason': 'history_changed_or_empty_delta', 'timestamp': time.time()})
            return history, None
        try:
            result = await asyncio.wait_for(task, timeout=self.timeout)
            candidate = [
                copy.deepcopy(history[0]),
                {'role': 'user', 'content': MARKER + '\n' + result['summary']},
                *delta,
            ]
            before = self.count(history)
            after = self.count(candidate)
            if before - after < self.min_saving:
                append_event(self.rec.task_id, {**base, 'event': 'slm_discarded',
                    'reason': 'insufficient_savings', 'before_tokens': before,
                    'after_tokens': after, 'timestamp': time.time()})
                return history, None
            if after + self.output_reserve > self.hard_limit:
                append_event(self.rec.task_id, {**base, 'event': 'slm_discarded',
                    'reason': 'compacted_context_over_limit', 'before_tokens': before,
                    'after_tokens': after, 'timestamp': time.time()})
                return history, None
            info = {**base, 'event': 'slm_committed',
                'snapshot_version': pending['snapshot_version'],
                'snapshot_tokens': pending['snapshot_tokens'],
                'before_tokens': before, 'after_tokens': after,
                'slm_latency_ms': result['latency_ms'],
                'merge_wait_ms': round((time.perf_counter() - t0) * 1000, 2),
                'slm_usage': result['usage'], 'slm_model': result['model'],
                'delta_messages': len(delta), 'summary': result['summary'],
                'validation': result.get('validation'),
                'timestamp': time.time()}
            next_ledger = self._prepare_committed_sources(pending['snapshot'], pending['snapshot_version'])
            append_event(self.rec.task_id, info)
            self.trusted_evidence = next_ledger
            return candidate, info
        except Exception as exc:
            append_event(self.rec.task_id, {**base, 'event': 'slm_failed',
                'error': str(exc), 'timestamp': time.time()})
            return history, None

    async def compact_sync(self, history, turn, version):
        token_count = self.count(history)

        if token_count < self.threshold:
            return history, None

        snapshot = copy.deepcopy(history)
        start = time.perf_counter()

        append_event(self.rec.task_id, {
            "event": "slm_launch",
            "mode": "sync",
            "run_id": self.rec.run_id,
            "after_turn": turn,
            "snapshot_version": version,
            "snapshot_tokens": token_count,
            "timestamp": time.time(),
        })

        try:
            # Block the agent until the SLM completes.
            result = await asyncio.wait_for(
                self._summarize(snapshot),
                timeout=self.timeout,
            )

            # No extra agent turn in synchronous mode.
            candidate = [
                copy.deepcopy(history[0]),
                {
                    "role": "user",
                    "content": MARKER + "\n" + result["summary"],
                },
            ]

            before = self.count(history)
            after = self.count(candidate)

            if before - after < self.min_saving:
                append_event(self.rec.task_id, {
                    "event": "slm_discarded",
                    "mode": "sync",
                    "run_id": self.rec.run_id,
                    "turn": turn,
                    "reason": "insufficient_savings",
                    "before_tokens": before,
                    "after_tokens": after,
                    "timestamp": time.time(),
                })
                return history, None

            if after + self.output_reserve > self.hard_limit:
                append_event(self.rec.task_id, {
                    "event": "slm_discarded",
                    "mode": "sync",
                    "run_id": self.rec.run_id,
                    "turn": turn,
                    "reason": "compacted_context_over_limit",
                    "timestamp": time.time(),
                })
                return history, None

            blocking_ms = round(
                (time.perf_counter() - start) * 1000, 2
            )

            info = {
                "event": "slm_committed",
                "mode": "sync",
                "run_id": self.rec.run_id,
                "turn": turn,
                "snapshot_version": version,
                "snapshot_tokens": token_count,
                "before_tokens": before,
                "after_tokens": after,
                "slm_latency_ms": result["latency_ms"],
                "merge_wait_ms": blocking_ms,
                "slm_usage": result["usage"],
                "slm_model": result["model"],
                "delta_messages": 0,
                "summary": result["summary"],
                "validation": result.get("validation"),
                "timestamp": time.time(),
            }

            # Prepare evidence before recording a successful commit
            next_ledger = self._prepare_committed_sources(snapshot, version)
            # If preparation or event logging gails, the ledger is unchanged
            append_event(self.rec.task_id, info)
            # Publish the prepared state only after commit logging succeeds
            self.trusted_evidence = next_ledger

            return candidate, info

        except Exception as exc:
            append_event(self.rec.task_id, {
                "event": "slm_failed",
                "mode": "sync",
                "run_id": self.rec.run_id,
                "turn": turn,
                "error": str(exc),
                "timestamp": time.time(),
            })
            return history, None

    async def shutdown(self):
        if self.pending is not None:
            pending = self.pending
            task = pending['task']
            was_running = not task.done()
            try:
                if was_running:
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
            finally:
                append_event(self.rec.task_id, {
                    "event": "slm_terminal_discarded",
                    "mode": pending.get("mode", "async"),
                    "run_id": self.rec.run_id,
                    "reason": "shutdown_uncommitted",
                    "after_turn": pending["launch_after_turn"],
                    "snapshot_version": pending["snapshot_version"],
                    "cancelled": task.cancelled(),
                    "timestamp": time.time(),
                })
            self.pending = None
