#!/usr/bin/env python3
"""Targeted, non-destructive CSE597 intervention (10 revised-arm conditions).

A: Retry malformed/truncated SLM output once for documents_v03/financial_v01,
   retaining all compactor safety guards; evaluate repaired cases at 1024 tokens.
B: Re-evaluate the six previously truncated scheduling final tasks with a 2048
   main-model token budget, reusing EXACT saved final contexts (no compaction).

Original robustness experiment and production compactor files are read-only.
Requires the robustness runner, pilot and primary scripts in current working directory.
"""
import argparse
import asyncio
import copy
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import httpx

import run_cse597_robustness as robust
import run_repeated_compaction_pilot as pilot
import run_cse597_primary as primary

REVISED_ARMS = ('revised_sync', 'revised_async')
FAILED_COMPACTION = ('documents_v03', 'financial_v01')
FAILED_GENERATION = ('scheduling_v00', 'scheduling_v02', 'scheduling_v04')
RETRY_TOKENS = 1024  # local SLM server max; do not exceed


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def existing_rows(path):
    rows = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.strip():
            r = json.loads(line)
            key = r['arm'], r['case_id']
            if key in rows:
                raise RuntimeError(f'Duplicate source row: {key}')
            rows[key] = r
    return rows


def check_original(root, rows):
    manifest = read_json(root / 'manifest.json')
    cases = manifest['configuration']['cases']
    for arm in REVISED_ARMS:
        for case_id in FAILED_COMPACTION + FAILED_GENERATION:
            if (arm, case_id) not in rows or case_id not in cases:
                raise RuntimeError(f'Missing original result: {arm}/{case_id}')
        for case_id in FAILED_COMPACTION:
            if rows[arm, case_id]['protocol_valid']:
                raise RuntimeError(f'Expected originally invalid: {arm}/{case_id}')
        for case_id in FAILED_GENERATION:
            r = rows[arm, case_id]
            if not r['protocol_valid'] or r['finish_reason'] != 'length':
                raise RuntimeError(f'Expected valid truncated original: {arm}/{case_id}')
    return manifest


def make_retry_wrapper(compactor_cls):
    """Patch only the loaded Python class in this diagnostic process."""
    original = compactor_cls._summarize

    async def retry_on_structured_error(self, snapshot):
        try:
            return await original(self, snapshot)
        except ValueError as exc:
            error = str(exc)
            if ('did not return valid JSON' not in error
                    and 'structured summary truncated' not in error):
                raise
            # The second attempt uses the SAME snapshot and same source-grounding
            # validation. Only the formatting reminder and token cap change.
            from src.core.evidence_guard import build_prompt, validate_and_render
            url = os.environ.get('MIRO_ASYNC_SLM_BASE_URL', 'http://127.0.0.1:61003/v1').rstrip('/')
            model = os.environ.get('MIRO_ASYNC_SLM_MODEL', 'local-slm-1.5b')
            key = os.environ.get('MIRO_ASYNC_SLM_API_KEY', 'local')
            prompt = build_prompt(snapshot) + (
                '\n\nRETRY FOR STRUCTURED OUTPUT ONLY: The previous response was rejected. '
                'Return exactly one syntactically valid JSON object according to '
                'the required schema. Close all arrays/objects, quote keys, and '
                'do not add any prose or markdown. Do not invent source quotes '
                'or change the evidence requirements.'
            )
            body = {
                'model': model,
                'messages': [
                    {'role': 'system', 'content': 'You are a factual, JSON-only state-compaction component.'},
                    {'role': 'user', 'content': prompt},
                ],
                'max_tokens': RETRY_TOKENS,
                'temperature': 0,
                'stream': False,
            }
            started = time.perf_counter()
            # Diagnostic event; never contains unverified output as evidence.
            from src.core.context_compactor import append_event
            append_event(self.rec.task_id, {
                'event': 'intervention_slm_retry', 'run_id': self.rec.run_id,
                'trigger_error': error, 'max_tokens': RETRY_TOKENS,
                'timestamp': time.time(),
            })
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(url + '/chat/completions', json=body,
                                             headers={'Authorization': 'Bearer ' + key})
                response.raise_for_status()
                obj = response.json()
            choice = obj['choices'][0]
            if choice.get('finish_reason') == 'length':
                raise ValueError('SLM retry structured summary truncated; refusing to commit')
            raw = choice['message'].get('content') or ''
            # Critical: no permissive JSON repair and no bypass of provenance checks.
            summary, validation = validate_and_render(raw, snapshot)
            validation = dict(validation)
            validation['intervention_retry'] = True
            validation['intervention_retry_trigger'] = error
            return {
                'summary': summary, 'validation': validation,
                'latency_ms': round((time.perf_counter() - started) * 1000, 2),
                'usage': obj.get('usage'), 'model': model,
            }

    compactor_cls._summarize = retry_on_structured_error


def new_output(path):
    if path.exists():
        raise RuntimeError(f'Refusing to overwrite existing intervention output: {path}')
    path.mkdir(parents=True)


def condition_path(root, arm, case_id):
    mode = 'sync' if arm == 'revised_sync' else 'async'
    return root/'arms'/arm/'conditions'/f'{case_id}__{mode}__k4'


async def main_async(args, output, rows):
    cfg = argparse.Namespace(
        main_url=args.main_url, slm_url=args.slm_url,
        main_model=args.main_model, slm_model=args.slm_model,
        main_max_tokens=1024, timeout=args.timeout,
        summary_max_tokens=args.summary_max_tokens,
        min_saving=100, trigger_tokens=1, hard_limit=7800,
        output_reserve=2048, no_main_eval=True,
    )
    pilot.preflight(cfg)
    recorder_cls, compactor_cls = pilot.load_production_compactor()
    make_retry_wrapper(compactor_cls)
    os.environ.update({
        'MIRO_CONTEXT_TRACE_DIR': str((output/'context_traces').resolve()),
        'MIRO_ASYNC_SLM_BASE_URL': args.slm_url,
        'MIRO_ASYNC_SLM_MODEL': args.slm_model,
        'MIRO_ASYNC_SLM_API_KEY': 'local',
        'MIRO_ASYNC_SLM_SUMMARY_MAX_TOKENS': str(args.summary_max_tokens),
        'MIRO_ASYNC_SLM_TIMEOUT_SECONDS': str(args.timeout),
    })
    records = []

    # A: failed compaction checkpoints, exact original scenarios.
    for arm in REVISED_ARMS:
        for case_id in FAILED_COMPACTION:
            family, variant = case_id.rsplit('_v', 1)
            case = robust.case_family(family, int(variant))
            old = rows[arm, case_id]
            if pilot.sha256(case['blocks']) != old['history_sha256']:
                raise RuntimeError(f'History mismatch; refusing to rerun {case_id}')
            mode = 'sync' if arm == 'revised_sync' else 'async'
            print(f'Compaction intervention: {arm}/{case_id}', flush=True)
            result = await pilot.evaluate_condition(cfg, copy.deepcopy(case), mode, 4,
                                                     output/'arms'/arm,
                                                     recorder_cls, compactor_cls)
            folder = condition_path(output, arm, case_id)
            checks = None
            answer = None
            if result['protocol_valid'] and result['successful_commits'] == 4:
                ctx = read_json(folder/'final_active_context.json')
                checks = robust.source_backing(case, ctx)
                answer = await asyncio.to_thread(primary.comprehensive_eval, cfg, case, ctx)
                pilot.dump_json(folder/'main_response.json', answer)
            rec = {
                'phase': 'structured_slm_retry', 'arm': arm, 'case_id': case_id,
                'original_valid': old['protocol_valid'], 'original_correct': old['task_correct'],
                'protocol_valid': result['protocol_valid'],
                'commits': result['successful_commits'],
                'source_backed': bool(checks and all(checks.values())),
                'completed': bool(answer and answer.get('completed')),
                'task_correct': bool(answer and answer.get('task_correct')),
                'finish_reason': answer.get('finish_reason') if answer else None,
                'failure': result.get('failure'),
                'main_max_tokens': 1024,
            }
            records.append(rec)
            pilot.dump_json(folder/'intervention_result.json', rec)
            pilot.append_jsonl(output/'intervention_results.jsonl', rec)
            print(' ', {k: rec[k] for k in ('commits','protocol_valid','source_backed','completed','task_correct','failure')}, flush=True)

    # B: main model only; load unchanged compacted contexts from first experiment.
    for arm in REVISED_ARMS:
        for case_id in FAILED_GENERATION:
            family, variant = case_id.rsplit('_v', 1)
            case = robust.case_family(family, int(variant))
            old = rows[arm, case_id]
            if pilot.sha256(case['blocks']) != old['history_sha256']:
                raise RuntimeError(f'History mismatch for {case_id}')
            original_folder = condition_path(args.root, arm, case_id)
            context_file = original_folder/'final_active_context.json'
            ctx = read_json(context_file)
            checks = robust.source_backing(case, ctx)
            if not all(checks.values()):
                raise RuntimeError(f'Original saved context lost source evidence: {arm}/{case_id}')
            cfg2048 = copy.copy(cfg)
            cfg2048.main_max_tokens = 2048
            print(f'Finalization intervention: {arm}/{case_id} at 2048 tokens', flush=True)
            answer = await asyncio.to_thread(primary.comprehensive_eval, cfg2048, case, ctx)
            folder = output/'saved_context_finalization'/arm/case_id
            folder.mkdir(parents=True, exist_ok=True)
            pilot.dump_json(folder/'main_response.json', answer)
            rec = {
                'phase': 'saved_context_2048', 'arm': arm, 'case_id': case_id,
                'original_valid': old['protocol_valid'], 'original_correct': old['task_correct'],
                'protocol_valid': True, 'commits': 4,
                'source_backed': True,
                'original_context_sha256': pilot.sha256(ctx),
                'completed': bool(answer.get('completed')),
                'task_correct': bool(answer.get('task_correct')),
                'finish_reason': answer.get('finish_reason'),
                'failure': answer.get('error'), 'main_max_tokens': 2048,
            }
            records.append(rec)
            pilot.dump_json(folder/'intervention_result.json', rec)
            pilot.append_jsonl(output/'intervention_results.jsonl', rec)
            print(' ', {k: rec[k] for k in ('completed','task_correct','finish_reason','failure')}, flush=True)
    return records


def report(output, records):
    lines = [
        '# CSE597 targeted intervention', '',
        'This is a **separate follow-up diagnostic**, not a modification of the original 60-condition study.',
        '', '| Intervention | Policy | Successful / 2 or 3 |', '|---|---|---:|',
    ]
    for phase, n in (('structured_slm_retry', 2), ('saved_context_2048', 3)):
        for arm in REVISED_ARMS:
            sub = [r for r in records if r['phase'] == phase and r['arm'] == arm]
            good = sum(r['task_correct'] for r in sub)
            lines.append(f'| {phase} | {arm} | {good}/{n} correct |')
    lines += ['', '## Per-condition outcomes', '',
              '| Policy | History | Intervention | Commits | Source-backed | Completed | Correct | Failure |',
              '|---|---|---|---:|---|---|---|---|']
    for r in records:
        lines.append(f'| {r["arm"]} | {r["case_id"]} | {r["phase"]} | '
                     f'{r["commits"]}/4 | {r["source_backed"]} | {r["completed"]} | '
                     f'{r["task_correct"]} | {r.get("failure") or ""} |')
    lines += ['', '## Interpretation', '',
              '- A valid compaction requires all four commits; invalid cases are failures regardless of later behavior.',
              '- JSON recovered from an unfinished reasoning response is not scored as successful.',
              '- The SLM retry uses the same snapshot and the unchanged evidence validator.',
              '- The saved-context 2048 test changes only the main-model generation budget, not the context.',
              '- Results are diagnostics on selected prior failures, not unbiased overall task accuracy.', '']
    (output/'INTERVENTION_REPORT.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('offline_diagnostics/robustness_15_v1'))
    p.add_argument('--output', type=Path, default=Path('offline_diagnostics/robustness_intervention_v1'))
    p.add_argument('--main-url', default='http://127.0.0.1:61002/v1')
    p.add_argument('--slm-url', default='http://127.0.0.1:61003/v1')
    p.add_argument('--main-model', default='mirothinker-8b')
    p.add_argument('--slm-model', default='local-slm-1.5b')
    p.add_argument('--summary-max-tokens', type=int, default=768)
    p.add_argument('--timeout', type=float, default=240)
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    if a.summary_max_tokens > 1024 or a.summary_max_tokens < 1:
        p.error('SLM summary budget must be in 1..1024')
    if a.root.resolve() == a.output.resolve() or a.output.resolve().is_relative_to(a.root.resolve()):
        p.error('Intervention output must be outside the original robustness study directory')
    rows = existing_rows(a.root/'robustness_results.jsonl')
    check_original(a.root, rows)
    if a.dry_run:
        print('Four protocol reruns with one bounded SLM retry at 1024 tokens,')
        print('plus six saved-context finalizations at 2048 tokens. Original data untouched.')
        return
    new_output(a.output)
    metadata = {
        'created_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'original_root': str(a.root.resolve()),
        'intervention': 'one retry for malformed/truncated SLM structured output; 2048 final budget for scheduling',
        'original_results_sha256': hashlib.sha256((a.root/'robustness_results.jsonl').read_bytes()).hexdigest(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'production_compactor_sha256': hashlib.sha256(Path('src/core/context_compactor.py').read_bytes()).hexdigest(),
        'evidence_guard_sha256': hashlib.sha256(Path('src/core/evidence_guard.py').read_bytes()).hexdigest(),
    }
    pilot.dump_json(a.output/'intervention_manifest.json', metadata)
    records = asyncio.run(main_async(a, a.output, rows))
    report(a.output, records)
    print(f'\nFinished: {len(records)} targeted arm-conditions')
    print('Report:', a.output/'INTERVENTION_REPORT.md')


if __name__ == '__main__':
    sys.exit(main())
