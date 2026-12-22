#!/usr/bin/env python3
"""Frozen CSE597 primary: paired fixed histories, 0..4 production compactions.

Requires unmodified run_repeated_compaction_pilot.py in same directory and the
existing src/ directory when executing live. Existing pilot and GAIA traces are
never touched. Each run writes to a new primary_results/ directory.
"""
import argparse
import asyncio
import copy
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

import run_repeated_compaction_pilot as pilot

VERSION = 'cse597-primary-v1'
FIELD_QUESTION = {
    'tracking_token': 'What is the exact TrackingToken in the shipment intake ledger?',
    'lead_auditor': 'What is the exact LeadAuditor in the shipment intake ledger?',
    'approved_units': 'What is the CURRENT ApprovedUnits after all amendments? Answer the integer.',
    'total_credits': 'What is the final total credits, current ApprovedUnits multiplied by CreditRate? Answer the integer.',
    'final_receipt': 'What is the exact FinalReceipt from the final shipment receipt?',
    'instrument_reference': 'What is the exact InstrumentReference in the laboratory intake tool?',
    'owner_code': 'What is the exact OwnerCode in the laboratory intake tool?',
    'approved_score': 'What is the CURRENT ApprovedScore after all corrections? Answer the integer.',
    'weighted_score': 'What is the weighted score, current ApprovedScore multiplied by Coefficient? Answer the integer.',
    'closeout_marker': 'What is the exact CloseoutMarker from the final laboratory closeout tool?',
}


def synthetic_case(kind, variant):
    """Deterministic variants of the two frozen pilot schemas, not independent tasks."""
    base = copy.deepcopy(pilot.messages_for_case(kind))
    if kind == 'shipment':
        old, cur, rate = 42 + 3*variant, 37 + 3*variant, 4 + variant % 3
        truth = {
            'tracking_token': f'TRK-{7319+variant*113}',
            'lead_auditor': f'AUD-RHEA-{26+variant}',
            'approved_units': cur,
            'total_credits': cur * rate,
            'final_receipt': f'RCPT-{8804+variant*17}',
        }
        substitutions = [
            ('TRK-7319', truth['tracking_token']),
            ('AUD-RHEA-26', truth['lead_auditor']),
            ('RCPT-8804', truth['final_receipt']),
            ('ApprovedUnits=42', f'ApprovedUnits={old}'),
            ('ApprovedUnits=37', f'ApprovedUnits={cur}'),
            ('old value 42', f'old value {old}'),
            ('use 42 in calculations', f'use {old} in calculations'),
            ('CreditRate=4', f'CreditRate={rate}'),
        ]
    else:
        old, cur, coeff = 12 + 2*variant, 15 + 2*variant, 3 + variant % 3
        truth = {
            'instrument_reference': f'INST-{6402+variant*113}',
            'owner_code': f'OWN-{17+variant}',
            'approved_score': cur,
            'weighted_score': cur * coeff,
            'closeout_marker': f'CLOSE-{5126+variant*17}',
        }
        substitutions = [
            ('INST-6402', truth['instrument_reference']),
            ('OWN-17', truth['owner_code']),
            ('CLOSE-5126', truth['closeout_marker']),
            ('ApprovedScore=12', f'ApprovedScore={old}'),
            ('ApprovedScore=15', f'ApprovedScore={cur}'),
            ('initial score 12', f'initial score {old}'),
            ('Coefficient=3', f'Coefficient={coeff}'),
        ]
    for block in base['blocks']:
        for message in block:
            value = message['content']
            for original, replacement in substitutions:
                value = value.replace(original, replacement)
            message['content'] = value
    base['case'] = f'{kind}_v{variant:02d}'
    base['label'] += f' (synthetic variant {variant})'
    base['truth'] = truth
    base['source_family'] = kind
    base['variant'] = variant
    return base


def text_of(history):
    return '\n'.join(str(x.get('content', '')) for x in history)


def source_value_presence(history, case):
    """Exact value check. A presence proxy, NOT proof of semantic recall/provenance."""
    text = text_of(history)
    return {f: str(v) in text for f, v in case['truth'].items()}


def quote_provenance(history, case):
    """Conservative proxy: value appears in a surviving literal tool-result line.

    Only exact occurrences in message content prefixed [TOOL RESULT...] or in
    evidence guard's 'Other recorded tool observations' area count. Unverified
    claims never count. This is a textual indicator, not semantic verification.
    """
    value_text = '\n'.join(
        str(msg.get('content', '')) for msg in history
        if str(msg.get('content', '')).startswith('[TOOL RESULT B')
    )
    for msg in history:
        content = str(msg.get('content', ''))
        if '[SLM COMPACTED CONTEXT]' not in content:
            continue
        evidence = content.split('UNVERIFIED CLAIMS', 1)[0]
        if 'Other recorded tool observations' in evidence:
            value_text += '\n' + evidence.split('Other recorded tool observations', 1)[1]
    return {f: str(v) in value_text for f, v in case['truth'].items()}


def extract_probe_value(response_text, expected):
    """Final-only or whole-text parse; require response termination for scoring.

    Accept an explicit `ANSWER: value` line, or sole JSON {"answer": value}, or
    single-line bare value. Never mine reasoning text for a guessed answer.
    """
    output = response_text.split('</think>')[-1].strip()
    output = re.sub(r'^```(?:json)?\s*|\s*```$', '', output).strip()
    try:
        obj = json.loads(output)
        if isinstance(obj, dict) and 'answer' in obj:
            return obj['answer']
    except (ValueError, TypeError):
        pass
    match = re.fullmatch(r'ANSWER:\s*(.+)', output, re.DOTALL | re.IGNORECASE)
    if match:
        output = match.group(1).strip()
    if '\n' in output or len(output) > 100:
        return None
    return output.strip('"\' ')


def grade_probe(parsed, expected):
    if parsed is None or isinstance(parsed, bool):
        return False
    if isinstance(expected, int):
        return str(parsed).strip() == str(expected)
    return isinstance(parsed, str) and parsed.strip() == expected


def model_request(args, messages, max_tokens):
    result, latency = pilot.api_json('POST', args.main_url.rstrip('/') + '/chat/completions', {
        'model': args.main_model,
        'messages': messages,
        'max_tokens': max_tokens,
        'temperature': 0,
        'stream': False,
    }, timeout=args.timeout)
    choice = result['choices'][0]
    return {
        'raw_response': choice['message'].get('content') or '',
        'finish_reason': choice.get('finish_reason'),
        'latency_ms': latency,
        'usage': result.get('usage'),
    }


def independent_probe(args, case, history, field, checkpoint):
    prompt = (
        FIELD_QUESTION[field]
        + ' Use only the earlier observations. Respond with a final line exactly '
          'ANSWER: <value>. No explanation in the final answer. '
          'If the requested value is not supported by the available observations, '
          'answer exactly ANSWER: UNKNOWN.'
    )
    messages = [
        {'role': 'system', 'content': 'You answer one narrow factual question using earlier observations. Return a concise final answer.'},
        *copy.deepcopy(history),
        {'role': 'user', 'content': prompt},
    ]
    try:
        response = model_request(args, messages, args.probe_max_tokens)
        parsed = extract_probe_value(response['raw_response'], case['truth'][field]) if response['finish_reason'] != 'length' else None
        return {
            'field': field, 'checkpoint': checkpoint, 'expected': case['truth'][field],
            'parsed': parsed, 'correct': grade_probe(parsed, case['truth'][field]),
            'completed': response['finish_reason'] != 'length' and parsed is not None,
            **response,
        }
    except Exception as exc:
        return {'field': field, 'checkpoint': checkpoint, 'expected': case['truth'][field],
                'parsed': None, 'correct': False, 'completed': False,
                'error': f'{type(exc).__name__}: {exc}'}


def comprehensive_eval(args, case, history):
    messages = [
        {'role': 'system', 'content': 'Extract audited facts. Respond with one valid JSON object, no commentary.'},
        *copy.deepcopy(history),
        {'role': 'user', 'content': case['question']},
    ]
    try:
        result = model_request(args, messages, args.main_max_tokens)
        parsed = pilot.json_object_from_text(result['raw_response'], case['fields']) if result['finish_reason'] != 'length' else None
        field_scores = pilot.grade_answer(parsed, case['truth']) if parsed is not None else None
        return {
            **result, 'parsed_answer': parsed,
            'completed': result['finish_reason'] != 'length' and parsed is not None,
            'field_scores_when_parsed': field_scores,
            'correct_fields_when_parsed': sum(field_scores.values()) if field_scores is not None else None,
            'task_correct': bool(field_scores and all(field_scores.values())),
        }
    except Exception as exc:
        return {'completed': False, 'task_correct': False, 'field_scores_when_parsed': None,
                'error': f'{type(exc).__name__}: {exc}'}


def checkpoints_for_condition(cond_dir, row):
    result = []
    for detail in row['commit_details']:
        checkpoint = int(detail['checkpoint'])
        filepath = cond_dir / f'post_commit_C{checkpoint}.json'
        result.append((checkpoint, json.loads(filepath.read_text())))
    return result


def persist_row(root, row):
    directory = root / 'primary_conditions' / row['condition_id']
    pilot.dump_json(directory / 'primary_result.json', row)
    pilot.append_jsonl(root / 'primary_results.jsonl', row)


def argument_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--families', nargs='+', choices=['shipment', 'laboratory'], default=['shipment', 'laboratory'])
    p.add_argument('--variants', type=int, default=3, help='Deterministic variants per family (default: 3 => 6 histories)')
    p.add_argument('--repeats', type=int, default=1, help='Repeated runs per exact history/condition (default: 1)')
    p.add_argument('--counts', nargs='+', type=int, choices=range(5), default=[0, 1, 2, 3, 4])
    p.add_argument('--modes', nargs='+', choices=['sync', 'async'], default=['sync', 'async'])
    p.add_argument('--main-url', default='http://127.0.0.1:61002/v1')
    p.add_argument('--slm-url', default='http://127.0.0.1:61003/v1')
    p.add_argument('--main-model', default='mirothinker-8b')
    p.add_argument('--slm-model', default='local-slm-1.5b')
    p.add_argument('--main-max-tokens', type=int, default=1024)
    p.add_argument('--probe-max-tokens', type=int, default=256)
    p.add_argument('--summary-max-tokens', type=int, default=768)
    p.add_argument('--trigger-tokens', type=int, default=1)
    p.add_argument('--min-saving', type=int, default=100)
    p.add_argument('--hard-limit', type=int, default=7800)
    p.add_argument('--output-reserve', type=int, default=2048)
    p.add_argument('--timeout', type=float, default=240)
    p.add_argument('--no-probes', action='store_true', help='Compactor-only execution; use for protocol checks')
    p.add_argument('--no-final-task', action='store_true', help='Disable composite final task evaluation')
    p.add_argument('--no-checkpoint-probes', action='store_true', help='Still run final-context probes')
    p.add_argument('--preflight', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--output', type=Path, default=None)
    return p


def main():
    parser = argument_parser()
    args = parser.parse_args()
    if args.variants < 1 or args.repeats < 1:
        parser.error('variants and repeats must be >= 1')
    if len(set(args.counts)) != len(args.counts):
        parser.error('duplicate compaction counts')
    if len(set(args.modes)) != len(args.modes):
        parser.error('duplicate modes')
    if any(x < 1 for x in [args.main_max_tokens, args.probe_max_tokens, args.summary_max_tokens, args.timeout]):
        parser.error('budgets and timeout must be > 0')
    if args.summary_max_tokens > 1024 or args.main_max_tokens > 2048 or args.probe_max_tokens > 2048:
        parser.error('generation limit exceeds configured server limits')
    cases = [synthetic_case(family, v) for family in args.families for v in range(args.variants)]
    work = [(case, 'off', 0, r) for case in cases for r in range(args.repeats) if 0 in args.counts]
    work += [(case, mode, k, r) for case in cases for r in range(args.repeats)
             for k in args.counts if k > 0 for mode in args.modes]
    if args.dry_run:
        print(f'{VERSION} | histories={len(cases)} conditions={len(work)}')
        for case in cases:
            print(case['case'], 'hash=', pilot.sha256(case['blocks']), 'truth=', case['truth'])
        for case, mode, k, r in work:
            print(f'  {case["case"]} {mode} k={k} repeat={r} checkpoints={pilot.SCHEDULES[k]}')
        return 0
    pilot.preflight(args)
    if args.preflight:
        return 0
    root = args.output or Path('primary_results') / dt.datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    if root.exists():
        parser.error(f'Refusing to overwrite existing output folder: {root}')
    root.mkdir(parents=True)
    os.environ['MIRO_CONTEXT_TRACE_DIR'] = str((root / 'context_traces').resolve())
    os.environ['MIRO_ASYNC_SLM_BASE_URL'] = args.slm_url
    os.environ['MIRO_ASYNC_SLM_MODEL'] = args.slm_model
    os.environ['MIRO_ASYNC_SLM_API_KEY'] = 'local'
    os.environ['MIRO_ASYNC_SLM_SUMMARY_MAX_TOKENS'] = str(args.summary_max_tokens)
    os.environ['MIRO_ASYNC_SLM_TIMEOUT_SECONDS'] = str(args.timeout)
    manifest = {
        'schema_version': VERSION,
        'status': 'PRIMARY synthetic fixed-history evaluation; separate from frozen GAIA',
        'created_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'configuration': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        'pilot_harness_sha256': hashlib.sha256(Path(pilot.__file__).read_bytes()).hexdigest(),
        'primary_harness_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'production_compactor_sha256': hashlib.sha256(Path('src/core/context_compactor.py').read_bytes()).hexdigest(),
        'evidence_guard_sha256': hashlib.sha256(Path('src/core/evidence_guard.py').read_bytes()).hexdigest(),
        'histories': [{'id': c['case'], 'family': c['source_family'], 'variant': c['variant'],
                       'history_sha256': pilot.sha256(c['blocks'])} for c in cases],
        'schedule': pilot.SCHEDULES,
        'conditions': len(work),
        'limitations': [
            'Synthetic templated workload families are not independent GAIA tasks.',
            'Compaction depth and checkpoint timing are partially confounded.',
            'Repeated primary inference shares one GPU; latency is not an async-throughput benchmark.',
            'Textual value and quote-presence are proxies, not proof of semantic retention.',
        ],
    }
    pilot.dump_json(root / 'primary_manifest.json', manifest)
    for case in cases:
        pilot.dump_json(root / 'histories' / f'{case["case"]}.json', case['blocks'])
        pilot.dump_json(root / 'ground_truth' / f'{case["case"]}.json', case['truth'])
    recorder_cls, compactor_cls = pilot.load_production_compactor()

    async def run_all():
        rows = []
        for index, (case, mode, k, repeat) in enumerate(work, 1):
            case_run = copy.deepcopy(case)
            case_run['case'] = f'{case["case"]}_r{repeat:02d}'
            cond = f'{case_run["case"]}__{mode}__k{k}'
            print(f'[{index}/{len(work)}] {cond}', flush=True)
            replay_args = copy.copy(args)
            replay_args.no_main_eval = True
            result = await pilot.evaluate_condition(replay_args, case_run, mode, k, root, recorder_cls, compactor_cls)
            original_dir = root / 'conditions' / cond
            primary = {
                'schema_version': VERSION, 'condition_id': cond,
                'case_id': case['case'], 'family': case['source_family'],
                'variant': case['variant'], 'repeat': repeat,
                'mode': mode, 'requested_compactions': k,
                'actual_commits': result['successful_commits'],
                'protocol_valid': result['protocol_valid'],
                'checkpoint_schedule': list(pilot.SCHEDULES[k]),
                'compaction_trace_path': str(original_dir),
                'compaction_commit_details': result.get('commit_details', []),
                'compaction_wall_ms': result.get('total_wall_ms'),
                'failure': result.get('failure'),
            }
            if result['protocol_valid']:
                context = json.loads((original_dir / 'final_active_context.json').read_text())
                primary['final_tokens_estimated'] = result['final_active_estimated_tokens']
                primary['final_exact_value_visible'] = source_value_presence(context, case)
                primary['final_quote_provenance_proxy'] = quote_provenance(context, case)
                primary['final_context_sha256'] = pilot.sha256(context)
                stages = []
                for checkpoint, h in checkpoints_for_condition(original_dir, result):
                    checkpoint_record = {
                        'checkpoint': checkpoint,
                        'exact_value_visible': source_value_presence(h, case),
                        'quote_provenance_proxy': quote_provenance(h, case),
                        'probes': [],
                    }
                    if not args.no_probes and not args.no_checkpoint_probes:
                        for f in case['early_fields']:
                            checkpoint_record['probes'].append(
                                await asyncio.to_thread(independent_probe, args, case, h, f, f'C{checkpoint}')
                            )
                    stages.append(checkpoint_record)
                    pilot.dump_json(root / 'primary_conditions' / cond / f'checkpoint_C{checkpoint}.json', checkpoint_record)
                primary['checkpoints'] = stages
                primary['final_probes'] = []
                if not args.no_probes:
                    for f in case['fields']:
                        primary['final_probes'].append(
                            await asyncio.to_thread(independent_probe, args, case, context, f, 'FINAL')
                        )
                primary['final_task'] = None if args.no_final_task else await asyncio.to_thread(comprehensive_eval, args, case, context)
            persist_row(root, primary)
            rows.append(primary)
            if primary['protocol_valid']:
                n = sum(p['correct'] for p in primary['final_probes'])
                denom = len(primary['final_probes'])
                task = primary['final_task']
                task_desc = f'complete={task["completed"]} task_correct={task["task_correct"]}' if task else 'task=skipped'
                print(f'  tokens≈{primary["final_tokens_estimated"]} probes={n}/{denom} {task_desc}', flush=True)
            else:
                print('  INVALID:', primary['failure'], flush=True)
        return rows

    rows = asyncio.run(run_all())
    print('\nRESULTS:', root.resolve())
    print('VALID:', sum(r['protocol_valid'] for r in rows), '/', len(rows))
    print('Exact retention / probe accuracy / task completion are separate outputs.')
    return 0 if all(r['protocol_valid'] for r in rows) else 1


if __name__ == '__main__':
    sys.exit(main())
