#!/usr/bin/env python3
"""Bounded CSE597 robustness study; run inside agent/apps/miroflow-agent.

15 histories, 3 genuinely different workload families, 4 policy arms:
  off (uncompacted), legacy_sync (archived original policy),
  revised_sync, revised_async.

No changes to production modules or frozen primary results. The legacy
implementation is loaded in an isolated Python package from a local Git
checkout of the archived project branch, never swapped into src/core.

CLI:
  python run_cse597_robustness.py --dry-run
  python run_cse597_robustness.py --baseline-repo /path/to/cse597-async-context-compaction
"""
import argparse
import asyncio
import copy
import datetime as dt
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import types

import run_cse597_primary as primary
import run_repeated_compaction_pilot as pilot

VERSION = 'cse597-robustness-v1'
ARMS = ('off', 'legacy_sync', 'revised_sync', 'revised_async')
FAMILIES = ('financial', 'scheduling', 'documents')
LEGACY_PATHS = (
    'agent/apps/miroflow-agent/src/core/context_compactor.py',
    'agent/apps/miroflow-agent/src/core/evidence_guard.py',
)


def archive(index, family, variant):
    """Irrelevant, non-key=value noise; intentionally long to exercise compaction."""
    lines = [
        f'Archive appendix, {family}, record segment {index}, version {variant}: ' +
        'administrative filing guidance describes ordering, paper quality, and review routing.',
        'Desk operations bulletin: archived material should not modify the current approved record.',
        'General process: keep identifiers and dates attached to the originating documents.',
        'Inventory note: catalogue shelves are grouped by department, season, and responsible desk.',
        'Retention manual: unrelated documents should not override corrections in the source record.',
    ]
    return '[TOOL APPENDIX: UNRELATED BACKGROUND]\n' + '\n'.join(lines[(j + index + variant) % len(lines)] for j in range(30))


def case_family(family, variant):
    # Variants change the narrative layout, amendment direction, source conflict,
    # numeric operands and distractors; not only identifiers.
    v = variant
    if family == 'financial':
        old, current, rate = 18 + 5*v, 22 + (3*v if v % 2 else 2*v), 5 + v
        if old == current:
            current += 3
        vals = {
            'invoice_ref': f'INV-{5831+113*v}', 'approver_code': f'APR-{31+v}',
            'approved_units': current, 'total_due': current * rate,
            'payment_receipt': f'PAY-{6102+23*v}',
        }
        src = [
            f'[TOOL RESULT B0] Invoice intake: InvoiceRef={vals["invoice_ref"]}; ApproverCode={vals["approver_code"]}; ApprovedUnits={old}; document retained.',
            f'[TOOL RESULT B1] Supplier correspondence: a draft proposes ApprovedUnits={old+7}; the proposal is NOT authorized and does not replace intake.',
            f'[TOOL RESULT B2] Approved amendment: ApprovedUnits={current} is CURRENT and supersedes ApprovedUnits={old}; the supplier proposal remains nonbinding.',
            f'[TOOL RESULT B3] Contract tariff: UnitPrice={rate} for each approved unit; total_due = CURRENT ApprovedUnits multiplied by UnitPrice.',
            f'[TOOL RESULT B4] Payment closeout: PaymentReceipt={vals["payment_receipt"]}; final receipt does not alter the amendment or rate.',
        ]
        task = ('Reconcile invoice records chronologically. Report InvoiceRef, ApproverCode, '
                'CURRENT ApprovedUnits, total_due calculated as current ApprovedUnits times UnitPrice, '
                'and PaymentReceipt. Treat proposals as nonbinding and amendments as authoritative.')
        fields = list(vals)
        literals = [f'InvoiceRef={vals["invoice_ref"]}', f'ApproverCode={vals["approver_code"]}',
                    f'ApprovedUnits={old}', f'ApprovedUnits={current}', f'UnitPrice={rate}',
                    f'PaymentReceipt={vals["payment_receipt"]}']
    elif family == 'scheduling':
        old, current, delay = 12 + 3*v, (9 + 4*v if v % 2 else 15 + 3*v), 2 + v
        vals = {
            'project_ref': f'PRJ-{4420+107*v}', 'planner_code': f'PLAN-{42+v}',
            'approved_day': current, 'final_day': current + delay,
            'closeout_tag': f'SCH-{7701+19*v}',
        }
        src = [
            f'[TOOL RESULT B0] Scheduling intake: ProjectRef={vals["project_ref"]}; PlannerCode={vals["planner_code"]}; ApprovedDay={old} (day index).',
            f'[TOOL RESULT B1] Calendar memo: provisional deadline is day {old+delay+3}; provisional dates are not approved.',
            f'[TOOL RESULT B2] Signed schedule revision: ApprovedDay={current} is CURRENT, replacing ApprovedDay={old}.',
            f'[TOOL RESULT B3] Dependency register: DelayDays={delay}; final_day equals CURRENT ApprovedDay plus DelayDays.',
            f'[TOOL RESULT B4] Schedule closeout: CloseoutTag={vals["closeout_tag"]}; revision and dependency remain valid.',
        ]
        task = ('Track schedule corrections and dependencies. Report ProjectRef, PlannerCode, '
                'CURRENT ApprovedDay, final_day computed as ApprovedDay plus DelayDays, and CloseoutTag. '
                'Use the signed revision rather than the provisional calendar memo.')
        fields = list(vals)
        literals = [f'ProjectRef={vals["project_ref"]}', f'PlannerCode={vals["planner_code"]}',
                    f'ApprovedDay={old}', f'ApprovedDay={current}', f'DelayDays={delay}',
                    f'CloseoutTag={vals["closeout_tag"]}']
    else:
        old, current, adjustment = 31 + 4*v, 27 + (3*v if v % 2 else 2*v), 3 + v
        vals = {
            'case_ref': f'CASE-{2309+149*v}', 'reviewer_code': f'REV-{56+v}',
            'accepted_count': current, 'net_count': current - adjustment,
            'decision_marker': f'DEC-{9024+29*v}',
        }
        src = [
            f'[TOOL RESULT B0] Document A intake: CaseRef={vals["case_ref"]}; ReviewerCode={vals["reviewer_code"]}; AcceptedCount={old}.',
            f'[TOOL RESULT B1] Document B (superseded draft): the draft estimates AcceptedCount={old+5}; this draft has no approval.',
            f'[TOOL RESULT B2] Signed reconciliation notice: AcceptedCount={current} is CURRENT and supersedes AcceptedCount={old} and the draft.',
            f'[TOOL RESULT B3] Decision annex: AdjustmentCount={adjustment}; net_count equals CURRENT AcceptedCount minus AdjustmentCount.',
            f'[TOOL RESULT B4] Signed decision: DecisionMarker={vals["decision_marker"]}; no later changes to accepted or adjustment counts.',
        ]
        task = ('Synthesize conflicting records with document-level provenance. Report CaseRef, '
                'ReviewerCode, CURRENT AcceptedCount, net_count computed as AcceptedCount minus '
                'AdjustmentCount, and DecisionMarker. Signed reconciliations supersede drafts.')
        fields = list(vals)
        literals = [f'CaseRef={vals["case_ref"]}', f'ReviewerCode={vals["reviewer_code"]}',
                    f'AcceptedCount={old}', f'AcceptedCount={current}',
                    f'AdjustmentCount={adjustment}', f'DecisionMarker={vals["decision_marker"]}']

    # Rotate content wording without moving the relevant observations across
    # checkpoint positions. One variation adds a FAILED unrelated lookup, without
    # erasing the authoritative value. This exposes error preservation behavior.
    if v == 3:
        src[1] += ' Secondary archive search returned 404: missing optional attachment; primary records remain available.'
    elif v == 4:
        src[1] += ' A reviewer requested the original signed record before relying on any draft.'
    blocks = []
    for i, observation in enumerate(src):
        block = []
        if i == 0:
            block.append({'role': 'user', 'content': f'{family.title()} audit scenario {v}. {task}'})
        block.append({'role': 'assistant', 'content': f'Inspecting chronological record B{i} for {family}.'})
        block.append({'role': 'user', 'content': observation})
        if i < 4:
            block.append({'role': 'user', 'content': archive(i, family, v)})
        blocks.append(block)

    question = ('Using ONLY earlier tool observations, return a single JSON object with exact keys '
                'and types: ' + ', '.join(f'{key} ({"integer" if type(val) is int else "string"})'
                for key, val in vals.items()) +
                '. No explanation, markdown fences or extra keys. Respect signed amendments '
                'and calculate the derived field using the recorded operands.')
    return {
        'case': f'{family}_v{v:02d}', 'label': f'{family} independent scenario {v}',
        'source_family': family, 'variant': v,
        'blocks': blocks, 'question': question, 'truth': vals,
        'fields': fields, 'early_fields': fields[:2], 'late_field': fields[-1],
        'required_literals': literals,
    }


def all_cases(n):
    return [case_family(f, v) for f in FAMILIES for v in range(n)]


def git_show(repo, ref, path):
    proc = subprocess.run(['git', '-C', str(repo), 'show', f'{ref}:{path}'],
                          capture_output=True, text=True, check=False)
    if proc.returncode:
        raise RuntimeError(f'Could not retrieve archived {path} from {repo} ({ref}): {proc.stderr.strip()}')
    return proc.stdout


def prepare_legacy(repo, ref, root):
    """Read original code from local Git, snapshot it, and import in isolation."""
    files = {Path(p).name: git_show(repo, ref, p) for p in LEGACY_PATHS}
    if 'trusted_prior_evidence' in files['context_compactor.py'] or '_source_evidence_view' in files['evidence_guard.py']:
        raise RuntimeError('Archived reference is not the original-policy implementation; refusing mislabeled baseline')
    if 'def validate_and_render(raw, snapshot):' not in files['evidence_guard.py']:
        raise RuntimeError('Unexpected original evidence guard API')
    folder = root / 'archived_baseline_source'
    folder.mkdir(exist_ok=True, parents=True)
    for name, content in files.items():
        dest = folder / name
        if dest.exists() and dest.read_text() != content:
            raise RuntimeError(f'Archived source changed across resume: {dest}')
        dest.write_text(content)
    name = 'cse597_original_policy_isolated'
    package = types.ModuleType(name)
    package.__path__ = [str(folder)]
    sys.modules[name] = package
    for stem in ('evidence_guard', 'context_compactor'):
        spec = importlib.util.spec_from_file_location(f'{name}.{stem}', folder / f'{stem}.py')
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    comp = sys.modules[f'{name}.context_compactor']
    return comp.ContextRecorder, comp.AsyncSLMCompactor, {
        name: hashlib.sha256(s.encode()).hexdigest() for name, s in files.items()
    }


def source_backing(case, context):
    """Conservative source-excerpt check: each required literal must occur
    inside an exact original source quotation in the active history.
    A summary's speculative or generated text does not qualify.
    """
    source_messages = [m['content'] for block in case['blocks'] for m in block
                       if m['content'].startswith('[TOOL RESULT B')]
    verified_excerpts = []
    for m in context:
        content = str(m.get('content', ''))
        if content.startswith('[TOOL RESULT B') and content in source_messages:
            verified_excerpts.append(content)
        if '[SLM COMPACTED CONTEXT]' in content:
            # Only look in the source-quotation section, not warnings, claims,
            # suggested actions, or prose that happens to repeat an identifier.
            if 'Other recorded tool observations' not in content:
                continue
            section = content.split('Other recorded tool observations', 1)[1]
            for boundary in ('UNVERIFIED CLAIMS', 'Remaining work proposed by summarizer',
                             'Observed tool errors or warnings'):
                section = section.split(boundary, 1)[0]
            for line in section.splitlines():
                if not line.startswith('- ') or '[TOOL RESULT B' not in line:
                    continue
                excerpt = line[line.index('[TOOL RESULT B'):].strip()
                if any(excerpt in original for original in source_messages):
                    verified_excerpts.append(excerpt)
    return {literal: any(literal in excerpt for excerpt in verified_excerpts)
            for literal in case['required_literals']}


def load_rows(path):
    rows = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = (row['arm'], row['case_id'])
            if key in rows:
                raise RuntimeError(f'Duplicate output condition: {key}')
            rows[key] = row
    return rows


def append_jsonl(path, row):
    pilot.append_jsonl(path, row)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline-repo', type=Path,
                   default=None,
                   help='Local Git checkout holding the archived original policy')
    p.add_argument('--baseline-ref', default='b1d35dc39cdfe9f7ac6beba97f634aa5574f1f7b',
                   help='Immutable Git commit for archived original policy; hashes recorded')
    p.add_argument('--output', type=Path, default=Path('offline_diagnostics/robustness_15_v1'))
    p.add_argument('--num-per-family', type=int, default=5)
    p.add_argument('--arms', nargs='+', choices=ARMS, default=list(ARMS))
    p.add_argument('--main-url', default='http://127.0.0.1:61002/v1')
    p.add_argument('--slm-url', default='http://127.0.0.1:61003/v1')
    p.add_argument('--main-model', default='mirothinker-8b')
    p.add_argument('--slm-model', default='local-slm-1.5b')
    p.add_argument('--max-tokens', type=int, default=1024)
    p.add_argument('--summary-max-tokens', type=int, default=768)
    p.add_argument('--timeout', type=float, default=240)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--resume', action='store_true')
    return p.parse_args()


def main():
    args = parse_args()
    if args.num_per_family not in range(1, 6):
        raise SystemExit('--num-per-family must be 1..5')
    if args.output.resolve() == Path('primary_results/20261130-230823-087020').resolve():
        raise SystemExit('Refusing to write inside frozen results')
    cases = all_cases(args.num_per_family)
    config = {
        'version': VERSION,
        'cases': {c['case']: pilot.sha256(c['blocks']) for c in cases},
        'main_max_tokens': args.max_tokens, 'slm_summary_max_tokens': args.summary_max_tokens,
        'trigger_tokens': 1, 'min_saving': 100, 'hard_limit': 7800, 'output_reserve': 2048,
        'model': args.main_model, 'slm_model': args.slm_model,
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'baseline_ref': args.baseline_ref, 'arms': list(args.arms),
    }
    if args.dry_run:
        for case in cases:
            print(case['case'], '|', case['truth'])
        print(f'Planned: {len(cases)} distinct histories × {len(args.arms)} arms = {len(cases)*len(args.arms)} conditions')
        print('Only k=4 for compacted arms; checkpoint schedule C1,C2,C3,C4')
        return 0
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / 'manifest.json'
    if manifest.exists():
        prior = json.loads(manifest.read_text())
        if prior['configuration'] != config:
            raise RuntimeError('Configuration/source changed; choose a fresh --output directory')
        if not args.resume:
            raise RuntimeError(f'Output exists: {root}; use --resume to reuse finished conditions')
    else:
        pilot.dump_json(manifest, {'configuration': config, 'created_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
                                   'note': 'Separate robustness study; not frozen primary data'})
        for case in cases:
            pilot.dump_json(root/'histories'/f'{case["case"]}.json', case['blocks'])
            pilot.dump_json(root/'ground_truth'/f'{case["case"]}.json', case['truth'])
            pilot.dump_json(root/'case_metadata'/f'{case["case"]}.json',
                            {'question': case['question'], 'required_literals': case['required_literals'],
                             'source_family': case['source_family'], 'variant': case['variant']})
    existing = load_rows(root/'robustness_results.jsonl')
    legacy = None
    hashes = None
    if 'legacy_sync' in args.arms:
        if args.baseline_repo is None:
            raise SystemExit('--baseline-repo is required for legacy_sync; use an authorized historical checkout')
        legacy = prepare_legacy(args.baseline_repo, args.baseline_ref, root)
        hashes = legacy[2]
        pilot.dump_json(root/'archived_baseline_hashes.json', hashes)
    revised = pilot.load_production_compactor()
    cfg = argparse.Namespace(
        main_url=args.main_url, slm_url=args.slm_url,
        main_model=args.main_model, slm_model=args.slm_model,
        main_max_tokens=args.max_tokens, timeout=args.timeout,
        summary_max_tokens=args.summary_max_tokens,
        min_saving=100, trigger_tokens=1, hard_limit=7800, output_reserve=2048,
        no_main_eval=True,
    )
    # Both endpoints required for compacted conditions, only main for off.
    if any(arm != 'off' for arm in args.arms):
        pilot.preflight(cfg)
    else:
        print('Main endpoint model IDs:', pilot.model_ids(args.main_url))
    os.environ['MIRO_ASYNC_SLM_BASE_URL'] = args.slm_url
    os.environ['MIRO_ASYNC_SLM_MODEL'] = args.slm_model
    os.environ['MIRO_ASYNC_SLM_API_KEY'] = 'local'
    os.environ['MIRO_ASYNC_SLM_SUMMARY_MAX_TOKENS'] = str(args.summary_max_tokens)
    os.environ['MIRO_ASYNC_SLM_TIMEOUT_SECONDS'] = str(args.timeout)
    os.environ['MIRO_CONTEXT_TRACE_DIR'] = str((root/'context_traces').resolve())

    conditions = [(arm, case) for arm in args.arms for case in cases]
    async def execute():
        for i, (arm, case) in enumerate(conditions, 1):
            key = (arm, case['case'])
            if key in existing:
                print(f'[{i}/{len(conditions)}] SKIP finished {arm}/{case["case"]}', flush=True)
                continue
            mode = 'async' if arm == 'revised_async' else 'sync' if arm != 'off' else 'off'
            k = 0 if arm == 'off' else 4
            print(f'[{i}/{len(conditions)}] {arm}/{case["case"]} k={k}', flush=True)
            cls = (legacy[:2] if arm == 'legacy_sync' else revised)
            arm_root = root/'arms'/arm
            result = await pilot.evaluate_condition(cfg, copy.deepcopy(case), mode, k, arm_root, *cls)
            condition_dir = arm_root/'conditions'/f'{case["case"]}__{mode}__k{k}'
            answer = None
            source_checks = None
            if result['protocol_valid'] and result['successful_commits'] == k:
                context = json.loads((condition_dir/'final_active_context.json').read_text())
                source_checks = source_backing(case, context)
                answer = await asyncio.to_thread(primary.comprehensive_eval, cfg, case, context)
            row = {
                'arm': arm, 'case_id': case['case'], 'family': case['source_family'],
                'history_sha256': pilot.sha256(case['blocks']),
                'protocol_valid': result['protocol_valid'],
                'requested_compactions': k, 'actual_commits': result['successful_commits'],
                'estimated_context_tokens': result.get('final_active_estimated_tokens'),
                'source_checks': source_checks,
                'all_six_source_backed': bool(source_checks and all(source_checks.values())),
                'completed': bool(answer and answer.get('completed')),
                'task_correct': bool(answer and answer.get('task_correct')),
                'finish_reason': answer.get('finish_reason') if answer else None,
                'completion_tokens': (answer.get('usage') or {}).get('completion_tokens') if answer else None,
                'parsed_answer': answer.get('parsed_answer') if answer else None,
                'error': (answer.get('error') if answer else None) or result.get('failure'),
            }
            pilot.dump_json(condition_dir/'robustness_result.json', row)
            if answer:
                pilot.dump_json(condition_dir/'main_response.json', answer)
            append_jsonl(root/'robustness_results.jsonl', row)
            existing[key] = row
            print(f'  commits={row["actual_commits"]}/{k}; cited={sum((source_checks or {}).values())}/6; '
                  f'completed={row["completed"]}; correct={row["task_correct"]}; '
                  f'finish={row["finish_reason"]}', flush=True)
    asyncio.run(execute())
    print('\nSaved:', (root/'robustness_results.jsonl').resolve())
    print('Run: python analyze_cse597_robustness.py --root', root)


if __name__ == '__main__':
    sys.exit(main())
