#!/usr/bin/env python3
"""CSE 597 frozen primary evaluation: corrected, OFFLINE, read-only analysis.

Run from miroflow-agent:
    python analyze_cse597_final.py primary_results/20261130-230823-087020

Reads the frozen JSONL and corresponding saved final contexts. Does not import
models, connect to servers, or modify original results. Writes only to a NEW
final_analysis folder, refusing to overwrite an existing directory.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

DERIVED = {'shipment': 'total_credits', 'laboratory': 'weighted_score'}
EARLY = {'shipment': ('tracking_token', 'lead_auditor'),
         'laboratory': ('instrument_reference', 'owner_code')}


def ratio(n, d):
    return round(n / d, 6) if d else None


def mean(values):
    return round(statistics.mean(values), 6) if values else None


def save_csv(path, rows, keys=None):
    rows = list(rows)
    fields = list(keys) if keys else list(dict.fromkeys(k for row in rows for k in row))
    if not fields:
        raise ValueError(f'No rows/columns to write to {path}')
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def load_records(path):
    records = []
    with path.open(encoding='utf-8') as handle:
        for line_no, line in enumerate(handle, 1):
            if line.strip():
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as err:
                    raise ValueError(f'Invalid JSON at {path}:{line_no}: {err}') from err
                records.append(obj)
    if not records:
        raise ValueError('Empty primary_results.jsonl')
    ids = [r['condition_id'] for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate condition_id records found: aborting analysis')
    return records


def context_path(root, record):
    # Construct from result root and condition_id, not an arbitrary path in JSON.
    return root / 'conditions' / record['condition_id'] / 'final_active_context.json'


def text_from_context(path):
    if not path.is_file():
        raise FileNotFoundError(f'Missing saved final context: {path}')
    msgs = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(msgs, list):
        raise ValueError(f'Expected list of messages in {path}')
    return '\n'.join(str(msg.get('content', '')) for msg in msgs)


def derived_inputs_visible(text, record, expected):
    """Checks explicitly labeled operands, not the derived answer string.

    Reports a text-proxy only: presence is not reliable provenance or semantic
    correctness, and a value under UNVERIFIED CLAIMS still counts as visible.
    """
    family = record['family']
    if family == 'shipment':
        value = int(expected['approved_units'])
        total = int(expected['total_credits'])
        if not value or total % value:
            raise ValueError(f'Inconsistent shipment truth: {record["case_id"]}')
        multiplier = total // value
        names = ('ApprovedUnits', 'CreditRate')
    elif family == 'laboratory':
        value = int(expected['approved_score'])
        total = int(expected['weighted_score'])
        if not value or total % value:
            raise ValueError(f'Inconsistent laboratory truth: {record["case_id"]}')
        multiplier = total // value
        names = ('ApprovedScore', 'Coefficient')
    else:
        raise ValueError(f'Unrecognized family: {family}')
    visible_value = bool(re.search(r'\b' + names[0] + r'\s*=\s*' + str(value) + r'\b', text))
    visible_multiplier = bool(re.search(r'\b' + names[1] + r'\s*=\s*' + str(multiplier) + r'\b', text))
    return {'current_operand_visible': visible_value,
            'multiplier_operand_visible': visible_multiplier,
            'both_operands_visible': visible_value and visible_multiplier}


def completion_reason(entry):
    if entry.get('error'):
        return 'request_error'
    if entry.get('finish_reason') == 'length':
        return 'length'
    if not entry.get('completed'):
        return 'uncompleted_other'
    if entry.get('correct'):
        return 'completed_correct'
    return 'completed_incorrect'


def infer_provenance_direct(record, direct_fields):
    proxy = record.get('final_quote_provenance_proxy', {})
    return [bool(proxy[f]) for f in direct_fields]


def validate_records(records, root):
    errors = []
    counts = Counter((r['mode'], r['requested_compactions']) for r in records)
    print(f'Loaded {len(records)} rows across {len(counts)} mode/depth groups')
    case_ids = {(r['case_id'], r['repeat']) for r in records}
    baselines = {(r['case_id'], r['repeat']) for r in records
                 if r['mode'] == 'off' and r['requested_compactions'] == 0 and r['protocol_valid']}
    for case in sorted(case_ids - baselines):
        errors.append(f'Missing valid uncompacted control: {case}')
    for r in records:
        if r['protocol_valid'] and r['actual_commits'] != r['requested_compactions']:
            errors.append(f'{r["condition_id"]}: valid row with mismatched commits')
        if r['protocol_valid'] and not context_path(root, r).is_file():
            errors.append(f'{r["condition_id"]}: missing final context')
        if r['family'] not in DERIVED:
            errors.append(f'{r["condition_id"]}: unknown family')
    if errors:
        raise ValueError('Validation errors:\n  ' + '\n  '.join(errors))
    return counts


def compute(root, records):
    truth_by_case = {}
    for r in records:
        case = r['case_id']
        if case not in truth_by_case:
            path = root / 'ground_truth' / f'{case}.json'
            if not path.is_file():
                raise FileNotFoundError(f'Missing ground truth: {path}')
            truth_by_case[case] = json.loads(path.read_text(encoding='utf-8'))

    detailed = []
    probe_rows, checkpoint_rows = [], []
    for r in records:
        if not r['protocol_valid']:
            continue
        truth = truth_by_case[r['case_id']]
        direct_fields = [x for x in truth if x != DERIVED[r['family']]]
        seen = r['final_exact_value_visible']
        prov = r['final_quote_provenance_proxy']
        for f in direct_fields:
            if f not in seen or f not in prov:
                raise ValueError(f'{r["condition_id"]}: missing direct field {f}')
        context = text_from_context(context_path(root, r))
        operand = derived_inputs_visible(context, r, truth)
        probes = r.get('final_probes', [])
        tasks = r.get('final_task')
        for probe in probes:
            probe_rows.append({
                'condition_id': r['condition_id'], 'family': r['family'],
                'case_id': r['case_id'], 'repeat': r['repeat'],
                'mode': r['mode'], 'k': r['requested_compactions'],
                'field': probe.get('field'),
                'field_type': 'derived' if probe.get('field') == DERIVED[r['family']] else 'direct',
                'finish_reason': probe.get('finish_reason') or ('error' if probe.get('error') else 'missing'),
                'failure_category': completion_reason(probe),
                'completed': bool(probe.get('completed')),
                'correct_completed': bool(probe.get('completed') and probe.get('correct')),
                'latency_ms': probe.get('latency_ms'),
            })
        for c in r.get('checkpoints', []):
            stage = int(c['checkpoint'])
            for f in EARLY[r['family']]:
                checkpoint_rows.append({
                    'condition_id': r['condition_id'], 'case_id': r['case_id'],
                    'family': r['family'], 'mode': r['mode'],
                    'k': r['requested_compactions'], 'checkpoint': stage,
                    'field': f, 'visible': bool(c['exact_value_visible'][f]),
                    'provenance_proxy': bool(c['quote_provenance_proxy'][f]),
                })
        detailed.append({
            'condition_id': r['condition_id'], 'case_id': r['case_id'],
            'family': r['family'], 'repeat': r['repeat'],
            'mode': r['mode'], 'k': r['requested_compactions'],
            'actual_commits': r['actual_commits'],
            'direct_n': len(direct_fields),
            'direct_visible_n': sum(bool(seen[f]) for f in direct_fields),
            'direct_provenance_n': sum(infer_provenance_direct(r, direct_fields)),
            'current_operand_visible': operand['current_operand_visible'],
            'multiplier_operand_visible': operand['multiplier_operand_visible'],
            'both_operands_visible': operand['both_operands_visible'],
            'final_tokens_estimated': r['final_tokens_estimated'],
            'compaction_wall_ms': r.get('compaction_wall_ms'),
            'probe_n': len(probes),
            'probe_completed_n': sum(bool(p.get('completed')) for p in probes),
            'probe_correct_completed_n': sum(bool(p.get('completed') and p.get('correct')) for p in probes),
            'task_completed': bool(tasks and tasks.get('completed')),
            'task_correct': bool(tasks and tasks.get('task_correct')),
            'task_latency_ms': tasks.get('latency_ms') if tasks else None,
            'task_finish_reason': (tasks.get('finish_reason') or 'unknown') if tasks else 'not_run',
            'task_scored': tasks is not None,
        })
    return detailed, probe_rows, checkpoint_rows


def summarize(detailed, probe_rows):
    by_group = defaultdict(list)
    for x in detailed:
        by_group[(x['mode'], x['k'])].append(x)
    probes_by_group = defaultdict(list)
    for x in probe_rows:
        probes_by_group[(x['mode'], x['k'])].append(x)
    summaries = []
    for (mode, k), subset in sorted(by_group.items(), key=lambda x:(x[0][1], x[0][0])):
        probe_set = probes_by_group[(mode, k)]
        yes = sum(x['direct_visible_n'] for x in subset)
        denom = sum(x['direct_n'] for x in subset)
        prov = sum(x['direct_provenance_n'] for x in subset)
        task_subset = [x for x in subset if x['task_scored']]
        latency = [x['task_latency_ms'] for x in task_subset if isinstance(x['task_latency_ms'], (float, int))]
        compaction_wall = [x['compaction_wall_ms'] for x in subset if isinstance(x['compaction_wall_ms'], (float, int))]
        summaries.append({
            'mode': mode, 'k': k, 'conditions': len(subset),
            'direct_visible': yes, 'direct_total': denom,
            'direct_visible_rate': ratio(yes, denom),
            'direct_provenance': prov, 'direct_provenance_rate': ratio(prov, denom),
            'derived_operand_pairs_visible': sum(x['both_operands_visible'] for x in subset),
            'derived_operand_pairs_total': len(subset),
            'derived_operand_pairs_rate': ratio(sum(x['both_operands_visible'] for x in subset), len(subset)),
            'probes_total': len(probe_set),
            'probes_completed': sum(x['completed'] for x in probe_set),
            'probes_correct_completed': sum(x['correct_completed'] for x in probe_set),
            'probes_completed_rate': ratio(sum(x['completed'] for x in probe_set), len(probe_set)),
            'probes_end_to_end_success_rate': ratio(sum(x['correct_completed'] for x in probe_set), len(probe_set)),
            'probes_conditional_accuracy': ratio(sum(x['correct_completed'] for x in probe_set), sum(x['completed'] for x in probe_set)),
            'task_total': len(task_subset),
            'task_completed': sum(x['task_completed'] for x in task_subset),
            'task_correct': sum(x['task_correct'] for x in task_subset),
            'task_completed_rate': ratio(sum(x['task_completed'] for x in task_subset), len(task_subset)),
            'task_success_rate': ratio(sum(x['task_correct'] for x in task_subset), len(task_subset)),
            'avg_context_tokens': mean([x['final_tokens_estimated'] for x in subset]),
            'avg_compaction_wall_ms': mean(compaction_wall),
            'avg_final_task_request_ms': mean(latency),
        })
    return summaries


def pairs(detailed):
    baselines = {(r['case_id'], r['repeat']): r for r in detailed if r['mode'] == 'off' and r['k'] == 0}
    paired_rows = []
    for r in detailed:
        if r['k'] == 0:
            continue
        base = baselines.get((r['case_id'], r['repeat']))
        if base is None:
            continue
        paired_rows.append({
            'case_id': r['case_id'], 'family': r['family'], 'repeat': r['repeat'],
            'mode': r['mode'], 'k': r['k'],
            'direct_retention_delta': round(r['direct_visible_n']/r['direct_n'] - base['direct_visible_n']/base['direct_n'], 6),
            'provenance_delta': round(r['direct_provenance_n']/r['direct_n'] - base['direct_provenance_n']/base['direct_n'], 6),
            'derived_operands_delta': int(r['both_operands_visible']) - int(base['both_operands_visible']),
            'task_success_delta': int(r['task_correct']) - int(base['task_correct']),
            'context_token_savings_fraction': round(1-r['final_tokens_estimated']/base['final_tokens_estimated'], 6),
            'baseline_tokens': base['final_tokens_estimated'],
            'compacted_tokens': r['final_tokens_estimated'],
        })
    by_group = defaultdict(list)
    for r in paired_rows:
        by_group[(r['mode'], r['k'])].append(r)
    paired_summary = []
    for (mode,k), subset in sorted(by_group.items(),key=lambda kv:(kv[0][1],kv[0][0])):
        paired_summary.append({
            'mode': mode, 'k': k, 'n_paired_histories': len(subset),
            'mean_direct_retention_delta': mean([x['direct_retention_delta'] for x in subset]),
            'mean_provenance_delta': mean([x['provenance_delta'] for x in subset]),
            'mean_derived_operand_pair_delta': mean([x['derived_operands_delta'] for x in subset]),
            'mean_task_success_delta': mean([x['task_success_delta'] for x in subset]),
            'mean_token_savings_fraction': mean([x['context_token_savings_fraction'] for x in subset]),
        })
    return paired_rows, paired_summary


def plot_figures(output, summaries):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    groups = {(x['mode'],x['k']): x for x in summaries}
    off = groups.get(('off',0))
    if not off:
        return False
    k_values = list(range(5))
    for metric, filename, ylabel in (
        ('direct_visible_rate', 'direct_fact_retention.png', 'Direct fact visibility'),
        ('task_success_rate', 'final_task_success.png', 'Final-task success'),
        ('avg_context_tokens', 'context_tokens.png', 'Estimated active context tokens'),
        ('probes_completed_rate', 'probe_completion.png', 'Probe completion rate'),
    ):
        fig,ax=plt.subplots(figsize=(7,4.2))
        for mode in ('sync','async'):
            points = [off] + [groups.get((mode,k)) for k in range(1,5)]
            vals=[p.get(metric) if p is not None else math.nan for p in points]
            ax.plot(k_values, vals, marker='o', label=mode)
        ax.set_xticks(k_values)
        ax.set_xlabel('Requested compactions')
        ax.set_ylabel(ylabel)
        if metric.endswith('_rate'):
            ax.set_ylim(0,1.05)
        ax.grid(True, alpha=.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output/'figures'/filename, dpi=170)
        plt.close(fig)
    return True


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results_dir', type=Path)
    parser.add_argument('--output', type=Path, default=None, help='New directory; refuses to overwrite')
    args=parser.parse_args(argv)
    root=args.results_dir.resolve()
    input_path=root/'primary_results.jsonl'
    if not input_path.is_file():
        parser.error(f'Missing primary JSONL: {input_path}')
    records=load_records(input_path)
    validate_records(records,root)
    detailed, probe_rows, checkpoint_rows=compute(root, records)
    summary=summarize(detailed,probe_rows)
    paired_rows,paired_summary=pairs(detailed)
    output=(args.output or root/'final_analysis').resolve()
    if output.exists():
        parser.error(f'Refusing to overwrite existing output: {output}')
    output.mkdir(parents=True,exist_ok=False)
    (output/'figures').mkdir()
    save_csv(output/'corrected_metrics.csv', summary)
    save_csv(output/'per_condition_corrected.csv',detailed)
    save_csv(output/'paired_comparisons.csv',paired_summary)
    save_csv(output/'paired_per_history.csv',paired_rows)
    save_csv(output/'probe_failure_breakdown.csv', (
        {'mode':m,'k':k,'field_type':ft,'failure_category':cat,'count':count}
        for (m,k,ft,cat),count in sorted(Counter((x['mode'],x['k'],x['field_type'],x['failure_category']) for x in probe_rows).items(),key=lambda x:(x[0][1],x[0][0],x[0][2],x[0][3]))
    ),['mode','k','field_type','failure_category','count'])
    save_csv(output/'probe_details.csv',probe_rows)
    save_csv(output/'checkpoint_retention.csv',checkpoint_rows)
    save_csv(output/'token_latency_summary.csv', ({k:r[k] for k in ('mode','k','conditions','avg_context_tokens','avg_compaction_wall_ms','avg_final_task_request_ms')} for r in summary),
             ['mode','k','conditions','avg_context_tokens','avg_compaction_wall_ms','avg_final_task_request_ms'])
    plotted=plot_figures(output,summary)
    digest=hashlib.sha256(input_path.read_bytes()).hexdigest()
    manifest={'source':str(input_path),'source_sha256':digest,'source_rows':len(records),
              'valid_rows':len(detailed),'plot_generated':plotted,
              'definitions':{
                  'direct_fact_visibility':'Exact ground-truth substring visibility for four source-recorded answer fields per history; derived answer excluded',
                  'direct_provenance':'Existing quote-provenance proxy restricted to four directly recorded fields per history',
                  'derived_operand_pair':'Exact labeled CURRENT value and multiplier found somewhere in saved final active context; text proxy, not source verification',
                  'probe_completed':'Primary-runner completed flag; length-truncated responses remain incomplete, regardless of apparent reasoning',
                  'probe_correct_completed':'Primary-runner completed AND correct; conditional accuracy defined only among completed responses',
                  'task_success':'Primary-runner task_correct; incomplete JSON responses remain failures',
                  'latency':'Compaction wall time from pilot runner and final-task request latency separately, not end-to-end run time',
                  'pairs':'Every compacted condition compared with its matched off baseline, same case_id and repeat',
              },
              'limitations':['6 related template variants; not independent tasks','Compaction depth confounded with checkpoint timing',
                             'Simple exact-string presence and quote-provenance proxies are not semantic validation',
                             'Presence of derived inputs is not proof of successful arithmetic or verified source',
                             'Inference latency measured on a shared GPU; descriptive only',
                             'Conditional accuracy among completed probes can be undefined or selection-biased']}
    (output/'analysis_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    readme=f'''# CSE 597 final offline analysis\n\nSource: `{input_path}`\nSHA-256: `{digest}`\nRows: {len(records)}; valid: {len(detailed)}.\n\n## Grouped results\n\n| Mode | k | Direct visible | Provenance proxy | Derived operand pairs | Probe completion | Task success | Avg tokens |\n|---|---:|---:|---:|---:|---:|---:|---:|\n'''
    for r in summary:
        def pct(x): return 'N/A' if x is None else f'{x*100:.1f}%'
        readme+=f"| {r['mode']} | {r['k']} | {r['direct_visible']}/{r['direct_total']} ({pct(r['direct_visible_rate'])}) | {r['direct_provenance']}/{r['direct_total']} ({pct(r['direct_provenance_rate'])}) | {r['derived_operand_pairs_visible']}/{r['derived_operand_pairs_total']} | {r['probes_completed']}/{r['probes_total']} | {r['task_correct']}/{r['task_total']} | {r['avg_context_tokens']:.1f} |\n"
    readme+='''\n## Interpretation safeguards\n\n- The original experiment is unchanged. Only a derived analysis directory is created.\n- Literal visibility excludes the one calculated answer in each history; it remains a separate derived-operand proxy.\n- `finish_reason=length` is an incomplete response, not a measured wrong factual belief.\n- Probe success (completed-and-correct) and conditional accuracy (correct among completed only) are distinct.\n- Source-recorded presence and quoted provenance are textual proxies, not semantic fact validation.\n- Sync and async matches do not by themselves imply comparable scheduling benefit or GPU latency.\n- Checkpoint counts describe scheduled commit states, not independent samples.\n'''
    (output/'SUMMARY.md').write_text(readme,encoding='utf-8')
    print(f'Input SHA256: {digest}')
    print(f'Analyzed {len(records)} records; {len(detailed)} protocol-valid')
    print(f'Output: {output}')
    print('Mode k  Direct visible Provenance  Operand pairs  Probe complete Task correct Avg tokens')
    for r in summary:
        print(f"{r['mode']:5s} {r['k']}  {r['direct_visible']:2d}/{r['direct_total']:2d}          {r['direct_provenance']:2d}/{r['direct_total']:2d}       {r['derived_operand_pairs_visible']}/{r['derived_operand_pairs_total']}          {r['probes_completed']:2d}/{r['probes_total']:2d}          {r['task_correct']}/{r['task_total']}          {r['avg_context_tokens']:.1f}")
    print('Figures:', 'saved' if plotted else 'skipped (matplotlib unavailable)')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
