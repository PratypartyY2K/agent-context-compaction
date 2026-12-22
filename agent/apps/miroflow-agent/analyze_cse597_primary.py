#!/usr/bin/env python3
"""Summarize frozen CSE597 primary outputs. No models, no file modifications."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def rate(num, den):
    return f'{num}/{den} ({100*num/den:.1f}%)' if den else 'NA'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('results_dir', type=Path)
    p.add_argument('--csv', type=Path, default=None, help='Optional new output CSV')
    args = p.parse_args()
    f = args.results_dir / 'primary_results.jsonl'
    rows = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
    group = defaultdict(list)
    by_id = defaultdict(dict)
    for r in rows:
        group[(r['mode'], r['requested_compactions'])].append(r)
        by_id[(r['case_id'], r['repeat'])][(r['mode'], r['requested_compactions'])] = r

    print('Primary results:', f, '| rows:', len(rows))
    print('Mode   k  valid  visible  provenance  probe-correct  probe-completed  task-completed  task-correct  avg-tokens')
    report = []
    for (mode, k), items in sorted(group.items(), key=lambda x:(x[0][1], x[0][0])):
        good = [r for r in items if r['protocol_valid']]
        seen = [value for r in good for value in r.get('final_exact_value_visible', {}).values()]
        prov = [value for r in good for value in r.get('final_quote_provenance_proxy', {}).values()]
        probes = [q for r in good for q in r.get('final_probes', [])]
        tasks = [r['final_task'] for r in good if r.get('final_task') is not None]
        summary = {
            'mode': mode, 'k': k, 'valid': len(good), 'total': len(items),
            'visible_yes': sum(seen), 'visible_n': len(seen),
            'provenance_yes': sum(prov), 'provenance_n': len(prov),
            'probe_correct': sum(q['correct'] for q in probes), 'probe_total': len(probes),
            'probe_completed': sum(q['completed'] for q in probes),
            'task_completed': sum(t['completed'] for t in tasks),
            'task_correct': sum(t['task_correct'] for t in tasks), 'task_total': len(tasks),
            'avg_tokens': (sum(r['final_tokens_estimated'] for r in good) / len(good) if good else None),
        }
        report.append(summary)
        print(f'{mode:<6} {k:<2} {len(good)}/{len(items):<4} '
              f'{rate(summary["visible_yes"], len(seen)):<15} '
              f'{rate(summary["provenance_yes"], len(prov)):<15} '
              f'{rate(summary["probe_correct"], len(probes)):<15} '
              f'{rate(summary["probe_completed"], len(probes)):<15} '
              f'{rate(summary["task_completed"], len(tasks)):<15} '
              f'{rate(summary["task_correct"], len(tasks)):<15} '
              f'{summary["avg_tokens"]:.1f}' if good else f'{mode} {k} INVALID')

    print('\nPaired exact-value change against uncompacted baseline (matched case and repeat):')
    for (mode, k), items in sorted(group.items(), key=lambda x:(x[0][1], x[0][0])):
        if k == 0:
            continue
        diffs = []
        for r in items:
            baseline = by_id[(r['case_id'], r['repeat'])].get(('off', 0))
            if not baseline or not r['protocol_valid'] or not baseline['protocol_valid']:
                continue
            cur = sum(r['final_exact_value_visible'].values()) / len(r['final_exact_value_visible'])
            base = sum(baseline['final_exact_value_visible'].values()) / len(baseline['final_exact_value_visible'])
            diffs.append(cur - base)
        print(f'  {mode} k={k}: n={len(diffs)} mean_change={sum(diffs)/len(diffs):+.3f}' if diffs
              else f'  {mode} k={k}: no matched valid controls')

    print('\nCheckpoint early-fact retention transition counts:')
    for (mode, k), items in sorted(group.items(), key=lambda x:(x[0][1], x[0][0])):
        if k == 0:
            continue
        preserved = lost = 0
        for r in items:
            if not r['protocol_valid']:
                continue
            for entry in r.get('checkpoints', []):
                ids = entry['exact_value_visible']
                keyset = ('tracking_token', 'lead_auditor') if r['family'] == 'shipment' else ('instrument_reference', 'owner_code')
                preserved += sum(bool(ids[f]) for f in keyset)
                lost += sum(not ids[f] for f in keyset)
        print(f'  {mode} k={k}: retained={preserved}, absent={lost}')

    if args.csv:
        if args.csv.exists():
            p.error('Refusing to overwrite existing CSV')
        with args.csv.open('w', newline='') as outf:
            writer = csv.DictWriter(outf, fieldnames=list(report[0].keys()))
            writer.writeheader()
            writer.writerows(report)
        print('\nWrote:', args.csv)


if __name__ == '__main__':
    main()
