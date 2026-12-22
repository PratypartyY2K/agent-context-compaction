#!/usr/bin/env python3
"""Analyze completed CSE597 15-history robustness study without any GPU calls."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ARMS = ('off', 'legacy_sync', 'revised_sync', 'revised_async')


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def compute(root):
    manifest = json.loads((root/'manifest.json').read_text())
    conf = manifest['configuration']
    cases = conf['cases']
    requested_arms = conf['arms']
    rows = []
    for line in (root/'robustness_results.jsonl').read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    lookup = {}
    for r in rows:
        key = r['arm'], r['case_id']
        if key in lookup:
            raise RuntimeError(f'Duplicate condition {key}')
        if r['history_sha256'] != cases.get(r['case_id']):
            raise RuntimeError(f'History mismatch for {key}')
        lookup[key] = r
    expected = {(arm, case) for arm in requested_arms for case in cases}
    missing = sorted(expected - set(lookup))
    extra = sorted(set(lookup) - expected)
    if extra:
        raise RuntimeError(f'Unexpected conditions: {extra}')
    if missing:
        raise RuntimeError(f'Incomplete evaluation, {len(missing)} missing conditions: {missing[:8]}')

    def aggregate(group):
        total = len(group)
        valid = [r for r in group if r['protocol_valid'] and r['actual_commits'] == r['requested_compactions']]
        return {
            'n': total,
            'protocol_valid': len(valid),
            'completed': sum(bool(r['completed']) for r in valid),
            'fully_correct': sum(bool(r['task_correct']) for r in valid),
            'length_truncated': sum(r['finish_reason'] == 'length' for r in valid),
            'source_backed_six_of_six': sum(bool(r['all_six_source_backed']) for r in valid),
            'source_backed_literals': sum(sum(bool(x) for x in (r['source_checks'] or {}).values()) for r in valid),
            'required_literal_slots': sum(len(r['source_checks'] or {}) for r in valid),
            'mean_context_tokens': round(sum(r['estimated_context_tokens'] for r in valid)/len(valid), 2) if valid else None,
        }
    totals = {arm: aggregate([r for r in rows if r['arm'] == arm]) for arm in requested_arms}
    families = sorted({r['family'] for r in rows})
    by_family = {fam: {arm: aggregate([r for r in rows if r['arm'] == arm and r['family'] == fam])
                       for arm in requested_arms} for fam in families}
    out = root/'analysis'
    out.mkdir(exist_ok=True)
    summary = {'configuration': conf, 'totals': totals, 'by_family': by_family,
               'interpretation': [
                   '15 histories use three synthetic workload families; each family has five distinct narrative scenarios.',
                   'Factual coverage measures six predeclared task-critical source literals per history, not all historical information.',
                   'Original-policy arm is loaded from archived source, whose hashes are recorded; not automatically byte-identical to the frozen run.',
                   'Source-backed means attributed to original tool text, not that the source is independently true.',
                   'Single deterministic inference per condition; results are not population-level certainty or agent live-tool performance.',
               ]}
    (out/'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    csv_rows = [{
        'arm': r['arm'], 'case': r['case_id'], 'family': r['family'],
        'valid': r['protocol_valid'], 'commits': r['actual_commits'],
        'completed': r['completed'], 'correct': r['task_correct'],
        'finish': r['finish_reason'], 'source_backed': sum((r['source_checks'] or {}).values()),
        'all_six_source_backed': r['all_six_source_backed'], 'context_tokens_estimated': r['estimated_context_tokens']
    } for r in sorted(rows, key=lambda x: (x['arm'], x['case_id']))]
    write_csv(out/'conditions.csv', csv_rows)

    md = ['# CSE 597 robustness evaluation: 15 histories across three new workloads', '',
          'This is a **new follow-up study**, not part of the frozen six-history primary evaluation.', '',
          '## Overall results', '',
          '| Policy | Valid commits | Completed | Correct | Source-backed 6/6 histories | Distinct source literals | Mean context tokens |',
          '|---|---:|---:|---:|---:|---:|---:|']
    for arm in requested_arms:
        r = totals[arm]
        md.append(f'| {arm} | {r["protocol_valid"]}/{r["n"]} | {r["completed"]}/{r["n"]} | '
                  f'{r["fully_correct"]}/{r["n"]} | {r["source_backed_six_of_six"]}/{r["n"]} | '
                  f'{r["source_backed_literals"]}/{r["required_literal_slots"]} | {r["mean_context_tokens"]} |')
    md += ['', '## By workload', '']
    for fam in families:
        md += [f'### {fam.title()}', '',
               '| Policy | Valid | Correct | Fully cited | Mean tokens |',
               '|---|---:|---:|---:|---:|']
        for arm in requested_arms:
            r = by_family[fam][arm]
            md.append(f'| {arm} | {r["protocol_valid"]}/{r["n"]} | {r["fully_correct"]}/{r["n"]} | '
                      f'{r["source_backed_six_of_six"]}/{r["n"]} | {r["mean_context_tokens"]} |')
        md.append('')
    md += ['## Method and qualification', '',
           '- Same five observation blocks and ground truth per history across policy arms.',
           '- Four scheduled compactions at C1, C2, C3, C4 for all compacted arms; noncommitting conditions count as invalid.',
           '- Final answer scoring requires `finish_reason` not `length`, valid JSON, and all five fields correct.',
           '- Six source-backed checks per history include identifiers, original and current amended values, calculation operand, and final marker.',
           '- Arithmetic varies by family: multiplication, addition, and subtraction.',
           '- All output contexts are checked against the *original* source lines, never accepted merely because the SLM says they are verified.',
           '- The archived original-policy implementation and revised implementation have separate source provenance.',
           '- These are synthetic tasks with templated structure. Do not call them independent real-world tool-using agent trajectories.',
           '- `scheduling_v03` has an unchanged approved day (original and revised values coincide); six nominal literals collapse to five distinct dictionary keys, so distinct-literal denominators use actual recorded checks. The original data are unchanged.',
           '- `off` is a control, not a sixth compaction baseline.',
           '', '## Reproducibility', '',
           'The output folder retains the input histories, truth, source hashes, original-policy source snapshot, individual compaction traces, and model outputs.',
           '']
    (out/'ROBUSTNESS_REPORT.md').write_text('\n'.join(md))
    print('\nRobustness summary:')
    for arm in requested_arms:
        r=totals[arm]
        print(f'  {arm:15} valid={r["protocol_valid"]}/{r["n"]} '
              f'correct={r["fully_correct"]}/{r["n"]} '
              f'source-backed={r["source_backed_six_of_six"]}/{r["n"]} '
              f'context≈{r["mean_context_tokens"]}')
    print('Report:', (out/'ROBUSTNESS_REPORT.md').resolve())


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('offline_diagnostics/robustness_15_v1'))
    a=p.parse_args()
    compute(a.root)
