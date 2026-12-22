#!/usr/bin/env python3
"""Read-only lifecycle, latency, and validation audit for MiroFlow compaction events.

Uses a launch's (file, run_id, snapshot_version) to match commits; since failure
records lack snapshot_version, they are associated only when exactly one launch
is outstanding in that run. Unknown states remain unknown, never labeled canceled.
"""
import argparse
import collections
import csv
import json
import math
import statistics
from pathlib import Path


def as_num(value):
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def describe(values):
    values = sorted(v for v in values if v is not None and math.isfinite(v))
    if not values:
        return {'n': 0, 'mean': None, 'median': None, 'min': None, 'max': None}
    return {'n': len(values), 'mean': round(statistics.mean(values), 3),
            'median': round(statistics.median(values), 3),
            'min': round(values[0], 3), 'max': round(values[-1], 3),
            'sum': round(sum(values), 3)}


def mode_from_path(path, root, obj):
    parts = path.relative_to(root).parts
    for part in parts:
        if part.lower() in {'sync', 'async'}:
            return part.lower()
    return str(obj.get('mode', 'unknown')).lower()


def load_events(root):
    for path in sorted(root.rglob('compaction_events.jsonl')):
        for line_no, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
            if line.strip():
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    print(f'WARNING: malformed JSON: {path}:{line_no}: {exc}')
                    continue
                if isinstance(obj, dict):
                    yield path, line_no, obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--output', type=Path, default=Path('lifecycle_report.json'))
    parser.add_argument('--csv', type=Path, default=Path('matched_commits.csv'))
    args = parser.parse_args()
    root = args.root.resolve()
    if not root.is_dir():
        parser.error(f'Event directory missing: {root}')

    grouped = collections.defaultdict(list)
    for path, line_no, obj in load_events(root):
        mode = mode_from_path(path, root, obj)
        run_id = str(obj.get('run_id', '(missing)'))
        grouped[(mode, str(path), run_id)].append((line_no, obj))
    if not grouped:
        parser.error('No compaction events found')

    event_counts = collections.defaultdict(collections.Counter)
    statuses = collections.defaultdict(collections.Counter)
    records = []
    open_items = []
    failure_items = []
    warnings = []
    validations = collections.defaultdict(collections.Counter)
    skip_reasons = collections.defaultdict(collections.Counter)

    for (mode, path, run_id), events in sorted(grouped.items()):
        pending = {}  # snapshot version -> unique launch metadata
        for line, obj in events:
            kind = obj.get('event', '(unknown)')
            event_counts[mode][kind] += 1
            ver = str(obj.get('snapshot_version', '(missing)'))
            where = f'{Path(path).name}:{line} run={run_id[:8]}'
            if kind == 'slm_launch':
                if ver in pending:
                    warnings.append(f'Duplicate launch version at {where}: {ver}')
                pending[ver] = {'mode': mode, 'run_id': run_id, 'file': path,
                                'line': line, 'snapshot_version': ver,
                                'after_turn': obj.get('after_turn'),
                                'timestamp': obj.get('timestamp'),
                                'snapshot_tokens': obj.get('snapshot_tokens')}
            elif kind == 'slm_committed':
                launched = pending.pop(ver, None)
                if launched is None:
                    warnings.append(f'Committed without matching launch at {where}: version={ver}')
                latency = as_num(obj.get('slm_latency_ms'))
                blocking = as_num(obj.get('merge_wait_ms'))
                before = as_num(obj.get('before_tokens'))
                after = as_num(obj.get('after_tokens'))
                reduction = (100 * (before-after) / before) if before and after is not None else None
                overlap_proxy = (max(0.0, min(1.0, (latency-blocking)/latency))
                                 if latency is not None and latency > 0 and blocking is not None
                                 else None)
                usage = obj.get('slm_usage') or {}
                if not isinstance(usage, dict):
                    usage = {}
                validation = obj.get('validation')
                if isinstance(validation, dict):
                    for k, value in validation.items():
                        if isinstance(value, (bool, int, float, str)):
                            validations[f'{mode}:{k}'][repr(value)[:120]] += 1
                        else:
                            validations[f'{mode}:{k}'][f'<{type(value).__name__}>'] += 1
                elif validation is not None:
                    validations[f'{mode}:<non-dict>'][type(validation).__name__] += 1
                delta = obj.get('delta_messages')
                if isinstance(delta, (int, float)) and delta < 0:
                    warnings.append(f'Negative delta_messages at {where}: {delta}')
                if before is not None and after is not None and after > before:
                    warnings.append(f'Context grew on commit at {where}: {before}->{after}')
                row = {'mode': mode, 'run_id': run_id, 'file': path,
                       'snapshot_version': ver, 'matched_launch': launched is not None,
                       'launch_after_turn': launched.get('after_turn') if launched else None,
                       'commit_turn': obj.get('turn'), 'delta_messages': delta,
                       'slm_latency_ms': latency, 'merge_wait_ms': blocking,
                       'overlap_proxy': overlap_proxy,
                       'context_reduction_pct': reduction,
                       'snapshot_tokens': obj.get('snapshot_tokens'),
                       'before_tokens': before, 'after_tokens': after,
                       'slm_prompt_tokens': usage.get('prompt_tokens'),
                       'slm_completion_tokens': usage.get('completion_tokens'),
                       'slm_total_tokens': usage.get('total_tokens'),
                       'validation': json.dumps(validation, ensure_ascii=False, default=str)}
                records.append(row)
                statuses[mode]['committed'] += 1
            elif kind == 'slm_failed':
                if len(pending) == 1:
                    ver_failed, launched = pending.popitem()
                    status = 'failure_paired_unique_pending'
                else:
                    ver_failed, launched = None, None
                    status = 'failure_ambiguous' if pending else 'failure_no_pending_launch'
                    warnings.append(f'{status} at {where}; pending={list(pending)}')
                failure_items.append({'mode': mode, 'run_id': run_id, 'file': path,
                                      'line': line, 'status': status,
                                      'snapshot_version': ver_failed,
                                      'error': str(obj.get('error', ''))[:400]})
                statuses[mode]['failed'] += 1
            elif kind == 'slm_launch_skipped':
                statuses[mode]['skipped_not_launched'] += 1
                skip_reasons[mode][str(obj.get('reason', '(missing)'))] += 1
        for launched in pending.values():
            # Last observed event may be another launch or skip; leave state open.
            open_items.append(launched)
            statuses[mode]['unmatched_open'] += 1

    for mode in sorted(event_counts):
        rows = [r for r in records if r['mode'] == mode]
        print(f'\n=== {mode.upper()} ===')
        print('Raw events:', dict(event_counts[mode]))
        print('Lifecycle statuses:', dict(statuses[mode]))
        print('SLM latency (ms):', describe([r['slm_latency_ms'] for r in rows]))
        print('Merge wait (ms):', describe([r['merge_wait_ms'] for r in rows]))
        print('Context reduction (%):', describe([r['context_reduction_pct'] for r in rows]))
        print('Hidden fraction proxy:', describe([r['overlap_proxy'] for r in rows]))
        print('Skip reasons:', dict(skip_reasons[mode]))

    print('\nUnmatched launches:', len(open_items))
    for item in open_items:
        print('  ', item['mode'], Path(item['file']).parent.name,
              'run_id=', item['run_id'][:8], 'snapshot_version=', item['snapshot_version'],
              'launch_after_turn=', item['after_turn'])
    print('\nPaired/unknown failures:', len(failure_items))
    for item in failure_items:
        print('  ', item['mode'], item['status'], item['error'][:140])
    print('\nValidation scalar distributions:')
    for key, counter in sorted(validations.items()):
        print(' ', key, dict(counter))
    if warnings:
        print('\nWARNING:')
        for w in warnings:
            print(' ', w)

    report = {'root': str(root), 'event_counts': {k: dict(v) for k, v in event_counts.items()},
              'lifecycle_status': {k: dict(v) for k, v in statuses.items()},
              'open_launches': open_items, 'failures': failure_items,
              'validation_scalar_distributions': {k: dict(v) for k, v in validations.items()},
              'skip_reasons': {k: dict(v) for k, v in skip_reasons.items()},
              'warnings': warnings,
              'by_mode': {
                  mode: {'latency_ms': describe([r['slm_latency_ms'] for r in records if r['mode'] == mode]),
                         'merge_wait_ms': describe([r['merge_wait_ms'] for r in records if r['mode'] == mode]),
                         'context_reduction_pct': describe([r['context_reduction_pct'] for r in records if r['mode'] == mode]),
                         'overlap_proxy': describe([r['overlap_proxy'] for r in records if r['mode'] == mode])}
                  for mode in event_counts}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    if records:
        with args.csv.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    print(f'\nSaved: {args.output} and {args.csv}')


if __name__ == '__main__':
    main()
