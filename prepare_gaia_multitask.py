#!/usr/bin/env python3
"""Prepare a reproducible GAIA text-only subset without changing source data.

Use --count 3 for smoke test and --count 10 for a larger pilot.
The input must be a locally available GAIA standardized_data.jsonl.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('../../data/gaia-2023-validation-text-103/standardized_data.jsonl'))
    parser.add_argument('--out-dir', type=Path, default=Path('../../data/gaia-cse597-pilot-3'))
    parser.add_argument('--count', type=int, default=3)
    parser.add_argument('--seed', type=int, default=597)
    parser.add_argument('--allow-attachments', action='store_true', help='Only enable after verifying original file paths resolve from subset directory')
    args = parser.parse_args()
    if args.count < 1:
        parser.error('--count must be positive')
    source = args.source.expanduser().resolve()
    if not source.is_file():
        parser.error(f'Source file not found: {source}')
    rows = []
    for number, line in enumerate(source.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        obj = json.loads(line)
        for field in ('task_id', 'task_question', 'ground_truth'):
            if field not in obj:
                raise ValueError(f'Line {number} lacks {field}')
        if not args.allow_attachments and any(obj.get(k) for k in ('file_name', 'file_path', 'file')):
            continue
        rows.append(obj)
    ids = [str(row['task_id']) for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Source contains duplicate task IDs; resolve before sampling')
    if len(rows) < args.count:
        raise ValueError(f'Only {len(rows)} eligible tasks; requested {args.count}')
    # Sample without replacement. Preserve sampled order in the output and manifest.
    selected = random.Random(args.seed).sample(rows, args.count)
    output = args.out_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    target = output / 'standardized_data.jsonl'
    target.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in selected), encoding='utf-8')
    manifest = {
        'source': str(source),
        'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'subset_sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
        'seed': args.seed,
        'requested_count': args.count,
        'eligible_count': len(rows),
        'allow_attachments': args.allow_attachments,
        'ordered_task_ids': [str(row['task_id']) for row in selected],
        'note': 'The original dataset is unchanged. Use this identical subset for baseline and compaction runs.'
    }
    (output / 'selection_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print('Source:', source)
    print('Eligible distinct tasks:', len(rows))
    print('Subset:', target)
    print('Manifest:', output / 'selection_manifest.json')
    print('Selected task IDs (order preserved):')
    for index, row in enumerate(selected, 1):
        print(f'  {index:2d}. {row["task_id"]}  | {str(row["task_question"]).replace(chr(10), " ")[:95]}')
    print('\nHydra argument:')
    print(f'  benchmark.data.data_dir={output}')

if __name__ == '__main__':
    main()
