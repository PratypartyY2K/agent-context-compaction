#!/usr/bin/env python3
"""Read-only audit of asynchronous/synchronous compaction JSONL event streams.

Only report counts/relationships established by the available event fields.
Unknown fields are surfaced with `inspect`, rather than silently guessed.
"""
import argparse
import collections
import json
from pathlib import Path


def records(root: Path):
    for path in sorted(root.rglob('compaction_events.jsonl')):
        for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                print(f'WARNING: {path}:{number}: {exc}')
                continue
            if isinstance(event, dict):
                yield path, number, event


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='Directory containing compaction_events.jsonl files')
    parser.add_argument('--inspect', action='store_true', help='Show event names and sample field names')
    parser.add_argument('--output', type=Path, help='Optional JSON report path')
    args = parser.parse_args()
    if not args.root.is_dir():
        parser.error(f'not a directory: {args.root}')

    counts = collections.Counter()
    fields = collections.defaultdict(set)
    event_files = collections.defaultdict(set)
    examples = {}
    all_files = set()
    total = 0
    for path, line, obj in records(args.root):
        total += 1
        all_files.add(str(path))
        kind = str(obj.get('event', obj.get('event_type', obj.get('type', '(unlabeled)'))))
        counts[kind] += 1
        fields[kind].update(obj)
        event_files[kind].add(str(path))
        examples.setdefault(kind, {'file': str(path), 'line': line, 'sample': obj})
    if total == 0:
        print('No JSONL events found. Check that the provided directory is correct.')
        return 2

    print(f'Files: {len(all_files)}  Events: {total}')
    print('\nEvent type                       Count   Files')
    for kind, count in counts.most_common():
        print(f'{kind[:32]:32s} {count:6d} {len(event_files[kind]):7d}')

    # Do not label this as cancellations or failures: terminal unmatched launches
    # require a per-task identifier and an explicitly understood event schema.
    print('\nNOTE: launch/commit differences are NOT automatically canceled jobs;')
    print('      this audit does not infer causality, pairing, or overlap durations.')
    if args.inspect:
        for kind in sorted(fields):
            print(f'\n[{kind}] fields: {", ".join(sorted(fields[kind]))}')
            print('  example:', json.dumps(examples[kind]['sample'], ensure_ascii=False, default=str)[:1000])

    report = {
        'root': str(args.root), 'files': len(all_files), 'events': total,
        'counts': dict(counts),
        'fields_by_event': {k: sorted(v) for k, v in fields.items()},
        'sample_provenance': {k: {'file': v['file'], 'line': v['line']} for k, v in examples.items()},
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        print(f'\nSaved: {args.output}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
