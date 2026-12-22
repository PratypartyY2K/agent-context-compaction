#!/usr/bin/env python3
"""Optional synthetic standalone SLM factual-retention probe (NOT production compactor).

Runs a deterministic, balanced set of fake tool histories through local SLM,
then checks whether exact critical values survived into its short summary.
It measures strict text retention only, not GAIA correctness or actual merge.
"""
import argparse
import json
import random
from pathlib import Path

from bench_overlap import post_chat


def make_cases(n, seed=597):
    randomizer = random.Random(seed)
    cases = []
    for i in range(n):
        code = f'CASE-{randomizer.randrange(100000, 999999)}'
        date = f'2025-{randomizer.randrange(1, 13):02d}-{randomizer.randrange(1, 28):02d}'
        count = f'{randomizer.randrange(101, 999)}'
        gate = f'GATE-{randomizer.randrange(21, 88)}'
        sample = f'SMP-{randomizer.randrange(1000, 9999)}'
        facts = [code, date, count, gate, sample]
        history = (f'User: For sample {sample}, record the lab intake facts.\n'
                   f'Tool response (lab ledger): Sample={sample}; ShipmentID={code}; '
                   f'IntakeDate={date}; UnitsReceived={count}; StorageGate={gate}.\n'
                   'Assistant: We must preserve the exact identifiers, intake date, quantity, and gate.\n'
                   'Tool response (unrelated): General facility open weekdays; inspection logs archived.\n')
        cases.append({'case': i+1, 'history': history, 'expected': facts})
    return cases


def run(args):
    cases = make_cases(args.cases, args.seed)
    results = []
    for case in cases:
        print(f"Case {case['case']}/{len(cases)}", flush=True)
        response = post_chat(args.slm_url, args.slm_model, case['history'],
            'You are an agent history summarizer. Produce a short factual state summary. Preserve all exact task-relevant IDs, dates, quantities, and locations from the observations. Do not invent or modify evidence.',
            args.max_tokens, args.timeout)
        text = str(response['text'])
        hits = {v: v in text for v in case['expected']}
        results.append({'case': case['case'], 'expected': case['expected'],
                        'preserved': hits, 'all_preserved': all(hits.values()),
                        'finish_reason': response['finish_reason'],
                        'latency_ms': round(response['latency_ms'], 2),
                        'summary': text})
    preserved = sum(sum(r['preserved'].values()) for r in results)
    total = sum(len(r['expected']) for r in results)
    all_cases = sum(r['all_preserved'] for r in results)
    report = {'description': 'Synthetic SLM-only exact-string retention proxy; NOT production compactor',
              'cases': len(results), 'facts': total, 'facts_preserved': preserved,
              'fact_retention_rate': preserved/total if total else None,
              'complete_cases': all_cases, 'results': results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'Exact fact retention: {preserved}/{total} = {preserved/total:.1%}')
    print(f'Complete cases: {all_cases}/{len(results)}')
    print(f'JSON: {args.output}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--slm-url', default='http://127.0.0.1:61003/v1')
    p.add_argument('--slm-model', default='local-slm-1.5b')
    p.add_argument('--cases', type=int, default=20)
    p.add_argument('--seed', type=int, default=597)
    p.add_argument('--max-tokens', type=int, default=256)
    p.add_argument('--timeout', type=float, default=180)
    p.add_argument('--output', type=Path, default=Path('fact_retention.json'))
    args = p.parse_args()
    if args.cases < 1 or args.max_tokens < 1:
        p.error('cases and max-tokens must be positive')
    run(args)


if __name__ == '__main__':
    main()
