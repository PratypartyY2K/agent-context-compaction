#!/usr/bin/env python3
"""Small identical-input, identical-compute scheduler benchmark for ONE GPU.

Runs the SAME main-model and SLM requests serially versus concurrently over
local OpenAI-compatible HTTP endpoints. This is not MiroFlow end-to-end replay:
no agent tools, no context merge, and no claim of simultaneous CUDA kernels.
"""
import argparse
import asyncio
import csv
import json
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path


def fixture(count):
    # Deliberately synthetic, no GAIA reference answers or task-specific tuning.
    facts = [f"Observation {i:03}: station=Haven-{i%11}, code=PX{i:04}, count={100+i*7}, date=2024-03-{i%28+1:02}." for i in range(count)]
    return '\n'.join(facts)


def post_chat(base_url, model, content, instructions, max_tokens, timeout):
    payload = {'model': model, 'messages': [
        {'role': 'system', 'content': instructions},
        {'role': 'user', 'content': content}], 'max_tokens': max_tokens,
        'stream': False}
    request = urllib.request.Request(base_url.rstrip('/') + '/chat/completions',
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json', 'Authorization': 'Bearer local'},
        method='POST')
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.load(response)
    except urllib.error.HTTPError as exc:
        body = exc.read(1000).decode('utf-8', errors='replace')
        raise RuntimeError(f'{model}: HTTP {exc.code}: {body}') from exc
    end = time.perf_counter()
    usage = data.get('usage', {}) or {}
    return {'start': start, 'end': end,
            'latency_ms': (end-start)*1000,
            'prompt_tokens': usage.get('prompt_tokens'),
            'completion_tokens': usage.get('completion_tokens'),
            'finish_reason': ((data.get('choices') or [{}])[0]).get('finish_reason'),
            'text': ((data.get('choices') or [{}])[0].get('message') or {}).get('content') or ''}


async def scenario(mode, args, slm_content, main_content):
    async def slm():
        return await asyncio.to_thread(post_chat, args.slm_url, args.slm_model,
            slm_content, 'Summarize the observations factually and concisely, preserving identifying numbers. Do not invent facts.',
            args.slm_output, args.timeout)

    async def main():
        return await asyncio.to_thread(post_chat, args.main_url, args.main_model,
            main_content, 'You are an analyst. Provide a very brief factual summary; do not call external tools.',
            args.main_output, args.timeout)

    wall_start = time.perf_counter()
    if mode == 'sync':
        slm_result = await slm()
        main_result = await main()
    else:
        # Both begin as concurrent CPU-side requests. The servers may serialize
        # GPU execution internally; this measures observed request overlap only.
        slm_task = asyncio.create_task(slm())
        main_task = asyncio.create_task(main())
        try:
            main_result = await main_task
            slm_result = await slm_task
        finally:
            if not main_task.done():
                main_task.cancel()
            if not slm_task.done():
                slm_task.cancel()
    wall_end = time.perf_counter()
    overlap_ms = max(0.0, min(slm_result['end'], main_result['end']) -
                     max(slm_result['start'], main_result['start'])) * 1000
    wait_ms = max(0.0, slm_result['end']-main_result['end'])*1000
    return {'mode': mode, 'wall_ms': round((wall_end-wall_start)*1000, 2),
            'main_latency_ms': round(main_result['latency_ms'], 2),
            'slm_latency_ms': round(slm_result['latency_ms'], 2),
            'main_to_slm_checkpoint_wait_ms': round(wait_ms, 2),
            'agent_compaction_block_ms': round(slm_result['latency_ms'] if mode == 'sync' else wait_ms, 2),
            'http_request_overlap_ms': round(overlap_ms, 2),
            'main_prompt_tokens': main_result['prompt_tokens'],
            'slm_prompt_tokens': slm_result['prompt_tokens'],
            'main_completion_tokens': main_result['completion_tokens'],
            'slm_completion_tokens': slm_result['completion_tokens'],
            'main_finish_reason': main_result['finish_reason'],
            'slm_finish_reason': slm_result['finish_reason']}


async def run(args):
    body = fixture(args.fact_rows)
    slm_content = args.slm_text.read_text() if args.slm_text else body
    main_content = args.main_text.read_text() if args.main_text else body
    print('Inputs:', len(slm_content), 'SLM chars;', len(main_content), 'main chars')
    print('This is a FIXED-COMPUTE timing microbenchmark, not a faithful agent replay.')
    rows = []
    for i in range(args.warmup):
        print(f'Warmup {i+1}/{args.warmup}: serial requests')
        await scenario('sync', args, slm_content, main_content)
    for trial in range(1, args.trials+1):
        order = ('sync', 'async') if trial % 2 else ('async', 'sync')
        for mode in order:
            print(f'Trial {trial}/{args.trials}: {mode}', flush=True)
            row = await scenario(mode, args, slm_content, main_content)
            row['trial'] = trial
            rows.append(row)
            print('  wall_ms=', row['wall_ms'],
                  ' checkpoint_wait_ms=', row['main_to_slm_checkpoint_wait_ms'],
                  ' http_overlap_ms=', row['http_request_overlap_ms'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('\n=== SUMMARY (paired trials, identical prompts) ===')
    for mode in ['sync', 'async']:
        subset = [r for r in rows if r['mode'] == mode]
        for key in ('wall_ms','main_latency_ms','slm_latency_ms',
                    'agent_compaction_block_ms','main_to_slm_checkpoint_wait_ms','http_request_overlap_ms'):
            print(f'{mode:5} {key:34} mean={statistics.mean(r[key] for r in subset):9.2f} ms')
    print(f'\nCSV: {args.output}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--main-url', default='http://127.0.0.1:61002/v1')
    p.add_argument('--slm-url', default='http://127.0.0.1:61003/v1')
    p.add_argument('--main-model', default='mirothinker-8b')
    p.add_argument('--slm-model', default='local-slm-1.5b')
    p.add_argument('--main-text', type=Path, help='Optional fixed prompt fixture file')
    p.add_argument('--slm-text', type=Path, help='Optional fixed SLM fixture file')
    p.add_argument('--fact-rows', type=int, default=100)
    p.add_argument('--main-output', type=int, default=128)
    p.add_argument('--slm-output', type=int, default=192)
    p.add_argument('--warmup', type=int, default=1)
    p.add_argument('--trials', type=int, default=3)
    p.add_argument('--timeout', type=float, default=180)
    p.add_argument('--output', type=Path, default=Path('overlap_trials.csv'))
    args = p.parse_args()
    if args.trials < 1 or args.fact_rows < 1 or args.main_output < 1 or args.slm_output < 1:
        p.error('trials, fact_rows, and output-token budgets must be positive')
    asyncio.run(run(args))


if __name__ == '__main__':
    main()
