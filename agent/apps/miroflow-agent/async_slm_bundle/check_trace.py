"""Check asynchronous compaction events and per-turn artifacts on remote host."""
import json
import os
from pathlib import Path

root = Path(os.getenv('MIRO_CONTEXT_TRACE_DIR', '../../logs/context_traces')) / 'async_slm'
for task_dir in sorted(root.glob('*')):
    path = task_dir / 'compaction_events.jsonl'
    if not path.exists():
        continue
    print('\nTask:', task_dir.name)
    events = [json.loads(line) for line in path.open() if line.strip()]
    for e in events:
        print(e.get('event'), 'turn=', e.get('turn', e.get('after_turn')),
              'snapshot_tokens=', e.get('snapshot_tokens'),
              'before=', e.get('before_tokens'), 'after=', e.get('after_tokens'),
              'merge_wait_ms=', e.get('merge_wait_ms'),
              'reason=', e.get('reason',e.get('error','')))
    turns = list(task_dir.glob('*_turn_*.json'))
    print('Saved per-turn context files:', len(turns))
    commits = [e for e in events if e.get('event') == 'slm_committed']
    for commit in commits:
        rid = commit['run_id']
        turn = commit['turn']
        matches = list(task_dir.glob(f'{rid}_turn_{turn:03d}_after_merge.json'))
        if matches:
            data = json.loads(matches[0].read_text())
            msgs = data['active_message_history']
            print('  Commit:', turn, 'summary in active history:',
                  any('[SLM COMPACTED CONTEXT]' in str(m.get('content','')) for m in msgs),
                  'delta_messages:', commit['delta_messages'])
