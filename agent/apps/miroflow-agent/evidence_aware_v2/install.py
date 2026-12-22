"""Install evidence-aware summarization into the EXISTING async SLM compactor."""
from pathlib import Path
import ast
import shutil

root = Path(__file__).resolve().parents[1]
path = Path('src/core/context_compactor.py')
assert path.exists(), 'Run from miroflow-agent repository root'
source = path.read_text(encoding='utf-8')
assert 'class AsyncSLMCompactor:' in source, 'Async SLM patch not installed'
assert 'from .evidence_guard import' not in source, 'Evidence guard already installed'

backup = path.with_name('context_compactor.py.before_evidence_guard')
if backup.exists():
    raise SystemExit(f'Backup exists, refusing to overwrite: {backup}')

start = source.index('    async def _summarize(self, snapshot):\n')
end = source.index('    def launch(self, history, turn, version):\n', start)
method = '''    async def _summarize(self, snapshot):
        from .evidence_guard import build_prompt, validate_and_render
        url = os.environ.get('MIRO_ASYNC_SLM_BASE_URL', 'http://127.0.0.1:61003/v1').rstrip('/')
        model = os.environ.get('MIRO_ASYNC_SLM_MODEL', 'local-slm-1.5b')
        key = os.environ.get('MIRO_ASYNC_SLM_API_KEY', 'local')
        body = {
            'model': model,
            'messages': [
                {'role': 'system', 'content': 'You are a factual, JSON-only state-compaction component.'},
                {'role': 'user', 'content': build_prompt(snapshot)},
            ],
            'max_tokens': self.summary_max,
            'temperature': 0,
            'stream': False,
        }
        t0 = time.perf_counter()
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(url + '/chat/completions', json=body,
                                         headers={'Authorization': 'Bearer ' + key})
            response.raise_for_status()
            obj = response.json()
        raw = obj['choices'][0]['message'].get('content') or ''
        if obj['choices'][0].get('finish_reason') == 'length':
            raise ValueError('SLM structured summary truncated; refusing to commit')
        summary, validation = validate_and_render(raw, snapshot)
        return {
            'summary': summary,
            'validation': validation,
            'latency_ms': round((time.perf_counter() - t0) * 1000, 2),
            'usage': obj.get('usage'),
            'model': model,
        }

'''
source = source[:start] + method + source[end:]
old = "'delta_messages':len(delta), 'summary':result['summary'],"
new = "'delta_messages':len(delta), 'summary':result['summary'],\n                'validation':result.get('validation'),"
assert source.count(old) == 1, 'Commit event anchor differs; stop rather than partially patch'
source = source.replace(old, new, 1)
ast.parse(source, filename=str(path))

guard_src = Path(__file__).resolve().parent / 'evidence_guard.py'
assert guard_src.exists(), f'Missing bundled guard: {guard_src}'
guard_dest = path.parent / 'evidence_guard.py'
assert not guard_dest.exists(), f'Already exists: {guard_dest}'
shutil.copy2(path, backup)
shutil.copy2(guard_src, guard_dest)
path.write_text(source, encoding='utf-8')
print('Installed evidence-aware summary generation.')
print('Backup:', backup)
print('Guard:', guard_dest)
print('Compactor:', path)
