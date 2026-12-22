import asyncio
import os
import tempfile
from types import SimpleNamespace
from context_compactor import AsyncSLMCompactor, ContextRecorder, MARKER

class Client:
    keep_tool_result = -1
    def _remove_tool_result_from_messages(self, messages, keep):
        return messages

async def main():
    with tempfile.TemporaryDirectory() as root:
        os.environ['MIRO_CONTEXT_TRACE_DIR'] = root
        os.environ['MIRO_ASYNC_SLM_TRIGGER_TOKENS'] = '1'
        os.environ['MIRO_ASYNC_SLM_HARD_INPUT_LIMIT'] = '100000'
        os.environ['MIRO_ASYNC_SLM_MIN_SAVING_TOKENS'] = '-1000'
        rec = ContextRecorder('test-task', Client(), 'system prompt')
        comp = AsyncSLMCompactor(rec)
        async def stub(snapshot):
            await asyncio.sleep(.01)
            return {'summary':'Previous retrieval attempts failed with HTTP 403.',
                    'latency_ms':10, 'usage':{'prompt_tokens':100,'completion_tokens':12},'model':'test-slm'}
        comp._summarize = stub
        old = [{'role':'user','content':'What is the answer?'},
               {'role':'assistant','content':'Earlier action'},
               {'role':'user','content':'Earlier tool output'}]
        assert comp.launch(old, turn=3, version=3)
        # One full-context main-model turn happens before merge.
        response = {'role':'assistant','content':'<use_mcp_tool>call</use_mcp_tool>'}
        tool = {'role':'user','content':'Tool returned 200 and file /tmp/x'}
        current = old + [response, tool]
        merged, event = await comp.commit_after_extra_turn(current, turn=4, version=4)
        assert event['event'] == 'slm_committed', event
        assert merged[0] == old[0]
        assert MARKER in merged[1]['content']
        assert merged[-2:] == [response,tool]
        assert len(merged) == 4
        assert 'Earlier action' not in str(merged)
        assert event['delta_messages'] == 2
        assert comp.pending is None
        rec.record(4,'after_merge',merged)
        # Modified snapshot must not commit.
        assert comp.launch(merged, 5, 5)
        altered = merged.copy()
        altered[0] = {'role':'user','content':'changed'}
        unchanged, discarded = await comp.commit_after_extra_turn(altered+[response,tool],6,6)
        assert discarded is None and unchanged[0]['content']=='changed'
        await comp.shutdown()
        print('PASS: immutable snapshot, one extra turn, merge once, rollback-safe discard, per-turn file')

asyncio.run(main())
