"""Install asynchronous snapshot compaction into MiroFlow main-agent orchestrator.
Run from miroflow-agent root: python /path/to/async_slm_bundle/install.py
"""
from pathlib import Path
import shutil

root = Path.cwd()
orch = root / 'src/core/orchestrator.py'
assert orch.exists(), f'Run from miroflow-agent root: missing {orch}'
source = orch.read_text()
assert 'MIRO_ASYNC_SLM_PATCH_V1' not in source, 'Patch already installed'

def replace_once(old, new):
    global source
    count = source.count(old)
    assert count == 1, f'Expected anchor exactly once, found {count}: {old[:100]!r}'
    source = source.replace(old, new, 1)


def replace_last(old, new):
    global source
    count = source.count(old)
    assert count >= 1, f'Anchor not found: {old[:100]!r}'
    prefix, separator, suffix = source.rpartition(old)
    assert separator
    source = prefix + new + suffix

replace_once('from .tool_executor import ToolExecutor\n',
    'from .tool_executor import ToolExecutor\n'
    'from .context_compactor import AsyncSLMCompactor, ContextRecorder, enabled as async_slm_enabled\n')

replace_last('        while turn_count < max_turns and total_attempts < max_attempts:\n',
'''        # MIRO_ASYNC_SLM_PATCH_V1: per-task asynchronous snapshot compaction.
        _async_rec = (ContextRecorder(self.llm_client.task_id, self.llm_client, system_prompt)
                      if async_slm_enabled() else None)
        _async_compactor = AsyncSLMCompactor(_async_rec) if _async_rec else None
        _async_context_version = 0

        while turn_count < max_turns and total_attempts < max_attempts:
''')
replace_once('            # LLM call\n            (\n',
'''            # Snapshot the actual request context BEFORE inference.
            _async_turn_start = time.perf_counter()
            if _async_rec:
                _async_rec.record(turn_count, 'before', message_history,
                    extra={'context_version': _async_context_version,
                           'slm_pending': _async_compactor.pending is not None})

            # LLM call
            (
''')

old = '''            # Check context length
            temp_summary_prompt = generate_agent_summarize_prompt(
                task_description,
                agent_type="main",
            )

            pass_length_check, message_history = self.llm_client.ensure_summary_context(
                message_history, temp_summary_prompt
            )

            if not pass_length_check:
                turn_count = max_turns
                self.task_log.log_step(
                    "warning",
                    f"Main Agent | Turn: {turn_count} | Context Limit Reached",
                    "Context limit reached, triggering summary",
                )
                break
'''
new = '''            # Asynchronous compaction: launch AFTER a completed turn, allow exactly
            # one more full-context main-model turn, then merge the later delta.
            if _async_compactor is not None:
                _async_context_version += 1
                _async_rec.record(turn_count, 'after_tools', message_history,
                    timing={'turn_wall_ms': round((time.perf_counter()-_async_turn_start)*1000, 2),
                            'tool_ms': sum(x.get('duration_ms', 0) for x in tool_calls_data)},
                    extra={'context_version': _async_context_version,
                           'main_model_response': assistant_response_text,
                           'tool_calls': tool_calls_data,
                           'generated_classification': _async_rec.classify([
                               {'role': 'assistant', 'content': assistant_response_text}])})
                if _async_compactor.pending is not None:
                    message_history, _async_commit = await _async_compactor.commit_after_extra_turn(
                        message_history, turn_count, _async_context_version)
                    if _async_commit:
                        _async_context_version += 1
                        self.task_log.main_agent_message_history = {
                            'system_prompt': system_prompt,
                            'message_history': message_history,
                        }
                        self.task_log.save()
                        _async_rec.record(turn_count, 'after_merge', message_history,
                            timing={'merge_wait_ms': _async_commit['merge_wait_ms'],
                                    'slm_latency_ms': _async_commit['slm_latency_ms']},
                            extra={'context_version': _async_context_version,
                                   'compaction_event': _async_commit})
                if _async_compactor.pending is None:
                    _async_compactor.launch(message_history, turn_count, _async_context_version)
                # We still enforce a hard budget, but don't call the destructive
                # ensure_summary_context() function on the running SLM path.
                if (_async_compactor.count(message_history)
                        + _async_compactor.output_reserve
                        > _async_compactor.hard_limit):
                    self.task_log.log_step('warning',
                        f'Main Agent | Turn: {turn_count} | Hard Context Limit',
                        'No safe room for another full-context inference; ending main loop.')
                    break
            else:
                # Original MiroFlow behavior is unchanged when disabled.
                temp_summary_prompt = generate_agent_summarize_prompt(
                    task_description,
                    agent_type="main",
                )

                pass_length_check, message_history = self.llm_client.ensure_summary_context(
                    message_history, temp_summary_prompt
                )

                if not pass_length_check:
                    turn_count = max_turns
                    self.task_log.log_step(
                        "warning",
                        f"Main Agent | Turn: {turn_count} | Context Limit Reached",
                        "Context limit reached, triggering summary",
                    )
                    break
'''
replace_once(old, new)
replace_once('        await self.stream.end_llm("main")\n        await self.stream.end_agent("main", self.current_agent_id)\n\n        # Determine if max turns was reached',
'''        if _async_compactor is not None:
            await _async_compactor.shutdown()

        await self.stream.end_llm("main")
        await self.stream.end_agent("main", self.current_agent_id)

        # Determine if max turns was reached''')

backup = orch.with_suffix('.py.before_async_slm')
assert not backup.exists(), f'Backup exists: {backup}; refusing to overwrite'
# Validate before touching the live orchestrator.
compile(source, str(orch), 'exec')
compactor_text = Path(__file__).with_name('context_compactor.py').read_text()
compile(compactor_text, 'context_compactor.py', 'exec')
shutil.copy2(orch, backup)
(root / 'src/core/context_compactor.py').write_text(compactor_text)
orch.write_text(source)
print('Installed async compaction. Backup:', backup)
print('Modules compile. Actual execution must be tested on your machine.')
