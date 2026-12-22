"""Install bounded tool results in main-agent MiroFlow path only. Reversible."""
from pathlib import Path
import py_compile
import shutil

repo = Path(__file__).resolve().parent.parent
orchestrator = repo / 'src/core/orchestrator.py'
processor = repo / 'src/core/tool_result_processor.py'
source = orchestrator.read_text()
marker = '# MIRO_TOOL_RESULT_GUARD_V1'
if marker in source:
    raise SystemExit('Already installed. No files changed.')

import_anchor = 'from .tool_executor import ToolExecutor\n'
assert source.count(import_anchor) == 1, 'Could not identify orchestrator import section'
source = source.replace(import_anchor, import_anchor + 'from .tool_result_processor import bound_tool_result\n', 1)

# Deliberately choose the main-agent block, not the identical subagent call.
anchor = '''                # Format results for LLM
                tool_result_for_llm = self.output_formatter.format_tool_result_for_user(
                    tool_result
                )
                all_tool_results_content_with_id.append((call_id, tool_result_for_llm))'''
assert source.count(anchor) == 1, f'Main-agent anchor count: {source.count(anchor)}'
replacement = '''                # Format results for LLM
                tool_result_for_llm = self.output_formatter.format_tool_result_for_user(
                    tool_result
                )
                # MIRO_TOOL_RESULT_GUARD_V1: raw MCP trace remains unchanged.
                tool_result_for_llm = bound_tool_result(
                    tool_result_for_llm,
                    task_id=getattr(self.task_log, "task_id", None),
                    turn=turn_count, tool_name=tool_name, call_id=call_id,
                )
                all_tool_results_content_with_id.append((call_id, tool_result_for_llm))'''
source = source.replace(anchor, replacement, 1)
# Validate before modifying target.
compile(source, str(orchestrator), 'exec')
compile((Path(__file__).parent / 'tool_result_processor.py').read_text(), str(processor), 'exec')
if processor.exists():
    raise SystemExit(f'{processor} exists; no files changed')
backup = orchestrator.with_suffix('.py.before_tool_result_guard')
if backup.exists():
    raise SystemExit(f'{backup} exists; no files changed')
shutil.copy2(orchestrator, backup)
shutil.copy2(Path(__file__).parent / 'tool_result_processor.py', processor)
orchestrator.write_text(source)
print('Installed tool-result guard in main-agent loop only')
print('Backup:', backup)
print('Processor:', processor)
