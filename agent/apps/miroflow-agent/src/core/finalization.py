"""Final-answer preparation controlled by MIRO_FINALIZATION_MODE.

``original`` (default, used by the frozen CSE597 runs): MiroFlow's behaviour.
The last message is removed if it is a user message, and every final-answer
retry decodes the same way as the main loop.

``robust``:
- If the last message is a tool result, it is replaced with a short notice
  instead of being removed, so the history does not end in an assistant tool
  call that never got a result. The task message and a compaction summary are
  kept, because neither is a tool result.
- Final-answer retries after the first attempt ask the server to sample, so a
  retry can differ from the greedy attempt it follows.
"""

import os
from typing import Any, Dict, List

TOOL_RESULT_PLACEHOLDER = (
    "Tool not executed: the turn or context budget was reached before this result "
    "could be added. No further tool calls are possible."
)


def finalization_mode() -> str:
    return os.getenv("MIRO_FINALIZATION_MODE", "original").strip().lower()


def is_robust() -> bool:
    return finalization_mode() == "robust"


def prepare_final_history(
    message_history: List[Dict[str, Any]], robust: bool
) -> List[Dict[str, Any]]:
    """Prepare the history before the final-answer prompt is appended.

    Modifies and returns ``message_history``.
    """
    if not message_history or message_history[-1]["role"] != "user":
        return message_history

    if not robust:
        message_history.pop(-1)
        return message_history

    follows_assistant = (
        len(message_history) > 1 and message_history[-2]["role"] == "assistant"
    )
    if follows_assistant:
        message_history[-1] = {"role": "user", "content": TOOL_RESULT_PLACEHOLDER}
    return message_history

# Used only after finish_reason=length in robust final-answer mode.
# The model already has the task and retrieved evidence in its history.
TRUNCATED_FINAL_ANSWER_PROMPT = (
    "The previous final-answer generation ran out of output tokens. "
    "Do not repeat the analysis, narrative, or tool calls. "
    "Use only the original task and evidence available in the conversation. "
    "Give the shortest evidence-supported final answer as \\boxed{answer}. "
    "If the evidence is insufficient, state that briefly rather than guessing. "
    "No tools can be called."
)

# Experimental, opt-in model-specific final-answer decoding.
# Only activate after a length-truncated *finalization* generation;
# never for the main reasoning/tool-use loop or other model providers.
def use_nonthinking_final_recovery(
    robust: bool,
    previous_was_truncated: bool,
    model_name: str,
) -> bool:
    return (
        robust
        and previous_was_truncated
        and model_name == "mirothinker-8b"
        and os.getenv("MIRO_FINAL_ANSWER_NONTHINKING", "0") == "1"
    )
