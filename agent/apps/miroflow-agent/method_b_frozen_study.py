"""Offline method-B off/on paired replay; no model endpoints are contacted."""
import asyncio
import copy
import hashlib
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import run_repeated_compaction_pilot as pilot
import run_cse597_primary as primary
import run_cse597_robustness as robustness
from src.core import context_compactor as cc
from src.core import evidence_guard as guard

OUT = Path(os.environ['CSE597_B_FROZEN_OUT'])
OUT.mkdir(parents=True, exist_ok=True)
if (OUT / 'results.jsonl').exists():
    raise SystemExit('Refusing to append to an existing study: ' + str(OUT))
(OUT / 'arm_results').mkdir()
(OUT / 'nature_results').mkdir()

# Two *fixed deterministic proxies*, applied identically to each policy arm.
# They are NOT model-generated answers and must not be scored as such.
RESPONSE_STYLE = 'empty'
EMPTY = {'tool_observations': [], 'unverified_claims': [], 'remaining_work': []}


class FakeResponse:
    def __init__(self, body):
        self.body = body

    def raise_for_status(self):
        return None

    def json(self):
        return {'choices': [{'finish_reason': 'stop',
                             'message': {'content': json.dumps(self.body)}}],
                'usage': {'prompt_tokens': 0, 'completion_tokens': 0}}


class FakeHTTPClient:
    def __init__(self, *args, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return None

    async def post(self, url, json=None, **kwargs):
        response = copy.deepcopy(EMPTY)
        if RESPONSE_STYLE == 'one_quote':
            # The prompt ends with the indexed snapshot. The quote is chosen
            # solely by SOURCE ORDER, not evaluation labels or Method B output.
            serialized = json['messages'][-1]['content'].rsplit('\n\n', 1)[-1]
            snapshot = __import__('json').loads(serialized)
            first_user = True
            for item in snapshot:
                role = item.get('role')
                content = item.get('content', '')
                if role == 'user':
                    if first_user:
                        first_user = False
                        continue
                    if guard.MARKER in str(content):
                        continue
                elif role != 'tool':
                    continue
                if not isinstance(content, str):
                    continue
                if not content.strip():
                    continue
                if content.startswith('[TOOL APPENDIX'):
                    continue
                quote = content[:min(180, len(content))]
                if len(quote) >= 8:
                    response['tool_observations'] = [{
                        'source_message_index': item['source_message_index'],
                        'quote': quote,
                    }]
                    break
        return FakeResponse(response)


class CapturingCompactor(cc.AsyncSLMCompactor):
    instances = {}

    def __init__(self, recorder):
        super().__init__(recorder)
        self.instances[recorder.task_id] = self

async def run_condition(case, style, enabled):
    global RESPONSE_STYLE
    RESPONSE_STYLE = style

    arm = "method_b" if enabled else "existing_guard"
    name = f"{case['case']}__{style}__{arm}"
    directory = OUT / "arm_results" / name
    directory.mkdir(parents=True, exist_ok=False)

    recorder = cc.ContextRecorder(
        name, pilot.IdentityLLMClient(), "You are a tool-using auditor."
    )
    compactor = CapturingCompactor(recorder)
    compactor.threshold = 0
    compactor.min_saving = 100
    compactor.hard_limit = 7800
    compactor.output_reserve = 2048
    compactor.summary_max = 768

    history = []
    commits = []
    version = 0

    row = {
        "case": case["case"],
        "style": style,
        "arm": arm,
        "requested_checkpoints": [2, 4, 5],
        "commits": commits,
    }

    try:
        for index, block in enumerate(case["blocks"], start=1):
            history.extend(copy.deepcopy(block))
            version += 1

            if index not in (2, 4, 5):
                continue

            before = compactor.count(history)
            history, event = await compactor.compact_sync(
                history, turn=index, version=version
            )

            record = {
                "checkpoint": index,
                "committed": event is not None,
                "before_tokens": before,
                "after_tokens": compactor.count(history),
                "inventory": pilot.evidence_inventory(history, case),
                "validation": event.get("validation") if event else None,
                "summary": event.get("summary") if event else None,
            }
            commits.append(record)

            if event is not None:
                version += 1

            (directory / f"context_C{index}.json").write_text(
                json.dumps(history, indent=2)
            )

        row["final_inventory"] = pilot.evidence_inventory(history, case)
        row["final_tokens"] = compactor.count(history)
        row["successful_commits"] = sum(x["committed"] for x in commits)
        row["status"] = "completed"

    except Exception as exc:
        row["status"] = "error"
        row["error"] = f"{type(exc).__name__}: {exc}"

    finally:
        await compactor.shutdown()
        (directory / "result.json").write_text(
            json.dumps(row, indent=2)
        )

    return row


async def main():
    rows = []

    for case_name in ("shipment", "laboratory"):
        case = pilot.messages_for_case(case_name)

        for style in ("empty", "one_quote"):
            for enabled in (False, True):
                with patch.dict(os.environ, {
                    "MIRO_ASYNC_SLM_METHOD_B_ENABLED":
                        "1" if enabled else "0"
                }):
                    with patch.object(
                        cc.httpx, "AsyncClient", FakeHTTPClient
                    ):
                        row = await run_condition(case, style, enabled)

                rows.append(row)

                with (OUT / "results.jsonl").open("a") as f:
                    f.write(json.dumps(row) + "\n")

                print(
                    row["case"], row["style"], row["arm"],
                    row["status"],
                    row.get("successful_commits", 0),
                    flush=True
                )

    summary = {
        "study_type": "deterministic_offline_policy_replay",
        "model_generated": False,
        "conditions": len(rows),
        "rows": rows,
    }

    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2)
    )


if __name__ == "__main__":
    asyncio.run(main())
