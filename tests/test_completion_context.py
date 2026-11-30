"""Completion feedback remains usable when the main conversation is compacted."""

from copy import deepcopy
import json

from cs329z_hw1 import adapters
from cs329z_hw1.tokens import count_message_tokens
from cs329z_hw1.types import AgentConfig, ToolSpec


def test_compaction_keeps_rejected_candidate_with_its_review(scripted):
    aux_calls = []
    reviews = []

    def aux(messages):
        aux_calls.append(deepcopy(messages))
        assert count_message_tokens(messages) <= 1000
        if messages[0]["content"].startswith("Review whether"):
            reviews.append(messages)
            return json.dumps({
                "decision": "continue" if len(reviews) == 1 else "accept",
                "reason": "Look up the record." if len(reviews) == 1 else "The result answers the request.",
            })
        return "Earlier conversation concerned an unrelated request."

    executed = []
    tool = ToolSpec("lookup", "Read a record.", {"type": "object"},
                    lambda: executed.append(True) or "Record value: 42", read_only=True)
    lm = scripted([
        "I will look up the record.",
        {"tool_call": {"name": "lookup", "args": {}}},
        "The record value is 42.",
    ])
    session = adapters.run_agent_session(lm, [tool], AgentConfig(
        completion_check=True, aux_lm=aux, context_budget=1000,
    ))
    session.system_prompt = {"role": "system", "content": "Assist the user. " + "s" * 2400}
    session._append_message("user", "Old context. " * 90, "user_request")
    session._append_message("assistant", "Old answer.", "assistant")

    result = session.send("What is the record value?")

    assert result.status == "done" and executed == [True]
    assert len(reviews) == 2 and len(aux_calls) > len(reviews)
    feedback = next(e["content"] for e in result.transcript if e["type"] == "completion_feedback")
    contents = [m["content"] for m in lm.calls[1]]
    position = contents.index("I will look up the record.")
    assert contents[position + 1] == feedback
    assert all(count_message_tokens(messages) <= 1000 for messages in lm.calls)
    evidence = json.loads(reviews[-1][-1]["content"])
    assert any("status=ok" in message["source"] and "42" in message["content"]
               for message in evidence["conversation"])
