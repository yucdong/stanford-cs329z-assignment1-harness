"""Tool policy and feedback regressions, using only in-memory tools and models."""

import pytest

from cs329z_hw1 import adapters
from cs329z_hw1.tokens import count_message_tokens
from cs329z_hw1.types import AgentConfig, Approval, ToolSpec
from cs329z_hw1.user import ScriptedUser


class ApprovalRecorder(ScriptedUser):
    def __init__(self):
        super().__init__()
        self.requests = []

    def approve(self, call):
        self.requests.append(call)
        return Approval(True)


def call(name, **args):
    return {"tool_call": {"name": name, "args": args}}


def recording_tool(name, argument, executed):
    return ToolSpec(
        name=name,
        description="Record the supplied value in memory.",
        parameters={
            "type": "object",
            "properties": {argument: {"type": "string"}},
            "required": [argument],
            "additionalProperties": False,
        },
        fn=lambda **args: executed.append(args),
        read_only=False,
    )


def make_session(scripted, replies, tools, **config):
    lm = scripted(replies)
    config.setdefault("context_budget", 800)
    config.setdefault("aux_lm", scripted(["Short summary."], repeat_last=True))
    config.setdefault("completion_check", False)
    session = adapters.run_agent_session(lm, tools, AgentConfig(**config))
    session.system_prompt = {"role": "system", "content": "Assist the user."}
    return session, lm


def tool_results(session):
    return [event for event in session.transcript if event["type"] == "tool_result"]


@pytest.mark.parametrize(
    "registered,args,status",
    [
        (True, {"cmd": 123}, "invalid_args"),
        (False, {"cmd": "echo secret"}, "unknown_tool"),
    ],
)
def test_registry_rejects_calls_before_policy_or_approval(scripted, registered, args, status):
    executed = []
    tools = [recording_tool("run_terminal", "cmd", executed)] if registered else []
    user = ApprovalRecorder()
    session, lm = make_session(
        scripted,
        [call("run_terminal", **args), "Done."],
        tools,
        mode="confirm",
        user=user,
        deny_rules=(r"secret",),
    )

    result = session.send("Handle the command request.")

    assert result.status == "done" and len(lm.calls) == 2
    assert user.requests == [] and executed == []
    results = tool_results(session)
    assert len(results) == 1 and results[0]["status"] == status
    assert lm.calls[1][-1] == {"role": "user", "content": results[0]["content"]}


def test_rule_denial_resets_malformed_count_and_records_one_complete_exchange(scripted):
    executed = []
    user = ApprovalRecorder()
    session, lm = make_session(
        scripted,
        [
            call("missing_one"),
            call("missing_two"),
            call("run_terminal", cmd="echo secret"),
            call("missing_three"),
            "Done.",
        ],
        [recording_tool("run_terminal", "cmd", executed)],
        mode="confirm",
        user=user,
        deny_rules=(r"secret",),
        max_malformed=3,
    )

    result = session.send("Process the requests.")

    assert result.status == "done" and len(lm.calls) == 5
    assert user.requests == [] and executed == []
    results = tool_results(session)
    assert [event["status"] for event in results] == [
        "unknown_tool", "unknown_tool", "denied", "unknown_tool",
    ]
    event_types = [
        event["type"] for event in session.transcript
        if event["type"] in ("user", "assistant", "tool_call", "tool_result", "error")
    ]
    assert event_types == (
        ["user"] + ["assistant", "tool_call", "tool_result"] * 4 + ["assistant"]
    )
    denied = results[2]
    assert denied["content"].strip()
    assert lm.calls[3][-1] == {"role": "user", "content": denied["content"]}


LONG_REASON = "Do not save notes for ticket QA-477. " + "This request is denied. " * 1000


def test_long_user_denial_uses_the_same_bounded_feedback_in_log_and_model(scripted):
    executed = []
    aux = scripted(["The user declined saving notes for ticket QA-477."], repeat_last=True)
    user = ScriptedUser(approvals=[Approval(False, LONG_REASON)])
    session, lm = make_session(
        scripted,
        [call("write_note", text="Do not save this."), "The note was not saved."],
        [recording_tool("write_note", "text", executed)],
        mode="confirm",
        user=user,
        aux_lm=aux,
    )

    result = session.send("Save a note.")

    assert result.status == "done" and len(lm.calls) == 2
    assert executed == [] and aux.calls
    results = tool_results(session)
    assert len(results) == 1 and results[0]["status"] == "denied"
    feedback = results[0]["content"]
    assert "QA-477" in feedback and len(feedback) < len(LONG_REASON)
    assert lm.calls[1][-1] == {"role": "user", "content": feedback}
    assert all(count_message_tokens(messages) <= 800 for messages in lm.calls + aux.calls)


def test_empty_denial_summary_returns_a_budget_stop_without_executing(scripted):
    executed = []
    aux = scripted([""], repeat_last=True)
    session, lm = make_session(
        scripted,
        [call("write_note", text="Do not save this."), "Must not be requested."],
        [recording_tool("write_note", "text", executed)],
        mode="confirm",
        user=ScriptedUser(approvals=[Approval(False, LONG_REASON)]),
        aux_lm=aux,
    )

    result = session.send("Save a note.")

    assert result.status == "token_budget" and result.text.strip()
    assert len(lm.calls) == 1 and len(aux.calls) == 2
    assert executed == []
