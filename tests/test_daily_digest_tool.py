"""Daily digest tool wiring and failures, without archive reads or real models."""

from __future__ import annotations

import pytest

from cs329z_hw1 import adapters, cardinal, data, digest, llm
from cs329z_hw1.llm import BudgetExceeded, ScriptedLM
from cs329z_hw1.types import AgentConfig, ToolException


DATE = "2001-05-14"
EMAILS = [{
    "id": "em-test-1",
    "thread_id": "th-test-1",
    "reply_to": None,
    "from": "sender@cardinal.example",
    "to": ["sam.lee@cardinal.example"],
    "date": f"{DATE}T08:00:00Z",
    "subject": "Decision needed today",
    "body": "Please approve the forecast before 17:00 UTC.",
}]


def unexpected_call(*args, **kwargs):
    pytest.fail("This operation must not run.")


class FalseyLM(ScriptedLM):
    def __bool__(self):
        return False


def test_factory_preserves_the_fixed_schema_and_describes_the_digest():
    spec = cardinal.make_daily_digest_tool(AgentConfig(), ScriptedLM([]))

    assert spec.name == "daily_digest"
    assert spec.parameters == cardinal.CARDINAL_TOOLS["daily_digest"]["parameters"]
    assert spec.read_only is cardinal.CARDINAL_TOOLS["daily_digest"]["read_only"]
    description = spec.description.lower()
    assert "utc" in description
    assert "300" in description and "word" in description
    assert all(term in description for term in ("urgent", "action", "deadline"))


def test_factory_and_default_session_do_not_read_the_archive_or_create_a_model(monkeypatch):
    for name in ("_read_emails", "load_emails", "emails_on"):
        monkeypatch.setattr(data, name, unexpected_call)
    monkeypatch.setattr(llm, "LM", unexpected_call)
    monkeypatch.setattr(digest, "generate_digest", unexpected_call)
    main = ScriptedLM([])
    config = AgentConfig(completion_check=False, memory_dir=None)

    spec = cardinal.make_daily_digest_tool(config, main)
    session = adapters.run_agent_session(main, None, config)
    try:
        assert spec.name == "daily_digest"
        assert session.tool_registry.get_tool_spec("daily_digest") is not None
        assert main.calls == []
    finally:
        session.close()


@pytest.mark.parametrize("model_choice", ["aux", "falsey_aux", "main"])
def test_tool_uses_selected_model_and_passes_the_context_budget(monkeypatch, model_choice):
    main = ScriptedLM(["Digest from the main model."])
    aux = None
    if model_choice != "main":
        model_type = FalseyLM if model_choice == "falsey_aux" else ScriptedLM
        aux = model_type(["Digest from the auxiliary model."])
    selected = main if aux is None else aux
    dates = []
    calls = []

    def emails_on(date):
        dates.append(date)
        return EMAILS

    def generate(emails, model, *, context_budget):
        calls.append((emails, model, context_budget))
        return model([{"role": "user", "content": "Summarize the selected emails."}])

    monkeypatch.setattr(data, "emails_on", emails_on)
    monkeypatch.setattr(digest, "generate_digest", generate)
    monkeypatch.setattr(llm, "LM", unexpected_call)
    config = AgentConfig(aux_lm=aux, context_budget=2345)
    spec = cardinal.make_daily_digest_tool(config, main)

    result = adapters.run_tool_registry([spec]).execute("daily_digest", {"date": DATE})

    assert result.status == "ok"
    assert result.content == selected.replies[0]
    assert dates == [DATE]
    assert len(calls) == 1
    assert calls[0][0] is EMAILS and calls[0][1] is selected
    assert calls[0][2] == config.context_budget
    assert len(selected.calls) == 1
    if aux is not None:
        assert main.calls == []


@pytest.mark.parametrize("date", [DATE, "2000-02-29", "2024-02-29"])
def test_empty_day_returns_an_explanation_without_calling_the_digest(monkeypatch, date):
    dates = []

    def emails_on(value):
        dates.append(value)
        return []

    monkeypatch.setattr(data, "emails_on", emails_on)
    monkeypatch.setattr(digest, "generate_digest", unexpected_call)
    main = ScriptedLM([])
    aux = ScriptedLM([])
    spec = cardinal.make_daily_digest_tool(AgentConfig(aux_lm=aux), main)

    result = adapters.run_tool_registry([spec]).execute("daily_digest", {"date": date})

    assert result.status == "ok"
    assert result.content.strip() and date in result.content
    assert dates == [date]
    assert main.calls == [] and aux.calls == []


@pytest.mark.parametrize(
    "date",
    [
        "2001-5-14", "01-05-14", "2001/05/14", "2001-05-14T00:00:00Z",
        "2001-05-14\n", " 2001-05-14", "２０２４-０２-２９", "٢٠٢٤-٠٢-٢٩",
        "2001-02-29", "1900-02-29", "2001-04-31", "2001-13-01",
        "2001-00-01", "2001-01-00", "0000-01-01", None, 20010514,
    ],
)
def test_invalid_dates_are_rejected_before_loading_emails(monkeypatch, date):
    monkeypatch.setattr(data, "emails_on", unexpected_call)
    monkeypatch.setattr(digest, "generate_digest", unexpected_call)
    spec = cardinal.make_daily_digest_tool(AgentConfig(), ScriptedLM([]))

    with pytest.raises(ToolException) as exc_info:
        spec.fn(date=date)
    assert exc_info.value.status == "invalid_args"
    assert str(exc_info.value).strip()

    result = adapters.run_tool_registry([spec]).execute("daily_digest", {"date": date})
    assert result.status == "invalid_args"
    assert result.content.strip()


@pytest.mark.parametrize("output", ["", " \n\t", None, 42, ["summary"], {"digest": "summary"}])
def test_empty_or_non_string_digest_is_a_tool_error(monkeypatch, output):
    monkeypatch.setattr(data, "emails_on", lambda date: EMAILS)
    monkeypatch.setattr(digest, "generate_digest", lambda *args, **kwargs: output)
    spec = cardinal.make_daily_digest_tool(AgentConfig(), ScriptedLM([]))

    result = adapters.run_tool_registry([spec]).execute("daily_digest", {"date": DATE})

    assert result.status == "tool_error"
    assert result.content.strip()


@pytest.mark.parametrize("failure_site", ["archive", "digest"])
def test_execution_failure_is_reported_as_a_tool_error(monkeypatch, failure_site):
    def fail(*args, **kwargs):
        raise RuntimeError(f"{failure_site} unavailable")

    monkeypatch.setattr(data, "emails_on", fail if failure_site == "archive" else lambda date: EMAILS)
    monkeypatch.setattr(digest, "generate_digest", fail if failure_site == "digest" else unexpected_call)
    spec = cardinal.make_daily_digest_tool(AgentConfig(), ScriptedLM([]))

    result = adapters.run_tool_registry([spec]).execute("daily_digest", {"date": DATE})

    assert result.status == "tool_error"
    assert f"{failure_site} unavailable" in result.content


def test_budget_exception_propagates_from_the_tool_and_is_not_reported_as_success(monkeypatch):
    def exhausted(*args, **kwargs):
        raise BudgetExceeded("Digest spending cap reached.")

    monkeypatch.setattr(data, "emails_on", lambda date: EMAILS)
    monkeypatch.setattr(digest, "generate_digest", exhausted)
    spec = cardinal.make_daily_digest_tool(AgentConfig(), ScriptedLM([]))

    with pytest.raises(BudgetExceeded, match="spending cap"):
        spec.fn(date=DATE)
    result = adapters.run_tool_registry([spec]).execute("daily_digest", {"date": DATE})

    assert result.status == "tool_error"
    assert "spending cap" in result.content


def test_default_session_calls_the_bound_digest_and_continues(monkeypatch, scripted):
    dates = []
    calls = []

    def emails_on(date):
        dates.append(date)
        return EMAILS

    def generate(emails, model, *, context_budget):
        calls.append((emails, model, context_budget))
        return model([{"role": "user", "content": "Summarize the selected emails."}])

    monkeypatch.setattr(data, "emails_on", emails_on)
    monkeypatch.setattr(digest, "generate_digest", generate)
    monkeypatch.setattr(llm, "LM", unexpected_call)
    main = scripted([
        {"tool_call": {"name": "daily_digest", "args": {"date": DATE}}},
        "The forecast needs approval today.",
    ])
    aux = ScriptedLM(["Approve the forecast before 17:00 UTC."])
    config = AgentConfig(aux_lm=aux, completion_check=False, memory_dir=None)
    session = adapters.run_agent_session(main, None, config)
    try:
        assert dates == [] and calls == []
        result = session.send(f"Give me the email digest for {DATE}.")
    finally:
        session.close()

    assert result.status == "done"
    assert result.text == "The forecast needs approval today."
    assert dates == [DATE]
    assert len(calls) == 1 and calls[0][0] is EMAILS and calls[0][1] is aux
    assert calls[0][2] == config.context_budget
    assert len(main.calls) == 2 and len(aux.calls) == 1
    events = [event for event in result.transcript if event["type"] == "tool_result"]
    assert len(events) == 1
    assert events[0]["name"] == "daily_digest" and events[0]["status"] == "ok"
    assert events[0]["content"] == aux.replies[0]
    assert main.calls[1][-1] == {"role": "user", "content": events[0]["content"]}
