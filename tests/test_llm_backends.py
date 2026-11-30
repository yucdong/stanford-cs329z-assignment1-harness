"""Local backend adaptation tests: real SDK, fake HTTP/SSE, no model calls."""

from __future__ import annotations

import hashlib
import json
import os
from types import SimpleNamespace

import httpx2 as httpx
import openai
import pytest
from openai import OpenAI

from cs329z_hw1 import llm


MESSAGES = [
    {"role": "system", "content": "Be brief."},
    {"role": "user", "content": "Hello"},
    {"role": "assistant", "content": "Hi"},
    {"role": "user", "content": "Reply OK."},
]


def terminal(text="OK", *, status="completed", reason=None, usage=True, model="returned-model"):
    response = {
        "id": "resp_test", "object": "response", "created_at": 1,
        "status": status, "model": model,
        "output": [{
            "id": "msg_test", "type": "message", "role": "assistant", "status": status,
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        }],
        "usage": {
            "input_tokens": 30, "output_tokens": 10, "total_tokens": 40,
            "input_tokens_details": {"cached_tokens": 5},
            "output_tokens_details": {"reasoning_tokens": 3},
        } if usage else None,
        "incomplete_details": {"reason": reason} if reason else None,
    }
    return {"type": f"response.{status}", "sequence_number": 1, "response": response}


def chat_reply(*, cost=None):
    usage = {"prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40}
    if cost is not None:
        usage["cost"] = cost
    return httpx.Response(200, json={
        "id": "chat_test", "object": "chat.completion", "created": 1,
        "model": "openai/gpt-6-luna", "usage": usage,
        "choices": [{"index": 0, "finish_reason": "stop", "message": {
            "role": "assistant", "content": "OpenRouter reply",
        }}],
    })


def rejection(parameter, *, status=400):
    return httpx.Response(status, json={"error": {
        "message": f"Unsupported parameter: '{parameter}' is not supported with this model.",
        "type": "invalid_request_error", "code": "unsupported_parameter", "param": parameter,
    }})


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "_load_env", lambda: None)
    for key in list(os.environ):
        if key.startswith("CS329Z_") or key == "OPENROUTER_API_KEY":
            monkeypatch.delenv(key)
    monkeypatch.setenv("CS329Z_CACHE_DIR", str(tmp_path))
    llm._NO_TEMPERATURE.clear()
    llm._NO_EFFORT.clear()
    yield
    llm._NO_TEMPERATURE.clear()
    llm._NO_EFFORT.clear()


@pytest.fixture(autouse=True)
def api(monkeypatch):
    state = SimpleNamespace(replies=[], requests=[], responses=[], clients=[])

    def handle(request):
        state.requests.append(request)
        assert state.replies, "Unexpected HTTP request; tests must never use the network"
        reply = state.replies.pop(0)
        if isinstance(reply, list):
            body = "".join(f"data: {json.dumps(event)}\n\n" for event in reply)
            reply = httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})
        state.responses.append(reply)
        return reply

    def client(**kwargs):
        kwargs["max_retries"] = 0
        kwargs["http_client"] = httpx.Client(transport=httpx.MockTransport(handle))
        instance = OpenAI(**kwargs)
        state.clients.append(instance)
        return instance

    monkeypatch.setattr(openai, "OpenAI", client)
    yield state
    for instance in state.clients:
        instance.close()


@pytest.fixture
def bridge(monkeypatch):
    monkeypatch.setenv("CS329Z_LLM_BACKEND", "copilot_bridge")


@pytest.mark.parametrize("cost", [None, 0.125])
def test_default_openrouter_request_and_cost(api, monkeypatch, cost):
    monkeypatch.setenv("OPENROUTER_API_KEY", "router-test-key")
    api.replies.append(chat_reply(cost=cost))
    model = llm.LM()
    assert model(MESSAGES) == "OpenRouter reply"
    request = api.requests[0]
    assert str(request.url) == "https://openrouter.ai/api/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer router-test-key"
    assert request.headers["x-title"] == "CS329Z HW1"
    body = json.loads(request.content)
    assert body["messages"] == MESSAGES
    assert body["usage"] == {"include": True}
    assert body["reasoning"] == {"effort": "low"}
    assert body["model"] == "openai/gpt-6-luna"
    assert body["max_tokens"] == 4096
    row, = llm.read_ledger()
    assert row["cost_source"] == ("estimated" if cost is None else "reported")
    assert row["cost_usd"] == (llm.cost_usd(model.model, 30, 0, 10) if cost is None else cost)


def test_openrouter_still_requires_key_and_known_price(api):
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        llm.LM()(MESSAGES)
    with pytest.raises(KeyError, match="No price"):
        llm.LM("unknown-price-model")
    assert not api.requests


def test_invalid_backend_fails_before_network(api, monkeypatch):
    monkeypatch.setenv("CS329Z_LLM_BACKEND", "typo")
    with pytest.raises(ValueError, match="Unknown CS329Z_LLM_BACKEND"):
        llm.LM()
    assert not api.requests


def test_bridge_request_text_usage_and_returned_model(api, bridge, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "must-not-be-sent")
    api.replies.append([
        {"type": "response.output_text.delta", "delta": "OK", "sequence_number": 0,
         "item_id": "msg_test", "output_index": 0, "content_index": 0},
        terminal(),
    ])
    model = llm.LM("not-in-price-table", max_tokens=1234)
    assert model(MESSAGES) == "OK"  # never concatenate the delta and final text
    request = api.requests[0]
    assert str(request.url) == "http://127.0.0.1:8765/codex/responses"
    assert request.headers["authorization"] == "Bearer local-bridge"
    assert "x-title" not in request.headers
    assert json.loads(request.content) == {
        "model": "not-in-price-table", "input": MESSAGES, "stream": True, "store": False,
        "max_output_tokens": 1234, "temperature": 0.0, "reasoning": {"effort": "low"},
    }
    row, = llm.read_ledger()
    assert (row["input_tokens"], row["cached_tokens"], row["output_tokens"], row["reasoning_tokens"]) == (30, 5, 10, 3)
    assert row["cost_usd"] == 0
    assert row["cost_source"] == "unreported"
    assert row["usage_reported"] is True
    assert row["response_model"] == model.usage()["response_model"] == "returned-model"
    assert row["backend"] == "copilot_bridge"
    assert "not a measure of Copilot quota" in llm.spending_report()
    assert model(MESSAGES) == "OK"
    assert model.cached_calls == 1
    assert len(api.requests) == 1
    assert api.responses[0].is_closed


@pytest.mark.parametrize("role,expected", [("grading", "gpt-6-luna"), ("user", "gpt-6-luna"), ("judge", "gpt-6-sol")])
def test_bridge_roles_and_explicit_overrides(bridge, monkeypatch, role, expected):
    assert llm.LM(role).model == expected
    monkeypatch.setenv(f"CS329Z_{role.upper()}_MODEL", "exact/custom-id")
    assert llm.LM(role).model == "exact/custom-id"
    assert llm.LM("openai/explicit-id").model == "openai/explicit-id"


def test_custom_bridge_endpoint_key_and_no_reasoning(api, bridge, monkeypatch):
    monkeypatch.setenv("CS329Z_BRIDGE_BASE_URL", "http://localhost:9000/custom///")
    monkeypatch.setenv("CS329Z_BRIDGE_API_KEY", "bridge-test-key")
    monkeypatch.setenv("CS329Z_REASONING_EFFORT", "")
    api.replies.append([terminal()])
    assert llm.LM()(MESSAGES) == "OK"
    assert str(api.requests[0].url) == "http://localhost:9000/custom/responses"
    assert api.requests[0].headers["authorization"] == "Bearer bridge-test-key"
    assert "reasoning" not in json.loads(api.requests[0].content)


def test_default_directories_are_separate_and_frozen(monkeypatch):
    monkeypatch.delenv("CS329Z_CACHE_DIR")
    router = llm.LM()
    monkeypatch.setenv("CS329Z_LLM_BACKEND", "copilot_bridge")
    bridge_model = llm.LM()
    assert router._cache_directory == llm.REPO_ROOT / ".lm_cache"
    assert bridge_model._cache_directory == llm.REPO_ROOT / ".lm_cache/copilot-bridge"


@pytest.mark.parametrize("usage", [None, {"input_tokens": 9}])
def test_missing_or_partial_usage_is_marked(api, bridge, usage):
    event = terminal()
    event["response"]["usage"] = usage
    api.replies.append([event])
    assert llm.LM()(MESSAGES) == "OK"
    row, = llm.read_ledger()
    assert row["usage_reported"] is False
    assert row["input_tokens"] == (9 if usage else 0)
    assert row["output_tokens"] == 0
    assert "Token usage missing or incomplete" in llm.spending_report()


def test_bridge_reported_cost_is_preserved(api, bridge):
    event = terminal()
    event["response"]["usage"]["cost"] = 0.25
    api.replies.append([event])
    llm.LM()(MESSAGES)
    row, = llm.read_ledger()
    assert row["cost_usd"] == 0.25
    assert row["cost_source"] == "reported"


def test_truncation_records_usage_and_partial_text_but_never_caches(api, bridge, tmp_path):
    api.replies.append([terminal("Partial", status="incomplete", reason="max_output_tokens")])
    model = llm.LM(max_tokens=10)
    with pytest.raises(llm.OutputTruncated) as caught:
        model(MESSAGES)
    assert caught.value.text == "Partial"
    assert caught.value.output_tokens == 10
    assert caught.value.reasoning_tokens == 3
    assert model.output_tokens == 10
    row, = llm.read_ledger()
    assert row["finish_reason"] == "length"
    assert not list(tmp_path.glob("*/*.json"))
    assert api.responses[0].is_closed


@pytest.mark.parametrize("events,match", [
    ([], "without a terminal"),
    ([{"type": "response.output_text.delta", "delta": "partial", "sequence_number": 1,
       "item_id": "msg_test", "output_index": 0, "content_index": 0}], "without a terminal"),
    ([{"type": "error", "code": "server_error", "message": "broken", "sequence_number": 1}], "broken"),
    ([terminal(status="failed")], "failed"),
    ([terminal(status="incomplete", reason="content_filter")], "content_filter"),
])
def test_failed_streams_are_closed_and_never_cached(api, bridge, tmp_path, events, match):
    api.replies.append(events)
    with pytest.raises(RuntimeError, match=match):
        llm.LM()(MESSAGES)
    assert not list(tmp_path.glob("*/*.json"))
    assert not llm.read_ledger()
    assert api.responses[0].is_closed
    assert len(api.requests) == 1


def test_text_protocol_rejects_native_tools(api, bridge):
    event = terminal()
    event["response"]["output"] = [{
        "type": "function_call", "id": "fc_test", "call_id": "call_test",
        "name": "run", "arguments": "{}", "status": "completed",
    }]
    api.replies.append([event])
    with pytest.raises(RuntimeError, match="expects text only"):
        llm.LM()(MESSAGES)


def test_refusal_is_returned_as_text_and_reasoning_is_not(api, bridge):
    event = terminal()
    event["response"]["output"][0]["content"] = [{"type": "refusal", "refusal": "Cannot do that."}]
    event["response"]["output"].insert(0, {"type": "reasoning", "id": "rs_test", "summary": []})
    api.replies.append([event])
    assert llm.LM()(MESSAGES) == "Cannot do that."


def test_empty_reply_is_not_cached(api, bridge):
    api.replies.extend([[terminal("")], [terminal("Second")]])
    model = llm.LM()
    assert model(MESSAGES) == ""
    assert model(MESSAGES) == "Second"
    assert len(api.requests) == 2


def test_rejected_parameters_retry_once_each_and_are_remembered(api, bridge):
    api.replies.extend([
        rejection("temperature"), rejection("reasoning.effort"), [terminal()], [terminal()],
    ])
    assert llm.LM(cache=False)(MESSAGES) == "OK"
    assert llm.LM(cache=False)(MESSAGES) == "OK"
    bodies = [json.loads(r.content) for r in api.requests]
    assert "temperature" in bodies[0] and "reasoning" in bodies[0]
    assert "temperature" not in bodies[1] and "reasoning" in bodies[1]
    assert all("temperature" not in b and "reasoning" not in b for b in bodies[2:])
    assert all(b["max_output_tokens"] == 4096 for b in bodies)


@pytest.mark.parametrize("event_type", ["error", "response.failed"])
def test_sse_parameter_rejection_can_retry_before_output(api, bridge, event_type):
    error = {"code": "unsupported_parameter", "param": "temperature", "message": "Temperature is not supported"}
    if event_type == "error":
        event = {"type": "error", "sequence_number": 1, **error}
    else:
        event = terminal(status="failed")
        event["response"]["error"] = error
    api.replies.extend([[event], [terminal()]])
    assert llm.LM()(MESSAGES) == "OK"
    assert "temperature" not in json.loads(api.requests[1].content)
    assert all(r.is_closed for r in api.responses)


@pytest.mark.parametrize("parameter,status", [("temperature", 401), ("temperature", 500), ("max_output_tokens", 400)])
def test_auth_server_and_output_limit_errors_do_not_change_request(api, bridge, parameter, status):
    api.replies.append(rejection(parameter, status=status))
    with pytest.raises(openai.APIStatusError):
        llm.LM()(MESSAGES)
    assert len(api.requests) == 1


def test_parameter_name_in_unrelated_error_is_not_a_retry_signal(api, bridge):
    api.replies.append(httpx.Response(400, json={"error": {
        "message": "Server failed while processing temperature", "code": "server_error",
    }}))
    with pytest.raises(openai.BadRequestError):
        llm.LM()(MESSAGES)
    assert len(api.requests) == 1


def test_repeated_rejection_is_bounded(api, bridge):
    api.replies.extend([rejection("temperature"), rejection("temperature")])
    with pytest.raises(openai.BadRequestError):
        llm.LM()(MESSAGES)
    assert len(api.requests) == 2


def test_no_retry_after_partial_output(api, bridge):
    api.replies.append([
        {"type": "response.output_text.delta", "delta": "Partial", "sequence_number": 1,
         "item_id": "msg_test", "output_index": 0, "content_index": 0},
        {"type": "error", "code": "unsupported_parameter", "param": "temperature",
         "message": "Unsupported temperature", "sequence_number": 2},
    ])
    with pytest.raises(RuntimeError, match="Unsupported temperature"):
        llm.LM()(MESSAGES)
    assert len(api.requests) == 1


def test_no_retry_after_terminal_output(api, bridge):
    api.replies.append([
        terminal(),
        {"type": "error", "code": "unsupported_parameter", "param": "temperature",
         "message": "Unsupported temperature", "sequence_number": 2},
    ])
    with pytest.raises(RuntimeError, match="Unsupported temperature"):
        llm.LM()(MESSAGES)
    assert len(api.requests) == 1


def test_mismatched_terminal_status_is_not_success(api, bridge):
    event = terminal()
    event["response"]["status"] = "in_progress"
    api.replies.append([event])
    with pytest.raises(RuntimeError, match="terminal status"):
        llm.LM()(MESSAGES)


def test_endpoint_isolation_for_cache_and_parameter_learning(api, bridge, monkeypatch):
    api.replies.extend([rejection("temperature"), [terminal("First")], [terminal("Second")]])
    first = llm.LM()
    assert first(MESSAGES) == "First"
    monkeypatch.setenv("CS329Z_BRIDGE_BASE_URL", "http://localhost:9999/codex")
    second = llm.LM()
    assert second(MESSAGES) == "Second"
    assert "temperature" in json.loads(api.requests[-1].content)
    assert first(MESSAGES) == "First"
    assert second(MESSAGES) == "Second"
    assert len(api.requests) == 3


def test_provider_isolation_with_same_model_and_directory(api, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "router-test-key")
    api.replies.extend([rejection("temperature"), chat_reply(), [terminal("Bridge")]])
    router = llm.LM("gpt-6-luna")
    assert router(MESSAGES) == "OpenRouter reply"
    monkeypatch.setenv("CS329Z_LLM_BACKEND", "copilot_bridge")
    bridge_model = llm.LM("gpt-6-luna")
    assert bridge_model(MESSAGES) == "Bridge"
    assert "temperature" in json.loads(api.requests[-1].content)
    assert router(MESSAGES) == "OpenRouter reply"
    assert len(api.requests) == 3


def test_budget_blocks_network_but_allows_cached_reply(api, bridge, monkeypatch):
    api.replies.append([terminal()])
    model = llm.LM()
    assert model(MESSAGES) == "OK"
    monkeypatch.setenv("CS329Z_BUDGET_USD", "0")
    assert model(MESSAGES) == "OK"
    with pytest.raises(llm.BudgetExceeded):
        llm.LM(cache=False)(MESSAGES)
    assert len(api.requests) == 1


def test_old_sdk_error_is_actionable(bridge):
    model = llm.LM()
    model._client = SimpleNamespace()
    with pytest.raises(RuntimeError, match="uv sync --locked"):
        model(MESSAGES)


_MISSING_PHASE = object()
_ADD_CALL = '<tool_call>{"name":"add","args":{"a":1,"b":2}}</tool_call>'


def phase_message(text, *, phase=_MISSING_PHASE, refusal=False):
    message = {
        "id": "msg_phase", "type": "message", "role": "assistant", "status": "completed",
        "content": [{"type": "refusal", "refusal": text}] if refusal else [
            {"type": "output_text", "text": text, "annotations": []},
        ],
    }
    if phase is not _MISSING_PHASE:
        message["phase"] = phase
    return message


def phase_terminal(*messages, status="completed", reason=None):
    event = terminal(status=status, reason=reason)
    event["response"]["output"] = list(messages)
    return event


@pytest.mark.parametrize("messages,expected", [
    ([phase_message("Looking. ", phase="commentary"), phase_message("42", phase="final_answer")], "42"),
    ([phase_message("Looking.", phase="commentary")], ""),
    ([phase_message("Looking.", phase="commentary"), phase_message("", phase="final_answer")], ""),
    ([phase_message("First "), phase_message("second")], "First second"),
    ([phase_message("Legacy", phase=None)], "Legacy"),
    ([phase_message("Future", phase="future_phase")], "Future"),
])
def test_response_phase_selects_final_text_and_preserves_legacy_messages(api, bridge, messages, expected):
    api.replies.append([phase_terminal(*messages)])
    assert llm.LM()(MESSAGES) == expected
    assert len(api.requests) == 1


@pytest.mark.parametrize("final_text", [None, "", " \n "])
def test_commentary_without_a_final_answer_is_not_cached(api, bridge, final_text):
    messages = [phase_message("I will look it up.", phase="commentary")]
    if final_text is not None:
        messages.append(phase_message(final_text, phase="final_answer"))
    api.replies.extend([
        [phase_terminal(*messages)],
        [phase_terminal(phase_message("Recovered.", phase="final_answer"))],
    ])
    model = llm.LM()
    assert not model(MESSAGES).strip()
    assert len(api.requests) == 1  # No retry inside the LM wrapper.
    assert model.last_response["attempts"][0]["response"]["output"][0]["content"][0]["text"] == "I will look it up."
    assert model(MESSAGES) == "Recovered."
    assert len(api.requests) == 2 and model.cached_calls == 0


@pytest.mark.parametrize("messages,valid", [
    ([phase_message(_ADD_CALL, phase="commentary")], True),
    ([phase_message("Adding. ", phase="commentary"), phase_message(_ADD_CALL, phase="final_answer")], True),
    ([phase_message("<tool_", phase="commentary"), phase_message(_ADD_CALL[len("<tool_"):], phase="final_answer")], True),
    ([phase_message(_ADD_CALL[:35], phase="commentary"), phase_message(_ADD_CALL[35:], phase="final_answer")], True),
    ([phase_message("<tool_call>{bad json}</tool_call>", phase="commentary"), phase_message(_ADD_CALL, phase="final_answer")], False),
    ([phase_message(_ADD_CALL, phase="commentary"), phase_message(_ADD_CALL, phase="final_answer")], False),
    ([phase_message(_ADD_CALL, phase="final_answer"), phase_message("<tool_call>{", phase="commentary")], False),
    ([phase_message("<tool_call>{", phase="commentary"), phase_message("I am done.", phase="final_answer")], False),
])
def test_text_protocol_keeps_all_phases_for_parser_validation(api, bridge, messages, valid):
    from cs329z_hw1 import adapters

    api.replies.append([phase_terminal(*messages)])
    expected = "".join(part["text"] for message in messages for part in message["content"])
    actual = llm.LM()(MESSAGES)
    assert actual == expected
    parsed = adapters.run_parse_response(actual)
    if valid:
        assert parsed.error is None and parsed.tool_call is not None
        assert parsed.tool_call.name == "add" and parsed.tool_call.args == {"a": 1, "b": 2}
    else:
        assert parsed.error and parsed.tool_call is None


@pytest.mark.parametrize("kind", ["native_tool", "unknown_content"])
@pytest.mark.parametrize("bad_first", [False, True])
def test_phase_selection_still_validates_every_output_item(api, bridge, kind, bad_first):
    good = phase_message("Final answer.", phase="final_answer")
    if kind == "native_tool":
        bad = {
            "type": "function_call", "id": "fc_test", "call_id": "call_test",
            "name": "search", "arguments": "{}", "status": "completed",
        }
        match = "expects text only"
    else:
        bad = phase_message("Ignored commentary", phase="commentary")
        bad["content"] = [{"type": "unsupported_content", "text": "Invalid content"}]
        match = "Unexpected Responses content"
    api.replies.append([phase_terminal(*([bad, good] if bad_first else [good, bad]))])
    with pytest.raises(RuntimeError, match=match):
        llm.LM()(MESSAGES)
    assert len(api.requests) == 1


@pytest.mark.parametrize("phase", ["commentary", "final_answer", None, "future_phase"])
def test_explicit_refusal_is_preserved_in_every_phase(api, bridge, phase):
    api.replies.append([phase_terminal(phase_message("Cannot do that.", phase=phase, refusal=True))])
    assert llm.LM()(MESSAGES) == "Cannot do that."


def test_commentary_text_is_filtered_but_its_refusal_part_is_preserved(api, bridge):
    commentary = phase_message("I will check. ", phase="commentary")
    commentary["content"].append({"type": "refusal", "refusal": "Cannot do that. "})
    final = phase_message("Here is a safe alternative.", phase="final_answer")
    api.replies.append([phase_terminal(commentary, final)])
    assert llm.LM()(MESSAGES) == "Cannot do that. Here is a safe alternative."


@pytest.mark.parametrize("text", ["Partial commentary", _ADD_CALL])
def test_incomplete_response_keeps_commentary_and_truncation_status(api, bridge, tmp_path, text):
    api.replies.append([phase_terminal(
        phase_message(text, phase="commentary"),
        status="incomplete", reason="max_output_tokens",
    )])
    with pytest.raises(llm.OutputTruncated) as caught:
        llm.LM()(MESSAGES)
    assert caught.value.text == text
    assert len(api.requests) == 1
    assert llm.read_ledger()[0]["finish_reason"] == "length"
    assert not list(tmp_path.glob("*/*.json"))


def test_stream_delta_does_not_rescue_an_empty_final_answer(api, bridge):
    api.replies.append([
        {"type": "response.output_text.delta", "delta": _ADD_CALL, "sequence_number": 0,
         "item_id": "msg_phase", "output_index": 0, "content_index": 0},
        phase_terminal(
            phase_message("I will search.", phase="commentary"),
            phase_message("", phase="final_answer"),
        ),
    ])
    assert llm.LM()(MESSAGES) == ""
    assert len(api.requests) == 1


def legacy_cache_key(model, messages):
    """The disk format used before Responses phase selection was introduced."""
    blob = json.dumps(
        [model._endpoint_key, model.temperature, model.max_tokens,
         model.reasoning_effort, model.salt, messages],
        sort_keys=True, ensure_ascii=False,
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def seed_legacy_cache(tmp_path, model, text):
    key = legacy_cache_key(model, MESSAGES)
    path = tmp_path / key[:2] / f"{key}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"text": text, "model": model.model}), encoding="utf-8")
    return path


def test_responses_extraction_does_not_reuse_legacy_text_cache(api, bridge, tmp_path):
    model = llm.LM()
    old_path = seed_legacy_cache(tmp_path, model, "Stale commentary cached as an answer.")
    api.replies.append([phase_terminal(
        phase_message("I will search.", phase="commentary"),
        phase_message("Fresh final answer.", phase="final_answer"),
    )])
    assert model(MESSAGES) == "Fresh final answer."
    assert model.cached_calls == 0 and len(api.requests) == 1
    assert model(MESSAGES) == "Fresh final answer."
    assert model.cached_calls == 1 and len(api.requests) == 1
    assert json.loads(old_path.read_text(encoding="utf-8"))["text"] == "Stale commentary cached as an answer."


def test_openrouter_keeps_its_existing_text_cache(api, tmp_path):
    model = llm.LM()
    seed_legacy_cache(tmp_path, model, "Existing OpenRouter answer.")
    assert model(MESSAGES) == "Existing OpenRouter answer."
    assert model.cached_calls == 1 and not api.requests


def test_session_recovers_from_commentary_only_into_a_real_tool_call(api, bridge):
    from cs329z_hw1 import adapters
    from cs329z_hw1.types import AgentConfig
    from tests.fixture_tools import make_fixture_tools

    api.replies.extend([
        [phase_terminal(phase_message("I will calculate that.", phase="commentary"))],
        [phase_terminal(phase_message(_ADD_CALL, phase="commentary"))],
        [phase_terminal(phase_message("3", phase="final_answer"))],
    ])
    fx = make_fixture_tools()
    model = llm.LM()
    session = adapters.run_agent_session(model, fx.tools, AgentConfig(max_turns=4, completion_check=False))
    result = session.send("Add 1 and 2.")
    assert result.status == "done" and result.text == "3"
    assert len(api.requests) == 3
    assert json.loads(api.requests[0].content)["input"] == json.loads(api.requests[1].content)["input"]
    assert fx.calls == [("add", {"a": 1, "b": 2})]
    assert [event["attempt"] for event in result.transcript if event["type"] == "model_retry"] == [1]
    assert [event["name"] for event in result.transcript if event["type"] == "tool_call"] == ["add"]
