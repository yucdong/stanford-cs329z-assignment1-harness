"""Bounded daily summaries using synthetic emails and deterministic auxiliary LMs."""

from collections import defaultdict
from copy import deepcopy
import json
import re

import pytest

from cs329z_hw1 import adapters
from cs329z_hw1.digest import DigestError, generate_digest
from cs329z_hw1.llm import BudgetExceeded, OutputTruncated, ScriptedLM
from cs329z_hw1.tokens import count_message_tokens


def email(number, *, body=None, priority="normal", thread=None):
    return {
        "id": f"em-{number:04d}",
        "thread_id": thread or f"th-{number % 4}",
        "reply_to": None,
        "from": "sender@example.test",
        "to": ["recipient@example.test"],
        "date": "2001-07-05T12:00:00Z",
        "subject": f"{priority}: update {number}",
        "body": body if body is not None else f"FACT{number:04d}: send the throughput data by July 6 at 9 AM.",
    }


def extracted_item(source):
    priority = source["subject"].split(":", 1)[0]
    return {
        "email_ids": [source["id"]],
        "thread_id": source["thread_id"],
        "date": source["date"],
        "priority": priority,
        "subject": source["subject"],
        "action": "Send throughput data.",
        "deadline": "2001-07-06 09:00",
        "facts": re.findall(r"FACT\d+", source["body"]),
    }


def merge_items(items):
    groups = defaultdict(list)
    for item in items:
        groups[item.get("thread_id", "")].append(item)
    merged = []
    for group in groups.values():
        item = deepcopy(group[0])
        item["email_ids"] = list(dict.fromkeys(source for row in group for source in row["email_ids"]))
        item["facts"] = list(dict.fromkeys(fact for row in group for fact in row["facts"]))
        if any(row["priority"] == "urgent" for row in group):
            item["priority"] = "urgent"
        merged.append(item)
    return merged


class StructuredLM:
    def __init__(self, budget=16000, overrides=None, max_calls=100):
        self.budget = budget
        self.overrides = overrides or {}
        self.max_calls = max_calls
        self.calls = []
        self.payloads = []

    def __call__(self, messages):
        assert count_message_tokens(messages) <= self.budget
        assert len(self.calls) < self.max_calls, "Digest pipeline did not stop within its call bound."
        self.calls.append(deepcopy(messages))
        payload = json.loads(messages[-1]["content"])
        self.payloads.append(deepcopy(payload))
        task = payload["task"]
        if task in self.overrides:
            return self.overrides[task](payload)
        if task == "extract":
            return json.dumps({"items": [extracted_item(source) for source in payload["emails"]]})
        if task == "merge":
            return json.dumps({"items": merge_items(payload["items"])})
        if task in {"final", "revise"}:
            facts = list(dict.fromkeys(fact for item in payload["items"] for fact in item["facts"]))
            return "Daily digest: " + " ".join(facts)
        raise AssertionError(f"Unknown digest task: {task}")

    def inputs_for(self, task):
        return [payload for payload in self.payloads if payload["task"] == task]


def source_ids(items):
    return {source for item in items for source in item["email_ids"]}


def test_large_day_batches_all_evidence_and_merges_before_final_summary():
    count = 80
    emails = [email(
        number,
        body="RAW_ONLY_BACKGROUND " * 100 + f"FACT{number:04d}",
        priority="urgent" if number == count - 1 else "normal",
    ) for number in range(count)]
    before = deepcopy(emails)
    lm = StructuredLM(budget=2400)

    result = generate_digest(emails, lm, context_budget=lm.budget)

    assert emails == before
    assert isinstance(result, str) and result.strip()
    extracted = [source for batch in lm.inputs_for("extract") for source in batch["emails"]]
    assert {source["id"] for source in extracted} == {source["id"] for source in emails}
    assert 1 < len(lm.inputs_for("extract")) < count // 2
    assert len(lm.calls) < count // 2
    assert lm.inputs_for("merge"), "Large intermediate items should be reduced before final synthesis."
    final, = lm.inputs_for("final")
    assert source_ids(final["items"]) == {source["id"] for source in emails}
    assert f"FACT{count - 1:04d}" in json.dumps(final["items"])
    assert any(item["priority"] == "urgent" for item in final["items"])
    for payload in lm.payloads:
        if payload["task"] != "extract":
            assert "RAW_ONLY_BACKGROUND" not in json.dumps(payload)


def test_final_allowed_reduction_round_can_produce_a_complete_digest(monkeypatch):
    monkeypatch.setattr("cs329z_hw1.digest.MAX_REDUCTIONS", 1)
    emails = [email(number, thread="th-shared-project") for number in range(40)]
    lm = StructuredLM(budget=2000)

    result = generate_digest(emails, lm, context_budget=lm.budget)

    assert lm.inputs_for("merge"), "The unmerged evidence must exceed the final prompt budget."
    final, = lm.inputs_for("final")
    assert source_ids(final["items"]) == {source["id"] for source in emails}
    assert set(re.findall(r"FACT\d+", result)) == {f"FACT{number:04d}" for number in range(40)}


def test_one_oversized_email_is_split_without_losing_its_tail_or_source_metadata():
    body = "FACT0001 " + "background " * 1800 + " FACT0002 " + "background " * 1800 + " FACT0003"
    source = email(1, body=body, priority="urgent", thread="th-long-message")
    lm = StructuredLM(budget=2000)

    result = generate_digest([source], lm, context_budget=lm.budget)

    fragments = [part for batch in lm.inputs_for("extract") for part in batch["emails"]]
    assert len(fragments) > 1
    assert all(part["id"] == source["id"] for part in fragments)
    assert all(part["thread_id"] == source["thread_id"] for part in fragments)
    assert all(part["date"] == source["date"] for part in fragments)
    collected = "".join(part["body"] for part in fragments)
    assert all(marker in collected for marker in ("FACT0001", "FACT0002", "FACT0003"))
    final, = lm.inputs_for("final")
    assert source_ids(final["items"]) == {source["id"]}
    assert all(marker in result for marker in ("FACT0001", "FACT0002", "FACT0003"))


def test_fabricated_extraction_metadata_cannot_reach_the_final_prompt():
    source = email(1, priority="urgent", thread="th-audit")

    def wrong_metadata(payload):
        item = extracted_item(payload["emails"][0])
        item.update(thread_id="th-invented", date="2099-12-31")
        return json.dumps({"items": [item]})

    lm = StructuredLM(overrides={"extract": wrong_metadata}, max_calls=6)
    try:
        result = generate_digest([source], lm)
    except DigestError:
        # Rejecting unsupported metadata is also safe; the source metadata
        # may instead be restored by the pipeline before final synthesis.
        assert not lm.inputs_for("final")
        return

    assert result.strip()
    final, = lm.inputs_for("final")
    evidence = json.dumps(final["items"])
    assert "th-audit" in evidence and "2001-07-05" in evidence
    assert "th-invented" not in evidence and "2099-12-31" not in evidence


def test_empty_day_returns_an_explanation_without_calling_the_model():
    def forbidden(messages):
        pytest.fail("An empty day should not need an auxiliary model call.")

    assert generate_digest([], forbidden).strip()
    assert adapters.run_daily_digest([], forbidden).strip()


@pytest.mark.parametrize("reply", ["", "urgent", "%%% invalid json", " ".join(["word"] * 500)])
def test_adapter_keeps_two_argument_string_contract_for_arbitrary_scripted_replies(reply):
    emails = [email(1)]
    before = deepcopy(emails)
    lm = ScriptedLM([reply], repeat_last=True)

    result = adapters.run_daily_digest(emails, lm)

    assert isinstance(result, str)
    assert emails == before
    assert len(lm.calls) <= 6


@pytest.mark.parametrize("reply", ["", "not JSON", "{}", '{"items": []}', '{"items": null}'])
def test_invalid_extraction_has_bounded_retries_and_never_reaches_final(reply):
    lm = StructuredLM(overrides={"extract": lambda payload: reply}, max_calls=6)

    with pytest.raises(DigestError):
        generate_digest([email(1, priority="urgent")], lm)

    assert 1 <= len(lm.calls) <= 6
    assert not lm.inputs_for("final")


@pytest.mark.parametrize("priority", [[], {}], ids=["list", "object"])
def test_invalid_priority_type_fails_boundedly_and_adapter_still_returns_a_string(priority):
    emails = [email(1)]
    item = extracted_item(emails[0])
    item["priority"] = priority
    reply = json.dumps({"items": [item]})
    lm = StructuredLM(overrides={"extract": lambda payload: reply}, max_calls=6)

    with pytest.raises(DigestError, match="Invalid digest priority"):
        generate_digest(emails, lm)

    assert 1 < len(lm.calls) <= 6
    assert not lm.inputs_for("final")

    adapter_lm = ScriptedLM([reply], repeat_last=True)
    assert isinstance(adapters.run_daily_digest(emails, adapter_lm), str)
    assert 1 < len(adapter_lm.calls) <= 6


@pytest.mark.parametrize("digest", [generate_digest, adapters.run_daily_digest], ids=["core", "adapter"])
@pytest.mark.parametrize("stage", ["extract", "final"])
def test_budget_exceeded_propagates_immediately_without_becoming_a_digest_error(digest, stage):
    budget_error = BudgetExceeded("Daily digest exhausted its spend cap.")

    def exhausted(payload):
        raise budget_error

    lm = StructuredLM(overrides={stage: exhausted}, max_calls=6)
    with pytest.raises(BudgetExceeded) as raised:
        digest([email(1)], lm)

    assert raised.value is budget_error
    assert len(lm.inputs_for(stage)) == 1
    assert lm.payloads[-1]["task"] == stage
    assert not lm.inputs_for("revise")


def test_extraction_cannot_silently_drop_a_source_or_add_an_unknown_source():
    def missing_and_invented(payload):
        item = extracted_item(payload["emails"][0])
        item["email_ids"].append("em-not-in-source")
        return json.dumps({"items": [item]})

    lm = StructuredLM(overrides={"extract": missing_and_invented}, max_calls=6)
    with pytest.raises(DigestError):
        generate_digest([email(1), email(2, priority="urgent")], lm)

    assert not lm.inputs_for("final")


def test_truncated_extraction_is_not_accepted_even_when_partial_text_is_valid_json():
    def cut_off(payload):
        content = json.dumps({"items": [extracted_item(source) for source in payload["emails"]]})
        raise OutputTruncated(content, model="scripted", max_tokens=64, output_tokens=64)

    lm = StructuredLM(overrides={"extract": cut_off}, max_calls=6)
    with pytest.raises(DigestError):
        generate_digest([email(1)], lm)

    assert 1 <= len(lm.calls) <= 6
    assert not lm.inputs_for("final")


@pytest.mark.parametrize("stage", ["extract", "merge"])
def test_output_limit_recovers_with_smaller_batches_and_preserves_every_source_and_fact(stage):
    count = 80
    output_item_limit = 5
    emails = [email(
        number,
        priority="urgent" if number == count - 1 else "normal",
        thread="th-shared-project",
    ) for number in range(count)]
    expected_sources = {source["id"] for source in emails}
    truncated_sizes, completed_sizes, completed_sources = [], [], set()

    def limited_output(payload):
        records = payload["emails" if stage == "extract" else "items"]
        items = (
            [extracted_item(source) for source in records]
            if stage == "extract" else merge_items(records)
        )
        reply = json.dumps({"items": items})
        # The request fits the input budget, but producing JSON for this many
        # records exceeds the simulated provider's separate output allowance.
        if len(records) > output_item_limit:
            truncated_sizes.append(len(records))
            raise OutputTruncated(
                reply[:len(reply) // 2], model="output-limited", max_tokens=256, output_tokens=256,
            )
        completed_sizes.append(len(records))
        completed_sources.update(source_ids(items))
        return reply

    lm = StructuredLM(budget=4000, overrides={stage: limited_output}, max_calls=80)
    result = generate_digest(emails, lm, context_budget=lm.budget)

    assert truncated_sizes and max(truncated_sizes) > 2 * output_item_limit
    assert completed_sizes and max(completed_sizes) <= output_item_limit
    assert completed_sources == expected_sources
    merge_requests = lm.inputs_for("merge")
    assert merge_requests and all(len(payload["items"]) <= 20 for payload in merge_requests)
    final, = lm.inputs_for("final")
    assert source_ids(final["items"]) == expected_sources
    assert any(
        emails[-1]["id"] in item["email_ids"] and item["priority"] == "urgent"
        for item in final["items"]
    )
    assert set(re.findall(r"FACT\d+", result)) == {f"FACT{number:04d}" for number in range(count)}
    assert len(result.split()) <= 300


def test_extraction_can_recover_from_one_malformed_response():
    responses = 0

    def recover(payload):
        nonlocal responses
        responses += 1
        if responses == 1:
            return "not JSON"
        return json.dumps({"items": [extracted_item(source) for source in payload["emails"]]})

    lm = StructuredLM(overrides={"extract": recover}, max_calls=6)
    assert "FACT0001" in generate_digest([email(1)], lm)
    assert responses >= 2


def test_invalid_merge_is_bounded_and_does_not_invent_a_final_summary():
    emails = [email(number) for number in range(60)]
    lm = StructuredLM(budget=2000, overrides={"merge": lambda payload: '{"items": []}'})

    with pytest.raises(DigestError):
        generate_digest(emails, lm, context_budget=lm.budget)

    assert 1 <= len(lm.inputs_for("merge")) <= 6
    assert not lm.inputs_for("final")


def test_ignored_items_do_not_reach_final_summary_evidence():
    lm = StructuredLM()
    result = generate_digest([email(1, priority="urgent"), email(2, priority="ignore")], lm)

    final, = lm.inputs_for("final")
    assert source_ids(final["items"]) == {"em-0001"}
    assert "FACT0001" in result and "FACT0002" not in result


def test_long_final_answer_is_revised_without_truncating_the_model_text():
    long_answer = " ".join(["word"] * 450) + " IMPORTANT_TAIL"
    final_answer = "Send the throughput data by July 6 at 9 AM."
    lm = StructuredLM(overrides={
        "final": lambda payload: long_answer,
        "revise": lambda payload: final_answer,
    })

    assert generate_digest([email(1)], lm) == final_answer
    revisions = lm.inputs_for("revise")
    assert revisions and "IMPORTANT_TAIL" in revisions[0]["candidate"]


def test_persistent_overlong_answers_fail_instead_of_being_cut_to_300_words():
    long_answer = " ".join(["word"] * 450) + " IMPORTANT_TAIL"
    lm = StructuredLM(overrides={
        "final": lambda payload: long_answer,
        "revise": lambda payload: long_answer,
    }, max_calls=6)

    with pytest.raises(DigestError):
        generate_digest([email(1)], lm)

    assert 1 <= len(lm.inputs_for("revise")) <= 4


def test_empty_final_answers_fail_with_a_bounded_number_of_calls():
    lm = StructuredLM(overrides={
        "final": lambda payload: "",
        "revise": lambda payload: "",
    }, max_calls=6)

    with pytest.raises(DigestError):
        generate_digest([email(1)], lm)

    assert 1 <= len(lm.inputs_for("final")) + len(lm.inputs_for("revise")) <= 5


def test_context_too_small_fails_before_making_a_model_call():
    lm = StructuredLM(budget=1)
    with pytest.raises(DigestError):
        generate_digest([email(1)], lm, context_budget=1)
    assert not lm.calls
