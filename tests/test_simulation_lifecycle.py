"""Simulation cleanup with real local Qdrant files and deterministic sessions."""

from pathlib import Path

import pytest
from qdrant_client import QdrantClient, models

from cs329z_hw1.llm import BudgetExceeded, ScriptedLM
from cs329z_hw1.simulation import runner
from cs329z_hw1.simulation.persona import Persona, SessionSpec
from cs329z_hw1.types import AgentResult


def persona(session_count=1):
    return Persona(
        id="lifecycle", category="memory", role="A colleague", disposition="Brief",
        sessions=[SessionSpec(goal="Keep my fact", opening="Remember this.")
                  for _ in range(session_count)],
        rubric=["The fact is retained."],
    )


def finished_user(session_count=1):
    return ScriptedLM(["STATUS: DONE\nMESSAGE:"] * session_count)


@pytest.fixture(autouse=True)
def empty_workspaces(monkeypatch):
    """Lifecycle checks do not need the email archive or terminal sandbox."""
    def make_workspace(path):
        path.mkdir(parents=True)
        return path

    monkeypatch.setattr(runner, "_make_workspace", make_workspace)


class SessionWithoutClose:
    def __init__(self, config, number=1, events=None, send_error=None):
        self.config = config
        self.number = number
        self.events = events if events is not None else []
        self.events.append(("open", number))
        self.send_error = send_error
        self._transcript = []

    @property
    def transcript(self):
        self.events.append(("snapshot", self.number))
        return self._transcript

    def send(self, message):
        self.events.append(("send", self.number))
        self._transcript.append({"type": "user", "content": message})
        if self.send_error is not None:
            raise self.send_error
        self._transcript.append({"type": "assistant", "content": "Done."})
        return AgentResult(text="Done.", status="done", transcript=list(self._transcript))


class ClosingSession(SessionWithoutClose):
    def __init__(self, config, *args, close_error=None, **kwargs):
        super().__init__(config, *args, **kwargs)
        self.close_error = close_error
        self.closed = False
        self.close_calls = 0

    def close(self):
        self.close_calls += 1
        self.closed = True
        self.events.append(("close", self.number))
        # A closed session may discard its working transcript. The saved
        # conversation must already own a copy before cleanup is invoked.
        self._transcript.clear()
        if self.close_error is not None:
            raise self.close_error


class QdrantSession(ClosingSession):
    """Hold the same on-disk Qdrant lock as agent memory, without any LM."""
    def __init__(self, config, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        self.client = QdrantClient(path=str(config.memory_dir / "mem0" / "qdrant"))
        if not self.client.collection_exists("facts"):
            self.client.create_collection(
                "facts", vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
            )
        existing, _ = self.client.scroll("facts", limit=10)
        self.previous_facts = [point.payload["fact"] for point in existing]
        self.client.upsert("facts", points=[models.PointStruct(
            id=self.number, vector=[1.0, 0.0], payload={"fact": f"session {self.number}"},
        )])

    def close(self):
        self.client.close()
        super().close()


@pytest.fixture
def qdrant_sessions():
    sessions = []
    yield sessions
    # Release handles even if the lifecycle regression fails on an old runner.
    for session in sessions:
        session.client.close()


def archived_facts(memory_out):
    client = QdrantClient(path=str(memory_out / "mem0" / "qdrant"))
    try:
        points, _ = client.scroll("facts", limit=10)
        return [point.payload["fact"] for point in points]
    finally:
        client.close()


def test_sessions_close_before_reopening_shared_memory_and_archiving(tmp_path, qdrant_sessions):
    events = []
    memory_out = tmp_path / "archived.memory"

    def make_session(config):
        assert all(session.closed for session in qdrant_sessions)
        session = QdrantSession(config, len(qdrant_sessions) + 1, events)
        qdrant_sessions.append(session)
        return session

    record = runner.converse(
        persona(2), make_session, finished_user(2), workdir=tmp_path, memory_out=memory_out,
    )

    assert record.error is None
    assert events == [
        ("open", 1), ("send", 1), ("snapshot", 1), ("close", 1),
        ("open", 2), ("send", 2), ("snapshot", 2), ("close", 2),
    ]
    assert qdrant_sessions[1].previous_facts == ["session 1"]
    assert all(session.close_calls == 1 for session in qdrant_sessions)
    assert all(session.ending == "goal_met" for session in record.sessions)
    assert [session.transcript for session in record.sessions] == [[
        {"type": "user", "content": "Remember this."},
        {"type": "assistant", "content": "Done."},
    ]] * 2
    assert archived_facts(memory_out) == ["session 1", "session 2"]
    assert not qdrant_sessions[0].config.memory_dir.parent.exists()


def test_send_error_is_recorded_and_qdrant_is_closed_before_archive(tmp_path, qdrant_sessions):
    memory_out = tmp_path / "failed.memory"

    def make_session(config):
        session = QdrantSession(config, send_error=RuntimeError("send failed"))
        qdrant_sessions.append(session)
        return session

    record = runner.converse(
        persona(2), make_session, finished_user(), workdir=tmp_path, memory_out=memory_out,
    )

    assert "RuntimeError: send failed" in record.error
    assert len(record.sessions) == 1
    assert record.sessions[0].ending == "agent_error"
    assert record.sessions[0].transcript == [{"type": "user", "content": "Remember this."}]
    assert qdrant_sessions[0].closed and qdrant_sessions[0].close_calls == 1
    assert archived_facts(memory_out) == ["session 1"]
    assert not qdrant_sessions[0].config.memory_dir.parent.exists()


def test_session_without_close_remains_supported(tmp_path):
    record = runner.converse(
        persona(), SessionWithoutClose, finished_user(), workdir=tmp_path,
    )

    assert record.error is None
    assert record.sessions[0].ending == "goal_met"
    assert record.sessions[0].agent_replies == ["Done."]
    assert list(tmp_path.iterdir()) == []


def test_archive_failure_still_removes_temporary_root(tmp_path, monkeypatch):
    sessions = []

    def make_session(config):
        session = ClosingSession(config)
        sessions.append(session)
        return session

    def fail_archive(source, destination):
        assert sessions[0].closed
        assert Path(source).exists()
        raise OSError("archive failed")

    monkeypatch.setattr(runner.shutil, "copytree", fail_archive)
    with pytest.raises(OSError, match="archive failed"):
        runner.converse(
            persona(), make_session, finished_user(), workdir=tmp_path,
            memory_out=tmp_path / "archive.memory",
        )

    assert sessions[0].close_calls == 1
    assert not sessions[0].config.memory_dir.parent.exists()


@pytest.mark.parametrize("send_error", [None, RuntimeError("send failed")])
def test_close_error_is_recorded_without_losing_send_error(tmp_path, send_error):
    sessions = []

    def make_session(config):
        session = ClosingSession(config, send_error=send_error, close_error=OSError("close failed"))
        sessions.append(session)
        return session

    record = runner.converse(persona(2), make_session, finished_user(), workdir=tmp_path)

    assert "OSError: close failed" in record.error
    if send_error is not None:
        assert "RuntimeError: send failed" in record.error
    assert len(record.sessions) == 1
    assert record.sessions[0].ending == "agent_error"
    assert record.sessions[0].transcript[0] == {"type": "user", "content": "Remember this."}
    assert sessions[0].close_calls == 1
    assert not sessions[0].config.memory_dir.parent.exists()


@pytest.mark.parametrize("error_type", [NotImplementedError, BudgetExceeded])
def test_fatal_agent_error_still_closes_session_and_propagates(tmp_path, error_type):
    sessions = []

    def make_session(config):
        session = ClosingSession(config, send_error=error_type("stop evaluation"))
        sessions.append(session)
        return session

    with pytest.raises(error_type, match="stop evaluation"):
        runner.converse(persona(), make_session, finished_user(), workdir=tmp_path)

    assert sessions[0].close_calls == 1
    assert sessions[0].events[-2:] == [("snapshot", 1), ("close", 1)]
    assert not sessions[0].config.memory_dir.parent.exists()
