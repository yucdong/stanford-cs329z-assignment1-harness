"""Course-provided data types shared by your code and our tests.

You may add your own types anywhere in the package. The ones below are the
types that cross the boundary in ``cs329z_hw1/adapters.py``, so use them as they
are (do not rename fields).

Two kinds of type appear here. A ``TypedDict`` (Email, SearchResult,
DocWindow) is a plain dict with named keys: read ``email["subject"]``, not
``email.subject``. A ``dataclass`` (ToolSpec, ToolCall, ToolResult,
AgentConfig, AgentResult, and the rest) is an object with attributes.
"""

from __future__ import annotations

from collections import UserDict, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Optional, TypedDict

import cs329z_hw1
from cs329z_hw1 import tokenizer


Message = dict  # {"role": "system" | "user" | "assistant", "content": str}

# Every model the tests hand you has this shape: a list of messages in, the
# reply text out. ``cs329z_hw1.llm.LM`` and ``ScriptedLM`` are both one of
# these. There is no tool-calling or structured-output feature behind it.
LMCallable = Callable[[list[Message]], str]


class Email(TypedDict):
    """One email from data/emails/emails.jsonl, as a plain dict:
    email["subject"], email["from"], email["to"]."""

    id: str  # "em-00001"
    thread_id: str  # "th-00001"
    reply_to: Optional[str]  # id of the email this one replies to, or None
    # "from" is also a key (it is a Python keyword, so it cannot be declared here).
    to: list[str]
    date: str  # ISO 8601, UTC, e.g. "2001-05-14T23:39:00Z"
    subject: str
    body: str

class Index(UserDict):
    # store [term -> dict[docid, count]] for each token
    def __init__(self, docs: list[str]):
        self.document_count = len(docs)
        self.next_doc_id = len(docs)
        self.document_lengths = dict[int, int]()
        super().__init__()
        for idx, doc in enumerate(docs):
            tokens = tokenizer.tokenize(doc)
            self.document_lengths[idx] = len(tokens)
            for token in tokens:
                if token not in self.data:
                    self.data[token] = defaultdict[int, int](int)
                self.data[token][idx] += 1
        self.avg_doc_len = sum(self.document_lengths.values()) / self.document_count if self.document_count > 0 else 0

    def add_document(self, doc: str) -> int:
        tokens = tokenizer.tokenize(doc)
        doc_id = self.next_doc_id
        self.document_lengths[doc_id] = len(tokens)
        for token in tokens:
            if token not in self.data:
                self.data[token] = defaultdict(int)
            self.data[token][doc_id] += 1
        self.document_count += 1
        self.avg_doc_len = sum(self.document_lengths.values()) / self.document_count if self.document_count > 0 else 0
        self.next_doc_id = max(self.document_lengths.keys(), default=-1) + 1
        return doc_id

    def __missing__(self, key: str):
        return defaultdict(int)

# ---------------------------------------------------------------- tools ----

Status = Literal["ok", "unknown_tool", "invalid_args", "tool_error", "denied"]

@dataclass
class ToolSpec:
    """Everything the registry stores about one tool."""

    name: str
    description: str
    parameters: dict  # JSON Schema object describing the arguments
    fn: Callable[..., Any]  # called as fn(**args); its return value is str()-ed
    read_only: bool = False


@dataclass
class ToolCall:
    name: str
    args: dict = field(default_factory=dict)


@dataclass
class ToolResult:
    status: Status
    content: str

class ToolException(Exception):
    def __init__(self, status: Status, message: str = ""):
        self.status = status
        self.message = message
        super().__init__(message)
class ToolRegistry:
    def __init__(self, tools: list[ToolSpec]):
      self.tools = dict((tool.name, tool) for tool in tools)

    def schemas(self) -> list[dict]:
      return [{"name": name, "description": spec.description, "parameters": spec.parameters} for name, spec in self.tools.items()]
    
    def validate(self, name: str, args: dict) -> ToolResult | None:
      if name not in self.tools:
          return ToolResult(status="unknown_tool", content=f"tool {name} not in registry")
      spec = self.tools[name]
      schema = spec.parameters
      from jsonschema import validate as json_validate, ValidationError
      try:
          json_validate(instance=args, schema=schema)
      except ValidationError as e:
          return ToolResult(status="invalid_args", content=str(e))
      return None

    def execute(self, name: str, args: dict) -> ToolResult:
      validate_result = self.validate(name, args)
      if validate_result is None:
         try:
             result = self.tools[name].fn(**args)
             return ToolResult(status="ok", content=str(result))
         except ToolException as te:
             return ToolResult(status=te.status, content=str(te))
         except Exception as e:
             return ToolResult(status="tool_error", content=str(e))
      else:
         return validate_result
      
    def get_tool_spec(self, name):
        return self.tools.get(name)

@dataclass
class ParsedResponse:
    """What parse_response extracts from one model reply."""

    text: str
    tool_call: Optional[ToolCall] = None
    error: Optional[str] = None


# ---------------------------------------------------------------- agent ----

# Why a call to the agent stopped.
#   "done"          the model gave a final answer
#   "max_turns"     the model-call budget for this user message ran out
#   "token_budget"  the token budget for this user message ran out
#   "malformed"     too many consecutive malformed replies
#   "incomplete"    optional completion review failed or exhausted its retries
StopReason = Literal["done", "max_turns", "token_budget", "malformed", "incomplete"]


@dataclass
class AgentResult:
    text: str  # what the user is shown
    status: StopReason
    transcript: list[dict]  # a copy of the whole session transcript so far (see below)


# The transcript is an append-only list of event dicts. It is a log, not the
# model's context: compaction changes what you send to the model and never
# removes events from the transcript. Our tests read these event types:
#
#   {"type": "user",        "content": str}
#   {"type": "assistant",   "content": str}               # raw model reply
#   {"type": "tool_call",   "name": str, "args": dict}
#   {"type": "tool_result", "name": str, "status": Status, "content": str}
#
# "content" of a tool_result is exactly the ToolResult.content you showed the
# model. A reply that could not be parsed produces an "assistant" event and
# then a {"type": "error", "content": str} event holding the message you sent
# back. You may append events of other types (for example "compaction"); the
# tests ignore types they do not know.


@dataclass
class Approval:
    approved: bool
    reason: str = ""


@dataclass
class AgentConfig:
    """Settings the tests pass to run_agent_session. Your agent must honor
    every field that the problems you have implemented so far define."""

    # Problem (agent_loop)
    max_turns: int = 20  # model calls allowed per user message
    max_malformed: int = 3  # max consecutive malformed replies
    token_budget: int = 400_000  # tokens allowed per user message
    # Problem (compaction)
    context_budget: int = 16_000  # max tokens in any one LM call's messages
    # Problem (memory)
    memory_dir: Optional[Path] = None  # where persistent memory lives
    # Problem (interactive)
    mode: Literal["confirm", "auto"] = "auto"
    user: Any = None  # a cs329z_hw1.user.UserIO, or None for no human
    # Problem (guardrails)
    deny_rules: tuple[str, ...] = ()  # regexes over the run_terminal command
    # A second model for calls that are not the agent's own turns
    # (summaries for compaction, the LLM calls inside your Part 1 tools).
    # None means "use the agent's model" for summaries and tool calls;
    # completion review requires an explicit auxiliary model.
    aux_lm: Any = None
    # Terminal workspace directory; None means the sandbox default.
    workspace: Optional[Path] = None
    # Seconds a run_terminal command may run; pass it to sandbox.run_terminal.
    terminal_timeout: float = 10.0
    # Review final-answer candidates by default. Requires an explicit aux_lm;
    # review input/output tokens count toward token_budget, but not max_turns.
    completion_check: bool = True
    max_completion_retries: int = 2  # extra attempts to finish after review


# ------------------------------------------------------------- retrieval ---


class SearchResult(TypedDict):
    doc_id: str
    title: str
    snippet: str


class DocWindow(TypedDict):
    doc_id: str
    start_line: int  # 1-based line number of the first line in `text`
    end_line: int  # 1-based line number of the last line in `text`
    total_lines: int
    text: str
