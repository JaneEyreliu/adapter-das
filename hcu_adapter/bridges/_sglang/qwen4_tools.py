# SPDX-License-Identifier: Apache-2.0
# Adapted from Qwen/Qwen4-35B-A3B (c93e56b) and sgl-project/sglang (5a035f7).
# Use SGLang's incremental scanner and event ordering with the checkpoint's
# parameter decoder and the release branches' tool-call interfaces.
"""SGLang parser for Qwen4's XML tool calls.

Only SGLang's detector base and result types are required. Tool definitions may
be SGLang/Pydantic objects or ordinary dictionaries (JSON Schema).
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, NamedTuple

from sglang.srt.function_call.base_format_detector import BaseFormatDetector
from sglang.srt.function_call.core_types import StreamingParseResult, ToolCallItem

logger = logging.getLogger(__name__)

TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"

# The call grammar is the one the Qwen4 checkpoint ships in encoding_qwen4.py /
# qwen4_detector.py: markers count only on their own line, so the same markers
# inside a parameter value stay part of the value. It is read by a scanner
# rather than the checkpoint's regex, which backtracks cubically on repeated
# unclosed function lines.
_FUNCTION_HEADERS = ("\n<function=", "\r\n<function=")
_MAX_HEADER_LEN = max(len(header) for header in _FUNCTION_HEADERS)
_CALL_END_RE = re.compile(rf"</function>\r?\n{re.escape(TOOL_CALL_CLOSE)}")
# Characters of the body kept so closing lines split across chunks are found.
_CALL_END_OVERLAP = len("</function>\r\n") + len(TOOL_CALL_CLOSE) - 1

_ARG_RE = re.compile(
    r"(?:^|\r?\n)<parameter=(?P<key>.*?)>\r?\n"
    r"(?P<value>.*?)\r?\n</parameter>",
    re.DOTALL,
)


class _Block(NamedTuple):
    """A ``<tool_call>`` block; ``body`` is None when the output ends inside it."""

    name_line: str
    body: str | None


def _get(value: Any, key: str, default: Any = None) -> Any:
    return (
        value.get(key, default)
        if isinstance(value, dict)
        else getattr(value, key, default)
    )


def _schema_type(schema: Any) -> str | None:
    """Small JSON-Schema type inference; enough for OpenAI tool parameters."""
    if not isinstance(schema, dict):
        return None
    direct = schema.get("type")
    if isinstance(direct, str):
        return direct.lower()
    if isinstance(direct, list):
        return next((str(item).lower() for item in direct if item != "null"), "null")
    for union_key in ("anyOf", "oneOf"):
        choices = schema.get(union_key)
        if isinstance(choices, list):
            types = [_schema_type(choice) for choice in choices]
            return next((item for item in types if item and item != "null"), None)
    if "properties" in schema:
        return "object"
    if "items" in schema:
        return "array"
    if isinstance(schema.get("enum"), list):
        values = [item for item in schema["enum"] if item is not None]
        if not values:
            return "null"
        if all(isinstance(item, str) for item in values):
            return "string"
        if all(isinstance(item, bool) for item in values):
            return "boolean"
        if all(isinstance(item, int) and not isinstance(item, bool) for item in values):
            return "integer"
        if all(
            isinstance(item, (int, float)) and not isinstance(item, bool)
            for item in values
        ):
            return "number"
    return None


def _decode_value(raw: str, schema: Any = None) -> Any:
    kind = _schema_type(schema)
    if kind == "string":
        return raw
    try:
        value = json.loads(raw)
    except (json.JSONDecodeError, TypeError, ValueError):
        return raw
    if kind == "integer":
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        return raw
    if kind == "number":
        return (
            value
            if isinstance(value, (int, float)) and not isinstance(value, bool)
            else raw
        )
    if kind == "boolean":
        return value if isinstance(value, bool) else raw
    if kind == "object":
        return value if isinstance(value, dict) else raw
    if kind == "array":
        return value if isinstance(value, list) else raw
    if kind == "null":
        return None if value is None else raw
    return value


def _properties(function_name: str, tools: list[Any] | None) -> dict[str, Any]:
    for tool in tools or []:
        if _get(tool, "type") != "function":
            continue
        function = _get(tool, "function")
        if _get(function, "name") != function_name:
            continue
        parameters = _get(function, "parameters", {}) or {}
        properties = _get(parameters, "properties", {}) or {}
        return properties if isinstance(properties, dict) else {}
    return {}


def _decode_call(name: str, body: str, tools: list[Any]) -> dict[str, Any] | None:
    body = body.replace("\r\n", "\n")
    name = name.strip()
    if not name:
        return None
    schemas = _properties(name, tools)
    arguments = {
        match.group("key"): _decode_value(
            match.group("value"), schemas.get(match.group("key"))
        )
        for match in _ARG_RE.finditer(body)
    }
    return {"name": name, "arguments": arguments}


class _CallScanner:
    """Splits generated text into content and ``<tool_call>`` blocks.

    Each character is read once: content is released as it arrives, and the
    text of a block is collected in pieces until its closing lines arrive.
    """

    def __init__(self):
        # Text not settled yet: a possible start of <tool_call>, of the
        # function line after it, or of a call's closing lines.
        self._held = ""
        # Pieces of the block being read; None outside a block.
        self._parts: list[str] | None = None
        self._name_line: str | None = None

    @staticmethod
    def _function_name_start(data: str, start: int) -> int | None:
        """Where the function name starts when a function line follows
        ``<tool_call>``; -1 when one does not, None when more text decides."""
        for header in _FUNCTION_HEADERS:
            if data.startswith(header, start):
                return start + len(header)
        if len(data) - start < _MAX_HEADER_LEN:
            rest = data[start:]
            if any(header.startswith(rest) for header in _FUNCTION_HEADERS):
                return None
        return -1

    @staticmethod
    def _partial_open_len(data: str, start: int) -> int:
        for size in range(min(len(TOOL_CALL_OPEN) - 1, len(data) - start), 0, -1):
            if data.endswith(TOOL_CALL_OPEN[:size]):
                return size
        return 0

    def feed(self, text: str) -> list[str | _Block]:
        events: list[str | _Block] = []
        data = self._held + text
        self._held = ""
        pos = 0
        while True:
            if self._parts is None:
                open_pos = data.find(TOOL_CALL_OPEN, pos)
                if open_pos < 0:
                    end = len(data) - self._partial_open_len(data, pos)
                    if end > pos:
                        events.append(data[pos:end])
                    self._held = data[end:]
                    return events
                if open_pos > pos:
                    events.append(data[pos:open_pos])
                name_start = self._function_name_start(
                    data, open_pos + len(TOOL_CALL_OPEN)
                )
                if name_start is None:
                    self._held = data[open_pos:]
                    return events
                if name_start < 0:
                    # Not followed by a function line: the tag is ordinary text.
                    events.append(TOOL_CALL_OPEN)
                    pos = open_pos + len(TOOL_CALL_OPEN)
                    continue
                self._parts = []
                self._name_line = None
                pos = name_start
            if self._name_line is None:
                newline = data.find("\n", pos)
                if newline < 0:
                    self._parts.append(data[pos:])
                    return events
                self._parts.append(data[pos:newline])
                self._name_line = "".join(self._parts)
                self._parts = []
                pos = newline + 1
            call_end = _CALL_END_RE.search(data, pos)
            if call_end is None:
                # The end of the body may be the start of the closing lines.
                settled = max(pos, len(data) - _CALL_END_OVERLAP)
                self._parts.append(data[pos:settled])
                self._held = data[settled:]
                return events
            self._parts.append(data[pos : call_end.start()])
            events.append(_Block(self._name_line, "".join(self._parts)))
            self._parts = None
            pos = call_end.end()

    def finish(self) -> list[str | _Block]:
        """End of the output: what is still held is content, unless a call was
        opened, which is then a block without a body."""
        events: list[str | _Block] = []
        if self._parts is not None or self._held.startswith(TOOL_CALL_OPEN):
            events.append(_Block(self._name_line or "", None))
        elif self._held:
            events.append(self._held)
        self._held = ""
        self._parts = None
        return events


class Qwen4Detector(BaseFormatDetector):
    """Parse Qwen4 calls without losing the surrounding assistant text."""

    def __init__(self):
        super().__init__()
        self.bot_token = TOOL_CALL_OPEN
        self.eot_token = TOOL_CALL_CLOSE
        self._scanner = _CallScanner()
        self._after_block = False
        self._held_space: list[str] = []

    def has_tool_call(self, text: str) -> bool:
        return TOOL_CALL_OPEN in text

    def detect_and_parse(self, text: str, tools: list[Any]) -> StreamingParseResult:
        stream = type(self)()
        return self._merge(
            [*stream.parse_streaming_segments(text, tools), stream.finish(tools)]
        )

    def _content(self, text: str) -> str:
        if not self._after_block:
            return text
        if not text or text.isspace():
            self._held_space.append(text)
            return ""
        text = "".join(self._held_space) + text
        self._held_space = []
        self._after_block = False
        return text

    def _call(self, block: _Block, tools: list[Any]) -> ToolCallItem | None:
        self._after_block = True
        self._held_space = []
        if block.body is None:
            # These hosts have no ToolCallParseError reporting interface.
            logger.warning("Qwen4 stream ended inside an incomplete tool call")
            return None
        name_line = block.name_line.removesuffix("\r")
        if not name_line.endswith(">"):
            return None
        call = _decode_call(name_line[:-1], block.body, tools)
        if call is None:
            return None
        self.current_tool_id += 1
        item = ToolCallItem(
            tool_index=self.current_tool_id,
            name=call["name"],
            parameters=json.dumps(call["arguments"], ensure_ascii=False),
        )
        self.prev_tool_call_arr.append(call)
        self.streamed_args_for_tool.append(item.parameters)
        return item

    def _results(
        self, events: list[str | _Block], tools: list[Any]
    ) -> list[StreamingParseResult]:
        """Results in generation order; each is sent text first, then calls."""
        results: list[tuple[list[str], list[ToolCallItem]]] = [([], [])]
        for event in events:
            if isinstance(event, _Block):
                call = self._call(event, tools)
                if call is not None:
                    results[-1][1].append(call)
                continue
            text = self._content(event)
            if text:
                if results[-1][1]:
                    results.append(([], []))
                results[-1][0].append(text)
        return [
            StreamingParseResult(normal_text="".join(texts), calls=calls)
            for texts, calls in results
        ]

    def parse_streaming_segments(
        self, new_text: str, tools: list[Any]
    ) -> list[StreamingParseResult]:
        return self._results(self._scanner.feed(new_text), tools)

    @staticmethod
    def _merge(results: list[StreamingParseResult]) -> StreamingParseResult:
        return StreamingParseResult(
            normal_text="".join(result.normal_text for result in results),
            calls=[call for result in results for call in result.calls],
        )

    def parse_streaming_increment(
        self, new_text: str, tools: list[Any]
    ) -> StreamingParseResult:
        # SGLang 0.5.22 consumes one (text, calls) pair per input chunk.
        return self._merge(self.parse_streaming_segments(new_text, tools))

    def finish(self, tools: list[Any]) -> StreamingParseResult:
        result = self._results(self._scanner.finish(), tools)[0]
        self._held_space = []
        return result

    def supports_structural_tag(self) -> bool:
        return False

    def parses_required_natively(self) -> bool:
        return True

    def structure_info(self):
        raise NotImplementedError(
            "Qwen4 dynamic function/parameter tags use native parsing"
        )
