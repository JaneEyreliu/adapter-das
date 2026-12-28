# Copyright 2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
# Adapted from sgl-project/sglang 3529043266d40a137ab6b031a0f20283f031e430.
# Extracted the detector and import its base and result type from the host.
from sglang.srt.parser.reasoning_parser import (
    BaseReasoningFormatDetector,
    StreamingParseResult,
)


class Qwen4ReasoningDetector(BaseReasoningFormatDetector):
    """Reasoning of Qwen4: the prompt opens the think block and ``</think>`` closes it.

    The generation prompt ends with ``<think>``, or with ``<think></think>`` when
    thinking is off, so the output never opens a block itself: with thinking off
    all of it is the answer, and with thinking on only ``</think>`` ends the
    reasoning. A ``<think>`` or ``<tool_call>`` written inside either part is text.
    """

    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = False,
        continue_final_message: bool = False,
        previous_content: str = "",
        force_nonempty_content: bool = False,
    ):
        super().__init__(
            "<think>",
            "</think>",
            think_excluded_tokens=[
                "<tool_call>",
                "</tool_call>",
                "<|im_end|>",
                "<|endoftext|>",
            ],
            force_reasoning=force_reasoning,
            stream_reasoning=stream_reasoning,
            continue_final_message=continue_final_message,
            previous_content=previous_content,
            thinks_internally=True,
            reasoning_default="enable_thinking",
            force_nonempty_content=force_nonempty_content,
        )
        # A continued assistant message never reopens the block either.
        self._in_reasoning = force_reasoning and (
            self.think_end_token not in self.previous_content
        )
        # An echoed opening token is dropped only at the very start of the output.
        self._at_output_start = not self.previous_content

    def _detect_and_parse_impl(self, text: str) -> StreamingParseResult:
        if not self._in_reasoning:
            return StreamingParseResult(normal_text=text)
        if self._at_output_start:
            text = text.removeprefix(self.think_start_token)
        reasoning_text, _, normal_text = text.partition(self.think_end_token)
        return StreamingParseResult(
            reasoning_text=reasoning_text, normal_text=normal_text
        )

    def _strip_leading_think_start(self, text: str) -> str:
        return text

    def _parse_streaming_increment_impl(self, new_text: str) -> StreamingParseResult:
        if not self._in_reasoning:
            return StreamingParseResult(normal_text=new_text)
        current_text = self._buffer + new_text
        if self._at_output_start:
            if (
                self.think_start_token.startswith(current_text)
                and current_text != self.think_start_token
            ):
                self._buffer = current_text
                return StreamingParseResult()
            current_text = current_text.removeprefix(self.think_start_token)
            self._at_output_start = False

        reasoning_text, end_token, normal_text = current_text.partition(
            self.think_end_token
        )
        if end_token:
            self._buffer = ""
            self._in_reasoning = False
            return StreamingParseResult(
                reasoning_text=reasoning_text, normal_text=normal_text
            )
        if not self.stream_reasoning:
            self._buffer = current_text
            return StreamingParseResult()
        holdback = self._ends_with_partial_token(current_text, self.think_end_token)
        self._buffer = current_text[len(current_text) - holdback :]
        return StreamingParseResult(
            reasoning_text=current_text[: len(current_text) - holdback]
        )
