"""Split inline ``<think>`` reasoning from answer text incrementally."""

from __future__ import annotations

from dataclasses import dataclass, field, replace


THINK_OPEN_TAG = "<think>"
THINK_CLOSE_TAG = "</think>"
DEFAULT_PREFIX_LIMIT = 16 * 1024


@dataclass
class _MarkdownState:
    ticks: int = 0
    run: int = 0
    marker: str = ""
    run_marker: str = ""
    escaped: bool = False

    def finish_run(self) -> None:
        if not self.run:
            return
        if self.ticks == 0 and (self.run_marker == "`" or self.run >= 3):
            self.ticks, self.marker = self.run, self.run_marker
        elif self.marker == self.run_marker and (
            self.run == self.ticks or (self.ticks >= 3 and self.run >= self.ticks)
        ):
            self.ticks, self.marker = 0, ""
        self.run = 0

    def consume(self, char: str) -> bool:
        if self.escaped:
            self.escaped = False
            return True
        if char in ("`", "~"):
            if self.run and self.run_marker != char:
                self.finish_run()
            self.run_marker = char
            self.run += 1
            return True
        self.finish_run()
        if char == "\\" and self.ticks == 0:
            self.escaped = True
            return True
        return self.ticks != 0


@dataclass
class ThinkStreamSplitter:
    """One-stream parser; feed chunks and flush once when the stream closes."""

    prefix_limit: int = DEFAULT_PREFIX_LIMIT
    in_think: bool = False
    close_tag: str = ""
    pending: str = ""
    seen_marker: bool = False
    answer_prefix: str = ""
    answer_prefix_bytes: int = 0
    answer_reset: bool = False
    markdown: _MarkdownState = field(default_factory=_MarkdownState)

    def feed(self, chunk: str) -> tuple[str, str]:
        if not chunk:
            return "", ""
        self.pending += chunk
        think: list[str] = []
        answer: list[str] = []

        def write_answer(text: str) -> None:
            answer.append(text)
            for char in text:
                self.markdown.consume(char)
            if not self.seen_marker and self.answer_prefix_bytes < self.prefix_limit:
                prefix = []
                used = self.answer_prefix_bytes
                for char in text:
                    char_bytes = len(char.encode("utf-8"))
                    if used + char_bytes > self.prefix_limit:
                        break
                    prefix.append(char)
                    used += char_bytes
                self.answer_prefix += "".join(prefix)
                self.answer_prefix_bytes = used

        while True:
            if self.in_think:
                index = self.pending.find(self.close_tag)
                if index >= 0:
                    think.append(self.pending[:index])
                    self.pending = self.pending[index + len(self.close_tag) :]
                    self.in_think = False
                    continue
                safe, hold = _hold_back_partial_tag(self.pending, self.close_tag)
                think.append(safe)
                self.pending = hold
                return "".join(think), "".join(answer)

            index, size, closer, orphan = _find_think_marker(
                self.pending, replace(self.markdown), not self.seen_marker
            )
            if index >= 0:
                write_answer(self.pending[:index])
                self.pending = self.pending[index:]
                if size == 0:
                    return "".join(think), "".join(answer)
                self.pending = self.pending[size:]
                if orphan:
                    think.append(self.answer_prefix)
                    answer.clear()
                    self.answer_reset = True
                    self.markdown = _MarkdownState()
                else:
                    self.in_think = True
                    self.close_tag = closer
                self.seen_marker = True
                self.answer_prefix = ""
                self.answer_prefix_bytes = 0
                continue

            write_answer(self.pending)
            self.pending = ""
            return "".join(think), "".join(answer)

    def take_answer_reset(self) -> bool:
        reset = self.answer_reset
        self.answer_reset = False
        return reset

    def flush(self) -> tuple[str, str]:
        rest = self.pending
        self.pending = ""
        if not rest:
            return "", ""
        if self.in_think:
            return rest, ""
        return "", rest


def split_think_content(content: str) -> tuple[str, str]:
    splitter = ThinkStreamSplitter(prefix_limit=len(content.encode("utf-8")))
    reasoning, answer = splitter.feed(content)
    tail_reasoning, tail_answer = splitter.flush()
    return reasoning + tail_reasoning, answer + tail_answer


def strip_think_blocks(content: str) -> str:
    if not content:
        return ""
    _, answer = split_think_content(content)
    return answer.strip(" \n\r\t")


def _find_think_marker(
    text: str, markdown: _MarkdownState, allow_orphan: bool
) -> tuple[int, int, str, bool]:
    for index, char in enumerate(text):
        literal = markdown.consume(char)
        if char != "<" or literal:
            continue
        tail = text[index:]
        open_index, size, closer = _find_think_open(tail)
        if open_index == 0:
            return index, size, closer, False
        if not allow_orphan:
            continue
        prefix = "</think:"
        if prefix.startswith(tail):
            return index, 0, "", True
        if not tail.startswith(prefix):
            continue
        nonce = tail[len(prefix) :]
        length = 0
        while length < len(nonce) and length < 33 and _is_nonce_hex(nonce[length]):
            length += 1
        if length == len(nonce) and length <= 32:
            return index, 0, "", True
        if 6 <= length <= 32 and nonce[length] == ">":
            return index, len(prefix) + length + 1, "", True
    return -1, 0, "", False


def _find_think_open(text: str) -> tuple[int, int, str]:
    prefix = "<think"
    offset = 0
    while offset < len(text):
        index = text.find("<", offset)
        if index < 0:
            break
        tail = text[index:]
        if prefix.startswith(tail):
            return index, 0, ""
        if tail.startswith(THINK_OPEN_TAG):
            return index, len(THINK_OPEN_TAG), THINK_CLOSE_TAG
        nonce_prefix = prefix + ":"
        if tail.startswith(nonce_prefix):
            nonce = tail[len(nonce_prefix) :]
            length = 0
            while length < len(nonce) and length < 33 and _is_nonce_hex(nonce[length]):
                length += 1
            if length == len(nonce) and length <= 32:
                return index, 0, ""
            if 6 <= length <= 32 and nonce[length] == ">":
                return index, len(nonce_prefix) + length + 1, "</think:" + nonce[:length] + ">"
        offset = index + 1
    return -1, 0, ""


def _is_nonce_hex(char: str) -> bool:
    return char in "0123456789abcdefABCDEF"


def _hold_back_partial_tag(text: str, tag: str) -> tuple[str, str]:
    for size in range(min(len(tag) - 1, len(text)), 0, -1):
        if text.endswith(tag[:size]):
            return text[:-size], text[-size:]
    return text, ""
