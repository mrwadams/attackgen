"""Cleaning helpers for raw LLM responses."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator

_OPEN_TAG = "<think>"
_CLOSE_TAG = "</think>"
_MAX_PARTIAL = max(len(_OPEN_TAG), len(_CLOSE_TAG)) - 1
_OUTER_FENCE = re.compile(
    r"```(?P<lang>markdown|md)?[ \t]*\n(?P<body>.*?)\n?```", re.DOTALL | re.IGNORECASE
)
_FENCE_LINE = re.compile(r"^\s*```", re.MULTILINE)
_MARKDOWN_OPENER = re.compile(r"^\s*```(markdown|md)[ \t]*$", re.MULTILINE | re.IGNORECASE)


class Reasoning(str):
    """A streamed reasoning delta, kept apart from the reply text.

    ``core.llm.call_llm_stream`` yields LiteLLM's ``delta.reasoning_content`` as
    this type rather than wrapping it in ``<think>`` text, so reasoning that
    resumes mid-reply never splits a heading or table row.
    :func:`stream_filter_thinking` drops it and :func:`clean_stream_response`
    collects it.
    """


def stream_filter_thinking(deltas: Iterable[str]) -> Iterator[str]:
    """Yield text deltas with ``<think>...</think>`` regions suppressed.

    Holds back up to ``len("</think>")-1`` trailing characters at any time so
    that a tag prefix spanning two chunks doesn't leak before we can decide
    whether it's the start of a tag. :class:`Reasoning` chunks are dropped. The
    caller is responsible for capturing the raw stream separately if it needs
    the unfiltered chunks, and runs :func:`clean_stream_response` on them for
    the final cleaned + thinking pair.
    """
    buf = ""
    inside = False
    for delta in deltas:
        if isinstance(delta, Reasoning):
            continue
        buf += delta
        while True:
            if inside:
                close_at = buf.find(_CLOSE_TAG)
                if close_at == -1:
                    # Keep enough tail to recognise a future "</think>".
                    if len(buf) > _MAX_PARTIAL:
                        buf = buf[-_MAX_PARTIAL:]
                    break
                buf = buf[close_at + len(_CLOSE_TAG):]
                inside = False
                continue
            open_at = buf.find(_OPEN_TAG)
            if open_at == -1:
                # Yield everything except a possible partial-tag tail.
                if len(buf) > _MAX_PARTIAL:
                    yield buf[:-_MAX_PARTIAL]
                    buf = buf[-_MAX_PARTIAL:]
                break
            if open_at > 0:
                yield buf[:open_at]
            buf = buf[open_at + len(_OPEN_TAG):]
            inside = True
    if not inside and buf:
        yield buf


def clean_model_response(
    text: str, reasoning: str | None = None
) -> tuple[str | None, str]:
    """Pull out all ``<think>...</think>`` reasoning blocks and strip an outer Markdown fence.

    A ``<think>`` block that is never closed (a reasoning stream cut off
    mid-thought) counts too: everything after the open tag is thinking, the
    same way :func:`stream_filter_thinking` suppresses it live, so reasoning
    hidden while streaming does not reappear in the final text.

    Some reasoning models wrap their chain-of-thought in ``<think>`` tags (or
    emit multiple reasoning blocks); we join every non-empty block so pages can
    show the full reasoning in an expander while keeping the main scenario clean.

    A fence is removed only when it wraps the whole reply. A ```` ```markdown ````
    or ```` ```md ```` wrapper is removed, keeping any code blocks inside it,
    unless another Markdown fence opens inside it. A bare ```` ``` ```` wrapper is removed only when no other fence line is
    inside it, since a reply that opens and closes with separate code blocks
    looks the same at its ends. A wrapper with any other language, such as
    ```` ```powershell ````, is a deliberate code block and stays. Fences inside
    the text are never touched.

    ``reasoning`` is a provider's separately reported reasoning. It is used
    only when ``text`` holds no non-empty ``<think>`` block, so a provider that
    sends both is not shown the same reasoning twice.

    Returns ``(thinking_or_None, cleaned)``.
    """
    raw_blocks: list[str] = []
    cleaned_parts: list[str] = []
    pos = 0
    while True:
        open_at = text.find(_OPEN_TAG, pos)
        if open_at == -1:
            cleaned_parts.append(text[pos:])
            break
        cleaned_parts.append(text[pos:open_at])
        close_at = text.find(_CLOSE_TAG, open_at + len(_OPEN_TAG))
        if close_at == -1:
            # Unterminated block: the rest of the reply is reasoning.
            raw_blocks.append(text[open_at + len(_OPEN_TAG):])
            break
        raw_blocks.append(text[open_at + len(_OPEN_TAG):close_at])
        pos = close_at + len(_CLOSE_TAG)
    blocks = [block.strip() for block in raw_blocks if block.strip()]
    if blocks:
        thinking = "\n\n".join(blocks)
    else:
        thinking = reasoning.strip() if reasoning and reasoning.strip() else None
    cleaned = "".join(cleaned_parts).strip()
    outer = _OUTER_FENCE.fullmatch(cleaned)
    if outer and (
        not _FENCE_LINE.search(outer["body"])
        or (outer["lang"] and not _MARKDOWN_OPENER.search(outer["body"]))
    ):
        cleaned = outer["body"].strip()
    return thinking, cleaned


def clean_stream_response(chunks: Iterable[str]) -> tuple[str | None, str]:
    """:func:`clean_model_response` for the chunks of ``call_llm_stream``.

    Joins the :class:`Reasoning` chunks and the reply chunks separately, so the
    reply reads exactly as the provider sent it. Reasoning that resumes after
    reply text starts a new paragraph.
    """
    runs: list[str] = []
    text: list[str] = []
    in_reasoning = False
    for chunk in chunks:
        if isinstance(chunk, Reasoning):
            if in_reasoning:
                runs[-1] += chunk
            else:
                runs.append(str(chunk))
            in_reasoning = True
        else:
            text.append(chunk)
            in_reasoning = False
    return clean_model_response(
        "".join(text), "\n\n".join(run.strip() for run in runs if run.strip())
    )
