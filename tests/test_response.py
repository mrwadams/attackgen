"""Tests for `core.response.clean_model_response` and `stream_filter_thinking`."""

from __future__ import annotations

from core.response import clean_model_response, stream_filter_thinking


def _filter(*deltas: str) -> str:
    """Run the streaming filter over the given deltas and join the output."""
    return "".join(stream_filter_thinking(deltas))


def test_returns_text_unchanged_when_no_think_or_fences() -> None:
    text = "# Scenario\n\nA tabletop exercise."
    thinking, cleaned = clean_model_response(text)
    assert thinking is None
    assert cleaned == text


def test_extracts_single_think_block() -> None:
    text = "<think>plan the response</think>\n\n# Scenario\n\nBody."
    thinking, cleaned = clean_model_response(text)
    assert thinking == "plan the response"
    assert cleaned == "# Scenario\n\nBody."


def test_strips_multiline_think_block() -> None:
    text = "<think>\nstep 1\nstep 2\n</think>\nfinal answer"
    thinking, cleaned = clean_model_response(text)
    assert thinking == "step 1\nstep 2"
    assert cleaned == "final answer"


def test_strips_outer_markdown_code_fence() -> None:
    text = "```markdown\n# Scenario\n\nBody.\n```"
    thinking, cleaned = clean_model_response(text)
    assert thinking is None
    assert "```" not in cleaned
    assert cleaned.startswith("# Scenario")


def test_strips_bare_code_fence() -> None:
    text = "```\n# Scenario\n```"
    _, cleaned = clean_model_response(text)
    assert cleaned == "# Scenario"


def test_handles_think_block_and_fences_together() -> None:
    text = "<think>reasoning</think>\n```markdown\n# Title\n```"
    thinking, cleaned = clean_model_response(text)
    assert thinking == "reasoning"
    assert "```" not in cleaned
    assert cleaned.startswith("# Title")


def test_keeps_code_blocks_inside_the_text() -> None:
    # Issue #167: inner fences used to be removed while their content stayed.
    text = (
        "# Scenario\n\nIntro\n\n```powershell\nGet-Thing -x 1\n```\n\n"
        "More text\n\n```\nlog line\n```"
    )
    _, cleaned = clean_model_response(text)
    assert cleaned == text


def test_keeps_separate_bare_blocks_at_both_ends() -> None:
    # Opens and closes with a fence, but they belong to two different blocks.
    text = "```\nfirst log\n```\n\nProse between.\n\n```\nsecond log\n```"
    _, cleaned = clean_model_response(text)
    assert cleaned == text


def test_keeps_a_reply_that_is_one_labelled_code_block() -> None:
    # An Assistant reply that is only a query is meant to stay a code block.
    text = "```powershell\nGet-WinEvent -LogName Security\n```"
    _, cleaned = clean_model_response(text)
    assert cleaned == text


def test_strips_markdown_wrapper_and_keeps_its_code_blocks() -> None:
    inner = "# Scenario\n\n```powershell\nGet-Thing -x 1\n```\n\nMore text."
    for label in ("markdown", "md", "Markdown"):
        _, cleaned = clean_model_response(f"```{label}\n{inner}\n```")
        assert cleaned == inner


def test_keeps_separate_markdown_blocks_at_both_ends() -> None:
    text = "```markdown\nv1 inject\n```\n\nOr:\n\n```markdown\nv2 inject\n```"
    _, cleaned = clean_model_response(text)
    assert cleaned == text


def test_returns_empty_cleaned_for_only_think_block() -> None:
    text = "<think>only thinking, no answer</think>"
    thinking, cleaned = clean_model_response(text)
    assert thinking == "only thinking, no answer"
    assert cleaned == ""


def test_extracts_all_multiple_think_blocks() -> None:
    text = (
        "<think>first thought</think>\n\n# Scenario\n\n"
        "<think>\n  second thought\n</think>\n\nBody.\n"
        "<think>third thought</think>"
    )
    thinking, cleaned = clean_model_response(text)
    assert thinking == "first thought\n\nsecond thought\n\nthird thought"
    assert cleaned == "# Scenario\n\n\n\nBody."
    assert "<think>" not in cleaned
    assert "</think>" not in cleaned


def test_returns_none_for_empty_or_whitespace_think_blocks() -> None:
    text = "<think></think>\n<think>   \n\t </think>\n# Scenario"
    thinking, cleaned = clean_model_response(text)
    assert thinking is None
    assert cleaned == "# Scenario"


def test_ignores_empty_think_blocks_when_joining_non_empty_ones() -> None:
    text = "<think>   </think>Intro<think>real thought</think><think></think> end"
    thinking, cleaned = clean_model_response(text)
    assert thinking == "real thought"
    assert cleaned == "Intro end"


def test_extracts_unterminated_think_block_at_end_of_reply() -> None:
    # A reasoning stream cut off mid-thought: the streaming filter hides the
    # block live, so the final cleaned text must not bring it back.
    thinking, cleaned = clean_model_response("visible<think>secret never closed")
    assert thinking == "secret never closed"
    assert cleaned == "visible"


def test_returns_empty_cleaned_for_only_unterminated_think_block() -> None:
    thinking, cleaned = clean_model_response("<think>only reasoning, cut off")
    assert thinking == "only reasoning, cut off"
    assert cleaned == ""


def test_extracts_closed_and_unterminated_think_blocks_together() -> None:
    text = "<think>first thought</think># Scenario\n\nBody.<think>second, cut off"
    thinking, cleaned = clean_model_response(text)
    assert thinking == "first thought\n\nsecond, cut off"
    assert cleaned == "# Scenario\n\nBody."
    assert "<think>" not in cleaned


# ---------------------------------------------------------------------------
# stream_filter_thinking — the streaming counterpart that suppresses
# <think>...</think> regions across chunk boundaries.
# ---------------------------------------------------------------------------


def test_stream_passes_plain_text_unchanged() -> None:
    assert _filter("# Scenario\n\nA tabletop exercise.") == "# Scenario\n\nA tabletop exercise."


def test_stream_suppresses_think_block_with_surrounding_content() -> None:
    assert _filter("before<think>secret</think>after") == "beforeafter"


def test_stream_suppresses_tag_split_across_chunks() -> None:
    # The opening tag straddles two deltas; nothing inside it may leak.
    assert _filter("<thi", "nk>secret</think>visible") == "visible"


def test_stream_suppresses_close_tag_split_across_chunks() -> None:
    assert _filter("<think>secret</thi", "nk>visible") == "visible"


def test_stream_suppresses_multiple_think_blocks() -> None:
    assert _filter("<think>a</think>mid<think>b</think>end") == "midend"


def test_stream_does_not_swallow_stray_lessthan() -> None:
    # A literal "<" that never becomes a <think> tag must survive, even when
    # the buffer is long enough to trigger the partial-tag tail retention.
    text = "this is a < sign embedded in a reasonably long line of output"
    assert _filter(text) == text


def test_stream_drops_unterminated_think_block() -> None:
    # An opened-but-never-closed block emits nothing after the open tag.
    assert _filter("visible<think>secret never closed") == "visible"
