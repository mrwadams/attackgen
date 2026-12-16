"""Deepened entry-point for the three scenario-generating pages.

Each scenario page owns its own widgets, prompt assembly and its own readiness
*requirements*. The shared control flow — readiness summary, generate button,
LLM call, response cleaning, result summary, downloads, result actions,
cross-page handoff and feedback widget — lives here. Page-specific behaviour
comes in via the ``build_messages`` callback and the ``requirements``/``setup``
readiness data; identity (session state keys, widget keys) comes in via
``page_id``.

Adding a new scenario page is now: write the widgets and prompt builder, then
``run_scenario_page(page_id=..., build_messages=..., download_name=...,
trace_name=..., trace_tags=..., capture_inputs=..., requirements=...,
setup=...)``.

Readiness is data, not a side effect: a page lists what it still needs, the
coordinator merges that with the shared Setup blockers, shows them all in one
summary and disables Generate until none remain — so a click is never spent
discovering a predictable validation error, and no model call can start from an
incomplete form.

A persisted :class:`core.result.Result` belongs to its page for the lifetime
of the session. It is not held in a widget key, so navigating to the Assistant
and back re-renders the same scenario, the same captured inputs and the same
stable filenames; the result also stays put when the form is edited, and only
an explicit Regenerate or Clear replaces or removes it.

Generation runs in phases, and only the *base* phase is allowed to fail the
run. Once the base scenario and its deterministic exports are persisted, the
optional purple-team narrative is enrichment: if it errors, is skipped, or
never finishes, the run still ends as a degraded success — everything already
produced stays on screen and downloadable, a notice explains what is missing,
and a focused **Retry purple-team narrative** action re-runs *only* the
narrative against the persisted base. A base-phase failure is attributed to the
base phase instead, and its retry replays the inputs captured when Generate was
pressed.
"""

from __future__ import annotations

import contextlib
import json
import queue
import re
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone

import streamlit as st

from core.assistant import applied_caption, render_assistant_link
from core.detections import (
    DefenseCompanion,
    build_narrative_messages,
    defense_download_name,
)
from core.feedback import render_feedback_widget
from core.llm import call_llm_stream
from core.navigator import layer_filename, navigator_for_domain
from core.request import RequestIdentity, ScenarioRequest
from core.response import clean_model_response, stream_filter_thinking
from core.result import Result, Results
from core.schemas import MODEL_KEY, PROVIDER_KEY, LLMConfig
from core.sidebar import SetupState
from core.state import setup_was_restored_from_link
from core.summary import (
    describe_inputs,
    inputs_changed,
    summarise_scenario,
    summary_line,
)

try:  # Streamlit >= 1.37
    from streamlit.runtime.scriptrunner_utils.exceptions import (
        RerunException,
        StopException,
    )
except ImportError:  # pragma: no cover - older Streamlit module layout
    try:
        from streamlit.runtime.scriptrunner.exceptions import (
            RerunException,
            StopException,
        )
    except ImportError:
        RerunException = StopException = None

_SCRIPT_CONTROL = tuple(
    exc for exc in (RerunException, StopException) if exc is not None
)
"""Streamlit's rerun/stop signals, which travel as ordinary exceptions."""

Message = dict
"""A single chat message: ``{"role": "...", "content": "..."}``."""

Status = dict[str, str]
"""Why a phase produced no output: ``{"phase": ..., "reason": ..., "detail": ...}``."""


BASE_PHASE = "base"
NARRATIVE_PHASE = "narrative"

_BASE_KEPT = (
    "The scenario, its downloads, the ATT&CK Navigator layer and the "
    "deterministic Detection & Response reference are complete and usable."
)

_NARRATIVE_REASONS = {
    "error": "The purple-team narrative failed: {detail}.",
    "stopped": "You skipped the purple-team narrative before it finished.",
    "interrupted": "The purple-team narrative didn't finish.",
}


@dataclass(frozen=True)
class _RunKeys:
    """The session-state keys that steer one page's generation runs.

    The Result itself lives in :mod:`core.result`. These keys carry what a run
    needs between script runs: the last request Generate froze, the current
    phase failure, the narrative's in-flight marker and the action requests
    the result controls raise. None of them are widget keys.
    """

    page_id: str

    @property
    def request(self) -> str:
        """The request Generate last froze, which a base retry replays."""
        return f"{self.page_id}_scenario_request"

    @property
    def status(self) -> str:
        """The current phase failure, if any (see ``Status``)."""
        return f"{self.page_id}_generation_status"

    @property
    def narrative_running(self) -> str:
        """Set while the optional narrative streams; survives a torn-down run."""
        return f"{self.page_id}_narrative_running"

    @property
    def narrative_stop(self) -> str:
        return f"{self.page_id}_narrative_stop_requested"

    @property
    def retry_base(self) -> str:
        return f"{self.page_id}_retry_base_requested"

    @property
    def retry_narrative(self) -> str:
        return f"{self.page_id}_retry_narrative_requested"

    @property
    def regenerate(self) -> str:
        return f"{self.page_id}_regenerate_requested"

    @property
    def clear(self) -> str:
        return f"{self.page_id}_clear_requested"

    @property
    def revert(self) -> str:
        return f"{self.page_id}_revert_requested"


class _PhaseAborted(Exception):
    """A phase gave up after recording why, with nothing left to render.

    Raised instead of returning so the caller's tail still runs: a run that
    produces no scenario of its own must put the page's persisted result back
    on screen, not leave the page blank while the session still holds one.
    """


def _is_script_control(exc: BaseException) -> bool:
    """Is this Streamlit tearing the run down rather than a phase failing?

    A queued rerun — which is exactly what pressing Skip, or any other widget,
    does mid-stream — surfaces as an exception inside the running script. A
    bare ``except Exception`` would swallow it, dropping the rerun the click
    asked for and reporting a control signal as a generation error. Every broad
    handler below re-raises these instead, which also leaves the in-flight
    marker set so the next run can report the phase as skipped.
    """
    return bool(_SCRIPT_CONTROL) and isinstance(exc, _SCRIPT_CONTROL)


def _failure(phase: str, reason: str, detail: str = "") -> Status:
    """Record why a phase produced no output."""
    return {"phase": phase, "reason": reason, "detail": detail}


def _detail_phrase(detail: str) -> str:
    """Trim a failure detail so the sentence around it ends in one full stop.

    Client errors are quoted verbatim into these notices, and they routinely
    arrive already punctuated — litellm's connection errors end in ".", giving
    "Connection error.." once the template adds its own. Strip whatever
    sentence-ending punctuation the detail brought and let the template supply it.
    """
    return detail.rstrip().rstrip(".!?") or detail


def _degraded_message(status: Status) -> str:
    """Explain a missing optional phase without implying the run failed."""
    template = _NARRATIVE_REASONS.get(
        status.get("reason", ""), _NARRATIVE_REASONS["interrupted"]
    )
    detail = _detail_phrase(status.get("detail", "")) or "no output was returned"
    reason = template.format(detail=detail)
    return f"{reason} {_BASE_KEPT}"


def _base_failure_message(status: Status) -> str:
    detail = _detail_phrase(status.get("detail", "")) or "the model returned nothing"
    return (
        f"The base scenario failed to generate: {detail}. Nothing downstream "
        "ran. The inputs captured when you pressed Generate are preserved — "
        "retry to run them again unchanged."
    )


def _request_download_name(request: ScenarioRequest | None) -> str | None:
    """The download label stamped on a captured request, if any."""
    identity = request.identity if request else None
    return identity.download_name if identity else None


# Bound once, module-locally, so a test can patch *this* name instead of
# reaching into the stdlib `time` module object — which patches it for every
# thread in the process, including the stream worker running concurrently.
_monotonic = time.monotonic


def _elapsed_label(phase: str, started: float) -> str:
    elapsed = max(0, int(_monotonic() - started))
    minutes, seconds = divmod(elapsed, 60)
    return f"{phase} · elapsed {minutes}:{seconds:02d}"


_STREAM_POLL_INTERVAL = 0.2
"""Seconds between elapsed-label refreshes while waiting for the next chunk."""

_STREAM_QUEUE_MAX = 64
"""Chunks the worker may run ahead of the consumer before it blocks."""


def _attach_script_run_ctx(thread: threading.Thread) -> None:
    """Give a worker thread the calling script's Streamlit context, if any.

    Guarded: this reaches into `streamlit.runtime.scriptrunner`, which is not a
    stability-guaranteed API, and there is no context at all off the UI (the
    MCP server, tests). Failing here must not stop the stream — the cost of
    losing it is a missing run id, not a broken generation."""
    try:
        from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx
    except Exception:  # noqa: BLE001 - older/newer Streamlit, or no runtime
        return
    with contextlib.suppress(Exception):
        ctx = get_script_run_ctx()
        if ctx is not None:
            add_script_run_ctx(thread, ctx)


def _stream_on_worker(
    chunks: Iterable[str], *, on_progress: Callable[[], None] | None = None
) -> Iterator[str]:
    """Relay a blocking chunk iterator from a worker thread, ticking while idle.

    Streamlit runs the script on a single thread that blocks inside
    ``st.write_stream``, so a call that stays silent before its first token
    (reasoning models, a large prompt) freezes any progress label driven only
    by chunk arrival. Running ``chunks`` on a worker thread lets the main
    thread poll a queue with a short timeout, calling ``on_progress`` on every
    poll — including the empty ones — so the elapsed label keeps advancing
    during that wait as well as while chunks stream in. An exception raised
    while producing ``chunks`` is relayed and re-raised on the main thread,
    from the same call site a synchronous iteration would have raised it.
    """
    # Bounded: if the consumer stops reading, the worker must block rather than
    # accumulate the rest of the response in memory.
    items: queue.Queue[tuple[str, object]] = queue.Queue(maxsize=_STREAM_QUEUE_MAX)
    stop = threading.Event()

    def _worker() -> None:
        try:
            for chunk in chunks:
                # Re-checked every iteration AND around the blocking put, so a
                # cancelled stream stops pulling from the model promptly instead
                # of draining the whole response into a queue nobody reads.
                if stop.is_set():
                    break
                while not stop.is_set():
                    try:
                        items.put(("chunk", chunk), timeout=_STREAM_POLL_INTERVAL)
                        break
                    except queue.Full:
                        continue
                # Checked again here, not just at the top: if the stop landed
                # while we were blocked on the put, going round the `for` would
                # pull another chunk from the model first — a network read that
                # can block for seconds on exactly the slow models this exists
                # for.
                if stop.is_set():
                    break
        except Exception as exc:  # noqa: BLE001 - relayed to the main thread
            if not stop.is_set():
                with contextlib.suppress(queue.Full):
                    items.put(("error", exc), timeout=_STREAM_POLL_INTERVAL)
        finally:
            # Close the source so the underlying HTTP response is released
            # rather than left open until the daemon thread is collected.
            with contextlib.suppress(Exception):
                close = getattr(chunks, "close", None)
                if close is not None:
                    close()
            with contextlib.suppress(queue.Full):
                items.put(("done", None), timeout=_STREAM_POLL_INTERVAL)

    thread = threading.Thread(target=_worker, daemon=True)
    # Carry the Streamlit script run context onto the worker. Without it the
    # thread has no session: `call_llm_stream`'s @traceable body runs here on
    # the first `next()`, and its `_stash_run_id` write to `st.session_state`
    # lands nowhere, so the LangSmith feedback widget never sees a run id. It
    # also silences the per-call "missing ScriptRunContext!" warning.
    _attach_script_run_ctx(thread)
    thread.start()

    try:
        while True:
            try:
                kind, payload = items.get(timeout=_STREAM_POLL_INTERVAL)
            except queue.Empty:
                if on_progress:
                    on_progress()
                continue

            if kind == "chunk":
                if on_progress:
                    on_progress()
                yield payload
            elif kind == "error":
                raise payload
            else:  # "done"
                return
    finally:
        # Reached on GeneratorExit too — Streamlit raises RerunException from
        # status.update() when the user touches a widget mid-generation, which
        # closes this generator without exhausting it.
        stop.set()


def _unique_filenames(download_name: str) -> tuple[str, str, str]:
    """Turn a human base label into unique, filesystem-safe download names.

    ``"AttackGen APT29 Enterprise.md"`` ->
    ``("AttackGen_APT29_Enterprise_20260714-153045.md",
       "AttackGen_APT29_Enterprise_20260714-153045_layer.json",
       "AttackGen_APT29_Enterprise_20260714-153045_detection.md")``.

    Non-alphanumeric runs collapse to ``_`` and the stem is capped so long
    ATLAS case-study titles can't produce an unwieldy filename. A
    generation-time timestamp makes each download distinct. The Navigator layer
    and Detection & Response names are derived from the same stem so the three
    downloads always match.
    """
    base = download_name[:-3] if download_name.endswith(".md") else download_name
    stem = re.sub(r"[^A-Za-z0-9]+", "_", base).strip("_")[:80] or "scenario"
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    md_name = f"{stem}_{stamp}.md"
    return md_name, layer_filename(md_name), defense_download_name(md_name)


def run_scenario_page(
    *,
    page_id: str,
    build_messages: Callable[[ScenarioRequest], list[Message] | None],
    download_name: str,
    trace_name: str,
    trace_tags: tuple[str, ...],
    render_modifiers: Callable[[], None] | None = None,
    requirements: Callable[[], Iterable[str]],
    setup: SetupState,
    build_layer: Callable[[ScenarioRequest], str | None] | None = None,
    build_defense: Callable[[ScenarioRequest], dict | None] | None = None,
    defense_narrative: bool = False,
    capture_inputs: Callable[[], ScenarioRequest],
) -> None:
    """Render the generate-button + scenario lifecycle for one scenario page.

    ``page_id`` namespaces the persisted scenario keys and Streamlit widget
    keys so the three pages can coexist in one Streamlit session without
    colliding. ``build_messages`` may return ``None`` to indicate "nothing to
    send yet" — in that case ``requirements`` should also be reporting a
    blocker, but we double-check before calling the model.

    ``render_modifiers`` is an optional callback rendering the page's
    generation modifiers (the AI-enhanced adversary and purple-team toggles).
    It is drawn *above* the Generate button, so a modifier that changes what is
    generated — or adds a second model call — is a decision the user makes
    before starting the request rather than one they notice afterwards.

    ``requirements`` and ``setup`` are the page's readiness inputs, as data:
    ``requirements`` is a callable yielding the page's own blockers ("Select a threat actor
    group…") and ``setup`` is the shared :class:`core.sidebar.SetupState`.
    Together they drive one visible readiness summary and the Generate button's
    disabled state, so no click is ever spent discovering predictable
    validation.

    ``build_layer`` is an optional callback returning the ATT&CK Navigator
    layer JSON for the scenario's techniques, or ``None`` when the page/matrix
    has no Navigator representation. It is called once at generation time and
    its result persisted alongside the scenario, so the downloaded layer
    matches the scenario the user is reading even though a page may resample
    techniques on rerun.

    ``build_defense`` is an optional callback returning the structured
    "Detection & Response" report (from ``core.detections.build_defense_report``)
    for the scenario's techniques, or ``None`` when there's no defensive data.
    Like ``build_layer`` it is captured at generation time so it can't drift
    from the scenario. When ``defense_narrative`` is true, a second model call
    weaves those detections/mitigations into a stage-by-stage defender's
    walkthrough; the flag is read at generation time from the page's toggle.
    That second call is optional enrichment — see the module docstring for how
    a failed, skipped or unfinished narrative degrades rather than blocks.

    ``capture_inputs`` returns the page's :class:`core.request.ScenarioRequest`
    for the current form. When Generate is pressed the coordinator stamps the
    scenario type, capture time and identity onto it, and ``build_messages``,
    ``build_layer`` and ``build_defense`` each receive that frozen request
    rather than consulting live widgets. The request is persisted with the
    result, which is also what lets a base-phase retry replay the run
    unchanged.

    ``download_name`` is a human base label (e.g. ``"AttackGen APT29
    Enterprise.md"``); the markdown and layer downloads get a sanitised,
    timestamped variant so files are meaningful and unique across scenarios.
    """
    keys = _RunKeys(page_id)
    results = Results(st.session_state)

    # A narrative still flagged in-flight belongs to a previous script run that
    # never finished it; settle that into a degraded status before rendering.
    _settle_interrupted_narrative(keys)

    # Result actions and retries use on_click callbacks, which Streamlit fires
    # before this script runs — so every request is known here, whatever the
    # position of the control that raised it.
    retry_base = bool(st.session_state.pop(keys.retry_base, False))
    retry_narrative = bool(st.session_state.pop(keys.retry_narrative, False))
    regenerate = bool(st.session_state.pop(keys.regenerate, False))
    if st.session_state.pop(keys.clear, False):
        _clear_result(keys)
    if st.session_state.pop(keys.revert, False):
        results.revert(page_id)

    # Capture the current form once. The same request describes what *will* be
    # generated (the pre-flight summary), is frozen as the run's inputs when
    # Generate is pressed, and is compared with the shown result's inputs to
    # tell the user when the form has moved on.
    current_request = capture_inputs()

    # Page blockers come first: the Setup fields are the same on every page and
    # already stated in the sidebar, whereas the missing selection is the thing
    # the user is looking at.
    blockers = (*requirements(), *setup.blockers)
    ready = not blockers

    if render_modifiers is not None:
        _render_modifier_controls(render_modifiers)

    _render_readiness(blockers, request=current_request)

    clicked = st.button(
        "Generate Scenario",
        key=f"{page_id}_generate",
        disabled=not ready,
        type="primary",
        help=(
            None
            if ready
            else "Complete the requirements listed above to enable generation."
        ),
    )

    # Regenerate is deliberately never disabled: it lives with the result,
    # which outlives the widget state that produced it -- navigating away and
    # back resets a multiselect but keeps the scenario. Say why the click did
    # nothing rather than swallowing it.
    if regenerate and not ready:
        st.warning(
            "Regenerate needs the requirements above to be met. Nothing was "
            "regenerated, and the result below is unchanged."
        )

    # A retry replays the captured inputs, so the page's own requirements don't
    # apply, but it runs on the model selected now, so Setup must be complete.
    # Without a captured request it falls back to the form and needs both.
    persisted = st.session_state.get(keys.request) if retry_base else None
    retry_ready = not setup.blockers if persisted is not None else ready
    if retry_base and not retry_ready:
        st.warning(
            "Retry needs the Setup requirements above to be met. Nothing was "
            "retried, and Retry base scenario stays available below."
        )

    # Retrying the narrative also runs on the model selected now, so Setup must
    # be complete even though the page's own selections don't apply.
    if retry_narrative and setup.blockers:
        st.warning(
            "Retry needs the Setup requirements above to be met. Nothing was "
            "retried, and Retry purple-team narrative stays available below."
        )

    # Reserve the notice's position now; it's written at the end of the run,
    # once we know whether this run's phases produced everything they should.
    notice_slot = st.empty()

    def run_generation(request: ScenarioRequest) -> bool:
        """Run every phase for one request; report whether it rendered."""
        st.session_state.pop(keys.status, None)
        _generate_and_render(
            request=request,
            keys=keys,
            build_messages=build_messages,
            build_layer=build_layer,
            build_defense=build_defense,
            trace_name=trace_name,
            trace_tags=trace_tags,
            human_name=download_name,
            defense_narrative=defense_narrative,
        )
        return results.get(page_id) is not None

    def freeze(request: ScenarioRequest) -> ScenarioRequest:
        """Stamp the run's identity onto the captured request and persist it."""
        frozen = request.stamped(
            scenario_type=page_id,
            captured_at=datetime.now(timezone.utc).isoformat(),
            identity=RequestIdentity(
                page_id=page_id,
                trace_name=trace_name,
                trace_tags=tuple(trace_tags),
                provider=st.session_state.get(PROVIDER_KEY),
                model=st.session_state.get(MODEL_KEY),
                download_name=download_name,
            ),
        )
        st.session_state[keys.request] = frozen
        return frozen

    def on_current_model(request: ScenarioRequest) -> ScenarioRequest:
        """Restamp a replayed request with the model the retry will run on."""
        if request.identity is None:
            return request
        restamped = replace(
            request,
            identity=replace(
                request.identity,
                provider=st.session_state.get(PROVIDER_KEY),
                model=st.session_state.get(MODEL_KEY),
            ),
        )
        st.session_state[keys.request] = restamped
        return restamped

    rendered = False
    if (clicked or regenerate) and ready:
        # Freeze every user-controlled value before any slow work starts. Page
        # callbacks receive this request rather than consulting live widgets.
        rendered = run_generation(freeze(current_request))
    elif retry_base and retry_ready:
        # Replay the captured request rather than the live widgets, so a retry
        # regenerates the run the user actually asked for. The model is the one
        # selected now, since changing it is often how the user fixes the
        # failure, so the request is restamped to name it.
        rendered = run_generation(
            on_current_model(persisted)
            if persisted is not None
            else freeze(current_request)
        )
    elif retry_narrative and not setup.blockers:
        rendered = _retry_narrative(keys=keys, trace_name=trace_name)

    # Re-render the persisted scenario on a plain rerun — after a download
    # click, after a widget change, and (because the Result is not held in a
    # widget key) after navigating away to the Assistant and back. Without this
    # the scenario and its downloads would vanish from a page that still holds
    # them.
    result = results.get(page_id)
    if not rendered and result is not None:
        st.markdown("---")
        _render_previous(result, current_request=current_request)
    elif not rendered and result is None:
        _render_no_result_note()

    _render_recovery_notice(keys, slot=notice_slot)

    render_feedback_widget(
        key_prefix=page_id,
        scenario_generated=result is not None,
        run_id=result.run_id if result else None,
    )


def _generate_and_render(
    *,
    request: ScenarioRequest,
    keys: _RunKeys,
    build_messages: Callable[[ScenarioRequest], list[Message] | None],
    build_layer: Callable[[ScenarioRequest], str | None] | None,
    build_defense: Callable[[ScenarioRequest], dict | None] | None,
    trace_name: str,
    trace_tags: tuple[str, ...],
    human_name: str,
    defense_narrative: bool,
) -> None:
    """Coordinate and expose each phase of a scenario generation."""
    results = Results(st.session_state)
    started = _monotonic()
    stream_placeholder = st.empty()
    result_placeholder = st.empty()
    raw_chunks: list[str] = []
    scenario_text: str | None = None
    base_persisted = False

    def set_phase(status, phase: str, *, state: str = "running") -> None:
        status.update(label=_elapsed_label(phase, started), state=state)

    try:
        run_narrative = (
            request.modifiers.purple_team_narrative
            if request.modifiers is not None
            else defense_narrative
        )
        with st.status(_elapsed_label("Preparing inputs", started), expanded=True) as status:
            st.write(
                "Generation runs in phases, and each one's elapsed time is shown "
                "here. The base scenario often takes 30–50 seconds; reasoning and "
                "local models routinely take several minutes."
                + (
                    " The purple-team narrative then makes a second model call — "
                    "the scenario, its downloads and the Navigator layer are saved "
                    "before it starts."
                    if run_narrative
                    else ""
                )
            )
            messages = build_messages(request)
            if messages is None:
                status.update(label="No scenario inputs were available.", state="error")
                st.session_state[keys.status] = _failure(
                    BASE_PHASE, "error", "no scenario inputs were available"
                )
                raise _PhaseAborted
            # Tag the trace with what was captured alongside the prompt, so a
            # replayed AI-uplift prompt keeps its tag after the toggle moves.
            config = LLMConfig.from_session_state(
                trace_name=trace_name,
                trace_tags=(
                    request.identity.trace_tags if request.identity else trace_tags
                ),
            )

            set_phase(status, "Generating base scenario")
            st.write("Generating scenario...")

            # Clear any run_id left over from a previous generation so an
            # untraced run can never inherit an earlier run's LangSmith ID.
            st.session_state.pop("run_id", None)

            def _tee(chunks):
                for chunk in chunks:
                    raw_chunks.append(chunk)
                    yield chunk

            with stream_placeholder.container():
                st.write_stream(
                    stream_filter_thinking(
                        _tee(
                            _stream_on_worker(
                                call_llm_stream(config, messages),
                                on_progress=lambda: set_phase(
                                    status, "Generating base scenario"
                                ),
                            )
                        )
                    )
                )
            scenario_text = "".join(raw_chunks)
            set_phase(status, "Base scenario available")

            thinking, cleaned = clean_model_response(scenario_text)
            if not cleaned:
                status.update(label="The model returned no scenario.", state="error")
                st.session_state[keys.status] = _failure(
                    BASE_PHASE, "error", "the model returned no scenario"
                )
                raise _PhaseAborted

            # Deterministic artifacts are built only after the base model has
            # completed, and exclusively from the frozen request.
            set_phase(status, "Building deterministic exports")
            request_human_name = _request_download_name(request) or human_name
            md_name, layer_name, defense_name = _unique_filenames(request_human_name)
            layer_json = build_layer(request) if build_layer else None
            layer_payload = (layer_json, layer_name) if layer_json else None
            defense_report = build_defense(request) if build_defense else None
            result = Result(
                page_id=keys.page_id,
                text=cleaned,
                filename=md_name,
                request=request,
                layer=layer_payload,
                defense=(
                    DefenseCompanion.from_report(
                        defense_report,
                        title=request_human_name.removesuffix(".md"),
                        filename=defense_name,
                    )
                    if defense_report
                    else None
                ),
                # Kept so a narrative retry can rebuild its prompt from the
                # same data, without re-deriving it from (possibly changed)
                # widgets.
                defense_report=defense_report,
                # Pin the LangSmith run to *this* result, so rating a scenario
                # after navigating (or after another page has generated) can't
                # submit feedback against a different run.
                run_id=st.session_state.get("run_id"),
            )

            # This is the key phase boundary: persist the base result, its
            # exports and the Assistant handoff before starting optional model
            # enrichment. Everything after this point can fail without costing
            # the user the scenario they are already reading.
            stream_placeholder.empty()
            st.markdown("---")
            if thinking:
                with st.expander("View Model's Reasoning"):
                    st.markdown(thinking)
            results.persist(result)
            with result_placeholder.container():
                _render_result(result, variant="current")
            base_persisted = True

            if defense_report and run_narrative:
                set_phase(status, "Generating purple-team narrative")
                enriched = _run_narrative_phase(
                    keys=keys,
                    result=result,
                    trace_name=trace_name,
                    on_progress=lambda: set_phase(
                        status, "Generating purple-team narrative"
                    ),
                )
                if enriched:
                    # Replace, rather than duplicate, the already available base
                    # render now that its optional companion is complete.
                    result_placeholder.empty()
                    with result_placeholder.container():
                        _render_result(enriched, variant="current_enriched")

            # A missing optional phase is a degraded success, not a failed run:
            # the status closes complete and the notice explains the gap.
            if st.session_state.get(keys.status):
                set_phase(
                    status, "Complete without purple-team narrative", state="complete"
                )
            else:
                set_phase(status, "Complete", state="complete")
    except _PhaseAborted:
        # The status is already recorded; the tail below restores the previous
        # result, if the page has one.
        pass
    except Exception as e:
        if _is_script_control(e):
            raise
        st.error(f"An error occurred while generating the scenario: {e}")
        # Past the phase boundary everything is optional enrichment, so blame
        # that phase — never tell the user to regenerate a base scenario that
        # is already sitting on the page, intact.
        st.session_state[keys.status] = _failure(
            NARRATIVE_PHASE if base_persisted else BASE_PHASE, "error", str(e)
        )

    # Whether this run rendered anything is what matters, not whether the model
    # returned text: a stream that produced only reasoning tags, or failed after
    # partial output, leaves `scenario_text` set with nothing on the page.
    previous = results.get(keys.page_id)
    if not base_persisted and previous is not None:
        _render_previous(previous)


# --- Optional narrative phase ------------------------------------------------


def _request_narrative_stop(stop_key: str) -> None:
    st.session_state[stop_key] = True


def _request_retry(request_key: str) -> None:
    st.session_state[request_key] = True


def _settle_interrupted_narrative(keys: _RunKeys) -> None:
    """Turn a narrative left in flight by a torn-down run into a status record.

    Streamlit aborts the running script as soon as a rerun is queued — which is
    exactly what pressing Skip (or refreshing, or stopping the run) does while
    the narrative streams. The base scenario is already persisted at that
    point, but so is the in-progress marker, so on the next run we can tell the
    optional phase never finished and offer a retry instead of silently
    dropping it.
    """
    if not st.session_state.pop(keys.narrative_running, False):
        st.session_state.pop(keys.narrative_stop, None)
        return
    stopped = bool(st.session_state.pop(keys.narrative_stop, False))
    st.session_state[keys.status] = _failure(
        NARRATIVE_PHASE, "stopped" if stopped else "interrupted"
    )


def _render_skip_control(keys: _RunKeys):
    """Offer a way out of a slow or stalled optional phase.

    Clicking this queues a rerun, which tears down the in-flight narrative
    stream; ``_settle_interrupted_narrative`` then reports it as skipped on the
    next run. The base scenario is already persisted, so the rerun re-renders
    it with its downloads intact.

    Returns the placeholder holding the button so the caller can clear it once
    the phase is over — a Skip control left on screen after the narrative has
    settled offers to interrupt something that is no longer running.
    """
    slot = st.empty()
    with slot.container():
        st.button(
            "Skip purple-team narrative",
            key=f"{keys.page_id}_skip_narrative",
            on_click=_request_narrative_stop,
            args=(keys.narrative_stop,),
            help=(
                "Stop waiting for the optional narrative. The scenario and its "
                "downloads are already saved, and you can retry the narrative later."
            ),
        )
    return slot


def _run_narrative_phase(
    *,
    keys: _RunKeys,
    result: Result,
    trace_name: str,
    on_progress: Callable[[], None] | None = None,
) -> Result | None:
    """Run the optional narrative and attach it to ``result``.

    Returns the enriched Result on success. On failure — error, skip, or no
    output — it returns ``None``, leaves the persisted Result exactly as it
    was, and records the degraded status that drives the notice and its Retry
    action.
    """
    st.session_state.pop(keys.narrative_stop, None)
    # Flag the phase in flight *before* the call, so a run torn down mid-stream
    # is recognisable on the next one.
    st.session_state[keys.narrative_running] = True
    skip_slot = _render_skip_control(keys)
    # Deliberately not in a `finally`: if the run is torn down here the marker
    # must survive, so the next run knows this phase never finished. The Skip
    # control is cleared on the same terms — only once the phase has settled,
    # so a run torn down mid-stream leaves it on screen for the rerun to replace.
    narrative_md, failure = _stream_defense_narrative(
        report=result.defense_report,
        scenario_text=result.text,
        trace_name=trace_name,
        stop_key=keys.narrative_stop,
        on_progress=on_progress,
    )
    st.session_state.pop(keys.narrative_running, None)
    skip_slot.empty()

    if failure:
        st.session_state[keys.status] = failure
        return None

    st.session_state.pop(keys.status, None)
    return Results(st.session_state).attach_narrative(
        keys.page_id, narrative_md, generated_at=result.generated_at
    )


def _stream_defense_narrative(
    *,
    report: dict,
    scenario_text: str,
    trace_name: str,
    stop_key: str,
    on_progress: Callable[[], None] | None = None,
) -> tuple[str | None, Status | None]:
    """Stream the optional purple-team narrative pass.

    Returns ``(narrative_md, failure)`` with exactly one side set: the cleaned
    narrative, or a status record saying why there isn't one. Errors are
    contained here — the caller's base result must survive them.
    """
    placeholder = st.empty()
    chunks: list[str] = []

    def _tee(gen):
        for chunk in gen:
            # A skip requested mid-stream ends the phase here and discards the
            # partial narrative. In a browser this rarely fires (the rerun tears
            # the run down first), but it also stops a stalled stream cleanly.
            if st.session_state.get(stop_key):
                return
            chunks.append(chunk)
            yield chunk

    try:
        config = LLMConfig.from_session_state(
            trace_name=f"{trace_name} — Detection & Response",
            trace_tags=("purple_team_narrative",),
        )
        messages = build_narrative_messages(scenario_text, report)
        # Reasoning models can spend minutes on this second call before emitting
        # any text; running it on a worker thread (see _stream_on_worker) lets
        # the elapsed label keep advancing during that silent wait.
        st.write(
            "Walking the scenario from the defender's side. Reasoning models can "
            "take several minutes here; the elapsed timer keeps ticking while "
            "the model thinks."
        )
        with placeholder.container():
            st.write_stream(
                stream_filter_thinking(
                    _tee(
                        _stream_on_worker(
                            call_llm_stream(config, messages),
                            on_progress=on_progress,
                        )
                    )
                )
            )
    except Exception as e:
        if _is_script_control(e):
            raise
        st.error(f"An error occurred while generating the purple-team narrative: {e}")
        return None, _failure(NARRATIVE_PHASE, "error", str(e))

    # Replace the live stream with the canonical cleaned render (done by the
    # caller via _render_defense_body), mirroring the main scenario's handling.
    placeholder.empty()
    if st.session_state.pop(stop_key, False):
        return None, _failure(NARRATIVE_PHASE, "stopped")
    _, cleaned = clean_model_response("".join(chunks))
    if not cleaned:
        return None, _failure(
            NARRATIVE_PHASE, "error", "the model returned no narrative"
        )
    return cleaned, None


def _retry_narrative(*, keys: _RunKeys, trace_name: str) -> bool:
    """Re-run only the narrative against the already-persisted base scenario.

    Nothing about the base is regenerated — no second base-scenario model call,
    no resampled techniques, no new filenames. Returns whether this rendered
    the (now enriched) result, so the caller doesn't render it twice.
    """
    result = Results(st.session_state).get(keys.page_id)
    if not (result and result.defense_report and result.defense):
        # Nothing to enrich — e.g. state was cleared since the notice rendered.
        st.session_state.pop(keys.status, None)
        return False

    started = _monotonic()
    phase = "Retrying purple-team narrative"
    try:
        with st.status(_elapsed_label(phase, started), expanded=True) as status:
            enriched = _run_narrative_phase(
                keys=keys,
                result=result,
                trace_name=trace_name,
                on_progress=lambda: status.update(label=_elapsed_label(phase, started)),
            )
            status.update(
                label=_elapsed_label(
                    "Complete" if enriched else "Purple-team narrative still unavailable",
                    started,
                ),
                state="complete",
            )

        if not enriched:
            return False

        _render_result(enriched, variant="retry_enriched")
        return True
    except Exception as e:
        if _is_script_control(e):
            raise
        # A retry of optional enrichment must never cost the base result: fall
        # through to the caller's re-render of the persisted scenario.
        st.error(f"An error occurred while retrying the purple-team narrative: {e}")
        st.session_state[keys.status] = _failure(NARRATIVE_PHASE, "error", str(e))
        return False


def _render_recovery_notice(keys: _RunKeys, *, slot) -> None:
    """Explain the current phase failure and offer its focused retry.

    A missing optional narrative reads as a degraded success (warning, base
    intact); a base-phase failure reads as an error against that phase. Both
    retries go through ``on_click`` so the request is handled at the top of the
    next run, wherever this notice sits on the page.
    """
    status = st.session_state.get(keys.status)
    if not status:
        return
    with slot.container():
        if status.get("phase") == NARRATIVE_PHASE:
            st.warning(_degraded_message(status))
            st.button(
                "Retry purple-team narrative",
                key=f"{keys.page_id}_retry_narrative",
                on_click=_request_retry,
                args=(keys.retry_narrative,),
                help=(
                    "Re-runs only the narrative against the scenario above — "
                    "the scenario itself is not generated again."
                ),
            )
        else:
            st.error(_base_failure_message(status))
            st.button(
                "Retry base scenario",
                key=f"{keys.page_id}_retry_base",
                on_click=_request_retry,
                args=(keys.retry_base,),
                help=(
                    "Re-runs the scenario with the inputs captured when you "
                    "pressed Generate."
                ),
            )


def _request_flag(request_key: str) -> None:
    """Record a result-action request for the top of the next script run."""
    st.session_state[request_key] = True


def _clear_result(keys: _RunKeys) -> None:
    """Drop this page's result on an explicit request, leaving Setup intact.

    Only the page's own Result, its frozen request and phase status (and the
    Assistant handoff, when it still points here) are removed — provider,
    model, matrix, industry and size are shared setup and survive, so starting
    a new scenario never means reconfiguring the provider.
    """
    Results(st.session_state).clear(keys.page_id)
    st.session_state.pop(keys.request, None)
    st.session_state.pop(keys.status, None)


def _render_modifier_controls(render_modifiers: Callable[[], None]) -> None:
    """Draw the page's generation modifiers above the Generate button."""
    st.markdown("**Generation options**")
    render_modifiers()
    st.caption(
        "The purple-team narrative adds a second model call, so the run takes "
        "longer."
    )


def _render_fact_table(facts: Iterable[tuple[str, str]]) -> None:
    lines = [f"- **{label}:** {value}" for label, value in facts]
    if lines:
        st.markdown("\n".join(lines))


def _render_readiness(
    blockers: Sequence[str], *, request: ScenarioRequest
) -> None:
    """Show every outstanding requirement, or confirm what is about to run.

    ``blockers`` arrives page-first (see ``run_scenario_page``) so the missing
    selection the user is looking at isn't reported behind the shared Setup
    fields. When everything is satisfied, the same request that will be frozen
    by Generate is summarised instead — a last chance to catch a wrong matrix or
    organisation profile before any provider usage begins.
    """
    if blockers:
        st.info(
            "Complete these before generating:\n\n"
            + "\n".join(f"- {blocker}" for blocker in blockers)
        )
        return
    line = summary_line(request)
    if not line:
        return
    st.caption(f"Ready to generate — {line}")


def _render_no_result_note() -> None:
    """Answer "where did my scenario go?" after a reload, rather than say nothing.

    The setup that came back is mirrored through the query string, but that is
    our plumbing, not something the user asked for or can see — so this says
    what was lost and how to get it back, not how the restore works.
    """
    if setup_was_restored_from_link():
        st.caption(
            "Scenarios aren't kept when the page reloads — generate again to "
            "recreate one."
        )


# --- Rendering ---------------------------------------------------------------


def _render_previous(
    result: Result, *, current_request: ScenarioRequest | None = None
) -> None:
    st.markdown("Displaying previously generated scenario:")
    _render_result(
        result,
        variant="previous",
        stale=inputs_changed(result.request, current_request),
    )


def _render_result(result: Result, *, variant: str, stale: bool = False) -> None:
    """Render the finished scenario, its companion, and the result actions.

    The order is fixed on purpose: what produced this result, a compact summary
    and section index for a long document, the full Markdown (in side-by-side
    tabs when a Detection & Response companion exists, so the reader switches
    rather than scrolls), then one action area holding every next step.
    ``variant`` ("current" / "previous" / …) namespaces the widget keys so a
    generation run and a plain rerun can't collide on a Streamlit widget key.
    """
    _render_result_meta(result, stale=stale)
    _render_summary_surface(result.text)
    if result.defense:
        scenario_tab, defense_tab = st.tabs(["📄 Scenario", "🛡️ Detection & Response"])
        with scenario_tab:
            st.markdown(result.text)
        with defense_tab:
            _render_defense_body(result.defense)
    else:
        st.markdown(result.text)
    _render_result_actions(result, variant=variant)


def _render_result_meta(result: Result, *, stale: bool) -> None:
    """Say what produced this result, and whether the form has moved on."""
    caption = applied_caption(result)
    if caption:
        st.caption(caption)
    request = result.request
    if request is None:
        return
    line = summary_line(request)
    if line:
        st.caption(f"Generated from — {line}")
    if stale:
        st.info("Your selections have changed since this scenario was generated.")
    with st.expander("Full inputs"):
        _render_fact_table(describe_inputs(request))


def _render_summary_surface(cleaned: str) -> None:
    """A compact overview plus section navigation for a long scenario.

    The generated Markdown is never truncated or rewritten — this sits above it
    so a facilitator can orient themselves, and jump straight to the parts an
    exercise is actually run from, without scrolling the whole document.
    """
    summary = summarise_scenario(cleaned)
    if not summary.is_useful:
        return
    if summary.overview:
        st.markdown(f"**Summary:** {summary.overview}")
    if summary.sections:
        st.caption(
            f"{len(summary.sections)} sections · ~{summary.word_count:,} words · "
            f"~{summary.reading_minutes} min read"
        )
        with st.expander("🧭 Jump to a section"):
            if summary.quick_links:
                st.markdown(
                    "**Facilitator shortcuts:** "
                    + " · ".join(
                        f"[{label}](#{section.anchor})"
                        for label, section in summary.quick_links
                    )
                )
            st.markdown(
                "\n".join(
                    f"{'  ' * max(0, section.level - 1)}- [{section.title}]"
                    f"(#{section.anchor})"
                    for section in summary.sections
                )
            )


def _render_result_actions(result: Result, *, variant: str) -> None:
    """One consistent home for every next step available on a result.

    Assistant handoff, all three downloads, regenerate and clear live together
    here rather than being scattered between tabs, so the same actions are in
    the same place whether the result was just generated or re-rendered after
    navigating back to the page.
    """
    page_id = result.page_id
    keys = _RunKeys(page_id)
    st.markdown("**Next steps**")
    assistant_col, regenerate_col, clear_col = st.columns(3)
    with assistant_col:
        render_assistant_link()
    with regenerate_col:
        st.button(
            "Regenerate",
            key=f"{page_id}_regenerate_{variant}",
            on_click=_request_flag,
            args=(keys.regenerate,),
            help=(
                "Generate again with your current selections. This result stays "
                "on screen until the new one replaces it."
            ),
        )
    with clear_col:
        st.button(
            "Clear result",
            key=f"{page_id}_clear_{variant}",
            on_click=_request_flag,
            args=(keys.clear,),
            help=(
                "Remove this scenario from the session. Your Setup selections are "
                "kept."
            ),
        )

    if result.applied:
        st.button(
            "Revert to original",
            key=f"{page_id}_revert_{variant}",
            on_click=_request_flag,
            args=(keys.revert,),
            help=(
                "Restore the scenario and Detection & Response narrative to the "
                "version generated here, undoing every change the Assistant has "
                "applied since."
            ),
        )

    downloads: list[Callable[[], None]] = [
        lambda: st.download_button(
            label="Download Scenario",
            data=result.text,
            file_name=result.filename,
            mime="text/markdown",
            key=f"{page_id}_download_{variant}",
        )
    ]
    if result.layer:
        downloads.append(
            lambda: _render_layer_download(
                result.layer,
                key=f"{page_id}_download_layer_{variant}",
                applied=result.applied,
            )
        )
    if result.defense:
        downloads.append(
            lambda: st.download_button(
                label="Download Detection & Response",
                data=result.defense.download_md,
                file_name=result.defense.filename,
                mime="text/markdown",
                key=f"{page_id}_download_defense_{variant}",
            )
        )
    for column, render in zip(st.columns(len(downloads)), downloads):
        with column:
            render()


def _render_defense_body(defense: DefenseCompanion) -> None:
    """Render the Detection & Response tab body.

    The optional narrative reads inline (it's the digestible walkthrough); the
    deterministic STIX join sits in an expander as reference — expanded when
    there's no narrative so the tab is never empty. The combined download lives
    in the shared result-action area below.
    """
    narrative_md = defense.narrative_md
    if narrative_md:
        st.markdown(narrative_md)
    if defense.deterministic_md:
        with st.expander(
            "🛡️ Detection & Response reference (MITRE detection strategies & mitigations)",
            expanded=not narrative_md,
        ):
            st.markdown(defense.deterministic_md)


def _render_layer_download(
    layer_payload: tuple[str, str] | None, *, key: str, applied: bool = False
) -> None:
    """Render the ATT&CK Navigator layer download, if one was produced.

    ``applied`` says whether the Assistant has since applied changes to this
    result — the layer itself is never regenerated from those, so it still
    describes only the techniques of the originally generated scenario.
    """
    if not layer_payload:
        return
    layer_json, filename = layer_payload
    st.download_button(
        label="Download ATT&CK Navigator Layer",
        data=layer_json,
        file_name=filename,
        mime="application/json",
        key=key,
    )
    # Point at the Navigator that actually loads this layer's domain — an ATLAS
    # layer won't parse in the ATT&CK Navigator, or vice versa.
    try:
        domain = json.loads(layer_json).get("domain", "")
    except (ValueError, TypeError):
        domain = ""
    nav_name, nav_url = navigator_for_domain(domain)
    st.caption(
        f"Upload to the [{nav_name}]({nav_url}) via "
        "**Open Existing Layer → Upload from local**."
    )
    if applied:
        st.caption(
            "This layer reflects the techniques of the originally generated "
            "scenario — it is not regenerated when the Assistant applies changes."
        )
