"""Sidebar-state persistence via URL query parameters.

Streamlit's `st.session_state` is per-session and gets reset on browser refresh
or when the user lands on a page directly. To keep the sidebar selections
between refreshes (without storing API keys in the URL) we mirror a small set
of keys into the URL via `st.query_params`.

Every page calls the shared renderer in ``core.sidebar``, which restores the
query parameters before drawing its widgets and syncs their resulting values
afterwards. A deep link to any page therefore restores the same setup.

API keys and custom base URLs are intentionally excluded — exposing API keys in
the URL leaks credentials into browser history, server logs and shared links,
while restoring a custom base URL from a URL query parameter would allow a
crafted link to redirect requests (and any environment-loaded ``CUSTOM_API_KEY``)
to an untrusted or internal endpoint.
"""

from __future__ import annotations

import streamlit as st

from core.matrices import MATRIX_NAMES
from core.models import PROVIDERS
from core.schemas import MODEL_KEY, PROVIDER_KEY

# Mapping: session_state key → short query-param name.
# These are *shadow* keys (not widget `key=` values). Streamlit clears
# widget-key entries from session_state when navigating to a page that doesn't
# host the widget; shadow keys persist across navigation regardless.
PERSISTED: dict[str, str] = {
    PROVIDER_KEY: "p",
    MODEL_KEY: "m",
    "matrix": "x",
    "industry": "i",
    "company_size": "s",
}

_QP_KEYS = set(PERSISTED.values())

RESTORED_KEY = "_setup_restored_from_link"
"""Set once when a deep link actually supplied setup values.

Generated scenarios are session-only by design (see the Out of Scope section of
issue #45), so a page that restored its setup from a URL but has no result can
say *why* rather than leaving the user to wonder where their scenario went.
"""


def restore_from_query_params() -> None:
    """Seed `st.session_state` from the URL on first script run.

    Safe to call multiple times — only sets keys that aren't already in
    session_state, so user-driven widget changes always win over the URL.
    """
    qp = st.query_params
    for ss_key, qp_key in PERSISTED.items():
        if ss_key in st.session_state:
            continue
        if qp_key not in qp:
            continue
        value = qp[qp_key]
        # Drop values that no longer correspond to a known provider/matrix —
        # otherwise a stale URL could put us in an invalid state.
        if ss_key == PROVIDER_KEY and value not in PROVIDERS:
            continue
        if ss_key == "matrix" and value not in MATRIX_NAMES:
            continue
        st.session_state[ss_key] = value
        st.session_state[RESTORED_KEY] = True


def setup_was_restored_from_link() -> bool:
    """Did this session start by restoring setup from a deep link?"""
    return bool(st.session_state.get(RESTORED_KEY))


def sync_to_query_params() -> None:
    """Mirror the current session_state into the URL.

    Only rewrites if the managed keys have actually changed — avoids gratuitous
    URL churn and any chance of a rerun loop.
    """
    desired = {
        qp_key: str(st.session_state[ss_key])
        for ss_key, qp_key in PERSISTED.items()
        if st.session_state.get(ss_key)
    }
    current = {k: v for k, v in st.query_params.items() if k in _QP_KEYS}
    if current == desired:
        return

    for k in list(st.query_params.keys()):
        if k in _QP_KEYS:
            del st.query_params[k]
    for k, v in desired.items():
        st.query_params[k] = v


_KEPT_PREFIX = "_kept_"


def kept_input(key: str, default: object = None) -> object:
    """The value of the widget keyed ``key``, also after a visit to another page."""
    if key in st.session_state:
        return st.session_state[key]
    return st.session_state.get(_KEPT_PREFIX + key, default)


def restore_input(key: str, default: object = None) -> None:
    """Seed the widget keyed ``key``. Call before drawing it, without a default.

    Streamlit drops a widget's state when a run ends without drawing it, which
    happens on every page change. Pair with :func:`keep_input`.
    """
    st.session_state[key] = kept_input(key, default)


def keep_input(key: str) -> None:
    """Copy the value of the widget keyed ``key`` to a shadow key that persists."""
    st.session_state[_KEPT_PREFIX + key] = st.session_state[key]
