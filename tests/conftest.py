"""Fixtures shared by the marking app's tests."""
from __future__ import annotations

import pytest


@pytest.fixture
def clicks(monkeypatch):
    """A queue of selections. The next marking chart drawn takes one, as a browser click would;
    the chart is then not drawn, so its key holds no state set from outside."""
    import streamlit as st

    from drosomark.apps import _ui
    queue: list = []
    real = _ui.draw_chart

    def fake(chart, *, key, on_select=None, **kw):
        if queue and key.startswith("mark_") and callable(on_select):
            sel = queue.pop(0)
            st.session_state[key] = {"selection": {k: [{"n": v} for v in vs]
                                                   for k, vs in sel.items()}}
            on_select()
            del st.session_state[key]
            return
        real(chart, key=key, on_select=on_select, **kw)
    monkeypatch.setattr(_ui, "draw_chart", fake)
    return queue
