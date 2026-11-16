"""Fixtures and options shared by the tests. A test marked `slow` runs only with --run-slow."""
from __future__ import annotations

import pytest


def pytest_addoption(parser):
    parser.addoption("--run-slow", action="store_true", help="also run the tests marked slow")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: a long simulation, run with --run-slow")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-slow"):
        return
    skip = pytest.mark.skip(reason="slow; run with --run-slow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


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
