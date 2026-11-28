"""The keys both apps bind besides the class hotkeys, and the check that a class hotkey is free.

Kept apart from the apps so the command line can run the same check without Streamlit. The
buttons take their shortcut from these tables and the help panels list them, so the two cannot
disagree.
"""
from __future__ import annotations

from drosomark.schema import LabelSchema

# Streamlit keeps C (clear cache) and R (rerun) for itself.
STREAMLIT_KEYS = {"C": "clearing the cache", "R": "rerunning the page"}

# A Mac laptop has no PageUp, PageDown or End key: Fn with an arrow gives them, and Alt is the
# Option key.
MAC = {"PageUp": "; on a Mac, Fn+⌥ Option+↑", "PageDown": "; on a Mac, Fn+⌥ Option+↓",
       "End": "; on a Mac, Fn+⌥ Option+→"}
ALT_NOTE = "Alt is ⌥ Option on a Mac."

MARK_KEYS: dict[str, tuple[str, str]] = {
    "step_back": ("Left", "step one view back"),
    "step_fwd": ("Right", "step one view forward"),
    "jump_back": ("B", "page the strip back"),
    "jump_fwd": ("F", "page the strip forward"),
    "mode_move": ("N", "Move view: a click moves the view and marks nothing"),
    "prev_mark": ("J", "go to the previous mark of the class being marked (any class in Move "
                       "view)"),
    "next_mark": ("K", "go to the next mark of the class being marked (any class in Move view)"),
    "undo": ("U", "undo the last change on this clip"),
    "delete_near": ("D", "delete the mark nearest your last click, in the view"),
    "cancel": ("X", "cancel a started interval"),
    "wider": ("Up", "wider view (Move view only)"),
    "narrower": ("Down", "narrower view (Move view only)"),
    # With Alt, so PageUp, PageDown and End scroll the page as usual and never change the clip.
    "prev_clip": ("Alt+PageUp", "previous clip" + MAC["PageUp"]),
    "next_clip": ("Alt+PageDown", "next clip" + MAC["PageDown"]),
    "next_unsigned": ("Alt+End", "next clip not signed off" + MAC["End"]),
}

REVIEW_KEYS: dict[str, tuple[str, str]] = {
    "step_back": ("Left", "step one view back"),
    "step_fwd": ("Right", "step one view forward"),
    "wider": ("Up", "wider view"),
    "narrower": ("Down", "narrower view"),
    "prev_mark": ("J", "go to the previous mark"),
    "next_mark": ("K", "go to the next mark"),
    "mode_move": ("N", "Move view: a click moves the view and changes nothing"),
    "undo_edit": ("U", "undo the last edit on this clip"),
    "cancel": ("X", "cancel a started interval or a picked-up edge"),
    "accept": ("1", "Accept: save the marks on screen"),
    "reject": ("2", "Reject: the clip holds no song and trains as a negative example"),
    "uncertain": ("3", "Uncertain: leave the clip out of training"),
    "undo": ("Z", "undo your last decision, on any clip (in the spot-check, your last "
                  "verdict)"),
    "prev_clip": ("Alt+PageUp", "previous clip" + MAC["PageUp"]),
    "next_clip": ("Alt+PageDown", "next clip" + MAC["PageDown"]),
    "next_open": ("Alt+End", "next clip not yet decided (in the spot-check, not yet checked)"
                             + MAC["End"]),
    "reveal": ("Enter", "show the marks after the first look"),
}


def letters(keys: dict[str, tuple[str, str]]) -> dict[str, str]:
    """The single letters a key table binds, with Streamlit's own, and what each does."""
    return {k: what for k, what in keys.values() if len(k) == 1 and k.isalpha()} | STREAMLIT_KEYS


APPS = {"marking": MARK_KEYS, "review": REVIEW_KEYS}


def hotkey_problem(schema: LabelSchema, apps: tuple[str, ...] = tuple(APPS)) -> str | None:
    """Why a class hotkey cannot be used in one of `apps` (both by default), or None."""
    for app in apps:
        keys = APPS[app]
        taken = letters(keys)
        for c in schema.classes:
            k = c.hotkey.upper()
            if k in taken:
                return (f"class {c.name!r} uses hotkey {k}, which the {app} app keeps for "
                        f"{taken[k]}. Choose another letter for it under `classes` in the "
                        "settings.")
    return None
