"""Rewrite the generated sections of the documentation from the code.

    python scripts/build_docs.py            # rewrite every generated section
    python scripts/build_docs.py --check    # list stale sections and exit 1, writing nothing

A generated section sits between two markers in a Markdown file:

    <!-- generated:NAME start -->
    ...
    <!-- generated:NAME end -->

The settings reference comes from the comments in `src/drosomark/default.yaml`, the key tables
from the apps' `KEYS` tables, and the checkpoint, pass-chance and finite-group tables from the
spot-check's own functions.
"""
from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
DEFAULTS = REPO / "src" / "drosomark" / "default.yaml"
ROUNDS_SHOWN = 4
START, END = "<!-- generated:{} start -->", "<!-- generated:{} end -->"
_KEY_LINE = re.compile(r"^(\s*)([A-Za-z_][A-Za-z0-9_]*):(.*)$")
_ITEM_LINE = re.compile(r"^(\s*)- (.*)$")


# ------------------------------------------------------------------------- settings reference

def _split_comment(text: str) -> tuple[str, str | None, int]:
    """`text` cut into its value and its inline comment, with the comment's column (-1: none).
    A `#` inside quotes, or not after a space, is part of the value."""
    quote = None
    for i, ch in enumerate(text):
        if quote:
            if ch == quote:
                quote = None
        elif ch in "'\"":
            quote = ch
        elif ch == "#" and (i == 0 or text[i - 1] in " \t"):
            return text[:i].rstrip(), text[i + 1:].strip(), i
    return text.rstrip(), None, -1


def settings_rows(text: str) -> list[dict]:
    """One row per setting of a commented YAML file, in file order: its dotted `path`, its
    `value` as written, whether it is a `section` (a mapping of settings), and its `doc`, from the
    comment lines above it and the comment after it with any lines that continue it."""
    rows: list[dict] = []
    stack: list[tuple[int, str]] = []
    pending: list[str] = []
    last: dict | None = None
    last_col = -1
    for line in text.splitlines():
        if not line.strip():
            pending, last_col = [], -1
            continue
        stripped = line.lstrip()
        if stripped.startswith("#"):
            col = len(line) - len(stripped)
            words = stripped[1:].strip()
            if last is not None and col == last_col:
                last["doc"].append(words)
            else:
                pending.append(words)
                last_col = -1
            continue
        item = _ITEM_LINE.match(line)
        if item and last is not None:
            value, comment, _ = _split_comment(item.group(2))
            last["value"].append(f"- {value}")
            if comment:
                last["doc"].append(comment)
            continue
        m = _KEY_LINE.match(line)
        if not m:
            raise ValueError(f"{DEFAULTS.name}: cannot read the line {line!r}")
        indent, key = len(m.group(1)), m.group(2)
        value, comment, col = _split_comment(m.group(3))
        while stack and stack[-1][0] >= indent:
            stack.pop()
        path = ".".join([k for _, k in stack] + [key])
        last = {"path": path, "value": [value.strip()] if value.strip() else [],
                "doc": pending + ([comment] if comment else []), "above": len(pending),
                "depth": len(stack)}
        rows.append(last)
        pending = []
        last_col = len(m.group(1)) + len(key) + 1 + col if col >= 0 else -1
        stack.append((indent, key))
    for r in rows:
        r["section"] = not r["value"]
    for i, r in enumerate(rows):
        nxt = rows[i + 1] if i + 1 < len(rows) else None
        r["section"] = r["section"] and nxt is not None and nxt["path"].startswith(r["path"] + ".")
    return rows


def _doc_text(row: dict) -> str:
    """A setting's description: the comment lines above it, then its own comment as a new
    sentence."""
    above, own = " ".join(row["doc"][:row["above"]]), " ".join(row["doc"][row["above"]:])
    if not above or not own:
        return above or own
    return f"{above.rstrip('.')}. {own[0].upper()}{own[1:]}"


def _cell(text: str) -> str:
    return text.replace("|", "\\|")


def _code(text: str) -> str:
    """`text` as a code span; a double-backtick span when it holds a backtick."""
    return f"`` {_cell(text)} ``" if "`" in text else f"`{_cell(text)}`"


def settings_reference() -> str:
    """Every setting in default.yaml, grouped by top-level section, with its default and what its
    comment says."""
    rows = settings_rows(DEFAULTS.read_text(encoding="utf-8"))
    out: list[str] = []
    for top in (r for r in rows if r["depth"] == 0):
        out += ["", f"### `{top['path']}`", ""]
        body = [r for r in rows if r["path"].startswith(top["path"] + ".")] or [top]
        if top["doc"] and top not in body:
            out += [" ".join(top["doc"]), ""]
        out += ["| setting | default | what it does |", "|---|---|---|"]
        for r in body:
            value = "" if r["section"] else "<br>".join(_code(v) for v in r["value"])
            out.append(f"| `{r['path']}` | {value} | {_cell(_doc_text(r))} |")
    return "\n".join(out[1:])


# -------------------------------------------------------------------------------- key tables

def _key_table(rows: list[tuple[str, str]]) -> str:
    out = ["| key | what it does |", "|---|---|"]
    out += [f"| <kbd>{_cell(k)}</kbd> | {_cell(what)} |" for k, what in rows]
    return "\n".join(out)


def mark_keys() -> str:
    """The marking app's keys, for the default classes, as the app's help panel lists them."""
    from drosomark.apps import mark
    from drosomark.config import load_config

    cfg = load_config()
    names = ", ".join(cfg.schema.names)
    return (f"With the default classes ({names}) on a clip of {mark.DIGIT_CHANNELS} channels; "
            f"a clip of more than {mark.DIGIT_CHANNELS} channels has no digit keys, and your "
            "own classes bring their own letters.\n\n"
            + _key_table(mark.key_rows(cfg.schema, mark.DIGIT_CHANNELS)))


def review_keys() -> str:
    """The review app's keys, for the default classes, as the app's help panel lists them."""
    from drosomark.apps import review
    from drosomark.config import load_config

    cfg = load_config()
    names = ", ".join(cfg.schema.names)
    return (f"With the default classes ({names}); your own classes bring their own letters.\n\n"
            + _key_table(review.key_rows(SimpleNamespace(schema=cfg.schema))))


# ---------------------------------------------------------------------------- the checkpoints

def checkpoint_table() -> str:
    """The default checkpoints of the first rounds, with the false-clean chance each round may
    spend and the exact chance its checkpoints give."""
    from drosomark.config import load_config
    from drosomark.protocol.review.audit import audit_checkpoints
    from drosomark.stats.bounds import false_clean_probability, round_alpha

    cfg = load_config()
    a = cfg["audit"]
    conf, tol, slips = float(a["conf"]), float(a["tolerance"]), int(a["max_slips"])
    head = " | ".join(f"{'none' if k == 0 else f'at most {k}'} wrong among the first"
                      for k in range(slips + 1))
    out = [f"With the default settings: `audit.conf` {conf:g}, `audit.tolerance` {tol:g}, "
           f"`audit.max_slips` {slips}, `audit.min_audited` {int(a['min_audited'])}.", "",
           f"| round | may spend | {head} | exact false-clean chance |",
           "|---|---|" + "---|" * (slips + 1) + "---|"]
    for r in range(1, ROUNDS_SHOWN + 1):
        rungs = audit_checkpoints(cfg, r)
        cells = " | ".join(str(n) for n in rungs)
        out.append(f"| {r} | {round_alpha(conf, r):.4%} | {cells} | "
                   f"{false_clean_probability(rungs, tol):.4%} |")
    return "\n".join(out)


# Shares of wrong clips below the default tolerance at which the pass-side table is read.
PASS_SHARES = (0.005, 0.01, 0.02, 0.03, 0.04)


def pass_chance_table() -> str:
    """The chance that round 1's checkpoints call a group clean, at the default settings, when
    each clip is wrong with the given probability."""
    from drosomark.config import load_config
    from drosomark.protocol.review.audit import audit_checkpoints
    from drosomark.stats.bounds import false_clean_probability

    cfg = load_config()
    tol = float(cfg["audit"]["tolerance"])
    rungs = audit_checkpoints(cfg, 1)
    out = ["| share of wrong clips | chance round 1 calls the group clean |", "|---|---|"]
    for p in (*PASS_SHARES, tol):
        out.append(f"| {p:.1%} | {false_clean_probability(rungs, p):.1%} |")
    return "\n".join(out)


# Group sizes and wrong-clip counts at which the finite-group table is read.
FINITE_SIZES = (130, 160, 193, 300)
FINITE_WRONG = (1, 2, 3)


def finite_pass_table() -> str:
    """The chance that round 1's checkpoints call a group of a given size clean, with a given
    number of its clips wrong, at the default settings, before any census."""
    from drosomark.config import load_config
    from drosomark.protocol.review.audit import audit_checkpoints
    from drosomark.stats.bounds import finite_clean_probability

    rungs = list(audit_checkpoints(load_config(), 1))
    head = " | ".join(f"{w} wrong" for w in FINITE_WRONG)
    out = [f"| clips in the group | {head} |", "|---|" + "---|" * len(FINITE_WRONG)]
    for n in FINITE_SIZES:
        cells = " | ".join(f"{finite_clean_probability(rungs, n, w):.1%}" for w in FINITE_WRONG)
        out.append(f"| {n} | {cells} |")
    return "\n".join(out)


# ----------------------------------------------------------------------------------- the files

SECTIONS: dict[tuple[str, str], Callable[[], str]] = {
    ("docs/configuration.md", "settings-reference"): settings_reference,
    ("docs/marking.md", "mark-keys"): mark_keys,
    ("docs/reviewing.md", "review-keys"): review_keys,
    ("docs/spot-check.md", "checkpoints"): checkpoint_table,
    ("docs/spot-check.md", "pass-chance"): pass_chance_table,
    ("docs/spot-check.md", "finite-pass"): finite_pass_table,
}


def _span(text: str, name: str, where: str) -> tuple[int, int]:
    start, end = START.format(name), END.format(name)
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError(f"{where} needs exactly one {start} and one {end}")
    a, b = text.index(start) + len(start), text.index(end)
    if b < a:
        raise ValueError(f"{where}: {end} comes before {start}")
    return a, b


def current(path: str, name: str) -> str:
    """The section as the file holds it now, without its markers."""
    text = (REPO / path).read_text(encoding="utf-8")
    a, b = _span(text, name, path)
    return text[a:b].strip("\n")


def rendered(path: str, name: str, body: str) -> str:
    """The whole file with one section replaced by `body`."""
    text = (REPO / path).read_text(encoding="utf-8")
    a, b = _span(text, name, path)
    return text[:a] + "\n" + body + "\n" + text[b:]


def stale() -> list[str]:
    """The sections whose file text differs from what the code generates, as `path: name`."""
    return [f"{path}: {name}" for (path, name), make in SECTIONS.items()
            if current(path, name) != make().strip("\n")]


def build() -> list[str]:
    """Rewrite every stale section; return the ones rewritten."""
    done = []
    for (path, name), make in SECTIONS.items():
        body = make().strip("\n")
        if current(path, name) != body:
            (REPO / path).write_text(rendered(path, name, body), encoding="utf-8", newline="\n")
            done.append(f"{path}: {name}")
    return done


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Rewrite the generated sections of the docs.")
    ap.add_argument("--check", action="store_true",
                    help="list stale sections and exit 1, writing nothing")
    args = ap.parse_args(argv)
    if args.check:
        old = stale()
        for s in old:
            print(f"stale: {s}")
        return 1 if old else 0
    for s in build():
        print(f"rewrote {s}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
