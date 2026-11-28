"""The documentation states only what the code does: every generated section is current, and every
key, label, column, setting and command the docs name exists in the code."""
from __future__ import annotations

import importlib.util
import re
import shlex
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from drosomark import cli
from drosomark.config import load_config
from drosomark.protocol import gold, ledger, marks, queue, returns, score
from drosomark.protocol.review import candidates, disjoint, training
from drosomark.protocol.review import ledger as rl
from drosomark.readers import Hdf5Reader, NpyReader, NpzReader

REPO = Path(__file__).resolve().parents[1]
DOCS = REPO / "docs"
README = REPO / "README.md"
REBUILD = "run .venv/bin/python scripts/build_docs.py"
# A name in backticks ending in one of these is a file, such as `export.json`, not a setting.
FILE_SUFFIXES = {"csv", "json", "md", "txt", "yaml", "zip"}
_GENERATED = re.compile(r"<!-- generated:([\w-]+) start -->.*?<!-- generated:\1 end -->", re.S)


def build_docs():
    spec = importlib.util.spec_from_file_location("build_docs", REPO / "scripts" / "build_docs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pages() -> list[Path]:
    return [README, *sorted(DOCS.glob("*.md"))]


def by_hand(path: Path) -> str:
    """A page's text without its generated sections."""
    return _GENERATED.sub("", path.read_text(encoding="utf-8"))


def fenced(path: Path, lang: str) -> list[str]:
    return re.findall(rf"```{lang}\n(.*?)```", path.read_text(encoding="utf-8"), re.S)


# ----------------------------------------------------------------------- the generated sections

def test_every_generated_section_is_current():
    pytest.importorskip("streamlit")
    stale = build_docs().stale()
    assert not stale, f"stale generated docs: {stale}; {REBUILD}"


def test_every_generated_section_has_both_markers_once():
    for (path, name) in build_docs().SECTIONS:
        text = (REPO / path).read_text(encoding="utf-8")
        assert text.count(f"<!-- generated:{name} start -->") == 1, (path, name)
        assert text.count(f"<!-- generated:{name} end -->") == 1, (path, name)


def _leaves(d: dict, prefix: str = "") -> set[str]:
    out = set()
    for k, v in d.items():
        path = f"{prefix}{k}"
        if isinstance(v, dict) and v and path != "assignment.person_of":
            out |= _leaves(v, path + ".")
        else:
            out.add(path)
    return out


def test_the_settings_reference_lists_every_setting_and_nothing_else():
    rows = build_docs().settings_rows(
        (REPO / "src" / "drosomark" / "default.yaml").read_text(encoding="utf-8"))
    listed = {r["path"] for r in rows if not r["section"]}
    leaves = _leaves(load_config().raw)
    # A flow mapping such as `{window_s: ..., fmin_hz: ...}` is one row that covers its keys.
    covered = {leaf for leaf in leaves
               if any(leaf == p or leaf.startswith(p + ".") for p in listed)}
    assert covered == leaves
    assert all(any(leaf == p or leaf.startswith(p + ".") for leaf in leaves) for p in listed)


def test_every_setting_in_the_reference_has_a_description():
    rows = build_docs().settings_rows(
        (REPO / "src" / "drosomark" / "default.yaml").read_text(encoding="utf-8"))
    tops = {r["path"]: r for r in rows if r["depth"] == 0}
    bare = [r["path"] for r in rows if not r["section"] and not r["doc"]
            and not tops[r["path"].split(".")[0]]["doc"]]
    assert not bare


def test_the_settings_parser_reads_comments_continuations_and_quoted_hashes():
    text = ('# about a\na:\n  b: 1   # first\n         # second\n        # not a continuation\n'
            '  c: "x # y"  # the c\n\n# above d\nd: [1, 2]\n')
    rows = {r["path"]: r for r in build_docs().settings_rows(text)}
    assert rows["a"]["doc"] == ["about a"] and rows["a"]["section"]
    assert rows["a.b"]["doc"] == ["first", "second"]
    assert rows["a.c"]["value"] == ['"x # y"']
    assert rows["a.c"]["doc"] == ["not a continuation", "the c"]
    assert rows["d"]["doc"] == ["above d"] and not rows["d"]["section"]


# ------------------------------------------------------------------------------ keys and labels

_KBD = re.compile(r"<kbd(\s+data-key=\"([^\"]+)\")?>([^<]+)</kbd>")


def _expected_key(app, cfg, ref: str) -> str:
    kind, _, name = ref.partition(":")
    if kind == "class":
        return cfg.schema.get(name).hotkey.upper()
    if kind == "class_all":
        return "Shift+" + cfg.schema.get(name).hotkey.upper()
    if kind == "verdict":
        return app.verdict_keys(cfg.schema)[name]
    if ref == "verdicts":
        keys = list(app.verdict_keys(cfg.schema).values())
        return f"{keys[0]}-{keys[-1]}"
    return app.KEYS[ref][0]


@pytest.mark.parametrize("page, module", [("marking.md", "mark"), ("reviewing.md", "review")])
def test_every_key_a_guide_names_is_the_key_the_app_binds(page, module):
    pytest.importorskip("streamlit")
    app = importlib.import_module(f"drosomark.apps.{module}")
    cfg = load_config()
    text = by_hand(DOCS / page)
    found = _KBD.findall(text)
    assert len(found) >= 8, found
    assert len(found) == text.count("<kbd"), f"{page}: a <kbd> tag the check cannot read"
    for _, ref, shown in found:
        assert ref, f"{page}: <kbd>{shown}</kbd> has no data-key naming the binding"
        assert shown == _expected_key(app, cfg, ref), (page, ref, shown)


def test_every_on_screen_label_the_docs_quote_is_in_the_code():
    source = "\n".join(p.read_text(encoding="utf-8")
                       for p in (REPO / "src" / "drosomark").rglob("*.py"))
    found = [" ".join(s.split()) for p in pages()
             for s in re.findall(r"<samp>([^<]+)</samp>", by_hand(p))]
    assert len(found) >= 10
    assert len(found) == sum(by_hand(p).count("<samp>") for p in pages())
    for label in found:
        assert label.removesuffix(" …") in source, label


# ------------------------------------------------------------------------------------- columns

def _expected_columns() -> dict[str, list[str]]:
    n = len(rl.STAMP_COLUMNS)
    assert list(rl.DECISION_COLUMNS[-n:]) == list(rl.STAMP_COLUMNS)
    assert list(rl.AUDIT_COLUMNS[-n:]) == list(rl.STAMP_COLUMNS)
    return {
        "queue": list(queue.QUEUE_COLUMNS),
        "marks": list(marks.COLUMNS),
        "ledger": list(ledger.REVIEW_COLUMNS),
        "candidates": ["clip_key", candidates.CHANNEL_COLUMN],
        "proposals": [*candidates.PROPOSAL_COLUMNS, candidates.CHANNEL_COLUMN],
        "decisions": list(rl.DECISION_COLUMNS[:-n]),
        "audit": list(rl.AUDIT_COLUMNS[:-n]),
        "stamps": list(rl.STAMP_COLUMNS),
        "spot_order": list(rl.ORDER_COLUMNS),
        "spot_rounds": list(rl.ROUND_COLUMNS),
        "manifest": list(training.MANIFEST_COLUMNS),
        "collected": list(returns.COLLECTED_COLUMNS),
        "gold_manifest": list(gold.MANIFEST_COLUMNS),
        "score": list(score.COLUMNS),
        "clips_table": list(disjoint.TABLE_COLUMNS),
    }


def _doc_tables() -> dict[str, list[str]]:
    text = (DOCS / "file-formats.md").read_text(encoding="utf-8")
    out = {}
    for m in re.finditer(r"<!-- columns:(\w+) -->\n((?:\|.*\n)+)", text):
        rows = m.group(2).splitlines()[2:]
        out[m.group(1)] = [re.match(r"\| `([^`]+)` \|", r).group(1) for r in rows]
    return out


def test_every_column_table_in_file_formats_matches_the_code_both_ways():
    docs, code = _doc_tables(), _expected_columns()
    assert set(docs) == set(code), "a columns table is missing from the doc, or not checked"
    for name, cols in code.items():
        assert docs[name] == cols, (name, docs[name], cols)


def test_a_real_export_starts_with_the_manifest_columns_and_lists_every_candidate(tmp_path):
    from drosomark.protocol.review.project import ReviewProject

    root = tmp_path / "demo"
    shutil.copytree(REPO / "src" / "drosomark" / "examples" / "review_demo", root,
                    ignore=shutil.ignore_patterns("review"))
    cfg = load_config(root / "config.yaml")
    out = ReviewProject.open(cfg, root, cli.clip_files(root)).export_training(tmp_path / "out")
    got = pd.read_csv(out, dtype=str)
    cols = list(training.MANIFEST_COLUMNS)
    assert list(got.columns[:len(cols)]) == cols
    per_class = [f"{c}_{s}" for c in cfg.schema.names for s in ("proposed", "moved", "added")]
    assert set(per_class) <= set(got.columns)
    cands = pd.read_csv(root / "candidates.csv", dtype=str)
    assert set(cands.columns) <= set(got.columns)
    assert sorted(got["clip_key"]) == sorted(cands["clip_key"])
    assert (tmp_path / "out" / "export.json").is_file()


def test_the_clip_formats_named_in_file_formats_are_the_readers_defaults():
    text = (DOCS / "file-formats.md").read_text(encoding="utf-8")
    npz, npy, h5 = NpzReader(), NpyReader(), Hdf5Reader()
    assert f"the key `{npz.data_key}` and the rate under the key `{npz.rate_key}`" in text
    assert f'`clip.json` holding `{{"{npy.rate_key}": 10000}}`' in text
    assert f"the dataset `{h5.dataset}`; the rate `{h5.rate_key}`" in text
    from drosomark.readers import registered_extensions
    for ext in registered_extensions():
        assert f"`{ext}`" in text, ext


def test_the_file_names_in_file_formats_are_the_code_constants():
    text = (DOCS / "file-formats.md").read_text(encoding="utf-8")
    for name in (queue.QUEUE_FILE, ledger.REVIEW_LEDGER, candidates.CANDIDATES_FILE,
                 rl.DECISIONS_FILE, rl.AUDIT_FILE, rl.ORDER_FILE, rl.ROUNDS_FILE, rl.TOOL_LOG,
                 marks.ANNOTATION_SUFFIX, candidates.PROPOSALS_SUFFIX, cli.CLIPS_DIR + "/",
                 queue.QUEUE_RECORD, returns.COLLECTED_FILE):
        assert name in text, name


# ------------------------------------------------------------------------- settings and links

def test_every_setting_the_docs_name_exists():
    raw = load_config().raw
    names = set()
    for p in pages():
        for m in re.findall(r"`([a-z_]+(?:\.[a-z_]+)+)`", by_hand(p)):
            if m.split(".")[0] in raw and m.rsplit(".", 1)[1] not in FILE_SUFFIXES:
                names.add(m)
    assert len(names) >= 20
    for n in names:
        node = raw
        for part in n.split("."):
            assert isinstance(node, dict) and part in node, n
            node = node[part]


def test_every_relative_link_in_the_docs_resolves():
    for p in pages():
        for target in re.findall(r"\]\(([^)#]+)\)", p.read_text(encoding="utf-8")):
            if "://" not in target:
                assert (p.parent / target).exists(), (p.name, target)


# ------------------------------------------------------------------------------------ commands

def commands() -> list[tuple[str, list[str]]]:
    out = []
    for p in pages():
        for block in fenced(p, "bash"):
            for line in block.splitlines():
                words = shlex.split(line, comments=True)
                if words and words[0] == "drosomark":
                    out.append((p.name, words[1:]))
    return out


def test_the_docs_show_every_subcommand():
    used = {args[0] for _, args in commands()}
    sub = next(a for a in cli.build_parser()._actions if a.dest == "command")
    assert used == set(sub.choices)


@pytest.mark.parametrize("page, args", commands(), ids=lambda v: " ".join(v)
                         if isinstance(v, list) else v)
def test_every_command_in_the_docs_parses(page, args):
    try:
        cli.build_parser().parse_args(args)
    except SystemExit as exc:
        pytest.fail(f"{page}: `drosomark {' '.join(args)}` does not parse ({exc.code})")


def test_every_path_a_readme_command_copies_exists():
    for block in fenced(README, "bash"):
        for line in block.splitlines():
            words = shlex.split(line, comments=True)
            if words[:2] == ["cp", "-r"]:
                assert (REPO / words[2]).is_dir(), words[2]


# ------------------------------------------------------------------- settings blocks in the docs

@pytest.mark.parametrize("block", fenced(DOCS / "configuration.md", "yaml"),
                         ids=lambda b: b.split(":")[0])
def test_every_settings_block_in_configuration_passes_check_config_and_both_apps(block, tmp_path):
    from drosomark.readers import reset_readers

    (module,) = fenced(DOCS / "configuration.md", "python")
    (tmp_path / "my_rig_reader.py").write_text(module, encoding="utf-8")
    path = tmp_path / "config.yaml"
    path.write_text(block, encoding="utf-8")
    try:
        assert cli.main(["check-config", str(path), "--rate", "10000"]) == 0
        if importlib.util.find_spec("streamlit") is not None:
            from drosomark.apps import mark, review

            schema = load_config(path).schema
            mark.check_hotkeys(schema)
            review.check_hotkeys(schema)
    finally:
        sys.modules.pop("my_rig_reader", None)
        reset_readers()


def test_the_reader_module_in_configuration_reads_a_clip_the_tools_list(tmp_path):
    from drosomark.readers import load_clip, reset_readers

    (module,) = fenced(DOCS / "configuration.md", "python")
    assert cli.main(["init", str(tmp_path / "p")]) == 0
    root = tmp_path / "p"
    (root / "my_rig_reader.py").write_text(module, encoding="utf-8")
    text = (root / "config.yaml").read_text(encoding="utf-8")
    (root / "config.yaml").write_text(text.replace("readers: []", "readers: [my_rig_reader]"),
                                      encoding="utf-8")
    x = (np.arange(4000, dtype="<i2") % 100).astype("<i2")
    x.tofile(root / "clips" / "rig-01.dat")
    try:
        assert cli.main(["queue", "--dir", str(root)]) == 0
        got, fs = load_clip(root / "clips" / "rig-01.dat")
        assert fs == 10_000 and got.shape == (1000, 4)
    finally:
        sys.modules.pop("my_rig_reader", None)
        reset_readers()


# ------------------------------------------------------------------------------ the detector

def test_the_detector_example_runs_and_writes_a_project_the_review_reads(tmp_path):
    from drosomark.protocol.review.project import ReviewProject

    (code,) = fenced(DOCS / "detector-proposals.md", "python")
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, check=True)
    root = tmp_path / "detector_demo"
    cfg = load_config(root / "config.yaml")
    rp = ReviewProject.open(cfg, root, cli.clip_files(root))
    assert rp.cands.keys == ["clip-01"]
    from drosomark.readers import load_clip
    x, fs = load_clip(root / "clips" / "clip-01.wav")
    got = candidates.read_proposals(rp.paths.proposals("clip-01"), cfg.schema, fs, len(x), 1)
    assert [n for n, _ in got.points["pulse"]] == [2000, 5000, 8000]
    assert candidates.read_detector(root)["name"] == "toy threshold"
    assert cli.main(["check-config", str(root / "config.yaml"), "--rate", str(fs)]) == 0


def test_the_detector_example_refuses_a_folder_that_exists(tmp_path):
    (code,) = fenced(DOCS / "detector-proposals.md", "python")
    (tmp_path / "detector_demo").mkdir()
    (tmp_path / "detector_demo" / "config.yaml").write_text("mine\n")
    run = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True,
                         text=True)
    assert run.returncode != 0 and "already exists" in run.stderr
    assert (tmp_path / "detector_demo" / "config.yaml").read_text() == "mine\n"
    assert sorted(p.name for p in (tmp_path / "detector_demo").iterdir()) == ["config.yaml"]


# --------------------------------------------------------------------------------- packaging

def test_the_sdist_carries_the_docs_and_the_metadata_names_the_repository():
    meta = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    assert "docs/" in meta["tool"]["hatch"]["build"]["targets"]["sdist"]["include"]
    project = meta["project"]
    assert project["urls"]["Repository"] == "https://github.com/deutschlab/drosomark"
    assert project["version"] == "0.0.1" and project["keywords"]
    # One licence, stated once: the SPDX expression, not a classifier as well.
    assert project["license"] == "BSD-3-Clause" and project["license-files"] == ["LICENSE"]
    assert not any(c.startswith("License ::") for c in project["classifiers"])
    assert "LICENSE" in meta["tool"]["hatch"]["build"]["targets"]["sdist"]["include"]
    import yaml
    cff = yaml.safe_load((REPO / "CITATION.cff").read_text(encoding="utf-8"))
    assert cff["license"] == "BSD-3-Clause"
    # The copyright holder is the cited author.
    author = cff["authors"][0]
    text = (REPO / "LICENSE").read_text(encoding="utf-8")
    assert text.startswith("BSD 3-Clause License\n")
    assert f"Copyright (c) 2026, {author['given-names']} {author['family-names']}\n" in text
    assert "Neither the name of the copyright holder" in text
