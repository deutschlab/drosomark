"""The bundled examples: each settings file passes check-config, and the other-rig example, one
channel at 44.1 kHz with its own classes, opens in both apps."""
from __future__ import annotations

import importlib.util
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from drosomark import cli
from drosomark.config import load_config
from drosomark.readers import load_clip

REPO = Path(__file__).resolve().parents[1]
EXAMPLES = REPO / "examples"
OTHER = EXAMPLES / "other_rig"
# Folders the apps write into a project; never part of the shipped example.
WRITTEN = ("annotations", "review", "returns")


def example_configs() -> list[Path]:
    return sorted(EXAMPLES.glob("*/config.yaml"))


def _maker():
    spec = importlib.util.spec_from_file_location("make_other_rig",
                                                  EXAMPLES / "make_other_rig.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _copy(tmp_path: Path) -> Path:
    out = tmp_path / "other_rig"
    shutil.copytree(OTHER, out, ignore=shutil.ignore_patterns(*WRITTEN))
    return out


def test_there_are_three_bundled_examples():
    assert {p.parent.name for p in example_configs()} == {"practice", "review_demo", "other_rig"}


@pytest.mark.parametrize("config", example_configs(), ids=lambda p: p.parent.name)
def test_every_bundled_example_passes_check_config_at_its_own_rate(capsys, config):
    rates = {load_clip(f)[1] for f in (config.parent / "clips").iterdir()}
    assert len(rates) == 1
    code = cli.main(["check-config", str(config), "--rate", str(rates.pop())])
    out = capsys.readouterr().out
    assert code == 0 and out.rstrip().endswith("ok"), out


def test_the_other_rig_is_one_channel_at_44_1_khz_with_its_own_classes():
    cfg = load_config(OTHER / "config.yaml")
    assert cfg.n_channels == 1 and cfg["mains_fundamental_hz"] == 60.0
    assert [(c.name, c.kind, c.hotkey) for c in cfg.schema.classes] == [
        ("click", "point", "L"), ("trill", "interval", "T")]
    for f in (OTHER / "clips").iterdir():
        x, fs = load_clip(f, cfg.n_channels)
        assert fs == 44_100 and x.shape[1] == 1
    answers = pd.read_csv(OTHER / "answers.csv")
    assert set(answers["name"].dropna()) == {"click", "trill"}


def test_the_other_rig_is_small_and_its_outputs_are_not_tracked():
    size = sum(f.stat().st_size for f in OTHER.rglob("*") if f.is_file()
               and f.relative_to(OTHER).parts[0] not in WRITTEN)
    assert size < 300_000, size
    if (REPO / ".git").exists() and shutil.which("git"):
        for sub in WRITTEN:
            r = subprocess.run(["git", "check-ignore", "-q", f"examples/other_rig/{sub}/x.csv"],
                               cwd=REPO)
            assert r.returncode == 0, sub


def test_the_other_rig_is_the_one_its_script_writes(tmp_path):
    out = _maker().make_other_rig(tmp_path / "other")
    made = sorted(p.relative_to(out) for p in out.rglob("*") if p.is_file())
    shipped = sorted(p.relative_to(OTHER) for p in OTHER.rglob("*") if p.is_file()
                     and p.relative_to(OTHER).parts[0] not in WRITTEN)
    assert made == shipped
    for f in made:
        assert (OTHER / f).read_bytes() == (out / f).read_bytes(), f


def test_the_other_rig_opens_in_the_marking_app_with_its_own_keys(tmp_path, clicks):
    pytest.importorskip("streamlit")
    from test_app_mark import full_app, ok, read_ledger  # noqa: F401

    root = _copy(tmp_path)
    at = ok(full_app(root, annotator="trainee").run())
    assert not at.error and at.subheader[0].value.startswith("clip 1 of 3")
    assert {"mode_N", "mode_L", "mode_T"} <= {b.key for b in at.button}
    at.button(key="mode_L").click().run()
    clicks.append({"pick_w": [round(0.10 * 44_100)]})
    ok(at.run())
    saved = pd.read_csv(root / "annotations" / "trainee" / "other-01_annotations.csv")
    assert saved[["name", "start_seconds", "channel"]].values.tolist() == [
        ["click", round(0.10 * 44_100) / 44_100, 0]]


def test_the_other_rig_opens_in_the_review_app_with_its_proposals(tmp_path):
    pytest.importorskip("streamlit")
    from review_fixtures import wrapper
    from streamlit.testing.v1 import AppTest

    root = _copy(tmp_path)
    at = AppTest.from_file(str(wrapper(root, "trainee")), default_timeout=120).run()
    assert not at.exception, [e.message for e in at.exception]
    assert not at.error
    assert at.subheader[0].value.startswith("Review pile · clip 1 of 3 · key ")
    assert {"mode_L", "mode_T"} <= {str(b.key) for b in at.button}
