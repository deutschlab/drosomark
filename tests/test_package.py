"""The package reports one version everywhere, and a fresh checkout cannot change the bytes of a
convention file or of an example."""
from __future__ import annotations

import fnmatch
import importlib.metadata
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

import drosomark

REPO = Path(__file__).resolve().parents[1]
BINARY = {".wav", ".npz", ".npy", ".h5", ".hdf5", ".png"}


def test_the_version_is_one_value_in_the_package_its_metadata_and_pyproject():
    meta = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert drosomark.__version__ == importlib.metadata.version("drosomark") == meta["version"]


def _rules() -> list[tuple[str, set[str]]]:
    """The .gitattributes lines as (pattern, attributes)."""
    out = []
    for line in (REPO / ".gitattributes").read_text(encoding="utf-8").splitlines():
        words = line.split("#", 1)[0].split()
        if words:
            out.append((words[0], set(words[1:])))
    return out


def _attrs(path: Path) -> set[str]:
    """The attributes of `path`: the last matching line wins for each, as in git."""
    got: dict[str, str] = {}
    for pattern, attrs in _rules():
        if fnmatch.fnmatch(path.name, pattern):
            for a in attrs:
                key = a.split("=", 1)[0].lstrip("-")
                got[key] = a
            if "binary" in attrs:
                got.pop("eol", None)
                got["text"] = "-text"
    return set(got.values())


def _example_files() -> list[Path]:
    return sorted(p for p in (REPO / "src" / "drosomark" / "examples").rglob("*") if p.is_file()
                  and "__pycache__" not in p.parts)


def test_every_convention_and_example_text_file_is_checked_out_with_lf():
    files = [p for p in _example_files() if p.suffix not in BINARY]
    files += [REPO / "README.md", REPO / "CITATION.cff", REPO / "pyproject.toml",
              *sorted((REPO / "docs").glob("*.md"))]
    assert any(p.name == "convention.md" for p in files)
    assert len(files) >= 20
    for p in files:
        assert {"text", "eol=lf"} <= _attrs(p), p.relative_to(REPO)


def test_example_audio_is_binary_and_the_batch_launchers_use_crlf():
    audio = [p for p in _example_files() if p.suffix in BINARY]
    assert audio
    for p in audio:
        assert "-text" in _attrs(p) and not any(a.startswith("eol") for a in _attrs(p)), p
    bats = sorted((REPO / "scripts").glob("*.bat"))
    assert bats
    for p in bats:
        assert "eol=crlf" in _attrs(p), p


def test_git_reads_the_attributes_the_same_way():
    if not (REPO / ".git").exists() or not shutil.which("git"):
        pytest.skip("not a git checkout")
    ex = "src/drosomark/examples/practice"
    paths = [f"{ex}/convention.md", f"{ex}/answers.csv", f"{ex}/clips/practice-01.wav",
             "scripts/launch_mark.bat"]
    out = subprocess.run(["git", "check-attr", "text", "eol", "--", *paths], cwd=REPO,
                         check=True, capture_output=True, text=True).stdout
    got = {tuple(line.split(": ")) for line in out.splitlines()}
    assert (f"{ex}/convention.md", "eol", "lf") in got
    assert (f"{ex}/answers.csv", "eol", "lf") in got
    assert (f"{ex}/clips/practice-01.wav", "text", "unset") in got
    assert ("scripts/launch_mark.bat", "eol", "crlf") in got


def test_ci_runs_every_python_the_package_claims_on_three_systems_with_read_only_access():
    import yaml

    flow = yaml.safe_load((REPO / ".github" / "workflows" / "tests.yml").read_text(
        encoding="utf-8"))
    assert flow["permissions"] == {"contents": "read"}
    job = flow["jobs"]["test"]
    matrix = job["strategy"]["matrix"]
    meta = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    claimed = sorted(c.rsplit(" :: ", 1)[1] for c in meta["classifiers"]
                     if c.startswith("Programming Language :: Python :: 3."))
    assert sorted(matrix["python"]) == claimed
    assert min(claimed, key=lambda v: tuple(map(int, v.split(".")))) == \
        meta["requires-python"].removeprefix(">=")
    assert set(matrix["os"]) == {"ubuntu-latest", "macos-latest", "windows-latest"}
    legs = {(o, v) for o in matrix["os"] for v in matrix["python"]} - {
        (e["os"], e["python"]) for e in matrix.get("exclude", [])}
    newest = max(claimed, key=lambda v: tuple(map(int, v.split("."))))
    # Every claimed Python on Linux and macOS; Windows on the newest one.
    assert {v for o, v in legs if o == "ubuntu-latest"} == set(claimed)
    assert {v for o, v in legs if o == "macos-latest"} == set(claimed)
    assert {v for o, v in legs if o == "windows-latest"} == {newest}
    uses = [s["uses"] for s in job["steps"] if "uses" in s]
    # Each action is taken at a major-version tag.
    assert uses and all(u.rsplit("@", 1)[1].lstrip("v").isdigit() for u in uses), uses
    run = "\n".join(s.get("run", "") for s in job["steps"])
    assert "ruff check" in run and "pytest --run-slow" in run


def test_the_examples_are_package_data_inside_the_installed_package():
    from drosomark import cli

    here = cli.examples_dir()
    assert here.parent == Path(drosomark.__file__).resolve().parent
    assert {p.name for p in here.iterdir() if p.is_dir() and p.name != "__pycache__"} == \
        set(cli.EXAMPLES)
