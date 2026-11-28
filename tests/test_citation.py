"""CITATION.cff stays in step with the package metadata."""
import tomllib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_citation_matches_the_package():
    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert cff["cff-version"] == "1.2.0"
    assert cff["title"] == meta["name"]
    assert str(cff["version"]) == meta["version"]
    assert cff["repository-code"] == meta["urls"]["Repository"]
    assert cff["authors"] and all(a.get("family-names") for a in cff["authors"])


def test_the_sdist_carries_the_citation_and_the_abstract_states_the_spot_check_guarantee():
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "CITATION.cff" in meta["tool"]["hatch"]["build"]["targets"]["sdist"]["include"]
    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    text = " ".join([cff["abstract"], meta["project"]["description"]]).lower()
    assert "probability at most" in text
    for overclaim in ("exact upper bound", "measured error rate"):
        assert overclaim not in text, overclaim
