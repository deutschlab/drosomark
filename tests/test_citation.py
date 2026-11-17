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
