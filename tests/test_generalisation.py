"""Nothing assumes one rig: other rates, channel counts and label schemas work."""
import numpy as np
import pytest

from drosomark.protocol import marks as mk
from drosomark.protocol.ledger import read_ledger, sign_off
from drosomark.schema import LabelClass, LabelSchema


def _cls(name, kind, key):
    return LabelClass(name, kind, key, 0.05, "#000000")


SCHEMAS = {
    "default": LabelSchema((_cls("pulse", "point", "P"), _cls("sine", "interval", "S"))),
    "point-only": LabelSchema((_cls("click", "point", "C"),)),
    "interval-only": LabelSchema((_cls("buzz", "interval", "B"),)),
    "three-class": LabelSchema((_cls("tick", "point", "T"), _cls("hum", "interval", "H"),
                                _cls("chirp", "point", "R"))),
}


def _fill(marks: mk.Marks, rng: np.random.Generator, n_samples: int) -> None:
    """Random marks on every class, points kept further apart than the duplicate warning."""
    gap = int(0.01 * marks.fs)                                        # 10 ms, above 5 ms
    for cls in marks.schema.classes:
        starts = np.sort(rng.choice(np.arange(0, n_samples - 2 * gap, gap), 6, replace=False))
        for s in starts:
            ch = int(rng.integers(marks.n_channels))
            if cls.kind == "point":
                marks.add_point(cls.name, int(s), ch)
            else:
                marks.add_interval(cls.name, int(s), int(s + rng.integers(1, gap)), ch)


@pytest.mark.parametrize("schema_name", list(SCHEMAS))
@pytest.mark.parametrize("n_channels", [1, 16])
@pytest.mark.parametrize("fs", [8_000, 22_050, 44_100, 96_000])
def test_marks_round_trip_and_sign_off_at_any_rate_channels_and_schema(tmp_path, fs, n_channels,
                                                                       schema_name):
    schema = SCHEMAS[schema_name]
    n_samples = 600 * fs                                              # a ten-minute clip
    rng = np.random.default_rng(fs + n_channels)
    marks = mk.Marks(fs=fs, schema=schema, n_channels=n_channels)
    _fill(marks, rng, n_samples)

    folder = tmp_path / "annotations" / "a1"
    folder.mkdir(parents=True)
    path = mk.annotation_path(folder, "clip-01")
    mk.write_marks(marks, path)
    back = mk.read_marks(path, fs, schema, n_channels, n_samples=n_samples)
    assert back.points == marks.points and back.intervals == marks.intervals
    assert len(mk.read_annotation(path, schema, n_channels)) == 6 * len(schema.classes)

    ledger = tmp_path / "annotations" / "reviewed.csv"
    res = sign_off(ledger, "a1", ["clip-01"], schema=schema, annotators=["a1"],
                   queue_keys=["clip-01"], assigned=["clip-01"], annotator_dir=folder,
                   clip_rate={"clip-01": fs}, clip_channels={"clip-01": n_channels},
                   duplicate_warn_ms=5.0)
    assert res.n_mine == 1
    row = read_ledger(ledger, schema, ["a1"]).iloc[0]
    assert row["classes"] == "|".join(schema.names)
