# Plugging in a detector

The review app does not run a detector. Any detector, in any language, plugs in by writing two
kinds of file into the project folder, next to `clips/`:

- `candidates.csv`: the clips to review, one `clip_key` per row. An optional `channel` column
  names the channel shown first, and any other columns (a group, a cluster, a bucket, a note)
  can be named in the settings.
- `proposals/<clip_key>_proposals.csv`: one file per candidate, with the columns `name`,
  `start_seconds`, `stop_seconds` and, optionally, `channel`. `name` is one of the project's
  classes. A point has its stop equal to its start, or blank; an interval has its stop after its
  start. A clip with nothing proposed still gets a file, with just the header.
- `proposals/detector.json`, optional: which detector wrote the proposals. `name` and `version`
  are required; `parameters_sha256` and `timing` (how it places a point, such as
  `envelope peak`) are optional. Every decision records a hash of this file and the export
  copies it into `export.json`, so a training set can be traced to the detector run behind it.

A review set holds only what the detector chose: candidates it picked, rejects that are its
false alarms, and accepted points at its own timing. Add a bucket of clips drawn uniformly at
random to `candidates.csv`, named by a column such as `source` with `audit.bucket_column` set to
it, so that song the detector misses can reach the set, and so the spot-check judges that bucket
on its own. Accepted review labels follow the detector, so never use them to evaluate it;
[reviewing.md](reviewing.md) says more.

Times are seconds from the start of the clip and are rounded to the nearest sample. A file with
an unknown class, a time outside the clip, or a channel out of range is refused when the clip
is opened. [file-formats.md](file-formats.md) lists every column.

## A minimal example

This writes a one-channel clip of synthetic clicks into a new folder, `detector_demo`, runs a
toy threshold detector on it, and writes what the review app needs. It stops if the folder
exists, so it never replaces a project's settings or clips. Replace `detect` with your own
detector.

```python
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

FS = 10_000
project = Path("detector_demo")       # a new folder; the example never writes into a project
if project.exists():
    raise SystemExit(f"{project} already exists. Choose a new folder name.")
(project / "clips").mkdir(parents=True)
(project / "proposals").mkdir()

# A clip: noise with three short pulses.
rng = np.random.default_rng(0)
x = 0.01 * rng.standard_normal(FS)
for t in (0.2, 0.5, 0.8):
    x[round(t * FS)] += 0.5
wavfile.write(project / "clips" / "clip-01.wav", FS, x.astype(np.float32))


def detect(x, fs):
    """Toy detector: every sample above 10 times the median magnitude is a pulse."""
    peaks = np.flatnonzero(np.abs(x) > 10 * np.median(np.abs(x)))
    return [("pulse", n / fs, n / fs, 0) for n in peaks]


rows = ["name,start_seconds,stop_seconds,channel"]
for name, start, stop, channel in detect(x, FS):
    rows.append(f"{name},{start},{stop},{channel}")
(project / "proposals" / "clip-01_proposals.csv").write_text("\n".join(rows) + "\n")
(project / "candidates.csv").write_text("clip_key\nclip-01\n")
(project / "proposals" / "detector.json").write_text(json.dumps(
    {"name": "toy threshold", "version": "1", "timing": "largest sample"}))
(project / "config.yaml").write_text("assignment:\n  annotators: [r1]\n")
```

Then review it:

```bash
drosomark review --dir detector_demo --reviewer r1
```

To try the review app without a detector of your own, copy the review example with
`drosomark example review_demo my_review_demo`: its proposals come from an imaginary detector
with deliberate errors, and `src/drosomark/examples/make_review_demo.py` shows how they were
written.
