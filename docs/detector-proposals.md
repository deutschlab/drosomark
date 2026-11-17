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

Times are seconds from the start of the clip and are rounded to the nearest sample. A file with
an unknown class, a time outside the clip, or a channel out of range is refused when the clip
is opened. [file-formats.md](file-formats.md) lists every column.

## A minimal example

This writes a one-channel clip of synthetic clicks, runs a toy threshold detector on it, and
writes what the review app needs. Replace `detect` with your own detector.

```python
from pathlib import Path

import numpy as np
from scipy.io import wavfile

FS = 10_000
project = Path("my_project")
(project / "clips").mkdir(parents=True, exist_ok=True)
(project / "proposals").mkdir(exist_ok=True)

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
(project / "config.yaml").write_text("assignment:\n  annotators: [r1]\n")
```

Then review it:

```bash
drosomark review --dir my_project --reviewer r1
```

To try the review app without a detector of your own, copy `examples/review_demo`: its
proposals come from an imaginary detector with deliberate errors, and
`examples/make_review_demo.py` shows how they were written.
