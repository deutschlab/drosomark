# drosomark

Annotation tools for multichannel recordings of Drosophila courtship song, or any other
recording with point and interval events.

- **Mark**: an annotator marks every event by hand, from scratch. The tool never proposes or
  moves a mark, and stores each one at the exact sample clicked. Use it for a test set.
- **Review**: a detector proposes events, and a reviewer accepts, fixes or rejects each clip.
  Use it for a training set.
- **Spot-check**: the review app re-checks a seeded random sample of the decisions and judges
  each group at fixed checkpoints, placed with exact binomial arithmetic so that a group whose
  share of wrong clips is at the tolerance is called clean with a known, small probability.
- **A versioned protocol**: every sign-off records the version and hash of the written marking
  rules it was made under, and each session logs the exact tool that made the marks.

Both apps run in the browser, on any number of channels and any sample rate, with label classes
and settings from one YAML file.

**Pre-release.** The commands and file formats may still change, and there is no licence yet,
so ask before reusing the code.

## Install

From a copy of this repository, with Python 3.11 or later:

```bash
pip install ".[app]"
pip install ".[app,hdf5]"
```

The second line adds reading `.h5` clips.

## Mark: five minutes on the practice set

Copy the practice set first: the app writes your marks into the folder it opens.

```bash
cp -r examples/practice my_practice
drosomark mark --dir my_practice --annotator trainee
```

Mark the pulses and sine bouts in each clip, tick each class as checked, and sign the clip off.
Then compare your marks in `my_practice/annotations/trainee/` with `my_practice/answers.csv`.

## Review: five minutes on the practice set

```bash
cp -r examples/review_demo my_review_demo
drosomark review --dir my_review_demo --reviewer trainee
drosomark audit-report --dir my_review_demo
drosomark export --dir my_review_demo --out my_training_set
```

Fix the proposed marks and decide each clip, then switch to the spot-check in the sidebar.
`audit-report` prints the spot-check's result. `export` copies the marks of the clips that
train, with a `manifest.csv`; the audio stays in `clips/`.

`examples/other_rig` is a third practice set, for a different rig: one channel at 44.1 kHz with
its own classes, `click` and `trill`. Each example has a `make_*.py` script in `examples/` that
writes it again.

## Your own project

```bash
drosomark init my_project --annotators a1,a2
drosomark queue --dir my_project
drosomark mark --dir my_project --annotator a1
```

Between `init` and `mark`, [Your own data](docs/your-own-data.md) has four steps: put your
clips in `my_project/clips/` (step 3), set the channels and bands (step 4), write the queue
(step 5) and write down the marking rules (step 6). The guide goes on to a first signed-off clip,
and to a first reviewed one.

## Documentation

- [Your own data, step by step](docs/your-own-data.md): from long recordings to clips, a
  project, a queue, a first signed-off clip and a first reviewed clip.
- [Adapting drosomark to your rig](docs/configuration.md): channels, sample rate, clip
  formats, label classes, keys and every setting.
- [Marking clips by hand](docs/marking.md): the guide for annotators.
- [Reviewing a detector's proposals](docs/reviewing.md): the guide for reviewers.
- [The spot-check](docs/spot-check.md): the method, for a methods section.
- [Plugging in a detector](docs/detector-proposals.md): what a detector writes.
- [File formats](docs/file-formats.md): every file read and written.

## Development

```bash
uv venv --python 3.12 .venv
uv pip install -e ".[app,hdf5,dev]"
.venv/bin/pytest
python scripts/build_docs.py
```

`scripts/build_docs.py` rewrites the parts of `docs/` generated from the code: the settings
reference, the key tables and the checkpoint table. A test fails when any of them is stale.
