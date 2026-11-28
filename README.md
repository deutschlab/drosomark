# drosomark

Annotation tools for multichannel recordings of Drosophila courtship song, or any other
recording with point and interval events.

- **Mark**: an annotator marks every event by hand, from scratch. The tool never proposes or
  moves a mark, and stores each one at the exact sample clicked. Use it for a test set.
- **Review**: a detector proposes events, and a reviewer accepts, fixes or rejects each clip.
  Use it for a training set.
- **Spot-check**: the review app re-checks a seeded random sample of the decisions and judges
  each group at fixed checkpoints, placed with exact binomial arithmetic so that a group whose
  share of wrong clips is at or above the tolerance is called clean with at most a set
  probability.
- **A versioned protocol**: when the project names a written convention, every sign-off records
  the version and hash of the marking rules it was made under. Each session logs the exact tool
  that made the marks.

Both apps run in the browser, on any number of channels and any sample rate, with label classes
and settings from one YAML file.

**Pre-release.** The commands and file formats may still change.

## Install

drosomark needs Python 3.11 or later. Check with `python3 --version`: the `python3` that comes
with the Xcode command-line tools on macOS is 3.9, too old; install a newer one from
[python.org](https://www.python.org/downloads/) or with a package manager.

Get the code and make a virtual environment for it:

```bash
git clone https://github.com/deutschlab/drosomark
cd drosomark
python3 -m venv .venv
```

On Windows, type `python` where these lines say `python3`.

Activate the environment. On macOS and Linux:

```bash
source .venv/bin/activate
```

On Windows:

```text
.venv\Scripts\activate
```

Then install drosomark with the two apps, from the `drosomark` folder:

```bash
python -m pip install ".[app]"
```

The examples are installed with the package. After a `git pull`, run the same line again to
update the tools. The extras in the brackets add optional parts: `app` the marking and review
apps, `hdf5` reading `.h5` clips, `dev` the tests and the linter. To add `.h5` clips as well:

```bash
python -m pip install ".[app,hdf5]"
```

Every command below runs in a terminal with the environment active. To open an app by
double-click instead, copy a launcher from `scripts/` into the project folder:
`launch_mark.command` and `launch_review.command` on macOS, the `.bat` files on Windows and the
`.sh` files on Linux. Each uses `DROSOMARK_PYTHON` if set, else the conda environment named by
`DROSOMARK_CONDA_ENV`, else a `.venv` in the project folder or the folder above it, else the
Python on the PATH; the comment at the top of each file says more.

## Mark: five minutes on the practice set

Copy the practice set to a new folder first: the app writes your marks into the folder it
opens. Make the copy outside the `drosomark` source folder, for example in the folder above it:

```bash
cd ..
drosomark example practice my_practice
drosomark mark --dir my_practice --annotator trainee
```

Mark the pulses and sine bouts in each clip, tick each class as checked, and sign the clip off.
Then compare your marks in `my_practice/annotations/trainee/` with `my_practice/answers.csv`.

## Review: five minutes on the practice set

```bash
drosomark example review_demo my_review_demo
drosomark review --dir my_review_demo --reviewer trainee
drosomark audit-report --dir my_review_demo
drosomark export --dir my_review_demo --out my_training_set
```

Fix the proposed marks and decide each clip, then switch to the spot-check in the sidebar.
`audit-report` prints the spot-check's result. `export` copies the marks of the clips that
train; its `manifest.csv` lists every candidate, with a `trains` column, and the audio stays in
`clips/`.

`other_rig` is a third practice set, for a different rig: one channel at 44.1 kHz with its own
classes, `click` and `trill`, on made-up test signals, not fly song. Copy it with
`drosomark example other_rig my_other_rig`. The examples live in `src/drosomark/examples/`, each
with a `make_*.py` script there that writes it again.

## Your own project

```bash
drosomark init my_project --annotators a1,a2
```

Put your clips in `my_project/clips/`, then, after you add the clips:

```bash
drosomark queue --dir my_project
drosomark handout --dir my_project --annotator a1 --out handout_a1
drosomark mark --dir handout_a1 --annotator a1
```

Each annotator marks in their own copy, made by `handout`; `pack` in that copy writes the zip
they send back, and `collect` brings it into your project. Between `init` and `handout`,
[Your own data](docs/your-own-data.md) has four steps: put your clips in `my_project/clips/`
(step 3), set the channels and bands (step 4), write the queue (step 5) and write down the
marking rules (step 6). The guide goes on to a first signed-off clip, and to a first reviewed
one.

Keep the test set and the training set apart. Cut the clips you mark by hand, for testing, and
the clips you review, for training, from different recordings, or from different rigs or days
when recordings share their acoustics. Clips from one recording share its noise, its fly and its
microphone, so a detector trained on some of them and tested on the others scores higher than it
will on new recordings. The reviewed clips are not a test set either: the detector chose them,
and its own timing sets the accepted marks, so they must never be used to evaluate it.
`drosomark check-disjoint` checks that the two projects share no clip and no identical audio,
and with a `clips.csv` in each, no recording.

## Documentation

- [Your own data, step by step](docs/your-own-data.md): from long recordings to clips, a
  project, a queue, a first signed-off clip and a first reviewed clip.
- [Adapting drosomark to your rig](docs/configuration.md): channels, sample rate, clip
  formats, label classes, keys and every setting.
- [Marking clips by hand](docs/marking.md): the guide for annotators.
- [Reviewing a detector's proposals](docs/reviewing.md): the guide for reviewers.
- [Test sets, agreement and scoring](docs/scoring.md): exporting the signed-off clips, comparing
  two annotators and scoring a detector.
- [The spot-check](docs/spot-check.md): the method, for a methods section.
- [Plugging in a detector](docs/detector-proposals.md): what a detector writes.
- [File formats](docs/file-formats.md): every file read and written.

## Development

```bash
uv venv --python 3.12 .venv
uv pip install -e ".[app,hdf5,dev]"   # -e: edits to the source take effect without a reinstall
.venv/bin/pytest
.venv/bin/ruff check .
.venv/bin/python scripts/build_docs.py
```

`scripts/build_docs.py` rewrites the parts of `docs/` generated from the code: the settings
reference, the key tables and the checkpoint table. A test fails when any of them is stale.

## Licence

BSD 3-Clause; see [LICENSE](LICENSE). To cite drosomark, use [CITATION.cff](CITATION.cff).
