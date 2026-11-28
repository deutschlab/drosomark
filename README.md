# drosomark

Annotation tools for multichannel recordings of Drosophila courtship song. They work for any
recording whose events are points (a pulse) or intervals (a sine bout).

drosomark has two apps:

- **Mark.** An annotator marks every event by hand. The app never proposes or moves a mark, and
  stores each one at the sample clicked. Use it to build a test set.
- **Review.** A detector proposes events, and a reviewer accepts, fixes or rejects each clip.
  Use it to build a training set.

The review app also runs a spot-check. It re-checks a random sample of the reviewed clips, in a
fixed order set by a seed, and calls a group of clips clean only at set checkpoints. The
checkpoints come from exact binomial calculations. With the default settings, a group in which 5%
or more of the clips are wrong is called clean with a probability of at most 1%, over all rounds
together.

Each project can name a written marking convention. Every sign-off then records the version and
hash of the rules it was made under, and every session logs the exact version of the tool.

Both apps run in the browser. They work with any number of channels and any sample rate, and the
label classes and settings come from one YAML file.

The tools are a pre-release: commands and file formats may still change.

## How the pieces fit

Cut your recordings into clips, then split them by recording into two sets. The test set is
marked by hand and never trains anything. The training set starts from a detector's proposals,
which a reviewer checks. Each box names the drosomark command for that step.

```mermaid
flowchart TD
    rec["Long recordings"] --> cut["Cut them into clips<br/>(your own script)"]
    cut -->|"some recordings"| t1
    cut -->|"other recordings"| r1

    subgraph test["Test set: marked by hand"]
        t1["init, queue"] --> t2["handout: one copy per annotator"]
        t2 --> t3["mark and sign off"]
        t3 --> t4["pack, then collect"]
        t4 --> t5["gold-export"]
        t4 --> t6["agreement between two annotators"]
    end

    subgraph train["Training set: detector proposals, reviewed"]
        r1["init --review, add clips<br/>and the detector's proposals"] --> r2["review: accept, fix or reject each clip"]
        r2 --> r3["spot-check a random sample"]
        r3 --> r4["audit-report, export"]
    end

    test <-.->|"check-disjoint: no shared<br/>recording or audio"| train
    r4 --> fit["Train the detector<br/>(outside drosomark)"]
    fit --> pred["Its predictions on the test clips"]
    t5 --> score["score"]
    pred --> score
```

## Install

drosomark needs Python 3.11 or later. Check your version with `python3 --version`. On macOS, the
`python3` that comes with the Xcode command-line tools is 3.9, which is too old; install a newer
one from [python.org](https://www.python.org/downloads/) or with a package manager.

Download the code and make a virtual environment for it:

```bash
git clone https://github.com/deutschlab/drosomark
cd drosomark
python3 -m venv .venv
```

On Windows, type `python` instead of `python3`.

Activate the environment. On macOS and Linux:

```bash
source .venv/bin/activate
```

On Windows:

```text
.venv\Scripts\activate
```

Then, from the `drosomark` folder, install drosomark with both apps:

```bash
python -m pip install ".[app]"
```

To read `.h5` clips as well, install the `hdf5` extra too:

```bash
python -m pip install ".[app,hdf5]"
```

The practice examples are installed with the package. To update drosomark later, run `git pull`
and then the same install line again.

Every command below runs in a terminal with the environment active. If you would rather open an
app by double-clicking, copy a launcher from `scripts/` into the project folder:
`launch_mark.command` or `launch_review.command` on macOS, the `.bat` files on Windows, and the
`.sh` files on Linux. The comment at the top of each launcher explains how it finds Python.

## Try the marking app

The app saves your marks into the folder it opens, so work on a copy of the practice set. Make
the copy outside the `drosomark` folder, for example one level up:

```bash
cd ..
drosomark example practice my_practice
drosomark mark --dir my_practice --annotator trainee
```

Mark the pulses and sine bouts in each clip, tick each class as checked, and sign the clip off.
Then compare your marks in `my_practice/annotations/trainee/` with `my_practice/answers.csv`.

![The marking app on a practice clip with four channels. Pulses are marked as orange lines and
a sine bout as a shaded band, over the band-passed trace and two spectrograms. The sidebar holds
the clip list and the sign-off boxes, and the strip at the bottom shows every
channel.](docs/images/mark-app.png)

*The marking app on the first practice clip, with its marks drawn. Pulses are orange lines and
the sine bout is a shaded band. The buttons above the trace switch between moving the view and
marking each class, and each shows its key. The strip at the bottom shows all four channels;
click it to jump there.*

## Try the review app

```bash
drosomark example review_demo my_review_demo
drosomark review --dir my_review_demo --reviewer trainee
drosomark audit-report --dir my_review_demo
drosomark export --dir my_review_demo --out my_training_set
```

![The review app on a practice clip. A detector proposed nine pulses and one sine bout, and the
pulses sit inside the sine interval, so a red message refuses Accept until the reviewer removes
them or moves the sine edge.](docs/images/review-app.png)

*The review app on a practice clip whose proposals contain a deliberate error: the detector put
nine pulses inside its own sine bout. Accept (key 1) is refused until the marks are fixed. Reject
(2) saves the clip with no marks, and Uncertain (3) leaves it out.*

Fix the proposed marks and decide each clip, then switch to the spot-check in the sidebar.
`audit-report` prints the result of the spot-check. `export` copies the marks of the clips that
go into training. Its `manifest.csv` lists every clip, with a `trains` column. The audio is not
copied and stays in `clips/`.

A third example, `other_rig`, shows a different setup: one channel at 44.1 kHz, with two classes
called `click` and `trill`, on synthetic test signals rather than fly song. Copy it with
`drosomark example other_rig my_other_rig`. The examples are in `src/drosomark/examples/`, each
with the `make_*.py` script that generates it.

## Your own project

Start a project, put your clips in `my_project/clips/`, and then write the queue and hand out a
copy to each annotator:

```bash
drosomark init my_project --annotators a1,a2
drosomark queue --dir my_project
drosomark handout --dir my_project --annotator a1 --out handout_a1
drosomark mark --dir handout_a1 --annotator a1
```

Each annotator marks in their own copy. When they finish, `pack` in their copy writes a zip to
send back, and `collect` brings it into your project. Before the first hand-out, set the
channels and frequency bands and write down your marking rules.
[Your own data](docs/your-own-data.md) walks through all of this, from long recordings to a first
signed-off clip. For a review project, start with `drosomark init my_review --review`; step 9 of
the same guide covers it.

Keep the test set and the training set apart. The clips you mark by hand for testing and the
clips you review for training should come from different recordings. If recordings share their
acoustics, use different rigs or days. Clips from one recording share its noise, its fly and its
microphone, so a detector trained on some of them and tested on the others scores higher than it
will on new recordings. Never use the reviewed clips to evaluate the detector either: the
detector chose them, and its own timing sets the accepted marks. `drosomark check-disjoint`
checks that the two projects share no clip and no identical audio. If each project has a
`clips.csv`, it also checks that they share no recording.

## Documentation

- [Your own data, step by step](docs/your-own-data.md): from long recordings to clips, a
  project, a queue, a first signed-off clip and a first reviewed clip.
- [Adapting drosomark to your rig](docs/configuration.md): channels, sample rate, clip
  formats, label classes, keys and every setting.
- [Marking clips by hand](docs/marking.md): the guide for annotators.
- [Reviewing a detector's proposals](docs/reviewing.md): the guide for reviewers.
- [Test sets, agreement and scoring](docs/scoring.md): exporting the signed-off clips, comparing
  two annotators and scoring a detector.
- [The spot-check](docs/spot-check.md): the method, written for a methods section.
- [Plugging in a detector](docs/detector-proposals.md): what a detector has to write.
- [File formats](docs/file-formats.md): every file the tools read and write.

## Development

```bash
uv venv --python 3.12 .venv
uv pip install -e ".[app,hdf5,dev]"   # -e: source edits take effect without reinstalling
.venv/bin/pytest
.venv/bin/ruff check .
.venv/bin/python scripts/build_docs.py
```

The `dev` extra adds the tests and the linter. `scripts/build_docs.py` regenerates the parts of
`docs/` that come from the code: the settings reference, the key tables and the checkpoint table.
A test fails when any of them is out of date.

## Licence

BSD 3-Clause; see [LICENSE](LICENSE). To cite drosomark, use [CITATION.cff](CITATION.cff).
