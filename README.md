# drosomark

Two annotation tools for multichannel recordings of Drosophila courtship song.

- **Mark**: an annotator marks every pulse and sine bout by hand, from scratch. The tool never
  proposes or moves a mark, every mark is stored at the exact sample clicked, and each sign-off is
  stamped with the version of the written marking rules it was made under. Use it for a test set.
- **Review**: a detector proposes pulses and sine bouts, and a person accepts, adjusts or rejects
  them. Once every clip of a group is decided, a spot-check pass re-checks them in a fixed seeded
  random order and judges the group at fixed checkpoints, with an exact upper bound on the share
  of its decided clips that are wrong; a group checked in full gets its exact share instead. A
  group that fails is checked again in a new round, once the failed round's clips are decided
  again. Each round spends half the error the round before it could, so all rounds together
  stay within the configured level. Use it for a training set.

Both work on any number of channels and any sample rate, and read their settings from one YAML file.

Pre-release: the commands and file formats may still change, and there is no licence yet, so
ask before reusing the code.

## Install

From a copy of this repository:

```bash
pip install ".[app]"          # ".[app,hdf5]" to read .h5 clips too
```

## Review, in short

A review project is a folder with `clips/`, `candidates.csv` (one `clip_key` per row, plus any
group, cluster or bucket columns the settings name) and `proposals/<clip_key>_proposals.csv`,
which a detector writes as `name,start_seconds,stop_seconds[,channel]`.

```bash
drosomark review --dir <folder> --reviewer <id>     # decide clips, then spot-check them
drosomark audit-report --dir <folder>               # the spot-check's result per group
drosomark export --dir <folder> --out <new folder>  # the clips that train, with manifest.csv
```

Decisions, verdicts and the marks they write are saved as you go under `review/`. The export's
`manifest.csv` carries the group, cluster and bucket columns, blind ones included: it is for
training, not for the reviewer.

To try it on the synthetic practice set, copy it first, since the app writes `review/` into the
folder it reviews:

```bash
cp -r examples/review_demo my_review_demo
drosomark review --dir my_review_demo --reviewer trainee
```

`examples/make_review_demo.py` writes the practice set again. To start the app by double-click,
copy `scripts/launch_review.command` (macOS), `launch_review.sh` (Linux) or `launch_review.bat`
(Windows) into the project folder, with a `REVIEWER.txt` that holds the reviewer id.

## Development

```bash
uv venv --python 3.12 .venv
uv pip install -e ".[app,hdf5,dev]"
.venv/bin/pytest
```
