# Test sets, agreement and scoring

This page covers what happens after marking: freezing the signed-off clips as a test set,
measuring how well two annotators agree, scoring a detector against the test set, and checking
that the test set and a training set share no recording.

## The test set: `gold-export`

```bash
drosomark gold-export --dir my_project --out my_gold
```

`gold-export` copies every signed-off marks file into a new folder outside the project, as
`<annotator>/<clip_key>_annotations.csv`, keeping only the classes that annotator signed off.
`manifest.csv` lists each file with the classes examined, two sha256s (the one the sign-off
recorded and the exported file's), the clip's audio sha256, rate and length, and its recording
and group from the project's `clips.csv`. `gold_export.json` records the settings and the
`score` settings the export was made with. A class examined with no rows in the file is absent from the
clip. The export is refused whole when a signed-off clip changed since its sign-off, or its
sign-off records no sha256; sign those clips off again first. [file-formats.md](file-formats.md)
lists every column.

## Two annotators: `agreement`

```bash
drosomark agreement --dir my_project --a a1 --b a2
```

`agreement` matches the marks of two annotators on the clips both signed off, on the classes
both examined, and prints the settings, the counts and scores per class, and how many
recordings and groups the clips come from. It says whether the comparison is
`inter-annotator` or `test-retest`: two ids that `assignment.person_of` maps to one person are
the same person marking twice. A sign-off whose marks changed since is left out, with a warning.
`--out` also writes one row per clip and class.

## A detector: `score`

```bash
drosomark score --gold my_gold --pred my_predictions
```

`score` reads the detector's output as one `<clip_key>_annotations.csv` per gold clip, in the
marks format, and matches it against the gold on the classes each gold clip was signed off for,
under the `score` settings the export records. Settings that differ from those, by
`--tol-ms`, `--min-iou` or `--config`, are refused unless `--force-settings` is given.
Write one row per event: one row per pulse, and one row per bout, since bout-level scores count
rows as they are. A clip where the detector found nothing needs a header-only file, so that a
missing file is never read as an empty one. When the export holds a clip for more than one
annotator, `--annotator` picks whose marks are the gold.

A prediction before 0 s or past its clip's end is refused. `score` warns about prediction files
with no gold clip, gold clips that record no length (so a prediction past the end cannot be
caught), and predicted points closer than `marking.duplicate_warn_ms`, which may be one event
predicted twice. Besides the scores it prints the settings, the annotators and persons the gold
rests on, how many recordings and groups the clips come from, the totals of each group, and for
each point class the median and interquartile range of the signed offset, prediction minus
gold, over the matched pairs. A median far from 0 says the two sides place a pulse at different
points of it.

`score` does not leave out events inside an `unsure` span: it scores every class the gold
annotator signed off, an `unsure` class included, as a class like any other. To score without
the spans an annotator was unsure of, remove the events inside them from both sides first.

## Comparing a detector with the annotators

Score the detector and the annotators with the same scorer, on the same clips, against the same
reference annotator: `agreement --a <reference> --b <other>` for the second annotator, and
`score --annotator <reference>` for the detector. Recall and precision swap when `--a` and
`--b` swap; F1 does not change.

The agreement between two people is not a limit a detector cannot pass. A detector trained on
one annotator's marks can agree with that annotator better than a second person does; that shows
it copies the first annotator, mistakes included, not that it is better than people. Score it
against an annotator whose marks it was not trained on as well.

## How events are matched

Times are compared in seconds; channels are ignored, so an event is where it is in time,
whichever channel it was marked on.

- **Points.** Two marks match when their times differ by at most `score.point_tol_ms`,
  the limit included. Each mark matches at most once, and the matching is optimal: it has the
  most pairs possible and, among those, the smallest total distance. Recall is matched over
  reference marks, precision is matched over the other marks.
- **Intervals**, two ways. Frame level: the seconds both sides cover, over the seconds each side
  covers, with each side's bouts merged first. Bout level: two bouts match when their overlap
  over their union is at least `score.bout_min_iou`, one to one, with the most
  pairs and then the largest total overlap.

`--tol-ms` and `--min-iou` change the two limits for one run.

## Choosing the limits

**The point tolerance.** Both sides must place a pulse at the same point of it: hand marks
made as [marking.md](marking.md#what-to-mark) describes sit at the largest excursion of the
band-passed trace, so a detector that reports pulse onsets,
or envelope peaks, scores lower for that alone. Set `score.point_tol_ms` above the spread of
that rule, how far two careful clicks on one pulse land apart, and well below half the shortest
interval between pulses within a train. Near half that interval a mark can match the
neighbouring pulse instead of its own: with pulses 35 ms apart and a tolerance of 17.5 ms, a
detector that places every pulse half an interval late scores recall and precision 1. The
interval between pulses shortens as the temperature rises, so check it on your own recordings.
Report the scores at a few tolerances, not one.

**The bout threshold.** The default overlap over union, 0.5, is harsh on short bouts, where an edge a
few tens of milliseconds off is a large share of the bout, and it depends on how each side joins
bouts across gaps: against a 1 s gold bout, the same bout split by a 100 ms gap gives two
detected bouts that both fail to match, while the frame-level recall is 0.9. Use the frame-level scores as the main sine
score, and report the bout-level scores over a few thresholds, or by bout length.

## Reading the totals

The totals pool the counts over all clips before taking the ratios: a weighted mean, by events
for points and by seconds for frames, so a recording with many events dominates. With one
recording of 200 pulses found 196 times and two of 10 pulses found 3 and 4 times, the pooled
recall is 203 / 220 = 0.92, and the mean recall per recording is 0.56. `--out` writes the
per-clip rows; joined with the recording each clip came from (`clips.csv`), they give a score
per recording. A ratio whose denominator is 0 is left empty.

Clips from one recording are not independent. For an interval around a score, resample whole
clusters, not clips or events: a cluster is a recording, or a rig and day, whatever shares
faults, as in the [spot-check](spot-check.md#clustering). `--boot-by recording` or
`--boot-by group` adds a cluster bootstrap to `score` and `agreement`: the recordings or groups
named in `clips.csv` are resampled whole, `score.boot_n` times (or `--boot-n`), seeded by
`score.boot_seed`, and each score is printed with its `score.boot_conf` percentile interval. With
fewer than 10 clusters the interval undercovers, and it is marked as descriptive only.

## Test and training sets apart: `check-disjoint`

```bash
drosomark check-disjoint --gold my_project --train my_review
```

`check-disjoint` compares a hand-marked project with a training set. It always compares clip
keys and the sha256 of every clip's audio, so identical audio under another name is found. With
a `clips.csv` in each, listing every clip and the recording it was cut from, it also refuses any
recording the two share (`--by recording`, the default), whether or not the clips' spans meet;
overlapping spans are printed as detail. `--by group:<column>` also refuses any shared value of
that `clips.csv` column, such as a fly or a rig and day; give `--by` more than once for several,
and `--by key` for keys and audio only. A training set made outside drosomark can be given as
its bare `clips.csv`, with `--train-clips` naming the folder of its audio so it is hashed.

It prints what it compared and what it could not, writes nothing, and exits with status 0 when
the two share nothing, 1 when they overlap, and 2 when something it was asked to compare could
not be compared. [Your own data](your-own-data.md) shows a cutting script that writes
`clips.csv`.
