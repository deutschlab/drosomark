# File formats

Every file drosomark reads or writes, by where it sits in a project folder. CSV files are UTF-8
with a header row and `\n` line endings. Times are seconds from the start of the clip.

## Clips: `clips/<clip_key>.<ext>`

One file per clip. A clip key uses ASCII letters, digits, `.`, `_` and `-`, does not start or
end with a dot, is not a Windows device name (`CON`, `PRN`, `AUX`, `NUL`, `COM1`-`COM9`,
`LPT1`-`LPT9`, in any case, alone or before a dot), and is at most 191 bytes long, so that every
file named after it fits the 255-byte file-name limit. An annotator id follows the same rule.
Each reader gives the samples as `(samples, channels)` with each channel's mean removed, and a whole sample rate in Hz.
A one-dimensional array is one channel.

| extension | what it holds |
|---|---|
| `.wav` | any WAV file; the channels and rate are the file's. Integer samples are scaled to full scale 1.0, float samples are kept as stored. |
| `.npz` | the samples under the key `data` and the rate under the key `samplerate`. |
| `.npy` | the samples; the rate comes from a JSON file beside it with the same stem, such as `clip.json` holding `{"samplerate": 10000}`. That file belongs to the clip and is not counted as a stray file. |
| `.h5`, `.hdf5` | the samples in the dataset `data`; the rate `samplerate` as an attribute of that dataset, of the file, or as a scalar dataset. Needs h5py: `python -m pip install ".[app,hdf5]"` in the drosomark folder. |

Other formats come from a reader module named under `readers` in the settings
([configuration.md](configuration.md#clip-files)).

A clip with more channels than samples is refused as most likely stored the wrong way round,
unless `channels.count` says so.

## The marking queue: `annotation_queue.csv`

The clips in marking order. The order is the `order` column and is never re-sorted, because a
prefix of it can be an assignment (`assignment.rule: prefix:N`). The queue must name exactly the
clips in `clips/`. `drosomark queue` writes it from the clips.

<!-- columns:queue -->
| column | meaning |
|---|---|
| `order` | a whole number, unique |
| `clip_key` | the clip's file name without its extension |

## How the queue was made: `annotation_queue.json`

Written by `drosomark queue` beside the queue: `order` (`random` or `name`), `seed` (null for
`name`), `clips`, `queue_sha256` (the queue file as written), `written_utc` and `drosomark` (the
version). It is never replaced. While it is there, the tools refuse a queue whose sha256 differs
from `queue_sha256`, since an edited queue moves clips between annotators. A queue with no record
beside it counts as made by hand and is accepted.

## Marks: `<clip_key>_annotations.csv`

One file per clip and annotator, in `annotations/<annotator>/`, and in `review/accepted/` for
review decisions. Both apps write the same format. A point is written with its stop equal to its
start; a clip with no marks is a file holding only the header. An accepted file in
`review/accepted/` adds an `origin` column saying, per mark, whether it is `proposed` (a point at
a proposed sample, or an interval within `review.click_tolerance_s` of both edges of a proposal),
`moved` (a point within `marking.duplicate_warn_ms` of a proposal not kept, or an interval that
overlaps a proposal) or `added`; readers of marks files ignore it.

<!-- columns:marks -->
| column | meaning |
|---|---|
| `name` | the class name, one of `classes` |
| `start_seconds` | `sample / rate` of the mark, or of the interval's first sample |
| `stop_seconds` | the same as the start for a point; the interval's end for an interval |
| `channel` | the channel it was marked on, counted from 0 |

The marking app resumes a clip from this file and refuses one it could not have written: a
header without these columns, a time off the sample grid, a negative channel, an unknown class
a repeated mark or an interval of zero length.

## The sign-off ledger: `annotations/reviewed.csv`

One row per clip and annotator, shared by every annotator. A row says this annotator finished
these classes on this clip under this convention, on the marks file whose sha256 it records.
Signing a clip off again replaces the row. Extra columns are kept. A ledger with no
`annotation_sha256` column, or a row with it empty, reads as unverified: the tools cannot tell
whether the marks changed since, so `gold-export` refuses it.

<!-- columns:ledger -->
| column | meaning |
|---|---|
| `clip_key` | the clip |
| `annotator` | who signed it off |
| `classes` | the classes finished, joined by `\|` |
| `reviewed_utc` | when, in UTC |
| `convention_version` | the version line of the convention file; empty when none is configured |
| `convention_sha256` | the convention file's sha256; empty when none is configured |
| `annotation_sha256` | the sha256 of the marks file signed off |
| `clip_sha256` | the sha256 of the clip's audio file the marks were made on |
| `samplerate` | the clip's sample rate in Hz |
| `n_samples` | the clip's length in samples |

## The marking log: `annotations/<annotator>/marking_tool.log`

Append-only text. Each line is the UTC time, then `key=value` fields separated by two spaces.
A session line is written when the app starts: the git commit and whether the tree is dirty,
the package's file hashes, the convention stamp and the library versions. A save line is written
for each saved change: the clip and its file's sha256. Notes go to
`annotations/<annotator>/notes.md`, one line per note, never rewritten.

## A return: `returns/return_<annotator>_<time>.zip`

What `drosomark pack` writes for an annotator to send back, into `returns/` of the folder it
packs: their folder as
`annotations/<annotator>/...` and only their own ledger rows as `reviewed_<annotator>.csv`.
`<time>` is the UTC time it was packed, to the microsecond, as `20261101T120000_000000Z`, with
`-2`, `-3` and so on added when two packs share a time. Returns named with a time to the second,
`20261101T120000Z`, are collected too.

## A hand-out: `drosomark handout`

`drosomark handout --dir <project> --annotator <id> --out <new folder>` copies what one annotator
needs into an empty folder, and nothing else: the clips and their sidecar files, the settings,
the convention, the queue and its record, the project's reader modules, `README.txt` and
`PRACTICE.txt`, and that annotator's own folder and sign-off rows. It prints what it copied, and
refuses a review project.

## Collected returns: `annotations/collected.csv`

Written by `drosomark collect --dir <project> <zip>...`, one row per annotator. A refused zip
writes nothing, the others are still collected, and the command then exits with status 1. A return no newer
than the one recorded leaves the annotator's marks as they are, and a return with the same pack
time but other content is refused. Collecting warns about clips whose marks changed since their
sign-off and about unverified sign-offs.

<!-- columns:collected -->
| column | meaning |
|---|---|
| `annotator` | the annotator |
| `packed_utc` | the pack time of the newest return taken from them |
| `archive` | that return's file name |
| `archive_sha256` | that return's sha256 |

## The gold export: `manifest.csv` and `gold_export.json`

`drosomark gold-export --dir <project> --out <new folder>` copies every signed-off marks file to
`<annotator>/<clip_key>_annotations.csv`, holding only the rows of the classes signed off, with
`manifest.csv` and `gold_export.json`. The folder must lie outside the project. The whole export
is refused when a signed-off clip changed since its sign-off or its row records no sha256.

`gold_export.json` holds the tool version and the time, `config` (the settings file's name and
the sha256 of the settings in force), the `score` settings, the classes, `manifest_sha256` and
the count of `files`. Reading an export back, as `score` does, refuses an edited or short
manifest, a listed file outside the folder, a marks file the manifest does not list, and marks of
a class the row did not examine.

<!-- columns:gold_manifest -->
| column | meaning |
|---|---|
| `clip_key` | the clip |
| `annotator` | who signed it off |
| `person` | the person that id is a pass of (`assignment.person_of`), or the id itself |
| `classes_examined` | the classes signed off, joined by `\|`; a class with no rows is absent |
| `reviewed_utc` | when it was signed off |
| `annotation_sha256` | the marks file's sha256, as the sign-off recorded it |
| `exported_sha256` | the exported file's sha256 |
| `convention_version` | the convention's version line at sign-off |
| `convention_sha256` | the convention file's sha256 at sign-off |
| `clip_sha256` | the clip's audio sha256, from the sign-off |
| `samplerate` | the clip's sample rate, from the sign-off |
| `n_samples` | the clip's length in samples, from the sign-off |
| `recording` | the recording the clip was cut from, from `clips.csv`, or empty |
| `group` | the clip's `group` in `clips.csv`, or empty |
| `saved_by_app` | `true` when the marking app's log records saving the very bytes signed off |
| `header_only` | `true` when the signed-off file holds no marks |
| `file` | the exported file, relative to the export folder |

## Scores: `drosomark agreement` and `drosomark score`

Both print counts and scores per class, and with `--out` write one row per clip and class to a
new CSV file. `score` reads predictions as `<clip_key>_annotations.csv`, one per gold clip, in
the marks format; a clip where nothing is predicted needs a header-only file. A prediction before
0 s or past its clip's end is refused.
[scoring.md](scoring.md) says how events are matched.

<!-- columns:score -->
| column | meaning |
|---|---|
| `clip_key` | the clip |
| `class` | the class |
| `kind` | `point` or `interval` |
| `n_ref` | events in the reference: the first annotator, or the gold |
| `n_other` | events in the other marks: the second annotator, or the predictions |
| `matched` | events matched one to one |
| `recall` | `matched / n_ref` |
| `precision` | `matched / n_other` |
| `f1` | the harmonic mean of the two |
| `ref_s` | for an interval class, the seconds the reference covers |
| `other_s` | the seconds the other marks cover |
| `overlap_s` | the seconds both cover |
| `frame_recall` | `overlap_s / ref_s` |
| `frame_precision` | `overlap_s / other_s` |
| `frame_f1` | the harmonic mean of the two |

For an interval class, `n_ref`, `matched` and the rest count bouts matched by
`score.bout_min_iou`.

## The candidates: `candidates.csv`

The clips to review, one per row, in any order; the review app shows them in a seeded order.
Any other columns are kept and can be named in the settings.

<!-- columns:candidates -->
| column | meaning |
|---|---|
| `clip_key` | the clip, required |
| `channel` | optional; the channel shown first |

The settings may name more columns: `audit.group_column`, `audit.cluster_column`,
`audit.bucket_column` and `review.note_column`. Columns listed in `audit.blind_columns` never
reach the reviewer's screen.

## Where the clips came from: `clips.csv`

Optional, in a marking project and in a review project, for `drosomark check-disjoint`, and read
by `gold-export`, `score` and `agreement` for recordings and groups. One row per clip, and every
clip of the project must be listed. A training set made outside drosomark can be described by a
`clips.csv` alone.

<!-- columns:clips_table -->
| column | meaning |
|---|---|
| `clip_key` | the clip |
| `recording` | the recording it was cut from; a column named `source` is read as this |
| `start_sample` | optional; its first sample in that recording |
| `n_samples` | optional; its length in samples |
| `sha256` | optional; the sha256 of its audio file, for clips whose files are not at hand |

Any other column is a group column, such as a fly, or a rig and day, that
`check-disjoint --by group:<column>` checks the two sets do not share. `gold-export` copies a
column named `group` into its manifest. Without `clips.csv`, only the clip keys and the audio are
compared.

## Proposals: `proposals/<clip_key>_proposals.csv`

What a detector proposes for one clip. [detector-proposals.md](detector-proposals.md) shows how
to write them.

<!-- columns:proposals -->
| column | meaning |
|---|---|
| `name` | the class name, one of `classes` |
| `start_seconds` | the point, or the interval's start |
| `stop_seconds` | the interval's end; for a point, the same as the start or blank |
| `channel` | optional; the channel the event is on |

A detector that proposes nothing for a clip writes the header only. Times are rounded to the
nearest sample.

## The detector: `proposals/detector.json`

Optional. One JSON object naming the detector that wrote the proposals: `name` and `version` are
required, `parameters_sha256` and `timing` (how it places a point, such as `envelope peak`) are
optional, each a non-empty string. Each decision stamps this file, and the export records it.

## The decisions: `review/decisions.csv`

One row per review decision. New rows are added at the end, and rows are removed in two cases
only: reopening a clip removes its decisions, and undo removes the decisions of the clip the
reviewer decided last. A row
whose stamps do not match the files it was made against is stale and is ignored.

<!-- columns:decisions -->
| column | meaning |
|---|---|
| `clip_key` | the clip |
| `decision` | `accept`, `reject` or `uncertain` |
| `accepted` | for an accept, the classes with marks, joined by `\|` |
| `hand` | the accepted classes whose marks the reviewer placed or moved |
| `examined` | the classes the decision makes a claim about: all of them, less those ticked not checked on an accept; none for uncertain |
| `proposed` | marks proposed per class, such as `pulse=4\|sine=1` |
| `written` | marks written per class |
| `added` | marks written that were not proposed, per class |
| `dropped` | proposals not kept, per class |
| `swept` | the share of the clip shown in views of `review.sweep_max_view_s` or narrower |
| `decided_utc` | when, in UTC |
| `decision_id` | a unique id for the row |
| `clip_stamp` | a hash of the clip file |
| `proposal_stamp` | a hash of the proposals file, or `missing` |
| `annotation_stamp` | a hash of the marks file the decision wrote, or `missing` |
| `detector_stamp` | a hash of `proposals/detector.json`, or `missing` |

An accept writes the marks on screen to `review/accepted/<clip_key>_annotations.csv`, a reject
writes a header-only file there, and uncertain writes none.

## The spot-check log: `review/audit.csv`

One row per verdict, added at the end. Undo removes the reviewer's own latest verdict, and only
when it is a Good, from the current round, on a clip not decided again since, and its group has
no result yet in that round.

<!-- columns:audit -->
| column | meaning |
|---|---|
| `clip_key` | the clip |
| `verdict` | `good`, `not_song`, `<class>_off`, `missed_<class>`, or `skip` for a clip that could not be shown |
| `audited_decision` | the decision judged |
| `audited_accepted` | the classes that decision accepted |
| `stratum` | the stratum the verdict was given in, such as `accepted` or `absent:sine` |
| `first_look` | the classes heard before the marks were shown, or `none` |
| `audited_utc` | when, in UTC |
| `verdict_id` | a unique id for the row |
| `decision_id` | the id of the decision judged |
| `clip_stamp` | a hash of the clip file |
| `annotation_stamp` | a hash of the marks file judged |
| `round` | the spot-check round |

## Stamps on every decision and verdict

Both logs end with these columns.

<!-- columns:stamps -->
| column | meaning |
|---|---|
| `reviewer` | who made the row |
| `seed` | `audit.review_seed` on a decision, `audit.seed` on a verdict |
| `config_sha256` | the sha256 of the settings in force, defaults and overrides together |
| `convention_version` | the convention's version line, when one is configured |
| `convention_sha256` | the convention file's sha256, when one is configured |
| `tool_version` | the drosomark version |
| `tool_sha256` | one digest over the package's file hashes |
| `ui_session` | one id per browser session |

## Spot-check orders and rounds: `review/spot_order.csv`, `review/spot_rounds.csv`

`spot_order.csv` records each round's fixed order, append-only: a group's clips are added once
every clip of the group is decided.

<!-- columns:spot_order -->
| column | meaning |
|---|---|
| `stratum` | the stratum |
| `round` | the round |
| `position` | the clip's place in the round's order, from 0 |
| `clip_key` | the clip |
| `decision_id` | the decision the clip held when its place was fixed |
| `frozen_utc` | when the place was fixed, in UTC |
| `group_seed` | the seed the clip's group was ordered by, drawn when that group's order was fixed |

`spot_rounds.csv` has one row per round, written when round 1's order is first fixed and when a
later round starts. It holds the settings the round is judged by, so changing the config later
changes only rounds started after the change. A round written without `settings` is grouped by
the current config until its order is next fixed, which adds a row holding only its `settings`.

<!-- columns:spot_rounds -->
| column | meaning |
|---|---|
| `stratum` | the stratum |
| `round` | the round |
| `started_utc` | when the row was written, in UTC |
| `reviewer` | who started it, or whose verdict first fixed its order |
| `opened_by` | `first` for round 1; `not clean` or `coverage` for a later round: the round before it was not clean, or was clean and left late clips uncovered |
| `conf` | `audit.conf` for this round |
| `tolerance` | `audit.tolerance` for this round |
| `max_slips` | `audit.max_slips` for this round |
| `min_audited` | `audit.min_audited` for this round |
| `seed` | the round's seed: it seeds the cluster bootstrap; with `audit.draw_seed` off it also orders the groups |
| `n_boot` | `audit.n_boot`, the cluster bootstrap resamples |
| `checkpoints` | the round's checkpoints, joined with `\|` |
| `seed_source` | `drawn` when the seed was drawn at random (`audit.draw_seed`), `audit.seed` when it came from the settings |
| `settings` | the round's whole `audit` and `training` settings, as JSON |

`review/review_tool.log` is the review app's log, in the same format as `marking_tool.log`.

## The export: `manifest.csv` and `export.json`

`drosomark export --dir <folder> --out <new folder>` copies the marks of every clip that trains
into an empty folder, with `manifest.csv` and `export.json` beside them. The manifest lists every
candidate, one row each; keep the rows whose `trains` is `True`.

<!-- columns:manifest -->
| column | meaning |
|---|---|
| `clip_key` | the clip |
| `status` | `accepted` or `negative` (these train), or `undecided`, `uncertain`, `spot_check_failed` or `held` |
| `trains` | `True` when the clip goes into training |
| `held_because` | for a held clip, the gate that holds it |
| `annotation_file` | for a clip that trains, its marks file beside the manifest |
| `decision` | `accept`, `reject`, `uncertain`, or empty when undecided |
| `accepted` | the classes accepted, joined by `\|` |
| `hand` | the accepted classes the reviewer placed or moved by hand |
| `examined` | the classes the decision makes a claim about |
| `verdict` | the clip's live spot-check verdict, if any |
| `audit_stratum` | the stratum that verdict was given in |
| `audit_round` | the round that verdict was given in |
| `covered_by_clean_round` | `True` when a clean round covers the clip in every stratum it is in |
| `clean_strata` | the strata whose clean round covers it, joined by `\|` |
| `decision_id` | the decision row the clip trains by |
| `reviewer` | who decided it |
| `decided_utc` | when |
| `swept` | the share of the clip looked over |
| `proposed` | marks proposed per class |
| `written` | marks written per class |
| `added` | marks written that were not proposed |
| `dropped` | proposals not kept |
| `clip_stamp` | a hash of the clip file |
| `proposal_stamp` | a hash of the proposals file |
| `annotation_stamp` | a hash of the marks file |
| `detector_stamp` | a hash of `proposals/detector.json` |

After these come `<class>_proposed`, `<class>_moved` and `<class>_added` for each class, counted
from the accepted file's `origin` column, and the columns of `candidates.csv`: all of them, or
those listed in `export.keep_columns`. The group, cluster and bucket columns are always there,
blind ones included: the manifest is for training, not for the reviewer.

`export.json` records the tool's version and sha256, the settings in force and their sha256, the
sha256 of each review file the export rests on, the detector record, the lines `audit-report`
prints, the export time, the count of clips per status, and `audio`: the reader used for each
file extension, `mean_removed_for_display_only`, and the sha256 of every clip file.

`export` prints the training gates and, for each stratum whose clips train while its round has not
passed, a line starting `WARNING`.

The export copies no audio: train on the files in `clips/`, as they are. When drosomark reads a
clip it removes each channel's mean for display and review; the clip files keep any offset they
were recorded with, so a training pipeline that reads them must handle it itself.
