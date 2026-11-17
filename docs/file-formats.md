# File formats

Every file drosomark reads or writes, by where it sits in a project folder. CSV files are UTF-8
with a header row and `\n` line endings. Times are seconds from the start of the clip.

## Clips: `clips/<clip_key>.<ext>`

One file per clip. A clip key uses letters, digits, `.`, `_` and `-`. Each reader gives the
samples as `(samples, channels)` with each channel's mean removed, and a whole sample rate in Hz.
A one-dimensional array is one channel.

| extension | what it holds |
|---|---|
| `.wav` | any WAV file; the channels and rate are the file's. Integer samples are scaled to full scale 1.0, float samples are kept as stored. |
| `.npz` | the samples under the key `data` and the rate under the key `samplerate`. |
| `.npy` | the samples; the rate comes from a JSON file beside it with the same stem, such as `clip.json` holding `{"samplerate": 10000}`. |
| `.h5`, `.hdf5` | the samples in the dataset `data`; the rate `samplerate` as an attribute of that dataset, of the file, or as a scalar dataset. Needs `pip install "drosomark[hdf5]"`. |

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
start; a clip with no marks is a file holding only the header.

<!-- columns:marks -->
| column | meaning |
|---|---|
| `name` | the class name, one of `classes` |
| `start_seconds` | `sample / rate` of the mark, or of the interval's first sample |
| `stop_seconds` | the same as the start for a point; the interval's end for an interval |
| `channel` | the channel it was marked on, counted from 0 |

The marking app resumes a clip from this file and refuses one it could not have written: a
header without these columns, a time off the sample grid, a negative channel, an unknown class
or a repeated mark.

## The sign-off ledger: `annotations/reviewed.csv`

One row per clip and annotator, shared by every annotator. A row says this annotator finished
these classes on this clip under this convention. Extra columns are kept.

<!-- columns:ledger -->
| column | meaning |
|---|---|
| `clip_key` | the clip |
| `annotator` | who signed it off |
| `classes` | the classes finished, joined by `\|` |
| `reviewed_utc` | when, in UTC |
| `convention_version` | the version line of the convention file; empty when none is configured |
| `convention_sha256` | the convention file's sha256; empty when none is configured |

## The marking log: `annotations/<annotator>/marking_tool.log`

Append-only text. Each line is the UTC time, then `key=value` fields separated by two spaces.
A session line is written when the app starts: the git commit and whether the tree is dirty,
the package's file hashes, the convention stamp and the library versions. A save line is written
for each saved change: the clip and its file's sha256. Notes go to
`annotations/<annotator>/notes.md`, one line per note, never rewritten.

## A return: `returns/return_<annotator>_<time>.zip`

What `drosomark pack` writes for an annotator to send back: their folder as
`annotations/<annotator>/...` and only their own ledger rows as `reviewed_<annotator>.csv`.
`<time>` is the UTC time it was packed, as `20261101T120000Z`.

## Collected returns: `annotations/collected.csv`

Written by `drosomark.protocol.returns.collect_return`, one row per annotator: `annotator`,
`packed_utc` (the time in the newest return taken from them) and `archive` (its file name). A
return no newer than that leaves the annotator's marks as they are.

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

## The decisions: `review/decisions.csv`

One row per review decision, append-only. Rows are removed in two cases only: reopening a clip
removes its decisions, and undo removes the decisions of the clip the reviewer decided last. A row
whose stamps no longer match the files it was made against is stale and is ignored.

<!-- columns:decisions -->
| column | meaning |
|---|---|
| `clip_key` | the clip |
| `decision` | `accept`, `reject` or `uncertain` |
| `accepted` | for an accept, the classes with marks, joined by `\|` |
| `hand` | the accepted classes whose marks the reviewer placed or moved |
| `examined` | the classes the decision makes a claim about: all of them, none for uncertain |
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

An accept writes the marks on screen to `review/accepted/<clip_key>_annotations.csv`, a reject
writes a header-only file there, and uncertain writes none.

## The spot-check log: `review/audit.csv`

One row per verdict, append-only. Undo removes the reviewer's own latest verdict.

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
| `config_sha256` | the settings file's sha256; empty with the packaged defaults |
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
| `seed` | `audit.seed`, from which the round's order seed is derived |
| `n_boot` | `audit.n_boot`, the cluster bootstrap resamples |
| `checkpoints` | the round's checkpoints, joined with `\|` |
| `settings` | the round's whole `audit` and `training` settings, as JSON |

`review/review_tool.log` is the review app's log, in the same format as `marking_tool.log`.

## The export: `manifest.csv`

`drosomark export --dir <folder> --out <new folder>` copies the marks of every clip that trains
into an empty folder, with `manifest.csv` beside them.

<!-- columns:manifest -->
| column | meaning |
|---|---|
| `clip_key` | the clip; its marks are `<clip_key>_annotations.csv` beside the manifest |
| `status` | `accepted` (trains with its marks) or `negative` (a reject, trains as background) |
| `decision` | `accept` or `reject` |
| `accepted` | the classes accepted, joined by `\|` |
| `hand` | the accepted classes the reviewer placed or moved by hand |
| `examined` | the classes the decision makes a claim about |
| `verdict` | the clip's live spot-check verdict, if any |

After these come the group, cluster and bucket columns, when the settings name them, blind ones
included: the manifest is for training, not for the reviewer.
