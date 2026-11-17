# Adapting drosomark to your rig

Every setting lives in one YAML file. A project's `config.yaml` needs to hold only what differs from
the packaged defaults; anything it leaves out keeps its default. A key the defaults do not have is
refused, so a misspelt setting stops the tool instead of being ignored.

`drosomark init <folder>` writes a starter `config.yaml` that is a copy of the defaults.
[Your own data, step by step](your-own-data.md) goes through a whole project, from cutting
recordings into clips to a first signed-off clip. Check a settings file, and what it gives at your
sample rate, with:

```bash
drosomark check-config config.yaml --rate 44100
drosomark check-config config.yaml --full     # also print every setting, defaults included
```

`examples/other_rig/config.yaml` is a worked example: one channel at 44.1 kHz, mains at 60 Hz,
and two classes of its own.

## Sample rate

Each clip carries its own rate, and the tools use it. Display settings are in seconds and Hz, so
they mean the same at any rate; each clip's rate turns them into samples. Marks are stored as
whole samples and written as `sample / rate` seconds.

At a rate far from 10 kHz, set the bands to where your signal is: `display.point_band_hz`, the
two `display.spectrogram` panels, `review.spectrogram_ceiling_hz`, `review.interval_panel_hz` and
the two `review.envelope` bands. `check-config --rate` refuses a band at or above the Nyquist
frequency and a spectrogram panel with too few frequency bins.

## Channels

`channels.count` is `null` by default, which reads the count from each clip. Set a number to
refuse any clip with another count. `channels.names` gives each channel a name on screen.

## Clip files

Put one file per clip in `clips/`, named `<clip_key>.<ext>`. The built-in readers take `.wav`,
`.npz`, `.npy` and `.h5`/`.hdf5`; [file-formats.md](file-formats.md) says what each must hold.
The command line and the apps use these readers. For another format, convert the clips, or
register a reader with `drosomark.readers.register_reader` in your own Python code.

## Label classes

`classes` lists what can be marked. Each class has:

- `name`: written into every marks file; lower case letters, digits and `_`.
- `kind`: `point` (one sample, such as a pulse) or `interval` (a start and a stop, such as a
  sine bout).
- `hotkey`: one letter that switches to marking this class. Each app refuses a letter it uses
  itself; `check-config` lists the classes, and each app says which letter clashes.
- `span_s`: the view width while marking this class. A point class needs a width below
  `marking.context_strip_s`.
- `colour`: the colour its marks are drawn in.

The review app's verdicts follow from the classes: `missed_<name>` and `<name>_off` for each.

## Colours, keys and view widths

Colours are set per class. Keys other than the class hotkeys are fixed; the tables are in
[marking.md](marking.md) and [reviewing.md](reviewing.md). The widths the view can take are
`marking.spans_s`; the review app edits marks only in views of `review.click_max_view_s` or
narrower, so at least one width must be that narrow.

## Who marks what

`assignment.annotators` lists every id allowed to sign off or review; another id is refused.
`assignment.rule` is `all` (everyone gets the whole queue) or `prefix:N` (the
`assignment.coverage_annotator` gets the whole queue, everyone else its first N rows).
`drosomark queue` writes the queue in a random order seeded by `assignment.queue_seed`, so a
prefix is a random sample of the clips.

## The marking convention

Set `convention.path` to your written marking rules. Every sign-off records the version line it
finds there and the file's sha256, so a mark can be traced to the rules it was made under.

## The spot-check

`audit.conf`, `audit.tolerance`, `audit.min_audited` and `audit.max_slips` set the checkpoints;
[spot-check.md](spot-check.md) explains them. Name the columns of `candidates.csv` that matter:
`audit.group_column` is checked separately, `audit.cluster_column` is resampled as a block in
the bootstrap, and `audit.bucket_column` gives each value its own spot-check stratum. Columns
in `audit.blind_columns` never reach the reviewer's screen.

## Training gates

All off by default. `training.hold_strata` holds a stratum's clips out of the export until the
stratum is clean; `training.hold_rejects` does the same for rejected clips, and
`training.hold_reject_buckets` narrows it to some bucket values.

## Every setting

This section is generated from the comments in `src/drosomark/default.yaml`.

<!-- generated:settings-reference start -->
### `classes`

| setting | default | what it does |
|---|---|---|
| `classes` | `- {name: pulse, kind: point,    hotkey: P, span_s: 0.03125, colour: "#d55e00"}`<br>`- {name: sine,  kind: interval, hotkey: S, span_s: 0.125,   colour: "#009e73"}` | What can be marked. A point is one sample (a pulse); an interval has a start and a stop (a sine bout). `span_s` is the fixed view width while marking that class; for a point class it must be shorter than marking.context_strip_s. The colours are from a colour-blind-safe palette. |

### `channels`

| setting | default | what it does |
|---|---|---|
| `channels.count` | `null` | null: read from each clip. A number: refuse clips with any other count. |
| `channels.names` | `null` | null: "channel 0", "channel 1", ... A list: one name per channel. |

### `mains_fundamental_hz`

| setting | default | what it does |
|---|---|---|
| `mains_fundamental_hz` | `50.0` | spectrogram ticks and the review app's mains guide lines use its multiples |

### `marking`

| setting | default | what it does |
|---|---|---|
| `marking.spans_s` | `[20.0, 1.0, 0.5, 0.25, 0.125, 0.03125]` | the view widths offered for moving around |
| `marking.duplicate_warn_ms` | `5.0` | two point marks closer than this are flagged as one event marked twice |
| `marking.context_strip_s` | `1.0` | the strip above the view while marking points |
| `marking.interval_context_strip_s` | `3.0` | the strip while marking intervals |
| `marking.audio_context_s` | `1.0` | the audio around a view covers at least this much, centred on it |
| `marking.audio_clip_budget_s` | `0.01` | Each channel plays at one gain for the whole clip, set so that at most this many seconds of the channel, in total, play louder than `audio_headroom` of full scale. |
| `marking.audio_headroom` | `0.95` | the fraction of full scale that level plays at |
| `marking.audio_fade_s` | `0.01` | fade in and out at the ends of each played segment |
| `marking.audio_max_rate_hz` | `96000` | faster clips are resampled to this rate to play; the pitch is kept |
| `marking.view_y_percentile` | `99.9` | the view's half-height: this percentile of \|x\| over the clip |
| `marking.view_max_raw_samples` | `2400` | above this many samples a view draws min/max columns instead |
| `marking.marks_list_max` | `40` | point marks per page of the marks list |
| `marking.tool_manifest` | `null` | a sha256sum file of the tool's files; the app refuses to start when the installed files differ. A relative path is taken from the folder of the settings file that sets it. |

### `survey`

The survey of every channel over the whole clip: min and max per column, in units of each channel's robust noise, clipped at +-clip_sigma.

| setting | default | what it does |
|---|---|---|
| `survey.columns` | `1200` | min/max columns across the whole clip |
| `survey.clip_sigma` | `10.0` | the survey is clipped at this many noise units |
| `survey.band_passed` | `true` | survey the point band-pass rather than the raw trace |

### `display`

Display settings are in seconds and Hz, so they mean the same at any sample rate; each clip's own rate turns them into samples. At 10 kHz they give 256/224 and 800/700 sample spectrogram windows and 2000 samples of filter padding.

| setting | default | what it does |
|---|---|---|
| `display.point_band_hz` | `[100.0, 600.0]` | band-pass for the point-marking trace and the survey |
| `display.butter_n` | `2` | Butterworth order of that band-pass (run forward and back) |
| `display.pad_s` | `0.2` | padding at each clip end while filtering |
| `display.axis_ticks_hz` | `null` | null: multiples of mains_fundamental_hz up to each panel's top |
| `display.spectrogram` |  |  |
| `display.spectrogram.point` | `{window_s: 0.0256, overlap_frac: 0.875, fmin_hz: 50.0, fmax_hz: 600.0}` | point classes |
| `display.spectrogram.interval` | `{window_s: 0.08,   overlap_frac: 0.875, fmin_hz: 30.0, fmax_hz: 270.0}` | interval classes |
| `display.spectrogram.colour_span_db` | `35.0` | dB from the bottom to the top of the colour scale |
| `display.spectrogram.floor_below_median_db` | `10.0` | the bottom sits this far below the clip's median for that panel |
| `display.max_chart_cells` | `8000` | a spectrogram with more cells in view is drawn as an image |
| `display.chart_width_px` | `850` | width of the charts |
| `display.view_height_px` | `170` | the marking app: height of the view |
| `display.spectrogram_height_px` | `75` | the marking app: each spectrogram panel |
| `display.survey_height_px` | `220` | the marking app: the whole-clip survey |
| `display.context_strip_height_px` | `80` | the marking app: the strip above the view |

### `convention`

The written marking rules. Every sign-off records the version line and the file's sha256.

| setting | default | what it does |
|---|---|---|
| `convention.path` | `null` | null: sign-offs carry no convention stamp |
| `convention.version_pattern` | `` "CONVENTION VERSION:\\s*`([^`]+)`" `` | its one group is the version |

### `assignment`

Who marks what. `annotators` lists every id allowed to sign off, so a misspelt id is refused. `person_of` maps an id that is one pass of a person (say `a1_pass2`) to that person. `rule`: `all` gives everyone the whole queue; `prefix:N` gives the coverage annotator the whole queue and everyone else its first N rows.

| setting | default | what it does |
|---|---|---|
| `assignment.annotators` | `[]` | every id allowed to sign off or review |
| `assignment.person_of` | `{}` | pass id -> person, e.g. {a1_pass2: a1} |
| `assignment.rule` | `all` | all, or prefix:N |
| `assignment.coverage_annotator` | `null` | with prefix:N, the id that gets the whole queue |
| `assignment.queue_seed` | `0` | the seed `drosomark queue` orders the clips by, unless --seed is given |

### `review`

Proposal review and its spot-check. The wide panel uses display.spectrogram.colour_span_db; the narrow interval panel has its own span.

| setting | default | what it does |
|---|---|---|
| `review.min_decision_gap_s` | `1.0` | a second decision or verdict this soon after the last is refused |
| `review.click_tolerance_s` | `0.002` | a click this close to a mark picks it up; an edge moved less than this leaves an interval the detector's |
| `review.edge_grab_frac` | `0.04` | a click this share of the view's width from an interval edge picks the edge up |
| `review.click_max_view_s` | `0.25` | marks are edited only in views this wide or narrower |
| `review.sweep_max_view_s` | `0.5` | views this wide or narrower count as looking over the clip |
| `review.snap_point_s` | `0.0` | 0: an added point sits at the sample clicked. Above 0: it moves to the tallest point-band envelope peak this close |
| `review.exclusive_classes` | `true` | refuse a point inside another class's interval, and intervals of two classes that overlap |
| `review.prominence_window_s` | `0.004` | a proposed point's prominence is its envelope peak this close |
| `review.prominence_floor_percentile` | `10.0` | ... over this percentile of the clip's envelope |
| `review.break_reminder_min` | `45` | suggest a break after this many minutes; 0: never |
| `review.note_column` | `null` | a candidates.csv column shown under the clip header |
| `review.unmarked_pointer` |  | A pointer to interval-band energy that no mark covers. It shades where to look and writes nothing. The band is review.envelope.interval_band_hz, compared with the point band. |
| `review.unmarked_pointer.enabled` | `false` | shade unmarked interval-band energy |
| `review.unmarked_pointer.smooth_s` | `0.05` | moving average on the interval-band envelope |
| `review.unmarked_pointer.floor_percentile` | `10.0` | the clip's own floor; a steady tone sets it, so only change over time is shaded |
| `review.unmarked_pointer.floor_mult` | `2.5` | above this multiple of the floor counts as raised |
| `review.unmarked_pointer.min_run_s` | `0.1` | a raised stretch shorter than this is not shaded |
| `review.unmarked_pointer.edge_trim_s` | `0.06` | the filter's start-up at each clip end is never shaded |
| `review.unmarked_pointer.point_pad_s` | `0.05` | this much around each point mark is not shaded |
| `review.unmarked_pointer.max_point_over_interval_db` | `-3.0` | shaded only where the point band is this much weaker |
| `review.spectrogram_ceiling_hz` | `1000.0` | top of the wide spectrogram panel |
| `review.interval_panel_hz` | `[90.0, 260.0]` | the narrow panel for interval classes, inside that ceiling |
| `review.interval_panel_span_db` | `30.0` | dB from the bottom to the top of that panel's colour scale |
| `review.crest_context_s` | `0.5` | the crest factor is read over this much of the point envelope |
| `review.crest_point_min` | `6.0` | a crest above this reads as transients |
| `review.crest_interval_max` | `3.0` | a crest below this reads as a sustained tone |
| `review.envelope` |  | the band-energy envelopes drawn under the waveform |
| `review.envelope.point_band_hz` | `[200.0, 400.0]` | the point-class envelope |
| `review.envelope.interval_band_hz` | `[120.0, 190.0]` | the interval-class envelope |
| `review.envelope.butter_n` | `4` | Butterworth order of both band-passes (run forward and back) |
| `review.envelope.smooth_s` | `0.005` | moving-average width of the envelope |

### `audit`

A group is judged only at fixed checkpoints: clean with at most k wrong among its first n_k checked clips, for k = 0 .. max_slips. The checkpoints are placed so that, when each clip is wrong with a chance equal to the tolerance, round r calls a group clean with probability at most (1 - conf) / 2**r, so all rounds together stay within 1 - conf.

| setting | default | what it does |
|---|---|---|
| `audit.conf` | `0.99` | 1 - conf bounds, over all rounds, calling a group at the tolerance clean |
| `audit.tolerance` | `0.05` | the share of wrong clips a clean group must lie below |
| `audit.min_audited` | `90` | the first checkpoint is at least this many checked clips per group |
| `audit.max_slips` | `2` | the last checkpoint allows this many wrong clips; past it, not clean |
| `audit.n_boot` | `5000` | cluster bootstrap resamples |
| `audit.seed` | `0` | orders the spot-check's first round; later rounds derive theirs from it |
| `audit.review_seed` | `42` | orders the review pile and the blinded on-screen keys |
| `audit.group_column` | `null` | the column audited separately (e.g. genotype); null: one group |
| `audit.cluster_column` | `null` | the column resampled as a block in the bootstrap; null: no bootstrap |
| `audit.bucket_column` | `null` | a column whose values each get a spot-check stratum; null: none |
| `audit.blind_columns` | `[]` | columns never shown to the reviewer; the bucket column cannot be one |

### `training`

Training gates, all off by default. A held clip trains once its stratum is clean.

| setting | default | what it does |
|---|---|---|
| `training.hold_strata` | `[]` | strata whose clips are held, e.g. [absent:sine]; also accepted, rejected |
| `training.hold_rejects` | `false` | hold rejected clips until the rejected stratum is clean |
| `training.hold_reject_buckets` | `[]` | with hold_rejects, hold only rejects with these bucket values; []: all. Each listed bucket's rejects wait on their own stratum. |
<!-- generated:settings-reference end -->
