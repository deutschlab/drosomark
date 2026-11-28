# Your own data, step by step

This guide takes your own recordings to a first marked and signed-off clip (steps 1 to 8), and
to a first reviewed clip (step 9). Run every command from the folder that holds your recordings.
Each step says what you see when it worked, and the error you are most likely to meet instead.

The examples use two four-channel recordings at 10 kHz: `long_recording.wav`, cut into clips to
mark by hand, and `second_recording.wav`, cut into clips to review. Change the names and numbers
to yours.

## Words used here

- **clip**: a short window cut from a recording and saved as its own file, with all its channels.
- **clip key**: a clip's file name without its extension. Its marks and sign-offs are filed
  under it.
- **convention**: your written marking rules, in a file with a version line (step 6).
- **sign-off**: a row in the ledger that says an annotator finished a clip: every event of the
  listed classes is marked, so a class with no marks is absent from the clip. It records the
  convention's version and its file's sha256.
- **ledger**: `annotations/reviewed.csv`, one sign-off row per clip and annotator.
- **coverage annotator**: with `assignment.rule: prefix:N`, the one annotator
  (`assignment.coverage_annotator`) given the whole queue. Everyone else gets its first N clips.
- **proposals**: the events a detector found in a clip, one file per clip, drawn in the review
  app for you to fix.
- **candidates**: `candidates.csv`, the clips to review, one row each.
- **decision**: what you say about a whole clip in review: Accept, Reject or Uncertain.
- **verdict**: what the spot-check says about a decided clip: Good (Correct on a rejected clip),
  or the way it is wrong.
- **stratum**: one set of decisions the spot-check judges on its own, such as every accepted
  clip, or every rejected clip.
- **group**: the clips that share a value of `audit.group_column`, such as a genotype. Each
  group is judged on its own. With no group column, all clips are one group.
- **round**: one pass of the spot-check over a stratum, in its own random order. A group that is
  not clean needs a new round.
- **trains**: goes into the training set that `export` writes: an accepted clip with its marks,
  or a rejected clip as a negative. An uncertain clip never trains.
- **negative**: a rejected clip. It trains as background: the whole clip teaches that it holds
  no song.
- **floor**: in the review app, a clip's quiet level, a low percentile of its own band
  envelope. <samp>band / floor</samp> and the prominence are read against it.
- **clarity**: in both apps, the peak in view over that channel's own noise
  (<samp>clarity (higher is clearer)</samp>). It helps you choose a channel. The caption gives
  what Gaussian noise alone reads, so a clarity near it means nothing is there.
- **prominence**: in the review app's list of marks, how far the point-band envelope at a
  proposed point stands above the floor (<samp>Prominence:</samp>). High means a transient, not
  necessarily song.
- **crest factor**: in the review app, the peak of the point-band envelope over its mean
  (<samp>Crest factor of the point band</samp>). It is read over the first interval mark in view,
  less `review.crest_edge_trim_s` at each end and at least `review.crest_min_s` long, or else over
  `review.crest_context_s` around the view; the caption names the span. A pulse train reads high
  and a sustained tone low: above `review.crest_point_min` reads as transients, below
  `review.crest_interval_max` as none, each cut raised to what noise alone stays under in a
  window of that length. It is not read where the window's peak is under
  `review.crest_floor_mult` times the clip's floor, since noise alone can crest as high as a
  pulse train. Over a pure sine bout the point band stays near its floor, so the crest is usually
  not read there. It is a hint, not a verdict.
- **census**: a spot-check group whose every clip in the round's order has a verdict, none
  skipped. It is judged on its exact share of wrong clips, with no bound.

## 1. Work on clips, not whole recordings

drosomark works on clips: short windows cut from a recording, each saved as its own file with
all its channels. A whole recording is too long to mark in one sitting, and a sign-off is made
per clip. Short clips also make a queue that can be shared out between people, and sampled: the
first clips of a shuffled queue are a random sample of the whole.

A clip holds an array of shape (samples, channels). If it is stored the other way round, you see
this error when a tool first reads the audio, for example when the marking app opens the clip.
`drosomark queue` reads only the file names, so it does not catch it. Transpose the array before
you save it:

<!-- error:transposed -->
```text
…: shape (4, 200000) has more channels (200000) than samples (4), so it is most likely stored as (channels, samples). Transpose it to (samples, channels), or set channels.count if the recording really is that short.
```

## 2. Cut long recordings into clips

Save this as `cut_clips.py`:

```python
import sys
from pathlib import Path

from scipy.io import wavfile

recording = Path(sys.argv[1])            # one long recording, any number of channels
out = Path(sys.argv[2])                  # where the clips go
window_s = 20.0                          # the length of each clip, in seconds

rate, x = wavfile.read(recording)        # x is (samples, channels), in the recorded order
n = round(window_s * rate)
out.mkdir(exist_ok=True)
table = ["clip_key,recording,start_sample,n_samples"]   # where each clip came from
for start in range(0, len(x) - n + 1, n):
    key = f"{recording.stem}_{start:010d}"          # named by the sample it starts at
    wavfile.write(out / f"{key}.wav", rate, x[start:start + n])
    table.append(f"{key},{recording.name},{start},{n}")
    print(f"{key}.wav")
(out / "clips.csv").write_text("\n".join(table) + "\n")
```

and run it on the recording you will mark:

```bash
python cut_clips.py long_recording.wav my_clips
```

It prints one name per clip, such as `long_recording_0000200000.wav` for the clip that starts at
sample 200000, 20 s in at 10 kHz, and writes the clips into `my_clips/`. The part at the end
shorter than one window is left out. `my_clips/clips.csv` records the recording and the span of
each clip, so that step 9 can check that the test set and the training set share no sound.

Each clip is named by the sample it starts at, not by the second. A sample number is exact at
any rate and any window length, so two clips never get one name, even with windows shorter than
a second. The zeros in front keep the names in time order when they are sorted.

A few things to choose:

- **Window length.** Long enough to hold a whole bout with some quiet around it, short enough
  to look over in one go. 20 s is a good start for fly song. It is the widest view the marking
  app offers by default (`marking.spans_s`), so the whole clip fits on the screen at once, but
  that is not looking it over. Before sign-off, the app warns until the strip of each point class
  you marked has paged through the clip, `marking.context_strip_s` at a time: 20 pages for a 20 s
  clip at the defaults. In review, only
  views of `review.sweep_max_view_s` or narrower count: 40 of them for a 20 s clip at the
  defaults. A clip twice as long takes twice as long to look over.
- **Channel order.** A mark records its channel by number, 0 being the first column. Keep the
  channels in the same order in every clip, and name them once in the settings (step 4).
- **Test and training clips.** Clips you mark by hand to test a detector, and clips you review
  to train it, come from different recordings, or from different rigs or days when sessions share
  their acoustics. Clips from one recording share its noise, its fly and its microphones, so a
  detector tested on clips from a recording it was trained on scores higher than it will on new
  ones. Decide which recordings go to which side before you run `init`; this guide marks clips of
  `long_recording.wav` and reviews clips of `second_recording.wav`.
- **Names.** A clip's file name without its extension is its clip key. It may hold only ASCII
  letters, digits, `.`, `_` and `-`, so a recording called `long recording.wav` gives keys the
  tools refuse:

<!-- error:clip-key -->
```text
drosomark queue: error: …: clip key 'long recording_0000000000' holds whitespace; it is also a file name.
```

Rename the recording, or change `name` in the script. Two keys that differ only in case, such
as `Fly_1` and `fly_1`, are refused too: on macOS and Windows their files are one file. If your
recordings are not WAV files, [file-formats.md](file-formats.md) says what a `.npz`, `.npy` or
`.h5` clip holds.

## 3. Start a project and put the clips in

```bash
drosomark init my_project --annotators a1,a2
cp my_clips/*.wav my_project/clips/
cp my_clips/clips.csv my_project/
```

`init` prints the files it made: `config.yaml`, `clips/`, `annotations/`, an empty
`annotation_queue.csv` and a `README.txt`. `--annotators` writes everyone allowed to sign off
into `assignment.annotators`. `init` never replaces a file, so in a folder that already holds a
project you see:

<!-- error:init-exists -->
```text
drosomark init: error: my_project already holds README.txt, annotation_queue.csv, config.yaml. Nothing was written; init never replaces a file. Choose an empty folder, or move them first.
```

Pick a new folder name, or move the old files away first.

## 4. Settings: channels, classes and bands

`my_project/config.yaml` is a copy of every default, with a comment on each setting. Change only
what differs for your rig. For the example recording, change the existing `channels:` block in
`my_project/config.yaml` to:

```yaml
channels:
  count: 4
  names: [front, back, left, right]
```

Change the block that is there rather than add a second one at the end: a key that appears
twice is refused, with the line of each.

- **Rate.** Each clip carries its own rate, so there is no rate to set.
- **Channels.** `channels.count` refuses a clip with any other count; `channels.names` labels
  the channels on screen.
- **Classes.** `classes` lists what can be marked: `pulse` (a point) and `sine` (an interval)
  by default. Each has a hotkey, a view width and a colour.
- **Bands.** Set the bands to where your signal is: `display.point_band_hz`, the two
  `display.spectrogram` panels and the review bands. [configuration.md](configuration.md) lists
  every setting.

Then check the settings at your sample rate:

```bash
drosomark check-config my_project/config.yaml --rate 10000
```

It prints the classes, channels and display settings at that rate, and ends with `ok`. A band
that your sample rate cannot hold is refused, for example at 1 kHz:

<!-- error:nyquist -->
```text
drosomark check-config: error: at 1000 Hz: display.point_band_hz tops out at 600 Hz, at or above the Nyquist frequency 500 Hz of a clip sampled at 1000 Hz. It is used by the point classes and by survey.band_passed.
```

Lower the band in `config.yaml` and check again.

## 5. Write the queue

The queue is the order the clips are marked in, and it decides who gets which clips. Write it
from the clips:

```bash
drosomark queue --dir my_project
```

You see how many clips it listed, the order and the seed, and the first few clip keys:

<!-- output:queue -->
```text
wrote annotation_queue.csv: 3 clip(s) in random order, seed 0. This is recorded in annotation_queue.json.
first in the queue: long_recording_…, long_recording_…, long_recording_…
```

The order is random by default, so any first part of the queue is a random sample of the clips.
That matters in two ways. With `assignment.rule: prefix:N`, everyone but the coverage annotator
gets the first N clips, and those are a random sample. And when marking stops early, the clips
marked so far are a random sample too. `annotation_queue.json` stores the seed, so anyone can
rebuild the same order from the same clips. `--order name` sorts the clips by name instead, and
`--seed` picks another shuffle.

The queue is written once. Running `queue` on a project that has one gives:

<!-- error:queue-exists -->
```text
drosomark queue: error: …/annotation_queue.csv already lists 3 clip(s). The queue is the assignment, so it is never replaced. Nothing was written. To start over before anyone marks, delete it and annotation_queue.json yourself, then run this again.
```

Once anyone has marked or signed off a clip, `queue` refuses even with those files deleted,
since a new queue would hand the clips out differently:

<!-- error:queue-started -->
```text
drosomark queue: error: marking has started here: annotations/a1 holds files (e.g. …). Nothing was written. Each annotator is assigned a part of the queue, so a new queue would move clips between annotators. Keep the queue you have.
```

The other common refusal is one clip saved in two formats; keep one of the files:

<!-- error:two-files -->
```text
drosomark queue: error: clip long_recording_0000000000 has two files, long_recording_0000000000.npz and long_recording_0000000000.wav. Keep one.
```

## 6. Write down the marking rules

Each sign-off records which version of your written marking rules it was made under. Save this
as `my_project/convention.md`, with your own rules:

```markdown
# Marking rules

CONVENTION VERSION: `v1`

- Pulse: click the largest positive or negative excursion of the band-passed trace, once per
  pulse, on the clearest channel.
- Sine: mark each bout from where the tone starts to where it stops, read on the waveform of the
  clearest channel, not on the spectrogram. A gap shorter than ___ ms stays inside one bout.
  Sine and pulse do not overlap.
- Not song: a line at a multiple of the mains frequency that runs through the whole clip.
  During copulation: ___. Female song, flight tone, grooming, footfalls and knocks: ___.
- Something seen but not marked: add a timed note.
- A clip with no song is signed off with no marks.
```

Fill in each `___` before anyone marks: the tool does not choose these for you.
[marking.md](marking.md#what-to-mark) says what each rule is for.

Then change the existing `convention:` block in `my_project/config.yaml` to:

```yaml
convention:
  path: convention.md
```

and check it:

```bash
drosomark check-config my_project/config.yaml
```

The `convention:` line shows the file, its version `'v1'` and the start of its hash. When the
file has no version line, you see:

<!-- error:convention -->
```text
drosomark check-config: error: …/convention.md has no version line matching 'CONVENTION VERSION:\\s*`([^`]+)`', or a blank one, so a claimed version cannot be checked against it.
```

Add the line `` CONVENTION VERSION: `v1` ``. When you change the rules, change the version too.
Save the file with LF line endings; a copy with Windows (CRLF) line endings is refused.

## 7. Hand out a copy and open the marking app

Each annotator works in their own copy of the project, clips included, and you keep yours apart
from theirs. Make one for each annotator with `handout`, and send it, for example as a zip:

```bash
drosomark handout --dir my_project --annotator a1 --out handout_a1
```

A hand-out holds the clips, the settings, the convention, the queue and that annotator's own
marks and sign-offs, and nobody else's; `handout` prints what it copied. The annotator opens
the marking app in their copy:

```bash
drosomark mark --dir handout_a1 --annotator a1
```

The terminal says `Marking as a1` and gives the address, and a browser tab opens on the first
clip of the queue. Leave the terminal open while you mark; Ctrl+C there stops the app.
[marking.md](marking.md) explains the screen and the keys.

An id that is not in `assignment.annotators` is refused:

<!-- error:unknown-annotator -->
```text
drosomark mark: error: unknown annotator 'a3'. Allowed ids (assignment.annotators): a1, a2. Check --annotator, or add the id to the settings.
```

If the page says the tool will not start because the queue and the clips differ, you skipped
step 5, or added clips after it:

<!-- error:queue-mismatch -->
```text
…/annotation_queue.csv and the clip set name different clips: 0 only in the queue, 3 only in the clip set (e.g. clip …). Remake the queue rather than reconciling by hand.
```

A queue changed by hand after `queue` wrote it is refused by `mark`, `sign-off`, `progress` and
`pack`, since the change moves clips between annotators:

<!-- error:queue-edited -->
```text
drosomark progress: error: …/annotation_queue.csv was edited after `drosomark queue` wrote it: its sha256 is …, and annotation_queue.json records …. The queue is the assignment, so an edit moves clips between annotators. Restore the queue from the copy you were given. If the edit is deliberate, delete annotation_queue.json; the queue is then taken as made by hand.
```

## 8. Sign off, check progress and send the work back

Mark every event in the clip. Then tick <samp>I have checked the whole clip for …</samp> for
each class and press <samp>Sign off this clip</samp>. The app checks that you have looked over
the whole clip first, and offers <samp>Show the first part not yet shown</samp> if you have not.

The annotator, in their copy:

```bash
drosomark progress --dir handout_a1 --annotator a1
drosomark pack --dir handout_a1 --annotator a1
```

`progress` shows `a1: 1 of 3 signed off, 2 to go` and the next clip in the queue; a clip whose
marks changed since its sign-off does not count. `pack` writes one zip into
`handout_a1/returns/` with the annotator's marks and their own sign-offs, and prints the path to
send back. An annotator with nothing marked yet has nothing to pack:

<!-- error:pack-empty -->
```text
drosomark pack: error: …/annotations/a2 is not a folder, so there is nothing to send back.
```

You collect the zips you receive into your own copy, then check where each annotator stands:

```bash
drosomark collect --dir my_project handout_a1/returns/return_a1_*.zip
drosomark progress --dir my_project --annotator a1
```

Each zip is named for one annotator, and only that annotator's folder and sign-offs are taken
from it; a zip that holds anything else is refused whole, and the other zips are still
collected. The marks go into `annotations/<id>/`, and the sign-offs into
`annotations/reviewed.csv`, under the same lock the tools use. A sign-off replaces an earlier
one for the same clip and person only when it is newer, and a zip packed before the last one
taken from the same person leaves their marks as they are, so the order the zips arrive in does
not matter. `annotations/collected.csv` records the newest zip taken from each person.
Collecting warns about clips whose marks changed since their sign-off, and about sign-offs that
record no sha256 of the marks.

When the marking is done, [scoring.md](scoring.md) shows how to export the signed-off clips as a
test set, measure the agreement between two annotators and score a detector.

## 9. Review a detector's proposals instead

When a detector has already found the events, you review its proposals rather than mark from
scratch. A review set is for training, so cut its clips from a recording that gives no clip to
the hand-marked test set in `my_project` (step 2). Cut the second recording, start a review
project and put its clips in:

```bash
python cut_clips.py second_recording.wav my_review_clips
drosomark init my_review --review --annotators r1
cp my_review_clips/*.wav my_review/clips/
cp my_review_clips/clips.csv my_review/
drosomark check-disjoint --gold my_project --train my_review
```

`check-disjoint` reads both `clips.csv` files and refuses, with exit status 1, when the two
projects share a clip, identical audio under any name, or a recording, and with exit status 2
when something it was asked to compare cannot be compared. Here they share nothing.

`init` prints `config.yaml`, `clips/`, `proposals/`, `candidates.csv` (just its header) and a
`README.txt` that says what a detector writes. The review project has its own settings, so give
it the channels from step 4: change the existing `channels:` block in `my_review/config.yaml` to:

```yaml
channels:
  count: 4
  names: [front, back, left, right]
```

Your detector writes `candidates.csv`, listing the clips to review, and one
`proposals/<clip_key>_proposals.csv` per clip. Save this as `detect.py`, and replace `detect`
with your own detector:

```python
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from drosomark.cli import clip_files
from drosomark.readers import load_clip

project = Path("my_review")


def detect(x, rate):
    """A stand-in detector: peaks on the loudest channel, at least 10 ms apart."""
    channel = int(np.argmax(np.abs(x).max(axis=0)))
    size = np.abs(x[:, channel])
    peaks, _ = find_peaks(size, height=8 * np.median(size), distance=round(0.01 * rate))
    return channel, [("pulse", n / rate, n / rate, channel) for n in peaks]


rows = ["clip_key,channel"]
for key, clip in clip_files(project).items():   # every clip the tools read, by clip key
    x, rate = load_clip(clip)
    channel, events = detect(x, rate)
    lines = ["name,start_seconds,stop_seconds,channel"]
    lines += [f"{name},{start},{stop},{ch}" for name, start, stop, ch in events]
    (project / "proposals" / f"{key}_proposals.csv").write_text("\n".join(lines) + "\n")
    rows.append(f"{key},{channel}")
(project / "candidates.csv").write_text("\n".join(rows) + "\n")
```

`clip_files` lists the clips as the tools do: by clip key, in any format they read, hidden
files left out. The `channel` column in `candidates.csv` is optional; it names the channel the
app shows first for that clip, here the loudest.

Run it and open the review app:

```bash
python detect.py
drosomark review --dir my_review --reviewer r1
```

The app goes through the clips in a fixed random order, seeded by `audit.review_seed`, and
shows each under a short key instead of its file name, since a name can give away a group. The
proposals are drawn on the clip. Fix them, then decide the clip: Accept, Reject or Uncertain.
[reviewing.md](reviewing.md) explains how.

Before you decide, look over the whole clip in views of `review.sweep_max_view_s` or narrower.
Views count from your first move on the clip, and the **Steps** checklist in the sidebar shows
how much you have seen. If you press Reject before that, or Accept while a class would be recorded as absent, the
first press only warns, and the button then reads <samp>Reject anyway</samp> or
<samp>Accept anyway</samp>. A second decision within `review.min_decision_gap_s` of the first
is taken as a double press and refused: <samp>Ignored a second decision pressed straight after
the first.</samp>

When every clip is decided, switch the sidebar to <samp>Spot-check</samp>. It checks a random
sample of your decisions again, in strata (every accepted clip, accepted clips with no marks of
one class, every rejected clip, and more when the settings name a bucket column), and within each
stratum it judges each group on its own. A group's clips appear once every clip of the group is
decided. In <samp>Accepted clips</samp> you first take a look with the marks hidden and say
which classes you hear; then the marks are shown and you give a verdict. Round 1 judges each
group at fixed checkpoints: `drosomark check-config` prints them for your settings, and the
table in [spot-check.md](spot-check.md) gives them at the defaults. A group with fewer clips
than the first checkpoint is judged only when every one of its clips is checked.

`init --review` turns training gates on: `training.hold_rejects` and `training.hold_strata`
listing every `absent:<class>` stratum. A reject, and an accept that records a class as absent,
train only once a spot-check round of their stratum is clean. Then:

```bash
drosomark audit-report --dir my_review
drosomark export --dir my_review --out my_training_set
```

The accepted marks follow the detector: it chose the candidates, its false alarms are the
rejects, and its timing places every point you did not move. Use them to train, never to evaluate
the detector; evaluate it on the hand-marked clips of `my_project`.
[reviewing.md](reviewing.md) says more, and how a bucket of clips drawn at random helps.

`audit-report` prints the spot-check's result and how many clips train. `export` copies the
marks of every clip that trains into `my_training_set/`; the audio stays in `clips/`. Its
`manifest.csv` lists every candidate, with a `trains` column: here the accepted clip records sine
as absent, so it is held until the `absent:sine` stratum is clean, and nothing trains yet. When `candidates.csv` names a clip that has no file in `clips/`, you see:

<!-- error:candidate-no-clip -->
```text
drosomark audit-report: error: …/candidates.csv: row … names a clip with no file in clips/
```

Fix the name in `candidates.csv`, or put the clip in `clips/`.
[detector-proposals.md](detector-proposals.md) lists every rule for the files a detector writes.
