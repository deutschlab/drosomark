# Marking clips by hand

This guide is for the person marking. You mark every event in each clip yourself: the tool never
proposes a mark and never moves one. Each mark is stored at the exact sample you click.

## Try it first

Copy the practice set to a new folder, so your marks do not land in the packaged copy, and open it:

```bash
drosomark example practice my_practice
drosomark mark --dir my_practice --annotator trainee
```

A browser tab opens. Leave the terminal window open while you mark; press Ctrl+C there to stop.
When every practice clip is signed off, compare your marks with `answers.csv` in the folder.
Nothing in a practice set is ever sent back.

## What is on the screen

- **The survey** shows every channel over the whole clip. Click it to move there.
- **The channel buttons** pick the channel you mark on. The number under each is its clarity,
  the peak in view over that channel's own noise: higher is clearer. Mark on the clearest one.
  The caption gives what Gaussian noise alone reads and the value it stays under in 95% of
  views, so a number near those means nothing is there. A steady line in the band (hum) lowers
  what noise alone reads on a channel; the caption names such a channel with its own figure
  (`marking.clarity_line_ratio`).
- **The strip** above the view shows a longer stretch around it, with your marks on it.
- **The view** is the part you mark in, with a spectrogram under it and audio you can play.
  While you mark, the trace is band-passed to the point band for a point class and to the
  interval band for an interval class. Move view shows the raw trace. The spectrogram leaves a
  few milliseconds blank at each end of the clip, where its window does not fit, and its caption
  says how many.
- **The playhead** is a red line on the view, the strip and the survey that follows the audio
  you last played, so you can see which sound you are hearing (`display.playhead`).
- **The status line** above the view always says what your next click will do.

## Marking

Press a class's letter to start marking it. In the default setup that is
<kbd data-key="class:pulse">P</kbd> for pulse and <kbd data-key="class:sine">S</kbd> for sine.
<kbd data-key="mode_move">N</kbd> goes back to Move view, where a click only moves the view.

- **A point class** (pulse): each click marks one event, at the sample you clicked, on the
  chosen channel.
- **An interval class** (sine): the first click starts it, the second ends it.
  <kbd data-key="cancel">X</kbd> cancels one you started.

<kbd data-key="undo">U</kbd> undoes your last change on this clip.
<kbd data-key="delete_near">D</kbd>, or <samp>✕ nearest</samp>, deletes the mark nearest your
last click, within the view, and says so when there is none to delete.
<samp>Marks list: delete, adjust or go to</samp> lists every mark, and each of its buttons names
the time of its mark. Every change is saved at once, to
`annotations/<your id>/<clip>_annotations.csv`. There is no save button.

Move along the clip with <kbd data-key="step_fwd">Right</kbd> and
<kbd data-key="step_back">Left</kbd>, and page the strip with
<kbd data-key="jump_fwd">F</kbd> and <kbd data-key="jump_back">B</kbd>.
Two marks of one point class closer than `marking.duplicate_warn_ms` read as one event marked
twice: the app warns, and sign-off refuses the clip until one is deleted.

## What to mark

Your project's written convention has the last word. These are the points it must settle, and
what the practice set's convention says.

- **Pulse.** Click the largest positive or negative excursion of the band-passed trace, once per
  pulse, on the clearest channel. A pulse's sign flips with where the fly stands relative to the
  microphone, so do not look only for the largest positive peak. Which peak is largest also
  depends on the band, so the band (`display.point_band_hz`) is part of the convention.
- **Sine.** Read a bout's start and stop on the trace of the clearest channel, not on the
  spectrogram. The spectrogram's window (`display.spectrogram.interval`, 80 ms by default) smears
  an edge by tens of milliseconds. While you mark an interval class, the trace is band-passed to
  the interval band, `review.envelope.interval_band_hz` (`display.interval_band_passed`). A bout
  then shows as the carrier rising out of the noise and falling back into it, and its start and
  stop are where that happens. The convention says how short a gap can be and still stay inside
  one bout; the tool does not choose that value. Sine and pulse do not overlap: a bout ends where
  a pulse train starts.
- **Pulse types.** One pulse class covers both pulse types, Pfast and Pslow. Clemens et al. [1]
  separated them by unsupervised clustering of the pulse shapes, not by eye, so do not add hand
  classes for them.
- **Not song.** The convention must say what it does with sound that is not male courtship
  song: audio during copulation, female song (females of *D. melanogaster* sing during
  copulation [2]), the tone of flight or a wing buzz, grooming, footfalls and broadband knocks.
  In review, Reject means no song as the convention defines it.
- **Mains hum.** A steady line at a mains multiple that runs through the whole clip is hum. Sine
  can sit at the same frequency: there the line grows stronger for the bout's length, with a
  start and a stop (the `row_floor` colour scale, `display.spectrogram.colour_reference`, makes
  this easier to see). At 50 Hz the third harmonic is 150 Hz; at 60 Hz, 120 and 180 Hz both fall
  inside the default sine band. Set `mains_fundamental_hz` for your country: the spectrogram
  ticks sit at its multiples.
- **Unsure.** For something you see but do not mark, add a timed note
  (<samp>Add timed note</samp>, under the clip's notes): its start, stop, an optional frequency and
  a few words. Notes go to `annotations/<your id>/notes.md` and change no mark. A project that wants
  uncertain spans as marks can add an interval class for them
  ([configuration.md](configuration.md#label-classes)).
- **Duplicates.** Set `marking.duplicate_warn_ms` below the shortest real interval between two
  pulses of your species and above the length of one pulse, so that two clicks on one pulse are
  caught and two real pulses never are.

## Signing off a clip

Sign off a clip when you have marked everything in it, even if it holds no song: an empty file
looks the same whether the clip was opened or not, and the sign-off is what says you finished it.

1. For each class, tick <samp>I have checked the whole clip for …</samp>.
2. Press <samp>Sign off this clip</samp>.

Each class has its own coverage line, which says how much of the clip its strip has shown. If
the strip has not shown the whole clip, the app asks before signing off and says how much is
missing and where. It asks for a point class that has marks, and for any class with no marks,
since signing that off says the class is absent from the whole clip.
<samp>Show the first part not yet shown</samp> takes you there, and
<samp>Sign off anyway</samp> signs off as it is. Marks at the start or end of a clip are the
easiest to miss.

The sign-off sits in the sidebar, beside the **Steps** checklist. A sign-off cannot be undone.
Sign-off refuses a clip whose marks are off the sample grid or outside the clip.

Each sign-off is a row in `annotations/reviewed.csv`. It records the sha256 of the marks file it
vouches for, and, if your project has a written convention, the convention's version line and the
file's hash. You can also sign off from the command line:

```bash
drosomark sign-off --dir my_practice --annotator trainee --convention-version practice-2 practice-01
```

A clip with no marks file is signed off from the command line with a header-only file: every
class examined, none present.

To change a signed-off clip, tick <samp>allow changes to this signed-off clip</samp>. Changes
after a sign-off are logged with their time. A clip whose marks changed since its sign-off shows a
warning and does not count as signed off; sign it off again, and the new row replaces the old
one. A sign-off row written without a sha256 reads as unverified: the tool cannot tell whether the
marks changed since.

## Where you stand, and sending your work back

```bash
drosomark progress --dir <folder> --annotator <id>
drosomark pack --dir <folder> --annotator <id>
```

`progress` shows how many of your clips are signed off and the next one in the queue. A clip
changed since its sign-off is not counted. `pack`, or the <samp>Package my work</samp> button,
writes one zip with your folder and your own sign-offs. Send that file back.

## Every key

Each button also shows its key. Keys pause while you type in a box, Alt keys included; click an
empty part of the page (not the view) to use them again. On a Mac, Alt is ⌥ Option, and the
clip keys are Fn+⌥ Option+↑, ↓ and →. The same table is in the app, under <samp>Keys and help</samp>.

<!-- generated:mark-keys start -->
With the default classes (pulse, sine) on a clip of 10 channels; a clip of more than 10 channels has no digit keys, and your own classes bring their own letters.

| key | what it does |
|---|---|
| <kbd>N</kbd> | Move view: a click moves the view and marks nothing |
| <kbd>P</kbd> | Mark pulse: a click marks one at the sample clicked |
| <kbd>S</kbd> | Mark sine: one click starts it, the next ends it |
| <kbd>0-9</kbd> | choose the channel |
| <kbd>Left</kbd> | step one view back |
| <kbd>Right</kbd> | step one view forward |
| <kbd>B</kbd> | page the strip back |
| <kbd>F</kbd> | page the strip forward |
| <kbd>J</kbd> | go to the previous mark of the class being marked (any class in Move view) |
| <kbd>K</kbd> | go to the next mark of the class being marked (any class in Move view) |
| <kbd>U</kbd> | undo the last change on this clip |
| <kbd>D</kbd> | delete the mark nearest your last click, in the view |
| <kbd>X</kbd> | cancel a started interval |
| <kbd>Up</kbd> | wider view (Move view only) |
| <kbd>Down</kbd> | narrower view (Move view only) |
| <kbd>Alt+PageUp</kbd> | previous clip; on a Mac, Fn+⌥ Option+↑ |
| <kbd>Alt+PageDown</kbd> | next clip; on a Mac, Fn+⌥ Option+↓ |
| <kbd>Alt+End</kbd> | next clip not signed off; on a Mac, Fn+⌥ Option+→ |
<!-- generated:mark-keys end -->

## References

1. Clemens, J., Coen, P., Roemschied, F. A., Pereira, T. D., Mazumder, D., Aldarondo, D. E.,
   Pacheco, D. A. and Murthy, M. (2018). Discovery of a new song mode in *Drosophila* reveals hidden
   structure in the sensory and neural drivers of behavior. *Current Biology* 28(15),
   2400–2412.e6. https://doi.org/10.1016/j.cub.2018.06.011
2. Kerwin, P., Yuan, J. and von Philipsborn, A. C. (2020). Female copulation song is modulated by
   seminal fluid. *Nature Communications* 11, 1430. https://doi.org/10.1038/s41467-020-15260-6
