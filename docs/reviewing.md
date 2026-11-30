# Reviewing a detector's proposals

This guide is for the reviewer. A detector has proposed events in each clip. You fix them and
decide the clip; then a spot-check re-checks a random sample of your decisions and judges
whether too many could be wrong.

## Try it first

Copy the practice set to a new folder, since the app writes `review/` into the folder it
reviews:

```bash
drosomark example review_demo my_review_demo
drosomark review --dir my_review_demo --reviewer trainee
```

Its proposals carry deliberate errors. When you are done, compare `review/accepted/` with
`answers.csv`. Each clip is shown by a short key, never by its file name, and the columns the
settings mark as blind never reach the screen. That guards against seeing a group by chance, not
against looking it up: the seed (`audit.review_seed`) and the blind columns of
`candidates.csv` are in the reviewer's own copy of the project.

## What the review set is, and is not

A reviewed set inherits the detector's choices:

- the candidates are only the clips the detector chose, so song it never finds is missing from
  the set. Add a bucket of clips drawn uniformly at random from the recordings to
  `candidates.csv`, with its own value in `audit.bucket_column`, so the spot-check judges it on
  its own;
- the rejected clips are only the detector's false alarms, not a sample of all the sound that is
  not song;
- an accepted point sits where the detector put it, unless you moved it, so accepted times follow
  the detector's timing, not the convention a hand marker follows.

So accepted review labels are not independent of the detector, and must never be used to
evaluate it. Evaluate a detector on clips marked by hand from scratch (`drosomark mark`), cut from
recordings that no training clip comes from, or from other rigs or days when sessions share
their acoustics.

The sidebar switches between two modes: <samp>Review pile</samp>, where you decide clips, and
<samp>Spot-check</samp>, where you check them again. In both, a red line on the view and the
survey follows the audio you last played (`display.playhead`).

## Fixing the marks

The proposals are drawn on the clip. Press a class's letter to edit that class, such as
<kbd data-key="class:pulse">P</kbd> for pulse; <kbd data-key="mode_move">N</kbd> goes back to
Move view, where a click changes nothing. Marks can be edited only in narrow views: of
`review.click_max_view_s` or less, and of at most `review.click_max_samples` samples, so that
each click lands on the sample under it.

- **A point class**: a click on a mark removes it, a click where you removed a proposed one puts
  it back, and a click anywhere else adds one at the sample clicked.
- **An interval class**: a click on an edge picks it up and the next click puts it down. A click
  elsewhere starts a new interval and the next click ends it. <kbd data-key="cancel">X</kbd>
  cancels either.
- <kbd data-key="class_all:pulse">Shift+P</kbd>, or the class's <samp>Clear …</samp> button,
  removes every mark of that class. With none left the button reads <samp>Re-add …</samp> and
  puts the proposed ones back.

<kbd data-key="undo_edit">U</kbd> undoes your last edit on this clip. <samp>Edits stay in this tab
until you decide</samp>: nothing is saved before Accept, and closing the tab or reloading loses
them.

Before you decide, look over the whole clip in views of `review.sweep_max_view_s` or narrower.
The **Steps** checklist in the sidebar says how much of it you have seen.

## Deciding a clip

The decision buttons sit under the view.

- **Accept** (<kbd data-key="accept">1</kbd>): the marks on screen are saved. A class with no
  marks is recorded as checked and absent, so the clip teaches that it holds none, unless you
  tick that class's box under <samp>Not checked on this clip</samp>: it is then recorded as
  neither present nor absent.
- **Reject** (<kbd data-key="reject">2</kbd>): the clip holds no song, as your convention
  defines song. It trains as a negative example: all of it is taught as background. The
  convention decides what counts: copulation audio, female song, flight tone, grooming and
  knocks ([marking.md](marking.md#what-to-mark) lists them).
- **Uncertain** (<kbd data-key="uncertain">3</kbd>): the clip is left out of training. Nothing
  is saved and nothing is claimed.

If you have not looked over the whole clip yet, the first press of Accept or Reject only asks.
Accept asks when a class would be recorded as absent; Reject always asks. The question
(<samp>Before you accept: …</samp>) appears in the status line and as a toast, and the button
reads <samp>Accept anyway</samp> or <samp>Reject anyway</samp>; press it again to go ahead, or
step through the rest of the clip first. Accept is refused while nothing is marked: that clip is
a Reject.

**U or Z?** <kbd data-key="undo_edit">U</kbd> undoes one edit of the marks on the clip in front
of you. <kbd data-key="undo">Z</kbd> undoes your last decision, on whichever clip it was: the clip
is undecided again. In the spot-check it undoes your last verdict, if that verdict is a Good and
its group has no result yet in the round; a verdict that counts as wrong stays, since taking it
back could only make the result less cautious. To change a decided clip,
press <samp>Change decision</samp>: an accepted clip reopens with the marks it was saved with,
any other with the proposals.

## The spot-check

Accepting a detector's marks takes one click, so some accepted clips will be wrong. The
spot-check estimates how many. [spot-check.md](spot-check.md) gives the method; this is what you
do. You check your own decisions, so the spot-check catches slips, not a sound you always
misread; a second reviewer, or a hand-marked test set, catches that.

Decided clips fall into strata: all accepted clips, accepted clips with no marks of each class,
rejected clips, and, when the settings name a bucket column, the accepted clips of each bucket.
With `training.hold_rejects` on and buckets listed in `training.hold_reject_buckets`, the rejected
clips of each listed bucket form a stratum too. Pick a stratum in the sidebar. A group's clips appear
once every clip of that group is decided (Uncertain counts as decided), in a fixed random order. Work from the top: only clips checked in order, from
the start, count.

In the <samp>Accepted clips</samp> stratum, and in each stratum of accepted clips of one bucket, you
first take a **first look** with the marks hidden: press
<kbd data-key="class_all:pulse">Shift+P</kbd> and the like for each class you see or hear (none
is a valid answer), then <kbd data-key="reveal">Enter</kbd> to show the marks. A look without
the marks can find song they left out. Then give a verdict. Each verdict has its own number key,
the same on every clip (<kbd data-key="verdicts">1-6</kbd> with the default classes); a verdict
the clip is not offered is greyed out:

- **Good** (<kbd data-key="verdict:good">1</kbd>): every mark is right and nothing is missing,
  including the classes recorded as absent. On a rejected clip the same button reads
  **Correct**: the clip holds no song.
- **Not song** (<kbd data-key="verdict:not_song">2</kbd>): the marked events are not song. A
  rejected clip is never offered it.
- **pulse off** (<kbd data-key="verdict:pulse_off">3</kbd>) / **sine edges**
  (<kbd data-key="verdict:sine_off">4</kbd>): that class's marks are off their events. Your
  convention says how far off counts; with `review.snap_point_s` above 0, review points sit on
  envelope peaks rather than on the largest excursion.
- **missed pulse** (<kbd data-key="verdict:missed_pulse">5</kbd>) / **missed sine**
  (<kbd data-key="verdict:missed_sine">6</kbd>): that class is present and not marked.

Good is saved at once. Any other verdict cannot be undone, so its first press only asks: the
status line asks <samp>Sure?</samp>, the button reads <samp>Sure? …</samp>, and a second press
records it. The sidebar holds <samp>↶ Undo last verdict</samp> and how many clips of the stratum
are checked; the result box sits at the bottom of the page, with <samp>Why a spot-check</samp>
folded under it.

A verdict does not change the decision. A verdict that finds the clip wrong keeps it out of
training until you decide it again in the review pile with different marks, or a later round of
the same stratum finds it good with a verdict that counts, one in the run checked from the start
of the order. On an accepted clip that is any verdict but Good; on a rejected clip, a missed
class. A clip that cannot be shown takes a skip: the skip counts as wrong in the round, and the clip
still trains as decided.

A group whose clips are not all decided is not checked yet. The report lists it, with how many of
its clips are undecided, and the stratum cannot pass while it waits. With no training gate on the
stratum, the decided clips of such a group train without being checked, and `export` prints a
warning for each stratum that trains while not clean.

## Rounds

Each group is judged at fixed checkpoints: clean with no wrong clip among its first so many,
or with up to `audit.max_slips` wrong among more. Past the last checkpoint it is not clean. Once
every clip in a group's order is checked, each with a verdict and none skipped, the group is a
census: it is judged on its exact share of wrong clips, whatever a checkpoint said before. So a
group that is not clean at a checkpoint stays not clean for the round unless you check every
clip in its order.

Each round is judged by the round's whole audit settings as it started, stored in
`review/spot_rounds.csv`: `audit.conf`, `audit.tolerance`, the group, cluster and bucket columns
and every other `audit` setting. Changing them later changes only rounds started after the change;
the report says when a round's settings differ from the config.

A group that is not clean needs a new round, and a new round checks every group of the
stratum again. Decide every clip in the failed round's order again
in the review pile, or reopen it; then <samp>Start a new spot-check round</samp> appears. The new
round checks the current decisions in a new random order. A new round is also offered when every
group in the order is clean but some clips were decided after their group's order was fixed: the
round that was clean does not cover them. Each round may spend half the error the round before it
could.

## What "held" means

A clip is held when it is decided but kept out of training for now. Two things hold a clip:

- a training gate (`training.hold_strata`, `training.hold_rejects`) whose stratum's current
  round is not clean, or does not cover the clip, for instance because its group still has
  undecided clips. A round started after a failure holds every clip of the stratum until it is
  clean. A round started to cover late clips holds only the clips the clean round before it did
  not cover, and holds the whole stratum again if it is not clean;
- a verdict that found the clip's marks wrong, while the marks are unchanged.

A clip held by a gate trains once its stratum is clean in a round that covers it. A clip a
verdict found wrong stays out until it is decided again, and then trains once its marks differ
from the marks found wrong, or once a later round of the same stratum finds it good with a verdict
that counts: one in the run checked from the start of the order. Any gate on it still applies.
`drosomark audit-report --dir <folder>` prints each stratum's result and how many clips each
gate holds;
`drosomark export --dir <folder> --out <new folder>` copies only the clips that train.

## Every key

Each button also shows its key. Keys pause while you type in a box, Alt keys included. On a
Mac, Alt is ⌥ Option. The same table is in the app, under <samp>Keys and help</samp>.

<!-- generated:review-keys start -->
With the default classes (pulse, sine); your own classes bring their own letters.

| key | what it does |
|---|---|
| <kbd>N</kbd> | Move view: a click moves the view and changes nothing |
| <kbd>P</kbd> | Edit pulse: clicks change pulse marks |
| <kbd>Shift+P</kbd> | remove every pulse mark, or put the proposed ones back when none is left (in the spot-check's first look: you heard pulse) |
| <kbd>S</kbd> | Edit sine: clicks change sine marks |
| <kbd>Shift+S</kbd> | remove every sine mark, or put the proposed ones back when none is left (in the spot-check's first look: you heard sine) |
| <kbd>Left</kbd> | step one view back |
| <kbd>Right</kbd> | step one view forward |
| <kbd>Up</kbd> | wider view |
| <kbd>Down</kbd> | narrower view |
| <kbd>J</kbd> | go to the previous mark |
| <kbd>K</kbd> | go to the next mark |
| <kbd>U</kbd> | undo the last edit on this clip |
| <kbd>X</kbd> | cancel a started interval or a picked-up edge |
| <kbd>1</kbd> | Accept: save the marks on screen |
| <kbd>2</kbd> | Reject: the clip holds no song and trains as a negative example |
| <kbd>3</kbd> | Uncertain: leave the clip out of training |
| <kbd>Z</kbd> | undo your last decision, on any clip (in the spot-check, your last verdict) |
| <kbd>Alt+PageUp</kbd> | previous clip; on a Mac, Fn+⌥ Option+↑ |
| <kbd>Alt+PageDown</kbd> | next clip; on a Mac, Fn+⌥ Option+↓ |
| <kbd>Alt+End</kbd> | next clip not yet decided (in the spot-check, not yet checked); on a Mac, Fn+⌥ Option+→ |
| <kbd>Enter</kbd> | show the marks after the first look |
| <kbd>1</kbd> | in the spot-check: ✓ Good (the marks are right, and nothing was missed); any but Good asks for a second press |
| <kbd>2</kbd> | in the spot-check: ✗ Not song (the marked events are not song); any but Good asks for a second press |
| <kbd>3</kbd> | in the spot-check: pulse off (pulse marks are off their events); any but Good asks for a second press |
| <kbd>4</kbd> | in the spot-check: sine edges (sine edges are off); any but Good asks for a second press |
| <kbd>5</kbd> | in the spot-check: missed pulse (a pulse is present and not marked); any but Good asks for a second press |
| <kbd>6</kbd> | in the spot-check: missed sine (a sine is present and not marked); any but Good asks for a second press |
<!-- generated:review-keys end -->
