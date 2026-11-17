# Reviewing a detector's proposals

This guide is for the reviewer. A detector has proposed events in each clip. You fix them and
decide the clip; then a spot-check re-checks a random sample of your decisions and says how many
could be wrong.

## Try it first

Copy the practice set, since the app writes `review/` into the folder it reviews:

```bash
cp -r examples/review_demo my_review_demo
drosomark review --dir my_review_demo --reviewer trainee
```

Its proposals carry deliberate errors. When you are done, compare `review/accepted/` with
`answers.csv`. Each clip is shown by a short key, never by its file name, and the columns the
settings mark as blind never reach the screen.

The sidebar switches between two modes: <samp>Review pile</samp>, where you decide clips, and
<samp>Spot-check</samp>, where you check them again.

## Fixing the marks

The proposals are drawn on the clip. Press a class's letter to edit that class, such as
<kbd data-key="class:pulse">P</kbd> for pulse; <kbd data-key="mode_move">N</kbd> goes back to
Move view, where a click changes nothing. Marks can be edited only in narrow views, of
`review.click_max_view_s` or less.

- **A point class**: a click on a mark removes it, a click where you removed a proposed one puts
  it back, and a click anywhere else adds one at the sample clicked.
- **An interval class**: a click on an edge picks it up and the next click puts it down. A click
  elsewhere starts a new interval and the next click ends it. <kbd data-key="cancel">X</kbd>
  cancels either.
- <kbd data-key="class_all:pulse">Shift+P</kbd> removes every mark of that class, or puts the
  proposed ones back when none is left.

<kbd data-key="undo_edit">U</kbd> undoes your last edit on this clip.

Before you decide, look over the whole clip in views of `review.sweep_max_view_s` or narrower.
The **Steps** line says how much of it you have seen.

## Deciding a clip

- **Accept** (<kbd data-key="accept">1</kbd>): the marks on screen are saved. A class with no
  marks is recorded as checked and absent, so the clip teaches that it holds none.
- **Reject** (<kbd data-key="reject">2</kbd>): the clip holds no song. It trains as a negative
  example: all of it is taught as background.
- **Uncertain** (<kbd data-key="uncertain">3</kbd>): the clip is left out of training. Nothing
  is saved and nothing is claimed.

If you have not looked over the whole clip yet, the first press of Accept or Reject only warns
you. Accept warns when a class would be recorded as absent; Reject always warns. The button then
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
spot-check measures how many. [spot-check.md](spot-check.md) gives the method; this is what you
do.

Decided clips fall into strata: all accepted clips, accepted clips with no marks of each class,
rejected clips, and, when the settings name a bucket column, the accepted clips of each bucket. Pick
a stratum in the sidebar. A group's clips appear once every clip of that group is decided (Uncertain
counts as decided), in a fixed random order. Work from the top: only clips checked in order, from
the start, count.

In the <samp>Accepted clips</samp> stratum, and in each stratum of accepted clips of one bucket, you
first take a **first look** with the marks hidden: press
<kbd data-key="class_all:pulse">Shift+P</kbd> and the like for each class you see or hear (none
is a valid answer), then <kbd data-key="reveal">Enter</kbd> to show the marks. A look without
the marks can find song they left out. Then give a verdict with the number keys
(<kbd data-key="verdicts">1-0</kbd>, in the order shown):

- **Good**: every mark is right and nothing is missing, including the classes recorded as
  absent. On a rejected clip the same button reads **Correct**.
- **Not song**: the marked events are not song.
- **pulse off** / **sine edges**: that class's marks are off their events.
- **missed pulse** / **missed sine**: that class is present and not marked.

A verdict does not change the decision. A verdict that finds the clip wrong keeps it out of
training until you decide it again in the review pile with different marks, or a later round of
the same stratum finds it good with a verdict that counts, one in the run checked from the start
of the order. On an accepted clip that is any verdict but Good; on a rejected clip, a missed
class. Not song on a rejected clip agrees with the reject, and the clip trains as a negative. A
clip that cannot be shown takes a skip: the skip counts as wrong in the round, and the clip
still trains as decided.

A group whose clips are not all decided is not checked yet. The report lists it, with how many of
its clips are undecided, and the stratum cannot pass while it waits. With no training gate on the
stratum, the decided clips of such a group train without being checked.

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
that counts: one in the run checked from the start of the order. Any gate on it still applies. `drosomark audit-report --dir <folder>` prints each stratum's result and how many clips each
gate holds;
`drosomark export --dir <folder> --out <new folder>` copies only the clips that train.

## Every key

Each button also shows its key. The same table is in the app, under
<samp>Keys and help</samp>.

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
| <kbd>PageUp</kbd> | previous clip |
| <kbd>PageDown</kbd> | next clip |
| <kbd>End</kbd> | next clip not yet decided (in the spot-check, not yet checked) |
| <kbd>Enter</kbd> | show the marks after the first look |
| <kbd>1-0</kbd> | in the spot-check, the verdicts in the order shown |
<!-- generated:review-keys end -->
