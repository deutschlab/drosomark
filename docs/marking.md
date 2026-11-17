# Marking clips by hand

This guide is for the person marking. You mark every event in each clip yourself: the tool never
proposes a mark and never moves one. Each mark is stored at the exact sample you click.

## Try it first

Copy the practice set, so your marks do not land in the original, and open it:

```bash
cp -r examples/practice my_practice
drosomark mark --dir my_practice --annotator trainee
```

A browser tab opens. Leave the terminal window open while you mark; press Ctrl+C there to stop.
When every practice clip is signed off, compare your marks with `answers.csv` in the folder.
Nothing in a practice set is ever sent back.

## What is on the screen

- **The survey** shows every channel over the whole clip. Click it to move there.
- **The channel buttons** pick the channel you mark on. The number under each is its clarity,
  the peak in view over that channel's own noise: higher is clearer. Mark on the clearest one.
- **The strip** above the view shows a longer stretch around it, with your marks on it.
- **The view** is the part you mark in, with a spectrogram under it and audio you can play.
- **The status line** above the view always says what your next click will do.

## Marking

Press a class's letter to start marking it. In the default setup that is
<kbd data-key="class:pulse">P</kbd> for pulse and <kbd data-key="class:sine">S</kbd> for sine.
<kbd data-key="mode_move">N</kbd> goes back to Move view, where a click only moves the view.

- **A point class** (pulse): each click marks one event, at the sample you clicked, on the
  chosen channel. Mark each pulse at its largest excursion, or as your convention says.
- **An interval class** (sine): the first click starts it, the second ends it.
  <kbd data-key="cancel">X</kbd> cancels one you started.

<kbd data-key="undo">U</kbd> undoes your last change on this clip.
<samp>Marks list: delete, adjust or go to</samp> lists every mark. Every change is saved at
once, to `annotations/<your id>/<clip>_annotations.csv`; there is no save button.

Move along the clip with <kbd data-key="step_fwd">Right</kbd> and
<kbd data-key="step_back">Left</kbd>, and page the strip with
<kbd data-key="jump_fwd">F</kbd> and <kbd data-key="jump_back">B</kbd>.
Two point marks closer than `marking.duplicate_warn_ms` are flagged as one event marked twice.

## Signing off a clip

Sign off a clip when you have marked everything in it, even if it holds no song: an empty file
looks the same whether the clip was opened or not, and the sign-off is what says you finished it.

1. For each class, tick <samp>I have checked the whole clip for …</samp>.
2. Press <samp>Sign off this clip</samp>.

If the strip has not shown the whole clip yet, the tool says how much it has not shown and
where. <samp>Show the first part not yet shown</samp> takes you there; <samp>Sign off anyway</samp>
signs off as it is. Marks at the start or end of a clip are the easiest to miss.

Each sign-off is a row in `annotations/reviewed.csv` with the convention version it was made
under. If your project has a written convention, the sign-off records its version line and the
file's hash. You can also sign off from the command line:

```bash
drosomark sign-off --dir my_practice --annotator trainee --convention-version practice-1 practice-01
```

To change a signed-off clip, tick <samp>allow changes to this signed-off clip</samp>. Changes
after a sign-off are logged with their time.

## Where you stand, and sending your work back

```bash
drosomark progress --dir <folder> --annotator <id>
drosomark pack --dir <folder> --annotator <id>
```

`progress` shows how many of your clips are signed off and the next one in the queue. `pack`, or
the <samp>Package my work</samp> button, writes one zip with your folder and your own sign-offs;
send that file back.

## Every key

Each button also shows its key. Keys pause while a box or tick has focus; click a chart to
resume. The same table is in the app, under <samp>Keys and help</samp>.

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
| <kbd>X</kbd> | cancel a started interval |
| <kbd>Up</kbd> | wider view (Move view only) |
| <kbd>Down</kbd> | narrower view (Move view only) |
| <kbd>PageUp</kbd> | previous clip |
| <kbd>PageDown</kbd> | next clip |
| <kbd>End</kbd> | next clip not signed off |
<!-- generated:mark-keys end -->
