# The spot-check: method

This page describes how the review app bounds the error in a set of reviewed clips, in enough
detail for a methods section. The code is in `drosomark/protocol/review/audit.py` and
`drosomark/stats/bounds.py`.

## What is bounded

A reviewer decides each candidate clip: accept the marks on screen, reject the clip as holding no
song, or leave it out as uncertain. Accepting a detector's proposals takes one click, so some
accepted clips will be wrong. The spot-check judges, for each group in each stratum (below) and
each round, **the share of the group's clips in the stratum that would teach something wrong**,
counted over the clips in the round's order, which are the clips a training gate releases (a round
opened to cover late clips also keeps training the clips the clean round before it covered): on an
accepted clip,
any verdict but Good (marks not song, marks off their events, or a class present and not marked); on
a rejected clip, a class present and not marked. It counts clips, not events: a clip with one missed
event counts as one wrong clip.

The group is the value of `audit.group_column` (for example a genotype), or one group for all
clips. Each group is judged on its own, and a stratum passes only when every group in it is
clean, so that verdict needs no correction for the number of groups. Calling one group clean on
its own is one of as many tests as there are groups. Strata are judged apart in the same way, each
with its own false-clean budget, so S strata may spend up to S · (1 − conf) between them.

## Strata

The checks run separately in strata: every accepted clip; accepted clips that record each class
as absent; accepted clips of each value of `audit.bucket_column`; every rejected clip; and, with
`training.hold_rejects` and `training.hold_reject_buckets`, the rejected clips of each listed
bucket. A stratum asks one question of one set of decisions, so a rare kind of clip is checked
on its own rather than lost in the whole.

## The sample

A group's clips are shown only once every clip of the group is decided (an uncertain clip counts
as decided, though it is in no stratum). The group's order in the stratum is then fixed, a seeded
uniform random shuffle, before any of its clips is shown and whether or not the round has already
failed for another group, so the first clips checked are a simple random sample of the group's
clips in the stratum, and a clip decided again after it is shown counts as wrong. Only an
unbroken run of checked clips from the start of the order counts, so checking out of order
cannot choose the sample. A clip that enters the stratum after its group's order is fixed is not
covered by that round.

Each group's order seed is drawn from the operating system's random source when that group's
order is fixed, and kept with the order in `review/spot_order.csv` (`group_seed`). Nobody can
know a group's order before that group closes, and anyone can repeat it afterwards. The round's
own seed, in `review/spot_rounds.csv` (`seed_source` says it was drawn), seeds only the cluster
bootstrap. With `audit.draw_seed` off, every group of a round is ordered by a seed derived from
`audit.seed` instead, which is known in advance. `audit.seed` also sets the short keys shown on screen.

## The checkpoints

A group is judged only at fixed checkpoints. With `audit.max_slips` = 2 there are three:
the group is clean with no wrong clip among its first n₀ checked clips, or with at most one
among its first n₁, or with at most two among its first n₂. Past the last it is not clean.

The guarantee is about the design, not a model of how clips go wrong: if at least the tolerance
of the clips in a group's fixed order are wrong, the random shuffle leads the checkpoint rule to
call the group clean with probability at most α, the share of the error its round may spend
(below). The checkpoints are placed so that, when each clip is wrong with a probability equal to
the tolerance, the rule calls the group clean with probability at most α; that binomial chance
bounds the shuffle's chance for a group of any size, and a census (below) is exact. That probability is computed exactly, by binomial recursion over
the checkpoints (`false_clean_probability`), and α is spent evenly across them: by checkpoint k the
rule may have used (k + 1)/(max_slips + 1) of it. A higher true error rate is called clean less
often, so α bounds every rate at or above the tolerance. Each checkpoint is also at least the sample
size at which the exact one-sided Clopper-Pearson upper bound [1] at level 1 − α, with k wrong
clips, falls below the tolerance, and the first is at least `audit.min_audited`.

Klie et al. [2] computed exact binomial confidence intervals for the annotation error rates that
published datasets report, found almost all of them very wide because the inspected samples were
small, and recommend giving an interval with every error rate. The checkpoints apply exact
binomial reasoning to a decision rule fixed before checking starts.

The rule is also likely to pass a group that is well below the tolerance. Round 1, at the
default settings, calls a group clean with these chances when each clip is wrong with the given
probability:

<!-- generated:pass-chance start -->
| share of wrong clips | chance round 1 calls the group clean |
|---|---|
| 0.5% | 93.2% |
| 1.0% | 71.4% |
| 2.0% | 28.1% |
| 3.0% | 8.3% |
| 4.0% | 2.1% |
| 5.0% | 0.5% |
<!-- generated:pass-chance end -->

These chances hold for a group at least as large as the last checkpoint (193 clips in round 1 at
the defaults; the checkpoint table is below). A smaller group cannot reach its later checkpoints,
so it passes at a checkpoint less often and more often needs every clip checked, as a census.
For a group of a fixed size, with a fixed number of its clips wrong, the chance that round 1
calls it clean at a checkpoint, before any census, is (`stats.bounds.finite_clean_probability`):

<!-- generated:finite-pass start -->
| clips in the group | 1 wrong | 2 wrong | 3 wrong |
|---|---|---|---|
| 130 | 3.8% | 0.1% | 0.0% |
| 160 | 21.9% | 4.7% | 1.0% |
| 193 | 100.0% | 100.0% | 9.2% |
| 300 | 100.0% | 100.0% | 76.0% |
<!-- generated:finite-pass end -->

A group not clean at a checkpoint can still be checked in full; the census then calls it clean
when its share of wrong clips is below the tolerance.

The per-group and pooled upper bounds that `drosomark audit-report` prints are one-sided
Clopper-Pearson bounds at the round's level, 1 − α_r (99.5% in round 1 at the defaults), the
level the checkpoints use, over the clips the result rests on. They are read where checking
stopped, which depends on the data, so they describe the sample and are not exact intervals; the
guarantee is the checkpoint rule's false-clean chance above. The pooled line, "All groups
together, sample only", gives a one-sided Clopper-Pearson figure over the pooled sample: it is
read over the clips each group's result rests on, not weighted by group size, so it describes
those clips and is not a bound on the stratum.

## Rounds

A stratum whose round has a group that is not clean is checked again in a new round, once every clip
in the failed round's order has been decided again or reopened. A new round checks every group of
the stratum again, the clean ones too, in a new seeded order. Round r may spend α_r = (1 − conf) ·
2⁻ʳ, so while `audit.conf` is unchanged all rounds together spend at most 1 − conf, however many
there are, and its checkpoints sit further out. The report adds up what the stratum's stored
rounds may spend, each at its own settings, and warns when the total is more than the current
1 − conf allows, which happens when the settings changed between rounds. A slip found in a round stays counted in that round
after the clip is decided again; the next round judges the new decisions. A new round is also
offered when every group in the order is clean but clips entered the stratum after their group's
order was fixed, since only a new round covers them.

Each round is judged by its own settings: the round's whole audit settings (the `audit` section,
with `audit.group_column`, `audit.cluster_column`, `audit.bucket_column` and
`audit.blind_columns`), the checkpoints they give, and the `training` section are stored in
`review/spot_rounds.csv` when round 1's order is first fixed and when a later round starts. The
report, the training gates and the app read a round's result, its groups, its strata and its
clusters only from its stored settings, so a config changed after checking started cannot turn a
result around; it applies from the next round. The report says when the config differs from the
current round's settings. The training gates themselves follow the current `training` settings,
and the report says when they differ from the round's.

<!-- generated:checkpoints start -->
With the default settings: `audit.conf` 0.99, `audit.tolerance` 0.05, `audit.max_slips` 2, `audit.min_audited` 90.

| round | may spend | none wrong among the first | at most 1 wrong among the first | at most 2 wrong among the first | exact false-clean chance |
|---|---|---|---|---|---|
| 1 | 0.5000% | 125 | 162 | 193 | 0.4982% |
| 2 | 0.2500% | 139 | 177 | 210 | 0.2500% |
| 3 | 0.1250% | 152 | 193 | 227 | 0.1243% |
| 4 | 0.0625% | 166 | 207 | 244 | 0.0623% |
<!-- generated:checkpoints end -->

## The census

Once a group's pile is closed and every clip in its order is checked, each by a verdict and none
skipped, the group is a census. Its exact share of wrong clips is reported with no bound, and it
is clean when that share is below the tolerance. The census settles the round for the group,
whatever a checkpoint said before, so a group that is not clean at a checkpoint stays not clean
for the round unless every clip in its order is then checked.

The census is exact for the clips in the order, the finite set the round judges and a training
gate releases; it has no sampling error for that set and makes no claim about clips not yet
recorded. So it never calls clean a set whose share is at or above the tolerance, and the result
does not depend on group size: a group of 180 clips and a group of 200, each with 3 wrong and
every clip checked, are both clean censuses. A clip that entered the stratum after the group's
order was fixed is not in the census, and the report says so ("all 200 in the order checked; 1
decided later are not covered"). A group whose order is fully checked but which is not a census,
because a clip was skipped or decided again, is not clean.

## Clustering

Clips from one recording, or one rig and day, share faults, so they are not independent. With
`audit.cluster_column` set, a checkpoint passes only when a cluster bootstrap agrees as well:
whole clusters are resampled with replacement (`audit.n_boot` times), and the bootstrap
quantile of the wrong share at the round's level, 1 − α_r, must be below the tolerance. Wrong
clips gathered in a few clusters then block a clean result at a checkpoint. A census is
decided by its exact share alone; the bootstrap is reported but does not decide it. The
bootstrap is approximate and
undercovers with fewer than about ten clusters; the tool warns when there are fewer.

## What counts as wrong

- a verdict that finds the clip wrong; it stays counted after the clip is decided again;
- a skip, recorded when a clip could not be shown;
- a clip decided again after it entered the round's order.

## Closed piles and held clips

A group's pile is closed when every one of its candidates has a decision; only then is its order
fixed. A group with decided clips in the stratum and an open pile is listed in the report with
its count of undecided clips, and the stratum cannot pass while it waits. With no training gate
on the stratum, its decided clips train without being checked; the report says so.

A clip whose verdict finds it wrong is left out of training until it is decided again, and then
held while its marks are unchanged, until a later round of the same stratum finds it good with a
verdict that counts: one in the run checked from the start of the order. A skip leaves the clip
training as decided.

With a training gate (`training.hold_strata`, `training.hold_rejects`), a stratum's clips are
held until the stratum's current round is clean, and a clip that round's order does not cover
stays held until a round covers it, including the decided clips of a group whose pile is open.
A round started after a failure holds every clip of the stratum until it is clean. A round
started to cover late clips holds only the clips the clean round before it did not cover; if it
is not clean, it holds the whole stratum again. `drosomark audit-report` prints each stratum's
result and how many clips each gate holds.

## Limits

- The reviewer checks their own decisions. The bound covers slips: a misplaced mark, a missed
  bout, a wrong button. It does not cover a systematic misreading, such as a kind of sound the
  reviewer always takes for song; a second person, or a hand-marked test set, is needed for that.
- The bound is on clips, not events.
- The bound covers the clips in a round's order, not clips decided later.
- The cluster bootstrap is approximate.
- The reviewer can undo their own latest verdict only when it is a Good and its group has no
  result yet in the round; a verdict that counts as wrong cannot be undone. A verdict made on a
  version of the clip file that has since changed is ignored.

## References

1. Clopper, C. J. and Pearson, E. S. (1934). The use of confidence or fiducial limits
   illustrated in the case of the binomial. *Biometrika* 26(4), 404–413.
   https://doi.org/10.1093/biomet/26.4.404
2. Klie, J.-C., Eckart de Castilho, R. and Gurevych, I. (2024). Analyzing dataset annotation
   quality management in the wild. *Computational Linguistics* 50(3), 817–866.
   https://doi.org/10.1162/coli_a_00516
