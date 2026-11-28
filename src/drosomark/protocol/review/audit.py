"""The spot-check: which decided clips are checked again, in what order, and the result.

Accepting a clip with the detector's marks is one click, so the accepted set has an error rate. The
spot-check measures it: the share of a group's clips in a stratum that would teach something wrong.
Each stratum is a set of decided clips. Its checks run in rounds, and in each round each group has
its own seeded random order. A group's order is fixed, and its clips shown, only once every clip of
the group is decided (Uncertain counts as decided), so the first clips checked are a random sample
of the group's clips in the stratum. A clip that enters the stratum after its group's order is fixed
is not covered by the round; a new round covers it. A verdict counts only in the stratum and round
it was recorded in, on the decision it judged.

Each round is judged by its own `Rule` and grouped by its own stored settings (`round_settings`).
Both are stored when the round's order is first fixed (round 1) or when the round starts (later
rounds), and are never read from the current config. Each group is judged at fixed checkpoints
(`stats.bounds.checkpoints`): with at most k wrong among the first n_k clips of its order it is
clean at checkpoint k, otherwise it goes on to the next, and past the last it is not clean. Only an
unbroken run of checked clips from the start of the order counts, so checking out of order cannot
pick the sample. With a cluster column, a checkpoint passes only when the cluster bootstrap is below
the tolerance too. That gate can only block, and lies outside the guarantee. Round r places its
checkpoints for a false-clean chance of alpha_r = (1 - conf) / 2**r, so while conf is unchanged all
rounds together stay within 1 - conf (`stats.bounds.round_alpha`). The report adds up what the
stratum's stored rounds spent.

The guarantee is about the design: if at least the tolerance of the clips in a group's fixed order
are wrong, the seeded shuffle leads the rule to call the group clean with probability at most
alpha_r. The binomial chance bounds that for every number of clips, and a census is exact. Each
stratum is judged on its own, so S strata may spend up to S * (1 - conf) between them.

Each group's order seed is drawn from the operating system's entropy at the moment that group's
order is fixed, once every clip of the group is decided. It is stored with the group's rows of the
order, so no group's order can be known before its decisions are made, and every order can be
reproduced after (`group_seeds`, `order_by_group`). With `audit.draw_seed` off, every group of a
round takes the round's seed from `audit.seed`, which is known in advance, and the report says so.

Counted as wrong: a verdict that found the clip wrong (a slip, which stays counted after the clip is
decided again), a skip, and a clip decided again after it entered the round's order. A group is a
census when every clip of the group is decided and every clip in its order was judged in this round,
none skipped. Its exact share of the clips in the order is shown with no bound, and it is clean when
that share is below the tolerance. A census settles the round for the group, whatever a checkpoint
said before. A group whose order is fully checked but is not a census is not clean.

Limits: the reviewer checks their own decisions, so the bound covers slips, not a systematic
misreading. It counts clips, not events: a clip with one missed event counts the same as a clip with
no song at all.
"""
from __future__ import annotations

import hashlib
import json
import secrets
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from drosomark.config import Config
from drosomark.protocol.review.candidates import Candidates, seeded_order, seeded_rank
from drosomark.protocol.review.vocabulary import (
    ACCEPT,
    REJECT,
    SKIP,
    Decision,
    contaminates,
)
from drosomark.schema import LabelSchema
from drosomark.stats.bootstrap import cluster_bootstrap_quantile
from drosomark.stats.bounds import (
    checkpoints,
    clopper_pearson_upper,
    false_clean_probability,
    round_alpha,
)

ACCEPTED, REJECTED = "accepted", "rejected"
BUCKET_PREFIX, REJECTED_BUCKET_PREFIX = "bucket:", "rejected:bucket:"


@dataclass(frozen=True)
class Stratum:
    """One spot-check view. `kind` is the decision it holds (`accept` or `reject`), and `absent`
    and `bucket` narrow it. `first_look` asks what is heard before the marks are shown."""

    key: str
    label: str
    kind: str
    absent: str | None = None
    bucket: str | None = None

    @property
    def first_look(self) -> bool:
        """Asked only where the clips carry different decisions, so a first look can disagree
        with what was accepted."""
        return self.kind == ACCEPT and self.absent is None

    def holds(self, decision: Decision, bucket: str | None, schema: LabelSchema) -> bool:
        if decision.kind != self.kind:
            return False
        if self.absent is not None and self.absent not in decision.absent(schema):
            return False
        return self.bucket is None or bucket == self.bucket


def strata(schema: LabelSchema, buckets: list[str],
           bucket_names: Mapping[str, str] | None = None,
           reject_buckets: Iterable[str] = ()) -> list[Stratum]:
    """The strata: every accepted clip, accepted clips that claim each class absent, accepted
    clips of each bucket, every rejected clip, and the rejected clips of each bucket in
    `reject_buckets`. `bucket_names` shows a bucket by another name. A bucket stratum's key holds
    the bucket value, so a new value never changes another stratum's key."""
    names = bucket_names or {}
    out = [Stratum(ACCEPTED, "Accepted clips", ACCEPT)]
    out += [Stratum(f"absent:{c}", f"Accepted with no {c}", ACCEPT, absent=c)
            for c in schema.names]
    out += [Stratum(f"{BUCKET_PREFIX}{b}", f"Accepted, {names.get(b, b)}", ACCEPT, bucket=b)
            for b in buckets]
    out.append(Stratum(REJECTED, "Rejected clips: was song missed?", REJECT))
    out += [Stratum(f"{REJECTED_BUCKET_PREFIX}{b}",
                    f"Rejected, {names.get(b, b)}: was song missed?", REJECT, bucket=b)
            for b in reject_buckets]
    return out


def stratum_pool(stratum: Stratum, decisions: Mapping[str, Decision], cands: Candidates,
                 schema: LabelSchema) -> list[str]:
    """The decided clips in a stratum, in candidate order."""
    return [k for k in cands.keys if k in decisions
            and stratum.holds(decisions[k], cands.bucket_of(k), schema)]


def round_seed(seed: int, round_no: int) -> int:
    """The seed of a round's order: `audit.seed` itself for round 1, a value derived from it and
    the round number after that."""
    if round_no == 1:
        return int(seed)
    h = hashlib.blake2b(f"{seed}:round:{round_no}".encode(), digest_size=8)
    return int.from_bytes(h.digest(), "big")


RULE_FIELDS = ("conf", "tolerance", "max_slips", "min_audited", "seed", "n_boot", "checkpoints")
# How a stored seed was chosen: drawn from OS entropy, or taken from `audit.seed`.
DRAWN, CONFIGURED = "drawn", "audit.seed"
# Bits of a drawn seed: it stays a non-negative 64-bit integer.
SEED_BITS = 63


@dataclass(frozen=True)
class Rule:
    """The settings one spot-check round is judged by: the `audit` settings when the round's rule
    was stored, and the checkpoints they gave. `seed_drawn` says the seed came from OS entropy
    rather than `audit.seed`."""

    round_no: int
    conf: float
    tolerance: float
    max_slips: int
    min_audited: int
    seed: int
    n_boot: int
    checkpoints: tuple[int, ...]
    seed_drawn: bool = field(default=False, compare=False)

    @classmethod
    def from_config(cls, cfg: Config, round_no: int = 1) -> Rule:
        a = cfg["audit"]
        return cls(round_no=int(round_no), conf=float(a["conf"]), tolerance=float(a["tolerance"]),
                   max_slips=int(a["max_slips"]), min_audited=int(a["min_audited"]),
                   seed=int(a["seed"]), n_boot=int(a["n_boot"]),
                   checkpoints=tuple(audit_checkpoints(cfg, round_no)))

    @classmethod
    def from_row(cls, row: Mapping[str, object], round_no: int) -> Rule:
        """A rule read back from its stored row. Refused: a value that is not a number, and
        checkpoints other than those the stored conf, tolerance, max_slips and min_audited give
        for this round."""
        unreadable = (f"the stored settings of spot-check round {round_no} cannot be read; the "
                      "spot-check files are written only by drosomark review. Do not edit them "
                      "by hand.")
        try:
            out = cls(round_no=int(round_no), conf=float(row["conf"]),
                      tolerance=float(row["tolerance"]), max_slips=int(row["max_slips"]),
                      min_audited=int(row["min_audited"]), seed=int(row["seed"]),
                      n_boot=int(row["n_boot"]),
                      checkpoints=tuple(int(x) for x in str(row["checkpoints"]).split("|")),
                      seed_drawn=str(row.get("seed_source", "")) == DRAWN)
            want = tuple(checkpoints(out.tolerance, 1.0 - round_alpha(out.conf, out.round_no),
                                     out.max_slips, out.min_audited))
        except (KeyError, TypeError, ValueError):
            raise ValueError(unreadable) from None
        if out.checkpoints != want:
            raise ValueError(f"the stored checkpoints of spot-check round {round_no} "
                             f"({'|'.join(map(str, out.checkpoints))}) are not the ones its "
                             f"stored settings give ({'|'.join(map(str, want))}). {unreadable}")
        return out

    def as_row(self) -> dict[str, str]:
        return {"conf": f"{self.conf!r}", "tolerance": f"{self.tolerance!r}",
                "max_slips": str(self.max_slips), "min_audited": str(self.min_audited),
                "seed": str(self.seed), "n_boot": str(self.n_boot),
                "checkpoints": "|".join(str(n) for n in self.checkpoints),
                "seed_source": DRAWN if self.seed_drawn else CONFIGURED}

    @property
    def alpha(self) -> float:
        """The false-clean chance this round may spend."""
        return round_alpha(self.conf, self.round_no)

    @property
    def level(self) -> float:
        """The level of the round's bounds and bootstrap, 1 - `alpha`."""
        return 1.0 - self.alpha

    def note_if_changed(self, current: Rule) -> str | None:
        """A sentence saying this round keeps its own settings, when `current` differs. A drawn
        seed is not compared: the config has none to compare it with."""
        others = [n for n in RULE_FIELDS[2:-1] if not (n == "seed" and self.seed_drawn)]
        same = (self.round_no, self.conf, self.tolerance, self.checkpoints) == (
            current.round_no, current.conf, current.tolerance, current.checkpoints)
        if same and all(getattr(self, n) == getattr(current, n) for n in others):
            return None
        shown = [f"conf {self.conf:g}", f"tolerance {self.tolerance:g}"]
        shown += [f"{name} {getattr(self, name)}" for name in others
                  if getattr(self, name) != getattr(current, name)]
        return (f"Round {self.round_no} is judged by the settings it started with "
                f"({', '.join(shown)}), not the current ones.")


# The config sections stored whole with each round. `audit` decides how the round is ordered,
# grouped and judged; `training` decides which strata exist and which gate training.
STORED_SECTIONS = ("audit", "training")
# The stored settings that decide which clips form a group or a stratum, or how a group is
# resampled or shown. The rule's own settings have their note in `Rule.note_if_changed`.
GROUPING_SETTINGS = ("audit.group_column", "audit.cluster_column", "audit.bucket_column",
                     "audit.blind_columns")


def round_settings(cfg: Config, rule: Rule | None = None) -> dict[str, dict[str, object]]:
    """The settings stored with a round: every key of each section in `STORED_SECTIONS`, with
    the rule's own values in place of the config's when `rule` is given."""
    out = {sec: json.loads(json.dumps(dict(cfg[sec]))) for sec in STORED_SECTIONS}
    if rule is not None:
        out["audit"].update({name: getattr(rule, name) for name in RULE_FIELDS[:-1]})
    return out


def dump_settings(settings: Mapping[str, Mapping[str, object]]) -> str:
    return json.dumps(settings, sort_keys=True, separators=(",", ":"))


def load_settings(text: str, where: str) -> dict[str, dict[str, object]] | None:
    """A round's stored settings, or None when it has none. Refused: settings that cannot be
    read or lack a section."""
    if not str(text).strip():
        return None
    try:
        out = json.loads(text)
        ok = isinstance(out, dict) and all(isinstance(out.get(sec), dict)
                                           for sec in STORED_SECTIONS)
    except ValueError:
        ok = False
    if not ok:
        raise ValueError(f"the stored settings of {where} cannot be read; the spot-check files "
                         "are written only by drosomark review. Do not edit them by hand.")
    return out


def _setting(settings: Mapping[str, Mapping[str, object]], name: str) -> object:
    sec, key = name.split(".", 1)
    return settings.get(sec, {}).get(key)


def settings_notes(stored: Mapping[str, Mapping[str, object]],
                   current: Mapping[str, Mapping[str, object]], round_no: int) -> list[str]:
    """Sentences saying what differs between a round's stored settings and the current ones,
    beyond the rule (see `Rule.note_if_changed`)."""
    out = []
    grouping = [f"{n} {json.dumps(_setting(stored, n))} (now {json.dumps(_setting(current, n))})"
                for n in GROUPING_SETTINGS if _setting(stored, n) != _setting(current, n)]
    if grouping:
        out.append(f"Round {round_no} keeps the grouping it started with: "
                   f"{', '.join(grouping)}. It is judged by the round's whole audit settings, not "
                   "the current ones.")
    training = [f"training.{k} {json.dumps(v)} (now {json.dumps(current['training'].get(k))})"
                for k, v in sorted(stored["training"].items())
                if current["training"].get(k) != v]
    if training:
        out.append(f"The training gates differ from those stored with round {round_no}: "
                   f"{', '.join(training)}. The gates follow the current settings.")
    return out


def seed_note(rule: Rule) -> str | None:
    """A warning when a round's order follows `audit.seed`, which was known before any decision."""
    if rule.seed_drawn:
        return None
    return (f"Round {rule.round_no}'s order follows audit.seed ({rule.seed}), which was set "
            "before the decisions were made, so anyone who knew it could tell which clips would "
            "be checked first. With audit.draw_seed on, each group draws its own seed when its "
            "order is fixed.")


def new_rule(cfg: Config, round_no: int) -> Rule:
    """The rule a round is stored with when it starts: the config's, with its seed drawn from OS
    entropy unless `audit.draw_seed` is off. A drawn round seed seeds the cluster bootstrap only;
    each group's order has its own seed (`group_seeds`)."""
    rule = Rule.from_config(cfg, round_no)
    if cfg["audit"]["draw_seed"]:
        rule = replace(rule, seed=secrets.randbits(SEED_BITS), seed_drawn=True)
    return rule


def _rule(cfg: Config, round_no: int, rule: Rule | None) -> Rule:
    return rule if rule is not None else Rule.from_config(cfg, round_no)


def audit_order(pool: Iterable[str], cfg: Config, round_no: int = 1, *,
                rule: Rule | None = None) -> list[str]:
    """A seeded uniform random order of `pool` under the round's seed (the rule's, when given),
    the order every group takes with `audit.draw_seed` off, so within each group any start of it
    is a random sample of the group's clips in `pool`."""
    seed = rule.seed if rule is not None else int(cfg["audit"]["seed"])
    return seeded_order(pool, round_seed(seed, rule.round_no if rule is not None else round_no))


def round_order(fixed: Sequence[str], pool: Iterable[str], cfg: Config,
                round_no: int = 1, *, rule: Rule | None = None) -> list[str]:
    """The clips already fixed, in place, then the rest of `pool` in `audit_order`: a round's
    order when every group takes the round's seed."""
    have = set(fixed)
    return list(fixed) + audit_order([k for k in pool if k not in have], cfg, round_no, rule=rule)


def group_seeds(rule: Rule, groups: Iterable[str]) -> dict[str, int]:
    """The order seed of each group whose order is being fixed now. With a drawn rule, a fresh
    draw from OS entropy per group, so a group's order cannot be computed before it is fixed;
    otherwise the round's seed from `audit.seed` for every group (see `seed_note`)."""
    if rule.seed_drawn:
        return {g: secrets.randbits(SEED_BITS) for g in groups}
    return dict.fromkeys(groups, round_seed(rule.seed, rule.round_no))


def order_by_group(pool: Iterable[str], group_of: Callable[[str], str],
                   seeds: Mapping[str, int]) -> list[str]:
    """`pool` in seeded order, each clip ranked by its own group's seed, so each group's part is
    `seeded_order` of the group's clips under that seed. With one seed for every group it is
    `seeded_order(pool, seed)`."""
    return sorted(pool, key=lambda k: (seeded_rank(k, seeds[group_of(k)]), k))


def group_runs(order: Sequence[str], checked: set[str],
               group_of: Callable[[str], str]) -> frozenset[str]:
    """The clips in each group's run: the clips of the group's part of `order` checked from its
    start with none unchecked between."""
    out: set[str] = set()
    broken: set[str] = set()
    for k in order:
        g = group_of(k)
        if g in broken:
            continue
        if k in checked:
            out.add(k)
        else:
            broken.add(g)
    return frozenset(out)


def closed_groups(decisions: Mapping[str, Decision], cands: Candidates) -> set[str]:
    """The groups whose every candidate has a live decision (Uncertain included)."""
    out: dict[str, bool] = {}
    for k in cands.keys:
        g = cands.group_of(k)
        out[g] = out.get(g, True) and k in decisions
    return {g for g, done in out.items() if done}


@dataclass(frozen=True)
class Coverage:
    """What a round's order leaves out of a stratum.

    - `waiting`: decided clips of groups whose pile is still open, so their order is not fixed yet.
    - `undecided`: the candidates still to decide in those groups.
    - `uncovered`: the clips that entered the stratum after their group's order was fixed.
    """

    waiting: int = 0
    undecided: int = 0
    uncovered: int = 0


SHORT, OPEN, CLEAN, NOT_CLEAN = "short", "open", "clean", "not clean"


@dataclass(frozen=True)
class Pooled:
    n_audited: int
    n_flagged: int
    upper: float
    boot: float | None


@dataclass(frozen=True)
class GroupAudit:
    """One group's spot-check in one stratum.

    - `run`: the clips checked from the start of the group's order with none unchecked between.
    - `counted`: how many of them the result rests on (the checkpoint that decided it, else the
      whole run); `flagged`: how many of those are wrong.
    - `state`: `short` (before the first checkpoint), `open` (between checkpoints), `clean` or
      `not clean`.
    - `checkpoint`: the index of the checkpoint that decided the group, or of the next one.
    - `need`: the run the next checkpoint needs, or every clip once the group's pile is closed and
      it has fewer.
    - `incomplete`: the group's order is fully checked but it is not a census, since a clip in it
      was skipped or decided again without a verdict.
    - `n_uncovered`: the group's clips that entered the stratum after its order was fixed, which no
      result here covers.
    """

    n_pool: int
    n_skipped: int
    n_checked: int
    run: int
    counted: int
    flagged: int
    upper: float
    boot: float | None
    state: str
    checkpoint: int | None
    need: int
    census: bool = False
    boot_blocked: bool = False
    n_redecided: int = 0
    incomplete: bool = False
    n_uncovered: int = 0

    @property
    def missing(self) -> int:
        """Unchecked clips before the run reaches `need`."""
        return max(0, self.need - self.run)


@dataclass
class StratumReport:
    """A stratum's result in one round: the per-group audits and the pooled count over what they
    rest on.

    - `counted`: each clip a result rests on, mapped to whether it counts as wrong.
    - `history`: each earlier round, mapped to how many clips its verdicts found wrong.
    - `coverage`: what the round's order leaves out.
    - `open_groups`: the groups with decided clips here whose pile is not closed, each with its
      count of undecided clips.
    - `in_run`: the clips in a group's run.
    - `false_clean`: this round's exact false-clean chance at the tolerance; `alpha`: what the round
      may spend.
    - `gated`: a training gate holds this stratum.
    - `spent`: per round of the stratum so far, its number, what it may spend and its tolerance, as
      stored; `budget`: 1 - conf under the current settings.
    """

    stratum: Stratum
    n_pool: int
    n_skipped: int
    n_checked: int
    n_out_of_order: int
    pooled: Pooled
    groups: dict[str, GroupAudit]
    rungs: list[int]
    false_clean: float
    conf: float
    tolerance: float
    clustered: bool
    notes: list[str] = field(default_factory=list)
    group_notes: list[str] = field(default_factory=list)
    round_no: int = 1
    n_redecided: int = 0
    counted: dict[str, bool] = field(default_factory=dict)
    history: dict[int, int] = field(default_factory=dict)
    coverage: Coverage = field(default_factory=Coverage)
    alpha: float = 0.0
    open_groups: dict[str, int] = field(default_factory=dict)
    in_run: frozenset[str] = frozenset()
    gated: bool = False
    spent: list[tuple[int, float, float]] = field(default_factory=list)
    budget: float | None = None

    @property
    def level(self) -> float:
        """The level of the round's bounds, 1 - `alpha`."""
        return 1.0 - self.alpha

    @property
    def closed(self) -> bool:
        """Every group is past its first checkpoint, or fully checked."""
        return bool(self.groups) and all(g.state != SHORT for g in self.groups.values())

    @property
    def decided(self) -> bool:
        """Every group in the order is clean or not clean."""
        return bool(self.groups) and all(g.state in (CLEAN, NOT_CLEAN)
                                         for g in self.groups.values())

    @property
    def clean_so_far(self) -> bool:
        """Every group in the order is clean; groups whose pile is open may still wait."""
        return bool(self.groups) and all(g.state == CLEAN for g in self.groups.values())

    @property
    def passed(self) -> bool:
        """Every group is clean, and no group with decided clips here waits for its pile to
        close."""
        return self.clean_so_far and not self.open_groups

    @property
    def failed(self) -> bool:
        """A group is not clean, so the stratum cannot pass in this round."""
        return any(g.state == NOT_CLEAN for g in self.groups.values())

    @property
    def short(self) -> dict[str, int]:
        """Groups before their first checkpoint, and how many unchecked clips stand in the way."""
        return {g: a.missing for g, a in self.groups.items() if a.state == SHORT}

    @property
    def bootstrap_disagrees(self) -> bool:
        """A checkpoint passed on the exact count but not on the cluster bootstrap, and the group
        is not clean: the wrong clips gather in a few clusters."""
        return any(a.boot_blocked and a.state != CLEAN for a in self.groups.values())


def boot_passes(boot: float | None, tol: float) -> bool:
    """Whether a cluster bootstrap quantile lets a checkpoint pass: none (nothing flagged, or no
    cluster column), or strictly below the tolerance."""
    return boot is None or boot < tol


def _boot(flags: np.ndarray, clusters: np.ndarray, rule: Rule, notes: list[str]) -> float | None:
    """The cluster bootstrap quantile at the rule's level, or None when nothing is flagged: with
    no flagged clip every resample is 0, which says nothing about precision."""
    if not flags.any():
        return None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        q = cluster_bootstrap_quantile(flags, clusters, rule.n_boot, rule.seed, rule.level)
    for w in caught:
        note = str(w.message)
        if note not in notes:
            notes.append(note)
    return q


def judge_group(seq: list[str], checked: set[str], flagged: Mapping[str, bool], rungs: list[int],
                level: float, tol: float, boot: Callable[[list[str]], float | None],
                n_skipped: int = 0, *, pile_closed: bool = False,
                judged: set[str] | None = None, n_redecided: int = 0,
                n_uncovered: int = 0) -> GroupAudit:
    """Apply the checkpoint rule to one group's order `seq`.

    `level` is the level of the bounds, and `boot(keys)` the cluster bootstrap quantile over those
    clips, or None. `pile_closed` says every clip of the group is decided. `judged` holds the clips
    a verdict judged, leaving out skips and clips decided again without a verdict (default:
    `checked`). With both, a fully checked order is a census, which settles the group whatever a
    checkpoint said.
    """
    run = 0
    while run < len(seq) and seq[run] in checked:
        run += 1
    flags = [bool(flagged.get(k, False)) for k in seq[:run]]
    n_checked = sum(k in checked for k in seq)
    judged = checked if judged is None else judged
    blocked = False

    def audit(state: str, counted: int, cp: int | None, need: int, census: bool = False,
              b: float | None = None, incomplete: bool = False) -> GroupAudit:
        f = sum(flags[:counted])
        return GroupAudit(n_pool=len(seq), n_skipped=n_skipped, n_checked=n_checked, run=run,
                          counted=counted, flagged=f,
                          upper=clopper_pearson_upper(f, counted, level), boot=b, state=state,
                          checkpoint=cp, need=need, census=census, boot_blocked=blocked,
                          n_redecided=n_redecided, incomplete=incomplete,
                          n_uncovered=n_uncovered)

    full = pile_closed and run > 0 and run == len(seq)
    if full and all(k in judged for k in seq):
        rate_ok = sum(flags) / run < tol
        return audit(CLEAN if rate_ok else NOT_CLEAN, run, None, run, census=True, b=boot(seq))
    for k, n in enumerate(rungs):
        if n > run:
            break
        if sum(flags[:n]) <= k:
            b = boot(seq[:n])
            if boot_passes(b, tol):
                return audit(CLEAN, n, k, n, b=b)
            blocked = True
    else:
        return audit(NOT_CLEAN, rungs[-1], len(rungs) - 1, rungs[-1], b=boot(seq[:rungs[-1]]))
    nxt = next(k for k, n in enumerate(rungs) if n > run)
    if pile_closed and run == len(seq):
        return audit(NOT_CLEAN, run, None, run, b=boot(seq) if run else None, incomplete=True)
    need = min(rungs[nxt], len(seq)) if pile_closed else rungs[nxt]
    return audit(SHORT if nxt == 0 else OPEN, run, nxt, need,
                 b=boot(seq[:run]) if run else None)


def stratum_report(cfg: Config, stratum: Stratum, order: list[str], verdicts: Mapping[str, str],
                   decisions: Mapping[str, Decision], cands: Candidates,
                   slips: Iterable[str] = (), *, skips: Iterable[str] = (),
                   redecided: Iterable[str] = (), round_no: int = 1,
                   history: Mapping[int, int] | None = None,
                   coverage: Coverage | None = None, rule: Rule | None = None,
                   uncovered: Iterable[str] = (), open_groups: Mapping[str, int] | None = None,
                   gated: bool = False) -> StratumReport:
    """The checkpoint rule per group, and a pooled count, over one round of a stratum.

    `order` is the round's order. The clip sets are:

    - `verdicts`: the live verdicts recorded from this stratum in this round on each clip's live
      decision;
    - `slips`: the clips such a verdict found wrong on any decision;
    - `skips`: the clips skipped in this round;
    - `redecided`: the clips decided again after they entered the round's order.

    A clip is checked when any of these holds one, and it counts as wrong unless its only record is
    a live verdict that finds it right. The round is judged by `rule`, its stored settings (default:
    the settings in `cfg`). The bounds and the cluster bootstrap use the round's own level,
    1 - `round_alpha`. `uncovered` are the clips that entered the stratum after their group's order
    was fixed. `open_groups` and `gated` are passed through to the report.
    """
    rule = _rule(cfg, round_no, rule)
    round_no, tol, level = rule.round_no, rule.tolerance, rule.level
    rungs = list(rule.checkpoints)
    slips, redecided, skips = set(slips), set(redecided), set(skips)
    skipped = {k for k in order if k in skips or verdicts.get(k) == SKIP}
    checked = {k for k in order
               if k in verdicts or k in slips or k in skipped or k in redecided}
    flagged = {k: (k in slips or k in skipped or k in redecided
                   or contaminates(verdicts[k], decisions[k]))
               for k in checked}
    judged = {k for k in checked if k in slips
              or (k in verdicts and verdicts[k] != SKIP and k not in skipped
                  and k not in redecided)}
    with_clusters = cands.cluster_column is not None
    group_notes: list[str] = []

    def boot(keys: list[str]) -> float | None:
        if not with_clusters or not keys:
            return None
        return _boot(np.array([flagged.get(k, False) for k in keys]),
                     np.array([cands.cluster_of(k) for k in keys]), rule, group_notes)

    names = sorted({cands.group_of(k) for k in order})
    seqs = {g: [k for k in order if cands.group_of(k) == g] for g in names}
    done = closed_groups(decisions, cands)
    late: dict[str, int] = {}
    for k in uncovered:
        late[cands.group_of(k)] = late.get(cands.group_of(k), 0) + 1
    groups = {g: judge_group(seq, checked, flagged, rungs, level, tol, boot,
                             sum(k in skipped for k in seq), pile_closed=g in done,
                             judged=judged, n_redecided=sum(k in redecided for k in seq),
                             n_uncovered=late.get(g, 0))
              for g, seq in seqs.items()}
    counted = {k: flagged[k] for g, seq in seqs.items() for k in seq[:groups[g].counted]}
    n, c = len(counted), sum(counted.values())
    notes: list[str] = []
    pooled = Pooled(n, c, clopper_pearson_upper(c, n, level),
                    _boot(np.array(list(counted.values())),
                          np.array([cands.cluster_of(k) for k in counted]), rule, notes)
                    if with_clusters and counted else None)
    out_of_order = sum(ga.n_checked - ga.run for ga in groups.values())
    in_run = frozenset(k for g, seq in seqs.items() for k in seq[:groups[g].run])
    return StratumReport(stratum=stratum, n_pool=len(order), n_skipped=len(skipped),
                         n_checked=len(checked), n_out_of_order=out_of_order, pooled=pooled,
                         groups=groups, rungs=rungs,
                         false_clean=false_clean_probability(rungs, tol), conf=rule.conf,
                         tolerance=tol, clustered=with_clusters, notes=notes,
                         group_notes=group_notes, round_no=round_no,
                         n_redecided=sum(k in redecided for k in order), counted=counted,
                         history=dict(history or {}), coverage=coverage or Coverage(),
                         alpha=rule.alpha, open_groups=dict(open_groups or {}), in_run=in_run,
                         gated=gated)


def audit_checkpoints(cfg: Config, round_no: int = 1) -> list[int]:
    """Round `round_no`'s checkpoints: `audit.max_slips + 1` of them, the first at least
    `audit.min_audited`, placed for a false-clean chance of at most `round_alpha`."""
    a = cfg["audit"]
    alpha = round_alpha(float(a["conf"]), round_no)
    return checkpoints(float(a["tolerance"]), 1.0 - alpha, int(a["max_slips"]),
                       int(a["min_audited"]))


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def _allow(k: int) -> str:
    return "none wrong" if k == 0 else f"at most {k} wrong"


def _pct3(x: float) -> str:
    return f"{x * 100:.3g}%"


def _level(x: float) -> str:
    return f"{x * 100:.4g}%"


def checkpoint_rule(rungs: list[int], tol: float, conf: float, false_clean: float,
                    round_no: int = 1) -> str:
    """The checkpoint rule of round `round_no` in one sentence."""
    parts = [f"{_allow(k)} among its first {n}" for k, n in enumerate(rungs)]
    listed = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + f", or {parts[-1]}"
    return (f"Checkpoints of round {round_no}: a group is clean with {listed} checked clips, "
            "counted from the start of its order; past the last checkpoint it is not clean. When "
            f"each clip in the order is wrong with a chance equal to the tolerance of {_pct(tol)}, "
            f"this rule calls the group clean with probability at most {_pct3(false_clean)}, "
            f"within the {_pct3(round_alpha(conf, round_no))} round {round_no} may spend. Each "
            "round may spend half of what the round before it could, so while audit.conf is "
            f"unchanged all rounds together stay within {(1 - conf) * 100:g}%.")


def spent_line(rep: StratumReport) -> str | None:
    """What the stratum's rounds so far may spend together, each at its stored settings, with a
    warning when the total is above the current 1 - conf; None when no round is listed."""
    if not rep.spent:
        return None
    total = sum(a for _, a, _ in rep.spent)
    each = ", ".join(f"round {q} {_pct3(a)} at tolerance {_pct(t)}" for q, a, t in rep.spent)
    out = f"The rounds of this stratum so far may spend {_pct3(total)} in all: {each}."
    if len({t for _, _, t in rep.spent}) > 1:
        out += (" Their tolerances differ, so the total is not a false-clean chance at any one "
                "tolerance.")
    if rep.budget is not None and total > rep.budget * (1 + 1e-12):
        out += (f" WARNING: that is more than the {_pct3(rep.budget)} the current audit.conf "
                "allows, because the settings changed between rounds.")
    return out


def estimand(clustered: bool) -> str:
    """What the bound is a bound on."""
    out = ("The bound is on the share of the group's clips in this stratum that would teach "
           "something wrong, and covers the clips in the round's order. A group's order is a "
           "random shuffle, fixed once every clip of the group is decided, by a seed drawn for "
           "that group at that moment (with audit.draw_seed on), so the first clips checked are "
           "a random sample of them. If at least the tolerance of the "
           "clips in the order are wrong, the shuffle leads the checkpoints to call the group "
           "clean with at most the chance the round may spend, however many clips it has. A "
           "clip that enters the stratum after its group's order is fixed is not covered; a new "
           "round covers it. A group whose order is checked in full is a census: the exact share "
           "for the clips in its order, with no bound, and no claim about clips not yet "
           "recorded. Each stratum is judged on its own, so several strata may together spend "
           "a multiple of 1 - conf.")
    if clustered:
        out += (" With clusters, a checkpoint also needs the cluster bootstrap below the "
                "tolerance, so wrong clips gathered in a few clusters block a clean result. The "
                "bootstrap can only block; it adds nothing to the guarantee.")
    return out


def _group_line(name: str, ga: GroupAudit, rungs: list[int], tol: float, level: float) -> str:
    skip = f"; {ga.n_skipped} skipped" if ga.n_skipped else ""
    again = f"; {ga.n_redecided} decided again" if ga.n_redecided else ""
    extra = skip + again
    boot = f"; cluster bootstrap {_pct(ga.boot)}" if ga.boot is not None else ""
    bound = f"{_level(level)} upper bound {_pct(ga.upper)}"
    if ga.census:
        rate = ga.flagged / ga.counted
        verdict = ("clean, as it is below" if ga.state == CLEAN
                   else "not clean, as it is not below")
        which = (f"all {ga.counted} in the order checked; {ga.n_uncovered} decided later are not "
                 "covered" if ga.n_uncovered else f"all {ga.counted} checked")
        return (f"{name}: {which}, {ga.flagged} wrong ({_pct(rate)}), the exact share of these "
                f"clips with no bound; {verdict} the tolerance of {_pct(tol)}.")
    if ga.incomplete:
        return (f"{name}: every clip in its order is checked, {ga.flagged} of {ga.counted} "
                f"counted as wrong{extra}. A census needs every clip judged by a verdict, so "
                "this group is not clean.")
    head = f"{name}: {ga.flagged} of {ga.counted} wrong"
    if ga.state == CLEAN:
        return (f"{head} at the checkpoint of {ga.counted}; {bound}, read at the checkpoint"
                f"{boot}{extra}; clean.")
    if ga.state == NOT_CLEAN:
        return (f"{head} at the last checkpoint ({ga.counted}); {bound}, read at the checkpoint"
                f"{boot}{extra}; not clean.")
    nxt = rungs[ga.checkpoint]
    goal = (f"the checkpoint at {nxt}" if ga.need == nxt
            else f"every clip ({ga.need}), as it has fewer than {nxt}")
    state = "short of" if ga.state == SHORT else "goes on to"
    return (f"{head} so far; {bound} so far{boot}{extra}; {state} {goal}, "
            f"{ga.missing} more to check.")


def open_group_lines(rep: StratumReport, group_name: Callable[[str], str] = str) -> list[str]:
    """One line per group with decided clips here whose pile is open, and what happens to those
    clips meanwhile."""
    out = [f"{group_name(g)}: {n} clip(s) still undecided, not audited yet."
           for g, n in sorted(rep.open_groups.items())]
    if out:
        out.append("A training gate holds the decided clips of these groups here until their "
                   "group is checked." if rep.gated else
                   "No training gate holds this stratum, so the decided clips of these groups "
                   "train without being audited.")
    return out


def report_lines(rep: StratumReport, group_name: Callable[[str], str] = str,
                 reveal_open: bool = False, explain: bool = True) -> list[str]:
    """The report as plain sentences, for the app and the command line.

    While any group is short of its first checkpoint, only the pooled result is given and no
    group's result is shown, so an early result cannot steer how the rest are checked;
    `reveal_open` shows them anyway (for the project owner). Groups whose pile is open are always
    listed. `explain` adds what the bound covers, which the app already shows in its own box.
    Once every group in the order is past its first checkpoint, the last line is the verdict.
    """
    p = rep.pooled
    out = [f"{rep.stratum.label}, round {rep.round_no}: {rep.n_pool} clip(s), "
           f"{rep.n_checked} checked, {rep.n_skipped} skipped."]
    if p.n_audited:
        line = (f"All groups together, sample only: {p.n_flagged} of {p.n_audited} counted as "
                f"wrong; one-sided {_level(rep.level)} Clopper-Pearson figure over the pooled "
                f"sample {_pct(p.upper)}, read over the clips each group's result rests on, not "
                "weighted by group size, so it describes those clips and is not a bound on the "
                "stratum")
        if p.boot is not None:
            line += f"; cluster bootstrap {_level(rep.level)} quantile {_pct(p.boot)}"
        out.append(line + ".")
    else:
        out.append("Nothing counted yet.")
    for q, n in sorted(rep.history.items()):
        out.append(f"Round {q} found {n} clip(s) wrong. That round stays on record and does not "
                   f"count in round {rep.round_no}.")
    if rep.n_skipped:
        out.append(f"{rep.n_skipped} clip(s) skipped, as they could not be shown. A skip counts as "
                   "wrong, since a clip nobody could judge cannot count as right.")
    if rep.n_redecided:
        out.append(f"{rep.n_redecided} clip(s) were decided again after they entered this round's "
                   "order. Each counts as wrong in this round, as the decision it held was "
                   "changed.")
    cov = rep.coverage
    if cov.undecided:
        held_back = (f", so {cov.waiting} decided clip(s) here are not in the order yet"
                     if cov.waiting else "")
        out.append(f"{cov.undecided} clip(s) are still undecided{held_back}. A group is checked "
                   "only once all its clips are decided, and checking starts for them when they "
                   "are all decided. Uncertain counts as decided, but an Uncertain clip does not "
                   "train.")
    out += open_group_lines(rep, group_name)
    if cov.uncovered:
        out.append(f"{cov.uncovered} clip(s) decided after this round's order was fixed are not "
                   "covered; a new round covers them. Until then they do not train where a "
                   "training gate holds this stratum.")
    if rep.n_out_of_order:
        out.append(f"{rep.n_out_of_order} clip(s) checked out of order do not count until every "
                   "clip before them in the order is checked.")
    out += rep.notes
    short = rep.short
    if short and not reveal_open:
        need = rep.rungs[0]
        out.append(f"{len(short)} of {len(rep.groups)} group(s) still need checks (up to "
                   f"{max(short.values())} more; a group needs {need} checked clips, or every "
                   "clip if it has fewer once all its clips are decided). Per-group results stay "
                   "hidden until then, so an early result cannot steer how the rest are checked.")
    else:
        for g, ga in rep.groups.items():
            out.append(_group_line(group_name(g), ga, rep.rungs, rep.tolerance, rep.level))
        out += rep.group_notes
    if explain:
        out.append(estimand(rep.clustered))
    out.append(checkpoint_rule(rep.rungs, rep.tolerance, rep.conf, rep.false_clean,
                               rep.round_no))
    total = spent_line(rep)
    if total:
        out.append(total)
    if rep.closed:
        if rep.passed:
            out.append("Every group passed: at a checkpoint its bound is below the tolerance, or "
                       "every clip in its order was judged in this round, none skipped, and the "
                       "share wrong is below the tolerance.")
        elif rep.failed:
            out.append(f"At least one group is not clean. The order of round {rep.round_no} "
                       "never changes, so a result that is not clean is final for the round, "
                       "unless every clip in that group's order is then checked with a verdict: "
                       "that census gives the exact share and settles the group. A new round can "
                       "start once every clip in this round's order has been reopened or decided "
                       "again in the review pile. A clip found wrong and decided again with the "
                       "same marks does not train until a later round finds it good.")
        elif rep.decided:
            out.append(f"Every group in the order is clean, but {len(rep.open_groups)} group(s) "
                       "still have undecided clips and are not audited yet, so the stratum has "
                       "not passed.")
        elif rep.bootstrap_disagrees:
            out.append("At a checkpoint the exact count passed but the cluster bootstrap did "
                       "not: the wrong clips gather in a few clusters. The group goes on to its "
                       "next checkpoint; find what those clusters share.")
        else:
            n_open = sum(ga.state == OPEN for ga in rep.groups.values())
            out.append(f"{n_open} group(s) go on to their next checkpoint: check the next clips "
                       "in the order.")
    return out


@dataclass(frozen=True)
class WrongSeconds:
    """The seconds a stratum's result rests on.

    `wrong_s` of `counted_s` seconds lie in the `n_wrong` of `n_counted` readable counted clips that
    count as wrong. `n_unread` counted clips could not be read and are in neither sum. `share` is
    `wrong_s / counted_s`, NaN when no second was read.
    """

    share: float
    wrong_s: float
    counted_s: float
    n_wrong: int
    n_counted: int
    n_unread: int


def wrong_clip_seconds(counted: Mapping[str, bool],
                       seconds_of: Callable[[str], float | None]) -> WrongSeconds:
    """How many of the seconds of the counted clips lie in a clip counted as wrong. A wrong clip
    counts whole, however little of it was missed. `counted` is `StratumReport.counted`, so it
    rests on the same clips as the report."""
    secs = {k: seconds_of(k) for k in counted}
    readable = {k: float(s) for k, s in secs.items() if s is not None}
    total = sum(readable.values())
    bad = sum(s for k, s in readable.items() if counted[k])
    return WrongSeconds(share=bad / total if total else float("nan"), wrong_s=bad,
                        counted_s=total, n_wrong=sum(bool(counted[k]) for k in readable),
                        n_counted=len(readable), n_unread=len(counted) - len(readable))
