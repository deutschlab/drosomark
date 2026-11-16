"""One review project read as a whole: its candidates, live decisions, live verdicts, strata and
what trains. The review app and the command line read a project through this, so they agree.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from drosomark.config import Config
from drosomark.protocol.review import audit as au
from drosomark.protocol.review import training as tr
from drosomark.protocol.review.candidates import (
    CANDIDATES_FILE,
    Candidates,
    blind_names,
    read_candidates,
    stratum_bucket_values,
)
from drosomark.protocol.review.ledger import (
    FIRST_ROUND,
    ROUND_COLUMN,
    DecisionConflict,
    ReviewPaths,
    append_order,
    append_round,
    decision_stamps,
    file_stamp,
    live_rows,
    read_decisions,
    read_orders,
    read_rounds,
    read_verdicts,
    record_verdict,
    spot_lock,
    stamp_matches,
    verdict_stamps,
)
from drosomark.protocol.review.vocabulary import (
    REJECT,
    SKIP,
    Decision,
    check_verdict,
    contaminates,
    decision_from,
    decision_from_row,
    split,
)

FOUND_WRONG_REASON = ("a spot-check found these marks wrong and they are unchanged; it trains "
                      "once its marks change or a later round finds it good")


@dataclass(frozen=True)
class ReviewState:
    """The live records at one moment.

    `verdicts` holds each decided clip's live verdict, from any stratum and round: the latest that
    finds it wrong, else the latest. The rest is per stratum key, for its current round:
    `by_stratum` holds the latest live verdict recorded from that stratum; `slips` the clips a
    verdict from it found wrong on any decision of the clip's current file; `skips` the clips it
    skipped. `rounds` holds each stratum's current round (1 when absent), `orders` the fixed order
    of each (stratum, round) with the decision id each clip entered it with, and `history`, per
    stratum, how many clips each earlier round found wrong. `found_wrong` holds, per clip, the
    (stratum, round, marks stamp) of each verdict on its current file that found it wrong, and
    `found_good` the (stratum, round) of each live verdict that finds its live decision right.
    `stale_*` count clips whose rows are all stale.
    """

    decisions: dict[str, Decision]
    rows: dict[str, pd.Series]
    verdicts: dict[str, str]
    verdict_rows: dict[str, pd.Series]
    stale_decisions: int
    stale_verdicts: int
    by_stratum: dict[str, dict[str, str]] = field(default_factory=dict)
    by_stratum_rows: dict[str, dict[str, pd.Series]] = field(default_factory=dict)
    slips: dict[str, set[str]] = field(default_factory=dict)
    skips: dict[str, set[str]] = field(default_factory=dict)
    rounds: dict[str, int] = field(default_factory=dict)
    orders: dict[tuple[str, int], dict[str, str]] = field(default_factory=dict)
    history: dict[str, dict[int, int]] = field(default_factory=dict)
    found_wrong: dict[str, set[tuple[str, int, str]]] = field(default_factory=dict)
    found_good: dict[str, set[tuple[str, int]]] = field(default_factory=dict)

    def round_of(self, stratum_key: str) -> int:
        return self.rounds.get(stratum_key, FIRST_ROUND)

    def live_id(self, key: str) -> str:
        """The id of the clip's live decision, or "" when it has none."""
        return str(self.rows[key]["decision_id"]) if key in self.rows else ""


@dataclass(frozen=True)
class ReviewProject:
    cfg: Config
    root: Path
    clip_paths: dict[str, Path]
    cands: Candidates

    @classmethod
    def open(cls, cfg: Config, root: str | Path, clip_paths: Mapping[str, Path]) -> ReviewProject:
        """Read `candidates.csv` in `root` against the clip files in `clip_paths`.

        Refused: a value in `training.hold_reject_buckets` that no candidate has, since a gate on
        it would wait on nothing.
        """
        root = Path(root)
        cands = read_candidates(root / CANDIDATES_FILE, cfg, clip_paths)
        t = cfg["training"]
        if t["hold_rejects"] and t["hold_reject_buckets"]:
            have = set(stratum_bucket_values(cands, cands.keys))
            unknown = [str(b) for b in t["hold_reject_buckets"] if str(b) not in have]
            if unknown:
                raise ValueError(f"training.hold_reject_buckets lists {unknown}, which no "
                                 f"candidate has in the bucket column "
                                 f"{cands.bucket_column!r} (its values are {sorted(have)}). Fix "
                                 "the spelling, or remove the value.")
        return cls(cfg=cfg, root=root, clip_paths=dict(clip_paths), cands=cands)

    @property
    def paths(self) -> ReviewPaths:
        return ReviewPaths(self.root)

    @property
    def schema(self):
        return self.cfg.schema

    def decision_stamps(self, key: str) -> dict[str, str]:
        return decision_stamps(self.paths, self.clip_paths[key], key)

    def live_decision_id(self, key: str) -> str:
        """The id of the clip's live decision, or "" when it has none."""
        df = read_decisions(self.paths)
        if df is None:
            return ""
        rows, _ = live_rows(df[df["clip_key"] == key], self.decision_stamps)
        return str(rows[key]["decision_id"]) if key in rows else ""

    def verdict_stamps(self, key: str, decision_id: str | None = None) -> dict[str, str]:
        """The stamps of a verdict on the clip's live decision (or on `decision_id`)."""
        did = self.live_decision_id(key) if decision_id is None else decision_id
        return verdict_stamps(self.paths, self.clip_paths[key], key, did)

    def state(self) -> ReviewState:
        """The live decision and the live verdicts of every candidate.

        Rows for clips that are not candidates are ignored. Refused: a live row naming an
        unknown decision or class. A verdict row that does not fit its clip's live decision is
        stale.
        """
        known = set(self.cands.keys)
        df = read_decisions(self.paths)
        if df is not None:
            df = df[df["clip_key"].isin(known)]
        rows, stale_d = live_rows(df, self.decision_stamps)
        decisions = {}
        for k, r in rows.items():
            try:
                decisions[k] = decision_from_row(r, self.schema)
            except ValueError as exc:
                raise ValueError(f"{self.paths.decisions}: the decision {r['decision_id']!r}: "
                                 f"{exc}") from None
        vf = read_verdicts(self.paths)
        vf = None if vf is None else vf[vf["clip_key"].isin(known)]
        rounds = read_rounds(self.paths)
        verdicts: dict[str, str] = {}
        vrows: dict[str, pd.Series] = {}
        by_stratum: dict[str, dict[str, str]] = {}
        by_rows: dict[str, dict[str, pd.Series]] = {}
        with_rows: set[str] = set()
        good: dict[str, set[tuple[str, int]]] = {}
        stamps: dict[str, dict[str, str]] = {}
        for _, r in (vf.iterrows() if vf is not None else ()):
            k = str(r["clip_key"])
            if k not in decisions:
                continue
            with_rows.add(k)
            if k not in stamps:
                stamps[k] = self.verdict_stamps(k, str(rows[k]["decision_id"]))
            v = str(r["verdict"])
            try:
                check_verdict(v, decisions[k], self.schema)
            except ValueError:
                continue       # made on another decision of this clip: as stale as a changed file
            if not stamp_matches(r, stamps[k]):
                continue
            s = str(r.get("stratum", ""))
            if v != SKIP and not contaminates(v, decisions[k]):
                good.setdefault(k, set()).add((s, int(r[ROUND_COLUMN])))
            if int(r[ROUND_COLUMN]) == rounds.get(s, FIRST_ROUND):
                by_stratum.setdefault(s, {})[k] = v
                by_rows.setdefault(s, {})[k] = r
            if not (k in verdicts and contaminates(verdicts[k], decisions[k])
                    and not contaminates(v, decisions[k])):
                verdicts[k], vrows[k] = v, r
        found, wrong = self._found(vf)
        slips: dict[str, set[str]] = {}
        skips: dict[str, set[str]] = {}
        history: dict[str, dict[int, int]] = {}
        for (s, q, what), keys in found.items():
            if q == rounds.get(s, FIRST_ROUND):
                (slips if what == "slip" else skips).setdefault(s, set()).update(keys)
            elif what == "slip":
                history.setdefault(s, {})[q] = len(keys)
        return ReviewState(decisions=decisions, rows=rows, verdicts=verdicts, verdict_rows=vrows,
                           stale_decisions=stale_d, stale_verdicts=len(with_rows - set(verdicts)),
                           by_stratum=by_stratum, by_stratum_rows=by_rows, slips=slips,
                           skips=skips, rounds=rounds, orders=read_orders(self.paths),
                           history=history, found_wrong=wrong, found_good=good)

    def _found(self, vf: pd.DataFrame | None) -> tuple[dict[tuple[str, int, str], set[str]],
                                                      dict[str, set[tuple[str, int, str]]]]:
        """Per (stratum key, round, `slip` or `skip`), the clips a verdict found wrong and the
        clips skipped; and per clip, the (stratum, round, marks stamp) of each slip.

        Each row is judged against the decision it audited, so a slip found and then fixed by
        deciding the clip again stays counted where it was found. Rows made on another version
        of the clip file are left out.
        """
        out: dict[tuple[str, int, str], set[str]] = {}
        wrong: dict[str, set[tuple[str, int, str]]] = {}
        if vf is None:
            return out, wrong
        stamps: dict[str, str] = {}
        for _, r in vf.iterrows():
            k, v = str(r["clip_key"]), str(r["verdict"])
            if k not in stamps:
                stamps[k] = file_stamp(self.clip_paths[k])
            if str(r.get("clip_stamp", "")) != stamps[k]:
                continue
            where = (str(r.get("stratum", "")), int(r[ROUND_COLUMN]))
            if v == SKIP:
                out.setdefault((*where, "skip"), set()).add(k)
                continue
            try:
                audited = decision_from(str(r.get("audited_decision", "")),
                                        split(r.get("audited_accepted")), (), self.schema)
            except ValueError:
                continue
            if contaminates(v, audited):
                out.setdefault((*where, "slip"), set()).add(k)
                wrong.setdefault(k, set()).add((*where, str(r.get("annotation_stamp", ""))))
        return out, wrong

    # ---------------------------------------------------------------------------- spot-check

    def bucket_names(self) -> dict[str, str]:
        """Each bucket value, shown as itself: the settings refuse a blind bucket column."""
        return {v: v for v in stratum_bucket_values(self.cands, self.cands.keys)}

    def reject_buckets(self) -> list[str]:
        """The bucket values a reject gate holds, each with its own rejected stratum."""
        t = self.cfg["training"]
        return [str(b) for b in t["hold_reject_buckets"]] if t["hold_rejects"] else []

    def strata(self) -> list[au.Stratum]:
        names = self.bucket_names()
        return au.strata(self.schema, list(names), names, self.reject_buckets())

    def group_name(self, reveal: bool = False) -> Callable[[str], str]:
        """How a group is named: its value, or `group N` when the group column is blind and
        `reveal` is off."""
        if reveal or not self.cands.is_blind(self.cands.group_column):
            return str
        names = blind_names(self.cands.group_of(k) for k in self.cands.keys)
        return lambda g: names.get(g, "group")

    def pool(self, stratum: au.Stratum, state: ReviewState) -> list[str]:
        """The clips whose live decision falls in the stratum."""
        return au.stratum_pool(stratum, state.decisions, self.cands, self.schema)

    def fixed(self, stratum: au.Stratum, state: ReviewState) -> dict[str, str]:
        """The fixed part of the stratum's current round order, with the decision id each clip
        entered it with."""
        return state.orders.get((stratum.key, state.round_of(stratum.key)), {})

    def _fixed_groups(self, stratum: au.Stratum, state: ReviewState) -> set[str]:
        return {self.cands.group_of(k) for k in self.fixed(stratum, state)}

    def order(self, stratum: au.Stratum, state: ReviewState) -> list[str]:
        """The current round's order: the fixed clips in place, then the clips of each group
        whose pile is closed and whose order is not fixed yet, in the round's seeded order. A
        group with an undecided clip is left out until it is decided."""
        keep = set(self.pool(stratum, state)) | state.slips.get(stratum.key, set())
        fixed = self.fixed(stratum, state)
        ready = au.closed_groups(state.decisions, self.cands) - self._fixed_groups(stratum, state)
        return au.round_order(list(fixed),
                              [k for k in self.cands.keys if k in keep and k not in fixed
                               and self.cands.group_of(k) in ready], self.cfg,
                              state.round_of(stratum.key))

    def uncovered(self, stratum: au.Stratum, state: ReviewState) -> list[str]:
        """The clips of the stratum that entered it after their group's order was fixed in the
        current round, so the round does not cover them."""
        fixed, done = self.fixed(stratum, state), self._fixed_groups(stratum, state)
        return [k for k in self.pool(stratum, state)
                if k not in fixed and self.cands.group_of(k) in done]

    def coverage(self, stratum: au.Stratum, state: ReviewState) -> au.Coverage:
        """What the current round's order leaves out of the stratum (see `audit.Coverage`)."""
        done = self._fixed_groups(stratum, state)
        ready = au.closed_groups(state.decisions, self.cands)
        waiting = [k for k in self.pool(stratum, state)
                   if self.cands.group_of(k) not in done | ready]
        undecided = [k for k in self.cands.keys if k not in state.decisions
                     and self.cands.group_of(k) not in done]
        return au.Coverage(waiting=len(waiting), undecided=len(undecided),
                           uncovered=len(self.uncovered(stratum, state)))

    def redecided(self, stratum: au.Stratum, state: ReviewState) -> set[str]:
        """The clips decided again, or reopened, after they entered the current round's order."""
        return {k for k, did in self.fixed(stratum, state).items() if state.live_id(k) != did}

    def report(self, stratum: au.Stratum, state: ReviewState) -> au.StratumReport:
        key = stratum.key
        return au.stratum_report(self.cfg, stratum, self.order(stratum, state),
                                 state.by_stratum.get(key, {}), state.decisions, self.cands,
                                 state.slips.get(key, set()), skips=state.skips.get(key, set()),
                                 redecided=self.redecided(stratum, state),
                                 round_no=state.round_of(key), history=state.history.get(key),
                                 coverage=self.coverage(stratum, state))

    def _fix_order(self, stratum: au.Stratum, state: ReviewState) -> None:
        """Fix the place of every clip of the current round's order not fixed yet, unless the
        round already failed, which nothing later can change. The caller holds `spot_lock`."""
        if self.report(stratum, state).failed:
            return
        fixed = self.fixed(stratum, state)
        tail = [k for k in self.order(stratum, state) if k not in fixed and k in state.decisions]
        append_order(self.paths, stratum.key, state.round_of(stratum.key),
                     [(k, state.live_id(k)) for k in tail])

    def fix_order(self, stratum: au.Stratum) -> None:
        """Fix the current round's order as it stands, before a clip of it is shown."""
        with spot_lock(self.paths):
            self._fix_order(stratum, self.state())

    def record_verdict(self, key: str, verdict: str, stratum: au.Stratum, *, decision_id: str,
                       round_no: int, fields: Mapping[str, object]) -> dict[str, str]:
        """Record a verdict from `stratum` on the clip's decision `decision_id`, as seen in round
        `round_no`, after fixing the round's order.

        Refused with DecisionConflict, with nothing written: another round started since; the
        clip decided again since the screen read it; the clip decided again after it entered
        this round's order, which already counts it as wrong; and a clip not in the round's
        order (see `order`).
        """
        def before() -> None:
            state = self.state()
            if state.round_of(stratum.key) != round_no:
                raise DecisionConflict(f"round {state.round_of(stratum.key)} of this spot-check "
                                       "started since this screen read it, so the verdict was "
                                       "not saved.")
            if state.live_id(key) != decision_id:
                raise DecisionConflict("this clip was decided again since this screen read it, "
                                       "so the verdict was not saved. The screen now shows where "
                                       "it stands.")
            fixed = self.fixed(stratum, state).get(key)
            if fixed is not None and fixed != decision_id:
                raise DecisionConflict("this clip was decided again after it entered this "
                                       "round's order, so it counts as wrong in this round and "
                                       "takes no verdict.")
            if key not in state.decisions or not stratum.holds(
                    state.decisions[key], self.cands.bucket_of(key), self.schema):
                raise ValueError(f"the clip's decision is not in the stratum {stratum.label!r}")
            if key not in self.order(stratum, state):
                raise DecisionConflict("this clip is not in this round's order: its group still "
                                       "has undecided clips, or it entered the stratum after its "
                                       "group's order was fixed. The verdict was not saved.")
            self._fix_order(stratum, state)

        return record_verdict(self.paths, key, verdict,
                              stamps=self.verdict_stamps(key, decision_id),
                              fields={**fields, "stratum": stratum.key, ROUND_COLUMN: round_no},
                              before=before)

    def waiting_for_new_round(self, stratum: au.Stratum, state: ReviewState) -> list[str]:
        """The clips of the current round still holding the decision this round saw: the fixed
        clips not decided again, and any clip with a live verdict from this round."""
        out = [k for k, did in self.fixed(stratum, state).items() if state.live_id(k) == did]
        seen = set(out)
        return out + [k for k in state.by_stratum.get(stratum.key, {}) if k not in seen]

    def new_round_allowed(self, stratum: au.Stratum, state: ReviewState) -> bool:
        """Whether a new round may start: a group is not clean in the current round and every
        clip of the round's order has been reopened or decided again since the round saw it; or
        every group is clean and some clips entered the stratum after their group's order was
        fixed, which only a new round covers. Each round spends its own share of the error."""
        rep = self.report(stratum, state)
        if rep.failed:
            return not self.waiting_for_new_round(stratum, state)
        return rep.passed and bool(self.uncovered(stratum, state))

    def start_round(self, stratum: au.Stratum, reviewer: str) -> int:
        """Start the stratum's next round; its number. Refused with DecisionConflict when
        `new_round_allowed` does not hold."""
        with spot_lock(self.paths):
            state = self.state()
            if not self.new_round_allowed(stratum, state):
                raise DecisionConflict("a new round opens only when a group is not clean in this "
                                       "round and every clip in this round's order has been "
                                       "reopened or decided again, or when every group is clean "
                                       "and some clips are not covered by this round.")
            nxt = state.round_of(stratum.key) + 1
            append_round(self.paths, stratum.key, nxt, reviewer)
            return nxt

    # ------------------------------------------------------------------------------ training

    def gates(self, state: ReviewState) -> list[tuple[au.Stratum, bool, list[str]]]:
        """The training gates: per gated stratum, whether its current round is clean and the clips
        it holds: every clip of the stratum while the round is not clean, else those not in the
        round's order.

        `training.hold_strata` names strata whose clips train only once the stratum is clean;
        `training.hold_rejects` does the same for rejected clips. With
        `training.hold_reject_buckets`, each listed bucket's rejects wait on their own stratum,
        the rejects of that bucket.
        """
        by_key = {s.key: s for s in self.strata()}
        gated = [by_key[key] for key in self.cfg["training"]["hold_strata"]]
        if self.cfg["training"]["hold_rejects"]:
            buckets = self.reject_buckets()
            gated += ([by_key[f"{au.REJECTED_BUCKET_PREFIX}{b}"] for b in buckets] if buckets
                      else [by_key[au.REJECTED]])
        out = []
        for st in gated:
            clean = self.report(st, state).passed
            pool = self.pool(st, state)
            covered = set(self.order(st, state)) if clean else set()
            out.append((st, clean, [k for k in pool if k not in covered]))
        return out

    def found_wrong_unchanged(self, state: ReviewState) -> list[str]:
        """The clips a verdict found wrong whose live marks are the marks it judged (a blank stamp
        matches nothing), and that no later round of the same stratum has found right on the
        live decision. A clip whose live verdict finds it wrong is left out: it fails already."""
        out = []
        for k, found in state.found_wrong.items():
            if k not in state.rows or (k in state.verdicts
                                       and contaminates(state.verdicts[k], state.decisions[k])):
                continue
            now = str(state.rows[k]["annotation_stamp"])
            good = state.found_good.get(k, set())
            if any(stamp == now and stamp not in ("", "nan")
                   and not any(s2 == s and q2 > q for s2, q2 in good)
                   for s, q, stamp in found):
                out.append(k)
        return out

    def held(self, state: ReviewState) -> dict[str, str]:
        """The clips kept out of training although decided, each with the reason: a gate whose
        stratum is not clean or whose round does not cover the clip, or marks a verdict found
        wrong and that are unchanged."""
        out = {}
        for st, clean, keys in self.gates(state):
            why = (f"not covered by a clean round of {st.label}" if clean
                   else f"waits for a clean round of {st.label}")
            out.update(dict.fromkeys(keys, why))
        out.update(dict.fromkeys(self.found_wrong_unchanged(state), FOUND_WRONG_REASON))
        return out

    def gate_lines(self, state: ReviewState) -> list[str]:
        """The training gates and what each holds, as sentences."""
        gates = self.gates(state)
        out = []
        if not gates:
            out.append("Training gates: none. A decided clip trains unless a verdict found its "
                       "marks wrong.")
        for st, clean, keys in gates:
            what = (f"rejects with bucket {st.bucket}" if st.kind == REJECT and st.bucket
                    else st.label)
            r = state.round_of(st.key)
            if not clean:
                out.append(f"Training gate on {what}: closed, {len(keys)} clip(s) held until "
                           f"round {r} of the stratum is clean.")
            elif keys:
                out.append(f"Training gate on {what}: open, round {r} of the stratum is clean; "
                           f"{len(keys)} clip(s) not in its order are held until a round covers "
                           "them.")
            else:
                out.append(f"Training gate on {what}: open, round {r} of the stratum is clean.")
        n = len(self.found_wrong_unchanged(state))
        if n:
            out.append(f"{n} clip(s) held: {FOUND_WRONG_REASON}.")
        return out

    def training_table(self, state: ReviewState) -> pd.DataFrame:
        """See `training.training_table`, with every reason a clip is held."""
        return tr.training_table(self.cands, state.decisions, state.rows, state.verdicts,
                                 self.schema, held=self.held(state))

    def export_training(self, out_dir: str | Path, state: ReviewState | None = None) -> Path:
        """Export what trains (see `training.export_training`)."""
        state = state or self.state()
        return tr.export_training(self.paths, self.training_table(state), self.schema, out_dir)
