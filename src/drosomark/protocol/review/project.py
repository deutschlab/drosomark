"""One review project read as a whole: its candidates, live decisions, live verdicts, strata and
what trains. The review app and the command line read a project through this, so they agree.
"""
from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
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
    read_detector,
    regroup,
    stratum_bucket_values,
)
from drosomark.protocol.review.ledger import (
    COVERAGE,
    FIRST,
    FIRST_ROUND,
    NOT_CLEAN_BEFORE,
    ROUND_COLUMN,
    SETTINGS_COLUMN,
    DecisionConflict,
    ReviewPaths,
    append_order,
    append_round,
    decision_stamps,
    file_stamp,
    live_rows,
    read_decisions,
    read_orders,
    read_round_rows,
    read_rounds,
    read_verdicts,
    record_verdict,
    spot_lock,
    stamp_matches,
    undo_last_verdict,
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
    finds it wrong, else the latest. Per stratum key, for its current round, `by_stratum` holds the
    latest live verdict recorded from that stratum, `slips` the clips a verdict from it found wrong
    on any decision of the clip's current file, and `skips` the clips it skipped.

    - `rounds`: each stratum's current round (1 when absent).
    - `orders`: the fixed order of each (stratum, round), with the decision id each clip entered it
      with.
    - `history`: per stratum, how many clips each earlier round found wrong.
    - `found_wrong`: per clip, the (stratum, round, marks stamp) of each verdict on its current file
      that found it wrong.
    - `found_good`: the (stratum, round) of each live verdict that finds its live decision right and
      counts in its group's run (for a clip found wrong in that stratum; see `ReviewProject.state`).
    - `rules`, `settings`, `views`, `opened_by`: each round's stored rule, its stored settings, the
      candidates as those settings group them, and why it was opened.
    - `seen`: the clips with a verdict row on their current file, per (stratum, round).
    - `stale_*`: counts of clips whose rows are all stale.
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
    rules: dict[tuple[str, int], au.Rule] = field(default_factory=dict)
    settings: dict[tuple[str, int], dict[str, dict[str, object]]] = field(default_factory=dict)
    views: dict[tuple[str, int], Candidates] = field(default_factory=dict)
    opened_by: dict[tuple[str, int], str] = field(default_factory=dict)
    seen: dict[tuple[str, int], set[str]] = field(default_factory=dict)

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
        it would wait on nothing, and a detector record that cannot be read
        (`candidates.read_detector`).
        """
        root = Path(root)
        cands = read_candidates(root / CANDIDATES_FILE, cfg, clip_paths)
        read_detector(root)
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
        unknown decision or class, and stored round settings that cannot be read. A verdict row
        that does not fit its clip's live decision is stale. A Good from a later round releases
        a clip found wrong only when it counts in its group's run (`found_good`).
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
        found, wrong, seen = self._found(vf)
        slips: dict[str, set[str]] = {}
        skips: dict[str, set[str]] = {}
        history: dict[str, dict[int, int]] = {}
        for (s, q, what), keys in found.items():
            if q == rounds.get(s, FIRST_ROUND):
                (slips if what == "slip" else skips).setdefault(s, set()).update(keys)
            elif what == "slip":
                history.setdefault(s, {})[q] = len(keys)
        round_rows = read_round_rows(self.paths)
        settings = {}
        for (s, q), r in round_rows.items():
            got = au.load_settings(r.get(SETTINGS_COLUMN, ""), f"spot-check round {q} of {s}")
            if got is not None:
                settings[(s, q)] = got
        views = {sr: regroup(self.cands, got["audit"], f"round {sr[1]} of {sr[0]}")
                 for sr, got in settings.items()}
        st = ReviewState(decisions=decisions, rows=rows, verdicts=verdicts, verdict_rows=vrows,
                         stale_decisions=stale_d, stale_verdicts=len(with_rows - set(verdicts)),
                         by_stratum=by_stratum, by_stratum_rows=by_rows, slips=slips,
                         skips=skips, rounds=rounds, orders=read_orders(self.paths),
                         history=history, found_wrong=wrong, found_good=good,
                         rules={sr: au.Rule.from_row(r, sr[1]) for sr, r in round_rows.items()},
                         settings=settings, views=views,
                         opened_by={sr: r.get("opened_by", "") for sr, r in round_rows.items()},
                         seen=seen)
        return replace(st, found_good=self._counting_goods(st))

    def _counting_goods(self, st: ReviewState) -> dict[str, set[tuple[str, int]]]:
        """`st.found_good` cut to the goods that count in their group's run, for the clips found
        wrong in the same stratum in an earlier round; other clips keep theirs unchanged, as no
        rule reads them. In the current round the run is the report's; in an earlier round it
        is the start of that round's fixed order in which every clip has a verdict row from that
        round."""
        by_key = {s.key: s for s in self.strata()}
        runs: dict[tuple[str, int], frozenset[str]] = {}
        out: dict[str, set[tuple[str, int]]] = {}
        for k, pairs in st.found_good.items():
            found = st.found_wrong.get(k, set())
            keep = set()
            for s, q in pairs:
                if not any(s2 == s and q > q2 for s2, q2, _ in found):
                    keep.add((s, q))
                    continue
                if (s, q) not in runs:
                    runs[(s, q)] = self._run(by_key.get(s), q, st)
                if k in runs[(s, q)]:
                    keep.add((s, q))
            if keep:
                out[k] = keep
        return out

    def _run(self, stratum: au.Stratum | None, round_no: int, st: ReviewState) -> frozenset[str]:
        """The clips in a group's run in one round of a stratum (see `_counting_goods`)."""
        if stratum is None:
            return frozenset()
        if round_no == st.round_of(stratum.key):
            order = self.order(stratum, st)
            k = stratum.key
            checked = (set(st.by_stratum.get(k, {})) | st.slips.get(k, set())
                       | st.skips.get(k, set()) | self.redecided(stratum, st))
        else:
            order = list(st.orders.get((stratum.key, round_no), {}))
            checked = st.seen.get((stratum.key, round_no), set())
        return au.group_runs(order, checked, self.view(stratum, st, round_no).group_of)

    def _found(self, vf: pd.DataFrame | None) -> tuple[dict[tuple[str, int, str], set[str]],
                                                      dict[str, set[tuple[str, int, str]]],
                                                      dict[tuple[str, int], set[str]]]:
        """Per (stratum key, round, `slip` or `skip`), the clips a verdict found wrong and the
        clips skipped; per clip, the (stratum, round, marks stamp) of each slip; and per
        (stratum key, round), the clips with any verdict row.

        Each row is judged against the decision it audited, so a slip found and then fixed by
        deciding the clip again stays counted where it was found. Rows made on another version
        of the clip file are left out.
        """
        out: dict[tuple[str, int, str], set[str]] = {}
        wrong: dict[str, set[tuple[str, int, str]]] = {}
        seen: dict[tuple[str, int], set[str]] = {}
        if vf is None:
            return out, wrong, seen
        stamps: dict[str, str] = {}
        for _, r in vf.iterrows():
            k, v = str(r["clip_key"]), str(r["verdict"])
            if k not in stamps:
                stamps[k] = file_stamp(self.clip_paths[k])
            if str(r.get("clip_stamp", "")) != stamps[k]:
                continue
            where = (str(r.get("stratum", "")), int(r[ROUND_COLUMN]))
            seen.setdefault(where, set()).add(k)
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
        return out, wrong, seen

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

    def view(self, stratum: au.Stratum, state: ReviewState,
             round_no: int | None = None) -> Candidates:
        """The candidates as a round of the stratum groups them (default: the current round): by
        the settings stored with the round, else by the current config."""
        r = state.round_of(stratum.key) if round_no is None else round_no
        return state.views.get((stratum.key, r), self.cands)

    def group_name(self, reveal: bool = False,
                   cands: Candidates | None = None) -> Callable[[str], str]:
        """How a group of `cands` (default: the current grouping) is named: its value, or
        `group N` when the group column is blind and `reveal` is off."""
        c = cands or self.cands
        if reveal or not c.is_blind(c.group_column):
            return str
        names = blind_names(c.group_of(k) for k in c.keys)
        return lambda g: names.get(g, "group")

    def pool(self, stratum: au.Stratum, state: ReviewState) -> list[str]:
        """The clips whose live decision falls in the stratum, as its current round groups
        them."""
        return au.stratum_pool(stratum, state.decisions, self.view(stratum, state), self.schema)

    def fixed(self, stratum: au.Stratum, state: ReviewState) -> dict[str, str]:
        """The fixed part of the stratum's current round order, with the decision id each clip
        entered it with."""
        return state.orders.get((stratum.key, state.round_of(stratum.key)), {})

    def _fixed_groups(self, stratum: au.Stratum, state: ReviewState) -> set[str]:
        c = self.view(stratum, state)
        return {c.group_of(k) for k in self.fixed(stratum, state)}

    def rule(self, stratum: au.Stratum, state: ReviewState) -> au.Rule:
        """The settings the stratum's current round is judged by: those stored with the round,
        else the current config's, which are stored when the round's order is first fixed."""
        r = state.round_of(stratum.key)
        return state.rules.get((stratum.key, r)) or au.Rule.from_config(self.cfg, r)

    def order(self, stratum: au.Stratum, state: ReviewState) -> list[str]:
        """The current round's fixed order. A closed group's clips enter it only through
        `fix_order`, so nothing can read their places before they are fixed."""
        return list(self.fixed(stratum, state))

    def _pending(self, stratum: au.Stratum, state: ReviewState) -> list[str]:
        """The clips of each group whose pile is closed and whose order is not fixed yet, in
        candidate order."""
        c = self.view(stratum, state)
        keep = set(self.pool(stratum, state)) | state.slips.get(stratum.key, set())
        fixed = self.fixed(stratum, state)
        ready = au.closed_groups(state.decisions, c) - self._fixed_groups(stratum, state)
        return [k for k in c.keys if k in keep and k not in fixed and c.group_of(k) in ready]

    def needs_fix(self, stratum: au.Stratum, state: ReviewState) -> bool:
        """Whether a closed group of the current round has no fixed order yet."""
        return bool(self._pending(stratum, state))

    def uncovered(self, stratum: au.Stratum, state: ReviewState) -> list[str]:
        """The clips of the stratum the current round does not cover: those that entered it
        after their group's order was fixed, and those in the order whose live decision is not
        the one they entered it with."""
        fixed, done = self.fixed(stratum, state), self._fixed_groups(stratum, state)
        c = self.view(stratum, state)
        return [k for k in self.pool(stratum, state)
                if (k not in fixed and c.group_of(k) in done)
                or (k in fixed and state.live_id(k) != fixed[k])]

    def covered(self, stratum: au.Stratum, state: ReviewState) -> set[str]:
        """The clips of the current round's order still holding the decision they entered it
        with."""
        return {k for k, did in self.fixed(stratum, state).items() if state.live_id(k) == did}

    def open_groups(self, stratum: au.Stratum, state: ReviewState) -> dict[str, int]:
        """The groups with decided clips in the stratum whose pile is not closed and whose order
        is not fixed, each with how many of its clips are undecided."""
        c = self.view(stratum, state)
        skip = au.closed_groups(state.decisions, c) | self._fixed_groups(stratum, state)
        groups = {c.group_of(k) for k in self.pool(stratum, state)} - skip
        return {g: sum(c.group_of(k) == g and k not in state.decisions for k in c.keys)
                for g in sorted(groups)}

    def coverage(self, stratum: au.Stratum, state: ReviewState) -> au.Coverage:
        """What the current round's order leaves out of the stratum (see `audit.Coverage`)."""
        c = self.view(stratum, state)
        done = self._fixed_groups(stratum, state)
        ready = au.closed_groups(state.decisions, c)
        waiting = [k for k in self.pool(stratum, state) if c.group_of(k) not in done | ready]
        undecided = [k for k in c.keys if k not in state.decisions and c.group_of(k) not in done]
        return au.Coverage(waiting=len(waiting), undecided=len(undecided),
                           uncovered=len(self.uncovered(stratum, state)))

    def redecided(self, stratum: au.Stratum, state: ReviewState) -> set[str]:
        """The clips decided again, or reopened, after they entered the current round's order."""
        return {k for k, did in self.fixed(stratum, state).items() if state.live_id(k) != did}

    def report(self, stratum: au.Stratum, state: ReviewState) -> au.StratumReport:
        """The current round's result, judged by the round's stored rule and grouped by its
        stored settings. Notes say so when the current config differs from them."""
        key = stratum.key
        rule = self.rule(stratum, state)
        # A closed group with no fixed order yet is judged as not checked yet.
        judged = self.order(stratum, state) + self._pending(stratum, state)
        rep = au.stratum_report(self.cfg, stratum, judged,
                                state.by_stratum.get(key, {}), state.decisions,
                                self.view(stratum, state),
                                state.slips.get(key, set()), skips=state.skips.get(key, set()),
                                redecided=self.redecided(stratum, state),
                                history=state.history.get(key),
                                coverage=self.coverage(stratum, state), rule=rule,
                                uncovered=self.uncovered(stratum, state),
                                open_groups=self.open_groups(stratum, state),
                                gated=key in {s.key for s in self.gated_strata()})
        notes = [rule.note_if_changed(au.Rule.from_config(self.cfg, rule.round_no))]
        stored = state.settings.get((key, state.round_of(key)))
        if stored is not None:
            notes += au.settings_notes(stored, au.round_settings(self.cfg), rule.round_no)
        if (key, rule.round_no) in state.rules:
            notes.append(au.seed_note(rule))
        rep.notes[:0] = [n for n in notes if n]
        rep.spent = [(q, r.alpha, r.tolerance) for q, r in self.round_rules(stratum, state)]
        rep.budget = 1.0 - float(self.cfg["audit"]["conf"])
        return rep

    def round_rules(self, stratum: au.Stratum, state: ReviewState) -> list[tuple[int, au.Rule]]:
        """Each round of the stratum so far with the rule it is judged by: the stored one, else
        the current config's for this round."""
        out = []
        for q in range(FIRST_ROUND, state.round_of(stratum.key) + 1):
            got = state.rules.get((stratum.key, q))
            out.append((q, got or au.Rule.from_config(self.cfg, q)))
        return out

    def _fix_order(self, stratum: au.Stratum, state: ReviewState, reviewer: str = "") -> None:
        """Fix the place of every clip of the current round's order not fixed yet, whatever the
        round's result, so every clip shown or judged has its place.

        The order is the fixed clips, then the pending ones, each group in the order of a seed
        drawn for it now (`audit.group_seeds`) and stored with its rows. The round's rule and its
        settings are stored with its first fixed clips. A round stored without settings gets the
        current ones, with its own rule. The caller holds `spot_lock`."""
        fixed = self.fixed(stratum, state)
        r = state.round_of(stratum.key)
        rule = state.rules.get((stratum.key, r)) or au.new_rule(self.cfg, r)
        pending = [k for k in self._pending(stratum, state)
                   if k not in fixed and k in state.decisions]
        group_of = self.view(stratum, state).group_of
        seeds = au.group_seeds(rule, sorted({group_of(k) for k in pending}))
        tail = au.order_by_group(pending, group_of, seeds)
        settings = au.dump_settings(au.round_settings(self.cfg, rule))
        if (fixed or tail) and (stratum.key, r) not in state.rules:
            append_round(self.paths, stratum.key, r, reviewer, rule.as_row(),
                         FIRST if r == FIRST_ROUND else "", settings)
        elif (fixed or tail) and (stratum.key, r) not in state.settings:
            append_round(self.paths, stratum.key, r, reviewer, settings=settings)
        append_order(self.paths, stratum.key, r,
                     [(k, state.live_id(k), seeds[group_of(k)]) for k in tail])

    def fix_order(self, stratum: au.Stratum, reviewer: str = "") -> dict[str, str]:
        """Fix the current round's order as it stands, before a clip of it is shown; the fixed
        order after it, with the decision id each clip entered it with."""
        with spot_lock(self.paths):
            self._fix_order(stratum, self.state(), reviewer)
            return self.fixed(stratum, self.state())

    def record_verdict(self, key: str, verdict: str, stratum: au.Stratum, *, decision_id: str,
                       round_no: int, fields: Mapping[str, object]) -> dict[str, str]:
        """Record a verdict from `stratum` on the clip's decision `decision_id`, as seen in round
        `round_no`, after fixing the round's order.

        Refused with DecisionConflict, with nothing written:

        - another round started since;
        - the clip decided again since the screen read it;
        - the clip decided again after it entered this round's order, which already counts it as
          wrong;
        - a clip not in the round's order (see `order`).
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
                    state.decisions[key], self.view(stratum, state).bucket_of(key), self.schema):
                raise ValueError(f"the clip's decision is not in the stratum {stratum.label!r}")
            if key not in self.fixed(stratum, state) and key not in self._pending(stratum, state):
                raise DecisionConflict("this clip is not in this round's order: its group still "
                                       "has undecided clips, or it entered the stratum after its "
                                       "group's order was fixed. The verdict was not saved.")
            self._fix_order(stratum, state, str(fields.get("reviewer", "")))

        return record_verdict(self.paths, key, verdict,
                              stamps=self.verdict_stamps(key, decision_id),
                              fields={**fields, "stratum": stratum.key, ROUND_COLUMN: round_no},
                              before=before)

    def undo_last_verdict(self, reviewer: str, seen_id: str | None = None) -> str | None:
        """Remove `reviewer`'s last verdict (see `ledger.undo_last_verdict`); its clip key, or
        None when they have none. Also refused with DecisionConflict: a Good whose group already
        has a result in the verdict's round (clean, not clean, or a census), since taking it
        back could change that result."""
        by_key = {s.key: s for s in self.strata()}

        def before(row: Mapping[str, str]) -> None:
            stratum = by_key.get(row["stratum"])
            if stratum is None:
                return
            state = self.state()
            rep = self.report(stratum, state)
            ga = rep.groups.get(self.view(stratum, state).group_of(row["clip_key"]))
            if ga is not None and ga.state in (au.CLEAN, au.NOT_CLEAN):
                raise DecisionConflict("this Good stays: its group already has a result in this "
                                       "round, and taking the verdict back could change it.")

        return undo_last_verdict(self.paths, reviewer, seen_id, before)

    def waiting_for_new_round(self, stratum: au.Stratum, state: ReviewState) -> list[str]:
        """The clips of the current round still holding the decision this round saw: the fixed
        clips not decided again, and any clip with a live verdict from this round."""
        out = [k for k, did in self.fixed(stratum, state).items() if state.live_id(k) == did]
        seen = set(out)
        return out + [k for k in state.by_stratum.get(stratum.key, {}) if k not in seen]

    def new_round_allowed(self, stratum: au.Stratum, state: ReviewState) -> bool:
        """Whether a new round may start. It may when a group is not clean in the current round
        and every clip of the round's order has been reopened or decided again since the round
        saw it. It also may when every group in the order is clean and some clips entered the
        stratum after their group's order was fixed, which only a new round covers. Each round
        spends its own share of the error."""
        rep = self.report(stratum, state)
        if rep.failed:
            return not self.waiting_for_new_round(stratum, state)
        return rep.clean_so_far and bool(self.uncovered(stratum, state))

    def start_round(self, stratum: au.Stratum, reviewer: str) -> int:
        """Start the stratum's next round, stored with the current config's rule, a drawn seed
        (see `audit.new_rule`) and the current settings; its number. Refused with
        DecisionConflict when `new_round_allowed` does not hold."""
        with spot_lock(self.paths):
            state = self.state()
            if not self.new_round_allowed(stratum, state):
                raise DecisionConflict("a new round opens only when a group is not clean in this "
                                       "round and every clip in this round's order has been "
                                       "reopened or decided again, or when every group is clean "
                                       "and some clips are not covered by this round.")
            failed = self.report(stratum, state).failed
            nxt = state.round_of(stratum.key) + 1
            rule = au.new_rule(self.cfg, nxt)
            append_round(self.paths, stratum.key, nxt, reviewer, rule.as_row(),
                         NOT_CLEAN_BEFORE if failed else COVERAGE,
                         au.dump_settings(au.round_settings(self.cfg, rule)))
            return nxt

    # ------------------------------------------------------------------------------ training

    def gated_strata(self) -> list[au.Stratum]:
        """The strata a training gate holds.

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
        return gated

    def carried(self, stratum: au.Stratum, state: ReviewState) -> set[str]:
        """While a round opened to cover late clips is not yet clean, the clips the clean round
        before it covered, still holding the decision they entered that round's order with."""
        r = state.round_of(stratum.key)
        if r == FIRST_ROUND or state.opened_by.get((stratum.key, r)) != COVERAGE:
            return set()
        prev = state.orders.get((stratum.key, r - 1), {})
        return {k for k, did in prev.items() if state.live_id(k) == did}

    def gates(self, state: ReviewState) -> list[tuple[au.Stratum, au.StratumReport,
                                                      dict[str, str]]]:
        """The training gates: per gated stratum, its current round's report and the clips it holds,
        each with the reason.

        A round that is not clean holds every clip of the stratum. A round whose groups in the order
        are all clean holds the clips it does not cover: clips of a group whose pile is still open,
        clips that entered after their group's order was fixed, and clips decided again after they
        entered it, which train only once a round covers their new decision. A round opened to cover
        late clips holds, until it is clean, only the clips the clean round before it did not cover
        (`carried`). If it is not clean, it holds every clip again.
        """
        out = []
        for st in self.gated_strata():
            rep = self.report(st, state)
            pool = self.pool(st, state)
            if rep.failed:
                covered: set[str] = set()
            elif rep.clean_so_far:
                covered = self.covered(st, state) | self.carried(st, state)
            else:
                covered = self.carried(st, state)
            waiting = set(self.open_groups(st, state))
            late = set(self.uncovered(st, state))
            group_of = self.view(st, state).group_of
            held = {}
            for k in pool:
                if k in covered:
                    continue
                if not rep.failed and group_of(k) in waiting:
                    held[k] = (f"its group still has undecided clips, so no round of {st.label} "
                               "has checked it yet")
                elif not rep.failed and rep.clean_so_far and k in late:
                    held[k] = f"not covered by a clean round of {st.label}"
                else:
                    held[k] = f"waits for a clean round of {st.label}"
            out.append((st, rep, held))
        return out

    def found_wrong_unchanged(self, state: ReviewState) -> list[str]:
        """The clips a verdict found wrong whose live marks are the marks it judged (a blank stamp
        matches nothing), and that no later round of the same stratum has found right on the
        live decision with a Good that counts in its group's run. A clip whose live verdict finds
        it wrong is left out: it fails already."""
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
        """The clips kept out of training although decided, each with the reason: a gate (see
        `gates`), or marks a verdict found wrong and that are unchanged."""
        out = {}
        for _, _, keys in self.gates(state):
            out.update(keys)
        out.update(dict.fromkeys(self.found_wrong_unchanged(state), FOUND_WRONG_REASON))
        return out

    def gate_lines(self, state: ReviewState) -> list[str]:
        """The training gates and what each holds, as sentences."""
        gates = self.gates(state)
        out = []
        if not gates:
            out.append("Training gates: none. A decided clip trains unless a verdict found its "
                       "marks wrong.")
        for st, rep, keys in gates:
            what = (f"rejects with bucket {st.bucket}" if st.kind == REJECT and st.bucket
                    else st.label)
            r = state.round_of(st.key)
            carried = len(self.carried(st, state))
            if rep.failed or not rep.clean_so_far:
                kept = (f"; the {carried} clip(s) round {r - 1} covered keep training"
                        if carried and not rep.failed else "")
                out.append(f"Training gate on {what}: closed, {len(keys)} clip(s) held until "
                           f"round {r} of the stratum is clean{kept}.")
            elif keys:
                out.append(f"Training gate on {what}: open, round {r} of the stratum is clean for "
                           f"every group in its order; {len(keys)} clip(s) not in its order are "
                           "held until a round covers them.")
            else:
                out.append(f"Training gate on {what}: open, round {r} of the stratum is clean.")
        n = len(self.found_wrong_unchanged(state))
        if n:
            out.append(f"{n} clip(s) held: {FOUND_WRONG_REASON}.")
        return out

    def training_table(self, state: ReviewState) -> pd.DataFrame:
        """See `training.training_table`, with every reason a clip is held."""
        return tr.training_table(self.cands, state.decisions, state.rows, state.verdicts,
                                 self.schema, held=self.held(state),
                                 verdict_rows=state.verdict_rows)

    def clean_coverage(self, state: ReviewState) -> tuple[dict[str, list[str]],
                                                          dict[str, list[str]]]:
        """Per clip, the strata whose current round is clean for every group in its order and
        covers the clip (`covered`, and `carried` for a coverage round), and the strata whose
        pool holds the clip."""
        covered: dict[str, list[str]] = {}
        holding: dict[str, list[str]] = {}
        for st in self.strata():
            pool = self.pool(st, state)
            if not pool:
                continue
            for k in pool:
                holding.setdefault(k, []).append(st.key)
            rep = self.report(st, state)
            if rep.failed:
                keys: set[str] = set()
            elif rep.clean_so_far:
                keys = self.covered(st, state) | self.carried(st, state)
            else:
                keys = self.carried(st, state)
            for k in pool:
                if k in keys:
                    covered.setdefault(k, []).append(st.key)
        return covered, holding

    def unclean_lines(self, state: ReviewState, table: pd.DataFrame) -> list[str]:
        """A warning per stratum holding clips that train while its current round has not
        passed, with how many."""
        trains = set(table.loc[table["trains"], "clip_key"])
        out = []
        for st in self.strata():
            n = len(trains & set(self.pool(st, state)))
            if not n:
                continue
            rep = self.report(st, state)
            if rep.passed:
                continue
            what = ("NOT CLEAN" if rep.failed else "clean so far, with groups still undecided"
                    if rep.clean_so_far else "not checked to a result yet")
            out.append(f"WARNING: {st.label}: round {rep.round_no} is {what}, and {n} clip(s) "
                       "of this stratum train. Turn on a training gate for it "
                       "(training.hold_strata, training.hold_rejects) to hold them until a "
                       "round is clean.")
        return out

    def audit_lines(self, state: ReviewState, show_groups: bool = False) -> list[str]:
        """The spot-check of every stratum and what trains, as lines of text; see
        `drosomark audit-report`."""
        out = [f"review of {self.root}: {len(self.cands.keys)} candidate(s), "
               f"{len(state.decisions)} with a live decision, {len(state.verdicts)} with a live "
               "spot-check verdict"]
        if state.stale_decisions or state.stale_verdicts:
            out.append(f"ignored as stale: {state.stale_decisions} decision(s) and "
                       f"{state.stale_verdicts} verdict(s) made on files that have since changed")
        for stratum in self.strata():
            rep = self.report(stratum, state)
            if not rep.n_pool:
                continue
            out.append("")
            name = self.group_name(reveal=show_groups, cands=self.view(stratum, state))
            out += au.report_lines(rep, name, reveal_open=show_groups)
        table = self.training_table(state)
        counts = table["status"].value_counts()
        out.append("")
        out.append("training: " + ", ".join(f"{int(counts.get(s, 0))} {w}"
                                            for s, w in tr.STATUS_WORDS.items()))
        out.append(f"{int(table['trains'].sum())} clip(s) train (accepted and negative).")
        out += self.gate_lines(state)
        out += self.unclean_lines(state, table)
        return out

    def export_record(self, state: ReviewState) -> dict[str, object]:
        """What an export rests on: the tool, the settings in force, the hashes of the review's
        files and of the detector record, and the audit report."""
        import drosomark
        from drosomark.protocol.provenance import (
            combined_sha256,
            file_sha256,
            resolved_config_sha256,
            tool_hashes,
        )

        p = self.paths
        files = {"candidates.csv": self.root / CANDIDATES_FILE, "decisions.csv": p.decisions,
                 "audit.csv": p.audit, "spot_order.csv": p.order, "spot_rounds.csv": p.rounds,
                 "detector.json": p.detector}
        settings = json.loads(json.dumps(self.cfg.raw))
        return {"tool": {"version": drosomark.__version__,
                         "sha256": combined_sha256(tool_hashes())},
                "config": {"sha256": resolved_config_sha256(settings),
                           "file": str(self.cfg.source) if self.cfg.source else None,
                           "settings": settings},
                "files_sha256": {n: file_sha256(f) if f.is_file() else None
                                 for n, f in files.items()},
                "detector": read_detector(self.root),
                "audio": self.audio_record(),
                "audit_report": self.audit_lines(state, show_groups=True),
                "export_utc": datetime.now(UTC).isoformat(timespec="seconds")}

    def audio_record(self) -> dict[str, object]:
        """The audio the marks belong to: the reader used for each file extension among the
        candidates, the sha256 of each candidate's clip file, and that the mean the readers
        remove is removed for display only (the files are not changed)."""
        from drosomark.protocol.provenance import file_sha256
        from drosomark.readers import reader_for

        paths = {k: self.clip_paths[k] for k in self.cands.keys}
        readers = {}
        for p in paths.values():
            ext = p.suffix.lower()
            if ext not in readers:
                r = reader_for(p)
                fn = getattr(r, "_fn", None)
                obj = fn if fn is not None else type(r)
                readers[ext] = f"{obj.__module__}.{obj.__qualname__}"
        return {"readers": dict(sorted(readers.items())),
                "mean_removed_for_display_only": True,
                "clips_sha256": {k: file_sha256(p) for k, p in paths.items()}}

    def export_table(self, state: ReviewState) -> pd.DataFrame:
        """The manifest an export writes (see `training.manifest_table`)."""
        covered, holding = self.clean_coverage(state)
        return tr.manifest_table(self.training_table(state), self.cands, self.schema,
                                 self.paths, covered, holding,
                                 self.cfg["export"]["keep_columns"])

    def export_training(self, out_dir: str | Path, state: ReviewState | None = None) -> Path:
        """Export what trains, with a manifest of every candidate and the export record (see
        `training.export_training`)."""
        state = state or self.state()
        return tr.export_training(self.paths, self.export_table(state), self.schema, out_dir,
                                  self.export_record(state))
