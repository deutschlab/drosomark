"""What a review decision and a spot-check verdict can be, derived from the label classes.

A decision is about one whole clip:

- `accept`: the marks on screen are written. Classes with marks are `accepted`; every other class
  was checked and found absent. `hand` lists the accepted classes whose marks the reviewer placed
  or moved, so that scoring a detector against them is not scoring it against itself.
- `reject`: no class is present. The clip trains as a negative example.
- `uncertain`: left out of training. Nothing is written and nothing is claimed.

A verdict judges one decided clip in the spot-check: `good`, `not_song`, `missed_<class>` for any
class, and `<class>_off` for a class the clip carries marks of (a point off its event, or an
interval whose edges are off). A rejected clip is judged only for missed classes. `skip` records
a clip that could not be shown; it is not a verdict and never keeps a clip out of training, and
the spot-check counts it as wrong.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from drosomark.schema import LabelSchema

ACCEPT, REJECT, UNCERTAIN = "accept", "reject", "uncertain"
DECISIONS = (ACCEPT, REJECT, UNCERTAIN)
GOOD, NOT_SONG, SKIP = "good", "not_song", "skip"
SEP = "|"


def missed(name: str) -> str:
    """The verdict that a class was present and not marked."""
    return f"missed_{name}"


def off(name: str) -> str:
    """The verdict that a class's marks are misplaced."""
    return f"{name}_off"


def join(names: Iterable[str]) -> str:
    return SEP.join(names)


def split(cell: object) -> tuple[str, ...]:
    text = "" if cell is None else str(cell)
    return tuple(p for p in text.split(SEP) if p)


@dataclass(frozen=True)
class Decision:
    """One clip's decision. `accepted` and `hand` are class names in schema order."""

    kind: str
    accepted: tuple[str, ...] = ()
    hand: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in DECISIONS:
            raise ValueError(f"unknown decision {self.kind!r}; a decision is one of "
                             f"{list(DECISIONS)}")
        if self.kind == ACCEPT and not self.accepted:
            raise ValueError("an accept needs at least one class with marks; a clip with none "
                             "is a reject")
        if self.kind != ACCEPT and (self.accepted or self.hand):
            raise ValueError(f"a {self.kind} carries no classes, got accepted {self.accepted} "
                             f"and hand {self.hand}")
        extra = set(self.hand) - set(self.accepted)
        if extra:
            raise ValueError(f"hand-placed classes {sorted(extra)} are not among the accepted "
                             f"{list(self.accepted)}")

    def examined(self, schema: LabelSchema) -> tuple[str, ...]:
        """The classes this decision makes a claim about: all of them, except for uncertain."""
        return () if self.kind == UNCERTAIN else schema.names

    def absent(self, schema: LabelSchema) -> tuple[str, ...]:
        """The classes checked and found absent."""
        return tuple(c for c in self.examined(schema) if c not in self.accepted)

    def label(self) -> str:
        """The decision in plain words, such as `Accept: pulse, sine`."""
        if self.kind == ACCEPT:
            return "Accept: " + ", ".join(self.accepted)
        return {REJECT: "Reject: no song", UNCERTAIN: "Uncertain: left out"}[self.kind]


def decision_from(kind: str, accepted: Iterable[str], hand: Iterable[str],
                  schema: LabelSchema) -> Decision:
    """A Decision with its classes checked against `schema` and put in schema order."""
    acc, hd = set(accepted), set(hand)
    unknown = sorted((acc | hd) - set(schema.names))
    if unknown:
        raise ValueError(f"class name(s) {unknown} are not in {list(schema.names)}")
    order = schema.names
    return Decision(str(kind), tuple(c for c in order if c in acc),
                    tuple(c for c in order if c in hd))


def decision_from_row(row: Mapping, schema: LabelSchema) -> Decision:
    """The Decision a ledger row records, refused when it names an unknown decision or class."""
    return decision_from(str(row["decision"]), split(row.get("accepted")), split(row.get("hand")),
                         schema)


def verdict_vocabulary(schema: LabelSchema) -> dict[str, str]:
    """Every verdict this schema allows, with a short button label, in the order they are shown.

    Refused when two generated verdicts are spelt the same, as the classes `missed` and `off`
    would make `missed_off` twice.
    """
    out = {GOOD: "✓ Good", NOT_SONG: "✗ Not song"}
    for c in schema.classes:
        out[off(c.name)] = f"{c.name} off" if c.kind == "point" else f"{c.name} edges"
    for c in schema.classes:
        out[missed(c.name)] = f"missed {c.name}"
    if len(out) != 2 + 2 * len(schema.classes):
        raise ValueError(f"the classes {list(schema.names)} give two verdicts the same name; "
                         "rename a class so `missed_<name>` and `<name>_off` stay distinct")
    return out


def verdict_help(verdict: str, schema: LabelSchema) -> str:
    """What a verdict says, in one sentence."""
    if verdict == GOOD:
        return "the marks are right, and nothing was missed"
    if verdict == NOT_SONG:
        return "the marked events are not song"
    if verdict == SKIP:
        return "the clip could not be shown"
    for c in schema.classes:
        if verdict == missed(c.name):
            return f"a {c.name} is present and not marked"
        if verdict == off(c.name):
            return (f"{c.name} marks are off their events" if c.kind == "point"
                    else f"{c.name} edges are off")
    raise ValueError(f"unknown verdict {verdict!r}")


def verdicts_for(decision: Decision, schema: LabelSchema) -> list[str]:
    """The verdicts offered on a clip with this decision, in order."""
    if decision.kind == UNCERTAIN:
        return []
    if decision.kind == REJECT:
        return [GOOD] + [missed(c) for c in schema.names]
    return ([GOOD, NOT_SONG] + [off(c) for c in decision.accepted]
            + [missed(c) for c in schema.names])


def contaminates(verdict: str, decision: Decision) -> bool:
    """Whether a verdict means the clip would teach something wrong.

    On an accept every verdict but `good` does. On a reject only a missed class does: `not_song`
    agrees with a reject, and there are no marks to be off.
    """
    if verdict in (GOOD, SKIP):
        return False
    if decision.kind == REJECT:
        return verdict.startswith("missed_")
    return decision.kind == ACCEPT


def check_verdict(verdict: str, decision: Decision, schema: LabelSchema) -> None:
    """Refuse a verdict that does not apply to this decision."""
    if verdict == SKIP:
        return
    allowed = verdicts_for(decision, schema)
    if verdict not in allowed:
        raise ValueError(f"verdict {verdict!r} does not apply to a clip decided "
                         f"{decision.label()!r}; the verdicts are {allowed}")
