"""Label classes: what an annotator can mark.

A class is either a POINT (one sample, such as a pulse) or an INTERVAL (a start and a stop, such as
a sine bout). The tools never assume which classes exist; they read them from the configuration.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

Kind = Literal["point", "interval"]
_NAME = re.compile(r"^[a-z][a-z0-9_]{0,31}$")


@dataclass(frozen=True)
class LabelClass:
    """One markable class.

    `name` is what the annotation file stores. `hotkey` switches the tool into marking this class,
    `span_s` is the fixed view width while marking it, and `colour` draws its marks.
    """

    name: str
    kind: Kind
    hotkey: str
    span_s: float
    colour: str

    def __post_init__(self) -> None:
        if not _NAME.match(self.name):
            raise ValueError(f"class name {self.name!r}: use lower case letters, digits and _, "
                             "starting with a letter (it is written into every annotation file)")
        if self.kind not in ("point", "interval"):
            raise ValueError(f"class {self.name!r}: kind must be 'point' or 'interval', "
                             f"got {self.kind!r}")
        if len(self.hotkey) != 1 or not self.hotkey.isalpha():
            raise ValueError(f"class {self.name!r}: hotkey must be one letter, got {self.hotkey!r}")
        if not self.span_s > 0:
            raise ValueError(f"class {self.name!r}: span_s must be positive, got {self.span_s}")


@dataclass(frozen=True)
class LabelSchema:
    """The ordered set of classes a project marks. Names and hotkeys are unique."""

    classes: tuple[LabelClass, ...]

    def __post_init__(self) -> None:
        if not self.classes:
            raise ValueError("a label schema needs at least one class")
        names = [c.name for c in self.classes]
        if len(set(names)) != len(names):
            raise ValueError(f"class names must be unique, got {names}")
        keys = [c.hotkey.lower() for c in self.classes]
        if len(set(keys)) != len(keys):
            raise ValueError(f"class hotkeys must be unique, got {keys}")

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.classes)

    @property
    def points(self) -> tuple[LabelClass, ...]:
        return tuple(c for c in self.classes if c.kind == "point")

    @property
    def intervals(self) -> tuple[LabelClass, ...]:
        return tuple(c for c in self.classes if c.kind == "interval")

    def get(self, name: str) -> LabelClass:
        for c in self.classes:
            if c.name == name:
                return c
        raise KeyError(f"no label class {name!r}; this project marks {list(self.names)}")

    @classmethod
    def from_config(cls, entries: list[dict]) -> LabelSchema:
        """Build from the `classes:` list of the configuration."""
        if not isinstance(entries, list):
            raise TypeError("`classes` must be a list of {name, kind, hotkey, span_s, colour}")
        out = []
        for i, e in enumerate(entries):
            missing = {"name", "kind", "hotkey", "span_s", "colour"} - set(e)
            if missing:
                raise ValueError(f"classes[{i}] is missing {sorted(missing)}")
            out.append(LabelClass(name=str(e["name"]), kind=e["kind"], hotkey=str(e["hotkey"]),
                                  span_s=float(e["span_s"]), colour=str(e["colour"])))
        return cls(tuple(out))
