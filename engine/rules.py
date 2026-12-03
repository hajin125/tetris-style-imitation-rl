"""Versioned replay rules. Values absent from a replay use v19 defaults."""
from dataclasses import dataclass


@dataclass(frozen=True)
class GameRules:
    spinbonuses: str = "T-spins"
    combo_mode: str = "multiplier"
    b2b_mode: str = "fixed"
    allclear_garbage: int = 10
    allclear_b2b: int = 0
    allclear_b2b_sends: bool = False
    allclear_b2b_dupes: bool = True
    b2bcharge_at: int = 4
    b2bcharge_base: int = 0
    garbagespecialbonus: bool = False
    allow180: bool = True
    clutch: bool = True
    garbagecap: int = 8
    garbageblocking: str = "combo blocking"
    openerphase: int = 0
    garbageare: float = 5.0
    garbagearebump: float = 12.0
    garbagespeed: float = 20.0
    garbagemultiplier: float = 1.0
    cancelmultiplier: float = 1.0

    @classmethod
    def from_options(cls, options):
        return cls(
            spinbonuses=options.get("spinbonuses", "T-spins"),
            combo_mode=options.get("combotable", "multiplier"),
            b2b_mode="charging" if options.get("b2bcharging", False) else
                     "chaining" if options.get("b2bchaining", False) else "fixed",
            **{k: options[k] for k in cls.__dataclass_fields__
               if k in options and k not in {"spinbonuses", "combo_mode", "b2b_mode"}}
        )
