"""パートの種別（kind）と合奏の判定（v1.0、B3・B4・B1）。

- kind は part: 行の `kind=` で宣言する。書かなければ音源（source）から推定する（02a §3.1）。
- 合奏の楽譜（ensemble）とは、打楽器でなく声部を持つパートが2つ以上ある古典派モードの楽譜。B1〜B3 の
  新しい処理はすべて合奏の楽譜だけで動く（ピアノ独奏・default モードの楽譜の診断を変えないため。D-1002）。
"""
from __future__ import annotations

import re
from typing import Optional

KINDS = ("keyboard", "bowed", "plucked", "wind", "voice", "perc", "other")
# parser.PIANO_SOURCES（salamander・piano・keystation・grand）を必ず含める（ピアノと判定していた音源の kind を変えない）
KEYBOARD_SOURCES = {"salamander", "piano", "keystation", "grand", "harpsichord", "celesta", "organ", "cembalo"}

# 実音の既定の音域（02a §3.3。未校正）。part: に range= を書けばそちらを使う。音名は song16 の綴り（C4 が中央のド）
BOWED_RANGES = {40: ("G3", "E7"), 41: ("C3", "E6"), 42: ("C2", "A5"), 43: ("E1", "G4"),
                44: ("E1", "E7"), 48: ("E1", "E7"), 49: ("E1", "E7")}


def infer_kind(source: str, percussion: bool = False) -> str:
    if percussion:
        return "perc"
    s = (source or "").lower()
    if s in KEYBOARD_SOURCES or s.split(":")[0] in KEYBOARD_SOURCES:
        return "keyboard"
    m = re.fullmatch(r"gm:(\d+)", s)
    if not m:
        return "other"
    n = int(m.group(1))
    if 0 <= n <= 7 or 16 <= n <= 23:
        return "keyboard"
    if 40 <= n <= 44 or 48 <= n <= 49:
        return "bowed"
    if 24 <= n <= 31 or n in (45, 46):
        return "plucked"
    if 56 <= n <= 79:
        return "wind"
    if 52 <= n <= 54:
        return "voice"
    return "other"


def part_kind(part) -> str:
    k = getattr(part, "kind", None)
    return k if k else infer_kind(part.source, part.percussion)


def gm_program(part) -> Optional[int]:
    m = re.fullmatch(r"gm:(\d+)", (part.source or "").lower())
    return int(m.group(1)) if m else None


def default_range_names(part):
    """kind の既定の音域（実音）。bowed だけ。無ければ None。"""
    if part_kind(part) != "bowed":
        return None
    return BOWED_RANGES.get(gm_program(part) if gm_program(part) is not None else -1)


def pitched_parts(score) -> list:
    return [p for p in score.parts if not p.percussion and p.voices]


def is_ensemble(score, mode: Optional[str] = None) -> bool:
    if mode is not None and mode != "classical":
        return False
    return len(pitched_parts(score)) >= 2


def voice_part(score, vid: str):
    base = (vid or "").split("#")[0]
    for p, v in score.voices():
        if v.id == base:
            return p
    return None


def solo_part(score):
    """協奏曲の独奏パート: 最初の keyboard のパート（無ければ最初のパート）。"""
    ps = pitched_parts(score)
    for p in ps:
        if part_kind(p) == "keyboard":
            return p
    return ps[0] if ps else None
