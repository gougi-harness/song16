"""演奏の暫定値（記譜仕様 §5.3）。強弱記号 → velocity、アーティキュレーション・スラー → gate。

演奏層（song-1.7）ができるまでの「楽譜をそのまま鳴らす」ための既定値。表の値はすべて仕様 §5.3 の
とおりで、仕様に無かったもの（1.x 互換の既定 velocity など）は README「D-50〜」に明記している。
"""
from __future__ import annotations

import math
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

from .ir import DynamicMark, Hairpin, Score
from .views import SoundingNote, Unfolded, unfold

F = Fraction

DYN_LEVELS = ["ppp", "pp", "p", "mp", "mf", "f", "ff", "fff"]
DYN_VELOCITY = {"ppp": 24, "pp": 36, "p": 50, "mp": 62, "mf": 74, "f": 88, "ff": 102, "fff": 114}
ACCENT_MARK_ADD = {"sf": 18, "fz": 18, "sfz": 22, "rfz": 14}
RFZ_CAP = 124
SFP_ADD = 18
ARTIC_ADD = {"accent": 10, "marcato": 16}  # 1.x の ! は accent
GHOST_ADD = -18  # 1.x の , と grid の .
ROLE_ADD = {"melody": 6, "accomp": -6, "inner": -4}  # 古典派モードだけ
DEFAULT_LEVEL_CLASSICAL = "mf"  # 強弱の指定が何も無いとき（古典派モード）
# 1.x・default モード（v0.3: 橋のレンダラ実装で確認した値。README D-61）
LEGACY_DYN_VELOCITY = {"pp": 48, "p": 60, "mp": 72, "mf": 84, "f": 98, "ff": 112,
                       "ppp": 36, "fff": 124}  # ppp・fff は橋に無い値。外挿（要確認）
LEGACY_ACCENT_ADD = 18  # 旋律トークンの !
LEGACY_GHOST_ADD = -20  # 旋律トークンの ,
# grid レーンの強弱（v0.4: 橋のレンダラ song_render.py で確認した実値。旋律トークンとは別。README D-79）
GRID_ACCENT_ADD = 15  # grid の X
GRID_GHOST_ADD = -25  # grid の .
LEGACY_CLAMP = (28, 124)
DEFAULT_LEVEL_LEGACY = "mf"  # 指定なし = mf 相当（84）
GATE = {"default": F(92, 100), "slur": F(1), "slur_last": F(85, 100), "staccato": F(1, 2),
        "staccatissimo": F(3, 10), "portato": F(3, 4), "tenuto": F(1)}
GATE_ARTIC_ORDER = ["staccatissimo", "staccato", "portato", "tenuto"]


def round_half_up(x) -> int:
    """有理数・実数を四捨五入（0.5 は切り上げ）。MIDI の tick と velocity の丸めに共通で使う。"""
    if isinstance(x, (Fraction, int)):
        return math.floor(F(x) + F(1, 2))
    return math.floor(x + 0.5)


class Performance:
    def __init__(self, score: Score, unf: Optional[Unfolded] = None):
        self.s = score
        self.unf = unf or unfold(score)
        self.classical = score.meta.get("mode") == "classical"
        self.dyn = DYN_VELOCITY if self.classical else LEGACY_DYN_VELOCITY
        self.events = {e.id: (p, v, e) for p, v in score.voices() for e in v.events}
        self._build_runs()
        self._collect_marks()
        self._slur_states()

    # ---------------------------------------------------------------- セクションの通過（run）
    def _build_runs(self):
        """展開後の小節列を「セクションの1回の通過」ごとに区切る。トラック単位の強弱は run の中だけ有効。"""
        self.runs: List[list] = []  # [start_u, end_u, section_id]
        self.inst_run: List[int] = []
        prev = None
        for inst in self.unf.instances:
            meas = self.s.measure(inst.m)
            sec = self.s.section(meas.section)
            if prev is None or meas.section != prev or inst.m == sec.measure_ms[0]:
                self.runs.append([inst.abs_u, inst.abs_u + meas.len, meas.section])
            else:
                self.runs[-1][1] = inst.abs_u + meas.len
            self.inst_run.append(len(self.runs) - 1)
            prev = meas.section

    def run_at(self, u) -> int:
        for k, (a, b, _) in enumerate(self.runs):
            if a <= u < b:
                return k
        return len(self.runs) - 1

    # ---------------------------------------------------------------- 記号の展開
    def _targets(self, scope) -> Tuple[str, List[str]]:
        if scope[0] == "voice":
            return "v", [scope[1]]
        if scope[0] == "part":
            return "g", [scope[1]]
        return "g", [p.id for p in self.s.parts]

    def _collect_marks(self):
        # g[part_id] / v[voice_id] = [(u, prio, run, value)] ・ hp_g / hp_v = [(u0, u1|None, run, Hairpin)]
        self.g: Dict[str, list] = {p.id: [] for p in self.s.parts}
        self.v: Dict[str, list] = {}
        self.hp_g: Dict[str, list] = {p.id: [] for p in self.s.parts}
        self.hp_v: Dict[str, list] = {}
        by_m: Dict[int, list] = {}
        for mk in self.s.marks:
            if isinstance(mk, DynamicMark):
                by_m.setdefault(mk.pos[0], []).append(mk)
            elif isinstance(mk, Hairpin):
                by_m.setdefault(mk.start[0], []).append(mk)
        for k, inst in enumerate(self.unf.instances):
            run = self.inst_run[k]
            for mk in by_m.get(inst.m, []):
                if mk.passes and inst.pass_no not in mk.passes:
                    continue
                kind, ids = self._targets(mk.scope)
                if isinstance(mk, DynamicMark):
                    occ = (inst.abs_u + mk.pos[1], 1, run, mk.value)
                    for i in ids:
                        (self.g if kind == "g" else self.v).setdefault(i, []).append(occ)
                else:
                    u0 = inst.abs_u + mk.start[1]
                    u1 = None
                    if mk.end is not None:
                        u1 = u0 + (self.s.abs_w(mk.end) - self.s.abs_w(mk.start))
                    for i in ids:
                        (self.hp_g if kind == "g" else self.hp_v).setdefault(i, []).append((u0, u1, run, mk))
        if not self.classical:
            # 1.x・default モード: セクション見出しの dyn= を、各通過の頭の強弱とみなす（README D-51）
            for r, (u0, _, sid) in enumerate(self.runs):
                lv = self.s.section(sid).legacy.get("dyn")
                if lv in self.dyn:
                    for p in self.s.parts:
                        self.g[p.id].append((u0, 0, r, lv))
        for d in (self.g, self.v):
            for lst in d.values():
                lst.sort(key=lambda x: (x[0], x[1]))
        for d in (self.hp_g, self.hp_v):
            for lst in d.values():
                lst.sort(key=lambda x: x[0])

    def _latest_level(self, lst, u, run=None):
        """u 以前で最後に地の強弱を決めた記号の velocity。fp/sfp は u より後で p として効く。"""
        best = None
        for ou, _, r, val in lst:
            if ou > u:
                break
            if run is not None and r != run:
                continue
            if val in self.dyn:
                best = F(self.dyn[val])
            elif val in ("fp", "sfp") and ou < u:
                best = F(self.dyn["p"])
        return best

    def _first_level_from(self, lst, u, run=None):
        for ou, _, r, val in lst:
            if ou >= u and (run is None or r == run) and val in self.dyn:
                return ou, F(self.dyn[val])
        return None

    def _fallback(self) -> Fraction:
        return F(self.dyn[DEFAULT_LEVEL_CLASSICAL if self.classical else DEFAULT_LEVEL_LEGACY])

    def base(self, u, part: str, voice: str, run: int) -> Fraction:
        b = self._latest_level(self.v.get(voice, []), u, run)
        if b is None:
            b = self._latest_level(self.g.get(part, []), u)
        return b if b is not None else self._fallback()

    def _target(self, end_u, part, voice, run):
        t = self._first_level_from(self.v.get(voice, []), end_u, run)
        if t is None:
            t = self._first_level_from(self.g.get(part, []), end_u)
        return t

    def _step_level(self, vel: Fraction, up: bool) -> Fraction:
        idx = min(range(len(DYN_LEVELS)), key=lambda i: abs(self.dyn[DYN_LEVELS[i]] - vel))
        idx = max(0, min(len(DYN_LEVELS) - 1, idx + (1 if up else -1)))
        return F(self.dyn[DYN_LEVELS[idx]])

    def _hairpin(self, u, part, voice, run) -> Optional[Fraction]:
        for lst, use_run in ((self.hp_v.get(voice, []), True), (self.hp_g.get(part, []), False)):
            for u0, u1, r, mk in lst:
                if use_run and r != run:
                    continue
                end = u1
                if end is None:  # 終点の無い文字表記: 次の強弱記号まで（無ければセクションの通過の終わり）
                    nxt = self._target(u0 + F(1, 10 ** 9), part, voice, run)
                    end = nxt[0] if nxt else self.runs[r][1]
                if not (u0 <= u < end) or end <= u0:
                    continue
                v0 = self.base(u0, part, voice, run)
                t = self._target(end, part, voice, run)
                v1 = t[1] if t else self._step_level(v0, mk.kind == "cresc")
                return v0 + (v1 - v0) * (F(u) - u0) / (end - u0)
        return None

    def _accents_at(self, u, part, voice, run):
        vals = [val for ou, _, r, val in self.v.get(voice, []) if ou == u and r == run]
        vals += [val for ou, _, r, val in self.g.get(part, []) if ou == u]
        return vals

    # ---------------------------------------------------------------- velocity
    def velocity(self, note: SoundingNote) -> int:
        p, v, e = self.events[note.src_event]
        u = note.onset_u
        run = self.run_at(u)
        x = self._hairpin(u, p.id, v.id, run)
        if x is None:
            x = self.base(u, p.id, v.id, run)
        cap = None
        for val in self._accents_at(u, p.id, v.id, run):
            if val in ACCENT_MARK_ADD:
                x += ACCENT_MARK_ADD[val]
                if val == "rfz":
                    cap = RFZ_CAP
            elif val == "fp":
                x = F(self.dyn["f"])
            elif val == "sfp":
                x += SFP_ADD
        grid = v.lane is not None  # grid: のレーンから作った声部
        for a in e.artic:
            if a == "accent" and grid:
                x += GRID_ACCENT_ADD
            elif a == "accent" and not self.classical:
                x += LEGACY_ACCENT_ADD
            else:
                x += ARTIC_ADD.get(a, 0)
        if "ghost" in e.flags:
            if grid:
                x += GRID_GHOST_ADD
            else:
                x += GHOST_ADD if self.classical else LEGACY_GHOST_ADD
        if self.classical:
            x += ROLE_ADD.get(v.role, 0)
        if cap is not None:
            x = min(x, F(cap))
        lo, hi = (1, 127) if self.classical else LEGACY_CLAMP
        return max(lo, min(hi, round_half_up(x)))

    # ---------------------------------------------------------------- gate
    def _slur_states(self):
        self.slur_state: Dict[str, Optional[str]] = {}
        for _, v in self.s.voices():
            open_ = 0
            for e in v.events:
                if e.kind == "grace":
                    continue
                before = open_
                open_ = max(0, open_ + len(e.slur_start) - len(e.slur_stop))
                if e.slur_stop and open_ == 0:
                    st = "slur_last"
                elif before > 0 or e.slur_start:
                    st = "slur"
                else:
                    st = None
                self.slur_state[e.id] = st

    def gate(self, event_id: str) -> Fraction:
        """書かれた音価に対する、実際に鳴らす長さの比。古典派モードだけ §5.3 の表を使い、
        1.x・default モードは 1（従来のレンダラと同じく音価いっぱい）。"""
        if not self.classical:
            return F(1)
        _, _, e = self.events[event_id]
        for a in GATE_ARTIC_ORDER:
            if a in e.artic:
                return GATE[a]
        st = self.slur_state.get(event_id)
        return GATE[st] if st else GATE["default"]
