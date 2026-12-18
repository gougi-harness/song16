"""派生ビュー（記譜仕様 §2.7）。IR を読むだけの関数群。

unfold / seams / tempo_map / sounding / slices / metric_weight を提供する。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

from .ir import Event, FermataMark, Caesura, Pitch, Score, TempoMark, TempoSpan, event_fermata_passes, in_pass

F = Fraction


# ------------------------------------------------------------------ 反復の展開
@dataclass
class MeasureInstance:
    m: int
    pass_no: int  # この小節が何回目に鳴るか（1始まり）
    rep_pass: int  # 反復の何周目か（volta の選択に使った値）
    abs_u: Fraction
    prev: Optional[Tuple[int, int]]


@dataclass
class Unfolded:
    instances: List[MeasureInstance]
    seams: List[Tuple[int, int, str]]
    overflow: bool = False

    @property
    def total(self) -> Fraction:
        if not self.instances:
            return F(0)
        return self.instances[-1].abs_u + self._last_len

    _last_len: Fraction = F(0)


def _volta_groups(score: Score) -> Dict[int, int]:
    out, secs, i = {}, score.sections, 0
    while i < len(secs):
        if secs[i].volta:
            j = i
            while j < len(secs) and secs[j].volta:
                j += 1
            mx = max(max(s.volta) for s in secs[i:j])
            for k in range(i, j):
                out[k] = mx
            i = j
        else:
            i += 1
    return out


def unfold(score: Score) -> Unfolded:
    secs = score.sections
    groups = _volta_groups(score)
    segno_idx = next((k for k, s in enumerate(secs) if s.segno), 0)
    coda_idx = next((k for k, s in enumerate(secs) if s.coda), None)
    limit = 8 * max(1, len(score.measures))
    out: List[MeasureInstance] = []
    seams: List[Tuple[int, int, str]] = []
    count: Dict[int, int] = {}
    i, active, rep_pass = 0, None, 1
    in_jump, jumped, jump_kind, jump_repeats = False, False, None, False
    pending = None
    abs_u = F(0)
    prev: Optional[Tuple[int, int]] = None
    last_len = F(0)
    overflow = False
    while i < len(secs):
        s = secs[i]
        repeats_ok = (not in_jump) or jump_repeats
        if s.volta:
            sel_pass = rep_pass if repeats_ok else groups.get(i, max(s.volta))
            if sel_pass not in s.volta:
                pending = pending or "volta"
                i += 1
                continue
        if repeats_ok and s.rep in ("start", "both") and active != i:
            active, rep_pass = i, 1
        for m in s.measure_ms:
            meas = score.measure(m)
            count[m] = count.get(m, 0) + 1
            if prev is not None and m != prev[0] + 1:
                seams.append((prev[0], m, pending or "jump"))
            pending = None
            out.append(MeasureInstance(m, count[m], rep_pass, abs_u, prev))
            abs_u += meas.len
            last_len = meas.len
            prev = (m, count[m])
            if len(out) > limit:
                overflow = True
                break
        if overflow:
            break
        if repeats_ok:
            implied_end = bool(s.volta) and max(s.volta) < groups.get(i, 0)
            if (s.rep in ("end", "both") or implied_end) and active is not None:
                times = groups[i] if s.volta else s.times
                if rep_pass < times:
                    rep_pass += 1
                    i = active
                    pending = "repeat_back"
                    continue
                active = None
        if in_jump and s.fine:
            break
        if in_jump and s.tocoda and jump_kind == "ds_coda" and coda_idx is not None:
            i = coda_idx
            pending = "jump"
            continue
        if s.jump and not jumped:
            jumped, in_jump, jump_kind, jump_repeats = True, True, s.jump, s.jump_repeats
            i = 0 if s.jump.startswith("dc") else segno_idx
            active, rep_pass = None, 1
            pending = "jump"
            continue
        i += 1
    u = Unfolded(out, seams, overflow)
    u._last_len = last_len
    return u


def seams(score: Score) -> List[Tuple[int, int, str]]:
    return unfold(score).seams


# ------------------------------------------------------------------ 拍の重み
_GRIDS = {
    (2, 4): [(F(2), 0), (F(1), 1), (F(1, 2), 2), (F(1, 4), 3), (F(1, 8), 4)],
    (3, 4): [(F(3), 0), (F(1), 2), (F(1, 2), 3), (F(1, 4), 4)],
    (4, 4): [(F(4), 0), (F(2), 1), (F(1), 2), (F(1, 2), 3), (F(1, 4), 4)],
    (2, 2): [(F(4), 0), (F(2), 1), (F(1), 2), (F(1, 2), 3), (F(1, 4), 4)],
    (3, 8): [(F(3, 2), 0), (F(1, 2), 2), (F(1, 4), 3), (F(1, 8), 4)],
    (6, 8): [(F(3), 0), (F(3, 2), 1), (F(1, 2), 2), (F(1, 4), 3), (F(1, 8), 4)],
    (9, 8): [(F(9, 2), 0), (F(3, 2), 1), (F(1, 2), 2), (F(1, 4), 3), (F(1, 8), 4)],
    (12, 8): [(F(6), 0), (F(3, 2), 1), (F(1, 2), 2), (F(1, 4), 3), (F(1, 8), 4)],
}


def metric_weight(ts: Tuple[int, int], off_in_full_bar: Fraction) -> int:
    """0 が最も強い（§2.7.6）。どの格子にも乗らない位置（連符の内部など）は 5。"""
    n, d = ts
    grid = _GRIDS.get(ts)
    if grid is None:
        bar, beat = F(4 * n, d), F(4, d)
        grid = [(bar, 0), (beat, 2), (beat / 2, 3), (beat / 4, 4), (beat / 8, 5)]
    x = F(off_in_full_bar)
    if x == 0:
        return 0
    for size, w in grid:
        if (x / size).denominator == 1:
            return w
    return 5


# ------------------------------------------------------------------ テンポマップ
DEGREE = {"rit": {"poco": F(9, 10), "normal": F(8, 10), "molto": F(65, 100)},
          "rall": {"poco": F(9, 10), "normal": F(8, 10), "molto": F(65, 100)},
          "accel": {"poco": F(107, 100), "normal": F(115, 100), "molto": F(130, 100)}}
FERMATA_FACTOR = {"normal": F(2), "short": F(3, 2), "long": F(3)}


class TempoMap:
    """展開後の ql → 秒（§2.7.4）。区間ごとに一定か線形。フェルマータ・caesura の挿入を含む。"""

    def __init__(self, segs, inserts, total_u):
        self.segs = segs  # [(u0, u1, b0, b1)]（4分音符換算 BPM）
        # [(挿入点 u, 秒, 種類 "fermata"|"caesura"|"breath", 吸収区間の始まり u)]
        # 挿入点より後に始まる音は、挿入した時間だけ遅れる。MIDI のテンポイベントでは
        # [吸収区間の始まり, 挿入点) のテンポを下げて同じ時間を表す（midi.py）
        self.inserts = sorted(inserts)
        self.total_u = total_u

    @staticmethod
    def _seg_sec(u0, u1, b0, b1) -> float:
        L = float(u1 - u0)
        if L <= 0:
            return 0.0
        b0f, b1f = float(b0), float(b1)
        if abs(b1f - b0f) < 1e-12:
            return 60.0 * L / b0f
        return 60.0 * L / (b1f - b0f) * math.log(b1f / b0f)

    def bpm_at(self, u) -> float:
        for u0, u1, b0, b1 in self.segs:
            if u0 <= u < u1 or (u == u1 == self.total_u):
                if u1 == u0:
                    return float(b0)
                return float(b0) + (float(b1) - float(b0)) * float((u - u0) / (u1 - u0))
        return float(self.segs[-1][3]) if self.segs else 120.0

    def _base_sec(self, u) -> float:
        t = 0.0
        for u0, u1, b0, b1 in self.segs:
            if u <= u0:
                break
            if u >= u1:
                t += self._seg_sec(u0, u1, b0, b1)
            else:
                bu = b0 + (b1 - b0) * (u - u0) / (u1 - u0)
                t += self._seg_sec(u0, u, b0, bu)
        return t

    def sec_off(self, u) -> float:
        """音の終わりの時刻。挿入点ちょうどで終わる音は、フェルマータなら伸ばし（挿入を含める）、
        caesura・breath なら挿入の前で切る（記譜仕様 §5.2）。"""
        t = self._base_sec(u)
        for iu, extra, kind, _ in self.inserts:
            if iu < u or (iu == u and kind == "fermata"):
                t += extra
        return t

    def sec(self, u) -> float:
        t = 0.0
        for u0, u1, b0, b1 in self.segs:
            if u <= u0:
                break
            if u >= u1:
                t += self._seg_sec(u0, u1, b0, b1)
            else:
                bu = b0 + (b1 - b0) * (u - u0) / (u1 - u0)
                t += self._seg_sec(u0, u, b0, bu)
        for iu, extra, _, _ in self.inserts:
            if iu <= u:
                t += extra
        return t

    @property
    def duration_sec(self) -> float:
        return self.sec(self.total_u) + sum(e for iu, e, _, _ in self.inserts if iu > self.total_u)


def tempo_map(score: Score, unf: Optional[Unfolded] = None) -> TempoMap:
    unf = unf or unfold(score)
    insts = unf.instances
    total_u = unf.total
    init = F(score.meta.get("initial_tempo") or 120)
    by_m: Dict[int, list] = {}
    for mk in score.marks:
        if isinstance(mk, (TempoMark, TempoSpan)):
            pos = mk.pos if isinstance(mk, TempoMark) else mk.start
            by_m.setdefault(pos[0], []).append(mk)
    events = []  # (u, order, kind, data)
    for inst in insts:
        for mk in by_m.get(inst.m, []):
            if not in_pass(mk, inst.pass_no):  # v0.7: pass= の通過だけ
                continue
            if isinstance(mk, TempoMark):
                events.append((inst.abs_u + mk.pos[1], 0, "set", mk.effective_qbpm or init))
            else:
                length = score.abs_w(mk.end) - score.abs_w(mk.start)
                u = inst.abs_u + mk.start[1]
                events.append((u, 1, "ramp", (u + length, mk)))
    events.sort(key=lambda x: (x[0], x[1]))
    segs = []
    state = {"pos": F(0), "b": init, "ramp": None}

    def interp(r, u):
        u0, u1, b0, b1 = r
        return b0 + (b1 - b0) * (u - u0) / (u1 - u0)

    def advance(u):
        while state["pos"] < u:
            r = state["ramp"]
            p = state["pos"]
            if r is not None and r[0] <= p < r[1]:
                e = min(u, r[1])
                segs.append((p, e, interp(r, p), interp(r, e)))
                state["pos"] = e
                if e >= r[1]:
                    state["b"], state["ramp"] = r[3], None
            else:
                segs.append((p, u, state["b"], state["b"]))
                state["pos"] = u

    for u, _, kind, data in events:
        advance(u)
        if kind == "set":
            if state["ramp"] is not None:
                state["ramp"] = None
            state["b"] = F(data)
        else:
            end_u, sp = data
            b0 = state["b"]
            target = sp.target_bpm if sp.target_bpm else b0 * DEGREE[sp.kind][sp.degree]
            state["ramp"] = (u, end_u, b0, target)
    advance(total_u)
    if not segs:
        segs = [(F(0), total_u, init, init)]
    tm = TempoMap(segs, [], total_u)
    # フェルマータ・caesura
    inserts = []
    ferm_pos: Dict[Tuple[int, Fraction], str] = {}
    ferm_passes: Dict[Tuple[int, Fraction], Optional[set]] = {}
    for _, v in score.voices():
        for e in v.events:
            if e.fermata and e.kind != "grace":
                key = (e.m, e.off)
                ferm_pos.setdefault(key, e.fermata)
                ps = event_fermata_passes(e)
                # 同じ位置に通過の制限の無いフェルマータ（@fer など）があれば、すべての通過で効かせる
                if key not in ferm_passes:
                    ferm_passes[key] = ps
                elif ps is None or ferm_passes[key] is None:
                    ferm_passes[key] = None
                else:
                    ferm_passes[key] = ferm_passes[key] | ps
    caes = [mk for mk in score.marks if isinstance(mk, Caesura)]
    last_m = insts[-1].m if insts else None
    for k, inst in enumerate(insts):
        meas = score.measure(inst.m)
        for (m, off), shape in ferm_pos.items():
            if m != inst.m:
                continue
            fp = ferm_passes.get((m, off))
            if fp and inst.pass_no not in fp:
                continue
            durs = [e.dur for _, v in score.voices() for e in score.events_in(v, m)
                    if e.kind != "grace" and e.off == off]
            shortest = min(durs) if durs else meas.beat_len
            factor = FERMATA_FACTOR[shape]
            if k == len(insts) - 1 and shape == "normal":
                factor = F(5, 2)
            u = inst.abs_u + off
            extra = float((factor - 1) * shortest) * 60.0 / tm.bpm_at(u)
            inserts.append((inst.abs_u + off + shortest, extra, "fermata", inst.abs_u + off))
        for c in caes:
            if c.pos[0] == inst.m and in_pass(c, inst.pass_no):
                beats = F(1, 2) if c.kind == "caesura" else F(1, 4)
                u = inst.abs_u + c.pos[1]
                inserts.append((u, float(beats * meas.beat_len) * 60.0 / tm.bpm_at(u), c.kind,
                                max(F(0), u - F(1, 4))))
    tm.inserts = sorted(inserts)
    return tm


# ------------------------------------------------------------------ 鳴る音
@dataclass
class SoundingNote:
    id: str
    src_event: str
    src_head: str
    pass_no: int
    onset_u: Fraction
    dur_u: Fraction
    midi: int
    part: str
    staff: int
    voice: str
    struck: bool = True
    flags: set = field(default_factory=set)
    # タイの連鎖の最後のイベント（音を離す位置。gate は最後の区間に掛ける）
    last_event: str = ""
    last_onset_u: Fraction = F(0)
    last_dur: Fraction = F(0)


def sounding(score: Score, unf: Optional[Unfolded] = None, merge_ties: bool = True) -> List[SoundingNote]:
    """反復を展開した鳴る音。タイの連鎖を1音に結合する。装飾記号の実音化はしない（段0の範囲外）。
    装飾音（grace）は含めない。"""
    unf = unf or unfold(score)
    out: List[SoundingNote] = []
    for p, v in score.voices():
        open_: Dict[int, SoundingNote] = {}
        for inst in unf.instances:
            for e in score.events_in(v, inst.m):
                if e.kind != "note":
                    continue
                on = inst.abs_u + e.off
                for h in e.heads:
                    prev = open_.get(h.pitch.midi)
                    if merge_ties and h.tie_stop and prev is not None and prev.onset_u + prev.dur_u == on:
                        prev.dur_u += e.dur
                        prev.last_event, prev.last_onset_u, prev.last_dur = e.id, on, e.dur
                    else:
                        # タイの受け側でも、つながる先が無ければ（反復の1回目など）打鍵として扱う
                        sn = SoundingNote(f"{h.id}@p{inst.pass_no}", e.id, h.id, inst.pass_no, on,
                                          e.dur, h.pitch.midi, p.id, v.staff, v.id,
                                          struck=True, flags=set(e.flags),
                                          last_event=e.id, last_onset_u=on, last_dur=e.dur)
                        out.append(sn)
                        open_[h.pitch.midi] = sn
    out.sort(key=lambda s: (s.onset_u, s.midi))
    return out


# ------------------------------------------------------------------ slice
@dataclass
class VoiceState:
    heads: List[Pitch]
    onset: bool
    tied_in: bool
    event_id: Optional[str]


@dataclass
class Slice:
    pos: Tuple[int, Fraction]
    abs_w: Fraction
    dur: Fraction
    weight: int
    voices: Dict[str, VoiceState]
    harm: object = None
    key_sig: Tuple[int, str] = (0, "major")


def slices(score: Score, part: Optional[str] = None, include_grace: bool = False) -> List[Slice]:
    from .ir import HarmonyAnn
    harms = sorted([a for a in score.annotations if isinstance(a, HarmonyAnn)],
                   key=lambda a: score.abs_w(a.pos))
    voices = [(p, v) for p, v in score.voices() if part is None or p.id == part]
    out: List[Slice] = []
    abs_t = F(0)
    hi = 0
    cur_h = None
    for meas in score.measures:
        evs = {v.id: [e for e in score.events_in(v, meas.m)
                      if include_grace or e.kind != "grace"] for _, v in voices}
        offs = sorted({e.off for lst in evs.values() for e in lst if e.kind != "grace"} | {F(0)})
        for k, off in enumerate(offs):
            nxt = offs[k + 1] if k + 1 < len(offs) else meas.len
            a = abs_t + off
            while hi < len(harms) and score.abs_w(harms[hi].pos) <= a:
                cur_h = harms[hi]
                hi += 1
            vs = {}
            for _, v in voices:
                st = VoiceState([], False, False, None)
                for e in evs[v.id]:
                    if e.kind == "grace":
                        continue
                    if e.off <= off < e.end:
                        if e.kind == "note":
                            st.heads = [h.pitch for h in e.heads]
                            st.onset = e.off == off
                            st.tied_in = st.onset and all(h.tie_stop for h in e.heads)
                        st.event_id = e.id
                        break
                vs[v.id] = st
            out.append(Slice((meas.m, off), a, nxt - off,
                             metric_weight(meas.ts, off + meas.pad_left), vs, cur_h, meas.key))
        abs_t += meas.len
    return out
