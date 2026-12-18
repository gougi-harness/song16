"""演奏層の前計算（P1 と、各段が共有する楽譜の情報）。すべて「反復を展開した位置 u」で持つ。"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

from ..ir import CadenceAnn, Score
from ..views import SoundingNote, metric_weight, sounding, unfold

F = Fraction


@dataclass
class USpan:
    """展開した和声区間。"""
    u0: Fraction
    u1: Fraction
    span: object  # views4.HarmSpan
    section: str
    blocked: bool = False

    @property
    def chord(self):
        return self.span.chord if self.span is not None else None


@dataclass
class UPhrase:
    u0: Fraction
    u1: Fraction
    section: str
    bars: Tuple[int, int]
    type: str = "free"
    cad: Optional[dict] = None
    breath: Optional[str] = None
    peak_u: Optional[Fraction] = None
    arch: Optional[str] = None
    inferred: bool = False


@dataclass
class UCad:
    u: Fraction
    ctype: str
    rit_kind: str  # PAC|IAC|HC|DC|section_PAC|final_PAC|（その他は規則なし）
    section: str
    src: str  # text|plan


class Context:
    def __init__(self, score: Score, blocked: Optional[set] = None, analysis=None):
        self.s = score
        self.unf = unfold(score)
        self.insts = self.unf.instances
        self.total_u = self.unf.total
        self.inst_of_m: Dict[int, List[int]] = {}
        for k, inst in enumerate(self.insts):
            self.inst_of_m.setdefault(inst.m, []).append(k)
        self.events = {e.id: (p, v, e) for p, v in score.voices() for e in v.events}
        self.voice_obj = {v.id: v for _, v in score.voices()}
        self.part_of_voice = {v.id: p.id for p, v in score.voices()}
        # P1: 反復を展開し、タイを結合し、drop を除く
        self.dropped: List[str] = []
        self.notes: List[SoundingNote] = self._sounding()
        self.melody_voices = self._melody_voices()
        self.analysis = analysis
        self.blocked = set(blocked or ())
        self.uspans: List[USpan] = self._uspans()
        self.seams = self._seams()

    # ------------------------------------------------------------ P1
    def _sounding(self) -> List[SoundingNote]:
        sc = self.s
        drops = [ev for ev in sc.arrangement if ev.kind == "drop"]
        evpos = {e.id: (e.m, e.off) for _, v in sc.voices() for e in v.events}
        out = []
        for sn in sounding(sc, self.unf):
            if drops:
                from ..lint.arrangement import base_track, drop_covers
                if any(drop_covers(sc, ev, base_track(sn.voice), evpos[sn.src_event], sn.pass_no) for ev in drops):
                    self.dropped.append(sn.id)
                    continue
            out.append(sn)
        return out

    def _melody_voices(self) -> set:
        mel = {v.id for p, v in self.s.voices() if not p.percussion and v.role == "melody"}
        if mel:
            return mel
        for p in self.s.parts:
            if p.percussion:
                continue
            cand = [v for v in p.voices if v.staff == 1 and v.voice == 1] or list(p.voices)
            if cand:
                return {cand[0].id}
        return set()

    # ------------------------------------------------------------ 位置
    def inst_at(self, u) -> int:
        lo, hi = 0, len(self.insts) - 1
        u = F(u)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.insts[mid].abs_u <= u:
                lo = mid
            else:
                hi = mid - 1
        return lo

    def measure_at(self, u):
        return self.s.measure(self.insts[self.inst_at(u)].m) if self.insts else None

    def section_at(self, u) -> Optional[str]:
        m = self.measure_at(u)
        return m.section if m else None

    def beat_len(self, u) -> Fraction:
        """骨格の拍（2/4・3/4・4/4 は4分、2/2 は2分、複合拍子は付点4分。lint views4 と同じ）。"""
        meas = self.measure_at(u)
        if meas is None:
            return F(1)
        n, d = meas.ts
        if (n, d) == (2, 2):
            return F(2)
        if d == 8 and n % 3 == 0 and n > 3:
            return F(3, 2)
        return F(4, d)

    def weight(self, u) -> int:
        k = self.inst_at(u)
        inst = self.insts[k]
        meas = self.s.measure(inst.m)
        return metric_weight(meas.ts, F(u) - inst.abs_u + meas.pad_left)

    def written_to_u(self, pos) -> List[Fraction]:
        m, off = pos
        return [self.insts[k].abs_u + F(off) for k in self.inst_of_m.get(m, [])]

    def u_measure_end(self, k: int) -> Fraction:
        inst = self.insts[k]
        return inst.abs_u + self.s.measure(inst.m).len

    # ------------------------------------------------------------ 和声区間
    def _uspans(self) -> List[USpan]:
        a = self.analysis
        if a is None or not getattr(a, "spans", None):
            return []
        tl = a.tl
        out: List[USpan] = []
        for k, inst in enumerate(self.insts):
            m0 = tl.mstart[inst.m]
            m1 = m0 + self.s.measure(inst.m).len
            for sp in a.spans:
                if sp.end <= m0 or sp.start >= m1:
                    continue
                u0 = inst.abs_u + (max(sp.start, m0) - m0)
                u1 = inst.abs_u + (min(sp.end, m1) - m0)
                if out and out[-1].span is sp and out[-1].u1 == u0:
                    out[-1].u1 = u1
                    continue
                out.append(USpan(u0, u1, sp, sp.section, sp.section in self.blocked))
        return out

    def uspan_at(self, u) -> Optional[USpan]:
        for s in self.uspans:
            if s.u0 <= u < s.u1:
                return s
        return None

    # ------------------------------------------------------------ 継ぎ目
    def _seams(self) -> List[Fraction]:
        out = []
        for k in range(1, len(self.insts)):
            if self.insts[k].m != self.insts[k - 1].m + 1:
                out.append(self.insts[k].abs_u)
        for k, inst in enumerate(self.insts[:-1]):
            sec = self.s.section(self.s.measure(inst.m).section)
            if sec and sec.bar == "double" and inst.m == sec.measure_ms[-1]:
                u = self.u_measure_end(k)
                if u not in out:
                    out.append(u)
        return sorted(out)

    # ------------------------------------------------------------ フレーズ
    def phrases(self) -> List[UPhrase]:
        sc = self.s
        plan = sc.plan or {}
        planned: Dict[str, list] = {}
        for ps in plan.get("sections", []) or []:
            if ps.get("phrases"):
                planned[ps["id"]] = ps["phrases"]
        cad_ms = {a.pos[0] for a in sc.annotations if isinstance(a, CadenceAnn)}
        written: List[dict] = []
        for sec in sc.sections:
            if sec.id in planned:
                for ph in planned[sec.id]:
                    written.append({"sec": sec, "bars": tuple(ph["bars"]), "type": ph.get("type") or "free",
                                    "cad": ph.get("cad"), "breath": ph.get("breath"), "peak": ph.get("peak"),
                                    "arch": ph.get("arch"), "inferred": False})
                continue
            bars = [sc.measure(m).bar for m in sec.measure_ms]
            chunks, cur = [], []
            for m, b in zip(sec.measure_ms, bars):
                cur.append(b)
                if m in cad_ms:
                    chunks.append(cur)
                    cur = []
            if cur:
                if cad_ms & set(sec.measure_ms):
                    chunks.append(cur)
                else:
                    chunks = []
                    for i in range(0, len(bars), 4):
                        chunks.append(bars[i:i + 4])
            for ch in chunks:
                written.append({"sec": sec, "bars": (ch[0], ch[-1]), "type": "free", "cad": None, "breath": None,
                                "peak": None, "arch": None, "inferred": True})
        out: List[UPhrase] = []
        for w in written:
            sec = w["sec"]
            ma, mb = sec.m_of_bar(w["bars"][0]), sec.m_of_bar(w["bars"][1])
            if ma is None or mb is None:
                continue
            for k in self.inst_of_m.get(ma, []):
                j = k
                while self.insts[j].m != mb:
                    if j + 1 >= len(self.insts) or self.insts[j + 1].m != self.insts[j].m + 1:
                        j = None
                        break
                    j += 1
                if j is None:
                    continue
                up = UPhrase(self.insts[k].abs_u, self.u_measure_end(j), sec.id, w["bars"], w["type"], w["cad"],
                             w["breath"], None, w["arch"], w["inferred"])
                if w["peak"]:
                    up.peak_u = self._peak_u(sec, w["peak"], up)
                out.append(up)
        out.sort(key=lambda p: p.u0)
        return out

    def _peak_u(self, sec, txt, up: UPhrase) -> Optional[Fraction]:
        mt = re.fullmatch(r"(\d+)\.(\d+)(?:\+(\d+(?:/\d+)?))?", txt or "")
        if not mt:
            return None
        m = sec.m_of_bar(int(mt.group(1)))
        if m is None:
            return None
        meas = self.s.measure(m)
        off = (int(mt.group(2)) - 1) * meas.beat_len + F(mt.group(3) or 0) / 4 - meas.pad_left
        for u in self.written_to_u((m, off)):
            if up.u0 <= u < up.u1:
                return u
        return None

    # ------------------------------------------------------------ 終止
    def cadences(self, phrases: List[UPhrase]) -> List[UCad]:
        sc = self.s
        written: List[Tuple[int, Fraction, str, str]] = []
        seen_m = set()
        for a in sc.annotations:
            if isinstance(a, CadenceAnn):
                written.append((a.pos[0], F(a.pos[1]), a.ctype, "text"))
                seen_m.add(a.pos[0])
        plan = sc.plan or {}
        for ps in plan.get("sections", []) or []:
            sec = sc.section(ps.get("id"))
            if sec is None:
                continue
            phr = ps.get("phrases") or []
            items = []
            for i, ph in enumerate(phr):
                cad = ph.get("cad")
                if cad and cad.get("type") not in (None, "none"):
                    bar = ph["bars"][1]
                    if ph.get("breath") == "elide" and i + 1 < len(phr):
                        bar = phr[i + 1]["bars"][0]
                    items.append((bar, cad["type"]))
            ec = ps.get("end_cadence")
            if ec and ec.get("type") not in (None, "none") and not any(b == sec.n_bars for b, _ in items):
                items.append((sec.n_bars, ec["type"]))
            for bar, ct in items:
                m = sec.m_of_bar(bar)
                if m is None or m in seen_m:
                    continue
                seen_m.add(m)
                written.append((m, self._arrival_off(m, ct), ct, "plan"))
        last_k = len(self.insts) - 1
        out: List[UCad] = []
        for m, off, ct, src in written:
            meas = sc.measure(m)
            sec = sc.section(meas.section)
            for k in self.inst_of_m.get(m, []):
                rk = ct
                if ct == "PAC":
                    if k == last_k:
                        rk = "final_PAC"
                    elif sec and m == sec.measure_ms[-1]:
                        rk = "section_PAC"
                out.append(UCad(self.insts[k].abs_u + off, ct, rk, meas.section, src))
        out.sort(key=lambda c: c.u)
        return out

    def _arrival_off(self, m, ctype) -> Fraction:
        """計画した終止の到達点（第III部 §27.3 の暗黙の終止と同じ探し方。合う区間が無ければ小節の頭）。"""
        a = self.analysis
        if a is None or not getattr(a, "spans", None):
            return F(0)
        t0 = a.tl.mstart[m]
        t1 = t0 + self.s.measure(m).len
        for sp in a.spans:
            if sp.end <= t0 or sp.start >= t1:
                continue
            ch = sp.chord
            if ch is None or ch.is_nc or ch.special or ch.numeral is None:
                continue
            ok = {"PAC": ch.numeral == 1 and ch.inversion == 0, "IAC": ch.numeral == 1 and ch.inversion == 0,
                  "PC": ch.numeral == 1 and ch.inversion == 0, "HC": ch.numeral == 5 and ch.upper,
                  "DC": ch.numeral == 6}.get(ctype, False)
            if ok:
                return max(sp.start, t0) - t0
        return F(0)
