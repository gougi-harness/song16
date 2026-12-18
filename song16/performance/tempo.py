"""P3（楽譜のテンポ）と P4（規則によるテンポ）。演奏層 §6・§11.2。

T(u) = B(u)（N0: テンポ記号）× R_N1(u)（rit.・accel.・フェルマータの手前の緩み）× R_S(u)（規則の積）。
R_S は [下限, 上限] と 1拍あたりの変化の上限に収め、楽譜にテンポの変化が書いてある区間では 1（上書き）。
フェルマータ・caesura・breath・間の時間は、最後に Hold として足す。
"""
from __future__ import annotations

import bisect
import math
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

from ..ir import Caesura, FermataMark, TempoMark, TempoSpan, event_fermata_passes, in_pass
from .model import Hold, RuleSpan, TempoCurve, TempoSeg

F = Fraction


def ramp_value(rho: float, q: float, x: float) -> float:
    """v(x) = (1 + (ρ^q − 1)·x)^(1/q)（§6.1）。"""
    x = min(1.0, max(0.0, x))
    return (1.0 + (rho ** q - 1.0) * x) ** (1.0 / q)


def arch_shape(kind: str, x: float, xp: float) -> float:
    if kind == "rise":
        return x
    if kind == "fall":
        return 1.0 - x
    if kind == "flat":
        return 0.0
    if x <= xp:
        return math.sin(math.pi / 2 * x / xp)
    return math.cos(math.pi / 2 * (x - xp) / (1 - xp))


class TempoBuilder:
    def __init__(self, ctx, prof: dict, opts, phrases, cads, counters: Dict[str, int]):
        self.c = ctx
        self.s = ctx.s
        self.tp = prof["tempo"]
        self.opts = opts
        self.phrases = phrases
        self.cads = cads
        self.cnt = counters
        self.h = F(1, int(self.tp.get("tempo_grid", 48)))
        self.n = max(1, math.ceil(ctx.total_u / self.h))

    def center(self, i) -> Fraction:
        return self.h * i + self.h / 2

    def cells(self, u0, u1) -> range:
        a = max(0, int(F(u0) / self.h))
        b = min(self.n, math.ceil(F(u1) / self.h))
        return range(a, b)

    # ------------------------------------------------------------ P3: 楽譜のテンポ
    def _effective(self) -> Dict[int, Tuple[float, float]]:
        """テンポ記号を書かれた順に解決する（パーサと同じ順。数値の表はプロファイル）。(値, 戻す拍数)"""
        sc = self.s
        tms = sorted([mk for mk in sc.marks if isinstance(mk, TempoMark)], key=lambda x: sc.abs_w(x.pos))
        init = float(sc.meta.get("initial_tempo") or 120)
        words = self.tp.get("tempo_words", {})
        cur, first_set, last_set = init, None, None
        out = {}
        ease = float(self.tp.get("a_tempo_ease_beats", 0))
        for tm in tms:
            e = 0.0
            if tm.kind == "set":
                if tm.bpm is not None:
                    q = float(tm.bpm * tm.beat_unit)
                elif tm.text and tm.text.lower() in words:
                    q = float(words[tm.text.lower()])
                else:
                    q = cur
                if tm.passes:  # v0.7: pass= の記号は、書かれた順の解決を変えない（パーサと同じ。D-148）
                    out[id(tm)] = (q, e)
                    continue
                first_set = q if first_set is None else first_set
                last_set = q
            elif tm.kind == "a_tempo":
                q, e = (last_set or init), ease
            elif tm.kind == "tempo_primo":
                q, e = (first_set or init), ease
            else:
                ratio = self.tp.get("meno_ratio" if tm.kind == "meno_mosso" else "piu_ratio", 1.0)
                q = float(tm.bpm * tm.beat_unit) if tm.bpm else cur * float(ratio)
            out[id(tm)] = (q, e)
            if not tm.passes:
                cur = q
        return out

    def score_tempo(self) -> List[TempoSeg]:
        sc, c = self.s, self.c
        eff = self._effective()
        init = float(sc.meta.get("initial_tempo") or 120)
        by_m: Dict[int, list] = {}
        for mk in sc.marks:
            if isinstance(mk, (TempoMark, TempoSpan)):
                pos = mk.pos if isinstance(mk, TempoMark) else mk.start
                by_m.setdefault(pos[0], []).append(mk)
        events = []
        self.mark_us: List[Fraction] = []
        for inst in c.insts:
            for mk in by_m.get(inst.m, []):
                if not in_pass(mk, inst.pass_no):  # v0.7
                    continue
                if isinstance(mk, TempoMark):
                    u = inst.abs_u + mk.pos[1]
                    q, e = eff.get(id(mk), (init, 0.0))
                    events.append((u, 0, "set", (q, e, mk.kind)))
                    if not (u == 0 and mk.kind == "set"):
                        self.mark_us.append(u)
                else:
                    length = sc.abs_w(mk.end) - sc.abs_w(mk.start)
                    u = inst.abs_u + mk.start[1]
                    events.append((u, 1, "ramp", (u + length, mk)))
        events.sort(key=lambda x: (x[0], x[1]))
        segs: List[TempoSeg] = []
        st = {"pos": F(0), "b": init, "ramp": None}

        def advance(u):
            while st["pos"] < u:
                r = st["ramp"]
                p = st["pos"]
                if r is not None and p < r.u1:
                    e = min(u, r.u1)
                    if p == r.u0 and e == r.u1:
                        segs.append(r)
                    else:  # 途中で切る（同じ q の曲線は、切っても形が変わらない）
                        segs.append(TempoSeg(p, e, "ramp", r.bpm_at(p), r.bpm_at(e), r.q, r.src))
                    st["pos"] = e
                    if e >= r.u1:
                        st["b"], st["ramp"] = r.bpm1, None
                else:
                    if segs and segs[-1].kind == "const" and segs[-1].bpm0 == st["b"] and segs[-1].u1 == p:
                        segs[-1].u1 = u
                    else:
                        segs.append(TempoSeg(p, u, "const", st["b"], st["b"], 1.0, "mark"))
                    st["pos"] = u

        for u, _, kind, data in events:
            advance(u)
            if kind == "set":
                q, ease_beats, mkind = data
                if st["ramp"] is not None and st["ramp"].u1 > u:
                    st["ramp"] = None
                if ease_beats > 0 and q != st["b"]:
                    L = F(ease_beats) * c.beat_len(u)
                    L = F(L).limit_denominator(96)
                    st["ramp"] = TempoSeg(u, u + L, "ramp", st["b"], q, 1.0, mkind)
                else:
                    st["b"] = q
            else:
                end_u, sp = data
                b0 = st["b"]
                if sp.target_bpm:
                    rho = float(sp.target_bpm) / b0
                else:
                    table = self.tp["accel_ratio" if sp.kind == "accel" else "rit_ratio"]
                    rho = float(table[sp.degree])
                q = float(self.tp["accel_q" if sp.kind == "accel" else "rit_q"])
                st["ramp"] = TempoSeg(u, end_u, "ramp", b0, b0 * rho, q, f"{sp.degree}_{sp.kind}")
        advance(c.total_u)
        if not segs:
            segs = [TempoSeg(F(0), c.total_u, "const", init, init, 1.0, "mark")]
        return segs

    # ------------------------------------------------------------ フェルマータの位置
    def fermatas(self) -> List[Tuple[Fraction, Fraction, str, int]]:
        """(onset u, 最短の音価, 形, 展開した小節の番号)"""
        sc, c = self.s, self.c
        pos: Dict[Tuple[int, Fraction], str] = {}
        fps: Dict[Tuple[int, Fraction], Optional[set]] = {}
        for _, v in sc.voices():
            for e in v.events:
                if e.fermata and e.kind != "grace":
                    key = (e.m, e.off)
                    pos.setdefault(key, e.fermata)
                    ps = event_fermata_passes(e)
                    if key not in fps:
                        fps[key] = ps
                    elif ps is None or fps[key] is None:
                        fps[key] = None
                    else:
                        fps[key] = fps[key] | ps
        out = []
        for (m, off), shape in sorted(pos.items(), key=lambda x: (x[0][0], x[0][1])):
            durs = [e.dur for _, v in sc.voices() for e in sc.events_in(v, m) if e.kind != "grace" and e.off == off]
            shortest = min(durs) if durs else sc.measure(m).beat_len
            for k in c.inst_of_m.get(m, []):
                if fps.get((m, off)) and c.insts[k].pass_no not in fps[(m, off)]:
                    continue  # v0.7: pass= のフェルマータは、その通過だけ
                out.append((c.insts[k].abs_u + off, shortest, shape, k))
        return sorted(out)

    # ------------------------------------------------------------ 本体
    def build(self) -> TempoCurve:
        c, tp = self.c, self.tp
        segs = self.score_tempo()
        starts = [s.u0 for s in segs]

        def b_at(u):
            i = max(0, bisect.bisect_right(starts, u) - 1)
            return segs[i].bpm_at(u)

        n = self.n
        score = [b_at(self.center(i)) for i in range(n)]
        protected = [False] * n
        ferms = self.fermatas()
        approach = float(tp.get("fermata_approach", 1.0))
        spans: List[RuleSpan] = []
        for uf, short, _, _ in ferms:
            b = c.beat_len(uf - F(1, 1000) if uf > 0 else uf)
            for i in self.cells(uf - b, uf):
                score[i] *= approach
            for i in self.cells(uf - b, uf + short):
                protected[i] = True
            if approach != 1.0:
                spans.append(RuleSpan("fermata_approach", max(F(0), uf - b), uf, {"factor": approach}))
        for s in segs:
            if s.kind == "ramp":
                for i in self.cells(s.u0, s.u1):
                    protected[i] = True
        for u in self.mark_us:
            b = c.beat_len(u)
            for i in self.cells(u - b, u + b):
                protected[i] = True
        # ---------------- P4: 規則（S）
        r = [1.0] * n
        final_zone = [False] * n
        cad_rit = tp.get("cad_rit", {}) or {}
        mel = c.melody_voices
        mel_notes = sorted([sn for sn in c.notes if sn.voice in mel], key=lambda x: x.onset_u)
        written_ramps = [(s.u0, s.u1) for s in segs if s.kind == "ramp"]
        for cd in self.cads:
            if cd.rit_kind not in cad_rit:
                continue
            L, rho = cad_rit[cd.rit_kind]
            arr = cd.u
            beat = c.beat_len(arr)
            start = max(F(0), arr - F(L) * beat)
            ends = [sn.onset_u + sn.dur_u for sn in mel_notes if sn.onset_u <= arr < sn.onset_u + sn.dur_u]
            note_end = max(ends) if ends else arr + beat
            nxt = [p.u0 for p in self.phrases if p.u0 > arr]
            hold_end = max(note_end, min(nxt) if nxt else c.total_u)
            # v0.7（項目2）: 楽譜に書いた rit.・rall.・accel.（a tempo の戻りのランプも）と区間が重なる終止の
            # リタルダンドは、丸ごと使わない（演奏層 §11.3「楽譜の rit. だけを使う」）。途中まで規則で緩めて
            # rit. の頭で元のテンポに戻る段差（v0.6 の不具合）を作らないため
            hit = [(a, b) for a, b in written_ramps if a < hold_end and start < b]
            if hit:
                spans.append(RuleSpan("cad_rit_suppressed", start, hold_end,
                                      {"type": cd.rit_kind, "arrival": str(arr), "src": cd.src,
                                       "by_written_ramp": [str(hit[0][0]), str(hit[0][1])]}))
                self.cnt["cad_rit_suppressed"] = self.cnt.get("cad_rit_suppressed", 0) + 1
                continue
            for i in self.cells(start, hold_end):
                x = float((self.center(i) - start) / (note_end - start)) if note_end > start else 1.0
                r[i] *= ramp_value(float(rho), 2.0, x)
                if cd.rit_kind == "final_PAC":
                    final_zone[i] = True
            spans.append(RuleSpan("cad_rit", start, hold_end,
                                  {"type": cd.rit_kind, "rho": float(rho), "L_beats": L, "arrival": str(arr),
                                   "src": cd.src}))
        for ph in self.phrases:
            sec = ph.section
            amp = self.opts.rubato_amp(sec) if self.opts.get("arch", sec) == "on" else 0.0
            if ph.inferred:
                amp *= 0.5
            if amp:
                kind = ph.arch or "arch"
                xp = self._peak_x(ph, mel_notes)
                idx = list(self.cells(ph.u0, ph.u1))
                L = float(ph.u1 - ph.u0)
                vals = [arch_shape(kind, float(self.center(i) - ph.u0) / L, xp) for i in idx]
                mean = sum(vals) / len(vals) if vals else 0.0
                for i, a in zip(idx, vals):
                    r[i] *= 1.0 + amp * (a - mean)
                spans.append(RuleSpan("arch_tempo", ph.u0, ph.u1, {"amp": amp, "shape": kind, "peak_x": xp,
                                                                   "inferred": ph.inferred}))
            inph = [sn for sn in mel_notes if ph.u0 <= sn.onset_u < ph.u1]
            st = float(tp.get("phrase_end_stretch", 1.0))
            if ph.breath == "yes" and inph and st != 1.0:
                last_on = max(sn.onset_u for sn in inph)
                last = [sn for sn in inph if sn.onset_u == last_on]
                e = max(sn.onset_u + sn.dur_u for sn in last)
                for i in self.cells(last_on, e):
                    r[i] *= 1.0 / st
                spans.append(RuleSpan("phrase_end_stretch", last_on, e, {"factor": 1.0 / st}))
            ag = float(tp.get("agogic_stretch", 1.0))
            if ag != 1.0 and ph.peak_u is not None:
                for sn in inph:
                    if sn.onset_u == ph.peak_u:
                        for i in self.cells(sn.onset_u, sn.onset_u + sn.dur_u):
                            r[i] *= 1.0 / ag
                        spans.append(RuleSpan("agogic_peak", sn.onset_u, sn.onset_u + sn.dur_u, {"factor": 1.0 / ag}))
                        break
        ag = float(tp.get("agogic_stretch", 1.0))
        if ag != 1.0:
            done = set()
            for sn in mel_notes:
                _, _, e = c.events[sn.src_event]
                if "tenuto" in e.artic and sn.onset_u not in done:
                    done.add(sn.onset_u)
                    for i in self.cells(sn.onset_u, sn.onset_u + sn.dur_u):
                        r[i] *= 1.0 / ag
                    spans.append(RuleSpan("agogic_tenuto", sn.onset_u, sn.onset_u + sn.dur_u, {"factor": 1.0 / ag}))
        # ---------------- C: 範囲・上書き・変化の上限
        lo, hi = (float(x) for x in tp.get("rule_tempo_range", [0.85, 1.06]))
        fmin = float(tp.get("rule_tempo_final_min", lo))
        for i in range(n):
            lim = fmin if final_zone[i] else lo
            if r[i] < lim or r[i] > hi:
                self.cnt["tempo_range"] = self.cnt.get("tempo_range", 0) + 1
                r[i] = min(hi, max(lim, r[i]))
            if protected[i]:
                r[i] = 1.0
        slope = float(tp.get("rule_tempo_slope", 0.06))
        d = [slope * float(self.h / c.beat_len(self.center(i))) for i in range(n)]
        before = list(r)
        for i in range(1, n):
            r[i] = max(r[i], r[i - 1] - d[i])
        for i in range(n - 2, -1, -1):
            r[i] = max(r[i], r[i + 1] - d[i])
        for i in range(n):
            if protected[i]:
                r[i] = 1.0
        smoothed = sum(1 for a, b in zip(before, r) if abs(a - b) > 1e-12)
        if smoothed:
            self.cnt["tempo_slope_cells"] = self.cnt.get("tempo_slope_cells", 0) + smoothed
        bpm = [score[i] * r[i] for i in range(n)]
        holds = self._holds(bpm, ferms)
        curve = TempoCurve(c.total_u, self.h, bpm, score, r, protected, segs, holds, spans)
        return curve

    def _peak_x(self, ph, mel_notes) -> float:
        L = ph.u1 - ph.u0
        if ph.peak_u is not None:
            x = float((ph.peak_u - ph.u0) / L)
        else:
            inph = [sn for sn in mel_notes if ph.u0 <= sn.onset_u < ph.u1]
            if inph:
                top = max(sn.midi for sn in inph)
                u = min(sn.onset_u for sn in inph if sn.midi == top)
                x = float((u - ph.u0) / L)
            else:
                x = 0.6
        return min(0.95, max(0.05, x))

    def _holds(self, bpm, ferms) -> List[Hold]:
        c, tp, sc = self.c, self.tp, self.s

        def bpm_at(u):
            k = max(0, min(self.n - 1, int(F(u) / self.h)))
            return bpm[k]

        out: List[Hold] = []
        last_k = len(c.insts) - 1
        ff = tp.get("fermata_factor", {})
        gap = float(tp.get("fermata_gap_sec", 0.0))
        for uf, short, shape, k in ferms:
            f = float(ff.get(shape, 2.0))
            if k == last_k and shape == "normal":
                f = float(ff.get("final", f))
            out.append(Hold(uf + short, (f - 1.0) * float(short) * 60.0 / bpm_at(uf), "fermata"))
            if gap > 0 and uf + short < c.total_u:
                out.append(Hold(uf + short, gap, "gap"))
        for mk in sc.marks:
            if isinstance(mk, FermataMark) and mk.at_barline and gap > 0:
                for k in c.inst_of_m.get(mk.pos[0], []):
                    if in_pass(mk, c.insts[k].pass_no):
                        out.append(Hold(c.u_measure_end(k), 2 * gap, "barline"))
            if isinstance(mk, Caesura):
                beats = float(tp.get("caesura_beats" if mk.kind == "caesura" else "breath_beats", 0.5))
                for k in c.inst_of_m.get(mk.pos[0], []):
                    if not in_pass(mk, c.insts[k].pass_no):
                        continue
                    u = c.insts[k].abs_u + mk.pos[1]
                    bl = sc.measure(mk.pos[0]).beat_len
                    out.append(Hold(u, beats * float(bl) * 60.0 / bpm_at(max(F(0), u - F(1, 1000))), mk.kind))
        sg = float(tp.get("seam_gap_sec", 0.0))
        if sg > 0:
            for u in c.seams:
                out.append(Hold(u, sg, "seam"))
        return out
