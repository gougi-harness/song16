"""P2 装飾の実音化・P5 タイミング・P7 音価（演奏層 §8・§9・§11.2）。"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, List, Optional

from ..ir import Pitch
from ..perf import GATE_ARTIC_ORDER
from .model import PerfNote

F = Fraction
LETTERS = "CDEFGAB"
SHARPS = "FCGDAEB"
FLATS = "BEADGCF"
STEP = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def key_alter(letter: str, fifths: int) -> int:
    if fifths > 0 and letter in SHARPS[:fifths]:
        return 1
    if fifths < 0 and letter in FLATS[:-fifths]:
        return -1
    return 0


def neighbor(p: Pitch, up: bool, fifths: int, aux_alter: Optional[int]) -> int:
    i = LETTERS.index(p.step) + (1 if up else -1)
    octave = p.octave + (i // 7)
    letter = LETTERS[i % 7]
    alt = key_alter(letter, fifths) if aux_alter is None else aux_alter
    return 12 * (octave + 1) + STEP[letter] + alt


@dataclass
class Atom:
    id: str
    sn: object
    part: str
    voice: str
    track: int
    channel: int
    pitch: int
    u: Fraction
    base_on: float
    n1_ms: float = 0.0
    rule_ms: float = 0.0
    on: float = 0.0
    off: Optional[float] = None
    kind: str = "note"  # note|grace|ornament
    extra_l: Dict[str, float] = field(default_factory=dict)
    breakdown: Dict[str, object] = field(default_factory=dict)
    fixed_off: bool = False
    ornament: Optional[str] = None
    is_last_sub: bool = False


class NoteBuilder:
    def __init__(self, ctx, prof: dict, opts, curve, phrases, counters, tracks):
        self.c = ctx
        self.s = ctx.s
        self.tm = prof["timing"]
        self.ar = prof["articulation"]
        self.opts = opts
        self.curve = curve
        self.phrases = phrases
        self.cnt = counters
        self.tinfo = {t.part: t for t in tracks}
        self.heads = {h.id: h for _, v in self.s.voices() for e in v.events for h in e.heads}
        self._slur_states()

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

    def ms(self, x) -> float:
        return float(x) / 1000.0

    # ------------------------------------------------------------ P1 → 原子
    def atoms(self) -> List[Atom]:
        out = []
        for sn in self.c.notes:
            t = self.tinfo[sn.part]
            out.append(Atom(sn.id, sn, sn.part, sn.voice, t.index, t.channel, sn.midi, sn.onset_u,
                            self.curve.sec(sn.onset_u)))
        self.base_atoms = out
        return out

    # ------------------------------------------------------------ P5 規則のずれ
    def offsets(self, atoms: List[Atom]):
        c, tm = self.c, self.tm
        onsets_by_voice: Dict[str, set] = {}
        for a in atoms:
            onsets_by_voice.setdefault(a.voice, set()).add(a.u)
        lead = float(tm.get("melody_lead_ms", 0))
        hum = float(tm.get("humanize_ms", 0))
        cap = float(tm.get("rule_offset_cap_ms", 30))
        for a in atoms:
            sec = c.section_at(a.u)
            r = 0.0
            if lead and a.voice in c.melody_voices and self.opts.get("lead", sec) == "on":
                if any(a.u in us for vid, us in onsets_by_voice.items() if vid != a.voice):
                    r -= lead
                    a.breakdown["lead_ms"] = -lead
            if hum:
                hv = int(hashlib.md5(a.id.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
                h = (2 * hv - 1) * hum
                r += h
                a.breakdown["humanize_ms"] = round(h, 3)
            if abs(r) > cap:
                self.cnt["offset_cap"] = self.cnt.get("offset_cap", 0) + 1
                r = max(-cap, min(cap, r))
            a.rule_ms = r
        # 制約（§8.2）: 同じ声部で順番を入れ替えない・最小の間隔・0 秒より前に置かない
        min_ioi = self.ms(tm.get("min_ioi_ms", 15))
        by_v: Dict[str, List[Atom]] = {}
        for a in atoms:
            by_v.setdefault(a.voice, []).append(a)
        for vid, lst in by_v.items():
            key = lambda a: round(a.base_on + self.ms(a.n1_ms), 6)  # noqa: E731
            lst.sort(key=lambda a: (key(a), a.pitch))
            groups: List[List[Atom]] = []
            for a in lst:
                if groups and key(groups[-1][0]) == key(a):
                    groups[-1].append(a)
                else:
                    groups.append([a])
            prev_on = None
            for g in groups:
                # 0 秒より前には置かない（制約4）を先に掛けてから、順番（制約2）と最小の間隔（制約3）を見る
                on = max(0.0, g[0].base_on + self.ms(g[0].n1_ms + g[0].rule_ms))
                no_rule = max(0.0, g[0].base_on + self.ms(g[0].n1_ms))
                if prev_on is not None and g[0].rule_ms and on - prev_on < min_ioi \
                        and no_rule - prev_on > on - prev_on + 1e-12:
                    for a in g:
                        a.rule_ms = 0.0
                        a.breakdown.pop("lead_ms", None)
                        a.breakdown.pop("humanize_ms", None)
                        a.breakdown["offset_zeroed"] = True
                    self.cnt["order_zeroed"] = self.cnt.get("order_zeroed", 0) + len(g)
                    on = no_rule
                prev_on = on
        for a in atoms:
            a.on = max(0.0, a.base_on + self.ms(a.n1_ms + a.rule_ms))

    # ------------------------------------------------------------ P2 装飾
    def realize(self, atoms: List[Atom]) -> List[Atom]:
        c, tm = self.c, self.tm
        out: List[Atom] = []
        # アルペッジョ（N1、上限は arp_max_ms）
        arp_groups: Dict[tuple, List[Atom]] = {}
        for a in atoms:
            _, _, e = c.events[a.sn.src_event]
            if any(o.kind == "arp" for o in e.orns):
                arp_groups.setdefault((a.part, a.u), []).append(a)
        step0 = float(tm.get("arp_step_ms", 25))
        mx = float(tm.get("arp_max_ms", 150))
        for g in arp_groups.values():
            g.sort(key=lambda a: a.pitch)
            n = len(g)
            step = step0 if (n - 1) * step0 <= mx else mx / (n - 1)
            for k, a in enumerate(g):
                off = k * step if tm.get("arp_align", "start") == "start" else -(n - 1 - k) * step
                a.n1_ms += off
                a.breakdown["arp_ms"] = round(off, 3)
        # 装飾記号
        top_of: Dict[tuple, Atom] = {}
        for a in atoms:
            key = (a.sn.src_event, a.sn.pass_no)
            if key not in top_of or a.pitch > top_of[key].pitch:
                top_of[key] = a
        replaced = set()
        subs: List[Atom] = []
        for key, a in top_of.items():
            _, _, e = c.events[a.sn.src_event]
            orn = next((o for o in e.orns if o.kind in ("trill", "mordent", "prall", "turn", "turn_after", "invturn")),
                       None)
            if orn is None:
                continue
            made = self._ornament(a, orn)
            if made:
                replaced.add(id(a))
                subs.extend(made)
        out = [a for a in atoms if id(a) not in replaced] + subs
        out += self._graces(atoms)
        return out

    def _pitch_obj(self, a: Atom) -> Pitch:
        h = self.heads.get(a.sn.src_head)
        return h.pitch if h else Pitch.from_midi(a.pitch)

    def _ornament(self, a: Atom, orn) -> List[Atom]:
        c, tm, curve = self.c, self.tm, self.curve
        sn = a.sn
        meas = self.s.measure(c.insts[c.inst_at(a.u)].m)
        fifths = meas.key[0]
        p = self._pitch_obj(a)
        main = a.pitch
        up = neighbor(p, True, fifths, orn.aux_alter if orn.kind in ("trill", "prall", "turn", "turn_after") else None)
        dn = neighbor(p, False, fifths, orn.aux_alter if orn.kind in ("mordent", "invturn") else None)
        t0 = a.base_on
        t_end = curve.sec_off(sn.onset_u + sn.dur_u)
        D = max(0.0, t_end - t0)
        bpm = curve.bpm_at(sn.onset_u)
        s32 = 60.0 / bpm / 8.0
        seq: List[tuple] = []  # (pitch, 開始の秒（t0 から）)
        if orn.kind == "trill":
            step = max(s32, 1.0 / float(tm.get("trill_rate", 12)))
            start = orn.start or tm.get("trill_start", "upper")
            n = int(D / step) if step > 0 else 0
            if start == "upper":
                n -= n % 2
            elif n % 2 == 0:
                n -= 1
            if n < 4:
                mm = min(s32, self.ms(tm.get("mordent_ms", 60)))
                seq = [(main, 0.0), (up, mm), (main, 2 * mm)]
            else:
                order = [up, main] if start == "upper" else [main, up]
                ps = [order[k % 2] for k in range(n)]
                if orn.nachschlag and n >= 4:
                    ps[-2], ps[-1] = dn, main
                seq = [(ps[k], k * step) for k in range(n)]
        elif orn.kind in ("mordent", "prall"):
            mm = min(s32, self.ms(tm.get("mordent_ms", 60)))
            aux = dn if orn.kind == "mordent" else up
            seq = [(main, 0.0), (aux, mm), (main, 2 * mm)]
        elif orn.kind in ("turn", "invturn"):
            a1, a2 = (up, dn) if orn.kind == "turn" else (dn, up)
            pts = [sn.onset_u + sn.dur_u * F(k, 8) for k in range(4)]
            seq = [(x, curve.sec(u) - t0) for x, u in zip([a1, main, a2, main], pts)]
        elif orn.kind == "turn_after":
            pts = [sn.onset_u] + [sn.onset_u + sn.dur_u * F(k, 16) for k in (12, 13, 14, 15)]
            seq = [(x, curve.sec(u) - t0) for x, u in zip([main, up, main, dn, main], pts)]
        if not seq:
            return []
        out = []
        for k, (pitch, dt) in enumerate(seq):
            role = "first" if k == 0 else ("last" if k == len(seq) - 1 else "rest")
            b = Atom(f"{sn.id}#r{k}", sn, a.part, a.voice, a.track, a.channel, pitch, a.u, t0 + dt, a.n1_ms, 0.0,
                     kind="ornament", ornament=orn.kind, is_last_sub=(k == len(seq) - 1))
            b.extra_l = {"ornament": role}
            b.breakdown["ornament"] = f"{orn.kind}:{role}"
            out.append(b)
        for x, y in zip(out, out[1:]):
            x.off = y.base_on
            x.fixed_off = True
        return out

    def _graces(self, atoms: List[Atom]) -> List[Atom]:
        c, tm, curve = self.c, self.tm, self.curve
        graces: Dict[str, list] = {}
        for _, v in self.s.voices():
            for e in v.events:
                if e.kind == "grace" and e.grace and e.grace.principal:
                    graces.setdefault(e.grace.principal, []).append(e)
        if not graces:
            return []
        by_key: Dict[tuple, List[Atom]] = {}
        for a in atoms:
            by_key.setdefault((a.sn.src_event, a.sn.pass_no), []).append(a)
        out: List[Atom] = []
        for (eid, pno), group in by_key.items():
            gs = graces.get(eid)
            if not gs:
                continue
            top = max(group, key=lambda a: a.pitch)
            sn = top.sn
            _, _, pe = c.events[eid]
            n = len(gs)
            if all(g.grace.style == "appoggiatura" for g in gs):
                written = pe.written
                L = gs[0].grace.notated if gs[0].grace.notated else written / 2
                if L == written / 2 and written.numerator == 3:
                    L = written * F(2, 3)  # 付点の主音符（§8.1）
                L = min(L, pe.dur * F(3, 4))
                step = L / n
                for k, g in enumerate(gs):
                    u = sn.onset_u + step * k
                    b = Atom(f"{sn.id}#r{100 + k}", sn, top.part, top.voice, top.track, top.channel,
                             g.heads[0].pitch.midi, sn.onset_u, curve.sec(u), top.n1_ms, 0.0, kind="grace")
                    b.off = curve.sec(sn.onset_u + step * (k + 1))
                    b.fixed_off = True
                    b.breakdown["grace"] = "appoggiatura"
                    out.append(b)
                for a in group:
                    a.u_shift = L
                    a.base_on = curve.sec(sn.onset_u + L)
                    a.breakdown["grace_delay_ql"] = str(L)
                continue
            dur_sec = curve.sec(sn.onset_u + sn.dur_u) - curve.sec(sn.onset_u)
            each = min(dur_sec / 4, self.ms(tm.get("grace_ms", 70))) if n == 1 else \
                min(dur_sec / 8, self.ms(tm.get("grace_multi_ms", 50)))
            total = each * n
            beat = top.base_on
            align = tm.get("grace_align", "on")
            start = beat if align == "on" else beat - total
            for k, g in enumerate(gs):
                b = Atom(f"{sn.id}#r{100 + k}", sn, top.part, top.voice, top.track, top.channel,
                         g.heads[0].pitch.midi, sn.onset_u, max(0.0, start + k * each), top.n1_ms, 0.0, kind="grace")
                b.off = max(0.0, start + (k + 1) * each)
                b.fixed_off = True
                b.breakdown["grace"] = f"acciaccatura:{align}"
                out.append(b)
            if align == "on":
                for a in group:
                    a.base_on = beat + total
                    a.breakdown["grace_delay_ms"] = round(total * 1000, 3)
        return out

    # ------------------------------------------------------------ P7 音価
    def gate_of(self, event_id: str) -> tuple:
        _, _, e = self.c.events[event_id]
        ar = self.ar
        for a in GATE_ARTIC_ORDER:
            if a in e.artic:
                return float(ar.get(a, 1.0)), a
        st = self.slur_state.get(event_id)
        if st == "slur":
            return float(ar.get("slur", 1.0)), st
        if st == "slur_last":
            return float(ar.get("slur_last", 0.85)), st
        return float(ar.get("gate_default", 0.92)), "default"

    def durations(self, atoms: List[Atom]):
        c, ar, curve = self.c, self.ar, self.curve
        phrase_last = set()
        pe_gate = ar.get("phrase_end_gate")
        if pe_gate is not None:
            for ph in self.phrases:
                if ph.breath != "yes":
                    continue
                ns = [a for a in self.base_atoms if a.voice in c.melody_voices and ph.u0 <= a.u < ph.u1]
                if ns:
                    lu = max(a.u for a in ns)
                    phrase_last.update(id(a.sn) for a in ns if a.u == lu)
        by_voice: Dict[str, List[Atom]] = {}
        for a in atoms:
            if a.kind == "note":
                by_voice.setdefault(a.voice, []).append(a)
        nxt_pitches: Dict[int, set] = {}
        for vid, lst in by_voice.items():
            us = sorted({a.u for a in lst})
            pitches_at: Dict[Fraction, set] = {}
            for a in lst:
                pitches_at.setdefault(a.u, set()).add(a.pitch)
            for a in lst:
                i = us.index(a.u)
                end = a.sn.onset_u + a.sn.dur_u
                nxt = [u for u in us[i + 1:] if u >= end]
                nxt_pitches[id(a)] = pitches_at[nxt[0]] if nxt and nxt[0] == end else None
        overlap = self.ms(ar.get("legato_overlap_ms", 0))
        for a in atoms:
            if a.fixed_off:
                a.off += self.ms(a.n1_ms + a.rule_ms)  # 規則のずれを、決めてあった終わりにも掛ける
                continue
            sn = a.sn
            g, why = self.gate_of(sn.last_event)
            if id(sn) in phrase_last:
                g = min(g, float(pe_gate))
                a.breakdown["phrase_end_gate"] = True
            full = curve.sec_off(sn.onset_u + sn.dur_u)
            last_on = curve.sec(sn.last_onset_u)
            if a.kind == "note" and sn.last_onset_u == sn.onset_u:
                last_on = max(last_on, a.base_on)
            off = full - (1.0 - g) * (full - last_on)
            mx = ar.get(f"{why}_max_sec") if why in ("staccato", "staccatissimo") else None
            if mx is not None:
                off = min(off, last_on + float(mx))
            if why == "slur" and overlap and a.kind == "note":
                np_ = nxt_pitches.get(id(a))
                if np_ is not None and a.pitch not in np_:
                    off += overlap
                    a.breakdown["legato_overlap_ms"] = overlap * 1000
            a.breakdown["gate"] = round(g, 4)
            a.breakdown["gate_rule"] = why
            a.off = off
        # 打ち直し・最短の長さ（§9）
        gap = self.ms(ar.get("restrike_gap_ms", 0))
        mn = float(ar.get("min_sound_sec", 0.001))
        by_cp: Dict[tuple, List[Atom]] = {}
        for a in atoms:
            by_cp.setdefault((a.channel, a.pitch), []).append(a)
        for lst in by_cp.values():
            lst.sort(key=lambda a: (a.on, a.id))
            for x, y in zip(lst, lst[1:]):
                if y.on <= x.on:
                    continue
                lim = y.on - gap
                if x.off is not None and x.off > lim:
                    if x.off > y.on:
                        self.cnt["restrike_trim"] = self.cnt.get("restrike_trim", 0) + 1
                    x.off = max(x.on + min(mn, max(0.0, y.on - x.on)), lim)
                    x.breakdown["restrike"] = True
        for a in atoms:
            if a.off is None:
                a.off = a.on + mn
            if a.off < a.on + mn:
                nxt_same = [y for y in by_cp[(a.channel, a.pitch)] if y.on > a.on]
                cap = nxt_same[0].on if nxt_same else None
                a.off = a.on + mn if cap is None else min(a.on + mn, cap)

    def to_perf(self, atoms: List[Atom], vel_fn) -> List[PerfNote]:
        out = []
        for a in atoms:
            role = a.extra_l.get("ornament")
            extra = None
            if role:
                d = vel_fn.d.get("ornament_add", {})
                if d.get(role):
                    extra = {"ornament": float(d[role])}
            v, bd = vel_fn.velocity(a.sn, extra)
            bd = dict(bd)
            bd.update(a.breakdown)
            if a.n1_ms and "arp_ms" not in bd:
                bd["n1_ms"] = round(a.n1_ms, 3)
            out.append(PerfNote(a.id, a.part, a.voice, a.channel, a.pitch, a.on, a.off, v, bd, a.track, a.u, a.kind))
        return out
