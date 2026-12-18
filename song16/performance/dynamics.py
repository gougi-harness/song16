"""P6 強弱（演奏層 §7・§11.2）。

v = V_N0（地の強弱とヘアピンの補間）＋ Σ N1（アクセント記号・アーティキュレーション）＋ bal（手書き、±bal_cap）
    ＋ clip(Σ S ＋ Σ L, ±rule_dyn_cap)
subito の後1拍は S を 0 にする。最後に v_range に収め、音源の校正表で写し、四捨五入する。
"""
from __future__ import annotations

import math
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

from ..ir import DynamicMark, Hairpin
from ..perf import round_half_up
from .tempo import arch_shape

F = Fraction
DYN_LEVELS = ["ppp", "pp", "p", "mp", "mf", "f", "ff", "fff"]


def calibrate(v: float, curve) -> float:
    if not curve:
        return v
    pts = sorted((float(a), float(b)) for a, b in curve)
    if v <= pts[0][0]:
        return pts[0][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= v <= x1:
            return y0 + (y1 - y0) * (v - x0) / (x1 - x0) if x1 > x0 else y1
    return pts[-1][1]


class Dynamics:
    def __init__(self, ctx, prof: dict, opts, phrases, cads, analysis, counters, instruments: Dict[str, dict]):
        self.c = ctx
        self.s = ctx.s
        self.d = prof["dynamics"]
        self.opts = opts
        self.phrases = phrases
        self.cads = cads
        self.cnt = counters
        self.inst = instruments
        self.table = {k: float(v) for k, v in self.d["dyn_velocity"].items()}
        self._runs()
        self._marks()
        self._phrase_stats()
        self._nct(analysis)
        self._repeat_index()
        self.bal = {}
        for b in ((self.s.perf or {}).get("bal") or []):
            self.bal[(b["section"], b["track"])] = self.bal.get((b["section"], b["track"]), 0) + int(b["value"])

    # ------------------------------------------------------------ 通過（run）
    def _runs(self):
        self.runs: List[list] = []
        self.inst_run: List[int] = []
        prev = None
        for inst in self.c.insts:
            meas = self.s.measure(inst.m)
            sec = self.s.section(meas.section)
            if prev is None or meas.section != prev or inst.m == sec.measure_ms[0]:
                self.runs.append([inst.abs_u, inst.abs_u + meas.len, meas.section])
            else:
                self.runs[-1][1] = inst.abs_u + meas.len
            self.inst_run.append(len(self.runs) - 1)
            prev = meas.section

    def run_at(self, u) -> int:
        return self.inst_run[self.c.inst_at(u)] if self.inst_run else 0

    # ------------------------------------------------------------ 記号
    def _targets(self, scope):
        if scope[0] == "voice":
            return "v", [scope[1]]
        if scope[0] == "part":
            return "g", [scope[1]]
        return "g", [p.id for p in self.s.parts]

    def _marks(self):
        sc, c = self.s, self.c
        self.g: Dict[str, list] = {p.id: [] for p in sc.parts}
        self.v: Dict[str, list] = {}
        self.hp: List[tuple] = []  # (u0, u1|None, run, kind, mark, scope_kind, ids)
        self.subito_us: List[Fraction] = []
        by_m: Dict[int, list] = {}
        for mk in sc.marks:
            if isinstance(mk, DynamicMark):
                by_m.setdefault(mk.pos[0], []).append(mk)
            elif isinstance(mk, Hairpin):
                by_m.setdefault(mk.start[0], []).append(mk)
        for k, inst in enumerate(c.insts):
            run = self.inst_run[k]
            for mk in by_m.get(inst.m, []):
                if mk.passes and inst.pass_no not in mk.passes:
                    continue
                kind, ids = self._targets(mk.scope)
                if isinstance(mk, DynamicMark):
                    u = inst.abs_u + mk.pos[1]
                    occ = (u, 1, run, mk.value, mk.subito)
                    for i in ids:
                        (self.g if kind == "g" else self.v).setdefault(i, []).append(occ)
                    if mk.subito:
                        self.subito_us.append(u)
                else:
                    u0 = inst.abs_u + mk.start[1]
                    u1 = None if mk.end is None else u0 + (sc.abs_w(mk.end) - sc.abs_w(mk.start))
                    self.hp.append((u0, u1, run, mk.kind, mk, kind, ids))
        if sc.meta.get("mode") != "classical":
            for r, (u0, _, sid) in enumerate(self.runs):
                lv = sc.section(sid).legacy.get("dyn")
                if lv in self.table:
                    for p in sc.parts:
                        self.g[p.id].append((u0, 0, r, lv, False))
        for dct in (self.g, self.v):
            for lst in dct.values():
                lst.sort(key=lambda x: (x[0], x[1]))
        # 終点の無いヘアピン: search_bars 以内に次の強弱記号が無ければ、bars 小節で1段階変えて保つ（§7.1）
        self.hairpins: List[tuple] = []
        for u0, u1, run, kind, mk, sk, ids in sorted(self.hp, key=lambda x: x[0]):
            for i in ids:
                lst = (self.g if sk == "g" else self.v).setdefault(i, [])
                if u1 is None:
                    bar = self.c.measure_at(u0).len
                    nxt = [o for o in lst if o[0] > u0 and o[3] in self.table and (sk == "g" or o[2] == run)]
                    within = [o for o in nxt if o[0] - u0 <= bar * int(self.d.get("open_hairpin_search_bars", 4))]
                    if within:
                        end = within[0][0]
                    else:
                        end = u0 + bar * int(self.d.get("open_hairpin_bars", 2))
                        v0 = self._latest(lst, u0, run if sk == "v" else None)
                        v0 = v0 if v0 is not None else self.table[self.d.get("dyn_default", "mf")]
                        lv = self._step_name(v0, kind == "cresc")
                        lst.append((end, 1, run, lv, False))
                        lst.sort(key=lambda x: (x[0], x[1]))
                    self.hairpins.append((u0, end, run, kind, sk, i))
                else:
                    self.hairpins.append((u0, u1, run, kind, sk, i))

    def _latest(self, lst, u, run=None) -> Optional[float]:
        best = None
        for ou, _, r, val, _sub in lst:
            if ou > u:
                break
            if run is not None and r != run:
                continue
            if val in self.table:
                best = self.table[val]
            elif val in ("fp", "sfp") and ou < u:
                best = self.table["p"]
        return best

    def _first_from(self, lst, u, run=None):
        for ou, _, r, val, sub in lst:
            if ou >= u and (run is None or r == run) and val in self.table:
                return ou, self.table[val], sub
        return None

    def _step_name(self, vel: float, up: bool) -> str:
        idx = min(range(len(DYN_LEVELS)), key=lambda i: abs(self.table[DYN_LEVELS[i]] - vel))
        idx = max(0, min(len(DYN_LEVELS) - 1, idx + (1 if up else -1)))
        return DYN_LEVELS[idx]

    def base(self, u, part, voice, run) -> float:
        b = self._latest(self.v.get(voice, []), u, run)
        if b is None:
            b = self._latest(self.g.get(part, []), u)
        return b if b is not None else self.table[self.d.get("dyn_default", "mf")]

    def level(self, u, part, voice, run) -> Tuple[float, Optional[str]]:
        for u0, u1, r, kind, sk, i in self.hairpins:
            if sk == "v" and (i != voice or r != run):
                continue
            if sk == "g" and i != part:
                continue
            if not (u0 <= u < u1) or u1 <= u0:
                continue
            v0 = self.base(u0, part, voice, run)
            lst = self.v.get(voice, []) if sk == "v" else self.g.get(part, [])
            t = self._first_from(lst, u1, run if sk == "v" else None)
            if t is not None and not t[2]:
                v1 = t[1]
            else:  # 目標が無いか subito: subito の前の強弱の ±1段階（§7.1）
                v1 = self.table[self._step_name(v0, kind == "cresc")]
            x = float((F(u) - u0) / (u1 - u0))
            if self.d.get("hairpin_curve") == "smooth":
                x = 3 * x * x - 2 * x * x * x
            return v0 + (v1 - v0) * x, kind
        return self.base(u, part, voice, run), None

    def accents_at(self, u, part, voice, run):
        vals = [o[3] for o in self.v.get(voice, []) if o[0] == u and o[2] == run]
        vals += [o[3] for o in self.g.get(part, []) if o[0] == u]
        return vals

    # ------------------------------------------------------------ フレーズ・非和声音・連打
    def phrase_of(self, u):
        for ph in self.phrases:
            if ph.u0 <= u < ph.u1:
                return ph
        return None

    def _phrase_stats(self):
        mel = self.c.melody_voices
        self.ph_mean: Dict[int, float] = {}
        self.ph_median: Dict[int, float] = {}
        self.ph_xp: Dict[int, float] = {}
        for k, ph in enumerate(self.phrases):
            ns = [sn for sn in self.c.notes if sn.voice in mel and ph.u0 <= sn.onset_u < ph.u1]
            L = float(ph.u1 - ph.u0)
            if ph.peak_u is not None:
                xp = float((ph.peak_u - ph.u0) / L)
            elif ns:
                top = max(sn.midi for sn in ns)
                xp = float((min(sn.onset_u for sn in ns if sn.midi == top) - ph.u0) / L)
            else:
                xp = 0.6
            xp = min(0.95, max(0.05, xp))
            self.ph_xp[k] = xp
            kind = ph.arch or "arch"
            vals = [arch_shape(kind, float(sn.onset_u - ph.u0) / L, xp) for sn in ns]
            self.ph_mean[k] = sum(vals) / len(vals) if vals else 0.5
            ps = sorted(sn.midi for sn in ns)
            if ps:
                n = len(ps)
                self.ph_median[k] = ps[n // 2] if n % 2 else (ps[n // 2 - 1] + ps[n // 2]) / 2
        self.ph_index = {id(ph): k for k, ph in enumerate(self.phrases)}

    def _nct(self, analysis):
        self.nct_label: Dict[str, str] = {}
        self.resolution_of: Dict[str, bool] = {}
        if analysis is None:
            return
        for vid, segs in (getattr(analysis, "ncts", {}) or {}).items():
            for i, sg in enumerate(segs):
                if sg.t != sg.note.start:
                    continue
                sec = self.s.measure(analysis.tl.pos(sg.t)[0]).section
                if sec in self.c.blocked:
                    continue
                if sg.label in ("APP", "S", "AP"):
                    self.nct_label[sg.note.event_id] = sg.label
                    if sg.resolution is not None:
                        for nxt in segs[i + 1:]:
                            if nxt.note is sg.note:
                                continue
                            if nxt.note.pitch.midi == sg.resolution.midi:
                                self.resolution_of[nxt.note.event_id] = True
                            break

    def _repeat_index(self):
        self.repeat_n: Dict[str, int] = {}
        by_v: Dict[str, list] = {}
        for sn in self.c.notes:
            by_v.setdefault(sn.voice, []).append(sn)
        for vid, lst in by_v.items():
            lst.sort(key=lambda x: (x.onset_u, x.midi))
            groups: List[list] = []
            for sn in lst:
                if groups and groups[-1][0].onset_u == sn.onset_u:
                    groups[-1].append(sn)
                else:
                    groups.append([sn])
            cnt = 0
            prev = None
            for g in groups:
                pitches = sorted(x.midi for x in g)
                u = g[0].onset_u
                if prev is not None and pitches == prev[0] and u - prev[1] <= self.c.beat_len(prev[1]) \
                        and self.c.weight(u) > 1:
                    cnt += 1
                else:
                    cnt = 0
                for x in g:
                    self.repeat_n[x.id] = cnt
                prev = (pitches, u)

    # ------------------------------------------------------------ velocity
    def velocity(self, sn, extra_l: Optional[Dict[str, float]] = None) -> Tuple[int, Dict[str, object]]:
        c, d = self.c, self.d
        p, v, e = c.events[sn.src_event]
        u = sn.onset_u
        run = self.run_at(u)
        sec = c.section_at(u)
        V0, hp_kind = self.level(u, p.id, v.id, run)
        bd: Dict[str, object] = {"level": round(V0, 3)}
        if hp_kind:
            bd["hairpin"] = hp_kind
        n1 = 0.0
        cap = None
        marks_here = self.accents_at(u, p.id, v.id, run)
        acc = d.get("accent_add", {})
        for val in marks_here:
            if val in acc:
                n1 += float(acc[val])
                if val == "rfz":
                    cap = float(d.get("rfz_cap", 124))
            elif val == "fp":
                V0 = self.table["f"]
                bd["level"] = V0
        grid = v.lane is not None
        aa = d.get("artic_add", {})
        for a in sorted(e.artic):
            if a == "accent" and grid:
                n1 += float(d.get("grid_accent_add", aa.get("accent", 0)))
            elif a in aa and a != "ghost":
                n1 += float(aa[a])
        if "ghost" in e.flags:
            n1 += float(d.get("grid_ghost_add", aa.get("ghost", 0)) if grid else aa.get("ghost", 0))
        if n1:
            bd["N1"] = n1
        bal = 0.0
        b = self.bal.get((sec, v.id), 0)
        if b:
            bc = float(d.get("bal_cap", 12))
            bal = max(-bc, min(bc, float(b)))
            bd["bal"] = bal
        S: Dict[str, float] = {}
        L: Dict[str, float] = {}
        mel = v.id in c.melody_voices
        ph = self.phrase_of(u)
        if ph is not None:
            k = self.ph_index[id(ph)]
            amp = float(d.get("arch_dyn_amp", 0)) if self.opts.get("arch", sec) == "on" else 0.0
            if ph.inferred:
                amp *= 0.5
            if amp:
                x = float((u - ph.u0) / (ph.u1 - ph.u0))
                val = amp * (arch_shape(ph.arch or "arch", x, self.ph_xp[k]) - self.ph_mean[k])
                S["arch"] = val if mel else val / 2
            if mel and ph.peak_u is not None and u == ph.peak_u and d.get("peak_add"):
                S["peak"] = float(d["peak_add"])
            if mel and k in self.ph_median and (d.get("register_up") or d.get("register_down")):
                diff = sn.midi - self.ph_median[k]
                if diff > 0:
                    S["register"] = min(diff * float(d["register_up"]), float(d["register_up_cap"]))
                elif diff < 0:
                    S["register"] = -min(-diff * float(d["register_down"]), float(d["register_down_cap"]))
        accented = bool(marks_here) or bool({"accent", "marcato"} & e.artic)
        ma = d.get("metric_add", [])
        if not accented and ma:
            w = min(c.weight(u), len(ma) - 1)
            if ma[w]:
                S["metric"] = float(ma[w])
        sp = c.uspan_at(u)
        if sp is not None and not sp.blocked and sp.chord is not None and sp.span.ok and u == sp.u0:
            ch = sp.chord
            if d.get("tension_add") and ((ch.numeral == 5 and ch.upper) or (ch.numeral == 7 and not ch.upper)):
                S["tension"] = float(d["tension_add"])
        if d.get("resolution_add"):
            for cd in self.cads:
                if cd.u == u and cd.ctype in ("PAC", "IAC", "DC"):
                    S["resolution"] = float(d["resolution_add"])
                    break
        lab = self.nct_label.get(self._line_event(sn))
        if lab and d.get("appoggiatura_add"):
            S["appoggiatura"] = float(d["appoggiatura_add"])
        if self.resolution_of.get(self._line_event(sn)) and d.get("resolution_note_add"):
            S["resolution_note"] = float(d["resolution_note_add"])
        ra = d.get("role_add", {})
        if ra.get(v.role):
            L["role"] = float(ra[v.role])
        if len(e.heads) >= 2:
            ps = sorted(h.pitch.midi for h in e.heads)
            if v.role == "melody" and sn.midi == ps[-1] and d.get("voicing_top"):
                L["voicing"] = float(d["voicing_top"])
            elif v.role == "accomp":
                if sn.midi == ps[0] and d.get("voicing_bass"):
                    L["voicing"] = float(d["voicing_bass"])
                elif sn.midi not in (ps[0], ps[-1]) and d.get("voicing_inner"):
                    L["voicing"] = float(d["voicing_inner"])
        if v.role in ("accomp", "figuration") and d.get("figuration_decay"):
            inst = c.insts[c.inst_at(u)]
            meas = self.s.measure(inst.m)
            bl = c.beat_len(u)
            pos = u - inst.abs_u + meas.pad_left
            beat_start = inst.abs_u - meas.pad_left + bl * math.floor(pos / bl)
            if any(o.voice == sn.voice and beat_start <= o.onset_u < u for o in self._voice_notes(sn.voice)):
                L["figuration"] = float(d["figuration_decay"])
        rn = self.repeat_n.get(sn.id, 0)
        if rn and d.get("repeat_decay"):
            L["repeat"] = max(float(d["repeat_decay_cap"]), rn * float(d["repeat_decay"]))
        if extra_l:
            L.update(extra_l)
        if any(us <= u < us + c.beat_len(us) for us in self.subito_us):
            if S:
                bd["subito_zeroed"] = True
            S = {}
        tot = sum(S.values()) + sum(L.values())
        rc = float(d.get("rule_dyn_cap", 10))
        if abs(tot) > rc:
            self.cnt["dyn_cap"] = self.cnt.get("dyn_cap", 0) + 1
            bd["rule_capped"] = True
        rule = max(-rc, min(rc, tot))
        for k2, x in S.items():
            bd[k2] = round(x, 3)
        for k2, x in L.items():
            bd[k2] = round(x, 3)
        bd["rule_sum"] = round(rule, 3)
        x = V0 + n1 + bal + rule
        if cap is not None:
            x = min(x, cap)
        lo, hi = d.get("v_range", [1, 127])
        x = max(float(lo), min(float(hi), x))
        curve = (self.inst.get(p.id) or {}).get("velocity_curve")
        x = calibrate(x, curve)
        return max(1, min(127, round_half_up(x))), bd

    def _voice_notes(self, vid):
        cache = getattr(self, "_vn", None)
        if cache is None:
            cache = self._vn = {}
            for sn in self.c.notes:
                cache.setdefault(sn.voice, []).append(sn)
        return cache.get(vid, [])

    def _line_event(self, sn) -> str:
        return sn.src_event
