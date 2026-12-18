"""P8 ペダル（演奏層 §10・§11.2）。ピアノのパートだけ。CC64（0・64・127）の列を作る。

優先順位: 手書きのイベント（down・up・change・half）＞ 手書きの区間（on>・off>）＞ 方式（harmony・auto）。
濁りの防止とレガートの補助は、方式による自動のペダルの範囲（手書きの無いところ）でだけ使う。

D-F4-1（印象派演奏プロファイル I4）: 宣言されたオスティナート（motif:／motif <track>: の反復 `rep`）の
隣接構成音どうしの blur guard を弱める opt-in ロジックを追加（§後述 _ostinato_exempt_pairs）。
"""
from __future__ import annotations

from fractions import Fraction
from typing import Dict, List, Optional, Tuple

from ..ir import Pitch, parse_pitch
from .model import PedalEvent

F = Fraction
PIANO_SOURCES = ("salamander", "piano", "keystation", "grand")


def chord_members_both(ctx, u, p1: int, p2: int) -> bool:
    """展開した位置 u の和声記号で、2つの音（MIDI）がどちらも構成音か（v0.7、項目5）。"""
    sp = ctx.uspan_at(u) if u is not None else None
    if sp is None or sp.blocked or sp.chord is None or not getattr(sp.span, "ok", False):
        return False
    ch = sp.chord
    return all(ch.member_of(Pitch.from_midi(p))[0] is not None for p in (p1, p2))


def is_piano(part) -> bool:
    src = (part.source or "").lower()
    return not part.percussion and (any(src.startswith(x) for x in PIANO_SOURCES) or src in ("gm:0", "gm:1"))


class PedalBuilder:
    def __init__(self, ctx, prof: dict, opts, curve, notes, counters, tracks, instruments):
        self.c = ctx
        self.s = ctx.s
        self.pd = prof["pedal"]
        self.opts = opts
        self.curve = curve
        self.notes = notes  # PerfNote
        self.cnt = counters
        self.tinfo = {t.part: t for t in tracks}
        self.inst = instruments
        reg = parse_pitch(str(self.pd.get("blur_register", "C4")))
        self.blur_reg = reg.midi if reg else 60
        self.delay = float(self.pd.get("pedal_down_delay_ms", 50)) / 1000.0
        self.manual_regions: Dict[str, List[Tuple[float, float]]] = {}
        self._ost_exempt_enabled = bool(self.pd.get("blur_guard_ostinato_exempt", False))
        self._ost_exempt_u_pairs = self._build_ostinato_exempt_pairs() if self._ost_exempt_enabled else set()

    def build(self) -> List[PedalEvent]:
        out: List[PedalEvent] = []
        for p in self.s.parts:
            if is_piano(p):
                out.extend(self._part(p))
        out.sort(key=lambda e: (e.t, e.value != 0, e.track))
        return out

    # ------------------------------------------------------------ 区間ごとの判断
    def _mode(self, u) -> str:
        return self.opts.get("pedal", self.c.section_at(u))

    def _auto_ok(self, sp, part) -> Tuple[bool, str]:
        c, pd = self.c, self.pd
        if sp.u1 - sp.u0 < F(pd.get("auto_min_span_beats", 1)) * c.beat_len(sp.u0):
            return False, "short_span"
        sns = [sn for sn in c.notes if sn.part == part.id and sp.u0 <= sn.onset_u < sp.u1]
        if not sns:
            return False, "no_notes"
        stacc = sum(1 for sn in sns if {"staccato", "staccatissimo"} & c.events[sn.src_event][2].artic)
        if stacc * 2 >= len(sns):
            return False, "staccato"
        seq = self._skeleton_bass(sp)
        if seq is None:
            # 骨格が無いとき（v0.6 と同じ）: 第2段の各 onset の最低音の列
            staves = {v.staff for v in part.voices}
            low_staff = 2 if 2 in staves else min(staves)
            lows: Dict[Fraction, tuple] = {}
            for sn in sns:
                if sn.staff != low_staff:
                    continue
                cur = lows.get(sn.onset_u)
                if cur is None or sn.midi < cur[0]:
                    lows[sn.onset_u] = (sn.midi, sn.dur_u)
            seq = [lows[u] for u in sorted(lows)]
        for (p0, d0), (p1, _) in zip(seq, seq[1:]):
            if 1 <= abs(p1 - p0) <= 2 and d0 < 2:
                return False, "stepwise_bass"
        # v0.7（D-152）: 骨格のバスは拍ごとなので、拍の中を音階で駆ける低音（G3 F3 Eb3 D3 …）は見えない。
        # 第2段の最低音の列で、同じ向きの順次進行が auto_scale_run_steps 回以上続けば、条件2を満たさないとする
        # （分散和音の構成音どうしの2度は1回で終わるので、これには当たらない）
        need = int(pd.get("auto_scale_run_steps", 3))
        if need > 0 and self._scale_run(sp, part, sns) >= need:
            return False, "scale_run"
        tempo_ok = self.curve.bpm_at(sp.u0) <= float(pd.get("auto_tempo_max", 132))
        if tempo_ok:
            return True, "tempo"
        if any(any(o.kind == "arp" for o in c.events[sn.src_event][2].orns) for sn in sns):
            return True, "arp"
        if self._broken_chord(sp, part):
            return True, "broken_chord"
        return False, "tempo"

    def _scale_run(self, sp, part, sns) -> int:
        staves = {v.staff for v in part.voices}
        low_staff = 2 if 2 in staves else min(staves)
        lows: Dict[Fraction, int] = {}
        for sn in sns:
            if sn.staff == low_staff and (sn.onset_u not in lows or sn.midi < lows[sn.onset_u]):
                lows[sn.onset_u] = sn.midi
        seq = [lows[u] for u in sorted(lows)]
        best = run = 0
        prev_sign = 0
        for p0, p1 in zip(seq, seq[1:]):
            d = p1 - p0
            if 1 <= abs(d) <= 2:
                sign = 1 if d > 0 else -1
                run = run + 1 if sign == prev_sign else 1
                prev_sign = sign
            else:
                run, prev_sign = 0, 0
            best = max(best, run)
        return best

    def _skeleton_bass(self, sp):
        """v0.7（項目5）: auto の条件2を、lint S4 の骨格のバス（拍ごと）の列で見る。同じ音が続く拍はまとめ、
        [(midi, その音が続いた長さ ql)] を返す。分散和音の構成音どうしの2度（増六の Ab–F#、V7 の F–G）を
        「音階的なバス」と読まないため。骨格が無ければ None。"""
        a = self.c.analysis
        if a is None or not getattr(a, "skel", None) or sp.span is None:
            return None
        pts = [p for p in a.skel if p.span is sp.span and p.b is not None]
        if not pts:
            return None
        runs: List[list] = []
        for p in pts:
            if runs and runs[-1][0] == p.b.midi:
                continue
            runs.append([p.b.midi, p.t])
        out = []
        for k, (m, t0) in enumerate(runs):
            t1 = runs[k + 1][1] if k + 1 < len(runs) else sp.span.end
            out.append((m, t1 - t0))
        return out

    def _broken_chord(self, sp, part) -> bool:
        ch = sp.chord
        if ch is None or not sp.span.ok:
            return False
        acc = [sn for sn in self.c.notes if sn.part == part.id and sp.u0 <= sn.onset_u < sp.u1
               and self.c.voice_obj[sn.voice].role in ("accomp", "figuration")]
        if len({sn.onset_u for sn in acc}) < 3:
            return False
        pcs = set()
        for sn in acc:
            if ch.member_of(Pitch.from_midi(sn.midi))[0] is None:
                return False
            pcs.add(sn.midi % 12)
        return len(pcs) >= 2

    # ------------------------------------------------------------ 1つのパート
    def _part(self, part) -> List[PedalEvent]:
        c, curve, pd = self.c, self.curve, self.pd
        t = self.tinfo[part.id]
        half_ok = bool((self.inst.get(part.id) or {}).get("half_pedal_supported", False))
        manual = [x for x in ((self.s.perf or {}).get("ped") or []) if x["part"] == part.id]
        man_points: List[Tuple[Fraction, str]] = []
        man_ranges: List[Tuple[Fraction, Fraction, str]] = []
        for x in manual:
            for u in c.written_to_u(x["start"]):
                if x["end"] is None:
                    man_points.append((u, x["kind"]))
                else:
                    man_ranges.append((u, u + (self.s.abs_w(x["end"]) - self.s.abs_w(x["start"])), x["kind"]))
        man_points.sort()
        # 手書きのイベントの間（down/change/half から次の up まで）は自動を止める
        regions: List[Tuple[Fraction, Fraction]] = []
        open_at = None
        for u, k in man_points:
            if k in ("down", "change", "half") and open_at is None:
                open_at = u
            elif k == "up" and open_at is not None:
                regions.append((open_at, u))
                open_at = None
        if open_at is not None:
            regions.append((open_at, c.total_u))

        def in_regions(u, lst):
            return any(a <= u < b for a, b in lst)

        part_notes = [n for n in self.notes if n.part == part.id]
        evs: List[Tuple[float, int, str]] = []
        auto_down_spans: List[Tuple[float, float]] = []
        decisions = []
        if c.uspans:
            for sp in c.uspans:
                mode = self._mode(sp.u0)
                forced = None
                for a, b, k in man_ranges:
                    if a <= sp.u0 < b:
                        forced = k
                if in_regions(sp.u0, regions):
                    use, why = None, "manual"
                elif forced == "off":
                    use, why = False, "manual_off"
                elif forced == "on":
                    use, why = (not sp.blocked), ("manual_on" if not sp.blocked else "blocked_by:E2119")
                elif sp.blocked:
                    use, why = False, "blocked_by:E2119"
                elif mode == "harmony":
                    use, why = True, "harmony"
                elif mode == "auto":
                    use, why = self._auto_ok(sp, part)
                else:
                    use, why = False, "off"
                decisions.append((sp, use, why))
        down = False
        down_start = None
        for i, (sp, use, why) in enumerate(decisions):
            if use is None:
                continue
            onsets = sorted({n.u for n in part_notes if n.u is not None and sp.u0 <= n.u < sp.u1})
            if use:
                if not onsets:
                    continue
                t0 = curve.sec(sp.u0) if down else curve.sec(onsets[0])
                if down:
                    evs.append((curve.sec(sp.u0), 0, "harmony_change"))
                    auto_down_spans.append((down_start, curve.sec(sp.u0)))
                evs.append((t0 + self.delay, 127, "harmony_change"))
                down, down_start = True, t0 + self.delay
                # 休符（パートの全声部が rest_release_beats 以上休む）
                for ru0, ru1, rest_ferm in self._rests(part, sp):
                    up_t = curve.sec_off(ru1) if rest_ferm else curve.sec(ru0)
                    if not down:
                        continue
                    evs.append((up_t, 0, "rest"))
                    auto_down_spans.append((down_start, up_t))
                    down = False
                    later = [u for u in onsets if u >= ru1]
                    if later and later[0] < sp.u1:
                        tt = curve.sec(later[0]) + self.delay
                        evs.append((tt, 127, "rest"))
                        down, down_start = True, tt
            else:
                if down:
                    evs.append((curve.sec(sp.u0), 0, "harmony_change"))
                    auto_down_spans.append((down_start, curve.sec(sp.u0)))
                    down = False
        # 継ぎ目
        for su in c.seams:
            t_s = curve.sec_before(su)
            if self._state_at(evs, t_s):
                evs.append((t_s, 0, "seam"))
                nx = sorted(n.u for n in part_notes if n.u is not None and n.u >= su)
                sp = c.uspan_at(su)
                if nx and sp is not None and any(d[0] is sp and d[1] for d in decisions):
                    evs.append((curve.sec(nx[0]) + self.delay, 127, "seam"))
        evs = self._normalize(evs)
        # 濁りの防止（自動の踏んでいる区間の中だけ）
        mode_any = any(self._mode(sp.u0) in ("harmony", "auto") for sp in c.uspans) if c.uspans else False
        if mode_any:
            evs = self._normalize(evs + self._blur_guard(part, part_notes, evs, regions))
            evs = self._normalize(evs + self._legato_assist(part, part_notes, evs, decisions, regions))
        # 手書き
        for u, k in man_points:
            tt = curve.sec(u)
            if k == "down":
                evs.append((tt, 127, "manual"))
            elif k == "up":
                evs.append((tt, 0, "manual"))
            elif k == "change" or (k == "half" and not half_ok):
                evs.append((tt, 0, "manual"))
                evs.append((tt + self.delay, 127, "manual"))
            elif k == "half":
                evs.append((tt, 64, "manual"))
        for a, b, k in man_ranges:
            if k == "off":
                evs.append((curve.sec(a), 0, "manual"))
        self.manual_regions[part.id] = [(curve.sec(a), curve.sec(b)) for a, b in regions] + \
            [(curve.sec(a), curve.sec(b)) for a, b, k in man_ranges if k == "on"]
        evs = self._normalize(evs)
        # 曲の終わり
        if part_notes and self._state_at(evs, float("inf")):
            last = max(n.off for n in part_notes)
            evs.append((last + float(pd.get("final_release_sec", 0.6)), 0, "end"))
        evs = self._normalize(evs)
        self.decisions = getattr(self, "decisions", {})
        self.decisions[part.id] = [{"u0": str(sp.u0), "u1": str(sp.u1), "pedal": use, "why": why}
                                   for sp, use, why in decisions]
        return [PedalEvent(part.id, t.channel, tt, v, r, t.index) for tt, v, r in evs]

    # ------------------------------------------------------------ D-F4-1: オスティナート免除
    def _build_ostinato_exempt_pairs(self):
        """宣言されたオスティナート（motif:／`motif <track>:` の反復 `rep`）の、隣接する構成音どうしの
        u 位置の組を集めて返す（{(part_id, u_a, u_b), ...}、u_a < u_b）。

        `pedal.blur_guard_ostinato_exempt` が真のプロファイルでのみ呼ばれる（呼び出し側で判定）。
        キー自体が無いプロファイル（classical_early など）は self.pd.get(...) が常に False を返すため、
        このメソッドの呼び出しごと起きず、出力はバイト不変。

        判定方針（D-F4-1）: `motif <track>: 位置 id rep` という「文字どおりの繰り返し」の出現だけを
        免除対象にする。最初の出現（ops が空、または tonal など rep 以外の変形）は免除しない
        ――そこが「本物の最初の確立」であり、濁りの警告（perflint W3010 相当）が残るべき場所だから。
        免除は motif の全構成音（1..k）どうしの隣接ペアに限る。`core` は motif_match.py の frag
        判定（同一性の核）のための範囲であり、blur guard の免除範囲とは意味が異なる
        ―― I4 の m1（D3 C3 Eb3 D3, core=1-3）では、実際に blur_intervals=[1] で発火する唯一の
        組は 3 番目(Eb3)→4 番目(D3) の半音下行（core の外）なので、core に限定すると免除が効かない。
        """
        out = set()
        plan = getattr(self.s, "plan", None) or {}
        motifs = {m["id"]: m for m in (plan.get("motifs") or [])}
        occs = plan.get("occurrences") or []
        if not motifs or not occs:
            return out
        c = self.c
        for occ in occs:
            ops = (occ.get("ops") or "").strip()
            if ops != "rep":
                continue  # 最初の出現・rep 以外の変形は免除しない（本物の濁りを残す）
            M = motifs.get(occ.get("motif"))
            if M is None or M.get("kind") != "melodic":
                continue
            scope = occ.get("scope") or []
            if len(scope) != 2:
                continue
            part_id = self._scope_part_id(scope)
            if part_id is None:
                continue
            ioi = [F(x) for x in (M.get("ioi") or [])]
            k = len(ioi) + 1
            if k < 2:
                continue
            pos = occ.get("pos")
            if not pos or len(pos) != 2:
                continue
            try:
                u0s = c.written_to_u((int(pos[0]), F(pos[1])))
            except Exception:
                continue
            for u0 in u0s:
                us = [u0]
                for d in ioi:
                    us.append(us[-1] + d)
                # motif 全体（1..k）の構成音どうしの隣接ペア
                for ua, ub in zip(us, us[1:]):
                    lo, hi = (ua, ub) if ua <= ub else (ub, ua)
                    out.add((part_id, lo, hi))
        return out

    def _scope_part_id(self, scope) -> Optional[str]:
        kind, name = scope[0], scope[1]
        if kind == "part":
            return name
        if kind == "voice":
            return self.c.part_of_voice.get(name)
        return None

    def _ostinato_exempt(self, part_id: str, ua, ub) -> bool:
        if not self._ost_exempt_u_pairs:
            return False
        lo, hi = (ua, ub) if ua <= ub else (ub, ua)
        return (part_id, lo, hi) in self._ost_exempt_u_pairs

    @staticmethod
    def _state_at(evs, t) -> bool:
        st = 0
        for tt, v, _ in sorted(evs, key=lambda e: (e[0], e[1] != 0)):
            if tt <= t:
                st = v
        return st > 0

    @staticmethod
    def _normalize(evs):
        """時刻順に並べ、状態の変わらないイベントを除く（同じ時刻は「上げ」を先に）。"""
        evs = sorted(evs, key=lambda e: (round(e[0], 9), e[1] != 0, e[1]))
        out, st = [], 0
        for tt, v, r in evs:
            if v == st and not (out and abs(out[-1][0] - tt) < 1e-9):
                continue
            if out and abs(out[-1][0] - tt) < 1e-9 and out[-1][1] == v:
                continue
            out.append((tt, v, r))
            st = v
        # 同じ時刻の「踏む → 上げる」のような打ち消しは、最後の値だけ残す
        res = []
        for e in out:
            if res and abs(res[-1][0] - e[0]) < 1e-9 and res[-1][1] != 0 and e[1] == 0:
                res.pop()
            res.append(e)
        final, st = [], 0
        for tt, v, r in res:
            if v == st:
                continue
            final.append((tt, v, r))
            st = v
        return final

    def _rests(self, part, sp):
        """[u0, u1, フェルマータの有無]。パートのすべての声部が rest_release_beats 以上休む区間。"""
        c = self.c
        need = F(self.pd.get("rest_release_beats", 1)) * c.beat_len(sp.u0)
        sns = [sn for sn in c.notes if sn.part == part.id]
        busy = sorted((sn.onset_u, sn.onset_u + sn.dur_u) for sn in sns
                      if sn.onset_u < sp.u1 and sn.onset_u + sn.dur_u > sp.u0)
        out = []
        cur = sp.u0
        for a, b in busy:
            if a > cur and a - cur >= need and cur > sp.u0:
                out.append((cur, a))
            cur = max(cur, b)
        if sp.u1 - cur >= need and cur > sp.u0:
            out.append((cur, sp.u1))
        res = []
        for a, b in out:
            ferm = False
            for vv in part.voices:
                for k in c.inst_of_m.get(c.insts[c.inst_at(a)].m, []):
                    inst = c.insts[k]
                    for e in self.s.events_in(vv, inst.m):
                        if e.kind == "rest" and e.fermata and inst.abs_u + e.off == a:
                            ferm = True
            res.append((a, b, ferm))
        return res

    def _down_intervals(self, evs) -> List[Tuple[float, float]]:
        out, st, t0 = [], 0, None
        for tt, v, _ in evs:
            if v > 0 and st == 0:
                t0 = tt
            elif v == 0 and st > 0:
                out.append((t0, tt))
            st = v
        if st > 0:
            out.append((t0, float("inf")))
        return out

    def _blur_guard(self, part, part_notes, evs, regions) -> List[tuple]:
        c, curve = self.c, self.curve
        ints = self._down_intervals(evs)
        steps = set(int(x) for x in self.pd.get("blur_intervals", [1, 2]))
        lows = sorted([n for n in part_notes if n.pitch < self.blur_reg and n.kind == "note"], key=lambda n: n.on)
        out = []
        for i, b in enumerate(lows):
            if b.u is None or any(ra <= b.u < rb for ra, rb in regions):
                continue
            seg = next(((a0, a1) for a0, a1 in ints if a0 <= b.on < a1), None)
            if seg is None:
                continue
            for a in lows[:i]:
                # a がこのペダルの中で響いている（ペダルを踏む前から鳴っていて、踏んだ時にまだ鳴っている場合も含む）
                if a.on < b.on and (a.on >= seg[0] - 1e-9 or a.off > seg[0]) and abs(a.pitch - b.pitch) in steps:
                    if self._ost_exempt_enabled and self._ostinato_exempt(part.id, a.u, b.u):
                        continue  # D-F4-1: 宣言されたオスティナートの反復構成音どうしの隣接は免除
                    if chord_members_both(c, b.u, a.pitch, b.pitch):
                        continue  # v0.7（項目5）: どちらも今の和音の構成音（分散和音の中の2度）は濁りとしない
                    tt = curve.sec(b.u)
                    out.append((tt, 0, "blur_guard"))
                    out.append((tt + self.delay, 127, "blur_guard"))
                    self.cnt["blur_guard"] = self.cnt.get("blur_guard", 0) + 1
                    break
        return out

    def _legato_assist(self, part, part_notes, evs, decisions, regions) -> List[tuple]:
        c, pd = self.c, self.pd
        ints = self._down_intervals(evs)
        off_spans = [(sp.u0, sp.u1) for sp, use, why in decisions if use is False and why not in
                     ("manual_off", "blocked_by:E2119", "off")]
        if not off_spans:
            return []
        leap = int(pd.get("legato_assist_leap", 10))
        ioi = float(pd.get("legato_assist_ioi_sec", 0.35))
        dn_ms = float(pd.get("legato_assist_down_ms", 30)) / 1000.0
        mel = sorted([n for n in part_notes if n.voice in c.melody_voices and n.kind == "note"], key=lambda n: n.on)
        out = []
        for a, b in zip(mel, mel[1:]):
            if a.u is None or b.u is None:
                continue
            if not any(x <= a.u < y and x <= b.u < y for x, y in off_spans):
                continue
            st = self._slur_of(a)
            if st != "slur":
                continue
            if abs(b.pitch - a.pitch) <= leap or b.on - a.on >= ioi:
                continue
            if c.uspan_at(a.u) is not c.uspan_at(b.u):
                continue
            if any(x0 <= a.on < x1 for x0, x1 in ints):
                continue
            out.append((a.on + dn_ms, 127, "legato_assist"))
            out.append((b.on + self.delay, 0, "legato_assist"))
            self.cnt["legato_assist"] = self.cnt.get("legato_assist", 0) + 1
        return out

    def _slur_of(self, pn) -> Optional[str]:
        sn = next((s for s in self.c.notes if s.id == pn.id.split("#")[0]), None)
        if sn is None:
            return None
        nb = getattr(self, "slur_lookup", None)
        if nb is None:
            return None
        return nb.get(sn.src_event)
