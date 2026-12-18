"""S4: 様式（lint 仕様 §14–§16・§18.1。分野21 和声・22 声部進行・23 旋律・25 調）。

- 閾値はプロファイル（lint/profiles/*.json の "s4"）の初期値。未校正（uncalibrated）。
- 予算（§10.3）は engine.apply_budgets() が掛ける。ここでは所見に予算のキーと厳格文脈の印を付ける。
- 和声記号の解決は theory.resolve()（music21 があれば music21、無ければ内蔵の解決器）。
"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

from ..diagnostics import DiagBag, Diagnostic
from ..ir import HarmonyAnn, Pitch
from ..theory import (HAVE_MUSIC21, Key, generic, interval_name, is_d5, is_leap, is_P5, is_P8_or_P1,
                      is_perfect, is_step, key_correlations, key_label, key_of, parse_key_name, pc, semis,
                      TKP_MAJOR, TKP_MINOR)
from ..views import seams
from .engine import LintContext, StageInterface, register_stage
from .views4 import (HarmIndex, Timeline, harmony_track, nct, phrases, real_voices, skeleton, sounding_at,
                     strict_zones, voice_lines)

F = Fraction

NOT_IMPLEMENTED = {"W2126": "needs_calibration", "I2127": "needs_calibration", "W2135": "needs_calibration",
                   "I2134": "needs_calibration", "I2308": "needs_calibration"}


class Analysis:
    """S4 の規則が共有する前計算。"""

    def __init__(self, ctx: LintContext):
        sc = ctx.score
        self.ctx, self.s = ctx, sc
        self.cfg = ctx.profile.get("s4", {})
        self.tl = Timeline(sc)
        self.spans = harmony_track(sc, self.tl, ctx.profile.get("rn_backend", "auto"))
        self.hx = HarmIndex(self.spans)
        self.part = next((p for p in sc.parts if not p.percussion and p.voices), None)
        voices = self.part.voices if self.part else []
        self.roles = {v.id: v.role for v in voices}
        mel = [v for v in voices if v.role == "melody"]
        if not mel:
            mel = [v for v in voices if v.staff == 1 and v.voice == 1]
        self.melody = mel[0].id if mel else None
        last_staff = len(self.part.staves) if self.part else 1
        self.bass_voices = [v.id for v in voices
                            if v.role in ("bass", "accomp", "figuration") or (last_staff > 1 and v.staff == last_staff)]
        self.fig_voices = {v.id for v in voices if v.role == "figuration"}  # v0.7（項目7-2）
        self.lines = voice_lines(sc, self.tl, {v.id for v in voices})
        nct_voices = {v.id for v in voices if v.role in ("melody", "inner", "bass")}
        if self.melody:
            nct_voices.add(self.melody)
        self.ncts = nct(sc, self.tl, self.hx, {k: v for k, v in self.lines.items() if k in nct_voices},
                        self.roles)
        self.zones = strict_zones(sc, self.tl, self.hx)
        self.skel = skeleton(sc, self.tl, self.hx, self.lines, self.melody, self.bass_voices, self.ncts,
                             self.zones, self.fig_voices)
        self.real = real_voices(sc, self.tl, self.lines)
        self.phr = phrases(sc, self.tl, ctx.plan)

    def strict(self, t) -> bool:
        return any(a <= t < b for a, b in self.zones)

    def note_src(self, note) -> Tuple[Optional[int], Optional[int]]:
        if note is None:
            return None, None
        for _, v in self.s.voices():
            if v.id == note.voice.split("#")[0]:
                for e in v.events:
                    if e.id == note.event_id and e.src:
                        return e.src.line, e.src.col
        return None, None

    def where(self, t):
        m, off = self.tl.pos(t)
        meas = self.s.measure(m)
        full = off + meas.pad_left
        bl = meas.beat_len
        b = int(full // bl) + 1
        rem = (full - (b - 1) * bl) * 4
        beat = str(b) if rem == 0 else f"{b}+{rem.numerator if rem.denominator == 1 else f'{rem.numerator}/{rem.denominator}'}"
        return {"section": meas.section, "bar": meas.bar, "m": m, "number": meas.number, "beat": beat}


def _name(p: Optional[Pitch]) -> str:
    return p.name if p else "—"


def _pcname(p: Pitch) -> str:
    """オクターヴ無しの音名（F#、Bb）。"""
    return p.step + {-2: "bb", -1: "b", 0: "", 1: "#", 2: "##"}[p.alter]


class S4Harmony(StageInterface):
    stage = "S4"
    implemented = True
    codes = ("W2110", "W2111", "W2112", "E2119", "W2120", "W2121", "W2122", "W2131", "W2132",
             "W2201", "W2202", "W2203", "W2205", "W2206", "W2207", "W2210", "W2211", "W2215", "I2216", "I2217",
             "W2301", "W2302", "W2303", "I2303b", "W2304", "W2305", "I2306", "W2307", "W2501", "W2503")
    # v1.0 の W2025・W2447・W2448（lint/ensemble.py）は codes に足さない（level=basic の skipped_rules の
    # 中身を v0.9 と同じに保つため。D-1002）
    needs = ("harm",)

    # ------------------------------------------------------------ 入口
    def run(self, ctx: LintContext) -> List[Diagnostic]:
        a = Analysis(ctx)
        self.a, self.bag = a, DiagBag()
        # D-R3-2: self は register_stage() で一度だけ生成されるシングルトンなので、
        # セクションID単位のキャッシュを呼び出しごとに作り直す（さもないと別の Score の
        # 同名セクション（既定の "A" など）の結果が残り、scale: 宣言の抑制が効かなくなる。
        # 詳細は docs/scale-set-declaration-spec.md §9 を参照）。
        self._scale_pcs_cache = {}
        ctx.s4_analysis = a  # S5 が使い回す（第III部 §32.1）
        ctx.stats["S4"] = self.stats(a)
        for code, why in NOT_IMPLEMENTED.items():
            ctx.extra_skipped.append({"rule": code, "reason": why})
        if not a.spans:
            ctx.extra_skipped.append({"stage": "S4", "reason": "missing:harm"})
            return []
        if ctx.plan is None:
            ctx.extra_skipped.append({"rule": "W2503", "reason": "needs_plan"})
        # 分野21 のうち W2110 と E2119（判定の前提）
        self.bass_vs_annotation()
        blocked = self.e2119()
        # 分野21（残り）・22: E2119 のセクションでは動かさない
        self.blocked = blocked
        ctx.s4_blocked = set(blocked)
        self.members()
        self.nct_rules()
        self.harmony_rhythm()
        self.outer_voices()
        self.seam_parallels()
        self.inner_parallels()
        self.resolutions()
        self.crossing_spacing()
        # 分野23・25
        self.melody_rules()
        self.key_rules()
        # v1.0 B1・B2・B3: 合奏の骨格とパートをまたぐ検査（合奏の楽譜だけ。ピアノ独奏では何もしない）。
        # 失敗しても S4 の他の所見を巻き込まない
        try:
            from .ensemble import run_ensemble
            run_ensemble(self, a, ctx)
        except Exception as exc:  # pragma: no cover - 防御
            ctx.extra_skipped.append({"rule": "S4.ensemble", "reason": f"internal_error: {exc!r}"})
        items = [d for d in self.bag.items
                 if not (d.code != "W2110" and d.code != "E2119" and d.code[1:3] in ("21", "22")
                         and d.where.get("section") in blocked)]
        return items

    def stats(self, a: Analysis) -> dict:
        labels = Counter(s.label for segs in a.ncts.values() for s in segs)
        unresolved = [f"{s.ann.rn}@{s.section}" for s in a.spans if s.chord is None]
        backend = a.ctx.profile.get("rn_backend", "auto")
        return {"rn_backend": ("music21" if HAVE_MUSIC21 else "builtin") if backend == "auto" else backend,
                "harmony_spans": len(a.spans), "unresolved": unresolved,
                "nct_labels": dict(sorted(labels.items())), "phrases": [p.src for p in a.phr],
                "melody_voice": a.melody, "bass_voices": a.bass_voices,
                "real_voices": sorted(a.real)}

    # ------------------------------------------------------------ 所見の追加
    def add(self, code, msg, t, note=None, *, track=None, evidence=None, hint=None, bkey=None, wmul=1.0,
            downgrade=False, point=True):
        a = self.a
        line, col = a.note_src(note)
        w = a.where(t)
        d = self.bag.add(code, msg, line=line, col=col, track=track or (note.voice.split("#")[0] if note else None),
                         hint=hint, evidence=evidence, **w)
        # 厳格文脈は「点」の所見だけに効かせる（フレーズ・窓・セクション単位の所見には効かせない。README D-71）
        d.meta.update({"strict": point and a.strict(t), "bkey": bkey or code, "wmul": wmul, "t": t})
        if downgrade:
            d.sev = "info"
            d.meta["downgraded"] = "rule_exception"
        return d

    # ------------------------------------------------------------ 分野21
    def bass_vs_annotation(self):
        a = self.a
        self.w2110_checked: Dict[str, int] = Counter()
        self.w2110_hits: Dict[str, int] = Counter()
        bass_ncts = {vid: segs for vid, segs in a.ncts.items() if a.roles.get(vid) == "bass"}
        for sp in a.spans:
            if not sp.ok or sp.chord.bass is None:
                continue
            pts = [p for p in a.skel if sp.start <= p.t < sp.end and p.b is not None]
            if not pts:
                continue
            p = min(pts, key=lambda x: (x.weight, x.t))
            if p.b_note is not None and p.b_note.voice in bass_ncts:
                seg = next((s for s in bass_ncts[p.b_note.voice] if s.note is p.b_note), None)
                if seg is not None and seg.label in ("P", "AP", "N"):
                    continue
            self.w2110_checked[sp.section] += 1
            if pc(p.b) != pc(sp.chord.bass):
                self.w2110_hits[sp.section] += 1
                self.add("W2110", f"{sp.ann.rn} のバスは {_pcname(sp.chord.bass)} のはずですが、構造上のバスは {p.b.name} です",
                         p.t, p.b_note, evidence={"rn": sp.ann.rn, "bass": p.b.name},
                         hint="バスの音を和声記号に合わせるか、和声記号（転回形）を直してください")

    def e2119(self) -> set:
        lim = self.a.cfg.get("w2110_ratio_error", 0.25)
        blocked = set()
        for sec, n in self.w2110_checked.items():
            if n and self.w2110_hits[sec] / n > lim:
                blocked.add(sec)
                s = self.a.s.section(sec)
                t = self.a.tl.mstart[s.measure_ms[0]]
                self.add("E2119", f"セクション {sec} の和声区間 {n} のうち {self.w2110_hits[sec]} で、バスが和声記号と"
                                  f"合いません（上限 {int(lim * 100)}%）。このセクションの和声・声部進行の判定を止めました",
                         t, point=False, hint="harm: 行の和声記号（特に転回形）と、左手の最低音を見直してください")
        return blocked

    def _sounding_in(self, a0, a1):
        """[a0, a1) で鳴っている音（全声部）。"""
        out = []
        for vid, notes in self.a.lines.items():
            for n in notes:
                if n.start < a1 and n.end > a0:
                    out.append(n)
        return out

    def members(self):
        a = self.a
        for sp in a.spans:
            if not sp.ok or sp.chord.special in ("aug6",):
                continue
            notes = self._sounding_in(sp.start, sp.end)
            have = set()
            for n in notes:
                for h in n.heads:
                    role, how = sp.chord.member_of(h)
                    if role:
                        have.add(role)
                    if how == "enharmonic":
                        self.add("W2112", f"{h.name} は {sp.ann.rn} の構成音 {_pcname(sp.chord.members[role])}"
                                          f" と異名同音です（綴りを揃えてください）",
                                 max(n.start, sp.start), n)
            need = ["3"] + (["7"] if sp.chord.seventh else [])
            missing = [r for r in need if r not in have]
            if missing and notes:
                names = {r: sp.chord.members[r] for r in missing}
                self.add("W2111", f"{sp.ann.rn} に {'・'.join(r + '音（' + _pcname(names[r]) + '）' for r in missing)} がありません",
                         sp.start, evidence={"rn": sp.ann.rn, "missing": missing})

    def _scale_set_pcs(self, t):
        """D-F5-1: 時刻 t が属するセクションに scale: 宣言があれば、その集合の絶対 pc。
        宣言がないセクション・曲では None（= 従来どおり何も免除しない）。
        セクションごとに結果をキャッシュし、同じセクションを何度も読むことによる重い Score.scale_set_of 呼び出しを避ける。
        """
        cache = getattr(self, "_scale_pcs_cache", None)
        if cache is None:
            cache = self._scale_pcs_cache = {}
        m, _off = self.a.tl.pos(t)
        sec_id = self.a.s.measure(m).section
        if sec_id not in cache:
            decl = self.a.s.scale_set_of(sec_id)
            cache[sec_id] = decl.pcs if decl is not None else None
        return cache[sec_id]

    def _in_declared_scale(self, s) -> bool:
        """D-F5-1: その非和声音が、属するセクションに宣言された音の集合の元か。"""
        pcs = self._scale_set_pcs(s.t)
        return pcs is not None and (s.pitch.midi % 12) in pcs

    def nct_rules(self):
        for vid, segs in self.a.ncts.items():
            for s in segs:
                if s.label == "U":
                    if self._in_declared_scale(s):
                        # D-F5-1: 宣言された音の集合（全音音階等）の元であれば、
                        # 「分類できない非和声音（W2120/W2121）」として扱わない。
                        # 未宣言の区間・未宣言の曲では _scale_set_pcs が None を返すので従来通り。
                        continue
                    code = "W2121" if s.strong else "W2120"
                    rn = s.span.ann.rn if s.span else "?"
                    self.add(code, f"{s.pitch.name} は {rn} の構成音でなく、経過音・刺繍音・掛留音・倚音・逸音・先取音の"
                                   f"どれにも当たりません（{'拍の頭' if s.strong else '拍の途中'}）", s.t, s.note,
                             evidence={"label": "U", "rn": rn},
                             hint="和声音にするか、前後を順次進行にして非和声音の形にしてください")
                elif s.label == "S_UNRES":
                    self.add("W2122", f"掛留音 {s.pitch.name} が2度下へ解決していません", s.t, s.note,
                             hint="次の音を2度下の和声音にしてください")

    def harmony_rhythm(self):
        a = self.a
        merged = []
        for sp in a.spans:
            if merged and sp.ann.rn == "=":
                merged[-1] = (merged[-1][0], sp.end, merged[-1][2])
            else:
                merged.append((sp.start, sp.end, sp))
        for i, (t0, t1, sp) in enumerate(merged):
            if a.tl.weight(t0) >= 1:
                for ms in a.s.measures:
                    d = a.tl.mstart[ms.m]
                    if t0 < d < t1 and ms.pad_left == 0:
                        self.add("W2131", f"弱拍で始まった {sp.ann.rn} が、次の小節の頭にまたがっています", d,
                                 evidence={"rn": sp.ann.rn})
                        break
            if sp.ok and sp.ann.rn in ("Cad64", "I64", "i64") and i + 1 < len(merged):
                nsp = merged[i + 1][2]
                if nsp.ok and nsp.chord.numeral == 5 and nsp.chord.upper and nsp.chord.applied_to is None \
                        and a.tl.weight(t0) > a.tl.weight(merged[i + 1][0]):
                    self.add("W2132", f"終止の6-4（{sp.ann.rn}）が、続く {nsp.ann.rn} より弱い拍にあります", t0)

    # ------------------------------------------------------------ 分野22
    def _rest_between(self, vids, t0, t1) -> bool:
        """[t0, t1) の間に、指定した声部すべてが鳴っていない区間が4分音符以上ある。"""
        a = self.a
        cover = []
        for vid in vids:
            for n in a.lines.get(vid, []):
                if n.start < t1 and n.end > t0:
                    cover.append((max(n.start, t0), min(n.end, t1)))
        cover.sort()
        cur = t0
        for s, e in cover:
            if s - cur >= 1:
                return True
            cur = max(cur, e)
        return t1 - cur >= 1

    def _pair_check(self, p, q, emit, where_t, notes, both_res=False):
        """骨格の隣接点 p→q（s, b）の連続・並達・反行・減5→完全5。emit(code, msg, extra)。"""
        if p.s is None or q.s is None or p.b is None or q.b is None or p.nc or q.nc:
            return
        ds, db = semis(p.s, q.s), semis(p.b, q.b)
        if ds == 0 and db == 0:
            return
        res = p.s_kind == "res" or q.s_kind == "res"
        both_move = ds != 0 and db != 0
        similar = both_move and (ds > 0) == (db > 0)
        contrary = both_move and (ds > 0) != (db > 0)
        for test, label in ((is_P5, "5度"), (is_P8_or_P1, "8度")):
            if test(p.b, p.s) and test(q.b, q.s):
                if similar:
                    emit("W2201", f"外声の連続{label}（{p.s.name}/{p.b.name} → {q.s.name}/{q.b.name}）", res)
                    return
                if contrary:
                    emit("W2203", f"外声の反行の{label}（{p.s.name}/{p.b.name} → {q.s.name}/{q.b.name}）", res)
                    return
        if similar and is_perfect(q.b, q.s) and abs(ds) > 2:
            label = "5度" if is_P5(q.b, q.s) else "8度"
            emit("W2202", f"外声の並達{label}（ソプラノが {interval_name(p.s, q.s)} で跳躍: {p.s.name}/{p.b.name} → "
                          f"{q.s.name}/{q.b.name}）", res)
            return
        if similar and is_d5(p.b, p.s) and is_P5(q.b, q.s):
            emit("W2207", f"外声の減5度から完全5度（{p.s.name}/{p.b.name} → {q.s.name}/{q.b.name}）", res)

    def outer_voices(self):
        a = self.a
        if not a.melody:
            return
        for p, q in zip(a.skel, a.skel[1:]):
            if self._rest_between([a.melody], p.t, q.t) or self._rest_between(a.bass_voices, p.t, q.t):
                continue

            def emit(code, msg, res, q=q, p=p):
                hint = {"W2201": "どちらかの声部を反行させるか、片方を保持してください",
                        "W2202": "ソプラノを順次進行で完全音程に入れるか、反行で入ってください"}.get(code)
                self.add(code, msg, q.t, q.s_note or q.b_note,
                         evidence={"s": [p.s.name, q.s.name], "b": [p.b.name, q.b.name],
                                   "intervals": [interval_name(p.b, p.s), interval_name(q.b, q.s)],
                                   "res": res}, hint=hint, downgrade=res)

            self._pair_check(p, q, emit, q.t, None)

    def seam_parallels(self):
        a = self.a
        for fm, to, kind in seams(a.s):
            if fm not in a.tl.mstart or to not in a.tl.mstart:
                continue
            e0 = a.tl.mstart[fm]
            e1 = e0 + a.s.measure(fm).len
            s0 = a.tl.mstart[to]
            last = [p for p in a.skel if e0 <= p.t < e1]
            first = [p for p in a.skel if s0 <= p.t]
            if not last or not first:
                continue
            p, q = last[-1], first[0]

            def emit(code, msg, res, p=p, q=q, fm=fm, to=to):
                if code in ("W2201",):
                    self.add("W2205", f"反復の継ぎ目（{a.s.measure(fm).number} → {a.s.measure(to).number}小節）で"
                                      f"{msg.replace('外声の', '外声が')}", q.t, q.s_note or q.b_note,
                             evidence={"seam": [fm, to]}, downgrade=res)

            self._pair_check(p, q, emit, q.t, None)

    def inner_parallels(self):
        a = self.a
        vids = sorted(a.real)
        outer_top = {a.melody, f"{a.melody}#0"} if a.melody else set()
        basses = {v for v in vids if a.roles.get(v.split("#")[0]) == "bass"}
        for i, va in enumerate(vids):
            for vb in vids[i + 1:]:
                if va.split("#")[0] == vb.split("#")[0] and "#" not in va and "#" not in vb:
                    continue
                if (va in outer_top and vb in basses) or (vb in outer_top and va in basses):
                    continue
                if va.split("#")[0] == vb.split("#")[0] and ("#" not in va or "#" not in vb):
                    continue  # 声部とそれ自身の分解は比べない
                A, B = a.real[va], a.real[vb]
                times = sorted({n.start for n in A} | {n.start for n in B})
                prev = None
                for t in times:
                    x, y = sounding_at(A, t), sounding_at(B, t)
                    cur = (t, x, y)
                    if prev and x and y and prev[1] and prev[2]:
                        px, py = prev[1].pitch, prev[2].pitch
                        dx, dy = semis(px, x.pitch), semis(py, y.pitch)
                        if dx and dy and (dx > 0) == (dy > 0):
                            for test, label in ((is_P5, "5度"), (is_P8_or_P1, "8度")):
                                if test(px, py) and test(x.pitch, y.pitch):
                                    self.add("W2206", f"{va} と {vb} の連続{label}（{px.name}/{py.name} → "
                                                      f"{x.pitch.name}/{y.pitch.name}）", t, x)
                                    break
                    prev = cur

    def _role_class(self, note, sp) -> str:
        """外声（melody・bass、または伴奏の音型の最低音）か内声か。伴奏は和声区間の中の最低音で判断する。"""
        a = self.a
        vid = note.voice.split("#")[0]
        role = a.roles.get(vid, "")
        if role in ("melody", "bass"):
            return "outer"
        if role in ("accomp", "figuration"):
            low = min((min(h.midi for h in n.heads) for v in a.bass_voices for n in a.lines.get(v, [])
                       if n.start < sp.end and n.end > sp.start), default=None)
            return "outer" if low is not None and min(h.midi for h in note.heads) <= low else "inner"
        return "inner"

    def resolutions(self):
        """導音（§15.4）と7音（§15.5）の解決。"""
        a = self.a
        for sp in a.spans:
            if not sp.ok:
                continue
            nsp = a.hx.next(sp)
            if nsp is None or not nsp.ok or nsp.start != sp.end:
                continue
            ch, nch = sp.chord, nsp.chord
            T = nsp.start
            win = a.tl.beat_len(T)
            # ---- 導音
            lt = ch.leading_tone
            if lt is not None:
                tonic_pc = ch.local_key.tpc
                deferred = nch.leading_tone is not None and pc(nch.leading_tone) == pc(lt)
                target = nch.root is not None and (pc(nch.root) == tonic_pc or (
                    pc(nch.root) == (tonic_pc + (9 if ch.local_key.mode == "major" else 8)) % 12))
                if target and not deferred:
                    self._check_voice_resolution(sp, nsp, T, win, lambda h: pc(h) == pc(lt), "lt", lt, ch, nch)
            # ---- 7音
            if ch.seventh and "7" in ch.members and ch.special is None:
                sev = ch.members["7"]
                self._check_voice_resolution(sp, nsp, T, win, lambda h: pc(h) == pc(sev), "7", sev, ch, nch)

    def _check_voice_resolution(self, sp, nsp, T, win, is_target, kind, tone, ch, nch):
        a = self.a
        for vid, notes in a.lines.items():
            role = a.roles.get(vid, "")
            cand = [n for n in notes if n.start < sp.end and n.end > sp.start and any(is_target(h) for h in n.heads)]
            if not cand:
                continue
            n = max(cand, key=lambda x: x.start)
            h = next(h for h in n.heads if is_target(h))
            idx = notes.index(n)
            if idx + 1 < len(notes) and notes[idx + 1].rest_before and notes[idx + 1].start >= sp.end:
                continue  # 休符で途切れた（フレーズの切れ目）。README D-66
            if idx + 1 >= len(notes):
                continue
            if n.end > T:
                if kind == "lt" and nch.leading_tone is not None:
                    continue
            window = [x for x in notes if T <= x.start < T + win]
            held = sounding_at(notes, T)
            if held is not None and held is not n:
                window = [held] + window
            ok = False
            for x in window:
                for y in x.heads:
                    if kind == "lt":
                        if role in ("accomp", "figuration"):
                            ok |= pc(y) == ch.local_key.tpc
                        else:
                            ok |= y.midi == h.midi + 1 and y.step == ch.local_key.tonic[0]
                        # 内声で、次が基本形の I なら 5音へ下がるのを許す
                        if role in ("inner", "accomp", "figuration") and nch.inversion == 0 and \
                                pc(y) == (ch.local_key.tpc + 7) % 12 and self._role_class(n, sp) == "inner":
                            ok = True
                    else:
                        if role in ("accomp", "figuration"):
                            ok |= (pc(h) - pc(y)) % 12 in (1, 2) and \
                                ("CDEFGAB".index(h.step) - "CDEFGAB".index(y.step)) % 7 == 1
                            ok |= pc(y) == pc(h)
                        else:
                            ok |= (generic(h, y) == -1 and is_step(h, y)) or y.midi == h.midi
                        # V43 → I6 で 7音（4̂）が 5̂ へ上がるのを許す
                        if ch.numeral == 5 and ch.inversion == 2 and nch.inversion == 1 and \
                                generic(h, y) == 1 and pc(nch.root) == ch.local_key.tpc:
                            ok = True
            if ok:
                continue
            cls = self._role_class(n, sp)
            if kind == "lt":
                self.add("W2210", f"導音 {h.name}（{sp.ann.rn}）が {nsp.ann.rn} で解決していません", n.start, n,
                         evidence={"voice_class": cls, "from": sp.ann.rn, "to": nsp.ann.rn},
                         hint=f"{nsp.ann.rn} の最初の1拍のうちに、同じ声部で半音上の主音へ進めてください",
                         bkey=f"W2210.{cls}", wmul=1.5 if cls == "outer" else 1.0)
            else:
                self.add("W2211", f"{sp.ann.rn} の7音 {h.name} が {nsp.ann.rn} で2度下へ解決していません", n.start, n,
                         evidence={"voice_class": cls, "from": sp.ann.rn, "to": nsp.ann.rn},
                         hint=f"{nsp.ann.rn} の最初の1拍のうちに、同じ声部で2度下へ進めてください",
                         bkey=f"W2211.{cls}")

    def crossing_spacing(self):
        a = self.a
        part = a.part
        if part is None:
            return
        # 同じ段の voice1 と voice2
        by_staff: Dict[int, Dict[int, str]] = {}
        for v in part.voices:
            by_staff.setdefault(v.staff, {})[v.voice] = v.id
        for st, vs in by_staff.items():
            if 1 in vs and 2 in vs:
                A, B = a.lines.get(vs[1], []), a.lines.get(vs[2], [])
                reported = set()
                for t in sorted({n.start for n in A} | {n.start for n in B}):
                    x, y = sounding_at(A, t), sounding_at(B, t)
                    if x and y and min(h.midi for h in x.heads) < max(h.midi for h in y.heads):
                        key = (x.event_id, y.event_id)
                        if key not in reported:
                            reported.add(key)
                            self.add("W2215", f"第{st}段の声部1（{_name(min(x.heads, key=lambda h: h.midi))}）が声部2"
                                              f"（{_name(max(y.heads, key=lambda h: h.midi))}）より低くなっています", t, x)
        # melody と骨格のバス
        for p in a.skel:
            if p.s is not None and p.b is not None and p.s.midi < p.b.midi and p.s_kind != "res":
                self.add("W2215", f"旋律 {p.s.name} がバス {p.b.name} より低くなっています", p.t, p.s_note)
        # 間隔（I2216）と重なり（I2217）
        vids = [v for v in a.real if "#" in v or v in a.roles]
        times = sorted({n.start for v in vids for n in a.real[v]})
        lim = a.cfg.get("spacing_max", 12)
        last_report = {}
        for t in times:
            cur = []
            for v in vids:
                x = sounding_at(a.real[v], t)
                if x:
                    cur.append((x.pitch.midi, v, x))
            cur.sort(reverse=True)
            if len(cur) >= 3:
                for (hi, vh, xh), (lo, vl, xl) in zip(cur[:-2], cur[1:-1]):
                    if hi - lo > lim and last_report.get((vh, vl)) != (xh.event_id, xl.event_id):
                        last_report[(vh, vl)] = (xh.event_id, xl.event_id)
                        self.add("I2216", f"{vh} と {vl} の間が {hi - lo} 半音あります（1オクターヴ超）", t, xh)
        order = sorted(vids, key=lambda v: -sum(n.pitch.midi for n in a.real[v]) / max(1, len(a.real[v])))
        for up, lo in zip(order, order[1:]):
            U, Lw = a.real[up], a.real[lo]
            for n in Lw:
                pu = [u for u in U if u.end <= n.start and u.end > n.start - 2]
                if pu and n.pitch.midi > pu[-1].pitch.midi:
                    self.add("I2217", f"{lo} の {n.pitch.name} が、直前の {up} の {pu[-1].pitch.name} を越えています", n.start, n)
            for n in U:
                pl = [x for x in Lw if x.end <= n.start and x.end > n.start - 2]
                if pl and n.pitch.midi < pl[-1].pitch.midi:
                    self.add("I2217", f"{up} の {n.pitch.name} が、直前の {lo} の {pl[-1].pitch.name} を下回っています", n.start, n)

    # ------------------------------------------------------------ 分野23
    def melody_rules(self):
        a = self.a
        if not a.melody:
            return
        notes = a.lines.get(a.melody, [])
        cfg = a.cfg
        leap = cfg.get("melody_leap_semis", 6)
        lo_band, hi_band = cfg.get("melody_step_band", [0.25, 0.95])
        min_iv = cfg.get("melody_min_intervals", 4)
        rmin, rmax = cfg.get("melody_range", [4, 24])
        rep_max = cfg.get("repeat_max", 4)

        def same_chord_ct(x, y):
            sx, sy = a.hx.at(x.start), a.hx.at(y.start)
            if sx is None or sx is not sy or not sx.ok:
                return False
            return sx.chord.member_of(x.pitch)[0] is not None and sx.chord.member_of(y.pitch)[0] is not None

        for ph in a.phr:
            seq = [n for n in notes if ph.start <= n.start < ph.end]
            if not seq:
                continue
            down = ph.src == "auto"
            runs, cur = [], []
            for n in seq:
                if cur and n.rest_before:
                    runs.append(cur)
                    cur = []
                cur.append(n)
            if cur:
                runs.append(cur)
            enough = len(seq) >= cfg.get("melody_min_notes", 4)
            # W2301 頂点
            top = max(n.pitch.midi for n in seq)
            occ, prev_top = 0, False
            for n in seq:
                is_top = n.pitch.midi == top
                if is_top and not (prev_top and not n.rest_before):
                    occ += 1
                prev_top = is_top
            if occ >= 2 and enough:
                first = next(n for n in seq if n.pitch.midi == top)
                self.add("W2301", f"フレーズの最高音 {first.pitch.name} が {occ} 回現れます（頂点が1つでない）",
                         first.start, first, downgrade=down, point=False)
            # 音程の規則
            steps = total = 0
            for r in runs:
                for i in range(len(r) - 1):
                    x, y = r[i], r[i + 1]
                    if x.pitch.midi == y.pitch.midi:
                        continue
                    total += 1
                    steps += 1 if is_step(x.pitch, y.pitch) else 0
                    d = semis(x.pitch, y.pitch)
                    g = abs(generic(x.pitch, y.pitch))
                    # W2304
                    if (g % 7 == 1 and abs(d) % 12 == 3) or (g % 7 == 3 and abs(d) % 12 == 6):
                        self.add("W2304", f"旋律の {interval_name(x.pitch, y.pitch)}（{x.pitch.name} → {y.pitch.name}）",
                                 y.start, y)
                    elif g % 7 == 4 and abs(d) % 12 == 6:
                        z = r[i + 2] if i + 2 < len(r) else None
                        if z is None or not (is_step(y.pitch, z.pitch) and (semis(y.pitch, z.pitch) > 0) != (d > 0)):
                            self.add("W2304", f"旋律の減5度（{x.pitch.name} → {y.pitch.name}）が内側へ解決していません",
                                     y.start, y)
                    # W2302
                    if abs(d) >= leap and not same_chord_ct(x, y) and i + 2 < len(r):
                        z = r[i + 2]
                        dz = semis(y.pitch, z.pitch)
                        if not (is_step(y.pitch, z.pitch) and dz != 0 and (dz > 0) != (d > 0)):
                            self.add("W2302", f"{x.pitch.name} → {y.pitch.name} の跳躍（{interval_name(x.pitch, y.pitch)}）の後、"
                                              f"反対方向の順次進行で戻っていません（次は {z.pitch.name}）", y.start, y,
                                     hint="跳躍の後は、反対方向へ2度で戻してください")
                    # W2305
                    if i + 2 < len(r):
                        z = r[i + 2]
                        d2 = semis(y.pitch, z.pitch)
                        if is_leap(x.pitch, y.pitch) and is_leap(y.pitch, z.pitch) and d2 != 0 and \
                                (d > 0) == (d2 > 0) and abs(d + d2) > 12 and \
                                not (same_chord_ct(x, y) and same_chord_ct(y, z)):
                            self.add("W2305", f"同じ方向の跳躍が続き、合計 {abs(d + d2)} 半音です"
                                              f"（{x.pitch.name} → {y.pitch.name} → {z.pitch.name}）", z.start, z)
            if total >= min_iv:
                ratio = steps / total
                if ratio < lo_band:
                    self.add("W2303", f"フレーズの順次進行の比率が {ratio:.0%} です（下限 {lo_band:.0%}、未校正）",
                             seq[0].start, seq[0], evidence={"ratio": round(ratio, 3), "intervals": total},
                             hint="分散和音の跳躍の間に、経過音・刺繍音を入れてください", downgrade=down, point=False)
                elif ratio > hi_band:
                    self.add("I2303b", f"フレーズの順次進行の比率が {ratio:.0%} です（上限 {hi_band:.0%}、未校正）",
                             seq[0].start, seq[0], point=False)
            rng = top - min(n.pitch.midi for n in seq)
            if enough and (rng > rmax or rng < rmin):
                self.add("I2306", f"フレーズの音域が {rng} 半音です（目安 {rmin}–{rmax}）", seq[0].start, seq[0],
                         point=False)
            # W2307
            for r in runs:
                k = 1
                for i in range(1, len(r) + 1):
                    if i < len(r) and r[i].pitch.midi == r[i - 1].pitch.midi:
                        k += 1
                        continue
                    if k > rep_max:
                        n0 = r[i - k]
                        self.add("W2307", f"{n0.pitch.name} が {k} 回続きます", n0.start, n0, downgrade=down, point=False)
                    k = 1

    # ------------------------------------------------------------ 分野25
    def key_rules(self):
        a = self.a
        cfg = a.cfg
        prof = a.ctx.profile.get("key_profile", {})
        major, minor = prof.get("major", TKP_MAJOR), prof.get("minor", TKP_MINOR)
        width = cfg.get("key_window_bars", 4)
        delta = cfg.get("key_delta", 0.10)
        min_run = cfg.get("key_min_windows", 2)
        windows_out = []
        chromatic = total_dur = F(0)
        for sec in a.s.sections:
            ms = sec.measure_ms
            spans_w = [ms[i:i + width] for i in range(0, max(1, len(ms) - width + 1))] if len(ms) >= width else [ms]
            flags = []
            for win in spans_w:
                t0 = a.tl.mstart[win[0]]
                t1 = a.tl.mstart[win[-1]] + a.s.measure(win[-1]).len
                dist = [0.0] * 12
                for notes in a.lines.values():
                    for n in notes:
                        ov = min(n.end, t1) - max(n.start, t0)
                        if ov > 0:
                            for h in n.heads:
                                dist[pc(h)] += float(ov)
                keys = Counter()
                for sp in a.spans:
                    ov = min(sp.end, t1) - max(sp.start, t0)
                    if ov > 0:
                        keys[tuple(sp.ann.key)] += ov
                if not keys or sum(dist) == 0:
                    flags.append(None)
                    continue
                if len(keys) > 1:
                    flags.append(None)  # 転調の途中
                    continue
                intended = key_of(next(iter(keys)))
                cors = key_correlations(dist, major, minor)
                best = max(cors, key=cors.get)
                r_int = cors[(intended.tpc, intended.mode)]
                info = {"bars": [a.s.measure(win[0]).bar, a.s.measure(win[-1]).bar], "section": sec.id,
                        "detected": key_label(*best), "intended": intended.name(),
                        "r_best": round(cors[best], 3), "r_intended": round(r_int, 3)}
                windows_out.append(info)
                flags.append((best != (intended.tpc, intended.mode) and cors[best] - r_int > delta, info, t0))
            k = 0
            while k < len(flags):
                if flags[k] and flags[k][0]:
                    j = k
                    while j < len(flags) and flags[j] and flags[j][0]:
                        j += 1
                    if j - k >= min_run:
                        f0 = flags[k]
                        self.add("W2501", f"小節 {f0[1]['bars'][0]} から {j - k} 個の窓で、鳴っている調が "
                                          f"{f0[1]['detected']} に聞こえます（和声記号は {f0[1]['intended']}）",
                                 f0[2], evidence=f0[1], point=False,
                                 hint="和声記号の調（harm の 'G:' など）を直すか、意図した調の音を増やしてください")
                    k = j
                else:
                    k += 1
            # 半音階的な音の比率（統計）
            for sp in a.spans:
                if sp.section != sec.id:
                    continue
                k_ = key_of(tuple(sp.ann.key))
                scale = {(k_.tpc + x) % 12 for x in k_.pattern}
                if k_.mode == "minor":
                    scale |= {(k_.tpc + 9) % 12, (k_.tpc + 11) % 12}
                for n in self._sounding_in(sp.start, sp.end):
                    ov = min(n.end, sp.end) - max(n.start, sp.start)
                    for h in n.heads:
                        total_dur += ov
                        if pc(h) not in scale:
                            chromatic += ov
        a.ctx.stats["S4"]["key_windows"] = windows_out
        a.ctx.stats["S4"]["chromatic_ratio"] = round(float(chromatic / total_dur), 4) if total_dur else None
        # W2503（プランの allowed_keys）
        plan = a.ctx.plan
        if not plan:
            return
        for ps in plan.get("sections", []):
            allowed = [parse_key_name(x) for x in ps.get("allowed_keys", [])]
            allowed = [(k.tpc, k.mode) for k in allowed if k]
            if not allowed:
                continue
            sec = a.s.section(ps.get("id"))
            if sec is None:
                continue
            bar_len = F(4 * sec.ts[0], sec.ts[1])
            run_start = None
            run_dur = F(0)
            sps = [sp for sp in a.spans if sp.section == sec.id]
            for sp in sps + [None]:
                bad = sp is not None and (key_of(tuple(sp.ann.key)).tpc, key_of(tuple(sp.ann.key)).mode) not in allowed
                if bad:
                    if run_start is None:
                        run_start, run_dur = sp, F(0)
                    run_dur += sp.end - sp.start
                    continue
                if run_start is not None and run_dur >= 2 * bar_len:
                    self.add("W2503", f"セクション {sec.id} で、プランに無い調 {key_of(tuple(run_start.ann.key)).name()} が "
                                      f"{float(run_dur / bar_len):g} 小節続きます（許した調: {', '.join(ps.get('allowed_keys', []))}）",
                             run_start.start, point=False)
                run_start = None


register_stage(S4Harmony())
