"""検証器用のビュー（lint 仕様 §11）。S4 の規則が使う。

時刻はすべて「書かれた楽譜の絶対時刻」（ql、反復を展開しない）。
- harmony_track(): 和声記号を区間にして Chord に解決する（'=' は直前の和声、NC は和声なし）
- voice_lines(): 声部ごとの音の列（タイを結合、装飾音を除く、休符で途切れる）
- nct(): 非和声音の分類（§11.4）
- skeleton(): 外声の骨格（§11.2）
- real_voices(): 実在する声部（§11.3、和音の分解を含む）
- phrases(): フレーズ（§11.5）／ strict_zones(): 厳格文脈（§11.6）
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

from ..ir import CadenceAnn, HarmonyAnn, Pitch, Score
from ..theory import (Chord, Unresolvable, generic, is_leap, is_step, key_of, pc, resolve, semis)
from ..views import metric_weight, seams

F = Fraction

CT_LABELS = {"CT"}
STRONG_NCT = {"APP", "S", "AP"}


# ------------------------------------------------------------------ 時刻と小節
class Timeline:
    def __init__(self, score: Score):
        self.s = score
        self.starts: List[Fraction] = []
        self.ms: List[int] = []
        t = F(0)
        for ms in score.measures:
            self.starts.append(t)
            self.ms.append(ms.m)
            t += ms.len
        self.total = t
        self.mstart = dict(zip(self.ms, self.starts))

    def abs(self, pos) -> Fraction:
        return self.mstart[pos[0]] + pos[1]

    def pos(self, t: Fraction) -> Tuple[int, Fraction]:
        i = bisect.bisect_right(self.starts, t) - 1
        i = max(0, min(i, len(self.ms) - 1))
        return self.ms[i], t - self.starts[i]

    def measure_at(self, t):
        return self.s.measure(self.pos(t)[0])

    def weight(self, t) -> int:
        m, off = self.pos(t)
        meas = self.s.measure(m)
        return metric_weight(meas.ts, off + meas.pad_left)

    def is_beat_head(self, t) -> bool:
        """拍の頭か（§11.4 の「w ≤ 2（拍頭）」を、拍の頭そのもので判定する。README D-65）。"""
        m, off = self.pos(t)
        meas = self.s.measure(m)
        return ((off + meas.pad_left) / self.beat_len(t)).denominator == 1

    def beat_len(self, t) -> Fraction:
        """骨格の拍（§11.2）: 2/4・3/4・4/4 は4分、2/2 は2分、複合拍子は付点4分。"""
        meas = self.measure_at(t)
        n, d = meas.ts
        if (n, d) == (2, 2):
            return F(2)
        if d == 8 and n % 3 == 0 and n > 3:
            return F(3, 2)
        return F(4, d)


# ------------------------------------------------------------------ 和声
@dataclass
class HarmSpan:
    idx: int
    start: Fraction
    end: Fraction
    ann: HarmonyAnn
    chord: Optional[Chord]  # None = 解決できなかった
    error: Optional[str] = None
    section: str = ""

    @property
    def ok(self) -> bool:
        return self.chord is not None and not self.chord.is_nc


def harmony_track(score: Score, tl: Timeline, backend: str = "auto") -> List[HarmSpan]:
    anns = sorted([a for a in score.annotations if isinstance(a, HarmonyAnn)], key=lambda a: tl.abs(a.pos))
    spans: List[HarmSpan] = []
    cache: Dict[Tuple[str, Tuple[str, str]], object] = {}
    prev: Optional[Chord] = None
    for i, a in enumerate(anns):
        t0 = tl.abs(a.pos)
        t1 = tl.abs(anns[i + 1].pos) if i + 1 < len(anns) else tl.total
        if a.rn == "=":
            if spans and spans[-1].end == t0:  # 前の和声が続く: 区間を延ばす
                spans[-1].end = t1
                continue
            chord, err = prev, None if prev else "前の和声がありません"
        else:
            ck = (a.rn, tuple(a.key))
            if ck not in cache:
                try:
                    cache[ck] = resolve(a.rn, key_of(tuple(a.key)), backend)
                except Unresolvable as exc:
                    cache[ck] = exc
            r = cache[ck]
            chord, err = (None, str(r)) if isinstance(r, Exception) else (r, None)
        if t1 > t0:
            spans.append(HarmSpan(len(spans), t0, t1, a, chord, err, tl.measure_at(t0).section))
        prev = chord if chord is not None else prev
    return spans


class HarmIndex:
    def __init__(self, spans: List[HarmSpan]):
        self.spans = spans
        self.starts = [s.start for s in spans]

    def at(self, t) -> Optional[HarmSpan]:
        i = bisect.bisect_right(self.starts, t) - 1
        if i < 0:
            return None
        s = self.spans[i]
        return s if s.start <= t < s.end else None

    def next(self, span: HarmSpan) -> Optional[HarmSpan]:
        j = span.idx + 1
        return self.spans[j] if j < len(self.spans) else None

    def boundaries_in(self, a, b) -> List[Fraction]:
        i = bisect.bisect_right(self.starts, a)
        out = []
        while i < len(self.starts) and self.starts[i] < b:
            out.append(self.starts[i])
            i += 1
        return out


# ------------------------------------------------------------------ 声部の音の列
@dataclass
class Note:
    voice: str
    start: Fraction
    end: Fraction
    pitch: Pitch  # 代表音（melody・inner は最高音、bass は最低音）
    heads: List[Pitch]
    event_id: str
    events: List[str]
    rest_before: bool  # 直前に休符がある（または声部の最初）


def voice_lines(score: Score, tl: Timeline, voice_ids=None, rep: Dict[str, str] = None) -> Dict[str, List[Note]]:
    """声部ごとの音の列。rep[voice] = 'top'|'bottom' で和音の代表音を選ぶ。"""
    out: Dict[str, List[Note]] = {}
    for p, v in score.voices():
        if p.percussion or (voice_ids is not None and v.id not in voice_ids):
            continue
        which = (rep or {}).get(v.id, "bottom" if v.role == "bass" else "top")
        notes: List[Note] = []
        prev_end = None
        for e in v.events:
            if e.kind == "grace":
                continue
            t0 = tl.abs((e.m, e.off))
            if e.kind == "rest":
                prev_end = None
                continue
            heads = [h.pitch for h in e.heads]
            rp = max(heads, key=lambda x: x.midi) if which == "top" else min(heads, key=lambda x: x.midi)
            tied = all(h.tie_stop for h in e.heads)
            if tied and notes and notes[-1].end == t0 and notes[-1].pitch.midi == rp.midi:
                notes[-1].end = t0 + e.dur
                notes[-1].events.append(e.id)
                prev_end = notes[-1].end
                continue
            notes.append(Note(v.id, t0, t0 + e.dur, rp, heads, e.id, [e.id],
                              rest_before=(prev_end is None or prev_end != t0)))
            prev_end = t0 + e.dur
        out[v.id] = notes
    return out


def sounding_at(notes: List[Note], t) -> Optional[Note]:
    starts = [n.start for n in notes]
    i = bisect.bisect_right(starts, t) - 1
    if i >= 0 and notes[i].start <= t < notes[i].end:
        return notes[i]
    return None


def onsets_in(notes: List[Note], a, b) -> List[Note]:
    return [n for n in notes if a <= n.start < b]


# ------------------------------------------------------------------ 非和声音（§11.4）
@dataclass
class NctSeg:
    voice: str
    note: Note
    t: Fraction
    pitch: Pitch
    label: str
    span: Optional[HarmSpan]
    weight: int
    tied_in: bool
    enharmonic: bool = False
    resolution: Optional[Pitch] = None
    strong: bool = False  # 拍の頭


def _ct(p: Pitch, span: Optional[HarmSpan]) -> Tuple[bool, bool]:
    if span is None or not span.ok:
        return False, False
    role, how = span.chord.member_of(p)
    return role is not None, how == "enharmonic"


def nct(score: Score, tl: Timeline, hx: HarmIndex, lines: Dict[str, List[Note]], roles: Dict[str, str]) -> Dict[str, List[NctSeg]]:
    out: Dict[str, List[NctSeg]] = {}
    for vid, notes in lines.items():
        # 和声の変わり目で音を区切る
        segs: List[Tuple[Note, Fraction, bool]] = []
        for n in notes:
            cuts = [n.start] + hx.boundaries_in(n.start, n.end)
            for k, c in enumerate(cuts):
                segs.append((n, c, k > 0))
        res: List[NctSeg] = []
        for i, (n, t, tied) in enumerate(segs):
            span = hx.at(t)
            w = tl.weight(t)
            strong = tl.is_beat_head(t)
            is_ct, enh = _ct(n.pitch, span)
            seg = NctSeg(vid, n, t, n.pitch, "CT", span, w, tied, enh, strong=strong)
            res.append(seg)
            if span is None or not span.ok:
                seg.label = "NA"
                continue
            if is_ct:
                continue
            # 隣の音（休符をはさむと None）
            prev = segs[i - 1] if i > 0 else None
            nxt = segs[i + 1] if i + 1 < len(segs) else None
            p_prev = prev[0].pitch if prev and (tied or not n.rest_before) else None
            nxt_note = nxt[0] if nxt else None
            nxt_is_cont = nxt is not None and nxt[0] is n
            if nxt_note is not None and not nxt_is_cont and nxt_note.rest_before:
                nxt = None
            p_next = nxt[0].pitch if nxt else None
            span_next = hx.at(nxt[1]) if nxt else None
            nxt2 = segs[i + 2] if i + 2 < len(segs) else None
            p_next2 = nxt2[0].pitch if nxt2 and nxt and not nxt2[0].rest_before else None
            prev_ct = False
            if prev is not None and p_prev is not None:
                prev_ct, _ = _ct(prev[0].pitch, hx.at(prev[1]))
            # 掛留（タイで持ち込んだ、または同音で打ち直した）
            prepared = p_prev is not None and p_prev.midi == n.pitch.midi and prev_ct
            if prepared and (tied or strong):
                after = None
                j = i + 1
                while j < len(segs) and segs[j][0] is n:
                    j += 1
                if j < len(segs) and not segs[j][0].rest_before:
                    after = segs[j]
                if after is not None:
                    gd = generic(n.pitch, after[0].pitch)
                    a_ct, _ = _ct(after[0].pitch, hx.at(after[1]))
                    if gd == -1 and is_step(n.pitch, after[0].pitch) and a_ct:
                        seg.label, seg.resolution = "S", after[0].pitch
                        continue
                    if gd == 1 and is_step(n.pitch, after[0].pitch) and a_ct:
                        seg.label, seg.resolution = "RET", after[0].pitch
                        continue
                seg.label = "S_UNRES"
                continue
            if tied:
                seg.label = "U"
                continue
            if p_prev is not None and p_next is not None and is_step(p_prev, n.pitch) and is_step(n.pitch, p_next):
                d1, d2 = semis(p_prev, n.pitch), semis(n.pitch, p_next)
                if (d1 > 0) == (d2 > 0):
                    seg.label = "AP" if strong else "P"
                    if strong:
                        seg.resolution = p_next
                    continue
                if p_prev.midi == p_next.midi:
                    seg.label = "N"
                    continue
            n_ct = _ct(p_next, span_next)[0] if p_next is not None else False
            app_cond = (p_prev is None or not is_step(p_prev, n.pitch)) and p_next is not None \
                and is_step(n.pitch, p_next) and n_ct
            if app_cond and strong:
                seg.label, seg.resolution = "APP", p_next
                continue
            if p_prev is not None and p_next is not None and is_step(p_prev, n.pitch) and is_leap(n.pitch, p_next):
                if (semis(p_prev, n.pitch) > 0) != (semis(n.pitch, p_next) > 0) and not strong:
                    seg.label = "ET"
                    continue
            if not strong and p_next is not None and p_next.midi == n.pitch.midi and span_next is not None \
                    and _ct(n.pitch, span_next)[0]:
                seg.label = "ANT"
                continue
            if app_cond and not strong:
                seg.label = "IN"
                continue
            if roles.get(vid) == "bass" and n.end > (span.end if span else n.end):
                if any(_ct(n.pitch, hx.at(b))[0] for b in hx.boundaries_in(n.start, n.end)):
                    seg.label = "PED"
                    continue
            if p_prev is not None and p_next is not None and p_next2 is not None and p_prev.midi == p_next2.midi \
                    and _ct(p_prev, span)[0] and is_step(p_prev, n.pitch) and is_step(p_prev, p_next) \
                    and semis(p_prev, n.pitch) * semis(p_prev, p_next) < 0:
                seg.label = "DN"
                continue
            seg.label = "U"
        out[vid] = res
    return out


def nct_at(segs: List[NctSeg], t) -> Optional[NctSeg]:
    best = None
    for s in segs:
        if s.t <= t:
            if s.note.start <= t < s.note.end:
                best = s
        else:
            break
    return best


# ------------------------------------------------------------------ 骨格（§11.2）
@dataclass
class SkelPoint:
    t: Fraction
    weight: int
    s: Optional[Pitch]
    s_note: Optional[Note]
    s_kind: str  # ct|res|held|nct|none
    b: Optional[Pitch]
    b_note: Optional[Note]
    span: Optional[HarmSpan]
    strict: bool = False

    @property
    def nc(self) -> bool:
        return self.span is not None and self.span.chord is not None and self.span.chord.is_nc


def skeleton(score: Score, tl: Timeline, hx: HarmIndex, lines, melody: Optional[str], bass_voices: List[str],
             ncts: Dict[str, List[NctSeg]], zones=None, fig_voices=None) -> List[SkelPoint]:
    pts = set(s.start for s in hx.spans)
    for ms in score.measures:
        t0 = tl.mstart[ms.m]
        bl = tl.beat_len(t0)
        k = 0
        full = ms.len + ms.pad_left
        while k * bl < full:
            off = k * bl - ms.pad_left
            if 0 <= off < ms.len:
                pts.add(t0 + off)
            k += 1
    out = []
    mel = lines.get(melody, []) if melody else []
    msegs = ncts.get(melody, []) if melody else []
    for t in sorted(pts):
        if t >= tl.total:
            continue
        span = hx.at(t)
        sn = sounding_at(mel, t)
        s = sn.pitch if sn else None
        kind = "none" if sn is None else ("ct" if sn.start == t else "held")
        if sn is not None:
            seg = nct_at(msegs, t)
            if seg is not None and seg.label in STRONG_NCT and seg.strong and seg.resolution is not None:
                s, kind = seg.resolution, "res"
        half = tl.beat_len(t) / 2
        cand: List[Note] = []
        chord = span.chord if (span is not None and getattr(span, "ok", False) and span.chord is not None
                               and not span.chord.is_nc) else None
        for vid in bass_voices:
            bn = lines.get(vid, [])
            x = sounding_at(bn, t)
            if fig_voices and vid in fig_voices and chord is not None:
                # v0.7（項目4 (b)）: 音型の声部（role=figuration）では、和声の区間の頭で鳴っている音をバスにする
                h0 = sounding_at(bn, span.start)
                if h0 is not None:
                    cand.append(h0)
                    continue
            if x is not None:
                cand.append(x)
            ons = onsets_in(bn, t, t + half)
            if chord is not None:
                # v0.7（項目4 (a)）: 拍の頭の音のほかは、その和音の構成音だけをバスの候補にする
                # （C2 B1 Ab1 G1 のような下降の音型で、拍の2つ目の経過的な音をバスと読まないため）
                ons = [n for n in ons if chord.member_of(min(n.heads, key=lambda h: h.midi))[0] is not None]
            cand += ons
        b_note = None
        if cand:
            b_note = min(cand, key=lambda n: min(h.midi for h in n.heads))
        b = min(b_note.heads, key=lambda h: h.midi) if b_note else None
        pt = SkelPoint(t, tl.weight(t), s, sn, kind, b, b_note, span)
        if pt.nc:
            pt.b, pt.b_note = None, None
        if zones:
            pt.strict = any(a <= t < z for a, z in zones)
        out.append(pt)
    return out


# ------------------------------------------------------------------ 実在する声部（§11.3）
def _undoubled(run, n: int) -> List[int]:
    """和音の列で、どの和音でも同じ音名（オクターヴ違い）になる擬似声部の組をまとめ、各組の最上の k を返す。"""
    seqs = []
    for e in run:
        hs = sorted((h.pitch for h in e.heads), key=lambda x: -x.midi)
        seqs.append(hs)
    keep: List[int] = []
    for k in range(n):
        dup = False
        for j in keep:
            if all(hs[j].step == hs[k].step and hs[j].alter == hs[k].alter and hs[j].midi != hs[k].midi
                   for hs in seqs):
                dup = True
                break
        if not dup:
            keep.append(k)
    return keep


def octave_doubling(heads) -> bool:
    """和音が、同じ音名のオクターヴの重ねだけでできているか（[C2 C3]、[C2 C3 C4]）。"""
    hs = list(heads)
    return len(hs) >= 2 and len({(h.step, h.alter) for h in hs}) == 1 and len({h.midi for h in hs}) == len(hs)


def real_voices(score: Score, tl: Timeline, lines: Dict[str, List[Note]]) -> Dict[str, List[Note]]:
    """melody・inner・bass の声部と、和音が同じ音数で続く区間を分解した擬似声部 'vid#k'（k=0 が最上）。"""
    out: Dict[str, List[Note]] = {}
    for p, v in score.voices():
        if p.percussion or v.role not in ("melody", "inner", "bass") or v.id not in lines:
            continue
        out[v.id] = lines[v.id]
        evs = [e for e in v.events if e.kind == "note"]
        run: list = []

        def flush():
            if len(run) >= 2:
                n = len(run[0].heads)
                # v0.7（項目3）: 区間のすべての和音で、同じ音名をオクターヴ（複数オクターヴも）で重ねている
                # 擬似声部どうしは「重ね（doubling）」として1本の線にまとめ、上の1本だけを残す
                keep = _undoubled(run, n)
                if len(keep) == 1:
                    return  # 全体がオクターヴの重ね（[C2 C3] の連続など）: 元の声部そのものが1本の線
                for k in keep:
                    seq = []
                    for e in run:
                        hs = sorted((h.pitch for h in e.heads), key=lambda x: -x.midi)
                        t0 = tl.abs((e.m, e.off))
                        seq.append(Note(f"{v.id}#{k}", t0, t0 + e.dur, hs[k], [hs[k]], e.id, [e.id],
                                        rest_before=not seq or seq[-1].end != t0))
                    out[f"{v.id}#{k}"] = seq

        for e in evs:
            if len(e.heads) >= 2 and (not run or (len(run[-1].heads) == len(e.heads)
                                                 and tl.abs((run[-1].m, run[-1].end)) == tl.abs((e.m, e.off)))):
                run.append(e)
            else:
                flush()
                run = [e] if len(e.heads) >= 2 else []
        flush()
    return out


# ------------------------------------------------------------------ フレーズと厳格文脈
@dataclass
class Phrase:
    start: Fraction
    end: Fraction
    src: str  # plan|cad|auto


def phrases(score: Score, tl: Timeline, plan: Optional[dict] = None) -> List[Phrase]:
    if plan:
        out = []
        for ps in plan.get("sections", []):
            sec = score.section(ps.get("id", ""))
            if sec is None:
                continue
            for ph in ps.get("phrases", []):
                a, b = ph.get("bars", [None, None])
                ma, mb = sec.m_of_bar(a), sec.m_of_bar(b)
                if ma is None or mb is None:
                    continue
                out.append(Phrase(tl.mstart[ma], tl.mstart[mb] + score.measure(mb).len, "plan"))
        if out:
            return sorted(out, key=lambda p: p.start)
    cads = sorted([a for a in score.annotations if isinstance(a, CadenceAnn)], key=lambda a: tl.abs(a.pos))
    if cads:
        out, start = [], F(0)
        for c in cads:
            m = c.pos[0]
            end = tl.mstart[m] + score.measure(m).len
            if end > start:
                out.append(Phrase(start, end, "cad"))
                start = end
        if start < tl.total:
            out.append(Phrase(start, tl.total, "auto"))
        return out
    out = []
    for k in range(0, len(tl.ms), 4):
        a = tl.starts[k]
        b = tl.starts[k + 4] if k + 4 < len(tl.starts) else tl.total
        out.append(Phrase(a, b, "auto"))
    return out


def strict_zones(score: Score, tl: Timeline, hx: HarmIndex) -> List[Tuple[Fraction, Fraction]]:
    zones = []
    for c in [a for a in score.annotations if isinstance(a, CadenceAnn)]:
        t = tl.abs(c.pos)
        before = hx.at(t - tl.beat_len(t)) if t > 0 else None
        arr = hx.at(t)
        a = before.start if before else t
        b = arr.end if arr else t + tl.beat_len(t)
        zones.append((a, b))
    if tl.ms:
        zones.append((F(0), tl.starts[1] if len(tl.starts) > 1 else tl.total))
        zones.append((tl.starts[max(0, len(tl.starts) - 2)], tl.total))
    for fm, to, _ in seams(score):
        if fm in tl.mstart and to in tl.mstart:
            e = tl.mstart[fm] + score.measure(fm).len
            zones.append((e - tl.beat_len(e - F(1, 100)), e))
            s = tl.mstart[to]
            zones.append((s, s + tl.beat_len(s)))
    return zones
