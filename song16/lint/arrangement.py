"""編曲のまとめ（v0.3）。セクションごとの発音トラック数、fill・kime・drop の回数と位置、
繰り返しセクション同士の書かれた音符の類似度（完全コピーの検出）。
"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
from typing import Dict, List, Optional

from ..diagnostics import DiagBag, Diagnostic
from ..ir import ArrangementEvent, Score

F = Fraction


def base_track(voice_id: str) -> str:
    """grid のレーン声部（drums.bd）はトラック（drums）にまとめる。"""
    return voice_id.split(".")[0]


def pos_label(score: Score, pos) -> dict:
    m, off = pos
    meas = score.measure(m)
    if off >= meas.len:
        return {"section": meas.section, "bar": meas.bar, "beat": "end", "m": m,
                "label": f"{meas.section}:{meas.bar}.end"}
    full = off + meas.pad_left
    bl = meas.beat_len
    b = int(full // bl) + 1
    rem = (full - (b - 1) * bl) * 4
    beat = str(b) if rem == 0 else f"{b}+{rem.numerator if rem.denominator == 1 else f'{rem.numerator}/{rem.denominator}'}"
    return {"section": meas.section, "bar": meas.bar, "beat": beat, "m": m,
            "label": f"{meas.section}:{meas.bar}.{beat}"}


def _abs(score, pos):
    return score.abs_w(pos)


def drop_covers(score: Score, ev: ArrangementEvent, track: str, pos, pass_no: Optional[int] = None) -> bool:
    if ev.kind != "drop" or track not in (ev.tracks or []):
        return False
    if ev.passes and pass_no is not None and pass_no not in ev.passes:
        return False
    t = _abs(score, pos)
    return _abs(score, ev.start) <= t < _abs(score, ev.end)


def arrangement_summary(score: Score) -> dict:
    tracks: List[str] = []
    auto: Dict[str, bool] = {}
    for p, v in score.voices():
        b = base_track(v.id)
        if b not in tracks:
            tracks.append(b)
        if v.id == b:
            auto[b] = v.auto
    events = []
    for ev in score.arrangement:
        e = {"kind": ev.kind, "section": ev.section, "start": pos_label(score, ev.start)["label"],
             "m": ev.start[0], "origin": ev.origin}
        if ev.end is not None:
            e["end"] = pos_label(score, ev.end)["label"]
        e["tracks"] = list(ev.tracks) if ev.tracks else ("percussion" if ev.kind == "fill" else "all")
        if ev.passes:
            e["passes"] = sorted(ev.passes)
        if ev.params:
            e["params"] = dict(ev.params)
        events.append(e)
    sections = []
    for sec in score.sections:
        ms = set(sec.measure_ms)
        written = []
        for p, v in score.voices():
            if any(e.kind == "note" and e.m in ms for e in v.events):
                b = base_track(v.id)
                if b not in written:
                    written.append(b)
        # 自動編曲に任せている部分: そのトラック自身（grid のレーン声部ではなく本体）に音が無い。
        # grid は書いたレーンだけを置き換えるので、grid のあるドラムは「書いた」と「自動」の両方に入る
        own = {v.id for p, v in score.voices() if any(e.kind == "note" and e.m in ms for e in v.events)}
        autos = [t for t in tracks if auto.get(t) and t not in own]
        s_start = (sec.measure_ms[0], F(0))
        lm = score.measure(sec.measure_ms[-1])
        s_end = (lm.m, lm.len)
        full_drop, part_drop = [], []
        for ev in score.arrangement:
            if ev.kind != "drop":
                continue
            covers = _abs(score, ev.start) <= _abs(score, s_start) and _abs(score, ev.end) >= _abs(score, s_end)
            overlaps = _abs(score, ev.start) < _abs(score, s_end) and _abs(score, ev.end) > _abs(score, s_start)
            for t in ev.tracks or []:
                if covers and not ev.passes:
                    if t not in full_drop:
                        full_drop.append(t)
                elif overlaps and t not in part_drop:
                    part_drop.append(t)
        sounding = [t for t in tracks if (t in written or t in autos) and t not in full_drop]
        here = [e for e, ev in zip(events, score.arrangement) if ev.start[0] in ms]
        sections.append({
            "id": sec.id, "bars": sec.n_bars,
            "n_sounding": len(sounding), "sounding_tracks": sounding,
            "written_tracks": written, "auto_tracks": autos,
            "dropped_tracks": full_drop, "partially_dropped_tracks": [t for t in part_drop if t not in full_drop],
            "fill": [e["start"] for e in here if e["kind"] == "fill"],
            "kime": [e["start"] for e in here if e["kind"] == "kime"],
            "drop": [e["start"] for e in here if e["kind"] == "drop"],
        })
    counts = Counter(ev.kind for ev in score.arrangement)
    return {"tracks": tracks,
            "totals": {"fill": counts.get("fill", 0), "kime": counts.get("kime", 0), "drop": counts.get("drop", 0)},
            "events": events, "sections": sections, "copies": section_copies(score)}


def _notes_of(score: Score, sec) -> Dict[str, Counter]:
    idx = {m: k for k, m in enumerate(sec.measure_ms)}
    out: Dict[str, Counter] = {}
    for p, v in score.voices():
        c = out.setdefault(base_track(v.id), Counter())
        for e in v.events:
            if e.kind == "note" and e.m in idx:
                c[(v.id, idx[e.m], e.off, e.dur, tuple(sorted(h.pitch.midi for h in e.heads)))] += 1
    return out


def section_copies(score: Score) -> List[dict]:
    """同じ形（小節数・拍子・各小節の長さ）のセクションの組ごとに、書かれた音符の一致の度合い。

    類似度 = 多重集合の Jaccard（音 = 声部・小節内の位置・音価・音高。移調は同じとみなさない）。
    """
    secs = score.sections
    shape = {s.id: tuple((score.measure(m).ts, score.measure(m).len) for m in s.measure_ms) for s in secs}
    out = []
    for i, a in enumerate(secs):
        for b in secs[i + 1:]:
            if shape[a.id] != shape[b.id]:
                continue
            na, nb = _notes_of(score, a), _notes_of(score, b)
            per = {}
            inter = union = 0
            for t in sorted(set(na) | set(nb)):
                x, y = na.get(t, Counter()), nb.get(t, Counter())
                ii, uu = sum((x & y).values()), sum((x | y).values())
                if uu:
                    per[t] = round(ii / uu, 3)
                inter += ii
                union += uu
            if not union:
                continue
            out.append({"a": a.id, "b": b.id, "similarity": round(inter / union, 3),
                        "identical": inter == union, "per_track": per})
    return out


def arrangement_diagnostics(score: Score, summary: dict, mode: str) -> List[Diagnostic]:
    bag = DiagBag()
    for c in summary["copies"]:
        if c["identical"]:
            bag.add("I2801", f"セクション {c['b']} の書かれた音符は、セクション {c['a']} と完全に同じです（完全コピー）",
                    section=c["b"], hint="変化を付けるか、反復記号（rep=）で書いてください")
    if mode != "classical" and score.sections and not score.arrangement:
        bag.add("I2800", "編曲イベント（fill・kime・drop）が1つもありません",
                hint="セクションの変わり目にフィルやキメ、音抜き（drop）を入れることを検討してください")
    return bag.items
