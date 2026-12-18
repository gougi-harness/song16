"""動機カード（v0.9、V2。02c §2.3）: 主題の候補を、機械で測れる特徴と所見で1枚にする。

核（card_from_notes）は標準ライブラリだけで書き、音の列（dict）だけを受け取る。楽譜からは card_for_section() で作る。

音の列の1要素: {"bar": セクションの中の小節番号, "off": 小節頭からの位置（4分音符単位）, "dur": 長さ（4分音符単位）,
                "midi": 代表音（和音なら最高音）, "chord_tone": True/False/None（和声記号の構成音か。不明なら None）}

所見の閾値はすべて未校正（CARD_RULES）。所見は「捨てる・残す」を決めるための材料で、合否ではない。
"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
from typing import Dict, List, Optional

CARD_RULES = {
    "status": "uncalibrated",
    "uniform_share": 0.75,     # 最頻の音価がこの割合以上なら「均等な音価」（02c §2.2 規則1）
    "chord_tone_share": 0.9,   # 和音の構成音の割合がこの値以上なら「和音の分散」（規則3）
    "exposure_outside": 2,     # 主題・再現の外で、頭の動機が同じ形のまま出る回数がこの値以上なら「露出が多い」
    "incipit_notes": 5,        # 頭の動機として比べる音の数
    "filler_run": 8,           # 8分音符以下の同じ音価がこの数以上続き、奏法記号が1つも無ければ「埋め草の音価」
}
ARTIC_MARKS = {"staccato", "staccatissimo", "tenuto", "portato", "accent", "marcato"}
NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def _name(m: int) -> str:
    return f"{NAMES[m % 12]}{m // 12 - 1}"


def _q(x) -> str:
    x = Fraction(x).limit_denominator(48)
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def card_from_notes(notes: List[dict], rules: Optional[dict] = None) -> dict:
    R = dict(CARD_RULES)
    R.update(rules or {})
    n = len(notes)
    if n == 0:
        return {"notes": 0, "findings": ["音がありません"]}
    durs = Counter(_q(x["dur"]) for x in notes)
    top_dur, top_k = durs.most_common(1)[0]
    ivs = [b["midi"] - a["midi"] for a, b in zip(notes, notes[1:])]
    steps = sum(1 for i in ivs if 1 <= abs(i) <= 2)
    leaps = sum(1 for i in ivs if abs(i) >= 3)
    big = [k for k, i in enumerate(ivs) if abs(i) >= 5]
    recovered = sum(1 for k in big if k + 1 < len(ivs) and ivs[k + 1] * ivs[k] < 0 and 1 <= abs(ivs[k + 1]) <= 2)
    hi = max(x["midi"] for x in notes)
    lo = min(x["midi"] for x in notes)
    known = [x["chord_tone"] for x in notes if x.get("chord_tone") is not None]
    ct_share = round(sum(1 for c in known if c) / len(known), 4) if known else None
    nct = sum(1 for c in known if not c)
    run = best_run = 0
    prev = None
    for x in notes:
        d = Fraction(x["dur"])
        if d <= Fraction(1, 2) and d == prev:
            run += 1
        elif d <= Fraction(1, 2):
            run = 1
        else:
            run = 0
        prev = d
        best_run = max(best_run, run)
    marks = sum(1 for x in notes if x.get("marked"))
    bars = {}
    for x in notes:
        bars.setdefault(x["bar"], []).append((_q(x["off"]), _q(x["dur"])))
    bar_types = Counter(tuple(v) for v in bars.values())
    card = {
        "notes": n,
        "rhythm": {"distinct_durations": len(durs), "top_duration_ql": top_dur,
                   "top_duration_share": round(top_k / n, 4), "durations": dict(durs.most_common()),
                   "bar_rhythm_types": len(bar_types),
                   "top_bar_rhythm_share": round(bar_types.most_common(1)[0][1] / len(bars), 4),
                   "longest_equal_short_run": best_run},
        "articulation": {"marked_notes": marks},
        "contour": {"intervals": ivs[:12], "steps": steps, "leaps": leaps, "repeats": sum(1 for i in ivs if i == 0),
                    "has_step_and_leap": steps > 0 and leaps > 0,
                    "big_leaps": len(big), "big_leaps_recovered": recovered},
        "range": {"low": _name(lo), "high": _name(hi), "span": hi - lo,
                  "peak_count": sum(1 for x in notes if x["midi"] == hi)},
        "harmony": {"chord_tone_share": ct_share, "nct_count": nct if known else None, "notes_with_harmony": len(known)},
        "start": {"starts_on_downbeat": notes[0]["off"] == 0, "first_off_ql": _q(notes[0]["off"])},
        "incipit": [(_name(x["midi"]), _q(x["dur"])) for x in notes[:R["incipit_notes"]]],
        "rules_status": R["status"],
    }
    f = []
    if card["rhythm"]["distinct_durations"] < 2:
        f.append("規則1: 音価が1種類だけ（均等な音価）")
    elif card["rhythm"]["top_duration_share"] >= R["uniform_share"]:
        f.append(f"規則1: 最頻の音価（{top_dur} 拍）が {card['rhythm']['top_duration_share']:.0%}（均等な音価に近い。"
                 f"埋め草の音価の連続になっていないか）")
    if best_run >= R["filler_run"] and marks == 0:
        f.append(f"8分音符以下の同じ音価が {best_run} 音続き、スラーも奏法記号も無い（埋め草の音価の連続）")
    if not card["contour"]["has_step_and_leap"]:
        f.append("規則2: 跳躍と順次の両方を含まない")
    if ct_share is not None and ct_share >= R["chord_tone_share"]:
        f.append(f"規則3: 音の {ct_share:.0%} が和声記号の構成音（非和声音 {nct}）。和音の分散に近い")
    elif ct_share is not None and nct == 0:
        f.append("規則3: 非和声音が無い")
    if card["range"]["peak_count"] >= 2:
        f.append(f"最高音 {card['range']['high']} が {card['range']['peak_count']} 回（頂点がぼやける。philosophy §3）")
    if big and recovered < len(big):
        f.append(f"4度以上の跳躍 {len(big)} 回のうち、反対向きの順次で戻るのは {recovered} 回")
    if card["start"]["starts_on_downbeat"]:
        f.append("（参考）小節頭から始まる（弱起ではない）")
    card["findings"] = f
    return card


def exposure(seqs: Dict[str, List[dict]], incipit: List[dict], home_sections: set) -> dict:
    """頭の動機（音高と音価の列）が、曲の中でそのまま（literal）・同じ形で（shape: 音程と音価が同じ）出る回数。
    seqs は声部ごとの音の列（要素に "section" を持つ。休符は None）。home_sections は主題と再現のセクション。"""
    k = len(incipit)
    if k < 2:
        return {"literal": 0, "shape": 0, "outside_literal": 0, "where": []}
    want_p = [x["midi"] for x in incipit]
    want_d = [_q(x["dur"]) for x in incipit]
    want_i = [b - a for a, b in zip(want_p, want_p[1:])]
    lit = shp = out = 0
    where = []
    for vid, seq in seqs.items():
        for i in range(len(seq) - k + 1):
            w = seq[i:i + k]
            if any(x is None for x in w):
                continue
            ps = [x["midi"] for x in w]
            ds = [_q(x["dur"]) for x in w]
            if ds != want_d:
                continue
            if [b - a for a, b in zip(ps, ps[1:])] == want_i:
                shp += 1
                if ps == want_p:
                    lit += 1
                    sec = w[0].get("section")
                    where.append(f"{sec}:{w[0].get('bar')}")
                    if sec not in home_sections:
                        out += 1
    return {"literal": lit, "shape": shp, "outside_literal": out, "where": where}


def format_card(card: dict, title: str) -> str:
    r, c, g, h = card.get("rhythm", {}), card.get("contour", {}), card.get("range", {}), card.get("harmony", {})
    lines = [f"motif card: {title}",
             "notes: " + " ".join(f"{p}:{d}" for p, d in card.get("incipit", [])) + " …",
             f"rhythm: 音価 {r.get('distinct_durations')} 種、最頻 {r.get('top_duration_ql')} 拍が {r.get('top_duration_share', 0):.0%}"
             f"、小節のリズム型 {r.get('bar_rhythm_types')} 種、同じ短い音価の連続 {r.get('longest_equal_short_run')} 音"
             f"、奏法記号のある音 {card.get('articulation', {}).get('marked_notes')}",
             f"interval: 順次 {c.get('steps')}・跳躍 {c.get('leaps')}・同音 {c.get('repeats')}、4度以上の跳躍の戻り "
             f"{c.get('big_leaps_recovered')}/{c.get('big_leaps')}",
             f"range: {g.get('low')}–{g.get('high')}（{g.get('span')} 半音）、最高音 {g.get('peak_count')} 回",
             "harmony: " + ("和声記号なし" if h.get("chord_tone_share") is None else
                            f"構成音 {h['chord_tone_share']:.0%}、非和声音 {h.get('nct_count')}")]
    ex = card.get("exposure")
    if ex:
        lines.append(f"exposure: 頭の動機がそのまま {ex['literal']} 回（主題・再現の外で {ex['outside_literal']} 回）、"
                     f"同じ形で {ex['shape']} 回 — {', '.join(ex['where'][:8])}")
    lines.append("findings:" + ("" if card.get("findings") else " なし"))
    lines += [f"  - {x}" for x in card.get("findings", [])]
    lines.append("planned transforms: （作曲者が書く）  sentence test: （8小節を添付）  rejected: （捨てた候補と理由）")
    return "\n".join(lines)


# ------------------------------------------------------------------ 楽譜から（song16 の IR を使う）
def _melody_notes(score, voice, tl, hx, ms_list, section_of) -> List[Optional[dict]]:
    from .theory import pc
    out: List[Optional[dict]] = []
    for m in ms_list:
        meas = score.measure(m)
        for e in score.events_in(voice, m):
            if e.kind == "grace":
                continue
            if e.kind == "rest":
                out.append(None)
                continue
            if e.kind != "note" or not e.heads:
                continue
            top = max(e.heads, key=lambda h: h.pitch.midi).pitch
            if all(h.tie_stop for h in e.heads) and out and out[-1] is not None and out[-1]["midi"] == top.midi:
                out[-1]["dur"] += e.dur
                continue
            ct = None
            sp = hx.at(tl.abs((m, e.off))) if hx is not None else None
            if sp is not None and sp.ok:
                ct = pc(top) in {pc(p) for p in sp.chord.members.values()}
            out.append({"bar": meas.bar, "off": e.off, "dur": e.dur, "midi": top.midi, "chord_tone": ct,
                        "section": section_of(m),
                        "marked": bool(e.slur_start) or bool(set(e.artic) & ARTIC_MARKS)})
    return out


def card_for_section(score, plan: Optional[dict], section_id: str, voice_id: Optional[str] = None,
                     bars: Optional[tuple] = None, rules: Optional[dict] = None) -> dict:
    """セクションの主旋律（role=melody の声部のうち、そのセクションで音の多いもの）の最初の8小節を1枚のカードにする。"""
    from .lint.views4 import HarmIndex, Timeline, harmony_track
    sec = score.section(section_id)
    if sec is None:
        raise KeyError(section_id)
    tl = Timeline(score)
    try:
        hx = HarmIndex(harmony_track(score, tl))
    except Exception:  # pragma: no cover - 和声記号が解決できなくてもカードは作る
        hx = None
    rng = bars or (1, min(8, sec.n_bars))
    ms = [m for m in sec.measure_ms if rng[0] <= score.measure(m).bar <= rng[1]]
    cands = [v for _, v in score.voices() if v.role == "melody"]
    if voice_id:
        cands = [v for v in cands if v.id == voice_id] or [score.voice(voice_id)]
    sec_of = lambda m: score.measure(m).section
    best, best_n = None, -1
    for v in cands:
        if v is None:
            continue
        k = sum(1 for m in ms for e in score.events_in(v, m) if e.kind == "note")
        if k > best_n:
            best, best_n = v, k
    if best is None:
        return {"notes": 0, "findings": ["主旋律の声部がありません"]}
    seq = [x for x in _melody_notes(score, best, tl, hx, ms, sec_of) if x is not None]
    card = card_from_notes(seq, rules)
    card["section"], card["voice"], card["bars"] = section_id, best.id, list(rng)
    roles = {ps.get("id"): ps.get("role") for ps in ((plan or {}).get("sections") or [])}
    home = {sid for sid, r in roles.items() if r in ("theme", "return")}
    all_ms = [ms_.m for ms_ in score.measures]
    seqs = {v.id: _melody_notes(score, v, tl, None, all_ms, sec_of) for _, v in score.voices() if v.role == "melody"}
    R = dict(CARD_RULES)
    R.update(rules or {})
    ex = exposure(seqs, seq[:R["incipit_notes"]], home)
    card["exposure"] = ex
    if ex["outside_literal"] >= R["exposure_outside"]:
        card["findings"].insert(0, f"露出: 頭の動機が主題・再現の外でも同じ形のまま {ex['outside_literal']} 回"
                                   f"（全体で {ex['literal']} 回）")
    return card
