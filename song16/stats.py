"""作品の計測（設計アジャスト 2026-12-03、B1/B2）。

attacks の定義をここに一本化する:
    attacks = 書かれた形（反復を展開しない）での打鍵音符頭の数。
    note / grace イベントの head のうち、タイの受け側（tie_stop）でないもの。
brief・レポート・カタログ・クラスタ比較はすべてこの定義を使う。
自己申告の集計（和音をイベントとして数える等）は使わない。

順次進行率（stepwise）は最上声で測る: 対象声部（既定は 'rh'）の note イベントを
onset でまとめ、各 onset の最高音を onset 順に並べた列について |Δ| <= 2 の割合。
"""
from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
from typing import Dict, List, Optional

from .ir import Score

F = Fraction


def _melody_voice(score: Score) -> Optional[str]:
    ids = [v.id for _, v in score.voices()]
    if "rh" in ids:
        return "rh"
    return ids[0] if ids else None


def collect_attacks(score: Score):
    """(section_id, voice_id, onset_u, midi) の列と、セクションごとの開始位置を返す。
    onset_u は書かれた形での通算位置（ql）。"""
    out = []
    starts: Dict[str, F] = {}
    base = F(0)
    for sec in score.sections:
        starts[sec.id] = base
        sec_len = F(0)
        for k, m in enumerate(sec.measure_ms):
            meas = score.measure(m)
            for p, v in score.voices():
                for e in score.events_in(v, m):
                    if e.kind not in ("note", "grace"):
                        continue
                    on = base + sec_len + e.off
                    for h in e.heads:
                        if h.tie_stop:
                            continue
                        out.append((sec.id, v.id, on, h.pitch.midi, e.kind))
            sec_len += meas.len
        base += sec_len
    return out, starts


def top_line(score: Score, voice: Optional[str] = None, section: Optional[str] = None) -> List[int]:
    """対象声部の最上声の列（onset ごとの最高音、onset 順）。"""
    voice = voice or _melody_voice(score)
    if voice is None:
        return []
    attacks, _ = collect_attacks(score)
    by_onset: Dict[F, int] = {}
    for sid, vid, on, midi, kind in attacks:
        if vid != voice or kind != "note":
            continue
        if section is not None and sid != section:
            continue
        if on not in by_onset or midi > by_onset[on]:
            by_onset[on] = midi
    return [by_onset[k] for k in sorted(by_onset)]


def stepwise_ratio(seq: List[int]) -> Optional[float]:
    if len(seq) < 2:
        return None
    return round(sum(1 for a, b in zip(seq, seq[1:]) if abs(b - a) <= 2) / (len(seq) - 1), 3)


def compute_stats(score: Score) -> dict:
    attacks, starts = collect_attacks(score)
    melody = _melody_voice(score)
    by_sec: Dict[str, list] = defaultdict(list)
    for row in attacks:
        by_sec[row[0]].append(row)
    sections = []
    for sec in score.sections:
        rows = by_sec.get(sec.id, [])
        midis = [r[3] for r in rows]
        tl = top_line(score, melody, sec.id)
        sections.append({
            "id": sec.id,
            "bars": sec.n_bars,
            "attacks": len(rows),
            "density": round(len(rows) / sec.n_bars, 2) if sec.n_bars else 0.0,
            "pitch_low": min(midis) if midis else None,
            "pitch_high": max(midis) if midis else None,
            "stepwise": stepwise_ratio(tl),
            "start_u": float(starts.get(sec.id, F(0))),
        })
    midis = [r[3] for r in attacks]
    total = {
        "bars": sum(s["bars"] for s in sections),
        "attacks": len(attacks),
        "density": round(len(attacks) / max(1, sum(s["bars"] for s in sections)), 2),
        "pitch_low": min(midis) if midis else None,
        "pitch_high": max(midis) if midis else None,
        "pitch_median": sorted(midis)[len(midis) // 2] if midis else None,
        "stepwise": stepwise_ratio(top_line(score, melody)),
    }
    return {"sections": sections, "total": total, "melody_voice": melody}


def format_stats(st: dict) -> str:
    lines = ["section  bars  attacks  density  range        stepwise"]
    for s in st["sections"]:
        rng = f"{s['pitch_low']}..{s['pitch_high']}" if s["pitch_low"] is not None else "-"
        sw = f"{s['stepwise']:.3f}" if s["stepwise"] is not None else "-"
        lines.append(f"{s['id']:<8} {s['bars']:>4}  {s['attacks']:>7}  {s['density']:>7.2f}  {rng:<12} {sw}")
    t = st["total"]
    rng = f"{t['pitch_low']}..{t['pitch_high']}" if t["pitch_low"] is not None else "-"
    sw = f"{t['stepwise']:.3f}" if t["stepwise"] is not None else "-"
    lines.append(f"{'TOTAL':<8} {t['bars']:>4}  {t['attacks']:>7}  {t['density']:>7.2f}  {rng:<12} {sw}")
    return "\n".join(lines)
