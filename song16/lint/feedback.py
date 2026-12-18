"""住人（LLM）向けのフィードバック文（lint 仕様 §20.3）。

セクションごとに1ブロック。E はすべて、W は重い順に最大8件。上流（構文→完全性→機械的）から並べる。
"""
from __future__ import annotations

from typing import Dict, List

from ..diagnostics import Diagnostic, weight_of

STAGE_ORDER = {"S1": 0, "S2": 1, "S3": 2, "S4": 3, "S5": 4}
MAX_W = 8


def _loc(d: Diagnostic) -> str:
    w = d.where
    s = f"{w.get('section', '?')}:{w.get('bar', '?')}"
    if w.get("beat"):
        s += f".{w['beat']}"
    if w.get("track"):
        s += f" [{w['track']}]"
    if w.get("line"):
        s += f" (行{w['line']}"
        s += f":{w['col']})" if w.get("col") else ")"
    return s


def build_feedback(score, diags: List[Diagnostic]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    by_sec: Dict[str, List[Diagnostic]] = {}
    for d in diags:
        if d.severity == "info":
            continue
        by_sec.setdefault(d.where.get("section") or "(全体)", []).append(d)
    for sid, ds in by_sec.items():
        es = sorted([d for d in ds if d.severity == "error"],
                    key=lambda d: (STAGE_ORDER.get(d.stage, 9), d.where.get("m") or 0))
        ws = sorted([d for d in ds if d.severity == "warning"],
                    key=lambda d: (-weight_of(d.code), STAGE_ORDER.get(d.stage, 9), d.where.get("m") or 0))
        sec = score.section(sid) if sid != "(全体)" else None
        rng = f"（{sec.measure_ms[0]}–{sec.measure_ms[-1]}小節）" if sec else ""
        verdict = "不合格" if es else "合格（警告あり）"
        lines = [f"=== LINT セクション {sid}{rng} 判定: {verdict}  E:{len(es)}  W:{len(ws)} ==="]
        for d in es + ws[:MAX_W]:
            lines.append(f"[{d.code}] {_loc(d)} {d.message}")
            if d.hint:
                lines.append(f"  直し方: {d.hint}")
        if len(ws) > MAX_W:
            lines.append(f"（ほかに警告 {len(ws) - MAX_W} 件）")
        tracks = sorted({d.where["track"] for d in es + ws if d.where.get("track")})
        if sec is not None:
            if tracks:
                lines.append(f"書き直す範囲: セクション {sid} の {', '.join(tracks)} の行だけを返してください")
            else:
                lines.append(f"書き直す範囲: セクション {sid} の見出しと記号行を確認してください")
        out[sid] = "\n".join(lines)
    return out
