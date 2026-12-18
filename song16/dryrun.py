"""dry-run（記譜仕様 §6.1 ＋ lint 仕様 §20.4）。"""
from __future__ import annotations

import json
import os
from typing import Optional

from .ir import score_to_json
from .lint import run_lint
from .midi import write_midi
from .musicxml import write_musicxml
from .parser import parse_song
from .views import tempo_map, unfold


def _summary(score):
    unf = unfold(score)
    tm = tempo_map(score, unf)
    passes = {}
    for inst in unf.instances:
        sec = score.section_of(inst.m)
        if sec and inst.m == sec.measure_ms[0]:
            passes[sec.id] = passes.get(sec.id, 0) + 1
    voices = {}
    for _, v in score.voices():
        notes = [e for e in v.events if e.kind == "note"]
        mids = [h.pitch for e in notes for h in e.heads]
        voices[v.id] = {"onsets": len(notes),
                        "range": [min(mids, key=lambda p: p.midi).name,
                                  max(mids, key=lambda p: p.midi).name] if mids else None}
    return {
        "measures_written": len(score.measures),
        "measures_unfolded": len(unf.instances),
        "duration_sec_est": round(tm.duration_sec, 2),
        "voices": voices,
        "sections": [{"id": s.id, "m": [s.measure_ms[0], s.measure_ms[-1]],
                      "passes": passes.get(s.id, 0)} for s in score.sections],
        "seams": [list(x) for x in unf.seams],
    }


def dry_run(text: str, out_dir: Optional[str] = None, name: str = "song", level: Optional[str] = None,
            plan: Optional[dict] = None, perf: Optional[str] = None) -> dict:
    """perf: 演奏層のプロファイル名（song-1.7。任意適用）。指定が無く、楽譜が 1.6 以前なら演奏層は使わない
    （出力は v0.5 と同じ）。1.7 の楽譜では、指定が無くてもプロファイルの既定で演奏層を使う。"""
    pr = parse_song(text)
    rep = run_lint(pr, level=level, plan=plan)
    diags = [d.to_dict() for d in rep.diagnostics]
    result = {
        "ok": rep.passed,
        "format": pr.score.meta.get("format"),
        "mode": pr.mode,
        "summary": None,
        "diagnostics": diags,
        "artifacts": {},
        "lint": rep.to_dict(),
    }
    if pr.ok:
        try:
            result["summary"] = _summary(pr.score)
            result["summary"]["arrangement"] = rep.arrangement
        except Exception as exc:  # pragma: no cover - 防御
            result["summary"] = {"error": repr(exc)}
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            ir_path = os.path.join(out_dir, f"{name}.ir.json")
            xml_path = os.path.join(out_dir, f"{name}.musicxml")
            map_path = os.path.join(out_dir, f"{name}.map.json")
            with open(ir_path, "w", encoding="utf-8") as fh:
                json.dump(score_to_json(pr.score), fh, ensure_ascii=False, indent=1)
            write_musicxml(pr.score, xml_path, map_path)
            render_path = os.path.join(out_dir, f"{name}.mid")
            score_mid_path = os.path.join(out_dir, f"{name}.score.mid")
            write_midi(pr.score, render_path, mode="render")
            write_midi(pr.score, score_mid_path, mode="score")
            result["artifacts"] = {"ir": ir_path, "musicxml": xml_path, "map": map_path,
                                   "midi": render_path, "score_midi": score_mid_path}
        _perf_block(pr, result, out_dir, name, perf)
    return result


def _perf_block(pr, result: dict, out_dir, name, perf) -> None:
    """演奏層（song-1.7、v0.6）。有効なときだけ result["perf"] と perf.mid・perf.json を足す。"""
    from .performance import compile_performance, perf_enabled, perf_json, write_perf_midi
    if not perf_enabled(pr.score, perf):
        return
    try:
        pf = compile_performance(pr, perf)
    except Exception as exc:  # pragma: no cover - 防御（演奏層の不具合で記譜の出力を止めない）
        result["perf"] = {"error": repr(exc)}
        return
    result["perf"] = {"profile": pf.profile, "profile_chain": pf.profile_chain, "neutral": pf.neutral,
                      "duration_sec": round(pf.tempo.duration_sec, 4),
                      "findings": [d.to_dict() for d in pf.findings], "stats": pf.stats}
    if out_dir:
        mid = os.path.join(out_dir, f"{name}.perf.mid")
        js = os.path.join(out_dir, f"{name}.perf.json")
        write_perf_midi(pf, pr.score, mid)
        with open(js, "w", encoding="utf-8") as fh:
            fh.write(perf_json(pf))
        result["artifacts"]["perf_midi"] = mid
        result["artifacts"]["perf_json"] = js
