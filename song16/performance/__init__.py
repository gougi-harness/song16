"""演奏層（演奏コンパイラ、song-1.7）。記譜の IR を読み、PerfIR を作る（IR は変えない）。

    from song16.performance import compile_performance, write_perf_midi, perf_json
    perf = compile_performance(parse_result, profile="classical_early")

この版では任意適用（opt-in）: API・CLI でプロファイルを指定したときか、`version: 1.7` の楽譜のときだけ使う。
neutral プロファイルは v0.4/v0.5 の暫定レンダリング（`NAME.mid`）をそのまま再現する（演奏層 §1 の 6）。
"""
from __future__ import annotations

import json
from fractions import Fraction
from typing import Optional

from ..diagnostics import DiagBag
from ..ir import HarmonyAnn
from ..midi import (MidiNote, PPQ, RENDER_TICKS_PER_SEC, _fix_overlaps, _meta, _track_chunk, build_smf,
                    channel_plan, midi_plan)
from ..perf import round_half_up
from ..views import sounding, tempo_map, unfold
from .context import Context
from .dynamics import Dynamics
from .model import Hold, PedalEvent, PerfIR, PerfNote, TempoCurve, TempoSeg
from .notes import NoteBuilder
from .pedal import PedalBuilder
from .perflint import perf_lint
from .profiles import (Options, load_instrument, load_perf_profile, perf_enabled, profile_exists,  # noqa: F401
                       resolve_profile_name)
from .tempo import TempoBuilder

F = Fraction

__all__ = ["compile_performance", "write_perf_midi", "perf_json", "perf_enabled", "resolve_profile_name",
           "build_perf_smf"]


def _score_of(x):
    return getattr(x, "score", x)


def _analysis(score, pr=None):
    """lint S4 の前計算（和声区間・非和声音）と、E2119 のセクション。和声記号が無ければ (None, set())。"""
    if not any(isinstance(a, HarmonyAnn) for a in score.annotations):
        return None, set()
    from ..lint.engine import LintContext, load_profile
    from ..lint.s4_harmony import S4Harmony
    from ..parser import ParseResult
    if pr is None or not hasattr(pr, "lint_opts"):
        pr = ParseResult(score, DiagBag(), False, score.meta.get("mode") or "default", {})
    prof = load_profile(pr.lint_opts.get("profile", "beethoven_early"))
    ctx = LintContext(pr, prof, "full", plan=score.plan)
    try:
        S4Harmony().run(ctx)
    except Exception:  # pragma: no cover - 防御（和声が読めなくても演奏は作る）
        return None, set()
    return ctx.s4_analysis, set(ctx.s4_blocked)


def compile_performance(pr_or_score, profile: Optional[str] = None, overrides: Optional[dict] = None) -> PerfIR:
    """overrides: プロファイルの値を上書きする dict（校正・テスト用。楽譜からは数値を書けない。§15 #12）。"""
    score = _score_of(pr_or_score)
    name = resolve_profile_name(score, profile)
    prof = load_perf_profile(name)
    if overrides:
        from .profiles import deep_merge
        prof = deep_merge(prof, overrides)
    if prof.get("neutral"):
        return _neutral(score, name, prof)
    analysis, blocked = _analysis(score, pr_or_score if hasattr(pr_or_score, "score") else None)
    ctx = Context(score, blocked, analysis)
    ctx.note_by_id = {sn.id: sn for sn in ctx.notes}
    opts = Options(prof, score.perf)
    phrases = ctx.phrases()
    cads = ctx.cadences(phrases)
    counters = {}
    curve = TempoBuilder(ctx, prof, opts, phrases, cads, counters).build()
    tracks = channel_plan(score)
    instruments = {p.id: load_instrument(p.source) for p in score.parts}
    nb = NoteBuilder(ctx, prof, opts, curve, phrases, counters, tracks)
    atoms = nb.atoms()
    atoms = nb.realize(atoms)
    nb.offsets(atoms)
    nb.durations(atoms)
    dyn = Dynamics(ctx, prof, opts, phrases, cads, analysis, counters, instruments)
    notes = nb.to_perf(atoms, dyn)
    pb = PedalBuilder(ctx, prof, opts, curve, notes, counters, tracks, instruments)
    pb.slur_lookup = nb.slur_state
    pedal = pb.build()
    # MIDI の tick に丸めたあとの同じ音高の重なり（v0.2 の D-56 と同じ処理）
    _, adjusted = _midi_notes(notes)
    if adjusted:
        counters["restrike_trim"] = counters.get("restrike_trim", 0) + len(adjusted)
    neutral_dur = tempo_map(score, ctx.unf).duration_sec
    findings = perf_lint(ctx, prof, curve, notes, pedal, counters, neutral_dur, pb.manual_regions, dyn)
    balance = counters.pop("_balance", {})
    stats = _stats(notes, curve, pedal, counters, phrases, cads, pb, ctx)
    stats["balance"] = balance  # v0.7（項目7-3）: セクションごとの旋律と他の声部の釣り合い
    title = score.meta.get("title")
    return PerfIR(name, prof.get("chain", [name]), curve, notes, pedal, findings,
                  options={"profile": name, **opts.to_dict()}, stats=stats, neutral=False, tracks=tracks,
                  title=str(title) if title else None)


def _stats(notes, curve, pedal, counters, phrases, cads, pb, ctx) -> dict:
    keys = ("arch", "peak", "metric", "register", "tension", "resolution", "appoggiatura", "resolution_note",
            "role", "voicing", "figuration", "repeat", "ornament", "rule_sum", "N1", "bal")
    agg = {}
    for k in keys:
        vals = [float(n.breakdown[k]) for n in notes if isinstance(n.breakdown.get(k), (int, float))
                and not isinstance(n.breakdown.get(k), bool)]
        if vals:
            agg[k] = {"n": len(vals), "mean": round(sum(vals) / len(vals), 3), "max": round(max(vals), 3),
                      "min": round(min(vals), 3)}
    r = [x for x in curve.ratio]
    changes = sum(1 for e in pedal if e.value > 0)
    return {"notes": len(notes), "duration_sec": round(curve.duration_sec, 4),
            "velocity_rules": agg,
            "tempo_ratio_range": [round(min(r), 4), round(max(r), 4)] if r else None,
            "pedal_downs": changes, "pedal_events": len(pedal),
            "pedal_decisions": getattr(pb, "decisions", {}),
            "counters": dict(sorted(counters.items())),
            "phrases": [{"section": p.section, "bars": list(p.bars), "u0": str(p.u0), "u1": str(p.u1),
                         "inferred": p.inferred, "breath": p.breath} for p in phrases],
            "cadences": [{"u": str(cd.u), "type": cd.ctype, "rule": cd.rit_kind, "section": cd.section, "src": cd.src}
                         for cd in cads],
            "dropped": len(ctx.dropped)}


# ------------------------------------------------------------------ 中立モード
def _neutral(score, name, prof) -> PerfIR:
    unf = unfold(score)
    tm = tempo_map(score, unf)
    plan = midi_plan(score, "render")
    sn_by = {sn.id: sn for sn in sounding(score, unf)}
    part_of = {t.index: t.part for t in plan.tracks}
    notes = []
    for n in plan.notes:
        sn = sn_by.get(n.src)
        notes.append(PerfNote(n.src, part_of.get(n.track, ""), sn.voice if sn else "", n.channel, n.pitch,
                              n.tick / RENDER_TICKS_PER_SEC, (n.tick + n.length) / RENDER_TICKS_PER_SEC,
                              n.velocity, {"neutral": True}, n.track, sn.onset_u if sn else None))
    h = F(1, 48)
    import math
    ncell = max(1, math.ceil(tm.total_u / h))
    cells = [tm.bpm_at(h * i + h / 2) for i in range(ncell)]
    segs = [TempoSeg(F(u0), F(u1), "const" if b0 == b1 else "ramp", float(b0), float(b1), 1.0, "tempo_map")
            for u0, u1, b0, b1 in tm.segs]
    holds = [Hold(F(iu), float(sec), kind) for iu, sec, kind, _ in tm.inserts]
    curve = TempoCurve(tm.total_u, h, cells, list(cells), [1.0] * ncell, [False] * ncell, segs, holds, [])
    title = score.meta.get("title")
    return PerfIR(name, prof.get("chain", [name]), curve, notes, [], [], options={"profile": name},
                  stats={"notes": len(notes), "neutral": True, "duration_sec": round(tm.duration_sec, 4)},
                  neutral=True, tracks=plan.tracks, title=str(title) if title else None)


# ------------------------------------------------------------------ 書き出し（P10）
def _midi_notes(notes):
    mn = []
    for n in notes:
        on = round_half_up(n.on * RENDER_TICKS_PER_SEC)
        off = round_half_up(n.off * RENDER_TICKS_PER_SEC)
        mn.append(MidiNote(n.track, n.channel, on, max(1, off - on), n.pitch, n.velocity, n.id))
    adjusted = []
    return _fix_overlaps(mn, adjusted), adjusted


def build_perf_smf(perf: PerfIR, score) -> bytes:
    """perf.mid のバイト列。BPM 120 固定（1秒 = 1920 tick）の上に秒を焼き込み、CC64 を含める（演奏層 §3・§15 #10）。"""
    if perf.neutral:
        return build_smf(midi_plan(score, "render"))
    rp = midi_plan(score, "render")
    cond = []
    if rp.title:
        cond.append((0, 0, _meta(0x03, rp.title.encode("utf-8"))))
    for tk, n, d in rp.timesigs:
        cond.append((tk, 1, _meta(0x58, bytes([n, max(0, d.bit_length() - 1), 24, 8]))))
    for tk, sf, mi in rp.keysigs:
        cond.append((tk, 1, _meta(0x59, bytes([sf & 0xFF, mi]))))
    for tk, us in rp.tempos:
        cond.append((tk, 2, _meta(0x51, us.to_bytes(3, "big"))))
    chunks = [_track_chunk(cond)]
    mnotes, _ = _midi_notes(perf.notes)
    by_track = {}
    for n in mnotes:
        by_track.setdefault(n.track, []).append(n)
    ped_by = {}
    for e in perf.pedal:
        ped_by.setdefault(e.track, []).append(e)
    for t in perf.tracks:
        ev = [(0, 0, _meta(0x03, t.name.encode("utf-8")))]
        if t.program is not None:
            ev.append((0, 1, bytes([0xC0 | t.channel, t.program])))
        for n in by_track.get(t.index, []):
            ev.append((n.tick, 3, bytes([0x90 | n.channel, n.pitch, n.velocity])))
            ev.append((n.tick + n.length, 2, bytes([0x80 | n.channel, n.pitch, 0])))
        for e in ped_by.get(t.index, []):
            tk = max(0, round_half_up(e.t * RENDER_TICKS_PER_SEC))
            # 同じ tick では「上げ」を note-off・note-on より前に、「踏む」を note-on の後に置く（後踏み）
            ev.append((tk, 1 if e.value == 0 else 4, bytes([0xB0 | e.channel, 64, e.value])))
        chunks.append(_track_chunk(ev))
    import struct
    header = b"MThd" + struct.pack(">IHHH", 6, 1, len(chunks), PPQ)
    return header + b"".join(chunks)


def write_perf_midi(perf: PerfIR, score, path: str) -> None:
    with open(path, "wb") as fh:
        fh.write(build_perf_smf(perf, score))


def perf_json(perf: PerfIR) -> str:
    return json.dumps(perf.to_json(), ensure_ascii=False, indent=1)
