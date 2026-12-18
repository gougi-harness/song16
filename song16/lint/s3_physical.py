"""S3 機械的検証（lint 仕様 §13、分野20）と、lint 側で判定する S2 規則（E2100）。"""
from __future__ import annotations

from fractions import Fraction
from typing import Dict, List, Tuple

from ..diagnostics import DiagBag
from ..ir import HarmonyAnn, Pitch, parse_pitch
from ..views import sounding
from .engine import LintContext, rule

F = Fraction


def _where(score, m, off=None):
    meas = score.measure(m)
    beat = None
    if off is not None:
        full = off + meas.pad_left
        b = int(full // meas.beat_len) + 1
        rem = (full - (b - 1) * meas.beat_len) * 4
        beat = str(b) if rem == 0 else f"{b}+{rem}"
    return {"section": meas.section, "bar": meas.bar, "m": m, "number": meas.number, "beat": beat}


def _ev_src(score, eid):
    for _, v in score.voices():
        for e in v.events:
            if e.id == eid:
                return e
    return None


def _add(bag: DiagBag, score, code, msg, m, off=None, ev=None, track=None, hint=None, evidence=None):
    w = _where(score, m, off)
    line = col = None
    if ev is not None and ev.src is not None:
        line, col = ev.src.line, ev.src.col
        track = track or ev.voice
    bag.add(code, msg, line=line, col=col, track=track, hint=hint, evidence=evidence, **w)


# ------------------------------------------------------------------ S2: E2100
@rule("E2100", "S2", levels=("full",))
def harm_coverage(ctx: LintContext, bag: DiagBag):
    # D-F3-1: プロファイル単位の免除スイッチ。s2.harm_required=false のときだけ
    # このプロファイル（extends チェーンで継承したプロファイルを含む）に限って
    # harm 必須チェック（E2100）を免除する。キーが無い場合のフォールバックは
    # true（必須）なので、既存の古典派プロファイル（beethoven_early 等）は
    # 何も書かなくても従来通り必須のまま。mode や曲全体には波及しない
    # （load_profile 済みの ctx.profile だけを見るため、他プロファイルや
    # 他の曲に影響しない）。
    if not ctx.profile.get("s2", {}).get("harm_required", True):
        return
    if ctx.pr.mode != "classical":
        return
    sc = ctx.score
    have = {a.pos[0] for a in sc.annotations if isinstance(a, HarmonyAnn)}
    for s in sc.sections:
        missing = [m for m in s.measure_ms if m not in have]
        if not missing:
            continue
        bars = [sc.measure(m).bar for m in missing]
        bag.add("E2100", f"セクション {s.id} の {len(missing)} 小節に和声記号がありません（小節 "
                         f"{', '.join(map(str, bars[:8]))}{' …' if len(bars) > 8 else ''}）",
                section=s.id, bar=bars[0], m=missing[0], number=sc.measure(missing[0]).number,
                hint="harm: 行で全小節に和声記号を書いてください（前の和声が続くなら =）")


# ------------------------------------------------------------------ 段ごとの打鍵の集計（書かれた楽譜）
def _staff_slices(ctx: LintContext):
    """(part, staff) ごと・小節ごと・onset ごとに、打鍵した音・保持中の音を返す。"""
    sc = ctx.score
    out = []
    for p in sc.parts:
        if p.percussion:
            continue
        for meas in sc.measures:
            per_staff: Dict[int, list] = {}
            for v in p.voices:
                for e in sc.events_in(v, meas.m):
                    if e.kind == "note":
                        per_staff.setdefault(v.staff, []).append(e)
            offs = sorted({e.off for lst in per_staff.values() for e in lst})
            for off in offs:
                info = {}
                for st, evs in per_staff.items():
                    struck, held, eids, arp = [], [], [], False
                    for e in evs:
                        if e.off == off:
                            for h in e.heads:
                                (held if h.tie_stop else struck).append(h.pitch.midi)
                            eids.append(e)
                            arp = arp or any(o.kind == "arp" for o in e.orns)
                        elif e.off < off < e.end:
                            held += [h.pitch.midi for h in e.heads]
                    info[st] = (struck, held, eids, arp)
                out.append((p, meas, off, info))
    return out


@rule("E2010", "S3")
def hand_span(ctx: LintContext, bag: DiagBag):
    pr = ctx.profile
    sc = ctx.score
    for p, meas, off, info in _staff_slices(ctx):
        for st, (struck, held, evs, arp) in info.items():
            if len(set(struck)) >= 2:
                span = max(struck) - min(struck)
                lim = pr["hand_span"]["error_arp"] if arp else pr["hand_span"]["error"]
                names = " ".join(Pitch.from_midi(x).name for x in sorted(set(struck)))
                if span > lim:
                    _add(bag, sc, "E2010", f"第{st}段の同時打鍵の幅が {span} 半音です（上限 {lim}）: {names}",
                         meas.m, off, evs[0],
                         hint="1音を1オクターヴ移すか、和音に @arp を付けてください",
                         evidence={"span": span, "limit": lim})
                elif span > pr["hand_span"]["warn"] and not arp:
                    _add(bag, sc, "W2011", f"第{st}段の同時打鍵の幅が {span} 半音です（1オクターヴ超）: {names}",
                         meas.m, off, evs[0], evidence={"span": span})
            n = len(set(struck))
            if n > pr["max_simul"]:
                _add(bag, sc, "E2012", f"第{st}段で {n} 音を同時に打鍵しています（上限 {pr['max_simul']}）",
                     meas.m, off, evs[0] if evs else None,
                     hint="和音の音を減らすか、もう一方の手に分けてください")
            allnotes = struck + held
            if struck and len(allnotes) >= 2:
                span2 = max(allnotes) - min(allnotes)
                if span2 > pr["held_span_warn"] and (max(struck) - min(struck)) <= pr["hand_span"]["error"]:
                    _add(bag, sc, "W2014", f"第{st}段の保持音を含めた幅が {span2} 半音です"
                                           f"（ペダルか指の保持が必要）", meas.m, off, evs[0] if evs else None)


@rule("W2013", "S3")
def hand_crossing(ctx: LintContext, bag: DiagBag):
    sc = ctx.score
    for p, meas, off, info in _staff_slices(ctx):
        if 1 not in info or 2 not in info:
            continue
        s1, h1, e1, _ = info[1]
        s2, h2, e2, _ = info[2]
        a1, a2 = s1 + h1, s2 + h2
        if not (s1 or s2) or not a1 or not a2:
            continue
        if min(a1) <= max(a2) - 2:
            _add(bag, sc, "W2013", f"手が交差しています（右手の最低音 {Pitch.from_midi(min(a1)).name} < "
                                   f"左手の最高音 {Pitch.from_midi(max(a2)).name}）",
                 meas.m, off, (e1 or e2)[0] if (e1 or e2) else None)


@rule("W2024", "S3")
def low_interval(ctx: LintContext, bag: DiagBag):
    sc = ctx.score
    lim = {int(k): parse_pitch(v).midi for k, v in ctx.profile["low_interval_limits"].items()}
    for p, meas, off, info in _staff_slices(ctx):
        struck = [x for st in info.values() for x in st[0]]
        if not struck:
            continue
        notes = sorted(set(x for st in info.values() for x in st[0] + st[1]))
        for a, b in zip(notes, notes[1:]):
            iv = b - a
            if 1 <= iv <= 11 and a < lim[iv]:
                evs = [e for st in info.values() for e in st[2]]
                _add(bag, sc, "W2024", f"低音域で音程が狭すぎます（{Pitch.from_midi(a).name}–"
                                       f"{Pitch.from_midi(b).name}、{iv} 半音。下限 "
                                       f"{Pitch.from_midi(lim[iv]).name}）",
                     meas.m, off, evs[0] if evs else None)
                break


@rule("W2002", "S3")
def era_range(ctx: LintContext, bag: DiagBag):
    rng = ctx.profile.get("range") or ctx.profile.get("era_range")  # v0.7: range（楽器の音域）を優先
    if not rng or ctx.pr.mode != "classical":
        return
    lo, hi = parse_pitch(rng[0]).midi, parse_pitch(rng[1]).midi
    sc = ctx.score
    for p, v in sc.voices():
        if p.percussion:
            continue
        for e in v.events:
            for h in e.heads:
                if not lo <= h.pitch.midi <= hi:
                    _add(bag, sc, "W2002", f"{h.pitch.name} は時代の楽器の音域 {rng[0]}–{rng[1]} の外です",
                         e.m, e.off, e)


# ------------------------------------------------------------------ 展開後・秒単位の規則
def _onset_groups(ctx: LintContext):
    """(part, staff) ごとに、展開後の onset を時刻順に [(u, [midi], [event])] で返す。"""
    ctx.ensure_views()
    sc = ctx.score
    groups: Dict[Tuple[str, int], Dict[Fraction, list]] = {}
    for inst in ctx.unf.instances:
        for p in sc.parts:
            if p.percussion:
                continue
            for v in p.voices:
                for e in sc.events_in(v, inst.m):
                    if e.kind != "note":
                        continue
                    struck = [h.pitch.midi for h in e.heads if not h.tie_stop]
                    if not struck:
                        continue
                    u = inst.abs_u + e.off
                    g = groups.setdefault((p.id, v.staff), {}).setdefault(u, [[], []])
                    g[0].extend(struck)
                    g[1].append(e)
    return {k: sorted(((u, x[0], x[1]) for u, x in d.items()), key=lambda t: t[0])
            for k, d in groups.items()}


def _min_dt(table, d):
    for maxd, dt in table:
        if d <= maxd:
            return dt
    return table[-1][1]


@rule("E2020", "S3")
def leaps(ctx: LintContext, bag: DiagBag):
    pr = ctx.profile
    table = pr["leap_table"]
    fac = pr["leap_warn_factor"]
    # v0.7（項目6）: 手の位置。直前の数音（window 個の onset。今の音を含む）と合わせて片手の幅
    # （span 半音。既定は hand_span.error）に収まる動きは、手の移動ではなく指の動きとみなし、跳躍の表を使わない
    hp = pr.get("hand_position") or {}
    hp_window = int(hp.get("window", 3))
    hp_span = int(hp.get("span", pr.get("hand_span", {}).get("error", 16)))
    use_hp = bool(hp.get("enabled", True))
    sc = ctx.score
    seen = set()
    for (pid, st), lst in _onset_groups(ctx).items():
        for idx, ((u1, n1, e1), (u2, n2, e2)) in enumerate(zip(lst, lst[1:])):
            lo1, hi1, lo2, hi2 = min(n1), max(n1), min(n2), max(n2)
            d = max(0, lo2 - hi1, lo1 - hi2)
            need = _min_dt(table, d)
            if need <= 0:
                continue
            if use_hp:
                win = [x for g in lst[max(0, idx + 2 - hp_window):idx + 2] for x in g[1]]
                if max(win) - min(win) <= hp_span:
                    continue
            dt = ctx.tmap.sec(u2) - ctx.tmap.sec(u1)
            key = (e1[0].id, e2[0].id)
            if key in seen:
                continue
            if dt < need:
                seen.add(key)
                _add(bag, sc, "E2020", f"第{st}段の {Pitch.from_midi(hi1 if lo2 > hi1 else lo1).name} → "
                                       f"{Pitch.from_midi(lo2 if lo2 > hi1 else hi2).name}（{d} 半音）の跳躍が "
                                       f"{dt:.3f} 秒です（最小 {need:.2f} 秒）",
                     e2[0].m, e2[0].off, e2[0],
                     hint="跳躍の先の音を1オクターヴ近づけるか、音価を長くしてください",
                     evidence={"distance": d, "dt": round(dt, 4), "min_dt": need})
            elif dt < need * fac:
                seen.add(key)
                _add(bag, sc, "W2021", f"第{st}段の {d} 半音の跳躍が {dt:.3f} 秒です（余裕が少ない。最小 {need:.2f} 秒）",
                     e2[0].m, e2[0].off, e2[0])


@rule("E2022", "S3")
def restrike(ctx: LintContext, bag: DiagBag):
    ctx.ensure_views()
    sc = ctx.score
    lim = ctx.profile["restrike_min_sec"]
    notes = [n for n in sounding(sc, ctx.unf) if n.struck and not sc.part(n.part).percussion]
    by_key: Dict[Tuple[str, int], list] = {}
    for n in notes:
        by_key.setdefault((n.part, n.midi), []).append(n)
    seen = set()
    for (pid, midi), lst in by_key.items():
        lst.sort(key=lambda n: n.onset_u)
        for a, b in zip(lst, lst[1:]):
            if b.onset_u == a.onset_u:
                continue
            dt = ctx.tmap.sec(b.onset_u) - ctx.tmap.sec(a.onset_u)
            if dt < lim and b.src_event not in seen:
                seen.add(b.src_event)
                e = _ev_src(sc, b.src_event)
                _add(bag, sc, "E2022", f"{Pitch.from_midi(midi).name} を {dt:.3f} 秒で打ち直しています"
                                       f"（最小 {lim} 秒）", e.m, e.off, e,
                     hint="同じ音の連打はタイでつなぐか、音価を長くしてください")


@rule("W2023", "S3")
def density(ctx: LintContext, bag: DiagBag):
    sc = ctx.score
    rate = ctx.profile["rate_max_per_sec"]
    for (pid, st), lst in _onset_groups(ctx).items():
        times = [(ctx.tmap.sec(u), evs) for u, _, evs in lst]
        j = 0
        i = 0
        while i < len(times):
            t0 = times[i][0]
            while j < len(times) and times[j][0] < t0 + 1.0:
                j += 1
            if j - i > rate:
                e = times[i][1][0]
                _add(bag, sc, "W2023", f"第{st}段で1秒間に {j - i} 回打鍵しています（上限 {rate}）",
                     e.m, e.off, e)
                # 同じ密集を重ねて報告しない
                while i < len(times) and times[i][0] < t0 + 1.0:
                    i += 1
                continue
            i += 1


@rule("W2053", "S3")
def kind_range(ctx: LintContext, bag: DiagBag):
    """v1.0 B3・B4: 弦のパート（kind=bowed）で range= を書いていないとき、kind の既定の音域（実音）で検査する。
    楽譜は実音で書く（transpose= は MusicXML の記譜にだけ効く）ので、コントラバスも実音で判定する。小節ごとに1件。"""
    if ctx.pr.mode != "classical":
        return
    from ..parts import default_range_names
    sc = ctx.score
    for p in sc.parts:
        if p.percussion or p.range:
            continue
        rng = default_range_names(p)
        if not rng:
            continue
        lo, hi = parse_pitch(rng[0]).midi, parse_pitch(rng[1]).midi
        for v in p.voices:
            seen = set()
            for e in v.events:
                if e.kind != "note" or e.m in seen:
                    continue
                bad = [h.pitch for h in e.heads if not lo <= h.pitch.midi <= hi]
                if bad:
                    seen.add(e.m)
                    _add(bag, sc, "W2053", f"{bad[0].name} は {p.name}（kind=bowed）の既定の音域 {rng[0]}–{rng[1]}"
                                           f"（実音、未校正）の外です", e.m, e.off, e,
                         evidence={"pitch": bad[0].name, "range": list(rng), "part": p.id},
                         hint="音を1オクターヴ動かすか、part: に range= を書いてください")
