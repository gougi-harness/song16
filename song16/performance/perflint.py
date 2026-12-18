"""P9 演奏の検査（perf-lint、演奏層 §13）。所見のコードは 30xx、段は PERF。"""
from __future__ import annotations

from fractions import Fraction
from statistics import median
from typing import Dict, List

from ..diagnostics import DiagBag
from .pedal import chord_members_both

F = Fraction


def perf_lint(ctx, prof: dict, curve, notes, pedal, counters, neutral_duration: float,
              manual_regions: Dict[str, list], dyn) -> list:
    bag = DiagBag()
    lt = prof.get("lint", {})
    sc = ctx.s

    def where(u):
        if u is None or not ctx.insts:
            return {}
        k = ctx.inst_at(u)
        meas = sc.measure(ctx.insts[k].m)
        return {"section": meas.section, "bar": meas.bar, "m": meas.m, "number": meas.number}

    # W3001: 記号の無いところで1拍あたり ±8% を超えるテンポの変化
    lim = float(lt.get("tempo_slope_warn", 0.08))
    h = curve.h
    n = len(curve.bpm)
    reported = set()
    for i in range(n):
        u = h * i
        beat = ctx.beat_len(u)
        j = i + int(beat / h)
        if j >= n or curve.protected[i] or curve.protected[j]:
            continue
        if any(curve.protected[k] for k in range(i, j + 1)):
            continue
        a, b = curve.bpm[i], curve.bpm[j]
        ratio_score = curve.score_bpm[j] / curve.score_bpm[i]
        ch = (b / a) / ratio_score - 1.0
        if abs(ch) > lim:
            w = where(u)
            key = (w.get("section"), w.get("bar"))
            if key in reported:
                continue
            reported.add(key)
            d = bag.add("W3001", f"記号の無いところで、テンポが1拍で {ch * 100:+.1f}% 変わります（上限 ±{lim * 100:.0f}%）",
                        hint="規則のテンポ（rubato・終止のリタルダンド）を弱めるか、楽譜に rit.・accel. を書いてください",
                        evidence={"u": str(u), "change": round(ch, 4)}, **w)
    # W3002: 演奏時間のずれ
    dl = float(lt.get("duration_warn", 0.08))
    dur = curve.duration_sec
    if neutral_duration > 0:
        diff = dur / neutral_duration - 1.0
        if abs(diff) > dl:
            bag.add("W3002", f"演奏時間 {dur:.2f} 秒が、楽譜どおりの見積もり {neutral_duration:.2f} 秒から "
                             f"{diff * 100:+.1f}% ずれています（上限 ±{dl * 100:.0f}%。規則が強すぎます）",
                    evidence={"duration_sec": round(dur, 3), "neutral_sec": round(neutral_duration, 3)})
    # W3003: 強弱の幅
    soft, loud = [], []
    for pn in notes:
        if pn.u is None or pn.kind != "note":
            continue
        lv = pn.breakdown.get("level")
        if lv is None:
            continue
        if lv <= dyn.table["p"] + 1e-9:
            soft.append(pn.velocity)
        elif lv >= dyn.table["f"] - 1e-9:
            loud.append(pn.velocity)
    rng = float(lt.get("dyn_range_min", 25))
    if soft and loud and median(loud) - median(soft) < rng:
        bag.add("W3003", f"pp〜p と f〜ff の velocity の中央値の差が {median(loud) - median(soft):.1f} です（{rng:.0f} 未満）",
                evidence={"soft_median": median(soft), "loud_median": median(loud)})
    # W3004: ヘアピンと逆向きの動き
    steps = sorted(dyn.table.values())
    step = sum(b - a for a, b in zip(steps, steps[1:])) / max(1, len(steps) - 1)
    k_rev = float(lt.get("hairpin_reverse_steps", 2))
    for u0, u1, run, kind, sk, ident in dyn.hairpins:
        ns = sorted([pn for pn in notes if pn.u is not None and u0 <= pn.u < u1 and pn.kind == "note"
                     and ((sk == "v" and pn.voice == ident) or (sk == "g" and pn.part == ident))],
                    key=lambda x: x.u)
        if len(ns) < 2:
            continue
        first = ns[0].velocity
        sign = 1 if kind == "cresc" else -1
        worst = min((sign * (x.velocity - first) for x in ns), default=0)
        if worst <= -k_rev * step:
            bag.add("W3004", f"ヘアピン（{kind}）の区間で、velocity が向きと逆に {-worst:.0f} 動きます",
                    **where(u0))
    # ペダル（W3010〜W3013）
    by_part: Dict[str, list] = {}
    for e in pedal:
        by_part.setdefault(e.part, []).append(e)
    reg = 60
    for part, evs in by_part.items():
        downs = []
        st, t0 = 0, None
        for e in sorted(evs, key=lambda x: x.t):
            if e.value > 0 and st == 0:
                t0 = e.t
            elif e.value == 0 and st > 0:
                downs.append((t0, e.t))
            st = e.value
        pn = [x for x in notes if x.part == part]
        # 響きの区間: 音の終わりがペダルの中なら、ペダルを上げるまで
        def ring(x):
            for a, b in downs:
                if a <= x.off < b:
                    return x.on, b
            return x.on, x.off
        low = [(x, ring(x)) for x in pn if x.pitch < reg]
        blur = 0
        first_blur = None
        for i in range(len(low)):
            for j in range(i + 1, len(low)):
                (x, (a0, a1)), (y, (b0, b1)) = low[i], low[j]
                if abs(x.pitch - y.pitch) not in (1, 2):
                    continue
                later = y if (y.on, y.pitch) >= (x.on, x.pitch) else x
                if chord_members_both(ctx, later.u, x.pitch, y.pitch):
                    continue  # v0.7（項目5）: 2音とも、その時点の和声記号の構成音なら濁りとしない
                s0, s1 = max(a0, b0), min(a1, b1)
                if s1 - s0 > 0.03 and any(a <= s0 < b for a, b in downs):
                    blur += 1
                    first_blur = first_blur or (y if y.on > x.on else x)
        if blur:
            bag.add("W3010", f"パート {part}: ペダルを踏んでいる間に、C4 より低い2音が半音か全音で重なって鳴ります（{blur} か所）",
                    hint="ペダルの踏み替えを足すか、低音の動きを変えてください", **where(first_blur.u))
        # W3011
        bar_len = None
        for a, b in downs:
            silent = [x for x in pn if x.on < b and x.off > a]
            if not silent:
                continue
            events = sorted((x.on, x.off) for x in silent)
            cur = a
            for s, e2 in events:
                if s > cur:
                    gap_s = s - cur
                    u = None
                    bar_sec = 60.0 / curve.bpm_at(F(0)) * float(sc.measures[0].len) if sc.measures else 2.0
                    if gap_s >= bar_sec * float(lt.get("rest_bar_warn", 1)):
                        bag.add("W3011", f"パート {part}: ペダルを踏んだまま {gap_s:.2f} 秒（1小節以上）休んでいます")
                        break
                cur = max(cur, e2)
        # W3012・W3013（手書きのペダル）
        for a, b in manual_regions.get(part, []):
            st_notes = [x for x in pn if a <= x.on < b and x.u is not None and
                        {"staccato", "staccatissimo"} & ctx.events[_event_of(ctx, x)][2].artic]
            if st_notes:
                bag.add("W3012", f"パート {part}: 手書きのペダルが、スタッカートの音 {len(st_notes)} 個と重なっています",
                        hint="スタッカートの区間ではペダルを上げてください（手書きを優先しました）", **where(st_notes[0].u))
            for sp_a, sp_b in zip(ctx.uspans, ctx.uspans[1:]):
                tb = curve.sec(sp_b.u0)
                if not (a < tb < b):
                    continue
                if any(abs(e.t - tb) < 0.2 and e.value == 0 for e in evs):
                    continue
                pa = {x.pitch for x in pn if x.pitch < reg and x.u is not None and sp_a.u0 <= x.u < sp_a.u1}
                pb = {x.pitch for x in pn if x.pitch < reg and x.u is not None and sp_b.u0 <= x.u < sp_b.u1}
                if any(abs(p - q) == 1 for p in pa for q in pb):
                    bag.add("W3013", f"パート {part}: 手書きのペダルが和声の変わり目をまたいで踏み続けられ、低音が半音で濁ります",
                            **where(sp_b.u0))
                    break
    # I3030（v0.7、項目7-3）: セクションごとの釣り合い。旋律の各音と、同じ時刻に始まる同じパートの他の声部の
    # 最も強い音との velocity の差。中央値が目安（balance_min_median、未校正）を下回れば、そう書き添える
    bal_min = lt.get("balance_min_median")
    by_sec: Dict[str, list] = {}
    order: List[str] = []
    others: Dict[tuple, int] = {}
    for pn in notes:
        if pn.kind == "note" and pn.u is not None and pn.voice not in ctx.melody_voices:
            k = (pn.part, pn.u)
            others[k] = max(others.get(k, 0), pn.velocity)
    for pn in sorted(notes, key=lambda x: (x.on, x.pitch)):
        if pn.kind != "note" or pn.u is None or pn.voice not in ctx.melody_voices:
            continue
        o = others.get((pn.part, pn.u))
        if o is None:
            continue
        sec = ctx.section_at(pn.u)
        if sec not in by_sec:
            by_sec[sec] = []
            order.append(sec)
        by_sec[sec].append((pn.velocity, o))
    balance = {}
    for sec in order:
        pairs = by_sec[sec]
        diffs = [a - b for a, b in pairs]
        md = median(diffs)
        mel_med = median(a for a, _ in pairs)
        oth_med = median(b for _, b in pairs)
        below = bal_min is not None and md < float(bal_min)
        balance[sec] = {"n": len(pairs), "diff_median": md, "diff_min": min(diffs),
                        "melody_median": mel_med, "others_median": oth_med, "below_target": below}
        msg = (f"セクション {sec}: 旋律と、同時に鳴る他の声部との velocity の差は中央値 {md:+g}（最小 {min(diffs):+g}、"
               f"{len(pairs)} 組）。旋律の中央値 {mel_med:g}・他の声部の中央値 {oth_med:g}")
        if below:
            msg += f"。目安 {float(bal_min):+g}（未校正）を下回ります"
        bag.add("I3030", msg, section=sec, evidence=balance[sec])
    counters["_balance"] = balance
    # I3020〜I3022
    capped = {k: v for k, v in counters.items() if k in ("dyn_cap", "offset_cap", "tempo_range", "tempo_slope_cells") and v}
    if capped:
        bag.add("I3020", "規則の上限で切った件数: " + "、".join(f"{k} {v}" for k, v in sorted(capped.items())),
                evidence=capped)
    if counters.get("order_zeroed"):
        bag.add("I3021", f"順番と最小の間隔を保つため、ずれを 0 にした音が {counters['order_zeroed']} 個あります")
    if counters.get("restrike_trim"):
        bag.add("I3022", f"同じ音高の重なりを {counters['restrike_trim']} か所で切りました")
    return bag.items


def _event_of(ctx, pn) -> str:
    sid = pn.id.split("#")[0]
    sn = ctx.note_by_id.get(sid)
    return sn.src_event if sn else next(iter(ctx.events))
