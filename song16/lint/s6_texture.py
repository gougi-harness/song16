"""S6 のテクスチャとトピックの検査（v0.9、V1・M3・M1）。

- W2962 宣言した図形（plan: figure=）と、実際の伴奏の型が合わない
- W2963 ソナタ形式で、主題（P）・副主題（S）・展開部（D）の左手が同じ族（図形の切り替わりが無い）
- W2964 宣言したトピック（plan: topic=）の署名（拍子・左手の族・署名の図形・合わない役割）と実物が合わない
- W2965 宣言した図形・トピックが目録に無い
- W2961 左手の型の実効数が、校正した下限より少ない（既定では動かない。プロファイルの s6.texture_variety で有効にする）

テクスチャの地図（セクションごとの左手の族と、最もよく合う図形）は lint.stats["S6"]["texture"] に出す。
診断にはしない（情報の所見を増やすと、既存の楽譜の診断の列が変わるため。D-907）。
古典派モード・level=full のときだけ動く（engine 側で判定）。閾値はすべて未校正（W2961 の下限だけ M1 で校正）。
"""
from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional

from ..diagnostics import DiagBag, Diagnostic

try:  # corpus/library are optional add-on packages, not in the core
    from ..corpus import measure as M
    from ..corpus.from_ir import piano_lh_voices, score_bars
except ImportError:  # pragma: no cover - core-only install
    M = None
    piano_lh_voices = score_bars = None

DEFAULT_TEXTURE = {
    "status": "uncalibrated",
    "figure_match_min": 0.6,
    "switch_check": True,
    "switch_forms": ["sonata", "sonatina"],
    "variety": {"enabled": False, "scope": ["sonata", "sonatina"], "min_effective_types": None},
}


def texture_config(profile: dict) -> dict:
    s6 = (profile or {}).get("s6", {}) or {}
    cfg = dict(DEFAULT_TEXTURE)
    for k in ("figure_match_min", "switch_check", "switch_forms"):
        if k in s6:
            cfg[k] = s6[k]
    var = dict(DEFAULT_TEXTURE["variety"])
    var.update(s6.get("texture_variety", {}) or {})
    cfg["variety"] = var
    return cfg


def _dominant(bars: List[dict]):
    fs = [M.family(b) for b in bars if M.onset_type(b)]
    if not fs:
        return None, 0.0
    f, k = Counter(fs).most_common(1)[0]
    return f, round(k / len(fs), 4)


def _voices_for(score, track: Optional[str]):
    if track:
        v = score.voice(track)
        return [v] if v is not None else None
    return piano_lh_voices(score)


def run_texture(ctx) -> List[Diagnostic]:
    if M is None:
        return []  # optional corpus package not installed
    try:
        from ..library import load_figures, load_topics
    except ImportError:
        return []
    sc = ctx.score
    plan = ctx.plan or {}
    cfg = texture_config(ctx.profile)
    figs = load_figures()
    topics_doc = load_topics()
    bag = DiagBag()
    form = (plan.get("form") or {}).get("type", "free")
    psecs = [ps for ps in (plan.get("sections") or []) if ps.get("id")]
    role_of = {ps["id"]: ps.get("role", "free") for ps in psecs}

    # ---- テクスチャの地図（統計）
    lh_all = score_bars(sc)
    tmap = []
    for sec in sc.sections:
        bars = [b for b in lh_all if b["label"] == sec.id]
        fam, share = _dominant(bars)
        best, ratio = M.best_figure(bars, figs)
        tmap.append({"section": sec.id, "role": role_of.get(sec.id), "family": fam, "family_share": share,
                     "best_figure": best, "best_ratio": ratio})
    dist = M.lh_distribution(lh_all) if lh_all else {}
    st = ctx.stats.setdefault("S6", {})
    st["texture"] = {"status": cfg["status"], "map": tmap,
                     "lh": {k: dist.get(k) for k in ("sounding_bars", "onset_types_sounding", "top_share",
                                                     "effective_types")}}

    # ---- W2962・W2965: 宣言した図形
    for ps in psecs:
        sec = sc.section(ps["id"])
        if sec is None:
            continue
        for item in ps.get("figures") or []:
            name = item.get("figure")
            fig = figs.get(name)
            if fig is None:
                bag.add("W2965", f"セクション {sec.id} の figure={name} は図形ライブラリにありません",
                        section=sec.id, bar=1, evidence={"figure": name, "known": sorted(figs)},
                        hint="python -m song16 library --figures で名前を確かめてください")
                continue
            vs = _voices_for(sc, item.get("track"))
            if not vs:
                bag.add("W2965", f"セクション {sec.id} の figure= のトラック {item.get('track')} が見つかりません",
                        section=sec.id, bar=1)
                continue
            rng = tuple(item["bars"]) if item.get("bars") else None
            bars = score_bars(sc, vs, sections=[sec.id], bar_range=rng)
            r = M.match_ratio(bars, fig)
            if r["ratio"] is None or r["ratio"] < cfg["figure_match_min"]:
                fam, _ = _dominant(bars)
                where = f"{rng[0]}–{rng[1]}小節" if rng else "全体"
                got = "音がありません" if r["ratio"] is None else \
                    f"合う小節は {r['matched']}/{r['bars']}（実際の族は {fam}）"
                bag.add("W2962", f"セクション {sec.id}（{where}）の {item.get('track') or '左手'} は図形 {name} と宣言されていますが、"
                                 f"{got}",
                        section=sec.id, bar=rng[0] if rng else 1, track=item.get("track"),
                        evidence={"figure": name, "family_expected": fig.get("family"), "family_found": fam,
                                  "matched": r["matched"], "bars": r["bars"], "ratio": r["ratio"],
                                  "threshold": cfg["figure_match_min"], "status": cfg["status"]},
                        hint=f"図形 {name} の型（{fig['match'].get('onset')}、16分の単位）に合わせるか、宣言を実際の図形に直してください")

    # ---- W2964・W2965: トピック
    tcfg = {}
    try:
        from ..library import _load_json
        doc = _load_json("topics.json")
        tcfg = {"family_min": doc.get("family_min", 0.6), "signature_min": doc.get("signature_min", 0.5)}
    except Exception:  # pragma: no cover - 防御
        tcfg = {"family_min": 0.6, "signature_min": 0.5}
    for ps in psecs:
        tid = ps.get("topic")
        if not tid:
            continue
        sec = sc.section(ps["id"])
        if sec is None:
            continue
        t = topics_doc.get(tid)
        if t is None:
            bag.add("W2965", f"セクション {sec.id} の topic={tid} はトピック目録にありません", section=sec.id, bar=1,
                    evidence={"topic": tid, "known": sorted(topics_doc)},
                    hint="python -m song16 library --topics で名前を確かめてください")
            continue
        reasons = []
        meter = f"{sec.ts[0]}/{sec.ts[1]}"
        if t.get("meters") and meter not in t["meters"]:
            reasons.append(f"拍子 {meter} が {'・'.join(t['meters'])} でない")
        bars = [b for b in lh_all if b["label"] == sec.id]
        snd = [b for b in bars if M.onset_type(b)]
        fam_share = None
        if snd and t.get("lh_families"):
            fam_share = round(sum(1 for b in snd if M.family(b) in t["lh_families"]) / len(snd), 4)
            if fam_share < tcfg["family_min"]:
                reasons.append(f"左手の族が {'・'.join(t['lh_families'])} の小節が {fam_share:.0%}")
        sig = None
        if t.get("signature_figures"):
            sig = max(((n, M.match_ratio(bars, figs[n])["ratio"] or 0.0) for n in t["signature_figures"] if n in figs),
                      key=lambda x: x[1], default=(None, 0.0))
            if sig[1] < tcfg["signature_min"]:
                reasons.append(f"署名の図形（{'・'.join(t['signature_figures'])}）が {sig[1]:.0%} の小節にしかない")
        role = ps.get("role")
        if role and role in (t.get("not_for") or []):
            reasons.append(f"役割 {role} はこのトピックに合わない（目録の not_for）")
        if reasons:
            bag.add("W2964", f"セクション {sec.id} は topic={tid}（{t.get('name')}）と宣言されていますが、" + "、".join(reasons),
                    section=sec.id, bar=1,
                    evidence={"topic": tid, "meter": meter, "family_share": fam_share,
                              "signature": list(sig) if sig else None, "role": role, "reasons": reasons,
                              "status": "uncalibrated"},
                    hint="トピックの署名（python -m song16 library --topic " + tid + "）に合わせるか、宣言を直してください")

    # ---- W2963: P・S・D の図形の切り替わり
    if cfg.get("switch_check", True) and form in (cfg.get("switch_forms") or []) and psecs:
        groups: Dict[str, List[str]] = {"P": [], "S": [], "D": []}
        seen_d = False
        for ps in psecs:
            r = ps.get("role")
            if r == "development":
                seen_d = True
                groups["D"].append(ps["id"])
            elif r == "theme" and not seen_d:
                groups["P"].append(ps["id"])
            elif r == "subordinate" and not seen_d:
                groups["S"].append(ps["id"])
        need = ["P", "S", "D"] if form == "sonata" else ["P", "S"]
        doms = {}
        for g in need:
            bars = [b for b in lh_all if b["label"] in set(groups[g])]
            doms[g] = _dominant(bars)
        if all(doms[g][0] for g in need) and len({doms[g][0] for g in need}) == 1:
            fam = doms[need[0]][0]
            at = groups[need[-1]][0]
            bag.add("W2963", f"形式 {form} の {'・'.join(need)}（{'・'.join(groups[g][0] for g in need)}）の左手が、"
                             f"どれも同じ族 {fam} です。図形の切り替わりが無く、対照するセクションがテクスチャで区別されません",
                    section=at, bar=1,
                    evidence={"family": fam, "groups": {g: groups[g] for g in need},
                              "shares": {g: doms[g][1] for g in need}, "status": cfg["status"]},
                    hint="plan: figure= でセクションごとの図形を決めてください（テクスチャの地図。python -m song16 library --for S）")

    # ---- W2961: 左手の型の実効数（校正した下限。既定では動かない）
    var = cfg["variety"]
    if var.get("enabled") and var.get("min_effective_types") is not None and form in (var.get("scope") or []):
        eff = dist.get("effective_types")
        if eff is not None and dist.get("sounding_bars") and eff < var["min_effective_types"]:
            bag.add("W2961", f"左手の onset 型の実効数が {eff:.2f} で、校正した下限 {var['min_effective_types']} を下回ります"
                             f"（最頻の型が音のある小節の {dist.get('top_share'):.0%}）",
                    section=sc.sections[0].id if sc.sections else None, bar=1,
                    evidence={"effective_types": eff, "min": var["min_effective_types"],
                              "top_share": dist.get("top_share"), "onset_types": dist.get("onset_types_sounding"),
                              "calibration": var.get("source")},
                    hint="セクションごとに左手の図形を切り替えてください（ショパン B.56 は持続・ワルツ型・8分の分散を交替させる）")
    return bag.items
