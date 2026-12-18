"""協奏曲の形式（C1）、第2軸「誰が弾くか」（C2）、カデンツァの枠（C3）。v1.0、02a §1・§5。

S5Form から呼ぶ（form: concerto のときの形の照合と、合奏の楽譜での編成の照合、role=cadenza のある楽譜での枠の検査）。
既存の sonata などの雛形の経路は変えない。

編成の時間割（§1.4 の 1）: 小節ごとに、独奏の群（最初の keyboard のパート）と管弦楽の群（それ以外のパート）が
音を出しているか、主旋律（lint/ensemble.py の合奏の旋律の線）がどちらの群にあるか。書かれた楽譜の小節の順で数える
（反復は展開しない。D-1007）。
"""
from __future__ import annotations

import re
from collections import Counter
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

from ..ir import HarmonyAnn
from ..parts import is_ensemble, solo_part
from ..theory import key_of, parse_key_name, pc

F = Fraction

# 雛形（モーツァルト型、02a §1.2）。記号は「役割@群」。群 O = 管弦楽（orch・tutti）、S = 独奏（solo・solo_acc）、
# D = 掛け合い（dialog）。@ の無い記号は群を問わず、同じ役割の続く群をまとめて受ける。(A|B) は選択、? は省略可。
CONCERTO_TEMPLATE = ("(INT@O|P@O|RIT@O) P@O? TR@O? S@O? C@O? P@S TR S C? RIT@O D RT? R TR? S C? "
                     "RIT@O CAD@S (RIT@O|CO) CO?")
FORCE_CLASS = {"orch": "O", "tutti": "O", "solo": "S", "solo_acc": "S", "dialog": "D"}
DEFAULT_CONCERTO = {"status": "uncalibrated", "share_quiet": 0.25, "forces_tol": 0.25, "cadenza_end": "V7"}


def concerto_config(cfg: dict) -> dict:
    c = dict(DEFAULT_CONCERTO)
    c.update((cfg or {}).get("concerto") or {})
    return c


# ------------------------------------------------------------------ 雛形
def parse_concerto_template(txt: str) -> List[Tuple[List[Tuple[str, Optional[str]]], str]]:
    """[(選択肢 [(役割, 群 or None)], 量化 ''|'?')]"""
    out = []
    for tok in re.findall(r"\([^)]*\)\??|[A-Z]+(?:@[A-Z])?\??", txt):
        q = "?" if tok.endswith("?") else ""
        body = tok.rstrip("?").strip("()")
        alts = []
        for a in body.split("|"):
            role, _, cls = a.partition("@")
            alts.append((role, cls or None))
        out.append((alts, q))
    return out


def match_concerto(groups: List[dict], tpl) -> Tuple[bool, int, List[str]]:
    """groups: [{"abbr", "cls"}]。(一致したか, 最も進んだ群の位置, その位置で期待した記号)。"""
    best = [0, set()]

    def tok_ok(alt, g):
        return alt[0] == g["abbr"] and (alt[1] is None or alt[1] == g["cls"])

    def rec(ti, gi) -> bool:
        if gi > best[0] or (gi == best[0] and ti < len(tpl)):
            if gi > best[0]:
                best[0], best[1] = gi, set()
            if ti < len(tpl):
                best[1] |= {a[0] + (f"@{a[1]}" if a[1] else "") for a in tpl[ti][0]}
        if ti == len(tpl):
            return gi == len(groups)
        alts, q = tpl[ti]
        if q == "?" and rec(ti + 1, gi):
            return True
        for alt in alts:
            if alt[1] is not None:
                if gi < len(groups) and tok_ok(alt, groups[gi]) and rec(ti + 1, gi + 1):
                    return True
            else:
                k = gi
                while k < len(groups) and groups[k]["abbr"] == alt[0]:
                    k += 1
                    if rec(ti + 1, k):
                        return True
        return False

    ok = rec(0, 0)
    return ok, best[0], sorted(best[1])


# ------------------------------------------------------------------ 編成の時間割
class Schedule:
    def __init__(self, form):
        self.f = form
        sc = form.sc
        self.sc = sc
        self.solo = solo_part(sc)
        self.ens = getattr(form.ctx, "s4_ensemble", None)
        if self.ens is None and is_ensemble(sc, form.ctx.pr.mode):
            from .ensemble import Ensemble
            self.ens = Ensemble(form.a4, form.ctx)
        tl = form.tl
        self.rows = []
        for ms in sc.measures:
            so = oc = False
            for p, v in sc.voices():
                if p.percussion:
                    continue
                if any(e.kind == "note" for e in sc.events_in(v, ms.m)):
                    if self.solo is not None and p.id == self.solo.id:
                        so = True
                    else:
                        oc = True
            lead = None
            if self.ens is not None:
                t0 = tl.mstart[ms.m]
                t1 = t0 + ms.len
                cnt = Counter()
                for a, b, vid in self.ens.mel_voice_at:
                    ov = min(b, t1) - max(a, t0)
                    if vid is not None and ov > 0:
                        cnt[vid] += ov
                if cnt:
                    lead = cnt.most_common(1)[0][0]
            lead_grp = None
            if lead is not None:
                lead_grp = "S" if (self.solo is not None and self.ens.part_of.get(lead) == self.solo.id) else "O"
            self.rows.append({"m": ms.m, "section": ms.section, "bar": ms.bar, "solo": so, "orch": oc,
                              "lead": lead, "lead_grp": lead_grp})

    def section_rows(self, sid):
        return [r for r in self.rows if r["section"] == sid]

    def computed_forces(self, sid, q=0.25) -> Optional[str]:
        rs = self.section_rows(sid)
        if not rs:
            return None
        n = len(rs)
        so = sum(r["solo"] for r in rs) / n
        oc = sum(r["orch"] for r in rs) / n
        if so <= q and oc <= q:
            return None
        if so <= q:
            return "orch"
        if oc <= q:
            return "solo"
        grp = Counter(r["lead_grp"] for r in rs if r["lead_grp"])
        if grp.get("S", 0) and grp.get("O", 0) and min(grp["S"], grp["O"]) >= 2:
            return "dialog" if self._alternates(rs) else ("solo_acc" if grp["S"] >= grp["O"] else "tutti")
        return "solo_acc" if grp.get("S", 0) >= grp.get("O", 0) else "tutti"

    @staticmethod
    def _alternates(rs) -> bool:
        seq = [r["lead_grp"] for r in rs if r["lead_grp"]]
        return sum(1 for a, b in zip(seq, seq[1:]) if a != b) >= 3


# ------------------------------------------------------------------ 本体
def concerto_structure(form, groups_plain: List[dict], summary: dict) -> None:
    """form: concerto の形の照合（C1）。groups_plain は S5Form._role_groups() の結果（役割だけでまとめた列）。"""
    cfg = concerto_config(form.cfg)
    sch = Schedule(form)
    form._schedule = sch
    seq = []
    for g in groups_plain:
        for sid in g["secs"]:
            ps = form.secplan.get(sid) or {}
            forces = ps.get("forces") or sch.computed_forces(sid, cfg["share_quiet"])
            cls = FORCE_CLASS.get(forces or "", "O" if g["abbr"] == "RIT" else "S")
            if seq and seq[-1]["abbr"] == g["abbr"] and seq[-1]["cls"] == cls:
                seq[-1]["secs"].append(sid)
                continue
            seq.append({"abbr": g["abbr"], "cls": cls, "secs": [sid], "role": g["role"]})
    syms = [f"{g['abbr']}@{g['cls']}" for g in seq]
    tpl = parse_concerto_template(CONCERTO_TEMPLATE)
    ok, pos, expected = match_concerto(seq, tpl)
    summary["roles_forces"] = syms
    summary["matched"] = ok
    if not ok:
        got = syms[pos] if pos < len(syms) else "（終わり）"
        where_sec = seq[pos]["secs"][0] if pos < len(seq) else (seq[-1]["secs"][-1] if seq else None)
        code = "E2420" if (form.plan.get("form") or {}).get("strict") else "W2420"
        note = ""
        if "P@S" in expected and got != "P@S":
            note = "（独奏の提示部の主題 P@S がありません）"
        form.add(code, f"役割と編成の列 {' '.join(syms) or '（なし）'} が形式 concerto（{CONCERTO_TEMPLATE}）に合いません。"
                       f"{pos + 1}番目は {'/'.join(expected) or '（終わり）'} のはずですが {got} です{note}",
                 section=where_sec, bar=1,
                 evidence={"roles_forces": syms, "template": CONCERTO_TEMPLATE, "position": pos + 1,
                           "expected": expected, "found": got},
                 hint="plan: の role= と forces= を見直してください（記号は 役割@群。O=管弦楽、S=独奏）")
    home = form.home()
    if home is not None:
        _concerto_keys(form, seq, home)


def _parts_of(seq):
    """雛形の段落（RIT1・SX・RIT2・DEV・RX・RIT3・CADZ・RIT4）に群を割り当てる（雛形に合わなくても、取れる範囲で）。"""
    out: Dict[str, List[dict]] = {}
    i = 0
    n = len(seq)
    first_ps = next((k for k, g in enumerate(seq) if g["abbr"] == "P" and g["cls"] == "S"), None)
    if first_ps is not None:
        out["RIT1"] = seq[:first_ps]
        i = first_ps
        j = next((k for k in range(i, n) if seq[k]["abbr"] in ("RIT", "D")), n)
        out["SX"] = seq[i:j]
        i = j
        if i < n and seq[i]["abbr"] == "RIT":
            out["RIT2"] = [seq[i]]
            i += 1
    out["DEV"] = [g for g in seq if g["abbr"] in ("D", "RT")]
    cad = next((k for k, g in enumerate(seq) if g["abbr"] == "CAD"), None)
    if cad is not None:
        out["CADZ"] = [seq[cad]]
        if cad > 0 and seq[cad - 1]["abbr"] == "RIT":
            out["RIT3"] = [seq[cad - 1]]
        out["RIT4"] = seq[cad + 1:]
    r = next((k for k, g in enumerate(seq) if g["abbr"] == "R"), None)
    if r is not None:
        end = next((k for k in range(r, n) if seq[k]["abbr"] in ("RIT", "CAD")), n)
        out["RX"] = seq[r:end]
    return out


def _concerto_keys(form, seq, home):
    from .s5_form import key_rel, rel_ok
    minor = home.mode == "minor"
    parts = _parts_of(seq)
    rules = []  # (選択子, セクション id, which, 許す関係)
    for g in parts.get("RIT1", []):
        for sid in g["secs"]:
            rules.append(("RIT1", sid, "start", ["I"]))
            rules.append(("RIT1", sid, "end", ["I"]))
    sx_s = next((g for g in parts.get("SX", []) if g["abbr"] == "S"), None)
    if sx_s is not None:
        rules.append(("SX.S", sx_s["secs"][0], "start", ["III", "v"] if minor else ["V"]))
    if parts.get("RIT2"):
        rules.append(("RIT2.end", parts["RIT2"][0]["secs"][-1], "end", ["III", "v"] if minor else ["V"]))
    rx_tr = next((g for g in parts.get("RX", []) if g["abbr"] == "TR"), None)
    if rx_tr is not None:
        rules.append(("RX.TR.end", rx_tr["secs"][-1], "end", ["I"]))
    if parts.get("RIT3"):
        rules.append(("RIT3", parts["RIT3"][0]["secs"][0], "start", ["I"]))
    for g in parts.get("RIT4", []):
        rules.append(("RIT4", g["secs"][-1], "end", ["I"]))
    for sel, sid, which, allowed in rules:
        k = form.planned_key(sid, which)
        if k is None:
            continue
        rel = key_rel(home, k)
        if not rel_ok(rel, allowed):
            form.add("W2422", f"形式 concerto では {sel} の調は {', '.join(allowed)} のはずですが、セクション {sid} の"
                              f"計画した調は {k.name()}（{rel}）です", section=sid, bar=1,
                     evidence={"selector": sel, "relation": rel, "allowed": allowed})
    # 展開部が主調を離れる（sonata の require_away と同じ判定）
    for g in parts.get("DEV", [])[:1]:
        rels = []
        for gg in parts.get("DEV", []):
            for sid in gg["secs"]:
                for which in ("start", "end"):
                    k = form.planned_key(sid, which)
                    if k is not None:
                        rels.append(key_rel(home, k))
                for sp in form.a4.spans:
                    if sp.section == sid and sp.ann.rn != "=" and sp.ann.key:
                        rels.append(key_rel(home, key_of(tuple(sp.ann.key))))
        if rels and all(r in ("I", "par") for r in rels):
            form.add("W2422", "形式 concerto では展開部（D）が主調以外の調を通るはずですが、すべて主調か同主調です",
                     section=g["secs"][0], bar=1, evidence={"selector": "D:away", "relations": sorted(set(rels)),
                                                            "allowed": ["!I", "!par"]})
    # 終止（W2423）: SX の S の終わりは PAC、最後の段落は PAC
    want = []
    if sx_s is not None:
        want.append(("SX.S", sx_s, ["PAC"]))
    if parts.get("RIT4"):
        want.append(("RIT4", parts["RIT4"][-1], ["PAC"]))
    if parts.get("RIT3"):
        want.append(("RIT3", parts["RIT3"][0], ["I64"]))
    for sel, g, types in want:
        ct = form._group_cad(g)
        if ct not in types:
            sid = g["secs"][-1]
            form.add("W2423", f"形式 concerto は {sel} の末尾（セクション {sid}）に {'/'.join(types)} を求めますが、プランに"
                              f"{'終止が書かれていません' if ct is None else f' {ct} と書かれています'}",
                     section=sid, bar=form.sc.section(sid).n_bars,
                     hint="plan: の end= か、最後の phrase の cad= に書いてください")


# ====================================================================== C2: 編成の照合
def forces_checks(form) -> None:
    """合奏の楽譜で、forces= を書いたセクションがあるか form: concerto のときに動く。"""
    sc = form.sc
    if not is_ensemble(sc, form.ctx.pr.mode):
        return
    ftype = (form.plan.get("form") or {}).get("type")
    declared = [ps for ps in form.plan.get("sections", []) if ps.get("forces") or ps.get("lead")]
    if ftype != "concerto" and not declared:
        return
    cfg = concerto_config(form.cfg)
    sch = getattr(form, "_schedule", None)
    if sch is None or sch.sc is not sc:  # v1.0.1: 別の楽譜の時間割を使わない
        sch = Schedule(form)
    tol = cfg["forces_tol"]
    # ---- W2440: 宣言した forces= と時間割
    for ps in form.plan.get("sections", []):
        f = ps.get("forces")
        sid = ps.get("id")
        rs = sch.section_rows(sid)
        if not f or not rs:
            continue
        n = len(rs)
        so = [r["bar"] for r in rs if r["solo"]]
        oc = [r["bar"] for r in rs if r["orch"]]
        lead_s = [r["bar"] for r in rs if r["lead_grp"] == "S"]
        lead_o = [r["bar"] for r in rs if r["lead_grp"] == "O"]
        bad = None
        if f == "orch" and len(so) / n > tol:
            bad = f"独奏が {len(so)}/{n} 小節で鳴っています（{_bars(so)}）"
        elif f == "solo" and len(oc) / n > tol:
            bad = f"管弦楽が {len(oc)}/{n} 小節で鳴っています（{_bars(oc)}）"
        elif f == "tutti" and len(lead_s) / n > tol:
            bad = f"独奏が旋律を持つ小節が {len(lead_s)}/{n}（{_bars(lead_s)}）"
        elif f == "solo_acc" and len(lead_o) / n > tol:
            bad = f"管弦楽が旋律を持つ小節が {len(lead_o)}/{n}（{_bars(lead_o)}）"
        elif f in ("tutti", "solo_acc") and (len(so) / n < 1 - tol or len(oc) / n < 1 - tol):
            bad = f"両方の群が鳴っている小節が {sum(1 for r in rs if r['solo'] and r['orch'])}/{n}"
        elif f == "dialog" and not (lead_s and lead_o):
            bad = "主旋律が群をまたいで交代していません"
        if bad:
            form.add("W2440", f"セクション {sid} は forces={f} と宣言されていますが、{bad}", section=sid, bar=1,
                     evidence={"forces": f, "solo_bars": len(so), "orch_bars": len(oc), "lead_solo": len(lead_s),
                               "lead_orch": len(lead_o), "bars": n, "status": cfg["status"]})
        # ---- W2444: 掛け合いの単位
        if f == "dialog" and ps.get("dialog") and ps.get("lead"):
            units = ps["dialog"]
            leads = ps["lead"]
            k = 0
            b = 1
            miss = []
            while b <= n:
                size = units[k % len(units)]
                want = leads[k % len(leads)]
                seg = [r for r in rs if b <= r["bar"] < b + size]
                got = Counter(r["lead"] for r in seg if r["lead"]).most_common(1)
                if not got or got[0][0] != want:
                    miss.append(f"{b}-{b + size - 1}（{want} のはずが {got[0][0] if got else 'なし'}）")
                b += size
                k += 1
            if miss:
                form.add("W2444", f"セクション {sid} の掛け合い（dialog={'+'.join(map(str, units))}、lead={','.join(leads)}）が"
                                  f"宣言どおりに交代していません: {'; '.join(miss)}", section=sid, bar=1,
                         evidence={"units": units, "lead": leads, "missed": miss})
    # ---- I2441・W2442: 独奏の登場
    first_solo = next((r for r in sch.rows if r["solo"]), None)
    first_lead = next((r for r in sch.rows if r["lead_grp"] == "S"), None)
    sx_head = None
    for ps in form.plan.get("sections", []):
        if ps.get("role") == "theme":
            fc = ps.get("forces") or sch.computed_forces(ps["id"], cfg["share_quiet"])
            if FORCE_CLASS.get(fc or "") == "S":
                sx_head = ps["id"]
                break
    if sx_head is not None and first_solo is not None:
        sec = sc.section(sx_head)
        m0 = sec.measure_ms[0]
        if first_solo["m"] < m0:
            form.add("I2441", f"独奏の最初の音は {sc.measure(first_solo['m']).number} 小節目（{first_solo['section']}）で、"
                              f"独奏の提示部の頭（{sx_head}、{sc.measure(m0).number} 小節目）より前です",
                     section=first_solo["section"], bar=first_solo["bar"])
    if first_lead is not None:
        ps = form.secplan.get(first_lead["section"]) or {}
        if ps.get("role") != "theme":
            form.add("W2442", f"独奏が最初に主旋律を持つのは {first_lead['section']}（{ps.get('role', 'free')}、"
                              f"{sc.measure(first_lead['m']).number} 小節目）で、主題（role=theme）ではありません。"
                              f"独奏の登場が主題を持っていません",
                     section=first_lead["section"], bar=first_lead["bar"],
                     evidence={"section": first_lead["section"], "role": ps.get("role"),
                               "m": first_lead["m"], "lead": first_lead["lead"]},
                     hint="独奏の提示部を role=theme の独奏（forces=solo か solo_acc）で始めてください")
    elif first_solo is not None:
        form.add("W2442", "独奏が主旋律を持つ小節が1つもありません", section=first_solo["section"], bar=first_solo["bar"])
    # ---- W2443: 継ぎ目の重なり
    _seams(form, sch)
    # ---- I2445: 掛け合いの量
    rows = sch.rows
    n = len(rows) or 1
    both = sum(1 for r in rows if r["solo"] and r["orch"])
    orch_only = sum(1 for r in rows if r["orch"] and not r["solo"])
    solo_only = sum(1 for r in rows if r["solo"] and not r["orch"])
    seq = [r["lead_grp"] for r in rows if r["lead_grp"]]
    exch = sum(1 for a, b in zip(seq, seq[1:]) if a != b)
    dialog_bars = sum(len(sch.section_rows(ps["id"])) for ps in form.plan.get("sections", [])
                      if ps.get("forces") == "dialog")
    form.add("I2445", f"編成: 両方の群が鳴る小節 {both}/{len(rows)}（{both / n:.0%}）、管弦楽のみ {orch_only}、独奏のみ {solo_only}。"
                      f"群をまたぐ主旋律の交代 {exch} 回、掛け合い（forces=dialog）の小節 {dialog_bars}",
             evidence={"bars": len(rows), "both": both, "both_share": round(both / n, 4), "orch_only": orch_only,
                       "solo_only": solo_only, "exchanges": exch, "dialog_bars": dialog_bars,
                       "status": cfg["status"]})
    form.stats["forces"] = {"rows": [{k: r[k] for k in ("section", "bar", "solo", "orch", "lead")} for r in rows]}


def _bars(bs: List[int]) -> str:
    return ", ".join(map(str, bs[:8])) + (" …" if len(bs) > 8 else "")


def _seams(form, sch: Schedule):
    """W2443: 主旋律の群が変わる小節の境目で、出ていく群の音が1拍以上残り、入ってくる群の最初の音と同じ音域
    （12 半音以内）で重なり、境目の前に休符・終止・フェルマータが無い。"""
    ens = sch.ens
    if ens is None:
        return
    sc, tl = form.sc, form.tl
    rows = sch.rows
    planned_cad_bars = set()
    for ps in form.plan.get("sections", []):
        sec = sc.section(ps.get("id"))
        if sec is None:
            continue
        ec = ps.get("end_cadence")
        if ec and ec.get("type") not in (None, "none"):
            planned_cad_bars.add(sec.measure_ms[-1])
        for ph in ps.get("phrases") or []:
            if ph.get("cad") and ph["cad"].get("type") not in (None, "none"):
                m = sec.m_of_bar(ph["bars"][1])
                if m is not None:
                    planned_cad_bars.add(m)
    for r0, r1 in zip(rows, rows[1:]):
        if not r0["lead_grp"] or not r1["lead_grp"] or r0["lead_grp"] == r1["lead_grp"]:
            continue
        if r0["m"] in planned_cad_bars:
            continue
        T = tl.mstart[r1["m"]]
        beat = sc.measure(r1["m"]).beat_len
        out_part_is_solo = r0["lead_grp"] == "S"
        outgoing, incoming = [], []
        for vid, notes in ens.lines.items():
            is_solo = sch.solo is not None and ens.part_of.get(vid) == sch.solo.id
            for nt in notes:
                if is_solo == out_part_is_solo and nt.start < T and nt.end >= T + beat and \
                        ens.roles.get(vid) in ("melody", "inner"):
                    outgoing.append(nt)
                if is_solo != out_part_is_solo and T <= nt.start < T + beat and ens.roles.get(vid) in ("melody", "inner"):
                    incoming.append(nt)
        if _fermata_before(sc, r0["m"]):
            continue
        hit = [(a, b) for a in outgoing for b in incoming if abs(a.pitch.midi - b.pitch.midi) <= 12]
        if hit:
            a, b = hit[0]
            form.add("W2443", f"{sc.measure(r0['m']).number}/{sc.measure(r1['m']).number} 小節の境目で主旋律が"
                              f"{'独奏' if out_part_is_solo else '管弦楽'}から{'管弦楽' if out_part_is_solo else '独奏'}へ移りますが、"
                              f"出ていく {a.voice} の {a.pitch.name} が1拍以上残り、入ってくる {b.voice} の {b.pitch.name} と"
                              f"同じ音域で重なっています（休符・終止・フェルマータがありません）", T,
                     section=r1["section"],
                     evidence={"out": [a.voice, a.pitch.name], "in": [b.voice, b.pitch.name],
                               "bars": [r0["bar"], r1["bar"]]},
                     hint="出ていく群の最後の音を短くして休符を入れるか、入ってくる群を別の音域で始めてください")


def _fermata_before(sc, m) -> bool:
    for p, v in sc.voices():
        for e in sc.events_in(v, m):
            if e.fermata:
                return True
    return False


# ====================================================================== C3: カデンツァの枠
def cadenza_frame(form) -> None:
    """role=cadenza のセクションごとに、直前（W2450）・中（W2451）・直後（W2452）の枠を検査する。"""
    sc = form.sc
    cfg = concerto_config(form.cfg)
    order = [s.id for s in sc.sections]
    home = form.home()
    for ps in form.plan.get("sections", []):
        if ps.get("role") != "cadenza":
            continue
        sid = ps["id"]
        k = order.index(sid) if sid in order else -1
        sec = sc.section(sid)
        if sec is None:
            continue
        key = form.planned_key(sid, "end") or home
        # ---- W2450: 直前のセクションが I64 とフェルマータで止まる
        if k > 0:
            prev = sc.section(order[k - 1])
            last_m = prev.measure_ms[-1]
            sp = _last_span(form, prev)
            i64 = sp is not None and sp.ann.rn in ("I64", "i64", "Cad64")
            ferm = _fermata_before(sc, last_m) or _tempo_fermata(sc, last_m)
            pps = form.secplan.get(prev.id) or {}
            decl = (pps.get("end_cadence") or {}).get("type")
            if not (i64 and ferm):
                why = []
                if not i64:
                    why.append(f"最後の和声が {sp.ann.rn if sp else '（なし）'} で I64 ではない")
                if not ferm:
                    why.append("最後の小節にフェルマータが無い")
                form.add("W2450", f"カデンツァ {sid} の直前のセクション {prev.id} が I64 とフェルマータで止まっていません"
                                  f"（{'、'.join(why)}。plan の end={decl or 'なし'}）", section=prev.id, bar=prev.n_bars,
                         evidence={"section": prev.id, "last_rn": sp.ann.rn if sp else None, "fermata": ferm,
                                   "declared_end": decl},
                         hint="直前のセクションを plan: end=I64 にし、最後の和声を I64（Cad64）、最後の小節にフェルマータを書いてください")
        elif k == 0:
            form.add("W2450", f"カデンツァ {sid} の前にセクションがありません", section=sid, bar=1)
        # ---- W2451: 終わりが V7 の上の 2̂ のトリル。管弦楽は区間の中で入らない
        why = []
        sp = _last_span(form, sec)
        want_v7 = cfg.get("cadenza_end", "V7") == "V7"
        if want_v7:
            ok_v7 = sp is not None and sp.ok and sp.chord.numeral == 5 and sp.chord.upper and sp.chord.seventh
            if not ok_v7:
                why.append(f"最後の和声が {sp.ann.rn if sp else '（なし）'} で V7 ではない")
        tr = _trills(form, sec)
        sup = (key.tpc + 2) % 12 if key else None
        good = [x for x in tr if sp is not None and sp.start <= x[0] < sp.end and x[1] % 12 == sup]
        if not good:
            if tr:
                deg = {0: "1̂", 2: "2̂", 4: "3̂", 3: "3̂", 5: "4̂", 7: "5̂", 9: "6̂", 8: "6̂", 11: "7̂", 10: "7̂"}
                desc = ", ".join(f"{_pn(x[1])}（{deg.get((x[1] - key.tpc) % 12, '?') if key else '?'}）" for x in tr[:3])
                why.append(f"トリルが 2̂ の上にない（{desc}）")
            else:
                why.append("最後の和声の上にトリルが無い")
        orch_in = _orch_bars(form, sec)
        if orch_in:
            why.append(f"管弦楽がカデンツァの中（{', '.join(map(str, orch_in))} 小節目）で入っている")
        if why:
            form.add("W2451", f"カデンツァ {sid} の終わりが枠（V7 の上の 2̂ のトリル → 次のセクションの頭で総奏が I）の外です: "
                              + "、".join(why), section=sid, bar=sec.n_bars,
                     evidence={"reasons": why, "last_rn": sp.ann.rn if sp else None,
                               "trills": [_pn(x[1]) for x in tr], "orch_bars": orch_in, "status": cfg["status"]},
                     hint="最後の小節を V7 にして独奏が 2̂ でトリルを弾き、管弦楽は次のセクションの頭で I から入ってください")
        # ---- W2452: 直後のセクションの頭が I
        if 0 <= k < len(order) - 1:
            nxt = sc.section(order[k + 1])
            t0 = form.tl.mstart[nxt.measure_ms[0]]
            sp2 = form.a4.hx.at(t0)
            ok = sp2 is not None and sp2.ok and sp2.chord.numeral == 1 and sp2.chord.inversion == 0 \
                and (sp2.chord.local_key.tpc, sp2.chord.local_key.mode) == (sp2.chord.key.tpc, sp2.chord.key.mode)
            if not ok:
                form.add("W2452", f"カデンツァ {sid} の直後のセクション {nxt.id} の頭が I ではありません"
                                  f"（{sp2.ann.rn if sp2 else '和声なし'}）", section=nxt.id, bar=1,
                         hint="カデンツァの後は、総奏が I（基本形）で入ってください")
        elif k == len(order) - 1:
            form.add("W2452", f"カデンツァ {sid} の後にセクションがありません（総奏の I が入りません）", section=sid,
                     bar=sec.n_bars)


def _last_span(form, sec):
    t0, t1 = form.sec_t(sec)
    sps = [sp for sp in form.a4.spans if t0 <= sp.start < t1]
    return sps[-1] if sps else None


def _tempo_fermata(sc, m) -> bool:
    for mk in sc.marks:
        if getattr(mk, "type", None) == "fermata" and getattr(mk, "pos", None) and mk.pos[0] == m:
            return True
    return False


def _trills(form, sec) -> List[Tuple[Fraction, int]]:
    sc = form.sc
    solo = solo_part(sc)
    parts = [solo] if solo is not None else [p for p in sc.parts if not p.percussion]
    out = []
    for p in parts:
        for v in p.voices:
            for m in sec.measure_ms:
                for e in sc.events_in(v, m):
                    if e.kind == "note" and e.heads and any(o.kind == "trill" for o in e.orns):
                        out.append((form.tl.abs((m, e.off)), max(h.pitch.midi for h in e.heads)))
    return sorted(out)


def _orch_bars(form, sec) -> List[int]:
    sc = form.sc
    solo = solo_part(sc)
    if solo is None or not is_ensemble(sc, form.ctx.pr.mode):
        return []
    out = []
    for m in sec.measure_ms:
        for p, v in sc.voices():
            if p.percussion or p.id == solo.id:
                continue
            if any(e.kind == "note" for e in sc.events_in(v, m)):
                out.append(sc.measure(m).bar)
                break
    return out


def _pn(midi: int) -> str:
    names = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
    return f"{names[midi % 12]}{midi // 12 - 1}"
