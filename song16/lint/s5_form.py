"""S5: 形式・終止・フレーズ・動機・派生と類似度・編曲の計画（第III部 §29、v0.5）。

入力はコンパイルした PlanIR v0.2（ファイル内のプラン。§31）か、外部の PlanIR v0.1（第II部 §12）。
プランが無い楽譜では何もしない（engine が skipped_rules に no_plan と書く）。

段の中の順番（§32.1）: S5a 構造 → S5b 終止 → S5c フレーズ → S5d 動機 → S5e 派生と類似度 → S5f 編曲。
default モード（ポップス）の level=basic では S5b と S5f だけを動かす（§29.1）。

重大度（§29.1）:
  E … プランの中の矛盾、プランと IR の機械的に決まる構造の食い違い（小節数・調・終止・派生の整合・型の並び）
  W … 音楽の中身についての主張が音符で裏づけられない（動機・変形・被覆率・類似度・呼吸・編曲イベント）
  I … 推定・統計・提案（推定した出現・関係、暗黙の終止、要約）
"""
from __future__ import annotations

import math
import re
from collections import Counter
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

from ..diagnostics import DiagBag, Diagnostic
from ..ir import CadenceAnn, HarmonyAnn, Pitch
from ..motifsig import SigError, Signature, parse_signature
from ..theory import Key, degree, key_of, parse_key_name, pc
from .engine import LintContext, StageInterface, register_stage
from .motif_match import (MatchCtx, MatchResult, MotifDef, canonical, declared_lengths, frag_candidates, match,
                          match_seq, motif_from_notes, motif_from_plan, sig_rank)
from .views4 import Timeline, sounding_at, voice_lines

F = Fraction

ROLE_ABBR = {"intro": "INT", "theme": "P", "transition": "TR", "subordinate": "S", "closing": "C",
             "contrast": "B", "trio": "T", "development": "D", "retransition": "RT", "return": "R",
             "coda": "CO", "variation": "V", "free": "F", "ritornello": "RIT", "cadenza": "CAD"}
NON_I = ["II", "III", "IV", "V", "VI", "VII", "ii", "iii", "iv", "v", "vi", "vii", "par", "bII", "bIII", "bVI",
         "bVII", "i"]

# 形式の型の雛形（§25.2）。プロファイルの s5.form_templates が同じ型を書いていれば、そちらを使う
# v0.8:
#   keys_minor（A1）… 主調が短調のときだけ keys に上書きする選択子。選択子の単位で上書きする（D-801）
#   "TR#2.end"（A3）… 再現部の推移（2つ目の TR）の終わりの調。既存の ".end" 選択子を使う（D-803）
#   require_away（A2）… その役割のセクション群が、主調（と同主調）以外の調を1つ以上通ること（D-802）
DEFAULT_TEMPLATES = {
    "period": {"roles": "P", "keys": {}, "cadences": {"P": ["PAC"]}},
    "binary": {"roles": "P B", "keys": {"P.end": ["I", "V", "III"], "B.end": ["I"]}, "cadences": {"B": ["PAC"]}},
    "rounded_binary": {"roles": "P B R", "keys": {"B.start": ["I", "V", "III", "vi", "IV", "ii", "iii", "VI",
                                                               "iv", "v", "par"]},
                       "cadences": {"P": ["PAC", "HC"], "R": ["PAC"]}},
    "ternary": {"roles": "P B R CO?", "keys": {"B": ["!I"]}, "cadences": {"P": ["PAC"], "R": ["PAC"]}},
    "minuet_trio": {"roles": "P B R? T B? R? P B R?", "keys": {"T": ["IV", "V", "par", "vi", "III", "iv", "v", "VI"]},
                    "cadences": {"R": ["PAC"]}},
    "rondo": {"roles": "P (B P)+ CO?", "keys": {"B": ["!I"]}, "cadences": {"LAST:P|CO": ["PAC"]}},
    "sonatina": {"roles": "INT? P TR? S C? (RT)? P TR? S C? CO?", "keys": {"S#1": ["V", "III"], "S#2": ["I"]},
                 "keys_minor": {"S#1": ["III", "v"]},
                 "cadences": {"S#1": ["PAC"], "S#2": ["PAC"]}},
    "sonata": {"roles": "INT? P TR S C? D RT? R TR? S C? CO?",
               "keys": {"S#1": ["V", "III"], "S#2": ["I"],
                        "TR#2.end": ["I"]},
               "keys_minor": {"S#1": ["III", "v"]},
               "require_away": ["D"],
               "cadences": {"S#1": ["PAC"], "LAST:D|RT": ["HC"], "S#2": ["PAC"]}},
    "variations": {"roles": "P V+ CO?", "keys": {"V": ["I", "par"]}, "cadences": {"V": ["PAC"]}},
}
# A4（v0.8）: 終わりの響きの検査の既定。プロファイルの s5.ending で上書きできる（未校正）
DEFAULT_ENDING = {"enabled": True, "status": "uncalibrated"}
DEFAULT_S5 = {
    "status": "uncalibrated",
    "theta": {"low": 0.35, "rep": 0.70, "var": 0.45, "con": 0.55, "rho": 0.30},
    "patch_max": {"return": 0.5, "subordinate": 0.6, "default": 0.75},
    "coverage_band": {"theme": [0.4, 1.0], "transition": [0.2, 1.0], "development": [0.5, 1.0], "default": [0.0, 1.0]},
    "inference_ops": ["rep", "real", "tonal", "inv", "aug", "dim", "frag", "seq"],
    "rhythm_tol": 0, "kime_tol": 0, "restate_free_tail_bars": 2,
    "w2407_weight_in": {"ant": 2, "pres": 2, "trans": 2},
    "w2604_ratio": 0.5, "literal_run": 3, "variety_min": 2,
    "form_templates": {},
}


# ------------------------------------------------------------------ PlanIR の正規化（v0.1 → v0.2 の形）
def normalize_plan(plan: dict, score) -> dict:
    if plan.get("plan_version", "0.1") == "0.2" and "form" in plan:
        return plan
    secs = []
    rel_by: Dict[str, list] = {}
    for r in plan.get("relations", []) or []:
        rel_by.setdefault(r.get("a"), []).append({"kind": r.get("kind"), "target": r.get("b"), "bars": r.get("bars")})
    tmap = {"antecedent": "ant", "consequent": "cons", "presentation": "pres", "continuation": "cont"}
    for ps in plan.get("sections", []) or []:
        k = ps.get("key")
        phr = []
        for ph in ps.get("phrases", []) or []:
            cad = ph.get("cad")
            phr.append({"bars": ph.get("bars"), "type": tmap.get(ph.get("type"), ph.get("type") or "free"),
                        "cad": {"type": cad.get("type"), "key": cad.get("key"), "beat": None} if cad else None,
                        "breath": "yes" if cad else "no", "from": None, "op": None, "origin": "declared"})
        d = ps.get("derived")
        secs.append({"id": ps.get("id"), "has_plan": True, "role": ps.get("role") or "free",
                     "key": {"start": k, "end": k}, "key_explicit": bool(k), "allowed_keys": ps.get("allowed_keys") or [],
                     "end_cadence": None, "len": ps.get("bars"), "relations": rel_by.get(ps.get("id"), []),
                     "motifs": [], "cover": ps.get("motif_min_coverage"),
                     "arrangement": {"fill": None, "kime": [], "drop": [], "texture": None, "arr": None},
                     "has_arrangement_plan": False,
                     "derived": dict(d, op=d.get("op", "copy")) if d else None, "phrases": phr, "ideas": []})
    return {"plan_version": "0.1", "source": "external",
            "form": {"type": "free", "home": plan.get("home_key"), "strict": False, "length": None, "arr": "loose"},
            "sections": secs, "motifs": [], "occurrences": [], "final_cadence": plan.get("final_cadence"),
            "v01_motifs_ignored": bool(plan.get("motifs"))}


def key_rel(home: Key, k: Key) -> str:
    """主調から見た調の関係（ローマ数字。主調そのものは I、同主調は par）。"""
    if (k.tpc, k.mode) == (home.tpc, home.mode):
        return "I"
    if k.tpc == home.tpc:
        return "par"
    d = (k.tl - home.tl) % 7 + 1
    expected = (home.tpc + home.pattern[d - 1]) % 12
    alt = ((k.tpc - expected + 6) % 12) - 6
    num = ["I", "II", "III", "IV", "V", "VI", "VII"][d - 1]
    if k.mode == "minor":
        num = num.lower()
    return ("b" * -alt if alt < 0 else "#" * alt) + num


def rel_ok(rel: str, allowed: List[str]) -> bool:
    neg = [x[1:] for x in allowed if x.startswith("!")]
    pos = [x for x in allowed if not x.startswith("!")]
    if neg and rel in neg:
        return False
    return rel in pos if pos else True


# ------------------------------------------------------------------ 形式の雛形の展開
def _parse_template(txt: str):
    toks = re.findall(r"\(|\)[?+]?|[A-Z]+[?+]?", txt)
    pos = 0

    def seq():
        nonlocal pos
        items = []
        while pos < len(toks) and not toks[pos].startswith(")"):
            t = toks[pos]
            pos += 1
            if t == "(":
                inner = seq()
                close = toks[pos]
                pos += 1
                items.append(("grp", inner, close[1:] if len(close) > 1 else ""))
            else:
                q = t[-1] if t[-1] in "?+" else ""
                items.append(("role", t.rstrip("?+"), q))
        return items

    return seq()


def expand_template(txt: str, max_len: int) -> List[Tuple[str, ...]]:
    items = _parse_template(txt)
    out = set()

    def expand(seq_items, prefix: tuple):
        if not seq_items:
            yield prefix
            return
        head, rest = seq_items[0], seq_items[1:]
        if head[0] == "role":
            opts = [(head[1],)]
        else:
            opts = list(dict.fromkeys(expand(head[1], ())))
        q = head[2]
        reps = [0, 1] if q == "?" else ([n for n in range(1, max_len + 1)] if q == "+" else [1])
        for n in reps:
            for combo in _combos(opts, n):
                np_ = prefix + combo
                if len(np_) > max_len:
                    continue
                yield from expand(rest, np_)

    for s in expand(items, ()):
        out.add(s)
    return sorted(out, key=lambda x: (len(x), x))


def _combos(opts, n):
    if n == 0:
        yield ()
        return
    for o in opts:
        for rest in _combos(opts, n - 1):
            yield o + rest


# ------------------------------------------------------------------ 本体
class S5Form(StageInterface):
    stage = "S5"
    implemented = True
    codes = ("E2401", "E2402", "E2403", "E2404", "W2404b", "E2405", "E2406", "W2407", "I2408", "W2410", "W2411",
             "W2412", "W2413", "W2414", "E2420", "W2420", "E2421", "W2422", "W2423", "W2424", "I2425", "I2430", "W2431",
             "W2432", "I2433", "E2601", "W2602", "W2603", "W2604", "I2605", "W2606", "W2610", "I2611", "W2612",
             "W2701", "E2702", "W2702b", "W2703", "W2704", "I2705", "W2711", "W2712", "I2713", "W2714", "I2715",
             "W2716", "W2810", "I2811", "W2811", "W2812", "W2813", "I2814", "W2815")
    needs = ()

    # ------------------------------------------------------------ 入口
    def run(self, ctx: LintContext) -> List[Diagnostic]:
        if ctx is None or ctx.plan is None:
            return []
        self.ctx = ctx
        self.sc = ctx.score
        self.plan = normalize_plan(ctx.plan, self.sc)
        self.cfg = dict(DEFAULT_S5)
        self.cfg.update(ctx.profile.get("s5", {}))
        self.bag = DiagBag()
        self.stats: Dict[str, object] = {"plan_version": self.plan.get("plan_version"),
                                         "plan_source": self.plan.get("source")}
        self.a4 = getattr(ctx, "s4_analysis", None)
        if self.a4 is None:
            from .s4_harmony import Analysis
            self.a4 = Analysis(ctx)
        self.tl: Timeline = self.a4.tl
        self.blocked = set(getattr(ctx, "s4_blocked", set()) or set())
        self.secplan: Dict[str, dict] = {ps["id"]: ps for ps in self.plan.get("sections", []) if ps.get("id")}
        self.has_harm = bool(self.a4.spans)
        self.cads: List[dict] = []  # 照合した終止（計画・注釈・暗黙）
        self._feat = None
        self._mctx_cache = None
        self._refs: Dict[str, list] = {}
        # v1.0.1: 協奏曲の時間割（s5_concerto.Schedule）。S5Form は使い回されるので、実行ごとに必ず消す
        self._schedule = None
        full = ctx.level == "full"
        if self.plan.get("v01_motifs_ignored"):
            ctx.extra_skipped.append({"rule": "S5d", "reason": "plan_v0.1_motifs_not_supported"})
        if full:
            self.structure()
        self.cadences(full)
        if full:
            # v0.8 A4: 終わりの響き。失敗しても他の規則を巻き込まない（依頼: 項目ごとに独立）
            try:
                self.ending()
            except Exception as exc:  # pragma: no cover - 防御
                self.ctx.extra_skipped.append({"rule": "W2414", "reason": f"internal_error: {exc!r}"})
            # v1.0 C2・C3: 編成の照合（合奏の楽譜で forces= か form: concerto があるとき）と、カデンツァの枠
            # （role=cadenza があるとき）。どちらも失敗しても他を巻き込まない
            try:
                from .s5_concerto import forces_checks
                forces_checks(self)
            except Exception as exc:  # pragma: no cover - 防御
                self.ctx.extra_skipped.append({"rule": "forces", "reason": f"internal_error: {exc!r}"})
            try:
                from .s5_concerto import cadenza_frame
                cadenza_frame(self)
            except Exception as exc:  # pragma: no cover - 防御
                self.ctx.extra_skipped.append({"rule": "cadenza", "reason": f"internal_error: {exc!r}"})
            self.phrases()
            self.motifs()
            self.similarity()
        else:
            ctx.extra_skipped.append({"stage": "S5", "rules": ["S5a", "S5c", "S5d", "S5e"], "reason": "level:basic"})
        self.arrangement()
        ctx.extra_skipped.append({"rule": "I2607", "reason": "needs_calibration"})
        ctx.stats["S5"] = self.stats
        return self.bag.items

    # ------------------------------------------------------------ 位置・所見
    def sec_t(self, sec) -> Tuple[Fraction, Fraction]:
        t0 = self.tl.mstart[sec.measure_ms[0]]
        last = self.sc.measure(sec.measure_ms[-1])
        return t0, self.tl.mstart[last.m] + last.len

    def bar_t(self, sec, bar) -> Optional[Tuple[Fraction, Fraction]]:
        m = sec.m_of_bar(bar)
        if m is None:
            return None
        return self.tl.mstart[m], self.tl.mstart[m] + self.sc.measure(m).len

    def add(self, code, msg, t=None, *, section=None, bar=None, hint=None, evidence=None, track=None,
            line=None, col=None, wmul=1.0):
        if t is not None:
            w = self.a4.where(min(t, self.tl.total - F(1, 1000)) if self.tl.total else t)
        else:
            w = {"section": section, "bar": bar}
            if section is not None and bar is not None:
                s = self.sc.section(section)
                m = s.m_of_bar(bar) if s else None
                if m is not None:
                    w.update({"m": m, "number": self.sc.measure(m).number})
        if section is not None:
            w["section"] = section
        d = self.bag.add(code, msg, line=line, col=col, track=track, hint=hint, evidence=evidence, **w)
        d.meta.update({"t": t or 0, "wmul": wmul})
        return d

    def planned_key(self, sid, which="start") -> Optional[Key]:
        ps = self.secplan.get(sid)
        if ps and ps.get("key") and ps["key"].get(which):
            return parse_key_name(ps["key"][which])
        s = self.sc.section(sid)
        return Key(*s.key_name) if s else None

    def home(self) -> Optional[Key]:
        h = (self.plan.get("form") or {}).get("home")
        if h:
            return parse_key_name(h)
        if self.sc.sections:
            return self.planned_key(self.sc.sections[0].id)
        return None

    # ============================================================ S5a 構造・形式の型
    def structure(self):
        sc = self.sc
        for ps in self.plan.get("sections", []):
            sec = sc.section(ps.get("id"))
            if sec is None or not ps.get("has_plan", True):
                continue
            if ps.get("len") is not None and ps["len"] != sec.n_bars:
                self.add("E2401", f"セクション {sec.id} の小節数は {sec.n_bars} ですが、プランは len={ps['len']} です",
                         section=sec.id, bar=1, hint="見出しの bars= か plan: の len= のどちらかに合わせてください")
            if ps.get("key_explicit"):
                self._e2402(sec, ps)
        form = self.plan.get("form") or {}
        ftype = form.get("type", "free")
        groups = self._role_groups()
        roles = [g["abbr"] for g in groups]
        summary = {"type": ftype, "roles": roles,
                   "keys": {ps["id"]: ps.get("key") for ps in self.plan.get("sections", [])}}
        home = self.home()
        if ftype == "concerto":
            # v1.0 C1: 協奏曲の雛形（役割と編成の組の列）。sonata などの経路は通らない
            try:
                from .s5_concerto import concerto_structure
                concerto_structure(self, groups, summary)
            except Exception as exc:  # pragma: no cover - 防御
                self.ctx.extra_skipped.append({"rule": "concerto", "reason": f"internal_error: {exc!r}"})
        if ftype != "free" and ftype in self._templates():
            tpl = self._templates()[ftype]
            cands = expand_template(tpl["roles"], len(roles) + 3)
            ok = tuple(roles) in set(cands)
            summary["matched"] = ok
            if not ok:
                i = max(_common_prefix(c, roles) for c in cands)
                nxt = sorted({c[i] if i < len(c) else "（終わり）" for c in cands if _common_prefix(c, roles) == i})
                exp = "/".join(nxt)
                got = roles[i] if i < len(roles) else "（終わり）"
                where_sec = groups[i]["secs"][0] if i < len(groups) else (groups[-1]["secs"][-1] if groups else None)
                code = "E2420" if form.get("strict") else "W2420"
                self.add(code, f"役割の列 {' '.join(roles) or '（なし）'} が形式 {ftype}（{tpl['roles']}）に合いません。"
                               f"{i + 1}番目は {exp} のはずですが {got} です",
                         section=where_sec, bar=1, evidence={"roles": roles, "template": tpl["roles"],
                                                             "position": i + 1, "expected": nxt, "found": got},
                         hint="plan: の role= を見直すか、form: の型を直してください")
            if home is not None:
                self._keys_and_cadences(ftype, tpl, groups, home)
                # v0.8 A2: 展開部が主調を離れること。失敗しても他の照合を巻き込まない
                try:
                    self._away_from_home(ftype, tpl, groups, home)
                except Exception as exc:  # pragma: no cover - 防御
                    self.ctx.extra_skipped.append({"rule": "W2422.away",
                                                   "reason": f"internal_error: {exc!r}"})
        if ftype != "free" and home is not None and groups:
            first_p = next((g for g in groups if g["abbr"] == "P"), groups[0])
            k0 = self.planned_key(first_p["secs"][0], "start")
            last_sec = groups[-1]["secs"][-1]
            k1 = self.planned_key(last_sec, "end")
            if k0 is not None and (k0.tpc, k0.mode) != (home.tpc, home.mode):
                self.add("E2421", f"form: home={home.name()} ですが、最初の主題 {first_p['secs'][0]} の計画した調は {k0.name()} です",
                         section=first_p["secs"][0], bar=1)
            if k1 is not None and (k1.tpc, k1.mode) != (home.tpc, home.mode):
                self.add("E2421", f"最後のセクション {last_sec} の計画した終わりの調 {k1.name()} が主調 {home.name()} ではありません",
                         section=last_sec, bar=1)
        if form.get("length") or form.get("length_bars"):
            # v1.0 C4: 秒（s）と小節数（bars）。小節数は演奏順（反復を展開した後）の小節の数（D-1012）。
            # 文面には常に秒と小節数の両方を書く（02a §6）
            self.ctx.ensure_views()
            dur = float(self.ctx.tmap.duration_sec) if self.ctx.tmap else None
            nbars = len(self.ctx.unf.instances) if self.ctx.unf else None
            summary["duration_sec_est"] = round(dur, 2) if dur is not None else None
            unit = form.get("length_unit")
            first = sc.sections[0].id if sc.sections else None
            est = f"{dur:.1f} 秒・{nbars} 小節" if dur is not None else f"{nbars} 小節"
            if form.get("length"):
                a, b = form["length"]
                if not unit and self.cfg.get("length_unitless_notice"):
                    self.add("I2426", f"form: length={a}-{b} に単位がありません（秒として読みました: 見積もり {est}）",
                             section=first, bar=1, evidence={"seconds": dur, "bars": nbars})
                if dur is not None and not a <= dur <= b:
                    self.add("W2424", f"演奏時間の見積もり {dur:.1f} 秒（{nbars} 小節）が form: length={a}-{b}"
                                      f"{'s' if unit else ''}（秒）の外です",
                             section=first, bar=1,
                             evidence={"unit": "s", "range": [a, b], "seconds": round(dur, 2), "bars": nbars})
            if form.get("length_bars"):
                summary["bars_est"] = nbars
                a, b = form["length_bars"]
                if nbars is not None and not a <= nbars <= b:
                    self.add("W2424", f"演奏順の小節数 {nbars} 小節（見積もり {est}）が form: length={a}-{b}bars"
                                      f"（小節数）の外です", section=first, bar=1,
                             evidence={"unit": "bars", "range": [a, b], "seconds": round(dur, 2) if dur else None,
                                       "bars": nbars})
        self.stats["form"] = summary
        self.add("I2425", f"形式 {ftype}: 役割の列 {' '.join(roles) or '（なし）'}"
                          + ("" if ftype == "free" else ("（型に一致）" if summary.get("matched") else "（型に不一致）")),
                 section=None, evidence=summary)

    def _templates(self) -> dict:
        t = dict(DEFAULT_TEMPLATES)
        for k, v in (self.cfg.get("form_templates") or {}).items():
            t[k] = dict(DEFAULT_TEMPLATES.get(k, {}), **v)
            # v0.8 A1（D-801）: プロファイルが keys を書き、keys_minor を書いていない型では、
            # 既定の keys_minor を使わない（プロファイルの keys をそのまま長調・短調の両方に使う）。
            # 既定の keys_minor が、プロファイルが明示した keys を黙って上書きしないようにするため
            if "keys" in v and "keys_minor" not in v:
                t[k]["keys_minor"] = {}
        return t

    def _e2402(self, sec, ps):
        k_start, k_end = parse_key_name(ps["key"]["start"]), parse_key_name(ps["key"]["end"])
        spans = [sp for sp in self.a4.spans if sp.section == sec.id and sp.ann.rn not in ("=",)]
        if spans:
            a0, a1 = key_of(tuple(spans[0].ann.key)), key_of(tuple(spans[-1].ann.key))
            src = "和声記号"
        else:
            a0 = a1 = Key(*sec.key_name)
            src = "見出しの key="
        if (a0.tpc, a0.mode) != (k_start.tpc, k_start.mode):
            self.add("E2402", f"セクション {sec.id} の計画した始まりの調は {k_start.name()} ですが、{src}の調は {a0.name()} です",
                     section=sec.id, bar=1, hint="plan: の key= か、harm: の調名を直してください")
        if (a1.tpc, a1.mode) != (k_end.tpc, k_end.mode) and (spans or k_start != k_end):
            self.add("E2402", f"セクション {sec.id} の計画した終わりの調は {k_end.name()} ですが、{src}の調は {a1.name()} です",
                     section=sec.id, bar=sec.n_bars, hint="plan: の key=（C>G の形）か、harm: の調名を直してください")

    def _role_groups(self) -> List[dict]:
        """演奏順のセクションの列（反復記号の2回目以降を除き、D.C.・D.S. の戻りは残す）を役割でまとめる。"""
        self.ctx.ensure_views()
        seq = []
        for inst in self.ctx.unf.instances:
            if inst.rep_pass != 1:
                continue
            sid = self.sc.measure(inst.m).section
            if not seq or seq[-1] != sid:
                seq.append(sid)
        groups: List[dict] = []
        for sid in seq:
            ps = self.secplan.get(sid)
            role = ps.get("role", "free") if ps else "free"
            abbr = ROLE_ABBR.get(role)
            if abbr is None or abbr == "F":
                continue  # free とポップスの役割は型の照合に使わない（README D-93）
            if groups and groups[-1]["abbr"] == abbr:
                if groups[-1]["secs"][-1] != sid:
                    groups[-1]["secs"].append(sid)
                continue
            groups.append({"role": role, "abbr": abbr, "secs": [sid]})
        return groups

    def _group_sel(self, groups, sel: str) -> List[dict]:
        if sel.startswith("LAST:"):
            names = sel[5:].split("|")
            hits = [g for g in groups if g["abbr"] in names]
            return hits[-1:]
        m = re.fullmatch(r"([A-Z]+)(?:#(\d+))?", sel)
        if not m:
            return []
        hits = [g for g in groups if g["abbr"] == m.group(1)]
        if m.group(2):
            n = int(m.group(2))
            return hits[n - 1:n]
        return hits

    def _group_cad(self, g) -> Optional[str]:
        ps = self.secplan.get(g["secs"][-1]) or {}
        ec = ps.get("end_cadence")
        if ec and ec.get("type") not in (None, "none"):
            return ec["type"]
        phr = ps.get("phrases") or []
        if phr and phr[-1].get("cad"):
            return phr[-1]["cad"]["type"]
        return None

    def _keys_and_cadences(self, ftype, tpl, groups, home: Key):
        keys = dict(tpl.get("keys") or {})
        if home.mode == "minor":
            # v0.8 A1: 短調の主調では keys_minor の選択子で上書きする（選択子の単位。D-801）
            keys.update(tpl.get("keys_minor") or {})
        for sel, allowed in keys.items():
            base, _, which = sel.partition(".")
            for g in self._group_sel(groups, base):
                sid = g["secs"][0] if which != "end" else g["secs"][-1]
                k = self.planned_key(sid, "end" if which == "end" else "start")
                if k is None:
                    continue
                rel = key_rel(home, k)
                if not rel_ok(rel, allowed):
                    self.add("W2422", f"形式 {ftype} では {sel} の調は {', '.join(allowed)} のはずですが、"
                                      f"セクション {sid} の計画した調は {k.name()}（{rel}）です",
                             section=sid, bar=1, evidence={"selector": sel, "relation": rel, "allowed": allowed})
        for sel, types in (tpl.get("cadences") or {}).items():
            for g in self._group_sel(groups, sel):
                ct = self._group_cad(g)
                if ct not in types:
                    sid = g["secs"][-1]
                    self.add("W2423", f"形式 {ftype} は {sel} の末尾（セクション {sid}）に {'/'.join(types)} を求めますが、"
                                      f"プランに{'終止が書かれていません' if ct is None else f' {ct} と書かれています'}",
                             section=sid, bar=self.sc.section(sid).n_bars,
                             hint="plan: の end= か、最後の phrase の cad= に書いてください")

    # ------------------------------------------------------------ v0.8 A2: 展開部が主調を離れること
    def _away_from_home(self, ftype, tpl, groups, home: Key):
        """雛形の require_away に挙げた役割のセクション群が、主調（同主調 par を含む）以外の調を1つも通らなければ
        W2422 を出す（D-802）。調は (1) プランの key= の始まりと終わり、(2) harm: の各区間の調、から集める。
        allow= の許可の列は「通った調」ではないので数えない。"""
        for sel in tpl.get("require_away") or []:
            for g in self._group_sel(groups, sel):
                rels: List[str] = []
                for sid in g["secs"]:
                    for which in ("start", "end"):
                        k = self.planned_key(sid, which)
                        if k is not None:
                            rels.append(key_rel(home, k))
                    for sp in self.a4.spans:
                        if sp.section != sid or sp.ann.rn in ("=",) or not sp.ann.key:
                            continue
                        rels.append(key_rel(home, key_of(tuple(sp.ann.key))))
                if not rels or any(r not in ("I", "par") for r in rels):
                    continue
                sid = g["secs"][0]
                names = "・".join(g["secs"])
                self.add("W2422", f"形式 {ftype} では {sel}（展開部）が主調以外の調を通るはずですが、セクション {names} の"
                                  f"計画した調と和声記号の調は、すべて主調 {home.name()} か同主調です",
                         section=sid, bar=1,
                         evidence={"selector": f"{sel}:away", "relations": sorted(set(rels)),
                                   "allowed": ["!I", "!par"]},
                         hint="展開部で経由する調を plan: key=（例 key=d>a）と harm: の調名（例 a: i | …）に書いてください")

    # ------------------------------------------------------------ v0.8 A4: 終わりの響き
    def ending(self):
        """曲の最終小節（反復・派生を展開した後の最後の小節）で、(1) 最後の発音が小節の後半にあり、
        (2) 最も低い声部の最後の音（バス）が主調の属音である形を W2414 で拾う（D-804）。

        - 最終小節は unfold の最後の instance の m（ボルタ・D.C. を解決した後）。音は IR の events_in（派生は
          パーサが実体の Event にしているので、% の小節もここで実音になる）。
        - 発音はタイの続き（全部の符頭が tie_stop）を除いた note。打楽器のパートは見ない。
        - バスは、各声部の最後の note の最低音のうち、いちばん低いもの。
        """
        cfg = dict(DEFAULT_ENDING)
        cfg.update(self.cfg.get("ending") or {})
        if not cfg.get("enabled", True):
            return
        home = self.home()
        if home is None:
            return
        self.ctx.ensure_views()
        insts = self.ctx.unf.instances if self.ctx.unf else []
        if not insts:
            return
        m = insts[-1].m
        meas = self.sc.measure(m)
        lasts = []  # (声部 id, その声部の最後の note)
        attacks = []
        for part, v in self.sc.voices():
            if part.percussion:
                continue
            notes = [e for e in self.sc.events_in(v, m) if e.kind == "note" and e.heads]
            if not notes:
                continue
            lasts.append((v.id, max(notes, key=lambda e: e.off)))
            attacks += [e for e in notes if not all(h.tie_stop for h in e.heads)]
        if not lasts or not attacks:
            return
        last_on = max(e.off for e in attacks)
        if last_on < meas.len / 2:
            return
        vid, ev = min(lasts, key=lambda x: min(h.pitch.midi for h in x[1].heads))
        bass = min((h.pitch for h in ev.heads), key=lambda p: p.midi)
        dom = (home.tpc + 7) % 12
        if bass.midi % 12 != dom:
            return
        sec = self.sc.section(meas.section)
        self.add("W2414", f"曲の最後の小節（{meas.section}:{meas.bar}）は、最後の発音が小節の後半（小節の頭から {_ql(last_on)} 拍。小節は {_ql(meas.len)} 拍）にあり、"
                          f"バスの最後の音 {bass.name} が主調 {home.name()} の属音のままです。終わりの響きが閉じません",
                 section=sec.id if sec else meas.section, bar=meas.bar, track=vid,
                 evidence={"m": m, "last_onset_ql": _ql(last_on), "measure_len_ql": _ql(meas.len),
                           "bass": bass.name, "bass_voice": vid, "dominant_pc": dom,
                           "status": cfg.get("status", "uncalibrated")},
                 hint="最後の小節の頭で主和音（バスは主音）を鳴らして保つか、最後の音を主和音の低音にしてください")

    # ============================================================ S5b 終止
    def cadences(self, full: bool):
        sc = self.sc
        a4 = self.a4
        matched_ann = set()
        planned_ms = set()
        anns = [a for a in sc.annotations if isinstance(a, CadenceAnn)]
        if not self.has_harm:
            self.ctx.extra_skipped.append({"rule": "S5b", "reason": "missing:harm"})
        for ps in self.plan.get("sections", []):
            sec = sc.section(ps.get("id"))
            if sec is None:
                continue
            for pc_ in self._planned_cads(sec, ps):
                if pc_["type"] in ("I64", "trill"):
                    continue  # v1.0 C3: カデンツァの枠の型。照合は s5_concerto.cadenza_frame（W2450・W2451）
                m = sec.m_of_bar(pc_["bar"])
                if m is None:
                    continue
                planned_ms.add(m)
                if not self.has_harm:
                    continue
                t0 = self.tl.mstart[m]
                t1 = t0 + sc.measure(m).len
                tbeat = None
                if pc_.get("beat"):
                    bm = re.fullmatch(r"(\d+)(?:\+(\d+(?:/\d+)?))?", pc_["beat"])
                    meas = sc.measure(m)
                    tbeat = t0 + (int(bm.group(1)) - 1) * meas.beat_len + F(bm.group(2) or 0) / 4 - meas.pad_left
                here = [a for a in anns if a.pos[0] == m]
                same = [a for a in here if a.ctype == pc_["type"] and (tbeat is None or self.tl.abs(a.pos) == tbeat)]
                lab = pc_["label"]
                cad = None
                if same:
                    cad = {"t": self.tl.abs(same[0].pos), "type": pc_["type"], "src": "text", "ann": same[0]}
                    matched_ann.add(id(same[0]))
                elif not here:
                    sp = self._implicit_span(pc_["type"], t0, t1, tbeat)
                    if sp is not None:
                        t = max(sp.start, t0)
                        cad = {"t": t, "type": pc_["type"], "src": "plan", "ann": None}
                        self.add("I2430", f"{lab} に cad: の注釈が無いので、計画から暗黙の終止 {pc_['type']} を "
                                          f"{self.a4.where(t)['bar']}.{self.a4.where(t)['beat']} に補いました（{sp.ann.rn}）",
                                 t, section=sec.id)
                    else:
                        need = {"PAC": "基本形の I", "IAC": "基本形の I", "HC": "V", "DC": "vi/VI", "PC": "I",
                                "EC": "（暗黙の EC は作れません）"}[pc_["type"]]
                        self.add("E2403", f"計画した {pc_['type']}（{lab}）に合う注釈がありません。"
                                          f"{sec.id} の {pc_['bar']} 小節目に {need} の和声区間がありません",
                                 section=sec.id, bar=pc_["bar"],
                                 hint=f"(1) {pc_['bar']} 小節目の和声を {need} にする（harm: の {pc_['bar']} 小節目） "
                                      f"(2) 計画の cad=・end= を直す (3) cad: 行に到達点を書く")
                else:
                    others = ", ".join(f"{a.ctype}" for a in here)
                    self.add("E2403", f"計画した {pc_['type']}（{lab}）に合う注釈がありません（{pc_['bar']} 小節目の cad: は {others}）",
                             section=sec.id, bar=pc_["bar"], hint="cad: 行の種類か、計画の cad=・end= を直してください")
                if cad is None:
                    continue
                cad.update(section=sec.id, bar=pc_["bar"], planned=pc_)
                self.cads.append(cad)
                span = a4.hx.at(cad["t"])
                if pc_.get("key") and span is not None:
                    kk = key_of(tuple(span.ann.key))
                    want = parse_key_name(pc_["key"])
                    if want and (kk.tpc, kk.mode) != (want.tpc, want.mode):
                        self.add("E2406", f"計画した終止の調は {want.name()} ですが、到達点の和声記号の調は {kk.name()} です（{lab}）",
                                 cad["t"], section=sec.id)
                if sec.id in self.blocked:
                    self.ctx.extra_skipped.append({"rule": "E2404", "section": sec.id, "reason": "blocked_by:E2119"})
                    continue
                self._check_and_report(cad, planned=True, label=lab)
        # 計画に無い注釈（W2404b）
        if self.has_harm:
            for a in anns:
                if id(a) in matched_ann:
                    continue
                t = self.tl.abs(a.pos)
                sid = sc.measure(a.pos[0]).section
                cad = {"t": t, "type": a.ctype, "src": "text", "ann": a, "section": sid,
                       "bar": sc.measure(a.pos[0]).bar, "planned": None}
                self.cads.append(cad)
                if sid in self.blocked:
                    continue
                self._check_and_report(cad, planned=False, label=f"{sid}:{cad['bar']} の cad: {a.ctype}")
        # E2405（最後の終止）
        form = self.plan.get("form") or {}
        final = self.plan.get("final_cadence")
        if self.has_harm and (form.get("type", "free") != "free" or final) and sc.sections:
            home = parse_key_name(final["key"]) if final and final.get("key") else self.home()
            last_sec = sc.sections[-1]
            lt0, lt1 = self.sec_t(last_sec)
            inlast = [c for c in self.cads if lt0 <= c["t"] < lt1 + F(1, 1000)]
            if not inlast:
                self.add("E2405", f"曲の最後のセクション {last_sec.id} に終止がありません（主調の PAC が必要です）",
                         section=last_sec.id, bar=last_sec.n_bars,
                         hint="最後のフレーズの cad=PAC か plan: end=PAC を書き、和声を V(7) → I にしてください")
            else:
                c = max(inlast, key=lambda x: x["t"])
                sp = a4.hx.at(c["t"])
                kk = key_of(tuple(sp.ann.key)) if sp else None
                if c["type"] != "PAC" or (home and kk and (kk.tpc, kk.mode) != (home.tpc, home.mode)):
                    self.add("E2405", f"曲の最後の終止は {c['type']}（{kk.name() if kk else '?'}）です。主調 "
                                      f"{home.name() if home else ''} の PAC で終えてください", c["t"], section=last_sec.id)
        # W2407（早すぎる完全終止）
        if self.has_harm and full:
            self._premature_pac(planned_ms)
        # I2408（統計）
        lens = []
        for ps in self.plan.get("sections", []):
            for ph in ps.get("phrases", []) or []:
                a, b = ph["bars"]
                lens.append(b - a + 1)
        cad_types = [c["type"] for c in sorted(self.cads, key=lambda x: x["t"])]
        self.stats["cadences"] = [{"section": c["section"], "bar": c["bar"], "type": c["type"], "src": c["src"]}
                                  for c in sorted(self.cads, key=lambda x: x["t"])]
        self.add("I2408", f"フレーズの長さ {lens or '（計画なし）'}、終止の列 {' '.join(cad_types) or '（なし）'}",
                 evidence={"phrase_lengths": lens, "cadences": cad_types})

    def _planned_cads(self, sec, ps) -> List[dict]:
        out = []
        phr = ps.get("phrases") or []
        for i, ph in enumerate(phr):
            cad = ph.get("cad")
            if not cad or cad.get("type") in (None, "none"):
                continue
            bar = ph["bars"][1]
            if ph.get("breath") == "elide" and i + 1 < len(phr):
                bar = phr[i + 1]["bars"][0]
            out.append({"type": cad["type"], "key": cad.get("key"), "beat": cad.get("beat"), "bar": bar,
                        "label": f"phrase {ph['bars'][0]}-{ph['bars'][1]} の cad={cad['type']}",
                        "phrase": ph, "origin": ph.get("origin", "declared")})
        ec = ps.get("end_cadence")
        if ec and ec.get("type") not in (None, "none"):
            if not any(p["bar"] == sec.n_bars for p in out):
                out.append({"type": ec["type"], "key": ec.get("key"), "beat": None, "bar": sec.n_bars,
                            "label": f"plan の end={ec['type']}", "phrase": None, "origin": "declared"})
            else:
                for p in out:
                    if p["bar"] == sec.n_bars and not p.get("key"):
                        p["key"] = ec.get("key")
        return out

    def _fits(self, ctype, sp) -> bool:
        ch = sp.chord
        if ch is None or ch.is_nc or ch.special or ch.numeral is None:
            return False
        applied = (ch.local_key.tpc, ch.local_key.mode) != (ch.key.tpc, ch.key.mode)
        if applied:
            return False
        if ctype in ("PAC", "IAC", "PC"):
            return ch.numeral == 1 and ch.inversion == 0
        if ctype == "HC":
            return ch.numeral == 5 and ch.upper
        if ctype == "DC":
            return ch.numeral == 6
        return False

    def _implicit_span(self, ctype, t0, t1, tbeat):
        for sp in self.a4.spans:
            if sp.end <= t0 or sp.start >= t1:
                continue
            if tbeat is not None and not sp.start <= tbeat < sp.end:
                continue
            if self._fits(ctype, sp):
                return sp
        return None

    # -------------------------------------------------------- cadence_check（第II部 §17.1）
    def _skel_at(self, t, lead=None):
        s_, b_ = self._skel_at_part(t)
        ens = getattr(self.ctx, "s4_ensemble", None)
        if ens is None:
            return s_, b_
        # v1.0 B2: 合奏の楽譜では、最初のパートの骨格に旋律かバスが無い時刻（弦だけの区間など）を合奏の骨格で補う。
        # lead= を書いた終止では、その声部を旋律にする。s4.ensemble.outer=full なら常に合奏の骨格（D-1003）
        es, eb = ens.skel_at(t, lead)
        if lead or ens.cfg.get("outer") == "full":
            return es, eb
        return (s_ if s_ is not None else es), (b_ if b_ is not None else eb)

    def _skel_at_part(self, t):
        for p in self.a4.skel:
            if p.t == t:
                return p.s, p.b
        mel = self.a4.lines.get(self.a4.melody, []) if self.a4.melody else []
        sn = sounding_at(mel, t)
        bs = []
        for vid in self.a4.bass_voices:
            x = sounding_at(self.a4.lines.get(vid, []), t)
            if x is not None:
                bs += x.heads
        return (sn.pitch if sn else None), (min(bs, key=lambda p: p.midi) if bs else None)

    def cadence_check(self, t, ctype, key: Optional[Key] = None, lead: Optional[str] = None):
        """(必須の条件の列 [(id, ok, evidence)], 補足の W の列 [(code, msg)])。"""
        a4 = self.a4
        H_arr = a4.hx.at(t)
        H_pre = None
        if H_arr is not None and H_arr.idx > 0 and a4.spans[H_arr.idx - 1].end == H_arr.start:
            H_pre = a4.spans[H_arr.idx - 1]
        elif H_arr is None:
            prev = [sp for sp in a4.spans if sp.end <= t]
            H_pre = prev[-1] if prev else None
        K = key or (key_of(tuple(H_arr.ann.key)) if H_arr is not None else None)
        conds: List[Tuple[str, bool, object]] = []
        sup: List[Tuple[str, str]] = []
        s_p, b_p = self._skel_at(t, lead)
        b_pre = self._skel_at(H_pre.start, lead)[1] if H_pre is not None else None

        def deg(p):
            if p is None or K is None:
                return None
            d, alt = degree(p, K)
            return d if alt == 0 or (K.mode == "minor" and d in (6, 7) and alt == 1) else None

        def is_chord(sp, nums, root_pos=True, triad=False, upper=None):
            if sp is None or not sp.ok or sp.chord.special:
                return False
            ch = sp.chord
            if (ch.local_key.tpc, ch.local_key.mode) != (ch.key.tpc, ch.key.mode):
                return False
            if K is not None and (ch.key.tpc, ch.key.mode) != (K.tpc, K.mode):
                return False
            if ch.numeral not in nums or (root_pos and ch.inversion != 0) or (triad and ch.seventh):
                return False
            if upper is not None and ch.upper != upper:
                return False
            return True

        rn = lambda sp: sp.ann.rn if sp is not None else "（和声なし）"
        if ctype in ("PAC", "IAC"):
            conds.append(("c1", is_chord(H_arr, {1}), rn(H_arr)))
            conds.append(("c2", is_chord(H_pre, {5}, upper=True), rn(H_pre)))
            conds.append(("c3", deg(b_pre) == 5 and deg(b_p) == 1,
                          f"{b_pre.name if b_pre else '—'}→{b_p.name if b_p else '—'}"))
            if ctype == "PAC":
                conds.append(("c4", deg(s_p) == 1, s_p.name if s_p else "—"))
            else:
                conds.append(("i4", deg(s_p) in (3, 5), s_p.name if s_p else "—"))
            if H_pre is not None:
                if self.tl.weight(t) > self.tl.weight(H_pre.start):
                    sup.append(("W2410", f"到達点が直前の和声（{H_pre.ann.rn}）の頭より弱い拍にあります"))
                lt_ok = self._has_leading_tone(H_pre, K)
                if H_pre.end - H_pre.start < self.tl.beat_len(H_pre.start) or not lt_ok:
                    sup.append(("W2413", f"直前の和声 {H_pre.ann.rn} に導音が無いか、1拍未満です"))
        elif ctype == "HC":
            ok1 = is_chord(H_arr, {5}, upper=True)
            conds.append(("h1", ok1, rn(H_arr)))
            conds.append(("h2", deg(b_p) == 5, b_p.name if b_p else "—"))
            conds.append(("h3", H_pre is None or not is_chord(H_pre, {5}, root_pos=False), rn(H_pre)))
            if ok1 and H_arr.chord.seventh:
                sup.append(("W2411", f"半終止の到達和音が V7（{H_arr.ann.rn}）です。V の三和音にすると区切りがはっきりします"))
            nxt = self._next_melody_onset(t)
            if nxt is not None and nxt - t < self.tl.beat_len(t) and not self._break_after(t, nxt):
                sup.append(("W2412", "半終止の後、1拍未満で旋律が続き、休符・フェルマータ・フレーズの境界がありません"))
        elif ctype == "DC":
            conds.append(("d1", is_chord(H_pre, {5}, upper=True), rn(H_pre)))
            d2 = is_chord(H_arr, {6}, root_pos=False) or (H_arr is not None and H_arr.ok and H_arr.chord.numeral == 4
                                                          and H_arr.chord.inversion == 1)
            conds.append(("d2", d2, rn(H_arr)))
            conds.append(("d3", deg(b_pre) == 5 and deg(b_p) == 6,
                          f"{b_pre.name if b_pre else '—'}→{b_p.name if b_p else '—'}"))
        elif ctype == "PC":
            conds.append(("p1", is_chord(H_pre, {4}), rn(H_pre)))
            conds.append(("p2", is_chord(H_arr, {1}), rn(H_arr)))
            conds.append(("p3", deg(b_pre) == 4 and deg(b_p) == 1,
                          f"{b_pre.name if b_pre else '—'}→{b_p.name if b_p else '—'}"))
        elif ctype == "EC":
            conds.append(("e1", is_chord(H_pre, {5}, root_pos=False, upper=True), rn(H_pre)))
            conds.append(("e2", not is_chord(H_arr, {1}) or s_p is None, rn(H_arr)))
        return conds, sup

    def _has_leading_tone(self, sp, K) -> bool:
        if K is None:
            return False
        lt = (K.tpc - 1) % 12
        ens = getattr(self.ctx, "s4_ensemble", None)
        lines = ens.lines if ens is not None else self.a4.lines  # v1.0 B2: 合奏では全パートの音から探す
        for vid, notes in lines.items():
            for n in notes:
                if n.start < sp.end and n.end > sp.start and any(pc(h) == lt for h in n.heads):
                    return True
        return False

    def _next_melody_onset(self, t):
        mel = self.a4.lines.get(self.a4.melody, []) if self.a4.melody else []
        for n in mel:
            if n.start > t:
                return n.start
        return None

    def _break_after(self, t, nxt) -> bool:
        mel = self.a4.lines.get(self.a4.melody, []) if self.a4.melody else []
        prev = [n for n in mel if n.start <= t]
        if prev and prev[-1].end < nxt:
            return True  # 休符
        v = self.sc.voice(self.a4.melody) if self.a4.melody else None
        if v is not None:
            for e in v.events:
                tt = self.tl.abs((e.m, e.off))
                if t <= tt < nxt and (e.fermata or "caesura" in e.artic or "breath" in e.artic):
                    return True
        for ps in self.plan.get("sections", []):
            sec = self.sc.section(ps.get("id"))
            if sec is None:
                continue
            for ph in ps.get("phrases", []) or []:
                bt = self.bar_t(sec, ph["bars"][0])
                if bt and t < bt[0] <= nxt:
                    return True
        return False

    def _check_and_report(self, cad, planned: bool, label: str):
        ann = cad.get("ann")
        lead = getattr(ann, "lead", None) if ann is not None else None
        conds, sup = self.cadence_check(cad["t"], cad["type"], lead=lead)
        bad = [c for c in conds if not c[1]]
        cad["conds"] = {c[0]: c[1] for c in conds}
        ens = getattr(self.ctx, "s4_ensemble", None)
        if bad and planned and ens is not None and not lead and not ens.any_melody_at(cad["t"]):
            # v1.0 B2: 合奏の楽譜で、その時刻に旋律の声部が1つも鳴っていない（骨格が無い）。E2404 と分ける（D-1006）
            self.add("E2409", f"{label} の到達点で、旋律になる声部が1つも鳴っていません（合奏の骨格がありません）",
                     cad["t"], section=cad["section"], evidence={"failed": [c[0] for c in bad], "src": cad["src"]},
                     hint="到達点で旋律の声部を鳴らすか、cad: 行に lead=トラック を書いてください")
            return
        if bad:
            ids = ", ".join(f"{c[0]}（{c[2]}）" for c in bad)
            if planned:
                self.add("E2404", f"計画した {cad['type']}（{label}）が成立条件を満たしません: {ids}", cad["t"],
                         section=cad["section"], evidence={"failed": [c[0] for c in bad],
                                                           "src": cad["src"]},
                         hint="直前の和声・到達の和声・バスとソプラノの音度を、第II部 §17.1 の条件に合わせてください")
            else:
                self.add("W2404b", f"{label} が成立条件を満たしません: {ids}", cad["t"], section=cad["section"],
                         evidence={"failed": [c[0] for c in bad]})
        for code, msg in sup:
            self.add(code, f"{msg}（{label}）", cad["t"], section=cad["section"])

    def _premature_pac(self, planned_ms):
        a4 = self.a4
        weights = self.cfg.get("w2407_weight_in", {})
        for sp in a4.spans:
            if sp.idx == 0 or not self._fits("PAC", sp):
                continue
            pre = a4.spans[sp.idx - 1]
            if pre.end != sp.start or pre.section != sp.section:
                continue
            m, _ = self.tl.pos(sp.start)
            sec = self.sc.section(sp.section)
            if m in planned_ms or sec is None or sp.start == self.sec_t(sec)[0]:
                continue
            conds, _ = self.cadence_check(sp.start, "PAC")
            if not all(c[1] for c in conds):
                continue
            ptype = self._phrase_type_at(sec, self.sc.measure(m).bar)
            wm = weights.get(ptype, 1)
            self.add("W2407", f"計画に無い位置で PAC の条件がそろっています（{pre.ann.rn} → {sp.ann.rn}）。"
                              f"早すぎる閉じ方になっていないか確認してください"
                              + (f"（{ptype} のフレーズの中）" if ptype else ""),
                     sp.start, section=sec.id, wmul=wm, evidence={"phrase_type": ptype, "weight": wm})

    def _phrase_type_at(self, sec, bar) -> Optional[str]:
        ps = self.secplan.get(sec.id) or {}
        for ph in ps.get("phrases", []) or []:
            if ph["bars"][0] <= bar <= ph["bars"][1]:
                return ph.get("type")
        return None

    # ============================================================ S5c フレーズ
    def phrases(self):
        a4 = self.a4
        mel_id = a4.melody
        for ps in self.plan.get("sections", []):
            sec = self.sc.section(ps.get("id"))
            if sec is None:
                continue
            phr = ps.get("phrases") or []
            if not phr:
                if ps.get("has_plan"):
                    self.add("I2433", f"セクション {sec.id} に phrase: 行が無いため、フレーズを推定しました"
                                      f"（cad: の注釈で区切るか、4小節ずつ）", section=sec.id, bar=1)
                continue
            for i, ph in enumerate(phr):
                if ph.get("breath") == "yes" and mel_id:
                    self._breath(sec, ph, i)
            for item in phr + (ps.get("ideas") or []):
                if item.get("from") and item.get("origin", "declared") == "declared":
                    self._from_claim(sec, item)

    def _breath(self, sec, ph, i):
        a4 = self.a4
        bt = self.bar_t(sec, ph["bars"][1])
        if bt is None:
            return
        t_end = bt[1]
        cad = next((c for c in self.cads if c.get("planned") and c["planned"].get("phrase") is ph), None)
        t_arr = cad["t"] if cad else bt[0]
        v = self.sc.voice(a4.melody)
        if v is None:
            return
        beat = self.sc.measure(sec.m_of_bar(ph["bars"][1])).beat_len
        for e in v.events:
            if e.kind == "grace":
                continue
            t0 = self.tl.abs((e.m, e.off))
            t1 = t0 + e.dur
            if t1 <= t_arr or t0 >= t_end:
                continue
            if e.kind == "rest":
                return
            if e.fermata or "caesura" in e.artic or "breath" in e.artic:
                return
        for n in a4.lines.get(a4.melody, []):
            if n.end > t_arr and n.start < t_end and n.end - n.start >= beat:
                return
        for mk in self.sc.marks:
            if getattr(mk, "type", "") in ("caesura", "fermata"):
                tt = self.tl.abs(mk.pos)
                if t_arr <= tt <= t_end:
                    return
        nxt = [n for n in a4.lines.get(a4.melody, []) if n.start >= t_end]
        if not nxt:
            return  # 曲の終わり
        self.add("W2431", f"フレーズ {ph['bars'][0]}-{ph['bars'][1]}（breath=yes）の終わりに呼吸がありません。"
                          f"旋律が切れ目なく次のフレーズへ流れ込んでいます", t_end - F(1, 1000), section=sec.id,
                 track=a4.melody,
                 hint="フレーズの最後に休符か1拍以上の音を置くか、breath=no / elide と計画してください")

    def _from_claim(self, sec, item):
        fm = item["from"]
        src = self.sc.section(fm["section"])
        if src is None:
            return
        M_notes = self._mel_in(src, fm["bars"][0], fm["bars"][1])
        X = self._mel_in(sec, item["bars"][0], item["bars"][1])
        if len(M_notes) < 3 or len(X) < 2:
            return
        M = motif_from_notes(f"{fm['section']}:{fm['bars'][0]}-{fm['bars'][1]}", M_notes,
                             self.planned_key(src.id))
        try:
            sig = parse_signature(item.get("op"))
        except SigError:
            return
        ctx = self._mctx()
        r = match(M, X, sig, ctx)
        if r is None and sig.length is None and sig.frag_with is None:
            # 長さが違う場合は frag・orn・simp も許す（§28.5「範囲の長さが違ってもかまいません」）
            for ln in ("frag", "orn", "simp"):
                s2 = Signature(pitch=sig.pitch, pitch_arg=sig.pitch_arg, pitch_arg_g=sig.pitch_arg_g,
                               time=sig.time, time_arg=sig.time_arg, length=ln)
                if ln == "frag" and len(X) < M.k:
                    for ab in frag_candidates(M):
                        if ab[1] - ab[0] + 1 == len(X):
                            r = match(M, X, Signature(pitch=sig.pitch, pitch_arg=sig.pitch_arg, time=sig.time,
                                                      time_arg=sig.time_arg, length="frag", length_arg=ab), ctx)
                            if r:
                                break
                elif ln != "frag":
                    r = match(M, X, s2, ctx)
                if r is not None:
                    break
        if r is not None:
            return
        found = canonical(M, X, ctx)
        decl = item.get("op") or "restate"
        kind = "phrase" if "breath" in item else "idea"
        rng = f"{item['bars'][0]}-{item['bars'][1]}"
        msg = (f"{kind} {rng} を {fm['section']}:{fm['bars'][0]}-{fm['bars'][1]} の {decl} と宣言しましたが、"
               + (f"{found.signature.text()} として見つかりました" if found else "どの変形でも一致しません"))
        self.add("W2432", msg, X[0].start, section=sec.id, track=self.a4.melody,
                 evidence={"declared": decl, "found": found.signature.text() if found else None})

    def _mel_in(self, sec, a, b):
        ta = self.bar_t(sec, a)
        tb = self.bar_t(sec, b)
        if ta is None or tb is None:
            return []
        mel = self.a4.lines.get(self.a4.melody, []) if self.a4.melody else []
        return [n for n in mel if ta[0] <= n.start < tb[1]]

    # ============================================================ S5d 動機
    def _scale_ok_fn(self):
        a4 = self.a4

        def scale_pcs(k: Key):
            base = {(k.tpc + x) % 12 for x in k.pattern}
            if k.mode == "minor":
                base |= {(k.tpc + 9) % 12, (k.tpc + 11) % 12}
            return base

        def ok(note) -> bool:
            sid = self.sc.measure(self.tl.pos(note.start)[0]).section
            keys = []
            sp = a4.hx.at(note.start) if sid not in self.blocked else None
            if sp is not None and sp.ok:
                keys.append(key_of(tuple(sp.ann.key)))
                if sp.chord.local_key:
                    keys.append(sp.chord.local_key)
            if not keys:
                k = self.planned_key(sid)
                if k:
                    keys.append(k)
            return any(pc(note.pitch) in scale_pcs(k) for k in keys) if keys else True

        return ok

    def _mctx(self) -> MatchCtx:
        if getattr(self, "_mctx_cache", None) is None:
            a4 = self.a4

            def chord_role(note):
                sp = a4.hx.at(note.start)
                if sp is None or not sp.ok:
                    return None
                return sp.chord.member_of(note.pitch)[0]

            labels = {}
            for segs in a4.ncts.values():
                for s in segs:
                    if getattr(s, "note", None) is not None:
                        labels[s.note.event_id] = s.label

            self._mctx_cache = MatchCtx(scale_ok=self._scale_ok_fn(), rhythm_tol=int(self.cfg.get("rhythm_tol", 0)),
                                        is_beat_head=self.tl.is_beat_head, bar_of=lambda t: self.tl.pos(t)[0],
                                        chord_role=chord_role, nct_label=lambda n: labels.get(n.event_id),
                                        weight=self.tl.weight, harmony_ok=self.has_harm,
                                        reference=lambda mid: self._refs.get(mid))
        return self._mctx_cache

    def _candidate_lines(self) -> Dict[str, List[list]]:
        """§28.2 の候補の列。声部 id → 区切った列（休符が2拍を超えたら切る）のリスト。"""
        a4 = self.a4
        lines: Dict[str, list] = {}
        for vid, notes in a4.real.items():
            lines[vid] = notes
        roles = {}
        for p, v in self.sc.voices():
            if p.percussion:
                continue
            roles[v.id] = v.role
            if v.id in lines:
                continue
            if v.role in ("accomp", "figuration"):  # v0.7: 音型の声部も外声の列を候補にする
                top = voice_lines(self.sc, self.tl, {v.id}, rep={v.id: "top"}).get(v.id, [])
                bot = voice_lines(self.sc, self.tl, {v.id}, rep={v.id: "bottom"}).get(v.id, [])
                lines[f"{v.id}^top"] = [_retag(n, f"{v.id}^top") for n in top]
                lines[f"{v.id}^bot"] = [_retag(n, f"{v.id}^bot") for n in bot]
            elif v.id == a4.melody or v.role in ("melody", "inner", "bass"):
                lines[v.id] = a4.lines.get(v.id) or voice_lines(self.sc, self.tl, {v.id}).get(v.id, [])
        self._roles = roles
        out: Dict[str, List[list]] = {}
        for vid, notes in lines.items():
            segs, cur = [], []
            for n in notes:
                if cur and n.start - cur[-1].end > 2 * self.tl.beat_len(cur[-1].end):
                    segs.append(cur)
                    cur = []
                cur.append(n)
            if cur:
                segs.append(cur)
            out[vid] = segs
        return out

    def _base(self, vid: str) -> str:
        return vid.split("#")[0].split("^")[0]

    def motifs(self):
        plan = self.plan
        defs: Dict[str, MotifDef] = {}
        for md in plan.get("motifs", []) or []:
            try:
                defs[md["id"]] = motif_from_plan(md)
            except Exception:  # pragma: no cover - 防御
                continue
        self._refs: Dict[str, list] = {}
        lines = self._candidate_lines()
        ctx = self._mctx()
        evflags = {e.id: e.flags for _, v in self.sc.voices() for e in v.events}
        if not defs:
            auto = self._auto_motif()
            if auto is not None:
                defs[auto.id] = auto
                self.add("I2715", f"動機辞典が無いため、最初のフレーズの旋律の頭の {auto.k} 音を動機 auto1 として"
                                  f"自動で定義しました（{' '.join(p.name for p in auto.pitches)}）",
                         section=self.sc.sections[0].id if self.sc.sections else None, bar=1)
        if not defs:
            self.stats["occurrences"] = []
            return
        # 宣言した出現
        found: List[MatchResult] = []
        declared_ok: List[MatchResult] = []
        for occ in plan.get("occurrences", []) or []:
            M = defs.get(occ["motif"])
            if M is None or occ.get("no_onset"):
                continue
            try:
                sig = parse_signature(occ.get("ops") or None)
            except SigError:
                continue
            derived = occ.get("origin") == "derived"
            if derived:
                sig = Signature(pitch=sig.pitch if sig.pitch not in ("rep",) else None, time=sig.time,
                                time_arg=sig.time_arg, length=sig.length, length_arg=sig.length_arg,
                                harm=None, seq=sig.seq, frag_with=sig.frag_with)
            t = self.tl.abs((occ["pos"][0], F(occ["pos"][1])))
            kind, sid = occ["scope"]
            vids = {sid} if kind == "voice" else {v.id for p, v in self.sc.voices() if p.id == sid}
            res = self._match_declared(M, sig, t, vids, lines, ctx, "derived" if derived else "declared")
            r, status, info = res
            label = f"{occ.get('text') or ''} {occ['motif']} {occ.get('ops') or ''}".strip()
            where_track = sid if kind == "voice" else None
            if derived:
                if r is not None:
                    found.append(r)
                continue
            if status == "ok":
                declared_ok.append(r)
                found.append(r)
                self._refs.setdefault(M.id, r.note_objs)
            elif status == "seq_count":
                found.append(r)
                declared_ok.append(r)
                n, d = info
                self.add("W2714", f"[{sid}] {occ['motif']} を {sig.text()} と宣言しましたが、見つかった単位は {n} つ"
                                  f"（度数差 {d if d is not None else '—'}）です", t, section=occ["section"], track=where_track,
                         evidence={"declared": sig.text(), "units": n, "delta": d})
            elif status == "other":
                found.append(r)
                declared_ok.append(r)
                names = " ".join(n.pitch.name for n in r.note_objs)
                self.add("W2712", f"[{sid}] {occ['motif']} を {occ.get('ops') or 'rep|real|tonal'} と宣言しましたが、"
                                  f"{r.signature.text()} として一致しました（{names}）", t, section=occ["section"],
                         track=where_track, evidence={"declared": occ.get("ops") or "rep|real|tonal",
                                                      "found": r.signature.text()},
                         hint=f"(1) 宣言を「{occ['motif']} {r.signature.text()}」に直す (2) 音を宣言どおりの形に直す")
            else:
                self.add("W2711", f"[{sid}] {occ['motif']} の出現（{label}）が、その位置で宣言した変形でも"
                                  f"正準のどの変形でも一致しません", t, section=occ["section"], track=where_track,
                         hint="音を動機の形に直すか、出現の宣言を外してください")
        # W2716（宣言した出現の重なり）
        dl = sorted(declared_ok, key=lambda r: (self._base(r.voice), r.start))
        for i in range(1, len(dl)):
            p, q = dl[i - 1], dl[i]
            if self._base(p.voice) == self._base(q.voice) and q.start < p.end and not (p.units or q.units):
                self.add("W2716", f"[{self._base(q.voice)}] 宣言した出現 {p.motif} と {q.motif} が重なっています", q.start,
                         track=self._base(q.voice))
        # 推定（§28.6）
        inferred = self._infer(defs, lines, ctx, found)
        for r in inferred:
            if all("derived" in evflags.get(x, set()) for x in r.notes):
                r.origin = "derived"
        allm = found + inferred
        self.stats["occurrences"] = [r.to_dict() for r in sorted(allm, key=lambda r: r.start)]
        # I2713（セクションごとの推定の要約）
        by_sec: Dict[str, Counter] = {}
        for r in inferred:
            sid = self.sc.measure(self.tl.pos(r.start)[0]).section
            by_sec.setdefault(sid, Counter())[(r.motif, r.signature.text())] += 1
        for sid, cnt in by_sec.items():
            txt = "、".join(f"{m} が {s} で{n}回" for (m, s), n in sorted(cnt.items()))
            self.add("I2713", f"推定した動機の出現: {txt}", section=sid, bar=1,
                     evidence={"counts": {f"{m} {s}": n for (m, s), n in cnt.items()}})
        self.add("I2705", f"動機の出現は {len(allm)} 件（宣言 {sum(r.origin == 'declared' for r in allm)}、"
                          f"推定 {sum(r.origin == 'inferred' for r in allm)}、派生 {sum(r.origin == 'derived' for r in allm)}）",
                 evidence={"n": len(allm)})
        self._coverage_rules(allm, defs)

    def _match_declared(self, M, sig, t, vids, lines, ctx, origin):
        cand = []
        for vid, segs in lines.items():
            if self._base(vid) not in vids:
                continue
            for seg in segs:
                for j, n in enumerate(seg):
                    if n.start == t:
                        cand.append((vid, seg, j))
        if not cand:
            return None, "none", None
        partial = None
        for vid, seg, j in cand:
            if sig.seq:
                r, n, d, per = match_seq(M, seg, j, sig, ctx, origin)
                if r is not None and n == sig.seq[1] and (d == sig.seq[0]):
                    return r, "ok", None
                if r is not None and partial is None:
                    partial = (r, "seq_count", (n, d))
                continue
            for L in declared_lengths(M, sig):
                X = seg[j:j + L]
                if len(X) < L:
                    continue
                r = match(M, X, sig, ctx, origin)
                if r is not None:
                    return r, "ok", None
        if partial is not None:
            return partial
        # 推定の変形の範囲で再照合（§32.3）
        allowed = set(self.cfg.get("inference_ops", [])) - {"seq"}
        for vid, seg, j in cand:
            lens = [M.k] + [b - a + 1 for a, b in frag_candidates(M)] if "frag" in allowed else [M.k]
            for L in dict.fromkeys(lens):
                X = seg[j:j + L]
                if len(X) < L:
                    continue
                r = canonical(M, X, ctx, allowed, origin)
                if r is not None:
                    return r, "other", None
        return None, "none", None

    def _infer(self, defs, lines, ctx, declared) -> List[MatchResult]:
        allowed = set(self.cfg.get("inference_ops", []))
        do_seq = "seq" in allowed
        allowed.discard("seq")
        cands: List[MatchResult] = []
        # 速い前ふるい: 推定の変形に retro 系が無く rhythm_tol=0 なら、onset 間隔の比が一定（1・aug・dim の倍率）
        # でない窓は、どの変形でも一致しない
        fast = not ({"retro", "retroinv"} & allowed) and int(self.cfg.get("rhythm_tol", 0)) == 0
        ratios = {F(1)}
        from ..motifsig import AUG_C, DIM_C
        if "aug" in allowed:
            ratios |= set(AUG_C)
        if "dim" in allowed:
            ratios |= set(DIM_C)
        for M in defs.values():
            lens = [M.k]
            if "frag" in allowed:
                lens += [b - a + 1 for a, b in frag_candidates(M)]
            lens = list(dict.fromkeys(lens))
            for vid, segs in lines.items():
                role = self._roles.get(self._base(vid))
                if M.voice == "melody" and not (role == "melody" or self._base(vid) == self.a4.melody):
                    continue
                if M.voice == "bass" and not (role == "bass" or vid.endswith("^bot")):
                    continue
                for seg in segs:
                    for j in range(len(seg)):
                        for L in lens:
                            X = seg[j:j + L]
                            if len(X) < L:
                                continue
                            if fast and not self._rhythm_prefilter(M, X, L, ratios):
                                continue
                            r = canonical(M, X, ctx, allowed, "inferred")
                            if r is not None:
                                cands.append(r)
                                break
        # 重なりの整理: 宣言 > 音の数が多い > 正準の順で単純
        taken: Dict[str, List[Tuple[Fraction, Fraction]]] = {}
        for r in declared:
            taken.setdefault(self._base(r.voice), []).append((r.start, r.end))
        cands.sort(key=lambda r: (-len(r.notes), sig_rank(r.signature), r.start))
        out = []
        seen = set()
        for r in cands:
            b = self._base(r.voice)
            key = (b, r.start, tuple(r.notes))
            if key in seen:
                continue
            if any(r.start < e and s < r.end for s, e in taken.get(b, [])):
                continue
            seen.add(key)
            taken.setdefault(b, []).append((r.start, r.end))
            out.append(r)
        out.sort(key=lambda r: r.start)
        if do_seq:
            out = self._group_inferred_seq(out)
        return out

    def _rhythm_prefilter(self, M, X, L, ratios) -> bool:
        xr = [X[i + 1].start - X[i].start for i in range(L - 1)]
        cands = [M.ioi] if L == M.k else [M.ioi[a - 1:b - 1] for a, b in frag_candidates(M) if b - a + 1 == L]
        for mi in cands:
            if not mi or mi[0] == 0:
                continue
            c = xr[0] / mi[0]
            if c in ratios and all(xr[i] == c * mi[i] for i in range(len(mi))):
                return True
        return False

    def _group_inferred_seq(self, occ: List[MatchResult]) -> List[MatchResult]:
        """推定の出現の連なり（同じ声部・同じ動機・開始音の度数差と周期が一定）を、N ≥ 3 なら反復進行にまとめる。"""
        from ..theory import generic
        by = {}
        for r in occ:
            by.setdefault((self._base(r.voice), r.motif), []).append(r)
        out = []
        for _, rs in by.items():
            rs.sort(key=lambda r: r.start)
            i = 0
            while i < len(rs):
                j = i + 1
                if j < len(rs):
                    d = generic(rs[i].note_objs[0].pitch, rs[j].note_objs[0].pitch)
                    per = rs[j].start - rs[i].start
                    while j + 1 < len(rs) and generic(rs[j].note_objs[0].pitch, rs[j + 1].note_objs[0].pitch) == d \
                            and rs[j + 1].start - rs[j].start == per and rs[j].end <= rs[j + 1].start:
                        j += 1
                    n = j - i + 1
                    if n >= 3 and rs[i].end <= rs[i + 1].start and d != 0:
                        u = rs[i:j + 1]
                        from dataclasses import replace as _rp
                        whole = MatchResult(u[0].motif, u[0].voice, u[0].start, u[-1].end,
                                            [x for v in u for x in v.notes], [], [], [],
                                            _rp(u[0].signature, seq=(d, n, False)), u[0].shift, u[0].metric_shift,
                                            "inferred", u, sorted({b for v in u for b in v.bars}),
                                            [x for v in u for x in v.note_objs])
                        out.append(whole)
                        i = j + 1
                        continue
                out.append(rs[i])
                i += 1
        out.sort(key=lambda r: r.start)
        return out

    def _auto_motif(self) -> Optional[MotifDef]:
        if not self.sc.sections or not self.a4.melody:
            return None
        sec = self.sc.sections[0]
        ps = self.secplan.get(sec.id) or {}
        phr = ps.get("phrases") or []
        a, b = (phr[0]["bars"] if phr else (1, min(2, sec.n_bars)))
        notes = self._mel_in(sec, a, b)
        out = []
        for n in notes:
            if out and (n.rest_before or n.start != out[-1].end):
                break
            out.append(n)
            if len(out) >= 6:
                break
        if len(out) < 4:
            out = notes[:min(6, len(notes))] if len(notes) >= 3 else out
        if len(out) < 3:
            return None
        md = motif_from_notes("auto1", out, self.planned_key(sec.id), "any")
        md.auto = True
        return md

    def _coverage_rules(self, allm: List[MatchResult], defs):
        band = self.cfg.get("coverage_band", {})
        lit_run = int(self.cfg.get("literal_run", 3))
        vmin = int(self.cfg.get("variety_min", 2))
        cov_out = {}
        for ps in self.plan.get("sections", []):
            sec = self.sc.section(ps.get("id"))
            if sec is None:
                continue
            ms = set(sec.measure_ms)
            n = len(sec.measure_ms)
            bars_all = {b for r in allm for b in r.bars if b in ms}
            cov = len(bars_all) / n if n else 0.0
            cov_out[sec.id] = round(cov, 3)
            role = ps.get("role", "free")
            if ps.get("has_plan") and role in band:
                lo, hi = band[role]
                if cov < lo:
                    self.add("W2701", f"セクション {sec.id}（{role}）の動機の被覆率 {cov:.2f} が帯 [{lo}, {hi}] を下回ります",
                             section=sec.id, bar=1, evidence={"coverage": round(cov, 3), "band": [lo, hi]})
            if ps.get("cover") is not None:
                want = set(ps.get("motifs") or defs.keys())
                bars = {b for r in allm if r.motif in want for b in r.bars if b in ms}
                cv = len(bars) / n if n else 0.0
                lim = ps["cover"]
                if cv < lim / 2:
                    self.add("E2702", f"セクション {sec.id} の {', '.join(sorted(want))} の被覆率 {cv:.2f} が "
                                      f"cover={lim} の 1/2 未満です", section=sec.id, bar=1,
                             evidence={"coverage": round(cv, 3), "cover": lim})
                elif cv < lim:
                    self.add("W2702b", f"セクション {sec.id} の {', '.join(sorted(want))} の被覆率 {cv:.2f} が "
                                       f"cover={lim} に届きません", section=sec.id, bar=1,
                             evidence={"coverage": round(cv, 3), "cover": lim})
            # W2704（展開部）
            if role == "development":
                kinds = self._kinds([r for r in allm if r.bars and r.bars[0] in ms and r.origin != "derived"])
                if len(kinds) < vmin:
                    self.add("W2704", f"展開部 {sec.id} の変形の種類は {len(kinds)}（{', '.join(sorted(kinds)) or 'なし'}）です。"
                                      f"{vmin} 種類以上を使ってください", section=sec.id, bar=1)
        self.stats["coverage"] = cov_out
        kinds = self._kinds([r for r in allm if r.origin != "derived"])
        self.stats["variety"] = sorted(kinds)
        if allm and len(kinds) < vmin:
            self.add("W2704", f"曲全体の変形の種類は {len(kinds)}（{', '.join(sorted(kinds)) or 'なし'}）です"
                              f"（rep・real・tonal は数えません）", evidence={"variety": sorted(kinds)})
        # W2703（文字どおりの反復の連続）
        by: Dict[str, List[MatchResult]] = {}
        for r in allm:
            if r.origin == "derived" or r.units:
                continue
            by.setdefault(self._base(r.voice), []).append(r)
        for b, rs in by.items():
            rs.sort(key=lambda r: r.start)
            run = 1
            for i in range(1, len(rs)):
                p, q = rs[i - 1], rs[i]
                same = (q.signature.pitch == "rep" and p.motif == q.motif and q.signature.time is None
                        and q.signature.length is None
                        and [x.pitch.midi for x in p.note_objs] == [x.pitch.midi for x in q.note_objs])
                run = run + 1 if same else 1
                if run == lit_run:
                    self.add("W2703", f"[{b}] 動機 {q.motif} が同じ高さで {lit_run} 回続けて文字どおりに繰り返されています",
                             q.start, track=b, hint="移高・反行・断片化などの変形を混ぜてください")
        lit = [r for r in allm if r.origin != "derived" and r.signature.pitch == "rep"]
        self.stats["literal_ratio"] = round(len(lit) / len([r for r in allm if r.origin != "derived"]), 3) \
            if [r for r in allm if r.origin != "derived"] else None

    def _kinds(self, rs: List[MatchResult]) -> set:
        out = set()
        for r in rs:
            s = r.signature
            if s.pitch and s.pitch not in ("rep", "real", "tonal"):
                out.add(s.pitch)
            if s.time:
                out.add(s.time)
            if s.length:
                out.add(s.length)
            if s.frag_with is not None:
                out.add("frag")
            if s.harm:
                out.add(s.harm)
            if s.seq:
                out.add("seq_real" if s.seq[2] else "seq")
        return out

    # ============================================================ S5e 派生と類似度
    def _features(self, m):
        cache = getattr(self, "_feat", None)
        if cache is None:
            cache = self._feat = {}
        if m in cache:
            return cache[m]
        sc, tl = self.sc, self.tl
        meas = sc.measure(m)
        t0 = tl.mstart[m]
        t1 = t0 + meas.len
        mel = [n for n in self.a4.lines.get(self.a4.melody, [])] if self.a4.melody else []
        mel_bar = [n for n in mel if t0 <= n.start < t1]
        mel_iv = [mel_bar[i + 1].pitch.midi - mel_bar[i].pitch.midi for i in range(len(mel_bar) - 1)]
        rhy = set()
        pcv = [0.0] * 12
        notes_exact = Counter()
        for p, v in sc.voices():
            if p.percussion:
                continue
            for e in sc.events_in(v, m):
                if e.kind != "note":
                    continue
                rhy.add(int(round(e.off * 12)))
                for h in e.heads:
                    pcv[h.pitch.midi % 12] += float(e.dur)
                notes_exact[(v.id, e.off, e.dur, tuple(sorted(h.pitch.midi for h in e.heads)))] += 1
        harm = []
        for sp in self.a4.spans:
            if sp.end <= t0 or sp.start >= t1:
                continue
            harm.append((max(sp.start, t0) - t0, min(sp.end, t1) - t0, sp.ann.rn))
        f = {"mel": mel_iv, "rhy": rhy, "harm": harm, "pc": pcv, "len": meas.len, "exact": notes_exact}
        cache[m] = f
        return f

    def sim(self, m, n) -> float:
        a, b = self._features(m), self._features(n)
        if not a["mel"] and not b["mel"]:
            s_mel = 1.0
        else:
            s_mel = 1 - _lev(a["mel"], b["mel"]) / max(len(a["mel"]), len(b["mel"]))
        if not a["rhy"] and not b["rhy"]:
            s_rhy = 1.0
        else:
            s_rhy = len(a["rhy"] & b["rhy"]) / len(a["rhy"] | b["rhy"])
        s_pc = _cos_rot(a["pc"], b["pc"])
        parts = [(0.4, s_mel), (0.3, s_rhy), (0.1, s_pc)]
        if a["harm"] or b["harm"]:
            parts.append((0.2, _harm_sim(a, b)))
        wsum = sum(w for w, _ in parts)
        return sum(w * x for w, x in parts) / wsum

    def identical(self, m, n) -> bool:
        a, b = self._features(m), self._features(n)
        return a["exact"] == b["exact"] and bool(a["exact"])

    def similarity(self):
        th = self.cfg.get("theta", {})
        th_low, th_rep, th_var, th_con, th_rho = (th.get("low", 0.35), th.get("rep", 0.7), th.get("var", 0.45),
                                                  th.get("con", 0.55), th.get("rho", 0.3))
        tail = int(self.cfg.get("restate_free_tail_bars", 2))
        pmax = self.cfg.get("patch_max", {})
        sc = self.sc
        E: Dict[Tuple[int, int], float] = {}
        declared_pairs = set()
        results = []
        for ps in self.plan.get("sections", []):
            sec = sc.section(ps.get("id"))
            if sec is None:
                continue
            d = ps.get("derived") or sec.derived
            if d and d.get("from") and sc.section(d["from"]):
                src = sc.section(d["from"])
                declared_pairs.add(frozenset((sec.id, src.id)))
                patch = set(d.get("patch_bars", []))
                ratio = len(patch) / sec.n_bars if sec.n_bars else 0
                role = ps.get("role", "free")
                lim = pmax.get(role, pmax.get("default", 0.75))
                if ratio > lim:
                    self.add("W2610", f"派生 {sec.id}（derive={src.id}）の patch の小節の割合 {ratio:.0%} が、"
                                      f"{role} の上限 {lim:.0%} を超えています（写した意味が薄い）", section=sec.id, bar=1,
                             evidence={"patch_bars": sorted(patch), "ratio": round(ratio, 3), "limit": lim})
            for rel in ps.get("relations", []) or []:
                if rel.get("invalid"):
                    continue
                tgt = sc.section(rel["target"])
                if tgt is None:
                    continue
                declared_pairs.add(frozenset((sec.id, tgt.id)))
                kind = rel["kind"]
                (a, b), (c, dd) = rel.get("bars") or [[1, min(sec.n_bars, tgt.n_bars)]] * 2
                pairs = []
                for i in range(b - a + 1):
                    m1, m2 = sec.m_of_bar(a + i), tgt.m_of_bar(c + i)
                    if m1 is not None and m2 is not None:
                        pairs.append((m1, m2))
                if kind == "develop" or not pairs:
                    continue
                if kind == "contrast":
                    block = [(x, y) for x in sec.measure_ms for y in tgt.measure_ms]
                    blk = sum(self.sim(x, y) for x, y in block) / len(block)
                    diag_ = list(zip(sec.measure_ms, tgt.measure_ms))
                    dg = sum(self.sim(x, y) for x, y in diag_) / len(diag_)
                    # 区画全体の平均と、先頭から対応させた小節の平均の大きいほう（README D-98）
                    avg = max(blk, dg)
                    for x, y in block:
                        E[(x, y)] = 0.0
                    results.append({"a": sec.id, "b": tgt.id, "kind": kind, "avg": round(avg, 3),
                                    "block": round(blk, 3), "diagonal": round(dg, 3)})
                    if avg > th_con:
                        self.add("W2603", f"{sec.id} を {tgt.id} の対照（contrast）と宣言しましたが、区画の平均の類似度 "
                                          f"{avg:.2f} が θ_con={th_con} を超えます", section=sec.id, bar=1,
                                 evidence={"avg": round(avg, 3), "theta": th_con})
                    continue
                use = pairs
                if kind == "restate" and len(pairs) > tail:
                    use = pairs[:-tail]
                sims = [self.sim(x, y) for x, y in use]
                avg = sum(sims) / len(sims)
                for x, y in pairs:
                    E[(x, y)] = 1.0 if kind == "restate" else 0.5
                results.append({"a": sec.id, "b": tgt.id, "kind": kind, "avg": round(avg, 3), "bars": rel.get("bars")})
                if kind == "restate":
                    if avg < th_low:
                        self.add("E2601", f"{sec.id} を {tgt.id} の再現（restate）と宣言しましたが、対応する小節の平均の類似度 "
                                          f"{avg:.2f} が θ_low={th_low} 未満です（ほとんど別物）", section=sec.id, bar=a,
                                 evidence={"avg": round(avg, 3), "theta": th_low},
                                 hint="再現なら derive= で写すか、relate= を vary・develop に直してください")
                    elif avg < th_rep:
                        self.add("W2602", f"{sec.id} の restate:{tgt.id} の帯の平均の類似度 {avg:.2f} が θ_rep={th_rep} 未満です",
                                 section=sec.id, bar=a, evidence={"avg": round(avg, 3), "theta": th_rep})
                else:
                    if avg < th_var:
                        self.add("W2602", f"{sec.id} の vary:{tgt.id} の帯の平均の類似度 {avg:.2f} が θ_var={th_var} 未満です",
                                 section=sec.id, bar=a, evidence={"avg": round(avg, 3), "theta": th_var})
                    if all(self.identical(x, y) for x, y in pairs):
                        self.add("W2612", f"{sec.id} を {tgt.id} の変奏（vary）と宣言しましたが、対応する小節の音符が完全に同じです",
                                 section=sec.id, bar=a, hint="変化を付けるか、relate=restate か derive= にしてください")
            # phrase/idea の from=（帯に置くだけ。照合は S5c の W2432）
            for item in (ps.get("phrases") or []) + (ps.get("ideas") or []):
                fm = item.get("from")
                if not fm or item.get("origin") != "declared":
                    continue
                tgt = sc.section(fm["section"])
                if tgt is None:
                    continue
                a, b = item["bars"]
                c, dd = fm["bars"]
                for i in range(min(b - a, dd - c) + 1):
                    m1, m2 = sec.m_of_bar(a + i), tgt.m_of_bar(c + i)
                    if m1 is not None and m2 is not None and m1 != m2:
                        E.setdefault((m1, m2), 1.0 if (item.get("op") in (None, "restate")) else 0.5)
        # W2604（セクションの中の、計画に無いほぼ同じ小節の対）
        ratio_lim = float(self.cfg.get("w2604_ratio", 0.5))
        for sec in sc.sections:
            ms = [m for m in sec.measure_ms if self._features(m)["mel"] or self._features(m)["rhy"]]
            pairs = [(x, y) for i, x in enumerate(ms) for y in ms[i + 1:]
                     if (x, y) not in E and (y, x) not in E]
            if len(pairs) < 3:
                continue
            hi = [(x, y) for x, y in pairs if self.sim(x, y) > 0.95]
            if len(hi) >= 2 and len(hi) / len(pairs) > ratio_lim:
                self.add("W2604", f"セクション {sec.id} の中で、ほぼ同じ小節の対（類似度 > 0.95）が {len(hi)}/{len(pairs)} あります",
                         section=sec.id, bar=1)
        # I2605・W2606（期待の行列との相関）
        cells = [(k, v) for k, v in E.items()]
        if len(cells) >= 3 and len({v for _, v in cells}) > 1:
            xs = [self.sim(a, b) for (a, b), _ in cells]
            ys = [v for _, v in cells]
            rho = _pearson(xs, ys)
            self.stats["rho"] = round(rho, 3) if rho is not None else None
            if rho is not None:
                self.add("I2605", f"類似度行列 S と期待の行列 E の相関 ρ = {rho:.2f}（{len(cells)} 対）",
                         evidence={"rho": round(rho, 3), "cells": len(cells)})
                if rho < th_rho:
                    self.add("W2606", f"類似度行列と期待の行列の相関 ρ = {rho:.2f} が θ_ρ={th_rho} 未満です"
                                      f"（プランの関係と実際の音が合っていません）", evidence={"rho": round(rho, 3)})
        # I2611（推定した関係）。宣言した関係（derive・restate・vary）の連なりでつながる対は宣言済みとみなす（README D-97）
        parent = {s.id: s.id for s in sc.sections}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for ps in self.plan.get("sections", []):
            sid = ps.get("id")
            if sid not in parent:
                continue
            d = ps.get("derived")
            links = [d["from"]] if d and d.get("from") in parent else []
            links += [r["target"] for r in ps.get("relations", []) or []
                      if r.get("kind") in ("restate", "vary") and r.get("target") in parent and not r.get("invalid")]
            for t in links:
                parent[find(sid)] = find(t)
        shape = {s.id: tuple((sc.measure(m).ts, sc.measure(m).len) for m in s.measure_ms) for s in sc.sections}
        inferred = []
        for i, x in enumerate(sc.sections):
            for y in sc.sections[i + 1:]:
                if shape[x.id] != shape[y.id] or frozenset((x.id, y.id)) in declared_pairs:
                    continue
                if find(x.id) == find(y.id):
                    continue
                pairs = list(zip(x.measure_ms, y.measure_ms))
                avg = sum(self.sim(a, b) for a, b in pairs) / len(pairs)
                ident = all(self.identical(a, b) for a, b in pairs)
                ent = {"a": x.id, "b": y.id, "avg": round(avg, 3), "identical": ident}
                inferred.append(ent)
                if ident:
                    continue  # 完全コピーは I2801（ARR）が出す（§29.6: I2801 を優先して1件にする）
                if avg >= th_rep:
                    self.add("I2611", f"セクション {y.id} は {x.id} とよく似ています（平均の類似度 {avg:.2f}）。"
                                      f"relate=restate:{x.id} か derive={x.id} を書くことを検討してください",
                             section=y.id, bar=1, evidence=ent)
        self.stats["similarity"] = {"declared": results, "undeclared": inferred}

    # ============================================================ S5f 編曲の計画
    def arrangement(self):
        from .arrangement import arrangement_summary, pos_label
        sc = self.sc
        summ = arrangement_summary(sc)
        by_sec = {s["id"]: s for s in summ["sections"]}
        form_arr = (self.plan.get("form") or {}).get("arr", "loose")
        tol = F(self.cfg.get("kime_tol", 0))
        report = []
        for ps in self.plan.get("sections", []):
            sec = sc.section(ps.get("id"))
            if sec is None or not ps.get("has_plan"):
                continue
            ap = ps.get("arrangement") or {}
            strict = (ap.get("arr") or form_arr) == "strict"
            evs = [ev for ev in sc.arrangement if ev.section == sec.id]
            matched = set()
            ent = {"section": sec.id, "planned": [], "actual": [pos_label(sc, ev.start)["label"] + f" {ev.kind}" for ev in evs],
                   "matched": []}
            fill = ap.get("fill")
            if fill == "none":
                for ev in evs:
                    if ev.kind == "fill":
                        matched.add(id(ev))
                        self.add("W2815", f"fill=none と計画したセクション {sec.id} に fill があります"
                                          f"（{pos_label(sc, ev.start)['label']}）", self.tl.abs(ev.start), section=sec.id,
                                 hint="arr: 行の fill を消すか、plan: の fill=none を外してください")
            elif fill:
                n = sec.n_bars
                bars = [n] if fill == "end" else (sorted({max(1, n // 2), n}) if fill == "half" else list(fill))
                for b in bars:
                    bt = self.bar_t(sec, b)
                    hit = [ev for ev in evs if ev.kind == "fill" and bt and
                           self.tl.abs(ev.start) < bt[1] and self.tl.abs(ev.end or ev.start) > bt[0] - F(0)
                           and (self.tl.abs(ev.start) >= bt[0] or self.tl.abs(ev.end) > bt[0])]
                    ent["planned"].append(f"fill@{b}")
                    if hit:
                        matched.update(id(x) for x in hit)
                        ent["matched"].append(f"fill@{b}")
                    else:
                        self.add("W2810", f"計画した fill（{b} 小節目）がありません（plan の fill={fill if isinstance(fill, str) else ','.join(map(str, fill))}）",
                                 section=sec.id, bar=b, hint=f"arr: 行に「{b}.1 fill」を足すか、plan の fill= を直してください")
            for k in ap.get("kime", []) or []:
                t = self.tl.abs((k["pos"][0], F(k["pos"][1])))
                hit = [ev for ev in evs if ev.kind == "kime" and abs(self.tl.abs(ev.start) - t) <= tol]
                ent["planned"].append(f"kime@{k['text']}")
                if hit:
                    matched.update(id(x) for x in hit)
                    ent["matched"].append(f"kime@{k['text']}")
                else:
                    self.add("W2810", f"計画した kime がありません（plan の kime={k['text']}）", t, section=sec.id,
                             hint=f"arr: 行に「{k['text']} kime」を足すか、plan の kime= から外してください")
            for dp in ap.get("drop", []) or []:
                a0 = self.tl.abs((dp["start"][0], F(dp["start"][1])))
                a1 = self.tl.abs((dp["end"][0], F(dp["end"][1])))
                want = set(dp["tracks"])
                ent["planned"].append(f"drop {dp['text']}")
                best, best_ov = None, 0.0
                for ev in evs:
                    if ev.kind != "drop":
                        continue
                    e0, e1 = self.tl.abs(ev.start), self.tl.abs(ev.end)
                    ov = max(F(0), min(a1, e1) - max(a0, e0)) / (a1 - a0) if a1 > a0 else 0
                    if set(ev.tracks or []) == want and ov >= F(1, 2):
                        best, best_ov = ev, 1.0
                        break
                    if (ov > 0 or set(ev.tracks or []) & want) and (best is None or ov > best_ov):
                        best, best_ov = ev, float(ov)
                if best is not None and set(best.tracks or []) == want and best_ov >= 0.5:
                    matched.add(id(best))
                    ent["matched"].append(f"drop {dp['text']}")
                elif best is not None:
                    matched.add(id(best))
                    diff = []
                    if set(best.tracks or []) != want:
                        diff.append(f"トラックが {','.join(best.tracks or [])}（計画は {','.join(sorted(want))}）")
                    if best_ov < 0.5:
                        diff.append(f"区間の重なりが計画の {best_ov:.0%}")
                    self.add("W2812", f"drop は見つかりましたが計画と違います: {'、'.join(diff)}（plan の drop={dp['text']}）",
                             self.tl.abs(best.start), section=sec.id)
                else:
                    self.add("W2810", f"計画した drop がありません（plan の drop={dp['text']}）", a0, section=sec.id,
                             hint="arr: 行に drop を足すか、plan の drop= を直してください")
            tex = ap.get("texture")
            if tex and sec.id in by_sec:
                ns = by_sec[sec.id]["n_sounding"]
                if not tex[0] <= ns <= tex[1]:
                    self.add("W2813", f"セクション {sec.id} の発音トラック数 {ns} が texture={tex[0]}-{tex[1]} の外です",
                             section=sec.id, bar=1, evidence={"n_sounding": ns, "texture": tex})
            for ev in evs:
                if id(ev) in matched:
                    continue
                code = "W2811" if strict else "I2811"
                self.add(code, f"計画に無い {ev.kind} があります（{pos_label(sc, ev.start)['label']}）",
                         self.tl.abs(ev.start), section=sec.id,
                         hint="plan: に書き足すか、arr: 行から外してください" if strict else None)
            report.append(ent)
        if any(ps.get("has_arrangement_plan") for ps in self.plan.get("sections", [])):
            self.add("I2814", f"編曲の照合: 計画 {sum(len(e['planned']) for e in report)} 件、一致 "
                              f"{sum(len(e['matched']) for e in report)} 件", evidence={"sections": report})
        self.stats["arrangement"] = report


# ------------------------------------------------------------------ 小道具
def _ql(x) -> str:
    """4分音符単位の長さを '7/2' の形の文字にする（v0.8 A4 の表示用）。"""
    x = Fraction(x)
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def _retag(n, vid):
    from dataclasses import replace
    return replace(n, voice=vid)


def _common_prefix(a, b) -> int:
    i = 0
    while i < len(a) and i < len(b) and a[i] == b[i]:
        i += 1
    return i


def _lev(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def _cos_rot(a, b) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0 and nb == 0:
        return 1.0
    if na == 0 or nb == 0:
        return 0.0
    best = 0.0
    for r in range(12):
        s = sum(a[i] * b[(i + r) % 12] for i in range(12))
        best = max(best, s / (na * nb))
    return best


def _harm_sim(a, b) -> float:
    L = max(a["len"], b["len"])
    if L == 0:
        return 1.0
    grid = [F(k, 12) for k in range(int(L * 12))]

    def at(h, t):
        for s, e, rn in h:
            if s <= t < e:
                return rn
        return None

    same = sum(1 for t in grid if at(a["harm"], t) is not None and at(a["harm"], t) == at(b["harm"], t))
    return same / len(grid) if grid else 1.0


def _pearson(x, y) -> Optional[float]:
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sx = math.sqrt(sum((v - mx) ** 2 for v in x))
    sy = math.sqrt(sum((v - my) ** 2 for v in y))
    if sx == 0 or sy == 0:
        return None
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy)


register_stage(S5Form())
