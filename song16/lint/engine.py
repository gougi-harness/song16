"""検証器（lint）の枠組み。lint 仕様 §10・§20・§21。

段（stage）の定義（README「段の定義」）:
  S1 構文            … パーサが出す構文系の診断（E1600 など）
  S2 記譜の完全性    … 小節の合計、タイ・スラー・連符・反復の整合、記号行、harm の有無など
  S3 機械的検証      … 分野20（物理・演奏可能性）と楽器の音域
  S4 様式            … 分野21–23（和声・声部進行・旋律）と分野25（調）。v0.3 で実装
  S5 形式・終止・フレーズ・動機・派生と類似度・編曲の計画（分野24・26・27・28）… v0.5 で実装（第III部 §29）
  ARR 編曲           … 編曲イベント（fill・kime・drop）のまとめと、完全コピーの検出。v0.3 で追加
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from ..diagnostics import CODES, DiagBag, Diagnostic, stage_of
from ..parser import ParseResult
from ..views import TempoMap, Unfolded, tempo_map, unfold

LINT_VERSION = "1.0.0-stage1.0"
PROFILE_DIR = os.path.join(os.path.dirname(__file__), "profiles")


# v1.0 B3（02a §3.2）: 規則ごとの適用範囲。ここに無い規則はすべての kind に掛かる
APPLIES_TO = {
    "E2010": ("keyboard",), "W2011": ("keyboard",), "E2012": ("keyboard",), "W2014": ("keyboard",),  # 手の幅・同時打鍵
    "W2013": ("keyboard",),  # 手の交差
    "W2024": ("keyboard",),  # 低音域の狭い音程（パートの中）。合奏全体は W2025（lint/ensemble.py）
    "E2020": ("keyboard",), "W2021": ("keyboard",),  # 跳躍の時間（手の移動の表）
    "E2022": ("keyboard",),  # 同じ音の打ち直し（鍵盤の機構）
    "W2023": ("keyboard",),  # 1秒あたりの打鍵数
    "W2002": ("keyboard",),  # 時代のピアノの音域（弦は range= か kind の既定の音域。W2053）
}


def _apply_kind_scope(ctx, tmp, out):
    """tmp の所見のうち、適用範囲の外の kind のパートのものを out に入れず、ctx.stats["S3"]["kind_suppressed"] に
    全件を残す（消えた所見を検証者が数えられるように）。トラックの分からない所見は残す。"""
    from ..parts import part_kind
    sc = ctx.score
    for d in tmp.items:
        scope = APPLIES_TO.get(d.code)
        tr = d.where.get("track")
        part = None
        if scope and tr:
            v = sc.voice(tr)
            part = sc.part(v.part) if v is not None else None
        kind = part_kind(part) if part is not None else None
        if scope and kind is not None and kind not in scope:
            st = ctx.stats.setdefault("S3", {}).setdefault("kind_suppressed", [])
            st.append({"code": d.code, "track": tr, "part": part.id, "kind": kind,
                       "section": d.where.get("section"), "bar": d.where.get("bar"), "beat": d.where.get("beat"),
                       "message": d.message})
            continue
        out.items.append(d)


def load_profile(name: str) -> dict:
    path = os.path.join(PROFILE_DIR, f"{name}.json")
    if not os.path.exists(path):
        path = os.path.join(PROFILE_DIR, "beethoven_early.json")
    with open(path, encoding="utf-8") as fh:
        prof = json.load(fh)
    base = prof.get("extends")
    if base:
        parent = load_profile(base)
        parent.update({k: v for k, v in prof.items() if k != "extends"})
        prof = parent
    return prof


@dataclass
class LintContext:
    pr: ParseResult
    profile: dict
    level: str
    unf: Optional[Unfolded] = None
    tmap: Optional[TempoMap] = None
    plan: Optional[dict] = None  # PlanIR（§12）。S4（W2503・フレーズ）と S5 で使う
    only_sections: Optional[set] = None
    stats: Dict[str, object] = field(default_factory=dict)
    extra_skipped: List[dict] = field(default_factory=list)
    s4_analysis: Optional[object] = None  # S4 の前計算（S5 が使い回す。§32.1）
    s4_blocked: set = field(default_factory=set)  # E2119 の出たセクション
    s4_ensemble: Optional[object] = None  # v1.0: 合奏の骨格（lint/ensemble.py。合奏の楽譜だけ）

    @property
    def score(self):
        return self.pr.score

    def ensure_views(self):
        if self.unf is None:
            self.unf = unfold(self.score)
        if self.tmap is None:
            self.tmap = tempo_map(self.score, self.unf)


@dataclass
class RuleSpec:
    code: str
    stage: str
    fn: Callable
    needs: tuple = ()
    levels: tuple = ("full", "basic")


RULES: List[RuleSpec] = []


def rule(code: str, stage: str, needs=(), levels=("full", "basic")):
    def deco(fn):
        RULES.append(RuleSpec(code, stage, fn, tuple(needs), tuple(levels)))
        return fn
    return deco


class StageInterface:
    """S4・S5 の実装が従うインターフェース。

    run(ctx) は Diagnostic の列を返す。implemented=False の段は lint の出力の skipped_rules に載る。
    """
    stage: str = "S?"
    implemented: bool = False
    codes: tuple = ()
    needs: tuple = ()

    def run(self, ctx: LintContext) -> List[Diagnostic]:  # pragma: no cover - インターフェース
        raise NotImplementedError


STAGES: Dict[str, StageInterface] = {}


def register_stage(obj: StageInterface):
    STAGES[obj.stage] = obj
    return obj


@dataclass
class LintReport:
    version: str
    profile: str
    level: str
    plan: str
    passed: bool
    diagnostics: List[Diagnostic]
    sections: List[dict]
    skipped_rules: List[dict]
    skipped: Optional[str]
    feedback_text: Dict[str, str]
    elapsed_ms: int
    stats: Dict[str, object] = field(default_factory=dict)
    arrangement: Optional[dict] = None
    profile_status: str = "uncalibrated"

    def to_dict(self) -> dict:
        return {"version": self.version, "profile": self.profile, "profile_status": self.profile_status,
                "level": self.level, "plan": self.plan, "passed": self.passed, "skipped": self.skipped,
                "sections": self.sections, "skipped_rules": self.skipped_rules,
                "feedback_text": self.feedback_text, "stats": self.stats,
                "arrangement": self.arrangement, "elapsed_ms": self.elapsed_ms}


def apply_budgets(score, diags: List[Diagnostic], profile: dict, stages=("S4",)) -> Dict[str, dict]:
    """予算（lint 仕様 §10.3）。予算内の所見は info に格下げし、超えた分で得点を出す。

    - 予算 b は「8小節あたりの件数」。セクションの許容件数は b × L / 8（L はセクションの小節数）。
    - 厳格文脈（meta["strict"]）の所見は予算を使わず、そのまま超過に数える。
    - 得点 S = Σ w × 超過件数。w は規則の重み（導音・7音の外声は ×1.5）。
    - プロファイルが未校正の間は、得点を報告するだけで合否には使わない（README D-70）。
    """
    import math
    from ..diagnostics import weight_of
    cfg = profile.get("s4", {})
    budgets = cfg.get("budgets", {})
    groups: Dict[Tuple[str, str], List[Diagnostic]] = {}
    for d in diags:
        if d.stage not in stages or d.severity != "warning" or d.meta.get("downgraded"):
            continue
        sec = d.where.get("section")
        groups.setdefault((sec, d.meta.get("bkey", d.code)), []).append(d)
    scores: Dict[str, dict] = {}
    for (sec, bkey), ds in groups.items():
        s = score.section(sec) if sec else None
        L = len(s.measure_ms) if s else 8
        b = budgets.get(bkey, budgets.get(bkey.split(".")[0], 0))
        allow = b * L / 8
        ds.sort(key=lambda d: d.meta.get("t", 0))
        free = math.floor(allow + 1e-9)
        used = 0
        n_non = n_strict = 0
        for d in ds:
            if d.meta.get("strict"):
                n_strict += 1
                d.meta["budget"] = {"budget_per_8": b, "allowance": round(allow, 3), "strict": True}
                continue
            n_non += 1
            if used < free:
                used += 1
                d.sev = "info"
                d.meta["budget"] = {"budget_per_8": b, "allowance": round(allow, 3), "within": True}
            else:
                d.meta["budget"] = {"budget_per_8": b, "allowance": round(allow, 3), "within": False}
        excess = max(0.0, n_non - allow) + n_strict
        w = weight_of(bkey.split(".")[0]) * (1.5 if bkey.endswith(".outer") else 1.0)
        ent = scores.setdefault(sec, {"score": 0.0, "rules": {}})
        ent["score"] += w * excess
        if excess:
            ent["rules"][bkey] = round(w * excess, 3)
    for d in diags:
        if "budget" in d.meta:
            d.evidence = dict(d.evidence or {})
            d.evidence["budget"] = d.meta["budget"]
    return scores


def run_lint(pr: ParseResult, level: Optional[str] = None, plan: Optional[dict] = None,
             only_sections: Optional[Iterable[str]] = None) -> LintReport:
    from . import s3_physical  # noqa: F401  （規則の登録）
    from . import s4_harmony, s5_form  # noqa: F401
    from .arrangement import arrangement_summary, arrangement_diagnostics
    from .feedback import build_feedback

    t0 = time.time()
    level = level or pr.lint_opts.get("level", "full")
    prof_name = pr.lint_opts.get("profile", "beethoven_early")
    profile = load_profile(prof_name)
    extra = DiagBag()
    # 第III部 §31.3: ファイル内のプランを正とする。外部のプランは、ファイルにプランが無いときだけ使う
    file_plan = getattr(pr.score, "plan", None)
    if file_plan is not None:
        if plan is not None:
            extra.add("I1890", "ファイル内にプランがあるため、外部のプラン（--plan）を無視しました")
        plan = file_plan
    ctx = LintContext(pr, profile, level, plan=plan,
                      only_sections=set(only_sections) if only_sections else None)
    diags: List[Diagnostic] = [d for d in pr.diags.items]  # S1・S2・E1618（パーサ由来）
    skipped_rules: List[dict] = []
    skipped = None
    def run_rules(stage):
        for rs in RULES:
            if rs.stage != stage or level not in rs.levels:
                continue
            try:
                if stage == "S3" and pr.mode == "classical" and ctx.profile.get("s3_kind_scope", True):
                    # v1.0 B3: 規則の適用範囲（kind）。古典派モードだけ（default モードの楽譜は変えない。D-1008）
                    tmp = DiagBag()
                    rs.fn(ctx, tmp)
                    _apply_kind_scope(ctx, tmp, extra)
                else:
                    rs.fn(ctx, extra)
            except Exception as exc:  # 規則の不具合で全体を止めない
                skipped_rules.append({"rule": rs.code, "reason": f"internal_error: {exc!r}"})

    arrangement = None
    if level == "off":
        skipped = "level_off"
    else:
        run_rules("S2")  # lint 側で判定する S2（E2100）は、パースエラーがあっても動かす
    if level != "off" and pr.diags.has_errors(stages={"S1", "S2"}):
        skipped = "parse_errors"
    elif level != "off":
        run_rules("S3")
        for st in ("S4", "S5"):
            obj = STAGES.get(st)
            if st == "S5" and obj is not None and obj.implemented:
                # S5 はプランがあるときだけ動く。level=basic（default モードの既定）では S5b・S5f だけ（§29.1）
                if plan is None:
                    skipped_rules.append({"stage": st, "reason": "no_plan"})
                    continue
                try:
                    extra.extend(obj.run(ctx))
                except Exception as exc:  # 段の不具合で全体を止めない
                    skipped_rules.append({"stage": st, "reason": f"internal_error: {exc!r}"})
                continue
            if obj is None or not obj.implemented or level != "full":
                skipped_rules.append({"stage": st, "codes": list(obj.codes) if obj else [],
                                      "reason": "not_implemented" if (obj is None or not obj.implemented)
                                      else "level"})
                continue
            missing = [n for n in obj.needs if n == "plan" and plan is None]
            if missing:
                extra.add("W2901", f"{st} は入力 {missing} が無いため飛ばしました")
                skipped_rules.append({"stage": st, "reason": f"missing:{missing}"})
                continue
            try:
                extra.extend(obj.run(ctx))
            except Exception as exc:  # 段の不具合で全体を止めない
                skipped_rules.append({"stage": st, "reason": f"internal_error: {exc!r}"})
        # v0.8 E1: S6 素材・テクスチャ（奏法記号の欠落、W2960）。古典派モード・level=full だけ。
        # プランは要らない。STAGES には登録しない（S4・S5 の段の枠と、その skipped_rules の形を変えないため。D-805）
        if level == "full" and pr.mode == "classical":
            try:
                from .s6_material import run_s6
                extra.extend(run_s6(ctx))
            except Exception as exc:  # 規則の不具合で全体を止めない
                skipped_rules.append({"rule": "W2960", "reason": f"internal_error: {exc!r}"})
            # v0.9 V1・M3・M1: テクスチャの地図・図形・トピック（W2961〜W2965）。失敗しても他を巻き込まない
            try:
                from .s6_texture import run_texture
                extra.extend(run_texture(ctx))
            except Exception as exc:  # 規則の不具合で全体を止めない
                skipped_rules.append({"rule": "S6.texture", "reason": f"internal_error: {exc!r}"})
        # v1.0 M2b: 編曲の照合（borrow・relate=arrange を書いた楽譜だけ）
        if level == "full" and (getattr(pr.score, "borrows", None) or getattr(pr.score, "sources", None)):
            try:
                from .s5_arrange import run_arrange
                extra.extend(run_arrange(ctx))
            except Exception as exc:  # 規則の不具合で全体を止めない
                skipped_rules.append({"rule": "W2470", "reason": f"internal_error: {exc!r}"})
        skipped_rules.extend(ctx.extra_skipped)
        try:
            arrangement = arrangement_summary(pr.score)
            arr_diags = arrangement_diagnostics(pr.score, arrangement, pr.mode)
            if plan is not None:
                arr_diags = _filter_arr_with_plan(pr.score, plan, arr_diags)
            extra.extend(arr_diags)
        except Exception as exc:  # pragma: no cover - 防御
            skipped_rules.append({"stage": "ARR", "reason": f"internal_error: {exc!r}"})
    if pr.mode != "classical":
        # default モード（ポップス・1.5 互換）では S3 の所見を情報に格下げし、従来の合否を変えない
        for d in extra.items:
            if d.stage == "S3":
                d.sev = "info"
        for d in diags:
            if d.stage == "S3":
                d.sev = "info"
    diags += extra.items
    scores = apply_budgets(pr.score, diags, profile) if level == "full" else {}
    s_max = profile.get("s4", {}).get("s_max")
    status = profile.get("status", "uncalibrated")
    if ctx.only_sections:
        diags = [d for d in diags if d.where.get("section") in ctx.only_sections
                 or d.where.get("section") is None]
    sections = []
    for s in pr.score.sections:
        ds = [d for d in diags if d.where.get("section") == s.id]
        sections.append({"id": s.id, "m": [s.measure_ms[0], s.measure_ms[-1]],
                         "passed": not any(d.severity == "error" for d in ds),
                         "errors": sum(d.severity == "error" for d in ds),
                         "warnings": sum(d.severity == "warning" for d in ds),
                         "score": round(scores[s.id]["score"], 3) if s.id in scores else (0.0 if level == "full" else None),
                         "score_rules": scores.get(s.id, {}).get("rules", {}),
                         "s_max": s_max if level == "full" else None,
                         "score_gate": "report_only" if status != "calibrated" else "enforced"})
        if status == "calibrated" and level == "full" and s.id in scores and s_max is not None \
                and scores[s.id]["score"] > s_max:
            sections[-1]["passed"] = False
    passed = skipped not in ("parse_errors",) and not any(d.severity == "error" for d in diags) \
        and all(sec["passed"] for sec in sections)
    fb = build_feedback(pr.score, diags)
    return LintReport(LINT_VERSION, prof_name, level, "present" if plan else "absent", passed,
                      diags, sections, skipped_rules, skipped, fb, int((time.time() - t0) * 1000),
                      stats=ctx.stats, arrangement=arrangement, profile_status=status)


def _filter_arr_with_plan(score, plan: dict, diags: List[Diagnostic]) -> List[Diagnostic]:
    """プランがあるときの ARR の所見の調整（第III部 §26.3・§30.2）。

    - 宣言した派生（derive）の組の I2801（完全コピー）は出さない（パーサが I1813 を出している）
    - どこかのセクションに編曲の計画（fill=・kime=・drop=・texture=）があれば I2800 は出さない
    """
    derived = set()
    for s in score.sections:
        if s.derived and s.derived.get("ok"):
            derived.add(frozenset((s.id, s.derived["from"])))
    any_arr_plan = any(ps.get("has_arrangement_plan") for ps in plan.get("sections", []) or [])
    out = []
    for d in diags:
        if d.code == "I2800" and any_arr_plan:
            continue
        if d.code == "I2801":
            m = re.search(r"セクション (\S+) の書かれた音符は、セクション (\S+) と", d.message)
            if m and frozenset((m.group(1), m.group(2))) in derived:
                continue
        out.append(d)
    return out
