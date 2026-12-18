"""S6: 素材・テクスチャの検査（v0.8 で新設。計画 E 群）。今回の範囲は E1（奏法記号の欠落）だけ。

E1（W2960）: 主旋律の声部（既定は role=melody）で、スラーの始まりも奏法記号も1つも無い小節が、
閾値（既定 12 小節、未校正）以上続く区間を出す。

数え方（依頼の裁定: IR のイベントで定義する）:
- 対象の Event は kind == "note" のもの（装飾音 grace と休符は数えない）。派生（derive=・%）の小節は、
  パーサが実体の Event を作っているので、書かれた楽譜（score.measures の順）の上でそのまま数える。
  反復（rep=・volta）は展開しない（同じ小節を2回数えない）。
- 「印のある小節」= その小節の主旋律の note のどれかが、slur_start を持つか、artic に
  ARTIC_MARKS（staccato・staccatissimo・tenuto・portato・accent・marcato）のどれかを持つ小節。
  artic に入る caesura・breath（記号行から配られる）は奏法記号に数えない。
  装飾（orns: trill・mordent など）は既定では数えない（プロファイルの s6.count_ornaments で切り替え。D-806）。
- 主旋律の note が1つも無い小節（休み）は、区間を切らず、長さにも数えない（D-807）。
- 区間は声部ごとに数える。声部が複数あれば（協奏曲の rh と v1 など）、それぞれに出す。

古典派モード（mode: classical）・level=full のときだけ動く（engine 側で判定）。
"""
from __future__ import annotations

from typing import List, Optional

from ..diagnostics import DiagBag, Diagnostic

ARTIC_MARKS = {"staccato", "staccatissimo", "tenuto", "portato", "accent", "marcato"}
DEFAULT_S6 = {
    "status": "uncalibrated",
    "articulation_gap_bars": 12,
    "count_ornaments": False,
    "articulation_roles": ["melody"],
}


def s6_config(profile: dict) -> dict:
    cfg = dict(DEFAULT_S6)
    cfg.update((profile or {}).get("s6", {}) or {})
    return cfg


def note_is_marked(e, count_ornaments: bool = False) -> bool:
    if e.slur_start:
        return True
    if set(e.artic) & ARTIC_MARKS:
        return True
    return bool(count_ornaments and e.orns)


def bar_state(score, voice, m: int, count_ornaments: bool = False) -> Optional[bool]:
    """True = 印あり、False = 音はあるが印なし、None = 主旋律の note が無い（休み）。"""
    notes = [e for e in score.events_in(voice, m) if e.kind == "note"]
    if not notes:
        return None
    return any(note_is_marked(e, count_ornaments) for e in notes)


def unmarked_runs(score, voice, count_ornaments: bool = False) -> List[dict]:
    """印の無い区間の一覧。各要素は {"ms": [m, …]}（休みの小節は含めない）。"""
    runs: List[dict] = []
    cur: List[int] = []
    for ms in score.measures:
        st = bar_state(score, voice, ms.m, count_ornaments)
        if st is None:
            continue
        if st:
            if cur:
                runs.append({"ms": cur})
            cur = []
        else:
            cur.append(ms.m)
    if cur:
        runs.append({"ms": cur})
    return runs


def run_s6(ctx) -> List[Diagnostic]:
    sc = ctx.score
    cfg = s6_config(ctx.profile)
    gap = int(cfg.get("articulation_gap_bars", 12))
    roles = set(cfg.get("articulation_roles") or ["melody"])
    count_orn = bool(cfg.get("count_ornaments", False))
    bag = DiagBag()
    stats = {"status": cfg.get("status", "uncalibrated"), "threshold_bars": gap, "voices": {}}
    for part, v in sc.voices():
        if part.percussion or v.role not in roles:
            continue
        runs = unmarked_runs(sc, v, count_orn)
        marked = sum(1 for ms in sc.measures if bar_state(sc, v, ms.m, count_orn))
        longest = max((len(r["ms"]) for r in runs), default=0)
        stats["voices"][v.id] = {"marked_bars": marked, "longest_unmarked_run": longest}
        for r in runs:
            n = len(r["ms"])
            if n < gap:
                continue
            a, b = sc.measure(r["ms"][0]), sc.measure(r["ms"][-1])
            bag.add("W2960",
                    f"声部 {v.id} は {a.section}:{a.bar} から {b.section}:{b.bar} まで、音のある {n} 小節に"
                    f"スラーも奏法記号（スタッカート・テヌート・アクセントなど）もありません"
                    f"（閾値 {gap} 小節、未校正）",
                    section=a.section, bar=a.bar, m=a.m, number=a.number, track=v.id,
                    evidence={"bars": n, "from": {"section": a.section, "bar": a.bar, "m": a.m},
                              "to": {"section": b.section, "bar": b.bar, "m": b.m},
                              "threshold_bars": gap, "count_ornaments": count_orn,
                              "status": cfg.get("status", "uncalibrated")},
                    hint="フレーズや動機の単位のスラー、様式の拍のアクセント、乾かせたい所のスタッカートを"
                         "書いてください（philosophy §6「奏法の記号」）")
    ctx.stats["S6"] = stats
    return bag.items
