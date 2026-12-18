"""診断の簡潔版 brief（v0.8、計画 D1・設計 02b §2.2）。

dry_run() の結果（dict）だけから、約25行の文字列を作る。dry_run の結果そのものは変えない
（JSON の全体は `dryrun --full` で今までどおり得られる）。

形:
  === song16 brief  NAME  56小節 106.3秒  E:0 W:2 I:40 ===
  [判定] 合格（警告あり）  次の1手: S4 様式 → D セクション [rh]
  [形式] sonata: P TR S C D R S C CO（型に一致）
  --- 形式・終止・動機（S5） 2コード 3件
   W2422  × 2  S:1, D:1             型の調の関係に合わない   → plan: key= か …
  ...
  （残り 12件: W2206×8, W2024×4 は brief --all で）
  書き直す範囲: セクション D の rh, lh の行

並べ方（02b §2.2 の 3）: (1) E を持つ段を先に、(2) 段の順（S1・S2 → S5 → S4 → S3 → S6 → ARR → PERF）、
(3) 段の中はコードごとの「件数 × 重み」の大きい順。行の予算を超えた分は、最後の1行に件数だけを書く。
02b §2.2 のうち、前回比（.song16/last.json）と keep: の宣言は今回の範囲の外（README D-809）。
"""
from __future__ import annotations

from typing import Dict, List, Optional

from .diagnostics import CODES, weight_of

STAGE_ORDER = ["S0", "S1", "S2", "S5", "S4", "S3", "S6", "ARR", "PERF"]
STAGE_LABEL = {"S0": "入力（S0）", "S1": "構文（S1）", "S2": "記譜の完全性（S2）", "S5": "形式・終止・動機（S5）",
               "S4": "和声・声部進行・旋律（S4）", "S3": "物理・演奏可能性（S3）", "S6": "素材・テクスチャ（S6）",
               "ARR": "編曲（ARR）", "PERF": "演奏（PERF）"}
DEFAULT_MAX_LINES = 25
MAX_LOCS = 3
DESC_WIDTH = 34
HINT_WIDTH = 36


def _short(text: Optional[str], width: int) -> str:
    t = " ".join((text or "").split())
    return t if len(t) <= width else t[:width - 1] + "…"


def _bars_to_ranges(bars: List[int]) -> List[str]:
    bs = sorted(set(bars))
    out: List[str] = []
    i = 0
    while i < len(bs):
        j = i
        while j + 1 < len(bs) and bs[j + 1] == bs[j] + 1:
            j += 1
        out.append(str(bs[i]) if i == j else f"{bs[i]}-{bs[j]}")
        i = j + 1
    return out


def bundle_locations(diags: List[dict], max_locs: int = MAX_LOCS) -> str:
    """位置を束ねる。同じセクションの連続する小節は範囲（D:1-7）に、max_locs を超えたら「ほか」。"""
    by_sec: Dict[str, List[int]] = {}
    order: List[str] = []
    no_bar: List[str] = []
    for d in diags:
        w = d.get("where") or {}
        sec = w.get("section")
        bar = w.get("bar")
        if sec is None:
            if "（全体）" not in no_bar:
                no_bar.append("（全体）")
            continue
        if sec not in by_sec:
            by_sec[sec] = []
            order.append(sec)
        if isinstance(bar, int):
            by_sec[sec].append(bar)
    items: List[str] = []
    for sec in order:
        rs = _bars_to_ranges(by_sec[sec])
        if rs:
            items += [f"{sec}:{r}" for r in rs]
        else:
            items.append(sec)
    items += no_bar
    if len(items) > max_locs:
        return ", ".join(items[:max_locs]) + " ほか"
    return ", ".join(items)


def _all_findings(result: dict) -> List[dict]:
    ds = list(result.get("diagnostics") or [])
    perf = result.get("perf") or {}
    ds += list(perf.get("findings") or [])
    return ds


def _entries(ds: List[dict], code_filter: Optional[str] = None) -> List[dict]:
    by_code: Dict[str, List[dict]] = {}
    for d in ds:
        if d.get("severity") not in ("error", "warning"):
            continue
        if code_filter and d.get("code") != code_filter:
            continue
        by_code.setdefault(d["code"], []).append(d)
    ents = []
    for code, items in by_code.items():
        # 位置は楽譜の順（where.m、無ければ小節番号）に並べる。最初の位置が「次の1手」になる
        items = sorted(items, key=lambda x: ((x.get("where") or {}).get("m") or 10 ** 9,
                                             (x.get("where") or {}).get("bar") or 0))
        stage = items[0].get("stage") or CODES.get(code, ("S?",))[0]
        sev = "error" if any(x.get("severity") == "error" for x in items) else "warning"
        ents.append({"code": code, "stage": stage, "sev": sev, "items": items,
                     "rank": len(items) * weight_of(code)})
    st_idx = {s: i for i, s in enumerate(STAGE_ORDER)}
    stage_has_e = {e["stage"] for e in ents if e["sev"] == "error"}
    ents.sort(key=lambda e: (0 if e["stage"] in stage_has_e else 1, st_idx.get(e["stage"], 99),
                             0 if e["sev"] == "error" else 1, -e["rank"], e["code"]))
    return ents


def _entry_line(e: dict, all_locs: bool = False) -> str:
    items = e["items"]
    desc = CODES.get(e["code"], ("", items[0].get("message", ""), 0))[1] or items[0].get("message", "")
    hint = next((x.get("hint") for x in items if x.get("hint")), None)
    locs = bundle_locations(items, max_locs=10 ** 6 if all_locs else MAX_LOCS)
    line = f" {e['code']:<6} ×{len(items):>3}  {locs:<20} {_short(desc, DESC_WIDTH)}"
    if hint:
        line += f"  → {_short(hint, HINT_WIDTH)}"
    return line


def _tracks_of(items: List[dict], section: str) -> List[str]:
    return sorted({(x.get("where") or {}).get("track") for x in items
                   if (x.get("where") or {}).get("section") == section and (x.get("where") or {}).get("track")})


def format_brief(result: dict, name: str = "song", max_lines: int = DEFAULT_MAX_LINES, all_lines: bool = False,
                 code: Optional[str] = None) -> str:
    """dry_run() の結果から brief を作る。all_lines=True で行の予算を外す（--all）。
    code を渡すと、そのコードだけを全位置で出す（--code）。"""
    ds = _all_findings(result)
    n_e = sum(1 for d in ds if d.get("severity") == "error")
    n_w = sum(1 for d in ds if d.get("severity") == "warning")
    n_i = sum(1 for d in ds if d.get("severity") == "info")
    summ = result.get("summary") or {}
    meas = summ.get("measures_written")
    dur = summ.get("duration_sec_est")
    head = f"=== song16 brief  {name}"
    if meas is not None:
        head += f"  {meas}小節"
    if dur is not None:
        head += f" {dur}秒"
    head += f"  E:{n_e} W:{n_w} I:{n_i} ==="
    lint = result.get("lint") or {}
    ents = _entries(ds, code)
    if lint.get("skipped") == "parse_errors" or not result.get("ok", False):
        verdict = "不合格"
    elif n_w:
        verdict = "合格（警告あり）"
    else:
        verdict = "合格"
    nxt = ""
    first_sec, first_tracks = None, []
    if ents:
        e0 = ents[0]
        secs = [(x.get("where") or {}).get("section") for x in e0["items"] if (x.get("where") or {}).get("section")]
        first_sec = secs[0] if secs else None
        first_tracks = _tracks_of(e0["items"], first_sec) if first_sec else []
        nxt = f"  次の1手: {e0['code']} {STAGE_LABEL.get(e0['stage'], e0['stage'])}"
        if first_sec:
            nxt += f" → {first_sec} セクション" + (f" [{', '.join(first_tracks)}]" if first_tracks else "")
    lines = [head, f"[判定] {verdict}{nxt}"]
    form = ((lint.get("stats") or {}).get("S5") or {}).get("form")
    if form:
        roles = " ".join(form.get("roles") or []) or "（なし）"
        if form.get("type") == "free":
            tag = ""
        else:
            tag = "（型に一致）" if form.get("matched") else "（型に不一致）"
        lines.append(f"[形式] {form.get('type')}: {roles}{tag}")
    elif lint.get("plan") == "absent":
        lines.append("[形式] プランなし（S5 は動いていません）")
    if lint.get("skipped") == "parse_errors":
        lines.append("[注意] 構文・記譜のエラーがあるため、S3 以降の検査は動いていません")
    # 設計アジャスト 2026-12-03 (D2): lint の抑止は隠さず brief に出す。
    # 黙って level=off にした納品が「E:0」とだけ報告される事故を防ぐ。
    if lint.get("level") not in (None, "full"):
        lines.append(f"[lint] レベルは {lint['level']} です（ファイルの lint: 宣言により一部の検査が抑止されています）")
    if lint.get("skipped_rules"):
        sr = ", ".join(str(r.get("code", r)) if isinstance(r, dict) else str(r) for r in lint["skipped_rules"])
        lines.append(f"[lint] 抑止された規則: {sr}")

    footer: List[str] = []
    if first_sec:
        if first_tracks:
            footer.append(f"書き直す範囲: セクション {first_sec} の {', '.join(first_tracks)} の行")
        else:
            footer.append(f"書き直す範囲: セクション {first_sec} の見出しと記号行")
    budget = None if (all_lines or code) else max_lines

    body: List[str] = []
    shown = set()
    cur_stage = None
    for i, e in enumerate(ents):
        block = []
        if e["stage"] != cur_stage:
            st_ents = [x for x in ents if x["stage"] == e["stage"]]
            n_items = sum(len(x["items"]) for x in st_ents)
            block.append(f"--- {STAGE_LABEL.get(e['stage'], e['stage'])} {len(st_ents)}コード {n_items}件")
        block.append(_entry_line(e, all_locs=bool(code)))
        if budget is not None:
            # 残りの行（「残り」の1行を含む）を確保して入るか
            rest_after = len(ents) - i - 1
            reserve = 1 if rest_after else 0
            if len(lines) + len(body) + len(block) + reserve + len(footer) > budget:
                break
        body += block
        shown.add(e["code"])
        if e["stage"] != cur_stage:
            cur_stage = e["stage"]
    rest = [e for e in ents if e["code"] not in shown]
    if rest:
        n_rest = sum(len(e["items"]) for e in rest)
        parts = [f"{e['code']}×{len(e['items'])}" for e in rest]
        txt = ", ".join(parts[:6]) + (", …" if len(parts) > 6 else "")
        body.append(f"（残り {n_rest}件: {txt} は brief --all で）")
    if not ents:
        body.append("警告・エラーはありません" + (f"（コード {code}）" if code else ""))
    out = lines + body + footer
    if budget is not None and len(out) > budget:
        # 防御: どの場合でも予算を超えない（ヘッダ類が長いときは、本文の末尾から削る）
        keep = max(budget - len(footer), 1)
        out = (lines + body)[:keep] + footer
        out = out[:budget]
    return "\n".join(out)
