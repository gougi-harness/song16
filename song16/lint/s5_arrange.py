"""編曲モードの照合（v1.0、M2b。設計 docs/material-layer-v09.md §7）。

文法（パーサが読む）:
  ヘッダ     source: chopin_b56 = corpus:chopin_waltz_em_b56 bars=9-24 hand=rh
  セクション  borrow rh: chopin_b56 9-16 op=copy [at=1]      # 原曲の 9–16 小節を、このセクションの at 小節目から借りる
  plan:      relate=arrange:chopin_b56[9-16>1-8]              # 原曲とこのセクションの小節の対応（宣言）

照合:
  W2470 借りた行の最上声（各発音の時点で鳴っている最も高い音。装飾音は見ない）が、原曲の最上声
        （song16.corpus.kern.skyline_tokens）と、音高（MIDI。綴りは問わない）と音価で一致しない小節
  E2471 source: の参照先が無い、コーパスに無い、使えないライセンス（PD・CC0・CC BY 系だけを許す）
  I2472 要約（借りた小節・一致した小節・原曲の左手の族の地図・権利表示）
op: copy（そのまま）／octave(+1)・octave(-1)（オクターヴ移す）／orn-strip（装飾音を省いた明記。照合は copy と同じ）。
relate=arrange: の対応と borrow の範囲が食い違えば W2470 で知らせる（宣言どうしの不一致）。
"""
from __future__ import annotations

import os
from fractions import Fraction
from typing import Dict, List, Optional

from ..diagnostics import DiagBag

F = Fraction
OK_LICENSES = ("PD", "CC0", "CC BY")


def _skyline_bar_tokens(score, voice, m) -> List[tuple]:
    """IR の1小節の最上声を (midi or None, 16分の長さ) の列にする（kern.skyline_tokens と同じ規則）。"""
    meas = score.measure(m)
    evs = [e for e in score.events_in(voice, m) if e.kind != "grace"]
    ons = sorted({e.off for e in evs})
    L = meas.len
    segs = []
    for i, on in enumerate(ons):
        nxt = ons[i + 1] if i + 1 < len(ons) else L
        snd = [e for e in evs if e.kind == "note" and e.heads and e.off <= on < e.off + e.dur]
        if not snd:
            if segs and segs[-1][0] is None:
                segs[-1][1] += nxt - on
            else:
                segs.append([None, nxt - on, on])
            continue
        top = max(snd, key=lambda e: max(h.pitch.midi for h in e.heads))
        p = max(h.pitch.midi for h in top.heads)
        if top.off != on and segs and segs[-1][0] == p:
            segs[-1][1] += nxt - on
        else:
            segs.append([p, nxt - on, on])
    return [(p, int(d * 4)) for p, d, _ in segs]


def _kern_tokens(tok_text: str) -> List[tuple]:
    from ..ir import parse_pitch
    out = []
    for t in tok_text.split():
        name, _, d = t.rstrip("~").partition(":")
        out.append((None if name == "r" else parse_pitch(name).midi, int(d)))
    return out


def _merge_rests(seq):
    out = []
    for p, d in seq:
        if out and p is None and out[-1][0] is None:
            out[-1] = (None, out[-1][1] + d)
        else:
            out.append((p, d))
    return out


def run_arrange(ctx) -> list:
    sc = ctx.score
    borrows = list(getattr(sc, "borrows", None) or [])
    arranges = [(ps["id"], a) for ps in ((ctx.plan or {}).get("sections") or []) for a in (ps.get("arrange") or [])]
    if not borrows and not arranges:
        return []
    from ..corpus import CORPUS_DIR, load_manifest
    from ..corpus.kern import read_kern, skyline_tokens
    bag = DiagBag()
    sources = getattr(sc, "sources", None) or {}
    try:
        man = {e["id"]: e for e in load_manifest().get("pieces", [])}
    except Exception:  # pragma: no cover - 防御
        man = {}
    kern_cache: Dict[str, dict] = {}

    def resolve(src_id, section, bar=1):
        src = sources.get(src_id)
        if src is None:
            bag.add("E2471", f"原曲 '{src_id}' は source: で宣言されていません", section=section, bar=bar,
                    hint="ヘッダに source: ID = corpus:コーパスの ID を書いてください")
            return None, None
        ent = man.get(src["corpus"])
        if ent is None:
            bag.add("E2471", f"source: {src_id} の参照先 corpus:{src['corpus']} はコーパスにありません", section=section,
                    bar=bar, evidence={"known": sorted(man)})
            return None, None
        lic = ent.get("license", "")
        if not any(lic.startswith(x) for x in OK_LICENSES):
            bag.add("E2471", f"原曲 {src['corpus']} のライセンス '{lic}' は編曲の素材に使えません（PD・CC0・CC BY 系だけ）",
                    section=section, bar=bar)
            return None, None
        if src["corpus"] not in kern_cache:
            with open(os.path.join(CORPUS_DIR, ent["file"]), encoding="utf-8") as fh:
                kern_cache[src["corpus"]] = read_kern(fh.read())
        return src, ent

    summary = []
    for b in borrows:
        sec = sc.section(b["section"])
        src, ent = resolve(b["source"], b["section"])
        if src is None or sec is None:
            continue
        k = kern_cache[src["corpus"]]
        kb = {x["n"]: x for x in k["bars"]}
        a0, a1 = b["bars"]
        if src.get("bars") and not (src["bars"][0] <= a0 <= a1 <= src["bars"][1]):
            bag.add("W2470", f"borrow の範囲 {a0}-{a1} が source: {b['source']} の bars={src['bars'][0]}-{src['bars'][1]} の外です",
                    section=sec.id, bar=b["at"])
        v = sc.voice(b["track"])
        shift = 0
        if b["op"].startswith("octave("):
            shift = 12 * int(b["op"][7:-1])
        matched, bad = 0, []
        for i, n in enumerate(range(a0, a1 + 1)):
            bar = b["at"] + i
            m = sec.m_of_bar(bar)
            if m is None or n not in kb or v is None:
                bad.append({"bar": bar, "source_bar": n, "reason": "セクションか原曲の外"})
                continue
            want = _merge_rests([(None if p is None else p + shift, d)
                                 for p, d in _kern_tokens(skyline_tokens(kb[n], src.get("hand", "rh")))])
            got = _merge_rests(_skyline_bar_tokens(sc, v, m))
            if want == got:
                matched += 1
            else:
                bad.append({"bar": bar, "source_bar": n, "want": _fmt(want), "got": _fmt(got)})
        for x in bad:
            if "reason" in x:
                bag.add("W2470", f"借りた旋律の {x['bar']} 小節目（原曲 {x['source_bar']} 小節目）を照合できません: {x['reason']}",
                        section=sec.id, bar=x["bar"], track=b["track"])
                continue
            bag.add("W2470", f"借りた旋律（{b['track']}、原曲 {b['source']} の {x['source_bar']} 小節目）が原曲の最上声と"
                             f"一致しません: 原曲 {x['want']} ／ 楽譜 {x['got']}",
                    section=sec.id, bar=x["bar"], track=b["track"],
                    evidence={"source": b["source"], "source_bar": x["source_bar"], "want": x["want"], "got": x["got"],
                              "op": b["op"]},
                    hint="借りた行の音高と音価を原曲に戻すか、変えた理由を README に書き borrow の範囲から外してください")
        summary.append({"section": sec.id, "track": b["track"], "source": b["source"], "bars": [a0, a1],
                        "matched": matched, "mismatched": len(bad), "op": b["op"],
                        "attribution": ent.get("attribution"), "license": ent.get("license")})
    # relate=arrange: と borrow の対応
    for sid, a in arranges:
        src, ent = resolve(a["source"], sid)
        if src is None or not a.get("bars"):
            continue
        (s0, s1), (t0, t1) = a["bars"]
        hit = [b for b in borrows if b["section"] == sid and b["source"] == a["source"]]
        if hit and not any(b["bars"] == [s0, s1] and b["at"] == t0 for b in hit):
            bag.add("W2470", f"relate=arrange:{a['source']}[{s0}-{s1}>{t0}-{t1}] と borrow の範囲が食い違っています",
                    section=sid, bar=t0)
    if summary:
        lh_map = None
        for b in summary:
            src = sources.get(b["source"])
            if src:
                try:
                    from ..corpus import load_records
                    rec = next((r for r in load_records() if r["id"] == src["corpus"]), None)
                    lh_map = rec.get("lh_section_families") if rec else None
                except Exception:  # pragma: no cover - 防御
                    lh_map = None
        tot = sum(b["matched"] + b["mismatched"] for b in summary)
        ok = sum(b["matched"] for b in summary)
        attrs = sorted({b["attribution"] for b in summary if b.get("attribution")})
        bag.add("I2472", f"編曲の照合: 借りた {tot} 小節のうち {ok} 小節が原曲の最上声と一致。権利表示: {' / '.join(attrs) or '（なし）'}",
                section=summary[0]["section"], bar=1,
                evidence={"borrows": summary, "source_lh_map": lh_map})
        ctx.stats["arrange"] = {"borrows": summary, "source_lh_map": lh_map}
    return bag.items


def _fmt(seq) -> str:
    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    return " ".join(("r" if p is None else f"{names[p % 12]}{p // 12 - 1}") + f":{d}" for p, d in seq)
