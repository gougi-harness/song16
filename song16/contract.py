"""作曲契約の検査（設計アジャスト 2026-12-03、A1–A5）。

オリジナル作曲の受入条件のうち、機械で測れるものを検査する。
lint（S1–S6）とは別の層: ここは「曲の設計が契約どおりか」を見る。

- A2 形式プラン: プランが無い曲は警告（S5 が動かない）。
- A4 対照セクション: 最高密度の40%以下で8小節以上のセクションが要る。
- A5 テンポの階段: セクション頭のテンポが末尾まで単調増加なら警告。
- A3 主題の可聴性: --theme で渡された主題（音名列）が、対象声部の実音列か
  最上声に逐語で現れる回数を数える。骨格だけの提示はここで落ちる。
- A1 クラスタ整合: --cluster の宣言（支配/対照のファイルリスト）から
  実測プロファイルを作り、作品本体の統計との逸脱を報告する。
"""
from __future__ import annotations

import json
import os
import statistics as st
from fractions import Fraction
from typing import List, Optional

from .ir import Score, parse_pitch
from .stats import compute_stats, top_line
from .views import tempo_map

F = Fraction


def _section_start_bpms(score: Score, sections: list) -> List[float]:
    tm = tempo_map(score)
    out = []
    for s in sections:
        u = F(s["start_u"]).limit_denominator(10 ** 6)
        d = tm.sec(u + 1) - tm.sec(u)
        out.append(60.0 / d if d > 0 else 0.0)
    return out


def check_contract(score: Score, cluster_path: Optional[str] = None,
                   refs_dir: Optional[str] = None, theme: Optional[str] = None) -> List[dict]:
    findings: List[dict] = []
    stt = compute_stats(score)
    secs = stt["sections"]

    def add(level, code, msg):
        findings.append({"level": level, "code": code, "message": msg})

    # A2 形式プラン
    if score.plan is None:
        add("WARN", "A2", "形式プランがありません（S5 は動きません）。オリジナル作曲ではプラン宣言が必須です")
    else:
        add("OK", "A2", "形式プランがあります")

    # A4 対照セクション
    contrast = None
    if secs:
        maxdens = max(s["density"] for s in secs)
        for s in secs:
            if s["bars"] >= 8 and s["density"] <= 0.4 * maxdens:
                contrast = s
                break
        if contrast is not None:
            add("OK", "A4", f"対照セクション {contrast['id']}（{contrast['bars']}小節・密度 {contrast['density']}、最高密度 {maxdens} の40%以下）")
        else:
            add("WARN", "A4", f"対照セクションがありません（最高密度 {maxdens} の40%以下で8小節以上のセクションが必要）")

    # A5 テンポの階段
    if len(secs) >= 4:
        bpms = _section_start_bpms(score, secs)
        if all(b > a for a, b in zip(bpms, bpms[1:])):
            add("WARN", "A5", f"セクションテンポが末尾まで単調増加です {[round(b) for b in bpms]}（頂点の後に rit.／引き算が要ります）")
        else:
            add("OK", "A5", f"セクションテンポ {[round(b) for b in bpms]}（単調増加ではない）")

    # A3 主題の可聴性
    if theme:
        try:
            pat = [parse_pitch(tok).midi for tok in theme.split()]
        except Exception as e:
            add("WARN", "A3", f"主題の音名列を解釈できません: {e}")
            pat = None
        if pat:
            from .scan import track_sequences
            seqs = track_sequences(score)
            voice = stt["melody_voice"]
            raw = seqs.get(voice, [])
            tl = top_line(score, voice)

            def count(seq):
                n = len(pat)
                return sum(1 for i in range(len(seq) - n + 1) if seq[i:i + n] == pat)

            add("OK" if (count(raw) + count(tl)) > 0 else "WARN", "A3",
                f"主題（{len(pat)}音）は {voice} 実音列に {count(raw)} 回、最上声に {count(tl)} 回、逐語で現れます")

    # A1 クラスタ整合
    if cluster_path:
        try:
            decl = json.load(open(cluster_path, encoding="utf-8"))
        except Exception as e:
            add("WARN", "A1", f"クラスタ宣言を読めません: {e}")
            decl = None
        if decl is not None:
            gov = decl.get("governing", [])
            if len(gov) < 8:
                add("WARN", "A1", f"支配クラスタが {len(gov)} 曲しかありません（30曲前後が目安、最低8）")
            if refs_dir:
                from .parser import parse_song

                def profile(names):
                    dens, sws = [], []
                    for nm in names:
                        path = nm if os.path.isabs(nm) else os.path.join(refs_dir, nm)
                        if not os.path.exists(path):
                            for root, _, files in os.walk(refs_dir):
                                if os.path.basename(nm) in files:
                                    path = os.path.join(root, os.path.basename(nm))
                                    break
                        try:
                            rs = compute_stats(parse_song(open(path, encoding="utf-8").read()).score)
                        except Exception:
                            continue
                        dens.append(rs["total"]["density"])
                        if rs["total"]["stepwise"] is not None:
                            sws.append(rs["total"]["stepwise"])
                    return (st.median(dens) if dens else None, st.median(sws) if sws else None, len(dens))

                gd, gsw, gn = profile(gov)
                body = [s for s in secs if contrast is None or s["id"] != contrast["id"]]
                b_att = sum(s["attacks"] for s in body)
                b_bars = sum(s["bars"] for s in body)
                b_dens = round(b_att / b_bars, 2) if b_bars else 0.0
                b_sws = [s["stepwise"] for s in body if s["stepwise"] is not None]
                b_sw = st.median(b_sws) if b_sws else None
                add("OK", "A1", f"支配クラスタ {gn}曲の実測: 密度中央値 {gd}・順次進行率中央値 {gsw}／作品本体: 密度 {b_dens}・順次進行率 {b_sw}")
                if gsw is not None and b_sw is not None and abs(b_sw - gsw) > 0.15:
                    add("WARN", "A1", f"順次進行率がクラスタから {abs(b_sw - gsw):.3f} 逸脱しています（>0.15）。方言が伝わっていない可能性があります")
                if gd and not (0.5 <= b_dens / gd <= 2.0):
                    add("WARN", "A1", f"密度がクラスタ中央値の {b_dens / gd:.2f} 倍で、目安の範囲（0.5–2.0倍）の外です")
    return findings


def format_contract(findings: List[dict]) -> str:
    mark = {"OK": "✓", "WARN": "!"}
    return "\n".join(f"[{mark.get(f['level'], '?')}] {f['code']}: {f['message']}" for f in findings)
