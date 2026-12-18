"""独創性スキャン（設計アジャスト 2026-12-03、B3）。

対象曲の全声部と、参照ディレクトリ以下の全 .song の全声部について、
実音列（MIDI 音高列）と音程列（半音差分列）の最長一致を測る。
範囲の既定は「蔵書全体」——バンドル同梱分だけに限ると、範囲外の一致を
自己申告が拾えない（2026-12-03 のショパン実験で18音の一致を申告が漏らした）。

音列は書かれた形（反復を展開しない）で、note / grace の head のうち
タイの受け側（tie_stop）でないものを書かれた順に並べる。
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

from .ir import Score
from .parser import parse_song

K_ABS = 7
K_INT = 8


def track_sequences(score: Score) -> Dict[str, List[int]]:
    seqs: Dict[str, List[int]] = {}
    for sec in score.sections:
        for m in sec.measure_ms:
            for p, v in score.voices():
                for e in score.events_in(v, m):
                    if e.kind not in ("note", "grace"):
                        continue
                    lst = seqs.setdefault(v.id, [])
                    for h in e.heads:
                        if not h.tie_stop:
                            lst.append(h.pitch.midi)
    return seqs


def _longest(orig: Dict[str, List[int]], refs: Dict[str, List[int]], mode: str) -> Optional[dict]:
    """最長一致を対角線 DP で測る。

    旧実装はシード命中ごとに参照トラック全体を走査して延長していたため、
    反復の多い素材で爆発した（実測: 全蔵書スキャン約5分）。ここでは
    K-gram の命中から触れた対角線（参照位置 − 対象位置）を集め、対角線
    ごとに1回だけ歩いて最長ランを取る。長さ K 以上のランは必ず K-gram
    を含むので、その対角線は必ず命中側に現れる（正確さは落ちない）。
    対戦相手の記録は「その長さを実際に含むトラック」になる。
    """
    K = K_ABS if mode == "abs" else K_INT

    def conv(seq: List[int]) -> List[int]:
        return seq if mode == "abs" else [b - a for a, b in zip(seq, seq[1:])]

    refc = {name: s for name, s in
            ((n, conv(s)) for n, s in refs.items()) if len(s) >= K}
    idx: Dict[Tuple[int, ...], list] = {}
    for name, s in refc.items():
        for j in range(len(s) - K + 1):
            idx.setdefault(tuple(s[j:j + K]), []).append((name, j))
    best = None
    for oname, seq0 in orig.items():
        seq = conv(seq0)
        if len(seq) < K:
            continue
        diags = set()
        for i in range(len(seq) - K + 1):
            for name, j in idx.get(tuple(seq[i:i + K]), ()):
                diags.add((name, j - i))
        for name, d in diags:
            s = refc[name]
            lo = max(0, -d)
            hi = min(len(seq), len(s) - d)
            run = 0
            run_start = lo
            for i in range(lo, hi):
                if seq[i] == s[i + d]:
                    if run == 0:
                        run_start = i
                    run += 1
                    if run >= K and (best is None or run > best["length"]):
                        best = {"length": run, "orig_track": oname,
                                "ref": name,
                                "seq": seq[run_start:run_start + run]}
                else:
                    run = 0
    return best


def _load_refs(refs_dir: str, cache_path: Optional[str] = None) -> Dict[str, List[int]]:
    """参照トラックの音列を集める。cache_path があれば {path: [mtime, {track: seq}]} の
    キャッシュを使い、変わったファイルだけ再パースする（全蔵書パースは分単位で重いため、
    橋のレーンでは温まったキャッシュ前提で使う）。"""
    import json
    cache: dict = {}
    if cache_path and os.path.exists(cache_path):
        try:
            cache = json.load(open(cache_path, encoding="utf-8"))
        except Exception:
            cache = {}
    refs: Dict[str, List[int]] = {}
    seen = set()
    dirty = False
    for root, _, files in os.walk(refs_dir):
        for fn in sorted(files):
            if not fn.endswith(".song"):
                continue
            path = os.path.join(root, fn)
            key = os.path.abspath(path)
            seen.add(key)
            try:
                mt = os.path.getmtime(path)
            except OSError:
                continue
            ent = cache.get(key)
            if ent is None or ent[0] != mt:
                try:
                    seqs = track_sequences(parse_song(open(path, encoding="utf-8").read()).score)
                except Exception:
                    seqs = {}
                ent = [mt, {t: s for t, s in seqs.items() if len(s) >= K_ABS}]
                cache[key] = ent
                dirty = True
            for tname, seq in ent[1].items():
                refs[f"{fn}:{tname}"] = seq
    if cache_path:
        for key in list(cache):
            if key not in seen:
                del cache[key]
                dirty = True
        if dirty:
            try:
                with open(cache_path, "w", encoding="utf-8") as fh:
                    json.dump(cache, fh)
            except Exception:
                pass
    return refs


def scan_against(score: Score, refs_dir: str, self_path: Optional[str] = None,
                 cache_path: Optional[str] = None) -> dict:
    orig = track_sequences(score)
    self_base = os.path.basename(self_path) if self_path else None
    refs = {k: v for k, v in _load_refs(refs_dir, cache_path).items()
            if not (self_base and k.split(":")[0] == self_base)
            and not (self_path and k.split(":")[0] == os.path.basename(self_path))}
    return {"abs": _longest(orig, refs, "abs"), "int": _longest(orig, refs, "int"),
            "ref_tracks": len(refs)}


def format_scan(res: dict) -> str:
    lines = [f"参照トラック数: {res['ref_tracks']}"]
    for mode, label in (("abs", "実音列"), ("int", "音程列")):
        b = res[mode]
        if b is None:
            lines.append(f"{label}: 一致なし（下限未満）")
        else:
            seq = b["seq"] if len(b["seq"]) <= 32 else b["seq"][:32] + ["…"]
            lines.append(f"{label}: 最長 {b['length']}（自曲 {b['orig_track']} vs {b['ref']}） seq={seq}")
    return "\n".join(lines)
