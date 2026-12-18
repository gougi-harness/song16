"""カタログ生成（設計アジャスト 2026-12-03、E1）。

参照ディレクトリ以下の .song から catalog-tags 形式の JSON と
統計 CSV を生成する。数値は stats.py の単一定義（attacks = 打鍵音符頭）で測る。
既存のカタログがあれば composer と tags を引き継ぎ、数値だけを更新する
（手作業の JSON パッチを不要にするための経路）。
"""
from __future__ import annotations

import csv
import io
import json
import os
from typing import Optional

from .parser import parse_song
from .stats import compute_stats

EMPTY_TAGS = {"genre": "", "texture": [], "harmony": [], "energy": "", "mood": [], "topics": []}


def build_entries(root: str, existing: Optional[dict] = None) -> tuple:
    existing = existing or {}
    entries: dict = {}
    rows: list = []
    for dirpath, _, files in os.walk(root):
        for fn in sorted(files):
            if not fn.endswith(".song"):
                continue
            path = os.path.join(dirpath, fn)
            rel = os.path.relpath(path, root)
            try:
                score = parse_song(open(path, encoding="utf-8").read()).score
                stt = compute_stats(score)
            except Exception:
                continue
            t = stt["total"]
            def _keystr(kn):
                if isinstance(kn, (list, tuple)):
                    return f"{kn[0]}{'m' if len(kn) > 1 and kn[1] == 'minor' else ''}"
                return str(kn)
            keys = list(dict.fromkeys(_keystr(s.key_name) for s in score.sections if s.key_name))
            meters = list(dict.fromkeys(f"{s.ts[0]}/{s.ts[1]}" for s in score.sections))
            old = existing.get(rel, {})
            entries[rel] = {
                "file": rel,
                "composer": old.get("composer", ""),
                "bars": t["bars"],
                "keys": keys,
                "meters": meters,
                "notes": t["attacks"],
                "pitch_median": t["pitch_median"],
                "pitch_low": t["pitch_low"],
                "pitch_high": t["pitch_high"],
                "density_per_bar": t["density"],
                "tags": old.get("tags", dict(EMPTY_TAGS)),
                "tags_by": old.get("tags_by", "song16-catalog"),
            }
            rows.append({
                "file": rel,
                "bars": t["bars"],
                "attacks": t["attacks"],
                "density_per_bar": t["density"],
                "pitch_low": t["pitch_low"],
                "pitch_high": t["pitch_high"],
                "pitch_median": t["pitch_median"],
                "melody_stepwise_ratio": t["stepwise"],
            })
    return entries, rows


def write_catalog(root: str, out_path: str, stats_out: Optional[str] = None) -> int:
    existing = None
    if os.path.exists(out_path):
        try:
            existing = json.load(open(out_path, encoding="utf-8"))
        except Exception:
            existing = None
    entries, rows = build_entries(root, existing)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(entries, fh, ensure_ascii=False, indent=1)
    if stats_out:
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=["file", "bars", "attacks", "density_per_bar",
                                            "pitch_low", "pitch_high", "pitch_median",
                                            "melody_stepwise_ratio"])
        w.writeheader()
        w.writerows(rows)
        with open(stats_out, "w", encoding="utf-8", newline="") as fh:
            fh.write(buf.getvalue())
    return len(entries)
