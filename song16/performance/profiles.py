"""演奏層のプロファイル（演奏層 §12）。数値はすべて perf_profiles/*.json に置き、コードには書かない。

- `extends` で継承する。子のキーが親を上書きし、入れ子の dict はキーごとに上書きする（§12.1）
- 既定の選び方: version 1.6 以前 → neutral、1.7 の古典派モード → classical_early、1.7 の default モード → pop_legacy
- 名前付きの段階（rubato=light など）は、プロファイルの levels で数値に対応させる（§4・§15 #12）
"""
from __future__ import annotations

import copy
import json
import os
from typing import Dict, Optional

HERE = os.path.dirname(__file__)
PROFILE_DIR = os.path.join(HERE, "perf_profiles")
INSTRUMENT_DIR = os.path.join(HERE, "instruments")


def profile_exists(name: str) -> bool:
    return bool(name) and os.path.exists(os.path.join(PROFILE_DIR, f"{name}.json"))


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_perf_profile(name: str, _seen=None) -> dict:
    """プロファイルを読み、extends を解決した dict を返す。`chain` に継承の順を入れる。"""
    seen = _seen or []
    if name in seen:
        raise ValueError(f"プロファイルの継承が循環しています: {' → '.join(seen + [name])}")
    path = os.path.join(PROFILE_DIR, f"{name}.json")
    if not os.path.exists(path):
        raise ValueError(f"演奏のプロファイル '{name}' がありません")
    with open(path, encoding="utf-8") as fh:
        prof = json.load(fh)
    base = prof.get("extends")
    if base:
        parent = load_perf_profile(base, seen + [name])
        chain = parent.get("chain", []) + [name]
        prof = deep_merge(parent, {k: v for k, v in prof.items() if k != "extends"})
        prof["chain"] = chain
    else:
        prof["chain"] = [name]
    return prof


def load_instrument(source: str) -> dict:
    """音源ごとの校正表（§7.4 の 2）。無ければ恒等で、ハーフペダルは非対応とみなす。"""
    name = (source or "").lower().split(":")[0]
    path = os.path.join(INSTRUMENT_DIR, f"{name}.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    return {"instrument": name or None, "velocity_curve": None, "half_pedal_supported": False}


def default_profile_name(score) -> str:
    fmt = str(score.meta.get("format") or "")
    if fmt.endswith("1.7"):
        return "classical_early" if score.meta.get("mode") == "classical" else "pop_legacy"
    return "neutral"


def resolve_profile_name(score, explicit: Optional[str] = None) -> str:
    if explicit:
        return explicit
    hdr = ((getattr(score, "perf", None) or {}).get("header") or {})
    if hdr.get("profile"):
        return hdr["profile"]
    return default_profile_name(score)


def perf_enabled(score, explicit: Optional[str] = None) -> bool:
    """演奏層を使うか（この版では任意適用。依頼の条件）。API で指定したか、song-1.7 の楽譜のときだけ。"""
    if explicit:
        return True
    return str(score.meta.get("format") or "").endswith("1.7")


class Options:
    """perf: 行の指示（ヘッダ・セクション）とプロファイルの既定から、セクションごとの段階を決める。"""

    def __init__(self, prof: dict, directives: Optional[dict]):
        self.prof = prof
        self.dflt = dict(prof.get("defaults", {}))
        d = directives or {}
        self.header = {k: v for k, v in (d.get("header") or {}).items() if k != "profile"}
        self.sections: Dict[str, dict] = dict(d.get("sections") or {})

    def get(self, key: str, section: Optional[str] = None) -> str:
        if section and key in self.sections.get(section, {}):
            return self.sections[section][key]
        if key in self.header:
            return self.header[key]
        return self.dflt.get(key, {"rubato": "none", "pedal": "off", "lead": "off", "arch": "off"}[key])

    def rubato_amp(self, section: Optional[str]) -> float:
        lv = self.get("rubato", section)
        return float(self.prof.get("levels", {}).get("rubato", {}).get(lv, 0.0))

    def to_dict(self) -> dict:
        return {"defaults": self.dflt, "header": self.header, "sections": self.sections}
