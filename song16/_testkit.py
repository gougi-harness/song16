"""テスト・検証用の小道具（テンプレートの楽譜と、コードの取り出し）。"""
from __future__ import annotations

from typing import List, Optional

from .lint import run_lint
from .parser import parse_song

BASE_RH = "C5:4 E5:4 | [B4 D5]:8 |"  # v0.3: V に3音（B）を入れた（S4 の W2111 が出ないように）
BASE_LH = "C3:8 | G2:8 |"


def classical(rh: str = BASE_RH, lh: str = BASE_LH, harm: Optional[str] = "C: I | V",
              bars: int = 2, sec_attrs: str = "", header: str = "", tracks: str = "",
              lines: str = "", meter: str = "2/4") -> str:
    """2段ピアノ・古典派モードの最小の楽譜。各引数で一部だけ差し替えて壊れた入力を作る。"""
    out = ["format: song-1.6", "mode: classical"]
    if header:
        out.append(header)
    out += ["part:  pf = salamander staves=2 clefs=G,F name=\"Piano\"",
            "track: rh = pf staff=1 voice=1 role=melody",
            "track: lh = pf staff=2 voice=1 role=accomp"]
    if tracks:
        out.append(tracks)
    out.append(f"[A bars={bars} key=C meter={meter} {sec_attrs}]".replace("  ", " ").replace(" ]", "]"))
    if rh is not None:
        out.append(f"rh: {rh}")
    if lh is not None:
        out.append(f"lh: {lh}")
    if harm is not None:
        out.append(f"harm: {harm}")
    if lines:
        out.append(lines)
    return "\n".join(out) + "\n"


def codes(text: str, lint: bool = True) -> List[str]:
    pr = parse_song(text)
    if not lint:
        return pr.diags.codes()
    rep = run_lint(pr)
    return [d.code for d in rep.diagnostics]


def lint_report(text: str):
    return run_lint(parse_song(text))
