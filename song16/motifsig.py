"""動機の変形の記号（第III部 §28.3）の構文。解析だけを行い、照合は lint/motif_match.py が行う。

文法:  項 ('+' 項)*
  音高: rep | real[(音程|半音数)] | tonal[(度数差)] | inv | inv_real | retro | retroinv | rhy
  時間: aug[(c)] | dim[(c)]        aug の c ∈ {3/2, 2, 3, 4}（既定 2）、dim の c ∈ {1/2, 2/3, 1/4}（既定 1/2）
  長さ: frag[(a-b)] | orn | simp
  和声: reharm
  反復進行（最後の項）: seq(Δ)xN | seq_real(Δ)xN
正準の順番は「音高 → 時間 → 長さ → 和声 → 反復進行」で、各分類から0か1つ。
`restate` は「音高の変形を省略した」（rep・real・tonal のどれでもよい）の別名（phrase の op= 用）。

v0.5 の判断（README D-91）: 仕様の例そのものに `frag(1-3)+tonal`（順番が逆）と `frag(1-3)+orn`
（長さの分類が2つ）があるため、(1) 項の順番は問わず正準の順に並べ直す、(2) frag は orn・simp と
組み合わせてよい（frag で切り出した動機に orn・simp を当てる）、とした。seq は従来どおり最後の項だけ。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Optional, Tuple

F = Fraction

PITCH_OPS = ("rep", "real", "tonal", "rhy", "inv", "inv_real", "retroinv", "retro")  # 正準の順
TIME_OPS = ("aug", "dim")
LENGTH_OPS = ("frag", "orn", "simp")
AUG_C = (F(2), F(3, 2), F(3), F(4))
DIM_C = (F(1, 2), F(2, 3), F(1, 4))
CLASS_ORDER = {"pitch": 0, "time": 1, "length": 2, "harm": 3, "seq": 4}

INTERVAL_RE = re.compile(r"^([+-])?(P|M|m|A|d)(\d+)$")


class SigError(ValueError):
    pass


def interval_to_gs(text: str) -> Tuple[int, int]:
    """'+P5' → (度数差 4, 半音 7)、'-m3' → (-2, -3)。"""
    m = INTERVAL_RE.match(text.strip())
    if not m:
        raise SigError(f"音程 '{text}' を解釈できません（例 +P5、-M2、+m3）")
    sign = -1 if m.group(1) == "-" else 1
    q, n = m.group(2), int(m.group(3))
    if n < 1:
        raise SigError(f"音程 '{text}' の度数が不正です")
    g = n - 1
    simple = g % 7
    base = {0: 0, 1: 2, 2: 4, 3: 5, 4: 7, 5: 9, 6: 11}[simple] + 12 * (g // 7)
    perfect = simple in (0, 3, 4)
    if perfect:
        adj = {"P": 0, "A": 1, "d": -1}.get(q)
    else:
        adj = {"M": 0, "m": -1, "A": 1, "d": -2}.get(q)
    if adj is None:
        raise SigError(f"音程 '{text}' の性質（{q}）と度数（{n}）が合いません")
    return sign * g, sign * (base + adj)


@dataclass(frozen=True)
class Signature:
    pitch: Optional[str] = None       # None は「rep|real|tonal のどれか」
    pitch_arg: Optional[int] = None   # tonal(+1) の度数差、real(..) の半音数
    pitch_arg_g: Optional[int] = None  # real(+P5) の度数差（綴りの照合用）
    time: Optional[str] = None
    time_arg: Optional[Fraction] = None
    length: Optional[str] = None
    length_arg: Optional[Tuple[int, int]] = None
    harm: Optional[str] = None
    seq: Optional[Tuple[int, int, bool]] = None  # (Δ, N, real)
    frag_with: Optional[Tuple[int, int]] = None  # length が orn・simp のとき、先に当てる frag の範囲（(0, 0) は既定の範囲）

    def inner(self) -> "Signature":
        return replace(self, seq=None)

    def text(self) -> str:
        parts = []
        if self.pitch:
            if self.pitch == "tonal" and self.pitch_arg is not None:
                parts.append(f"tonal({self.pitch_arg:+d})")
            elif self.pitch == "real" and self.pitch_arg is not None:
                parts.append(f"real({self.pitch_arg:+d})")
            else:
                parts.append(self.pitch)
        if self.time:
            default = F(2) if self.time == "aug" else F(1, 2)
            c = self.time_arg if self.time_arg is not None else default
            parts.append(self.time if c == default else f"{self.time}({_fr(c)})")
        if self.frag_with is not None:
            a, b = self.frag_with
            parts.append(f"frag({a}-{b})" if a else "frag")
        if self.length:
            if self.length == "frag" and self.length_arg:
                parts.append(f"frag({self.length_arg[0]}-{self.length_arg[1]})")
            else:
                parts.append(self.length)
        if self.harm:
            parts.append(self.harm)
        if self.seq:
            d, n, real = self.seq
            parts.append(f"{'seq_real' if real else 'seq'}({d:+d})x{n}")
        return "+".join(parts) if parts else "rep|real|tonal"

    @property
    def time_c(self) -> Fraction:
        if self.time == "aug":
            return self.time_arg if self.time_arg is not None else F(2)
        if self.time == "dim":
            return self.time_arg if self.time_arg is not None else F(1, 2)
        return F(1)


def _fr(x: Fraction) -> str:
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


TERM_RE = re.compile(r"^([a-z_]+)(?:\(([^)]*)\))?(?:x(\d+))?$")


def parse_signature(text: Optional[str]) -> Signature:
    """変形の記号を解析する。空・None・'restate' は既定（音高の変形を省略）。"""
    if text is None:
        return Signature()
    t = text.strip()
    if t in ("", "restate"):
        return Signature()
    fields = {}
    used = set()
    # '+' は real(+P5)・tonal(+1) の中にも現れるので、括弧の中では区切らない
    merged, depth, cur = [], 0, ""
    for ch in t:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "+" and depth == 0:
            merged.append(cur)
            cur = ""
        else:
            cur += ch
    merged.append(cur)
    terms = [x.strip() for x in merged]
    for k, term in enumerate(terms):
        m = TERM_RE.match(term)
        if not m:
            raise SigError(f"変形の記号 '{term}' を解釈できません")
        name, arg, times = m.group(1), m.group(2), m.group(3)
        if name in ("seq", "seq_real"):
            cls = "seq"
            if k != len(terms) - 1:
                raise SigError("反復進行（seq）は最後の項に書いてください")
            if arg is None or times is None:
                raise SigError(f"{name} は {name}(Δ)xN の形で書いてください（例 seq(-1)x3）")
            try:
                delta, n = int(arg), int(times)
            except ValueError:
                raise SigError(f"{name} の Δ と N は整数で書いてください")
            if n < 2:
                raise SigError(f"{name} の回数 N は 2 以上です")
            fields["seq"] = (delta, n, name == "seq_real")
        elif times is not None:
            raise SigError(f"'x{times}' は seq にだけ付けられます")
        elif name in PITCH_OPS:
            cls = "pitch"
            fields["pitch"] = name
            if arg is not None:
                if name == "tonal":
                    try:
                        fields["pitch_arg"] = int(arg)
                    except ValueError:
                        raise SigError("tonal(..) の引数は度数差の整数です（例 tonal(+1)）")
                elif name == "real":
                    if re.fullmatch(r"[+-]?\d+", arg.strip()):
                        fields["pitch_arg"] = int(arg)
                    else:
                        g, s = interval_to_gs(arg)
                        fields["pitch_arg"], fields["pitch_arg_g"] = s, g
                else:
                    raise SigError(f"{name} には引数を付けられません")
        elif name in TIME_OPS:
            cls = "time"
            fields["time"] = name
            if arg is not None:
                try:
                    c = F(arg)
                except (ValueError, ZeroDivisionError):
                    raise SigError(f"{name}(..) の引数は分数です（例 aug(3/2)）")
                allowed = AUG_C if name == "aug" else DIM_C
                if c not in allowed:
                    raise SigError(f"{name} の倍率は {', '.join(_fr(x) for x in allowed)} のどれかです")
                fields["time_arg"] = c
        elif name in LENGTH_OPS:
            cls = "length"
            farg = None
            if arg is not None:
                if name != "frag":
                    raise SigError(f"{name} には引数を付けられません")
                mm = re.fullmatch(r"\s*(\d+)\s*-\s*(\d+)\s*", arg)
                if not mm or int(mm.group(1)) < 1 or int(mm.group(2)) < int(mm.group(1)):
                    raise SigError("frag(a-b) の範囲が不正です")
                farg = (int(mm.group(1)), int(mm.group(2)))
            prev = fields.get("length")
            if prev is None:
                fields["length"] = name
                if farg:
                    fields["length_arg"] = farg
            elif {prev, name} in ({"frag", "orn"}, {"frag", "simp"}):
                # frag と orn・simp の組み合わせ（README D-91）
                if name == "frag":
                    fields["frag_with"] = farg or (0, 0)
                else:
                    fields["frag_with"] = fields.pop("length_arg", None) or (0, 0)
                    fields["length"] = name
                continue
            else:
                raise SigError("長さの変形（frag・orn・simp）は1つまでです（frag と orn・simp の組み合わせだけ可）")
        elif name == "reharm":
            cls = "harm"
            if arg is not None:
                raise SigError("reharm には引数を付けられません")
            fields["harm"] = "reharm"
        elif name == "restate":
            raise SigError("restate は単独でだけ書けます")
        else:
            raise SigError(f"未知の変形 '{name}'")
        if cls in used:
            raise SigError(f"変形の分類（{cls}）は1つまでです")
        used.add(cls)
    return Signature(**fields)
