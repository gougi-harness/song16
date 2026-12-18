"""音楽理論の補助（lint 仕様 §11.1・§21）。music21 が無くても動く。

- 音程・音度: 綴りで判定する自前の関数（§11.1）。
- ローマ数字の解決: 仕様 §21 では music21 の roman.RomanNumeral を使う。music21 があればそれを使い、
  無い環境では同じ規則（短調の第6・7音は CAUTIONARY）で書いた内蔵の解決器を使う（README D-63）。
- 調の判定: 12次元の音高クラス分布と、24の調のプロファイルとの相関（§18.1）。
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .ir import Pitch

LETTERS = "CDEFGAB"
NAT_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
MAJOR = [0, 2, 4, 5, 7, 9, 11]
MINOR = [0, 2, 3, 5, 7, 8, 10]  # 自然短音階
ACC_TXT = {"": 0, "#": 1, "##": 2, "x": 2, "b": -1, "bb": -2}

try:  # music21 は任意（S4 の解決器とオラクルテストで使う）
    import music21  # type: ignore
    from music21 import roman as m21roman, key as m21key  # type: ignore
    HAVE_MUSIC21 = True
except Exception:  # pragma: no cover - 環境依存
    music21 = None
    HAVE_MUSIC21 = False


# ------------------------------------------------------------------ 音程（§11.1）
def pc(p: Pitch) -> int:
    return p.midi % 12


def letter_idx(p: Pitch) -> int:
    return LETTERS.index(p.step)


def dnum(p: Pitch) -> int:
    return letter_idx(p) + 7 * p.octave


def generic(p: Pitch, q: Pitch) -> int:
    """符号付きの度数差（同度=0、2度=±1 …）。"""
    return dnum(q) - dnum(p)


def semis(p: Pitch, q: Pitch) -> int:
    return q.midi - p.midi


def _gs(p, q):
    return abs(generic(p, q)), abs(semis(p, q))


def is_P5(p, q) -> bool:
    g, s = _gs(p, q)
    return g % 7 == 4 and s % 12 == 7


def is_P8_or_P1(p, q) -> bool:
    g, s = _gs(p, q)
    return g % 7 == 0 and s % 12 == 0


def is_perfect(p, q) -> bool:
    return is_P5(p, q) or is_P8_or_P1(p, q)


def is_d5(p, q) -> bool:
    g, s = _gs(p, q)
    return g % 7 == 4 and s % 12 == 6


def is_step(p, q) -> bool:
    """全音・半音の順次進行（同じ文字の半音変化も含む）。"""
    g, s = _gs(p, q)
    return (g == 1 and s in (1, 2)) or (g == 0 and s == 1)


def is_leap(p, q) -> bool:
    g, _ = _gs(p, q)
    return g >= 2


def interval_name(p, q) -> str:
    g, s = _gs(p, q)
    num = g + 1
    simple = g % 7
    base = {0: 0, 1: 2, 2: 4, 3: 5, 4: 7, 5: 9, 6: 11}[simple] + 12 * (g // 7)
    diff = s - base
    perfect = simple in (0, 3, 4)
    if perfect:
        q_ = {0: "P", 1: "A", -1: "d", 2: "AA", -2: "dd"}.get(diff, "?")
    else:
        q_ = {0: "M", -1: "m", 1: "A", -2: "d"}.get(diff, "?")
    return f"{q_}{num}"


# ------------------------------------------------------------------ 調と音度
@dataclass(frozen=True)
class Key:
    tonic: str  # "C", "Eb", "F#"
    mode: str  # major|minor

    @property
    def tl(self) -> int:
        return LETTERS.index(self.tonic[0])

    @property
    def tpc(self) -> int:
        return (NAT_PC[self.tonic[0]] + ACC_TXT.get(self.tonic[1:], 0)) % 12

    @property
    def pattern(self) -> List[int]:
        return MAJOR if self.mode == "major" else MINOR

    def name(self) -> str:
        t = self.tonic if self.mode == "major" else self.tonic[0].lower() + self.tonic[1:]
        return f"{t} {self.mode}"


def key_of(k) -> Key:
    if isinstance(k, Key):
        return k
    return Key(k[0], k[1])


def parse_key_name(text: str) -> Optional[Key]:
    """'C major' / 'a minor' / 'Eb' / 'f#' を Key にする（PlanIR 用）。"""
    m = re.fullmatch(r"\s*([A-Ga-g])(#|b)?\s*(major|minor|maj|min|m)?\s*", text or "")
    if not m:
        return None
    letter, acc, mode = m.group(1), m.group(2) or "", m.group(3)
    if mode in ("minor", "min", "m"):
        md = "minor"
    elif mode in ("major", "maj"):
        md = "major"
    else:
        md = "minor" if letter.islower() else "major"
    return Key(letter.upper() + acc, md)


def spell(letter: str, pclass: int, octave: int = 4) -> Optional[Pitch]:
    alter = ((pclass - NAT_PC[letter] + 6) % 12) - 6
    if not -2 <= alter <= 2:
        return None
    return Pitch(letter, alter, octave)


def scale_pitch(key: Key, deg: int, raise_: int = 0) -> Pitch:
    letter = LETTERS[(key.tl + deg - 1) % 7]
    return spell(letter, (key.tpc + key.pattern[deg - 1] + raise_) % 12)


def degree(p: Pitch, key) -> Tuple[int, int]:
    """(音度 1–7, 音階からの変化 −2..+2)。短調は自然短音階を基準にし、#6・#7 は +1。"""
    k = key_of(key)
    d = (letter_idx(p) - k.tl) % 7 + 1
    expected = (k.tpc + k.pattern[d - 1]) % 12
    alt = ((pc(p) - expected + 6) % 12) - 6
    return d, alt


def is_leading_tone(p: Pitch, key) -> bool:
    k = key_of(key)
    d, _ = degree(p, k)
    return d == 7 and (k.tpc - pc(p)) % 12 == 1


def same_spelling(a: Pitch, b: Pitch) -> bool:
    return a.step == b.step and a.alter == b.alter


# ------------------------------------------------------------------ ローマ数字の解決
@dataclass
class Chord:
    figure: str
    key: Key  # 注釈の調
    local_key: Key  # 副次和音なら、その調
    root: Optional[Pitch]
    bass: Optional[Pitch]
    inversion: int
    members: Dict[str, Pitch]
    quality: str  # major|minor|diminished|augmented|halfdim|dim7|dom7|aug6|neapolitan|other
    numeral: Optional[int]  # 局所調での音度（1–7）
    upper: bool
    seventh: bool
    applied_to: Optional[str] = None
    special: Optional[str] = None  # nc|aug6|neapolitan|cad64|repeat
    backend: str = "builtin"

    @property
    def is_nc(self) -> bool:
        return self.special == "nc"

    def member_of(self, p: Pitch) -> Tuple[Optional[str], Optional[str]]:
        """(役割, "exact"|"enharmonic")。どれでもなければ (None, None)。"""
        for role, m in self.members.items():
            if same_spelling(m, p):
                return role, "exact"
        for role, m in self.members.items():
            if pc(m) == pc(p):
                return role, "enharmonic"
        return None, None

    @property
    def leading_tone(self) -> Optional[Pitch]:
        """属機能の和音（V 系・vii 系）の局所的な導音。それ以外は None。"""
        if self.special or self.numeral is None:
            return None
        lt = spell(LETTERS[(self.local_key.tl + 6) % 7], (self.local_key.tpc - 1) % 12)
        if lt is None:
            return None
        if self.numeral == 5 and self.upper and self.member_of(lt)[1] == "exact":
            return lt
        if self.numeral == 7 and not self.upper and self.member_of(lt)[1] == "exact":
            return lt
        return None


RN_PARSE = re.compile(
    r"^(?P<acc>b|#)?(?P<num>VII|VI|V|IV|III|II|I|vii|vi|v|iv|iii|ii|i)"
    r"(?P<q>o|°|ø|\+|%|h)?(?P<fig>64|65|63|53|43|42|7|6|5|2|9|11|13)?(?P<br>\[[^\]]*\])?$")
NUMERALS = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7}
INVERSION = {"": 0, "5": 0, "53": 0, "6": 1, "63": 1, "64": 2, "7": 0, "65": 1, "43": 2, "42": 3, "2": 3,
             "9": 0}


class Unresolvable(Exception):
    pass


def _root_in_key(key: Key, deg: int, upper: bool, acc: Optional[str]) -> Pitch:
    raise_ = 0
    if key.mode == "minor" and deg in (6, 7):
        # CAUTIONARY: 小文字の vi・vii は上げた音、大文字の VI・VII は自然音。# と b は注意記号として扱う
        raised = not upper
        if acc == "#":
            raised = True
        elif acc == "b":
            raised = False
        raise_ = 1 if raised else 0
    elif acc == "#":
        raise_ = 1
    elif acc == "b":
        raise_ = -1
    p = scale_pitch(key, deg, raise_)
    if p is None:
        raise Unresolvable("根音を綴れません")
    return p


def _stack(root: Pitch, sizes: List[Tuple[int, int]]) -> List[Pitch]:
    """根音から (度数差, 半音) で音を積む。"""
    out = []
    for gd, sz in sizes:
        letter = LETTERS[(LETTERS.index(root.step) + gd) % 7]
        p = spell(letter, (pc(root) + sz) % 12)
        if p is None:
            raise Unresolvable("構成音を綴れません")
        out.append(p)
    return out


def _diatonic_size(key: Key, root: Pitch, gd: int) -> int:
    """調の音階（短調は自然短音階）で、根音から gd 度上の音までの半音数。"""
    letter = LETTERS[(LETTERS.index(root.step) + gd) % 7]
    d = (LETTERS.index(letter) - key.tl) % 7 + 1
    target = (key.tpc + key.pattern[d - 1]) % 12
    return (target - pc(root)) % 12


def _special(fig: str, key: Key) -> Optional[Chord]:
    t = key
    if fig in ("NC",):
        return Chord(fig, key, key, None, None, 0, {}, "other", None, False, False, special="nc")
    if fig in ("N", "N6"):
        root = spell(LETTERS[(t.tl + 1) % 7], (t.tpc + 1) % 12)
        third, fifth = _stack(root, [(2, 4), (4, 7)])
        return Chord(fig, key, key, root, third, 1, {"R": root, "3": third, "5": fifth}, "neapolitan", 2,
                     True, False, special="neapolitan")
    if fig in ("It6", "It", "Fr43", "Fr6", "Fr", "Ger65", "Ger6", "Ger"):
        b6 = spell(LETTERS[(t.tl + 5) % 7], (t.tpc + 8) % 12)
        one = spell(t.tonic[0], t.tpc)
        s4 = spell(LETTERS[(t.tl + 3) % 7], (t.tpc + 6) % 12)
        mem = {"b6": b6, "1": one, "#4": s4}
        if fig.startswith("Fr"):
            mem["2"] = spell(LETTERS[(t.tl + 1) % 7], (t.tpc + 2) % 12)
        if fig.startswith("Ger"):
            mem["b3"] = spell(LETTERS[(t.tl + 2) % 7], (t.tpc + 3) % 12)
        return Chord(fig, key, key, b6, b6, 0, mem, "aug6", None, False, False, special="aug6")
    if fig == "Cad64":
        c = resolve_builtin("I64" if key.mode == "major" else "i64", key)
        c.figure, c.special = fig, "cad64"
        return c
    return None


def resolve_builtin(figure: str, key) -> Chord:
    key = key_of(key)
    sp = _special(figure, key)
    if sp is not None:
        return sp
    fig = figure.replace("/o", "ø")
    parts = fig.split("/")
    local = key
    for target in reversed(parts[1:]):
        m = RN_PARSE.match(target)
        if not m or m.group("fig") or m.group("q"):
            raise Unresolvable(f"副次和音の対象 '{target}' を解釈できません")
        upper = m.group("num").isupper()
        r = _root_in_key(local, NUMERALS[m.group("num").upper()], upper, m.group("acc"))
        local = Key(r.step + {-2: "bb", -1: "b", 0: "", 1: "#", 2: "##"}[r.alter], "major" if upper else "minor")
    m = RN_PARSE.match(parts[0])
    if not m:
        raise Unresolvable(f"'{figure}' を解釈できません")
    if m.group("br"):
        raise Unresolvable(f"括弧の変化記号 '{m.group('br')}' は内蔵の解決器では扱えません")
    num = m.group("num")
    upper = num.isupper()
    deg = NUMERALS[num.upper()]
    q = m.group("q") or ""
    figs = m.group("fig") or ""
    if figs in ("11", "13"):
        raise Unresolvable(f"{figs} の和音は内蔵の解決器では扱えません")
    root = _root_in_key(local, deg, upper, m.group("acc"))
    if q in ("o", "°"):
        tri, quality = [(2, 3), (4, 6)], "diminished"
    elif q in ("ø", "%", "h"):
        tri, quality = [(2, 3), (4, 6)], "halfdim"
    elif q == "+":
        tri, quality = [(2, 4), (4, 8)], "augmented"
    elif upper:
        tri, quality = [(2, 4), (4, 7)], "major"
    else:
        tri, quality = [(2, 3), (4, 7)], "minor"
    seventh = figs in ("7", "65", "43", "42", "2", "9") or q in ("ø", "%", "h")
    sizes = list(tri)
    if seventh:
        if q in ("ø", "%", "h"):
            s7 = 10
        elif q in ("o", "°"):
            s7 = 9
            quality = "dim7"
        else:
            s7 = _diatonic_size(local, root, 6)
            if quality == "major" and s7 == 10:
                quality = "dom7"
        sizes.append((6, s7))
    if figs == "9":
        sizes.append((1, _diatonic_size(local, root, 1) + 12))
    tones = _stack(root, sizes)
    roles = ["3", "5", "7", "9"][:len(tones)]
    members = {"R": root}
    for r_, t_ in zip(roles, tones):
        members[r_] = t_
    inv = INVERSION.get(figs, 0)
    if q in ("ø", "%", "h") and figs in ("", "5", "53"):
        inv = 0
    bass_role = ["R", "3", "5", "7"][inv]
    applied = "/".join(parts[1:]) or None
    return Chord(figure, key, local, root, members[bass_role], inv, members, quality, deg, upper, seventh,
                 applied_to=applied)


def resolve_music21(figure: str, key) -> Chord:  # pragma: no cover - music21 がある環境だけ
    """music21 で解決する（仕様 §21）。役割は根音からの度数で決める。"""
    key = key_of(key)
    if figure in ("NC",):
        return _special(figure, key)
    k = m21key.Key(key.tonic.replace("b", "-"), key.mode)
    rn = m21roman.RomanNumeral(figure, k, sixthMinor=m21roman.Minor67Default.CAUTIONARY,
                               seventhMinor=m21roman.Minor67Default.CAUTIONARY)

    def cv(p):
        alter = int(p.accidental.alter) if p.accidental else 0
        return Pitch(p.step, alter, 4)

    root = cv(rn.root())
    members = {}
    for p in rn.pitches:
        gd = (LETTERS.index(p.step) - LETTERS.index(root.step)) % 7
        role = {0: "R", 2: "3", 4: "5", 6: "7", 1: "9"}.get(gd, str(gd + 1))
        members.setdefault(role, cv(p))
    builtin = None
    try:
        builtin = resolve_builtin(figure, key)
    except Unresolvable:
        pass
    if builtin is not None and builtin.special == "aug6":
        members = builtin.members  # 増6の和音は役割の名前を内蔵の表に揃える
    local = builtin.local_key if builtin else key
    return Chord(figure, key, local, root, cv(rn.bass()), int(rn.inversion()), members,
                 builtin.quality if builtin else "other", builtin.numeral if builtin else None,
                 builtin.upper if builtin else True, "7" in members,
                 applied_to=builtin.applied_to if builtin else None,
                 special=builtin.special if builtin else None, backend="music21")


def resolve(figure: str, key, backend: str = "auto") -> Chord:
    if backend == "music21" or (backend == "auto" and HAVE_MUSIC21):
        if not HAVE_MUSIC21:
            raise Unresolvable("music21 がありません")
        try:
            return resolve_music21(figure, key)
        except Unresolvable:
            raise
        except Exception as exc:  # pragma: no cover
            raise Unresolvable(f"music21: {exc}")
    return resolve_builtin(figure, key)


# ------------------------------------------------------------------ 調の判定（§18.1）
# Temperley–Kostka–Payne の重み（music21 analysis.discrete.TemperleyKostkaPayne と同じ値として転記。
# music21 がある環境ではテストで照合する）。プロファイル JSON の key_profile で差し替えられる。
TKP_MAJOR = [0.748, 0.060, 0.488, 0.082, 0.670, 0.460, 0.096, 0.715, 0.104, 0.366, 0.057, 0.400]
TKP_MINOR = [0.712, 0.084, 0.474, 0.618, 0.049, 0.460, 0.105, 0.747, 0.404, 0.067, 0.133, 0.330]
MAJOR_NAMES = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
MINOR_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B"]


def _pearson(a: List[float], b: List[float]) -> float:
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    da = [x - ma for x in a]
    db = [y - mb for y in b]
    num = sum(x * y for x, y in zip(da, db))
    den = math.sqrt(sum(x * x for x in da) * sum(y * y for y in db))
    return num / den if den else 0.0


def key_correlations(dist: List[float], major=None, minor=None) -> Dict[Tuple[int, str], float]:
    major = major or TKP_MAJOR
    minor = minor or TKP_MINOR
    out = {}
    for t in range(12):
        for mode, prof in (("major", major), ("minor", minor)):
            rot = [prof[(i - t) % 12] for i in range(12)]
            out[(t, mode)] = _pearson(dist, rot)
    return out


def key_label(tpc: int, mode: str) -> str:
    return (MAJOR_NAMES[tpc] if mode == "major" else MINOR_NAMES[tpc].lower()) + " " + mode

# ------------------------------------------------------------------ 移調（第III部 §26.4、v0.5）
class TransposeError(ValueError):
    pass


def _pitch_from_dnum(dn: int, pclass: int) -> Pitch:
    letter = LETTERS[dn % 7]
    octave = dn // 7
    alter = ((pclass - NAT_PC[letter] + 6) % 12) - 6
    if not -2 <= alter <= 2:
        raise TransposeError(f"{letter} を音高クラス {pclass} に綴れません")
    return Pitch(letter, alter, octave)


def transpose_real(p: Pitch, g: int, s: int) -> Pitch:
    """綴りを保って、度数差 g・半音 s で移す（real=）。"""
    dn = dnum(p) + g
    letter = LETTERS[dn % 7]
    octave = dn // 7
    alter = (p.midi + s) - (12 * (octave + 1) + NAT_PC[letter])
    if not -2 <= alter <= 2:
        raise TransposeError(f"{p.name} を移すと綴れません（{letter}{'#' * max(0, alter)}{'b' * max(0, -alter)}）")
    return Pitch(letter, alter, octave)


def tonal_shift(k1: Key, k2: Key, direction: str = "near") -> int:
    """主音どうしの度数差 g。near は |g| ≤ 3 の向き（§26.4 の 2）。"""
    up = (k2.tl - k1.tl) % 7
    down = up - 7
    if direction == "up":
        return up
    if direction == "down":
        return down if up else 0
    return up if up <= 3 else down


def transpose_tonal(p: Pitch, k1: Key, k2: Key, g: int) -> Pitch:
    """音度と音階からの変化を保って、調 k1 から k2 へ移す（tonal=）。
    短調 → 長調では、上げた第6・7音を長調の第6・7音にする（導音などの機能を保つため。README D-90）。
    長調 → 短調の導音の扱い（属機能の区間だけ上げる）は、和声が要るのでパーサの後処理で行う。"""
    d, a = degree(p, k1)
    if k1.mode == "minor" and k2.mode == "major" and d in (6, 7) and a == 1:
        a = 0
    pclass = (k2.tpc + k2.pattern[d - 1] + a) % 12
    return _pitch_from_dnum(dnum(p) + g, pclass)


def transpose_key(tonic: str, mode: str, k1: Key, k2: Optional[Key], g: int, semis_shift: int) -> Tuple[str, str]:
    """和声記号の調名を移す。k1 と同じ調なら k2 に、それ以外は同じ度数差・半音だけ移す。"""
    if k2 is not None and (tonic, mode) == (k1.tonic, k1.mode):
        return k2.tonic, k2.mode
    src = Key(tonic, mode)
    letter = LETTERS[(src.tl + g) % 7]
    p = spell(letter, (src.tpc + semis_shift) % 12)
    if p is None:
        raise TransposeError(f"調 {tonic} を移すと綴れません")
    return p.step + {-2: "bb", -1: "b", 0: "", 1: "#", 2: "##"}[p.alter], mode

