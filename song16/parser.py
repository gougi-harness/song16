"""song-1.6 パーサ（記譜仕様 §3、互換は §4）。

入口は parse_song(text) -> ParseResult。
パーサは S1（構文）と S2（記譜の完全性）の診断をすべて出す。S3 以降は lint が行う。
"""
from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

from .diagnostics import DiagBag
from .ir import (ArrangementEvent, CadenceAnn, Caesura, ChordSymbolAnn, ClefChange, DynamicMark, Event, FermataMark,
                 GraceInfo, Hairpin, HarmonyAnn, Head, Measure, Ornament, Part, Pitch, Score,
                 ScaleSetDecl, Section, SectionWord, SrcRef, Staff, TempoMark, TempoSpan, Tuplet, Voice,
                 parse_pitch)
from .plan import PlanBuilder
from .motifsig import SigError, interval_to_gs
from .theory import Key, TransposeError, is_leading_tone, tonal_shift, transpose_key, transpose_real, transpose_tonal

F = Fraction

RESERVED_NAMES = {"dyn", "tempo", "harm", "cad", "clef", "phrase", "motif", "ped", "perf", "bal",
                  "voice", "plan", "form", "lint", "grid", "arr", "idea", "scale"}
MARK_KINDS = {"dyn", "tempo", "harm", "cad", "clef", "arr", "scale"}
RESERVED_MARKS = {"ped", "perf", "bal", "voice"}
# song-1.7（演奏層 §4）で有効にする記号行。1.6 以前では、これまでどおり予約（I1690）
PERF_MARKS = {"ped", "perf", "bal"}
E_PERF = {"ped": "E1851", "bal": "E1852"}
PERF_KEYS = {"rubato": ("none", "light", "moderate"), "pedal": ("off", "harmony", "auto"),
             "lead": ("on", "off"), "arch": ("on", "off")}
PED_KINDS = ("down", "up", "change", "half")
# 第III部で有効にしたプランの記号行（v0.5）。1.x 互換モードでは E1601
PLAN_MARKS = {"plan", "phrase", "idea", "motif", "form"}
CLASSICAL_ROLES = {"melody", "inner", "bass", "accomp"}
LEGACY_SECTION_ATTRS = {"bars", "key", "meter", "dyn", "swing", "fill", "kime", "solo", "human", "group"}
# 1.x のトラック属性（ミックス・自動編曲の指示）。橋のレンダラが使う。IR では Voice.attrs に保持する
TRACK_RENDER_ATTRS = {"pan", "level", "reverb", "human", "voicing", "range", "style", "rate"}
# 音価名（1.x）。付点は音価名にだけ付けられる（E5:q.）
DUR_NAMES = {"w": 16, "h": 8, "q": 4, "e": 2}
# grid: のレーン → GM ドラムの音高（README D-41）
DRUM_LANES = {"bd": 36, "sn": 38, "hh": 42, "oh": 46, "cr": 49, "rd": 51, "lt": 45, "ht": 50}
LANE_ORDER = ["bd", "sn", "hh", "oh", "cr", "rd", "lt", "ht"]
HH_OPEN = 46
# 1.x の編曲属性の写し方（README D-72）。fill= の値 → セクション内の小節番号の列
LEGACY_FILL_BARS = {"end": lambda n: [n], "half": lambda n: sorted({max(1, n // 2), n})}
LEGACY_FILL_NONE = {"none", "off", "0", "no"}
LEGACY_KIME_STEP_BASE = 0  # kime=小節:ステップ のステップは 0 始まり（README D-73）
ARR_KINDS = {"fill", "kime", "drop"}
V16_SECTION_ATTRS = {"pickup", "last", "rep", "volta", "fine", "segno", "coda", "tocoda", "jump",
                     "jump_repeats", "tempo", "bar", "q", "h", "e", "q.", "h.", "e.",
                     "derive", "tonal", "real", "dir"}  # derive 系は第III部 §26.3（v0.5）
CLASSICAL_FORBIDDEN = {"swing", "fill", "kime", "solo", "human"}
JUMPS = {"dc", "dc_fine", "ds", "ds_fine", "ds_coda"}
DYN_LEVELS = {"ppp", "pp", "p", "mp", "mf", "f", "ff", "fff"}
DYN_ACCENTS = {"sf", "sfz", "fz", "rfz", "fp", "sfp"}
CAD_TYPES = {"PAC", "IAC", "HC", "DC", "PC", "EC"}
# D-F5-1（song16 scale: 構文）。音の集合の語彙。lint/profiles/impressionist.json の scale_sets.sets と同じ名前・音程パターンを持つ。
# プロファイル JSON は lint（S4）だけが読むのに対し、パーサ（S1/S2）は lint モジュールを import しない
# （lint.engine が parser を import するため、逆方向の import は循環する）。そのため、このパーサ側の表を scale: 構文自身の
# 解釈のために独立に持つ（D-F5-1。値は impressionist.json と同期を取ること。変える場合は両方を更新）。
SCALE_SETS = {
    "whole_tone": [0, 2, 4, 6, 8, 10],
    "whole_tone_0": [0, 2, 4, 6, 8, 10],
    "whole_tone_1": [1, 3, 5, 7, 9, 11],
    "pentatonic_major": [0, 2, 4, 7, 9],
    "octatonic": [0, 1, 3, 4, 6, 7, 9, 10],
    "dorian": [0, 2, 3, 5, 7, 9, 10],
    "phrygian": [0, 1, 3, 5, 7, 8, 10],
    "lydian": [0, 2, 4, 6, 7, 9, 11],
    "mixolydian": [0, 2, 4, 5, 7, 9, 10],
}
SCALE_RE = re.compile(r"^([A-Za-z_][\w]*)(?:@([A-Ga-g](?:#|b)?-?\d*))?$")
TEMPO_TABLE = {"largo": 50, "adagio": 60, "andante": 76, "andantino": 84, "moderato": 100,
               "allegretto": 108, "allegro": 132, "vivace": 152, "presto": 176}
BEAT_UNITS = {"q": F(1), "h": F(2), "e": F(1, 2), "q.": F(3, 2), "h.": F(3), "e.": F(3, 4)}
ART = {"st": "staccato", "stst": "staccatissimo", "ten": "tenuto", "port": "portato",
       "acc": "accent", "marc": "marcato"}
AUX = {"#": 1, "b": -1, "n": 0, "x": 2, "bb": -2}
PIANO_SOURCES = {"salamander", "piano", "keystation", "grand"}


def is_percussion_source(source: str) -> bool:
    return source.lower().startswith("gm:kit")
PIANO_RANGE = (Pitch("A", 0, 0), Pitch("C", 0, 8))
SUPPORTED_DENOMS = {1, 2, 4, 8, 16}

NUM = r"(?:VII|VI|V|IV|III|II|I|vii|vi|v|iv|iii|ii|i)"
RN_RE = re.compile(
    rf"^(?:Cad64|NC|=|N6?|It6?|Fr43|Fr6|Ger65|Ger6|"
    rf"(?:b|#)?{NUM}(?:o|°|ø|/o|\+|%|h)?(?:7|6|64|65|43|42|2|9|11|13)?(?:\[[^\]]*\])?"
    rf"(?:/(?:b|#)?{NUM})*)$")
POS_RE = re.compile(r"^(?:(?P<sec>[A-Za-z_][\w\-]*):)?(?P<m>\d+)\.(?P<b>end|\d+)"
                    r"(?:\+(?P<s>\d+(?:/\d+)?))?$")
LINE_RE = re.compile(r"^\s*([A-Za-z_][\w\-]*)(?:\s+([A-Za-z_][\w\-]*))?\s*:(.*)$")
UNIT_RE = re.compile(r"^(q|h|e)(\.)?=(\d+(?:\.\d+)?)$")


# ------------------------------------------------------------------ 補助関数
def strip_comment(line: str) -> str:
    """行頭または空白の直後の # から行末までを注釈として捨てる（F#4 の # は残す）。"""
    in_q = False
    for i, ch in enumerate(line):
        if ch == '"':
            in_q = not in_q
        elif ch == "#" and not in_q and (i == 0 or line[i - 1].isspace()):
            return line[:i]
    return line


def is_pow2(x: Fraction) -> bool:
    x = F(x)
    if x <= 0:
        return False
    n, d = x.numerator, x.denominator
    return (n & (n - 1)) == 0 and (d & (d - 1)) == 0 and (n == 1 or d == 1)


def representable(written_steps: Fraction) -> bool:
    """2^k × (1, 3/2, 7/4) なら1つの音符記号で書ける。"""
    for mult in (F(1), F(3, 2), F(7, 4)):
        if is_pow2(F(written_steps) / mult):
            return True
    return False


def fmt_steps(x: Fraction) -> str:
    x = F(x)
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


KEY_RE = re.compile(r"^([A-Ga-g])(#|b)?(m|min|minor|maj|major)?$")
FIFTHS = {"F": -1, "C": 0, "G": 1, "D": 2, "A": 3, "E": 4, "B": 5}


def parse_key(text: str) -> Optional[Tuple[Tuple[int, str], Tuple[str, str]]]:
    m = KEY_RE.match(text)
    if not m:
        return None
    letter, acc, suf = m.group(1), m.group(2) or "", m.group(3)
    minor = (suf in ("m", "min", "minor")) or (letter.islower() and suf is None)
    tonic = letter.upper() + acc
    fifths = FIFTHS[letter.upper()] + (7 if acc == "#" else -7 if acc == "b" else 0)
    if minor:
        fifths -= 3
    if not -7 <= fifths <= 7:
        return None
    mode = "minor" if minor else "major"
    return (fifths, mode), (tonic, mode)


def split_tokens(text: str) -> Optional[List[str]]:
    try:
        return shlex.split(text, posix=True)
    except ValueError:
        return None


def _group_open(s: str):
    """語の頭にある繰り返しの ( の位置（@( のスラー・gr( ap( の装飾音は除く）。無ければ None。"""
    for i, ch in enumerate(s):
        if ch == "(" and (i == 0 or s[i - 1].isspace() or s[i - 1] in "|{"):
            return i
    return None


def _group_close(s: str, i: int):
    """s[i] の繰り返しの ( に対応する ) の位置。小節線・入れ子の繰り返しがあれば None。"""
    j = i + 1
    while j < len(s):
        ch = s[j]
        if ch == "|":
            return None
        if s.startswith("gr(", j) or s.startswith("ap(", j):
            k = s.find(")", j + 3)
            if k < 0:
                return None
            j = k + 1
            continue
        if ch == "(":
            if s[j - 1] == "@":
                j += 1
                continue
            return None
        if ch == ")":
            if s[j - 1] == "@":
                j += 1
                continue
            return j
        j += 1
    return None


_NOTE_HEAD = re.compile(r"^([A-G](?:##|x|#|bb|b)?-?\d+|[rs])(.*)$")


def _apply_dur(inner: str, dur: Optional[str]) -> str:
    """音価の書いていない音・和音・休符にだけ dur（":1" など）を付ける。連符 { } と装飾音はそのまま。"""
    if not dur:
        return " ".join(inner.split())
    toks = re.findall(r"\[[^\]]*\]\S*|\{[^}]*\}|gr\([^)]*\)|ap\([^)]*\)|\S+", inner)
    out = []
    for t in toks:
        if t.startswith("[") and "]" in t:
            k = t.index("]") + 1
            out.append(t if t[k:].startswith(":") else t[:k] + dur + t[k:])
            continue
        m = _NOTE_HEAD.match(t)
        if m and not m.group(2).startswith(":"):
            out.append(m.group(1) + dur + m.group(2))
            continue
        out.append(t)
    return " ".join(out)


def _with_oct(heads, sfx):
    """@oct（v0.7）: 各音にオクターヴ上（@oct(down) は下）の音を足して和音にする。タイは元の音に揃える。"""
    d = sfx.tags.pop("oct", None) if sfx is not None else None
    if not d:
        return heads
    extra = [(Pitch(p.step, p.alter, p.octave + d), tie, numeric) for p, tie, numeric in heads]
    out, seen = [], set()
    for h in heads + extra:
        if h[0].midi not in seen:
            seen.add(h[0].midi)
            out.append(h)
    return out


# ------------------------------------------------------------------ 字句の中間形
@dataclass
class DurSpec:
    steps: Fraction  # 付点込みの書かれたステップ
    trip: bool
    text: str


@dataclass
class Suffix:
    tie: bool = False
    accent: bool = False
    ghost: bool = False
    artic: set = field(default_factory=set)
    orns: list = field(default_factory=list)
    fermata: Optional[str] = None
    slur_open: int = 0
    slur_close: int = 0
    tags: dict = field(default_factory=dict)


@dataclass
class NoteItem:
    heads: list  # [(Pitch, tie, numeric)]
    chord: bool
    dur: DurSpec
    sfx: Suffix
    col: int
    text: str


@dataclass
class RestItem:
    kind: str  # r|s|R
    dur: Optional[DurSpec]
    sfx: Suffix
    col: int
    text: str


@dataclass
class TupletItem:
    actual: Optional[int]
    normal: Optional[int]
    items: list
    col: int
    text: str
    ok: bool = True


@dataclass
class GraceItem:
    style: str
    pitches: list  # [(Pitch, Optional[steps])]
    col: int
    text: str


@dataclass
class ParseResult:
    score: Score
    diags: DiagBag
    legacy: bool
    mode: str
    lint_opts: Dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.diags.has_errors(stages={"S1", "S2"})


# ------------------------------------------------------------------ 音符行の字句解析
class VoiceScanner:
    def __init__(self, P: "Parser", text: str, line: int, col0: int, sec: str, track: str,
                 bar_label):
        self.P, self.s, self.n, self.i = P, text, len(text), 0
        self.line, self.col0, self.sec, self.track = line, col0, sec, track
        self.bar_label = bar_label  # ローカルの小節 index -> セクション内の小節番号
        self.cur_bar = 0
        self._e1601 = False

    def col(self, i: int) -> int:
        return self.col0 + i

    def diag(self, code, msg, i, hint=None):
        self.P.d.add(code, msg, line=self.line, col=self.col(i), section=self.sec,
                     track=self.track, bar=self.bar_label(self.cur_bar), hint=hint)

    def legacy_only(self, i, what):
        if self.P.legacy and not self._e1601:
            self._e1601 = True
            self.diag("E1601", f"{what} は 1.6 の構文です", i,
                      hint="先頭に version: 1.6 を書いてください")

    def skip_ws(self):
        while self.i < self.n and self.s[self.i].isspace():
            self.i += 1

    def parse_line(self):
        bars: List[list] = [[]]
        while True:
            self.skip_ws()
            if self.i >= self.n:
                break
            if self.s[self.i] == "|":
                bars.append([])
                self.cur_bar += 1
                self.i += 1
                continue
            it = self.item(0)
            if it is not None:
                bars[-1].append(it)
        ended = len(bars) > 1 and not bars[-1]
        if ended:
            bars.pop()
        return bars, ended

    def item(self, depth: int):
        ch = self.s[self.i]
        if ch == "{":
            return self.tuplet(depth + 1)
        if ch == "}":
            self.diag("E1600", "対応する { の無い } です", self.i)
            self.i += 1
            return None
        if self.s.startswith("gr(", self.i) or self.s.startswith("ap(", self.i):
            return self.grace()
        if ch == "[":
            return self.chord()
        start = self.i
        w = self.word()
        if not w:
            self.i += 1
            return None
        return self.parse_word(w, start)

    def word(self) -> str:
        start, depth = self.i, 0
        while self.i < self.n:
            ch = self.s[self.i]
            if depth == 0 and (ch.isspace() or ch in "|{}"):
                break
            prev_at = self.i > start and self.s[self.i - 1] == "@"
            if ch == "(" and not prev_at:
                depth += 1
            elif ch == ")" and not prev_at:
                depth = max(0, depth - 1)
            self.i += 1
        return self.s[start:self.i]

    def tuplet(self, depth: int):
        start = self.i
        self.legacy_only(start, "連符グループ { }")
        self.i += 1
        m = re.match(r"(\d+):(\d+)", self.s[self.i:])
        actual = normal = None
        if not m or int(m.group(1)) < 2 or int(m.group(2)) < 1:
            self.diag("E1600", "連符の比（例 {3:2 …}）がありません", start)
        else:
            actual, normal = int(m.group(1)), int(m.group(2))
            self.i += m.end()
        if depth > 2:
            self.diag("E1623", f"連符の入れ子が深さ {depth} です（上限 2）", start)
        items, ok = [], depth <= 2
        while True:
            self.skip_ws()
            if self.i >= self.n:
                self.diag("E1622", "連符が閉じていません（連符は小節をまたげません）", start)
                ok = False
                break
            ch = self.s[self.i]
            if ch == "}":
                self.i += 1
                break
            if ch == "|":
                self.diag("E1622", "連符が小節線をまたいでいます", start,
                          hint="連符は1小節の中で閉じてください")
                ok = False
                break
            it = self.item(depth)
            if it is not None:
                items.append(it)
        return TupletItem(actual, normal, items, self.col(start), self.s[start:self.i],
                          ok and actual is not None)

    def pitch(self, txt: str, i: int):
        p = parse_pitch(txt)
        if p is not None:
            return p, False
        if re.fullmatch(r"\d{1,3}", txt) and 0 <= int(txt) <= 127:
            if self.P.mode == "classical":
                self.diag("E1612", f"古典派モードでは MIDI 番号 {txt} で音高を書けません", i,
                          hint=f"音名で書いてください（{Pitch.from_midi(int(txt)).name} など）")
            return Pitch.from_midi(int(txt)), True
        self.diag("E1600", f"音高 '{txt}' を解釈できません", i)
        return None, False

    def chord(self):
        start = self.i
        end = self.s.find("]", self.i)
        if end < 0:
            self.diag("E1600", "和音の ] がありません", start)
            self.i = self.n
            return None
        inner = self.s[self.i + 1:end]
        self.i = end + 1
        heads = []
        for mt in re.finditer(r"\S+", inner):
            tok = mt.group()
            tie = tok.endswith("~")
            p, numeric = self.pitch(tok.rstrip("~"), start + 1 + mt.start())
            if p is not None:
                heads.append((p, tie, numeric))
        if not heads:
            self.diag("E1600", "空の和音です", start)
        rs = self.i
        w = self.word()
        dur, sfx = self.dur_and_suffix(w, rs)
        if heads and dur is not None:
            return NoteItem(_with_oct(heads, sfx), True, dur, sfx, self.col(start), self.s[start:self.i])
        return None

    def grace(self):
        start = self.i
        style = "acciaccatura" if self.s.startswith("gr(", start) else "appoggiatura"
        self.legacy_only(start, "装飾音 gr()/ap()")
        end = self.s.find(")", start + 3)
        if end < 0:
            self.diag("E1600", "装飾音の ) がありません", start)
            self.i = self.n
            return None
        inner = self.s[start + 3:end]
        self.i = end + 1
        pitches = []
        for mt in re.finditer(r"\S+", inner):
            tok = mt.group()
            mm = re.match(r"^([^:]+)(?::(\d+(?:/\d+)?))?$", tok)
            if not mm:
                self.diag("E1600", f"装飾音 '{tok}' を解釈できません", start)
                continue
            p, _ = self.pitch(mm.group(1), start + 3 + mt.start())
            steps = None
            if mm.group(2):
                steps = F(mm.group(2))
                if not is_pow2(F(steps).denominator):
                    self.diag("E1605", "装飾音の音価の分母が2のべきではありません", start)
                    steps = None
            if p is not None:
                pitches.append((p, steps))
        if not pitches:
            self.diag("E1600", "装飾音が空です", start)
            return None
        return GraceItem(style, pitches, self.col(start), self.s[start:self.i])

    def dur_and_suffix(self, w: str, start: int):
        if not w.startswith(":"):
            self.diag("E1600", "音価（:N）がありません", start)
            return None, None
        m = re.match(r":(?:(\d+(?:/\d+)?)|([whqe]))(\.*)(t?)", w)
        if not m:
            self.diag("E1600", f"音価 '{w}' を解釈できません", start)
            return None, None
        dots = len(m.group(3))
        if m.group(1):
            dtxt = m.group(1)
            if dots:
                self.diag("E1600", f"付点は音価名（w/h/q/e）にだけ付けられます（'{w}'）", start,
                          hint=f"E5:q. のように音価名で書くか、付点込みのステップ数"
                               f"（{fmt_steps(F(dtxt) * 3 / 2)}）で書いてください")
                return None, None
            if "/" in dtxt:
                self.legacy_only(start, "分数のステップ")
            steps = F(dtxt)
            if steps <= 0:
                self.diag("E1600", "音価が 0 です", start)
                return None, None
            if not is_pow2(F(steps.denominator)):
                self.diag("E1605", f"ステップ {dtxt} の分母が2のべきではありません", start,
                          hint="連符グループ {3:2 …} を使ってください")
                return None, None
        else:
            if dots > 1:
                self.diag("E1600", f"付点は1つまでです（'{w}'）", start)
                return None, None
            steps = F(DUR_NAMES[m.group(2)]) * (F(3, 2) if dots else 1)
        sfx = self.suffix(w[m.end():], start + m.end())
        return DurSpec(steps, bool(m.group(4)), m.group(0)), sfx

    def suffix(self, t: str, i0: int) -> Suffix:
        sfx = Suffix()
        j = 0
        while j < len(t):
            ch = t[j]
            if ch == "~":
                sfx.tie = True
                j += 1
            elif ch == "!":
                sfx.accent = True
                j += 1
            elif ch == ",":
                sfx.ghost = True
                j += 1
            elif ch == "@":
                self.legacy_only(i0 + j, "@ 修飾子")
                j += 1
                if j < len(t) and t[j] == "(":
                    sfx.slur_open += 1
                    j += 1
                    continue
                if j < len(t) and t[j] == ")":
                    sfx.slur_close += 1
                    j += 1
                    continue
                mm = re.match(r"m=([A-Za-z0-9_]+)", t[j:])
                if mm:
                    sfx.tags["motif"] = mm.group(1)
                    self.diag("I1690", "@m= は予約された構文のため無視しました", i0 + j)
                    j += mm.end()
                    continue
                mm = re.match(r"([a-z]+)(?:\(([^)]*)\))?", t[j:])
                if not mm:
                    self.diag("E1600", "@ の後の修飾子を解釈できません", i0 + j)
                    break
                j += mm.end()
                self.apply_mod(sfx, mm.group(1), mm.group(2), i0 + j)
            else:
                self.diag("E1600", f"解釈できない文字 '{ch}'", i0 + j)
                break
        return sfx

    def apply_mod(self, sfx: Suffix, name: str, opts: Optional[str], i: int):
        if name in ART and opts is None:
            sfx.artic.add(ART[name])
        elif name == "fer":
            shape = (opts or "normal").strip()
            if shape not in ("normal", "short", "long"):
                self.diag("E1600", f"@fer の形 '{shape}' は使えません（short/long）", i)
            else:
                sfx.fermata = shape
        elif name == "tr":
            o = Ornament("trill")
            for op in (opts.split(",") if opts else []):
                op = op.strip()
                if op == "nach":
                    o.nachschlag = True
                elif op in ("start=main", "start=upper"):
                    o.start = op.split("=")[1]
                elif op.startswith("aux=") and op[4:] in AUX:
                    o.aux_alter = AUX[op[4:]]
                else:
                    self.diag("E1600", f"@tr のオプション '{op}' は使えません", i)
            sfx.orns.append(o)
        elif name in ("mord", "prall", "invturn", "arp") and opts is None:
            sfx.orns.append(Ornament({"mord": "mordent", "prall": "prall",
                                      "invturn": "invturn", "arp": "arp"}[name]))
        elif name == "oct":
            # v0.7（項目3）: オクターヴの重ね。C2:1@oct は [C2 C3]:1、@oct(down) は1オクターヴ下を足す
            if not self.P.v17:
                self.diag("E1600", "@oct は song-1.7 の構文です（version: 1.7 を書いてください）", i)
            elif opts not in (None, "down"):
                self.diag("E1600", f"@oct のオプション '{opts}' は使えません（@oct か @oct(down)）", i)
            else:
                sfx.tags["oct"] = -1 if opts == "down" else 1
        elif name == "turn":
            if opts is None:
                sfx.orns.append(Ornament("turn"))
            elif opts.strip() == "after":
                sfx.orns.append(Ornament("turn_after"))
            else:
                self.diag("E1600", f"@turn のオプション '{opts}' は使えません", i)
        else:
            self.diag("E1600", f"未知の修飾子 @{name}", i)

    def parse_word(self, w: str, start: int):
        if w == "R" or w.startswith("R@"):
            self.legacy_only(start, "全休符 R")
            sfx = self.suffix(w[1:], start + 1) if len(w) > 1 else Suffix()
            return RestItem("R", None, sfx, self.col(start), w)
        m = re.match(r"^([rs])(:.*)$", w)
        if m:
            if m.group(1) == "s":
                self.legacy_only(start, "見えない休符 s:")
            dur, sfx = self.dur_and_suffix(m.group(2), start + 1)
            if dur is None:
                return None
            return RestItem(m.group(1), dur, sfx, self.col(start), w)
        m = re.match(r"^([A-G](?:##|x|#|bb|b)?-?\d+|\d{1,3})(.*)$", w)
        if m:
            p, numeric = self.pitch(m.group(1), start)
            if p is None:
                return None
            dur, sfx = self.dur_and_suffix(m.group(2), start + len(m.group(1)))
            if dur is None:
                return None
            heads = _with_oct([(p, False, numeric)], sfx)
            return NoteItem(heads, len(heads) > 1, dur, sfx, self.col(start), w)
        self.diag("E1600", f"トークン '{w}' を解釈できません", start)
        return None


# ------------------------------------------------------------------ パーサ本体
@dataclass
class RawSection:
    line: int
    col: int
    text: str
    body: list = field(default_factory=list)  # [(line_no, text)]


@dataclass
class TrackDecl:
    name: str
    part: str
    staff: int
    voice: int
    role: str
    auto: bool
    line: int


class Parser:
    def __init__(self, text: str):
        self.text = text
        self.d = DiagBag()
        self.legacy = True
        self.version = None
        self.mode = "default"
        self.meta: Dict[str, object] = {}
        self.lint_opts: Dict[str, str] = {}
        self.parts: Dict[str, Part] = {}
        self.tracks: Dict[str, TrackDecl] = {}
        self.voices: Dict[str, Voice] = {}
        self.header_tempo: Optional[int] = None
        self.score: Optional[Score] = None
        self._tcount: Dict[str, int] = {}
        self._broken = False
        self.key_parser = parse_key
        self.planb = PlanBuilder(self)
        self._derive_fix: list = []  # 長調→短調の派生で、導音を後で直す候補（§26.4 の 4）
        self.v17 = False  # version: 1.7（演奏層の文法を使える）
        self.perf_dir: Optional[dict] = None  # 演奏層の指示（perf・ped・bal）。無ければ None
        self.lead_order: Optional[List[str]] = None  # v1.0（B1・B2）: lead_order:
        self.lead_order_line: Optional[int] = None
        self.sources: Dict[str, dict] = {}  # v1.0（M2b）: source:
        self.borrows: List[dict] = []  # v1.0（M2b）: borrow TRACK: SRC a-b op=…

    # ---------------- 全体の流れ
    def run(self) -> ParseResult:
        header, raws = self.scan_lines()
        self.detect_version(header)
        self.parse_header(header)
        self.score = Score(meta=self.meta)
        self.score.parts = list(self.parts.values())
        self.build_sections(raws)
        self.setup_derive(raws)
        self.mark_barlines()
        self.parse_bodies(raws)
        self.parse_chords()
        self.score.invalidate()
        self.build_section_arrangement()
        self.resolve_ties()
        self.resolve_slurs()
        self.collect_onsets()
        self.parse_all_marks(raws)
        self.finish_derive(raws)
        self.distribute_fermatas()
        self.resolve_tempo()
        self.post_checks()
        self.score.invalidate()
        self.score.plan = self.planb.compile()
        self.score.perf = self.perf_dir
        # v1.0: IR JSON には出さない付属の情報（lint だけが使う。書かない楽譜では空）
        self._check_lead_order()
        self.score.lead_order = list(self.lead_order or [])
        self.score.sources = dict(self.sources)
        self.score.borrows = list(self.borrows)
        return ParseResult(self.score, self.d, self.legacy, self.mode, self.lint_opts)

    # ---------------- 行の分類
    def scan_lines(self):
        header, raws, cur = [], [], None
        for i, raw in enumerate(self.text.splitlines(), start=1):
            line = strip_comment(raw).rstrip()
            s = line.strip()
            if not s:
                continue
            if s.startswith("["):
                if not s.endswith("]"):
                    self.d.add("E1600", "セクション見出しの ] がありません", line=i, col=1)
                    continue
                cur = RawSection(i, line.index("[") + 1, s[1:-1].strip())
                raws.append(cur)
            elif cur is None:
                header.append((i, line))
            else:
                cur.body.append((i, line))
        return header, raws

    def detect_version(self, header):
        """版の判定。実物の 1.x は `version: 1.5` の形。`format: song-1.6` も別名として受け付ける。
        行が無ければ 1.x 互換の最新（1.5）として読む（README D-40）。"""
        found = []
        for ln, line in header:
            k, _, v = line.partition(":")
            k, v = k.strip(), v.strip()
            if k not in ("format", "version"):
                continue
            mt = re.fullmatch(r"(?:song-)?1\.(\d+)", v)
            if not mt:
                self.d.add("E1600", f"{k} '{v}' を解釈できません（例 version: 1.6）", line=ln, col=1)
                continue
            found.append((ln, int(mt.group(1))))
        if found:
            if len({mn for _, mn in found}) > 1:
                self.d.add("E1600", "版の宣言が食い違っています", line=found[1][0], col=1)
            ln, minor = found[0]
            if minor > 7:
                self.d.add("E1600", f"1.{minor} はこの実装より新しい版です", line=ln, col=1)
            self.legacy = minor < 6
            self.v17 = minor >= 7
            self.version = f"song-1.{minor}"
        else:
            self.version = "song-1.5"
        self.meta["format"] = self.version

    # ---------------- ヘッダ
    def parse_header(self, header):
        for ln, line in header:
            key, sep, val = line.partition(":")
            key, val = key.strip(), val.strip()
            if not sep:
                self.d.add("E1600", "ヘッダ行を解釈できません（key: value の形）", line=ln, col=1)
                continue
            if key in ("format", "version"):
                continue
            if key == "mode":
                if self.legacy:
                    self.d.add("E1601", "mode: は 1.6 の構文です", line=ln, col=1)
                elif val not in ("classical", "default"):
                    self.d.add("E1600", f"mode '{val}' は使えません（classical/default）", line=ln, col=1)
                else:
                    self.mode = val
        self.meta["mode"] = self.mode
        for ln, line in header:
            key, _, val = line.partition(":")
            key, val = key.strip(), val.strip()
            if key in ("format", "version", "mode"):
                continue
            if key == "title":
                toks = split_tokens(val)
                self.meta["title"] = " ".join(toks) if toks else val
            elif key == "tempo":
                if not re.fullmatch(r"\d+", val) or not 30 <= int(val) <= 300:
                    self.d.add("E1600", f"tempo: {val} は 30–300 の整数で書いてください", line=ln, col=1)
                else:
                    self.header_tempo = int(val)
            elif key == "lint":
                if self.legacy:
                    self.d.add("E1601", "lint: は 1.6 の構文です", line=ln, col=1)
                    continue
                for tok in split_tokens(val) or []:
                    k, _, v = tok.partition("=")
                    self.lint_opts[k] = v
            elif key == "part":
                self.parse_part(ln, val)
            elif key == "track":
                self.parse_track(ln, val)
            elif key == "perf" and self.v17:
                # song-1.7（演奏層 §4）: 曲全体の演奏の指示
                self._perf_opts(val, ln, None, header=True)
            elif key == "pattern" and self.v17:
                # v0.7（項目7-1）: 音型の定義。pattern: wave = C2 G2 C3 Eb3 G3 Eb3 C3 G2
                self._pattern_def(val, ln)
            elif key == "lead_order" and not self.legacy:
                # v1.0（B1・B2）: 合奏の骨格で旋律を選ぶ優先順（トラック名を空白で並べる）
                names = val.split()
                bad = [x for x in names if not re.fullmatch(r"[A-Za-z_][\w\-]*", x)]
                if not names or bad:
                    self.d.add("E1600", "lead_order: にはトラック名を空白で並べてください（例 lead_order: prh v1）",
                               line=ln, col=1)
                else:
                    self.lead_order = names
                    self.lead_order_line = ln
            elif key == "source" and not self.legacy:
                # v1.0（M2b）: 編曲の原曲。source: ID = corpus:CORPUS_ID bars=a-b hand=rh
                self._source_def(val, ln)
            elif key in ("form", "motif"):
                # 第III部（v0.5）: 形式プランと動機辞典
                if self.legacy:
                    self.d.add("E1601", f"{key}: は 1.6 の構文です", line=ln, col=1,
                               hint="先頭に version: 1.6 を書いてください")
                elif key == "form":
                    self.planb.header_form(ln, val)
                else:
                    self.planb.header_motif(ln, val)
            else:
                self.meta.setdefault("extra", {})[key] = val
                if not self.legacy:
                    self.d.add("I1691", f"未知のヘッダ '{key}' を無視しました", line=ln, col=1)
        if self.mode == "classical":
            self.lint_opts.setdefault("profile", "beethoven_early")
            self.lint_opts.setdefault("level", "full")
        else:
            self.lint_opts.setdefault("level", "basic")
        self.meta["initial_tempo"] = F(self.header_tempo or 120)

    def _check_lead_order(self):
        if not self.lead_order:
            return
        bad = [x for x in self.lead_order if x not in self.tracks]
        if bad:
            self.d.add("E1600", f"lead_order: のトラック {', '.join(bad)} は宣言されていません",
                       line=self.lead_order_line, col=1)
            self.lead_order = [x for x in self.lead_order if x in self.tracks]

    def _borrow_line(self, sec, ln, scope, body, col0):
        """v1.0（M2b）: `borrow rh: chopin_b56 9-24 op=copy`（原曲の小節 9–24 をこのセクションの頭から借りる）。
        op は copy / octave(+1) / octave(-1) / orn-strip（装飾音を省いたことの明記。照合では装飾音を見ない）。"""
        toks = body.split()
        if scope is None or scope not in self.tracks:
            self.d.add("E1600", "borrow の形は 'borrow トラック: 原曲 a-b op=copy' です（トラックが必要）", line=ln, col=1,
                       section=sec.id)
            return
        m = re.fullmatch(r"(\d+)-(\d+)", toks[1]) if len(toks) >= 2 else None
        if not toks or not m or int(m.group(1)) > int(m.group(2)):
            self.d.add("E1600", "borrow の形は 'borrow トラック: 原曲 a-b op=copy' です", line=ln, col=1, section=sec.id)
            return
        op = "copy"
        at = 1
        for t in toks[2:]:
            k, _, v = t.partition("=")
            if k == "op" and re.fullmatch(r"copy|orn-strip|octave\([+-]\d\)", v):
                op = v
            elif k == "at" and v.isdigit() and int(v) >= 1:
                at = int(v)
            else:
                self.d.add("E1600", f"borrow の項目 '{t}' を解釈できません（op=copy|octave(+1)|octave(-1)|orn-strip、at=小節）",
                           line=ln, col=1, section=sec.id)
        self.borrows.append({"section": sec.id, "track": scope, "source": toks[0],
                             "bars": [int(m.group(1)), int(m.group(2))], "op": op, "at": at, "line": ln})

    def _source_def(self, val: str, ln: int):
        """v1.0（M2b）: `source: chopin_b56 = corpus:chopin_waltz_em_b56 bars=9-24 hand=rh`。
        中身（原曲の読み取りと照合）は lint/s5_arrange.py が行う。ここでは形だけを検査して覚える。"""
        left, eq, right = val.partition("=")
        sid = left.strip()
        toks = right.split()
        if not eq or not re.fullmatch(r"[A-Za-z_][\w\-]*", sid) or not toks or not toks[0].startswith("corpus:"):
            self.d.add("E1600", "source: の形は 'ID = corpus:コーパスの ID bars=a-b hand=rh' です", line=ln, col=1)
            return
        ent = {"id": sid, "corpus": toks[0][7:], "bars": None, "hand": "rh", "line": ln}
        for t in toks[1:]:
            k, _, v = t.partition("=")
            m = re.fullmatch(r"(\d+)-(\d+)", v) if k == "bars" else None
            if k == "bars" and m and int(m.group(1)) <= int(m.group(2)):
                ent["bars"] = [int(m.group(1)), int(m.group(2))]
            elif k == "hand" and v in ("rh", "lh"):
                ent["hand"] = v
            else:
                self.d.add("E1600", f"source: の項目 '{t}' を解釈できません（bars=a-b、hand=rh|lh）", line=ln, col=1)
        if sid in self.sources:
            self.d.add("E1600", f"source: の ID '{sid}' が重複しています", line=ln, col=1)
            return
        self.sources[sid] = ent

    def parse_part(self, ln, val):
        if self.legacy:
            self.d.add("E1601", "part: は 1.6 の構文です", line=ln, col=1)
            return
        left, eq, right = val.partition("=")
        pid = left.strip()
        toks = split_tokens(right) if eq else None
        if not re.fullmatch(r"[A-Za-z_][\w\-]*", pid) or not toks:
            self.d.add("E1600", "part: の形は 'id = 音源 属性…' です", line=ln, col=1)
            return
        if pid in self.parts or pid in self.tracks:
            self.d.add("E1600", f"名前 '{pid}' が重複しています", line=ln, col=1)
            return
        source = toks[0]
        attrs = dict(t.partition("=")[::2] for t in toks[1:])
        staves = int(attrs.get("staves", "1")) if attrs.get("staves", "1").isdigit() else 0
        if not 1 <= staves <= 4:
            self.d.add("E1600", "staves= は 1–4 で書いてください", line=ln, col=1)
            staves = 1
        clefs = attrs.get("clefs")
        clef_list = clefs.split(",") if clefs else (["G", "F"] if staves == 2 else ["G"] * staves)
        if len(clef_list) != staves or any(c not in ("G", "F", "C3", "C4") for c in clef_list):
            self.d.add("E1600", "clefs= は段数と同じ個数の G/F/C3/C4 で書いてください", line=ln, col=1)
            clef_list = (["G", "F"] + ["G"] * 4)[:staves]
        rng = self.default_range(source)
        if "range" in attrs:
            mt = re.fullmatch(r"(\S+?)-(\S+)", attrs["range"])
            lo = parse_pitch(mt.group(1)) if mt else None
            hi = parse_pitch(mt.group(2)) if mt else None
            if lo is None or hi is None:
                self.d.add("E1600", "range= は 'A0-C8' の形で書いてください", line=ln, col=1)
            else:
                rng = (lo, hi)
        known = {"staves", "clefs", "name", "range", "kind", "transpose"}
        for k in attrs:
            if k not in known:
                self.d.add("E1600", f"part: の属性 '{k}' は使えません", line=ln, col=1)
        # v1.0（B3・B4）: kind=（パートの種別）と transpose=（実音 = 記譜音 + transpose 半音）
        kind = None
        if "kind" in attrs:
            from .parts import KINDS
            if attrs["kind"] not in KINDS:
                self.d.add("E1600", f"kind= は {'/'.join(KINDS)} のどれかで書いてください", line=ln, col=1)
            else:
                kind = attrs["kind"]
        transpose = 0
        if "transpose" in attrs:
            if not re.fullmatch(r"[+-]?\d{1,2}", attrs["transpose"]) or abs(int(attrs["transpose"])) > 36:
                self.d.add("E1600", "transpose= は半音の整数（-36〜36。例 transpose=-12）で書いてください", line=ln, col=1)
            else:
                transpose = int(attrs["transpose"])
        self.parts[pid] = Part(pid, attrs.get("name", pid), source, rng,
                               [Staff(i + 1, clef_list[i]) for i in range(staves)],
                               percussion=is_percussion_source(source), kind=kind, transpose=transpose)

    @staticmethod
    def default_range(source: str):
        s = source.lower()
        if s in PIANO_SOURCES:
            return PIANO_RANGE
        mt = re.fullmatch(r"gm:(\d+)", s)
        if mt and 0 <= int(mt.group(1)) <= 7:
            return PIANO_RANGE
        return None

    def parse_track(self, ln, val):
        left, eq, right = val.partition("=")
        name = left.strip()
        toks = split_tokens(right) if eq else None
        if not re.fullmatch(r"[A-Za-z_][\w\-]*", name) or not toks:
            self.d.add("E1600", "track: の形は '名前 = 音源 属性…' です", line=ln, col=1)
            return
        if not self.legacy and name in RESERVED_NAMES:
            self.d.add("E1604", f"'{name}' は予約語のためトラック名に使えません", line=ln, col=1,
                       track=name)
            return
        if name in self.tracks or name in self.parts:
            self.d.add("E1600", f"名前 '{name}' が重複しています", line=ln, col=1)
            return
        target = toks[0]
        attrs = {}
        for t in toks[1:]:
            k, _, v = t.partition("=")
            attrs[k] = v
        for k in attrs:
            if k in ("staff", "voice", "auto") and self.legacy:
                self.d.add("E1601", f"track の {k}= は 1.6 の構文です", line=ln, col=1, track=name)
            elif k == "human" and self.mode == "classical":
                self.d.add("E1681", "古典派モードでは human= は使えません（揺れは演奏層に任せます）",
                           line=ln, col=1, track=name)
            elif k not in ("staff", "voice", "auto", "role") and k not in TRACK_RENDER_ATTRS:
                if not self.legacy:
                    self.d.add("E1600", f"track の属性 '{k}' は使えません", line=ln, col=1, track=name)
        role = attrs.get("role", "")
        auto_attr = attrs.get("auto")
        if auto_attr not in (None, "on", "off"):
            self.d.add("E1600", "auto= は on/off で書いてください", line=ln, col=1, track=name)
            auto_attr = None
        auto = (auto_attr == "on") if self.mode == "classical" else (auto_attr != "off")
        if role == "figuration" and not self.v17:
            self.d.add("E1600", "role=figuration は song-1.7 の構文です（version: 1.7 を書いてください）",
                       line=ln, col=1, track=name)
        elif self.mode == "classical" and role not in CLASSICAL_ROLES and role != "figuration" and auto_attr != "on":
            self.d.add("E1600", f"古典派モードの role は melody/inner/bass/accomp/figuration です（'{role}'）",
                       line=ln, col=1, track=name)
        if target in self.parts:
            part = self.parts[target]
            try:
                staff, voice = int(attrs.get("staff", "1")), int(attrs.get("voice", "1"))
            except ValueError:
                self.d.add("E1600", "staff=/voice= は整数で書いてください", line=ln, col=1, track=name)
                return
            if not 1 <= staff <= len(part.staves) or not 1 <= voice <= 4:
                self.d.add("E1600", f"staff={staff} voice={voice} はパート '{target}' の範囲外です",
                           line=ln, col=1, track=name)
                return
            for t in self.tracks.values():
                if (t.part, t.staff, t.voice) == (target, staff, voice):
                    self.d.add("E1603", f"(part={target}, staff={staff}, voice={voice}) は "
                                        f"トラック '{t.name}' と重複しています",
                               line=ln, col=1, track=name)
                    return
        else:
            part = Part(name, name, target, self.default_range(target),
                        [Staff(1, "F" if role == "bass" else "G")], implicit=True,
                        percussion=is_percussion_source(target))
            self.parts[name] = part
            staff, voice = 1, 1
        decl = TrackDecl(name, part.id, staff, voice, role, auto, ln)
        self.tracks[name] = decl
        v = Voice(name, part.id, staff, voice, role, auto,
                  attrs={k: val for k, val in attrs.items() if k not in ("staff", "voice", "auto", "role")})
        part.voices.append(v)
        self.voices[name] = v

    # ---------------- セクションと小節
    def build_sections(self, raws: List[RawSection]):
        key, key_name, ts = (0, "major"), ("C", "major"), (4, 4)
        next_m = 1
        self.section_extras: Dict[str, dict] = {}
        for idx, rs in enumerate(raws):
            toks = split_tokens(rs.text)
            if not toks or "=" in toks[0]:
                self.d.add("E1600", "セクション見出しの先頭にセクション名が必要です", line=rs.line, col=rs.col)
                rs.section = None
                continue
            sid = toks[0]
            if self.score.section(sid):
                self.d.add("E1600", f"セクション名 '{sid}' が重複しています", line=rs.line, col=rs.col)
            attrs: Dict[str, str] = {}
            flags = set()
            for t in toks[1:]:
                if "=" in t:
                    k, _, v = t.partition("=")
                    attrs[k] = v
                else:
                    flags.add(t)
            for k in list(attrs) + list(flags):
                if k in LEGACY_SECTION_ATTRS:
                    if k in CLASSICAL_FORBIDDEN and self.mode == "classical":
                        self.d.add("E1681", f"古典派モードでは {k}= は使えません", line=rs.line,
                                   col=rs.col, section=sid)
                elif k in V16_SECTION_ATTRS:
                    if self.legacy:
                        self.d.add("E1601", f"セクション属性 {k} は 1.6 の構文です", line=rs.line,
                                   col=rs.col, section=sid,
                                   hint="先頭に version: 1.6 を書いてください")
                else:
                    self.d.add("E1600", f"セクション属性 '{k}' は使えません", line=rs.line,
                               col=rs.col, section=sid)
            bars_txt = attrs.get("bars")
            if bars_txt is None or not bars_txt.isdigit() or int(bars_txt) < 1:
                self.d.add("E1600", "bars= が必要です（1以上の整数）", line=rs.line, col=rs.col,
                           section=sid)
                bars_txt = "1"
            n_bars = int(bars_txt)
            if "key" in attrs:
                pk = parse_key(attrs["key"])
                if pk is None:
                    self.d.add("E1600", f"key '{attrs['key']}' を解釈できません", line=rs.line,
                               col=rs.col, section=sid)
                else:
                    key, key_name = pk
            if "meter" in attrs:
                mt = re.fullmatch(r"(\d+)/(\d+)", attrs["meter"])
                if not mt or int(mt.group(2)) not in SUPPORTED_DENOMS or int(mt.group(1)) < 1:
                    self.d.add("E1600", f"meter '{attrs['meter']}' を解釈できません", line=rs.line,
                               col=rs.col, section=sid)
                else:
                    ts = (int(mt.group(1)), int(mt.group(2)))
            if "group" in attrs and not self.legacy:
                gtxt = attrs["group"]
                if not re.fullmatch(r"\d+(?:\+\d+)*", gtxt) or sum(int(x) for x in gtxt.split("+")) != ts[0]:
                    self.d.add("E1600", f"group={gtxt} の合計が拍子の分子 {ts[0]} と一致しません",
                               line=rs.line, col=rs.col, section=sid)
            full = F(4 * ts[0], ts[1])
            pickup = last = None
            if "pickup" in attrs:
                pv = self._steps_attr(attrs["pickup"], rs, sid, "pickup")
                if pv is not None:
                    if idx != 0:
                        self.d.add("E1600", "pickup= は最初のセクションだけに書けます（この実装の制限）",
                                   line=rs.line, col=rs.col, section=sid)
                    elif not 0 < pv / 4 < full:
                        self.d.add("E1600", "pickup= は1小節より短くしてください", line=rs.line,
                                   col=rs.col, section=sid)
                    else:
                        pickup = pv / 4
            if "last" in attrs:
                lv = self._steps_attr(attrs["last"], rs, sid, "last")
                if lv is not None:
                    if not 0 < lv / 4 < full:
                        self.d.add("E1600", "last= は1小節より短くしてください", line=rs.line,
                                   col=rs.col, section=sid)
                    else:
                        last = lv / 4
            sec = Section(sid, next_m if pickup is None else 0, n_bars, [], pickup, last, key,
                          key_name, ts, src=SrcRef(rs.line, rs.col, sid))
            # 反復・ジャンプ
            rep = attrs.get("rep")
            if rep is not None:
                if rep.isdigit() and 2 <= int(rep) <= 4:
                    sec.rep, sec.times = "both", int(rep)
                elif rep == "start":
                    sec.rep = "start"
                elif re.fullmatch(r"end(:[2-4])?", rep):
                    sec.rep = "end"
                    sec.times = int(rep[4:]) if ":" in rep else 2
                else:
                    self.d.add("E1600", f"rep={rep} は 2–4/start/end/end:N で書いてください",
                               line=rs.line, col=rs.col, section=sid)
            if "volta" in attrs:
                try:
                    sec.volta = sorted({int(x) for x in attrs["volta"].split(",")})
                except ValueError:
                    self.d.add("E1600", "volta= は 1 や 1,2 の形で書いてください", line=rs.line,
                               col=rs.col, section=sid)
            sec.fine = "fine" in flags
            sec.segno = "segno" in flags
            sec.coda = "coda" in flags
            sec.tocoda = "tocoda" in flags
            for fl in flags - {"fine", "segno", "coda", "tocoda"}:
                self.d.add("E1600", f"セクション属性 '{fl}' は使えません", line=rs.line, col=rs.col,
                           section=sid)
            if "jump" in attrs:
                if attrs["jump"] not in JUMPS:
                    self.d.add("E1600", f"jump={attrs['jump']} は使えません", line=rs.line,
                               col=rs.col, section=sid)
                else:
                    sec.jump = attrs["jump"]
            jr = attrs.get("jump_repeats")
            sec.jump_repeats = (jr == "yes")
            if jr not in (None, "yes", "no"):
                self.d.add("E1600", "jump_repeats= は yes/no で書いてください", line=rs.line,
                           col=rs.col, section=sid)
            if "bar" in attrs:
                if attrs["bar"] not in ("double", "final"):
                    self.d.add("E1600", "bar= は double/final で書いてください", line=rs.line,
                               col=rs.col, section=sid)
                else:
                    sec.bar = attrs["bar"]
            for k in ("dyn", "swing", "fill", "kime", "solo", "human", "group"):
                if k in attrs:
                    sec.legacy[k] = attrs[k]
            # 小節
            ms_list = []
            if pickup is not None:
                ms_list.append(Measure(0, "0", sid, 0, ts, pickup, full - pickup, F(0), key, key_name))
            for b in range(1, n_bars + 1):
                ln_ = full
                pr = F(0)
                if b == n_bars and last is not None:
                    ln_, pr = last, full - last
                ms_list.append(Measure(next_m, str(next_m), sid, b, ts, ln_, F(0), pr, key, key_name))
                next_m += 1
            sec.measure_ms = [x.m for x in ms_list]
            self.score.measures.extend(ms_list)
            self.score.sections.append(sec)
            self.score.invalidate()
            rs.section = sec
            self.section_extras[sid] = {"attrs": attrs, "line": rs.line, "col": rs.col}
        self.score.invalidate()

    def _steps_attr(self, txt, rs, sid, name):
        try:
            v = F(txt)
        except (ValueError, ZeroDivisionError):
            v = None
        if v is None or v <= 0 or not is_pow2(F(v.denominator)):
            self.d.add("E1600", f"{name}= はステップ数で書いてください", line=rs.line, col=rs.col,
                       section=sid)
            return None
        return v

    def volta_groups(self) -> Dict[int, int]:
        """volta 付きセクションの index -> そのグループの最大番号。"""
        out, secs, i = {}, self.score.sections, 0
        while i < len(secs):
            if secs[i].volta:
                j = i
                while j < len(secs) and secs[j].volta:
                    j += 1
                mx = max(max(s.volta) for s in secs[i:j])
                for k in range(i, j):
                    out[k] = mx
                i = j
            else:
                i += 1
        return out

    def mark_barlines(self):
        sc = self.score
        groups = self.volta_groups()
        for i, s in enumerate(sc.sections):
            first, last = sc.measure(s.measure_ms[0]), sc.measure(s.measure_ms[-1])
            if s.rep in ("start", "both"):
                first.bar_left = "repeat_start"
            implied_end = bool(s.volta) and max(s.volta) < groups.get(i, 0)
            if s.rep in ("end", "both") or implied_end:
                last.bar_right = "repeat_end"
            if s.volta:
                for mm in s.measure_ms:
                    sc.measure(mm).endings = list(s.volta)
            if s.bar and last.bar_right == "regular":
                last.bar_right = s.bar
            pos0 = (first.m, F(0))
            if s.segno:
                sc.marks.append(SectionWord(pos0, "segno"))
            if s.coda:
                sc.marks.append(SectionWord(pos0, "coda"))
            posE = (last.m, last.len)
            if s.fine:
                sc.marks.append(SectionWord(posE, "fine"))
            if s.tocoda:
                sc.marks.append(SectionWord(posE, "tocoda"))
            if s.jump:
                sc.marks.append(SectionWord(posE, s.jump))
        if sc.measures and sc.measures[-1].bar_right == "regular":
            sc.measures[-1].bar_right = "final"

    # ---------------- 音符行
    def parse_bodies(self, raws):
        self._chord_src: Dict[str, Tuple[int, int]] = {}
        for rs in raws:
            sec = getattr(rs, "section", None)
            if sec is None:
                continue
            per_track: Dict[str, list] = {}
            grids: Dict[str, Dict[str, tuple]] = {}
            grid_src: Dict[str, Tuple[int, int]] = {}
            rs.mark_lines = []
            grid_target = None
            for ln, line in rs.body:
                indented = line[:1].isspace()
                mt = LINE_RE.match(line)
                if not mt:
                    self.d.add("E1600", "行を解釈できません（'名前: 内容' の形）", line=ln, col=1,
                               section=sec.id)
                    grid_target = None
                    continue
                name, scope, body = mt.group(1), mt.group(2), mt.group(3)
                col0 = mt.start(3) + 1
                # grid: ブロックのレーン行（インデントした bd/sn/hh/oh/cr/rd/lt/ht）
                if grid_target is not None and indented and scope is None and name in DRUM_LANES:
                    lanes = grids.setdefault(grid_target, {})
                    if name in lanes:
                        self.d.add("E1600", f"grid {grid_target} のレーン {name} が重複しています",
                                   line=ln, col=1, section=sec.id, track=grid_target)
                    else:
                        lanes[name] = (ln, body, col0)
                    continue
                grid_target = None
                if name == "grid" and scope is None and "grid" not in self.tracks:
                    tgt = body.strip()
                    if not re.fullmatch(r"[A-Za-z_][\w\-]*", tgt):
                        self.d.add("E1600", "grid: の後にはドラムのトラック名を1つ書いてください",
                                   line=ln, col=col0, section=sec.id)
                        continue
                    grid_target = tgt
                    grids.setdefault(tgt, {})
                    grid_src[tgt] = (ln, col0)
                    continue
                if name in self.tracks and scope is None:
                    per_track.setdefault(name, []).append((ln, body, col0))
                elif name == "chords" and scope is None:
                    sec.legacy["chords"] = body.strip()
                    self._chord_src[sec.id] = (ln, col0)
                elif name in PLAN_MARKS and not self.legacy:
                    self.planb.section_line(sec, ln, name, scope, body, col0)
                elif name == "borrow" and not self.legacy:
                    self._borrow_line(sec, ln, scope, body, col0)
                elif name in PERF_MARKS and (self.v17 or name == "ped"):
                    # 設計アジャスト 2026-12-03 (C1): ped 行は 1.6 でも解釈する。
                    # 1.6 の楽譜は長年 ped を書いてきたのに予約扱いで捨てられ、
                    # MIDI 書き出しに CC64 が一切出なかった。perf / bal は従来どおり 1.7 専用。
                    rs.mark_lines.append((ln, name, scope, body, col0))
                elif name in MARK_KINDS or name in RESERVED_MARKS or name in PLAN_MARKS:
                    if self.legacy:
                        self.d.add("E1601", f"記号行 {name}: は 1.6 の構文です", line=ln, col=1,
                                   section=sec.id, hint="先頭に version: 1.6 を書いてください")
                    elif name in RESERVED_MARKS:
                        self.d.add("I1690", f"{name}: は予約された構文のため無視しました", line=ln,
                                   col=1, section=sec.id)
                    else:
                        rs.mark_lines.append((ln, name, scope, body, col0))
                else:
                    self.d.add("E1600", f"'{name}' は宣言されていないトラックです", line=ln, col=1,
                               section=sec.id, track=name)
            dspec = sec.derived if sec.derived and sec.derived.get("ok") else None
            for tname, decl in self.tracks.items():
                v = self.voices[tname]
                lines = per_track.get(tname)
                if not lines:
                    if dspec:  # 派生: 行の無いトラックは全小節を元から写す（§26.3）
                        self.copy_bars(sec, v, list(range(len(sec.measure_ms))))
                        continue
                    self.fill_missing(sec, v, decl)
                    continue
                if self.legacy and len(lines) > 1:
                    self.d.add("E1601", "同じトラックの複数行は 1.6 の機能です", line=lines[1][0],
                               col=1, section=sec.id, track=tname)
                    lines = lines[:1]
                pct: List[int] = []
                if not self.legacy:
                    # derive= を書いたが不正（E1810・E1811 など）なら、% で E1812 を重ねて出さない
                    lines, pct = self._percent_bars(lines, sec, tname, dspec is not None,
                                                    declared=sec.derived is not None)
                self.parse_track_lines(sec, v, lines)
                if dspec:
                    if pct:
                        self.copy_bars(sec, v, pct)
                    patched = [sec.measure_ms[k] for k in range(len(sec.measure_ms)) if k not in pct]
                    if patched:
                        dspec["tracks_patched"][tname] = [self.score.measure(m).bar for m in patched]
            for tname, lanes in grids.items():
                self.build_grid(sec, tname, lanes, grid_src[tname])

    # ---------------- derive（第III部 §26.3–§26.4、v0.5）
    def setup_derive(self, raws):
        """見出しの derive= / tonal= / real= / dir= を検査し、Section.derived を用意する。"""
        order = {s.id: k for k, s in enumerate(self.score.sections)}
        plan_keys: Dict[str, str] = {}
        for rs in raws:
            sec = getattr(rs, "section", None)
            if sec is None:
                continue
            for _, line in rs.body:
                mt = re.match(r"^\s*plan\s*:(.*)$", line)
                if mt:
                    km = re.search(r"(?:^|\s)key=(\S+)", mt.group(1))
                    if km:
                        plan_keys[sec.id] = km.group(1).split(">")[0]
        for sec in self.score.sections:
            ex = self.section_extras.get(sec.id, {})
            attrs = ex.get("attrs", {})
            ln, col = ex.get("line"), ex.get("col")
            if not any(k in attrs for k in ("derive", "tonal", "real", "dir")) or self.legacy:
                continue
            if "derive" not in attrs:
                self.d.add("E1801", "tonal=・real=・dir= は derive= と一緒に書いてください", line=ln, col=col,
                           section=sec.id)
                continue
            src_id = attrs["derive"]
            spec = {"from": src_id, "op": "copy", "to_key": None, "interval": None, "dir": None,
                    "patch_bars": [], "tracks_patched": {}, "ok": False}
            sec.derived = spec
            src = self.score.section(src_id)
            if src is None or src.id == sec.id or order.get(src_id, 1 << 30) >= order[sec.id]:
                why = ("ありません" if src is None else "自分自身です" if src.id == sec.id
                       else "このセクションより後ろにあります")
                self.d.add("E1810", f"derive={src_id} の元のセクションが{why}", line=ln, col=col, section=sec.id,
                           hint="derive= には、このセクションより前に書かれたセクションを指定してください")
                continue
            if src.derived is not None and not src.derived.get("ok"):
                self.d.add("E1810", f"derive={src_id} の元のセクション自体の派生が不正です", line=ln, col=col,
                           section=sec.id)
                continue
            shape = lambda s_: [(self.score.measure(m).ts, self.score.measure(m).len) for m in s_.measure_ms]
            if sec.n_bars != src.n_bars or sec.ts != src.ts or shape(sec) != shape(src):
                self.d.add("E1811", f"derive={src_id}: 小節数・拍子が元と違います（{sec.n_bars}小節 {sec.ts[0]}/{sec.ts[1]}"
                                    f" と {src.n_bars}小節 {src.ts[0]}/{src.ts[1]}）", line=ln, col=col, section=sec.id,
                           hint="長さを変えたい再現は derive を使わずに書くか、セクションを分けてください")
                continue
            if "tonal" in attrs and "real" in attrs:
                self.d.add("E1801", "tonal= と real= は同時には書けません", line=ln, col=col, section=sec.id)
                continue
            if "dir" in attrs and attrs["dir"] not in ("up", "down", "near"):
                self.d.add("E1801", "dir= は up / down / near で書いてください", line=ln, col=col, section=sec.id)
                continue
            if "dir" in attrs and "tonal" not in attrs:
                self.d.add("E1801", "dir= は tonal= と一緒に書いてください", line=ln, col=col, section=sec.id)
                continue
            if "tonal" in attrs:
                pk = parse_key(attrs["tonal"])
                k1t = plan_keys.get(src.id)
                pk1 = parse_key(k1t) if k1t else None
                if pk is None:
                    self.d.add("E1801", f"tonal={attrs['tonal']} を調として解釈できません", line=ln, col=col,
                               section=sec.id)
                    continue
                k1 = Key(*(pk1[1] if pk1 else src.key_name))
                k2 = Key(*pk[1])
                g = tonal_shift(k1, k2, attrs.get("dir", "near"))
                spec.update(op="tonal", to_key=k2.name(), dir=attrs.get("dir", "near"),
                            _k1=k1, _k2=k2, _g=g, _s=(k2.tpc - k1.tpc) % 12 if g >= 0 else -((k1.tpc - k2.tpc) % 12))
            elif "real" in attrs:
                try:
                    g, st = interval_to_gs(attrs["real"])
                except SigError as exc:
                    self.d.add("E1801", f"real={attrs['real']}: {exc}", line=ln, col=col, section=sec.id)
                    continue
                spec.update(op="real", interval=attrs["real"], _g=g, _s=st)
            spec["ok"] = True

    def _percent_bars(self, lines, sec, tname, derived: bool, declared: bool = False):
        """音符行の `%` の小節（元の同じ小節を写す）を見つけ、同じ長さの R に置き換える。"""
        out, pct, k = [], [], 0
        for ln, body, col0 in lines:
            segs = body.split("|")
            trailing = body.rstrip().endswith("|")
            n = len(segs) - (1 if trailing else 0)
            new_segs = []
            for j, seg in enumerate(segs):
                if j < n and seg.strip() == "%":
                    if not derived and not declared:
                        self.d.add("E1812", "% は derive= のあるセクションでだけ使えます", line=ln, col=col0,
                                   section=sec.id, track=tname,
                                   hint="見出しに derive=元のセクション を書くか、音符を書いてください")
                    pct.append(k + j)
                    seg = seg.replace("%", "R")
                new_segs.append(seg)
            k += n
            out.append((ln, "|".join(new_segs), col0))
        return out, (pct if derived else [])

    def _xpose(self, spec, p: Pitch, sec, tname, bar):
        op = spec["op"]
        try:
            if op == "real":
                return transpose_real(p, spec["_g"], spec["_s"])
            if op == "tonal":
                return transpose_tonal(p, spec["_k1"], spec["_k2"], spec["_g"])
        except TransposeError as exc:
            self.d.add("E1814", f"derive の移調で綴れない音が出ます: {exc}", section=sec.id, track=tname, bar=bar)
        return p

    def copy_bars(self, sec: Section, v: Voice, ks: List[int]):
        """派生: 元のセクションの同じ小節の音符を写す（flags.derived、tags.src_event）。"""
        spec = sec.derived
        src = self.score.section(spec["from"])
        ms = set(sec.measure_ms)
        others = [e for e in v.events if e.m not in ms]
        by_m: Dict[int, List[Event]] = {}
        for e in v.events:
            if e.m in ms:
                by_m.setdefault(e.m, []).append(e)
        src_by_m: Dict[int, List[Event]] = {}
        for e in v.events:
            src_by_m.setdefault(e.m, []).append(e)
        for k in ks:
            m_dst, m_src = sec.measure_ms[k], src.measure_ms[k]
            meas = self.score.measure(m_dst)
            tmap: Dict[str, str] = {}
            idmap: Dict[str, str] = {}
            new: List[Event] = []
            for i, e in enumerate(src_by_m.get(m_src, [])):
                nid = f"{v.id}.m{m_dst:03d}.e{i:02d}"
                idmap[e.id] = nid
                tids = []
                for t in e.tuplets:
                    if t not in tmap:
                        old = self.score.tuplets[t]
                        n = self._tcount.get(v.id, 0) + 1
                        self._tcount[v.id] = n
                        tid = f"{v.id}.t{n:02d}"
                        tmap[t] = tid
                        self.score.tuplets[tid] = Tuplet(tid, old.actual, old.normal, old.normal_type,
                                                         tmap.get(old.parent) if old.parent else None, m_dst)
                    tids.append(tmap[t])
                    self.score.tuplets[tmap[t]].events.append(nid)
                heads = []
                for hk, h in enumerate(e.heads):
                    q = self._xpose(spec, h.pitch, sec, v.id, meas.bar) if spec["op"] != "copy" else h.pitch
                    heads.append(Head(f"{nid}.h{hk}", q, tie_start=h.tie_start))
                    if spec["op"] == "tonal" and spec["_k1"].mode == "major" and spec["_k2"].mode == "minor" \
                            and is_leading_tone(h.pitch, spec["_k1"]):
                        self._derive_fix.append((heads[-1], (m_src, e.off), sec.id))
                ne = Event(nid, e.kind, m_dst, e.off, e.dur, e.written, heads, tids,
                           GraceInfo(e.grace.style, e.grace.notated, e.grace.principal) if e.grace else None,
                           set(e.artic), list(e.orns), e.fermata, [], [], set(e.flags) | {"derived"},
                           dict(e.tags, src_event=e.id),
                           SrcRef(e.src.line, e.src.col, sec.id, meas.bar, v.id, e.src.text) if e.src else None,
                           v.id)
                ne._slur_open, ne._slur_close = e._slur_open, e._slur_close
                new.append(ne)
            for ne in new:
                if ne.grace and ne.grace.principal in idmap:
                    ne.grace.principal = idmap[ne.grace.principal]
            by_m[m_dst] = new
        v.events = others + [e for m in sec.measure_ms for e in by_m.get(m, [])]
        self.score.invalidate()

    def _map_pos(self, pos, src: Section, dst: Section):
        m, off = pos
        if m not in src.measure_ms:
            return None
        return (dst.measure_ms[src.measure_ms.index(m)], off)

    def finish_derive(self, raws):
        """派生: 書かれなかった記号行（harm・cad・dyn・tempo・arr）を元から写し、導音を直し、patch をまとめる。"""
        written: Dict[str, set] = {}
        for rs in raws:
            sec = getattr(rs, "section", None)
            if sec is not None:
                written[sec.id] = {k for _, k, _, _, _ in getattr(rs, "mark_lines", [])}
        for sec in self.score.sections:
            spec = sec.derived
            if not spec or not spec.get("ok"):
                continue
            src = self.score.section(spec["from"])
            w = written.get(sec.id, set())
            hdr_line = self.section_extras.get(src.id, {}).get("line")
            new_ann, new_marks = [], []
            for a in self.score.annotations:
                pos = self._map_pos(a.pos, src, sec)
                if pos is None:
                    continue
                bar = self.score.measure(pos[0]).bar
                if isinstance(a, HarmonyAnn) and "harm" not in w:
                    new_ann.append(HarmonyAnn(pos, self._xkey(spec, a.key, sec, bar), a.rn,
                                              src=SrcRef(a.src.line, a.src.col, sec.id, bar, None, a.src.text)
                                              if a.src else None))
                elif isinstance(a, CadenceAnn) and "cad" not in w:
                    new_ann.append(CadenceAnn(pos, a.ctype, SrcRef(a.src.line, a.src.col, sec.id, bar, None, a.src.text)
                                              if a.src else None, lead=a.lead))
            for mk in self.score.marks:
                kind = {"dynamic": "dyn", "hairpin": "dyn", "tempo": "tempo", "tempo_span": "tempo",
                        "fermata": "tempo", "caesura": "tempo"}.get(mk.type)
                if kind is None or kind in w:
                    continue
                if mk.src is not None and mk.src.line == hdr_line:
                    continue  # 元のセクションの見出しの dyn=・tempo= は写さない
                p0 = getattr(mk, "pos", None) or getattr(mk, "start", None)
                np0 = self._map_pos(p0, src, sec)
                if np0 is None:
                    continue
                kw = {}
                for fld in ("end",):
                    if hasattr(mk, fld) and getattr(mk, fld) is not None:
                        e1 = getattr(mk, fld)
                        ne1 = self._map_pos(e1, src, sec)
                        if ne1 is None:
                            np0 = None
                            break
                        kw[fld] = ne1
                if np0 is None:
                    continue
                import copy as _copy
                c = _copy.copy(mk)
                if hasattr(c, "pos"):
                    c.pos = np0
                else:
                    c.start = np0
                for k_, v_ in kw.items():
                    setattr(c, k_, v_)
                if isinstance(c, TempoMark):
                    c.effective_qbpm = None
                if c.src is not None:
                    c.src = SrcRef(c.src.line, c.src.col, sec.id, self.score.measure(np0[0]).bar, c.src.track, c.src.text)
                new_marks.append(c)
            self.score.annotations.extend(new_ann)
            self.score.marks.extend(new_marks)
            if "arr" not in w:
                for ev in list(self.score.arrangement):
                    if ev.section != src.id or ev.origin != "arr":
                        continue
                    a0 = self._map_pos(ev.start, src, sec)
                    a1 = self._map_pos(ev.end, src, sec) if ev.end is not None else None
                    if a0 is None or (ev.end is not None and a1 is None):
                        continue
                    self.score.arrangement.append(ArrangementEvent(ev.kind, a0, a1, list(ev.tracks) if ev.tracks else None,
                                                                   sec.id, "arr", dict(ev.params),
                                                                   set(ev.passes) if ev.passes else None, ev.src))
            patch = sorted({b for bars in spec["tracks_patched"].values() for b in bars})
            spec["patch_bars"] = patch
            if not patch:
                ex = self.section_extras.get(sec.id, {})
                self.d.add("I1813", f"セクション {sec.id} は {src.id} の完全なコピーです（patch の無い派生）",
                           line=ex.get("line"), col=ex.get("col"), section=sec.id)
        # 長調 → 短調: 元の和声が属機能（V・vii 系）の区間の導音は、短調でも導音（上げた第7音）にする
        if self._derive_fix:
            harms = sorted([a for a in self.score.annotations if isinstance(a, HarmonyAnn)],
                           key=lambda a: self.score.abs_w(a.pos))
            for head, spos, sid in self._derive_fix:
                t = self.score.abs_w(spos)
                cur = None
                for a in harms:
                    if self.score.abs_w(a.pos) <= t:
                        cur = a
                    else:
                        break
                if cur is not None and "/" not in cur.rn and re.match(r"^(V(?!I)|vii)", cur.rn):
                    head.pitch = Pitch(head.pitch.step, head.pitch.alter + 1, head.pitch.octave)
            self._derive_fix = []

    def _xkey(self, spec, key, sec, bar):
        if spec["op"] == "copy":
            return key
        try:
            if spec["op"] == "tonal":
                return transpose_key(key[0], key[1], spec["_k1"], spec["_k2"], spec["_g"], spec["_s"])
            return transpose_key(key[0], key[1], Key(*key), None, spec["_g"], spec["_s"])
        except TransposeError as exc:
            self.d.add("E1814", f"derive の移調で和声記号の調を綴れません: {exc}", section=sec.id, bar=bar)
            return key

    # ---------------- grid: ブロック（1.1〜）
    def build_grid(self, sec: Section, tname: str, lanes: Dict[str, tuple], src: Tuple[int, int]):
        gln, gcol = src
        if tname not in self.tracks:
            self.d.add("E1600", f"grid の対象 '{tname}' は宣言されていないトラックです", line=gln,
                       col=gcol, section=sec.id, track=tname)
            return
        decl = self.tracks[tname]
        part = self.parts[decl.part]
        base_v = self.voices[tname]
        if not part.percussion and base_v.role != "drums":
            self.d.add("E1600", f"grid の対象 '{tname}' はドラムのトラック（gm:kit か role=drums）"
                                f"ではありません", line=gln, col=gcol, section=sec.id, track=tname)
            return
        if not lanes:
            self.d.add("E1600", f"grid {tname} にレーン行がありません（インデントした 'bd: X---…'）",
                       line=gln, col=gcol, section=sec.id, track=tname)
            return
        expected = len(sec.measure_ms)
        for lane in LANE_ORDER:
            if lane not in lanes:
                continue
            ln, body, col0 = lanes[lane]
            vid = f"{tname}.{lane}"
            v = self.voices.get(vid)
            if v is None:
                v = Voice(vid, part.id, base_v.staff, 2 + LANE_ORDER.index(lane), "drums", False,
                          lane=lane)
                part.voices.append(v)
                self.voices[vid] = v
            segs = body.split("|")
            if body.strip().endswith("|"):
                segs = segs[:-1]
            if len(segs) != expected:
                self.d.add("E1607", f"grid {tname} のレーン {lane} の小節数が {len(segs)} です"
                                    f"（{expected} 小節が必要）", line=ln, col=col0, section=sec.id,
                           track=vid)
            for k, mm in enumerate(sec.measure_ms[:len(segs)]):
                meas = self.score.measure(mm)
                pattern = "".join(segs[k].split())
                need = meas.len * 4
                allowed = "Xx.-" + ("O" if lane == "hh" else "")
                bad = sorted({c for c in pattern if c not in allowed})
                if bad:
                    self.d.add("E1600", f"grid のレーン {lane} に使えない文字 {''.join(bad)} があります"
                                        f"（X=強 x=通常 .=ゴースト -=休符" + ("、O=オープン" if lane == "hh" else "") + "）",
                               line=ln, col=col0, section=sec.id, track=vid, bar=meas.bar)
                    continue
                if need.denominator != 1 or len(pattern) != need:
                    self.d.add("E1602", f"grid のレーン {lane} の小節 {meas.bar} が {len(pattern)} 文字です"
                                        f"（1文字 = 16分1つで {fmt_steps(need)} 文字が必要）",
                               line=ln, col=col0, section=sec.id, track=vid, bar=meas.bar, m=meas.m,
                               number=meas.number)
                    continue
                self._grid_bar(v, meas, sec, lane, pattern, ln, col0)
        sec.legacy[f"grid:{tname}"] = ",".join(l for l in LANE_ORDER if l in lanes)

    def _grid_bar(self, v: Voice, meas: Measure, sec: Section, lane: str, pattern: str, ln: int, col0: int):
        idx, step, n = 0, 0, len(pattern)
        while step < n:
            c = pattern[step]
            eid = f"{v.id}.m{meas.m:03d}.e{idx:02d}"
            src = SrcRef(ln, col0, sec.id, meas.bar, v.id, pattern)
            if c == "-":
                j = step
                while j < n and pattern[j] == "-":
                    j += 1
                length = F(j - step, 4)
                v.events.append(Event(eid, "rest", meas.m, F(step, 4), length, length, voice=v.id, src=src))
                step = j
            else:
                midi = HH_OPEN if (lane == "hh" and c == "O") else DRUM_LANES[lane]
                e = Event(eid, "note", meas.m, F(step, 4), F(1, 4), F(1, 4),
                          [Head(f"{eid}.h0", Pitch.from_midi(midi))], voice=v.id, src=src)
                if c == "X":
                    e.artic.add("accent")
                elif c == ".":
                    e.flags.add("ghost")
                v.events.append(e)
                step += 1
            idx += 1

    def fill_missing(self, sec: Section, v: Voice, decl: TrackDecl):
        if self.mode == "classical":
            if v.voice == 1:
                for mm in sec.measure_ms:
                    meas = self.score.measure(mm)
                    eid = f"{v.id}.m{mm:03d}.e00"
                    v.events.append(Event(eid, "rest", mm, F(0), meas.len, meas.len,
                                          flags={"implicit", "full_measure"}, voice=v.id,
                                          src=SrcRef(decl.line, 1, sec.id, meas.bar, v.id, "")))
                self.d.add("W1643", f"トラック '{v.id}' はセクション {sec.id} に音符がありません"
                                    f"（全休符で補いました）", section=sec.id, track=v.id)
        # default モード・互換モードでは何もしない（自動編曲の対象。橋のレンダラが生成する）

    def parse_track_lines(self, sec: Section, v: Voice, lines):
        bars_all = []
        pick = sec.pickup is not None
        for li, (ln, body, col0) in enumerate(lines):
            base = len(bars_all)

            def label(k, base=base):
                return base + k + (0 if pick else 1)

            if self.v17 and ("(" in body or "$" in body):
                body = self.expand_patterns(body, ln, col0, sec.id, v.id)
            sc = VoiceScanner(self, body, ln, col0, sec.id, v.id, label)
            bars, ended = sc.parse_line()
            if not ended and li < len(lines) - 1:
                self.d.add("E1600", "複数行に分けるときは、各行を小節線 | で終えてください",
                           line=ln, col=col0 + len(body), section=sec.id, track=v.id)
            for b in bars:
                bars_all.append((ln, b, label(len(bars_all) - base)))
        # 三連符の組をまとめる（小節ごと）
        grouped = []
        for ln, items, lab in bars_all:
            self._broken = False
            g = self.group_triplets(items, sec, v, lab, ln)
            grouped.append([ln, g, lab, self._broken])
        if self.legacy:
            grouped = self.normalize_bars(sec, v, grouped)
        expected = len(sec.measure_ms)
        if len(grouped) != expected:
            self.d.add("E1607", f"トラック '{v.id}' のセクション {sec.id} の小節数が "
                                f"{len(grouped)} です（{expected} 小節が必要）",
                       line=lines[0][0], col=1, section=sec.id, track=v.id)
        for k, mm in enumerate(sec.measure_ms[:len(grouped)]):
            ln, items, bar_label, broken = grouped[k]
            self.build_bar(items, self.score.measure(mm), v, sec, bar_label, ln, grouped=True,
                           broken=broken)

    # ---------------- 1.2 の補完（1.x 互換モードだけ。README D-42〜D-44）
    def normalize_bars(self, sec: Section, v: Voice, grouped):
        sc = self.score
        pick = sec.pickup is not None
        exp = [sc.measure(m).len * 4 for m in sec.measure_ms]  # ステップ
        lens = []
        for ln, items, lab, broken in grouped:
            ws = [self.written_len(it) for it in items]
            if broken or any(w is None for w in ws):
                return grouped
            lens.append(sum(ws, F(0)))
        if len(grouped) == len(exp) and lens == exp:
            return grouped
        # (1) 小節区切りの割り直し: 全体の合計が合い、正しい小節線の位置がすべて音の境目に当たる場合
        flat = [(ln, it, self.written_len(it)) for ln, items, lab, broken in grouped for it in items]
        if flat and sum(w for _, _, w in flat) == sum(exp):
            res = self._resplit(flat, exp, pick)
            if res is not None:
                self.d.add("I1703", f"トラック '{v.id}' の小節区切りを割り直しました（書かれた区切り "
                                    f"{len(grouped)} 小節 → {len(exp)} 小節。合計 {fmt_steps(sum(exp))} ステップ）",
                           line=grouped[0][0], col=1, section=sec.id, track=v.id)
                return res
        if len(grouped) != len(exp):
            return grouped
        # (2) 小節ごとの補完・切り詰め（v0.3: 橋の実装の規則。README D-62）
        #   補完: 小節が空でない、不足が整数ステップ、隣の小節が同じ量だけ超過していない
        #   切り詰め: 末尾の休符で足りる、隣の小節が同じ量だけ不足していない
        diffs = [want - got for got, want in zip(lens, exp)]
        out = []
        for k, ((ln, items, lab, broken), diff) in enumerate(zip(grouped, diffs)):
            neighbours = [diffs[x] for x in (k - 1, k + 1) if 0 <= x < len(diffs)]
            if diff > 0 and items and diff.denominator == 1 and -diff not in neighbours:
                col = items[-1].col
                items = items + [RestItem("r", DurSpec(diff, False, f":{fmt_steps(diff)}"), Suffix(), col,
                                          f"r:{fmt_steps(diff)}")]
                self.d.add("I1701", f"小節 {lab} の合計が {fmt_steps(diff)} ステップ足りないため、"
                                    f"末尾に休符 r:{fmt_steps(diff)} を補いました",
                           line=ln, col=col, section=sec.id, track=v.id, bar=lab)
            elif diff < 0 and -diff not in neighbours:
                trimmed = self._trim_rests(items, -diff)
                if trimmed is not None:
                    items = trimmed
                    self.d.add("I1702", f"小節 {lab} の合計が {fmt_steps(-diff)} ステップ多いため、"
                                        f"末尾の休符を切り詰めました",
                               line=ln, col=1, section=sec.id, track=v.id, bar=lab)
            out.append([ln, items, lab, broken])
        return out

    @staticmethod
    def _resplit(flat, exp, pick):
        bounds, acc = [], F(0)
        for e in exp:
            acc += e
            bounds.append(acc)
        bars = [[] for _ in exp]
        lns = [None] * len(exp)
        pos, k = F(0), 0
        for ln, it, w in flat:
            while k < len(bounds) and pos >= bounds[k]:
                k += 1
            if k >= len(bounds) or pos + w > bounds[k]:
                return None
            bars[k].append(it)
            lns[k] = lns[k] or ln
            pos += w
        if any(not b for b in bars):
            return None
        return [[lns[i], bars[i], i + (0 if pick else 1), False] for i in range(len(bars))]

    @staticmethod
    def _trim_rests(items, excess):
        items, rem = list(items), F(excess)
        while rem > 0 and items and isinstance(items[-1], RestItem) and items[-1].kind == "r" \
                and items[-1].dur is not None:
            last = items[-1]
            d = last.dur.steps
            if d <= rem:
                items.pop()
                rem -= d
            else:
                items[-1] = RestItem("r", DurSpec(d - rem, False, f":{fmt_steps(d - rem)}"), last.sfx,
                                     last.col, last.text)
                rem = F(0)
        return items if rem == 0 else None

    # ---------------- 編曲イベント（v0.3）
    def _sec_span(self, sec: Section):
        first = (sec.measure_ms[0], F(0))
        lm = self.score.measure(sec.measure_ms[-1])
        return first, (lm.m, lm.len)

    def _arr_diag(self, sec, code_16, msg, ex, hint=None):
        """1.x では情報（I1706）として無視、1.6 ではエラー（code_16）。"""
        code = "I1706" if self.legacy else code_16
        self.d.add(code, msg + ("（無視しました）" if self.legacy else ""), line=ex.get("line"),
                   col=ex.get("col"), section=sec.id, hint=hint)

    def build_section_arrangement(self):
        """見出しの fill= / kime= / solo= を編曲イベントに写す（1.x、および 1.6 の default モード）。"""
        if self.mode == "classical":
            return  # 古典派モードでは E1681（build_sections で出している）
        for sec in self.score.sections:
            ex = self.section_extras.get(sec.id, {})
            src = SrcRef(ex.get("line", 0), ex.get("col", 0), sec.id, None, None, "")
            n = sec.n_bars
            fv = sec.legacy.get("fill")
            if fv is not None and fv not in LEGACY_FILL_NONE:
                if fv in LEGACY_FILL_BARS:
                    for b in LEGACY_FILL_BARS[fv](n):
                        m = sec.m_of_bar(b)
                        meas = self.score.measure(m)
                        self.score.arrangement.append(ArrangementEvent(
                            "fill", (m, F(0)), (m, meas.len), None, sec.id, "legacy", {"fill": fv}, src=src))
                else:
                    self._arr_diag(sec, "E1600", f"fill={fv} を解釈できません（end / half / none）", ex)
            kv = sec.legacy.get("kime")
            if kv:
                for item in re.split(r"[,+]", kv):
                    mt = re.fullmatch(r"\s*(\d+)(?::(\d+(?:/\d+)?))?\s*", item)
                    m = sec.m_of_bar(int(mt.group(1))) if mt else None
                    if m is None:
                        self._arr_diag(sec, "E1600", f"kime={kv} の '{item}' を解釈できません（小節:ステップ）", ex)
                        continue
                    meas = self.score.measure(m)
                    step = F(mt.group(2) or 0) - LEGACY_KIME_STEP_BASE
                    if not 0 <= step < meas.len * 4:
                        self._arr_diag(sec, "E1600", f"kime={kv} のステップ {mt.group(2)} は小節の範囲外です", ex)
                        continue
                    self.score.arrangement.append(ArrangementEvent(
                        "kime", (m, step / 4), None, None, sec.id, "legacy", {"kime": item.strip()}, src=src))
            sv = sec.legacy.get("solo")
            if sv:
                names = [x.strip() for x in re.split(r"[,+]", sv) if x.strip()]
                unknown = [x for x in names if x not in self.tracks]
                if unknown:
                    if self.legacy:
                        self.d.add("I1707", f"solo= のトラック {', '.join(unknown)} は宣言されていません（無視しました）",
                                   line=ex.get("line"), col=ex.get("col"), section=sec.id)
                    else:
                        self.d.add("E1600", f"solo= のトラック {', '.join(unknown)} は宣言されていません",
                                   line=ex.get("line"), col=ex.get("col"), section=sec.id)
                solo = [x for x in names if x in self.tracks]
                dropped = [t for t in self.tracks if t not in solo]
                if solo and dropped:
                    a, b = self._sec_span(sec)
                    self.score.arrangement.append(ArrangementEvent(
                        "drop", a, b, dropped, sec.id, "legacy", {"solo": ",".join(solo)}, src=src))

    def marks_arr(self, sec, ln, scope_txt, body, col0):
        """arr [スコープ]: 位置 fill[>終点] | 位置 kime | 位置 drop[>終点] [tracks=a,b] [pass=1,2]"""
        scope_tracks = None
        if scope_txt:
            if scope_txt in self.tracks:
                scope_tracks = [scope_txt]
            elif scope_txt in self.parts:
                scope_tracks = [t for t, d in self.tracks.items() if d.part == scope_txt]
            else:
                self.d.add("E1600", f"arr のスコープ '{scope_txt}' はトラックでもパートでもありません", line=ln,
                           col=1, section=sec.id)
                return
        for item in self._items(body):
            toks = item.split()
            mt = re.fullmatch(r"(fill|kime|drop)(?:>(\S+))?", toks[1]) if len(toks) >= 2 else None
            if not mt:
                self.d.add("E1600", f"編曲の項目 '{item}' を解釈できません（例 4.1 fill / 4.4+2 kime / 5.1 drop>7.1）",
                           line=ln, col=col0, section=sec.id)
                continue
            kind, end_txt = mt.group(1), mt.group(2)
            tracks, passes, bad = scope_tracks, None, False
            for t in toks[2:]:
                k, _, v = t.partition("=")
                if k == "tracks" and v:
                    tracks = [x for x in v.split(",") if x]
                    unknown = [x for x in tracks if x not in self.tracks]
                    if unknown:
                        self.d.add("E1600", f"tracks= のトラック {', '.join(unknown)} は宣言されていません",
                                   line=ln, col=col0, section=sec.id)
                        bad = True
                elif k == "pass" and v:
                    try:
                        passes = {int(x) for x in v.split(",")}
                    except ValueError:
                        self.d.add("E1600", "pass= は整数で書いてください", line=ln, col=col0, section=sec.id)
                        bad = True
                else:
                    self.d.add("E1600", f"編曲の項目の '{t}' は使えません（tracks= / pass=）", line=ln, col=col0,
                               section=sec.id)
                    bad = True
            if bad:
                continue
            if self.mode == "classical" and kind in ("fill", "kime"):
                self.d.add("E1681", f"古典派モードでは {kind} は使えません（drop は使えます）", line=ln, col=col0,
                           section=sec.id)
                continue
            pos = self.parse_pos(toks[0], sec, ln, col0)
            if pos is None:
                continue
            end = None
            if end_txt:
                if kind == "kime":
                    self.d.add("E1600", "kime は1点の記号なので終点（>位置）は書けません", line=ln, col=col0,
                               section=sec.id)
                    continue
                end = self.parse_pos(end_txt, sec, ln, col0, allow_end=True)
                if end is None:
                    continue
                if self.score.abs_w(end) <= self.score.abs_w(pos):
                    self.d.add("E1651", f"{kind} の終点が始点より前です", line=ln, col=col0, section=sec.id)
                    continue
            elif kind == "fill":
                end = (pos[0], self.score.measure(pos[0]).len)
            elif kind == "drop":
                end = self._sec_span(sec)[1]
            if kind == "drop" and not tracks:
                self.d.add("E1600", "drop には抜くトラックが必要です（arr トラック名: … か tracks=a,b）", line=ln,
                           col=col0, section=sec.id)
                continue
            src = SrcRef(ln, col0, sec.id, self.score.measure(pos[0]).bar, None, item)
            self.score.arrangement.append(ArrangementEvent(kind, pos, end, list(tracks) if tracks else None,
                                                           sec.id, "arr", {}, passes, src))

    # ---------------- chords: 行（1.x）。ChordSymbolAnn にする
    def parse_chords(self):
        for s in self.score.sections:
            txt = s.legacy.get("chords")
            if not txt:
                continue
            ln, col0 = self._chord_src.get(s.id, (None, None))
            segs = txt.split("|")
            if txt.strip().endswith("|"):
                segs = segs[:-1]
            if len(segs) != len(s.measure_ms):
                self.d.add("I1705", f"chords の小節数が {len(segs)} です（セクション {s.id} は "
                                    f"{len(s.measure_ms)} 小節）。足りない小節はコード無し、余りは無視します",
                           line=ln, col=col0, section=s.id)
            for k, mm in enumerate(s.measure_ms[:len(segs)]):
                meas = self.score.measure(mm)
                want = meas.len * 4
                toks = segs[k].split()
                if not toks:
                    continue
                parsed = []
                for t in toks:
                    mt = re.fullmatch(r"([^@\s]+)(?:@(\d+(?:/\d+)?))?", t)
                    if not mt or (mt.group(2) is not None and F(mt.group(2)) <= 0):
                        self.d.add("E1600", f"chords のトークン '{t}' を解釈できません（例 Am7@8）",
                                   line=ln, col=col0, section=s.id, bar=meas.bar)
                        parsed = None
                        break
                    parsed.append([mt.group(1), F(mt.group(2)) if mt.group(2) else None])
                if parsed is None:
                    continue
                fixed = sum((d for _, d in parsed if d is not None), F(0))
                free = [x for x in parsed if x[1] is None]
                if free:
                    rem = want - fixed
                    if rem <= 0:
                        self.d.add("E1600", f"chords の小節 {meas.bar} の @ステップの合計が小節を超えています",
                                   line=ln, col=col0, section=s.id, bar=meas.bar)
                        continue
                    for x in free:
                        x[1] = rem / len(free)
                elif fixed != want:
                    new_last = parsed[-1][1] + (want - fixed)
                    if not self.legacy or new_last <= 0:
                        self.d.add("E1600", f"chords の小節 {meas.bar} の @ステップの合計が {fmt_steps(fixed)} です"
                                            f"（{fmt_steps(want)} が必要）", line=ln, col=col0,
                                   section=s.id, bar=meas.bar)
                        continue
                    self.d.add("I1704", f"chords の小節 {meas.bar} の @ステップの合計が {fmt_steps(fixed)} のため、"
                                        f"最後のコード {parsed[-1][0]} の長さを {fmt_steps(new_last)} にしました",
                               line=ln, col=col0, section=s.id, bar=meas.bar)
                    parsed[-1][1] = new_last
                off = F(0)
                for sym, d in parsed:
                    self.score.annotations.append(
                        ChordSymbolAnn((meas.m, off / 4), d / 4, sym,
                                       SrcRef(ln or 0, col0 or 0, s.id, meas.bar, None, sym)))
                    off += d

    # ---------------- 1小節分のイベント生成
    def group_triplets(self, items, sec, v, bar_label, ln):
        out, run, w = [], [], F(0)

        def close_bad():
            nonlocal run, w
            if run:
                self.d.add("E1621", "三連符の組（t）が閉じていません", line=ln, col=run[0].col,
                           section=sec.id, track=v.id, bar=bar_label)
                self._broken = True
                out.extend(run)
            run, w = [], F(0)

        for it in items:
            trip = isinstance(it, (NoteItem, RestItem)) and it.dur is not None and it.dur.trip
            if trip:
                it.dur = DurSpec(it.dur.steps, False, it.dur.text)
                run.append(it)
                w += it.dur.steps
                if w % 3 == 0 and is_pow2(w / 3):
                    out.append(TupletItem(3, 2, run, run[0].col, "t", True))
                    run, w = [], F(0)
            else:
                close_bad()
                out.append(it)
        close_bad()
        return out

    def written_len(self, it) -> Optional[Fraction]:
        if isinstance(it, GraceItem):
            return F(0)
        if isinstance(it, (NoteItem, RestItem)):
            return it.dur.steps if it.dur else None
        if isinstance(it, TupletItem):
            if not it.ok:
                return None
            ws = [self.written_len(x) for x in it.items]
            if any(x is None for x in ws):
                return None
            return sum(ws, F(0)) * it.normal / it.actual
        return None

    def build_bar(self, items, meas: Measure, v: Voice, sec: Section, bar_label: int, ln: int,
                  grouped: bool = False, broken: bool = False):
        self._broken = broken
        if not grouped:
            items = self.group_triplets(items, sec, v, bar_label, ln)
        cursor = [F(0)]
        idx = [0]
        pending: List[GraceItem] = []
        classical = self.mode == "classical"

        def new_id():
            eid = f"{v.id}.m{meas.m:03d}.e{idx[0]:02d}"
            idx[0] += 1
            return eid

        def src(it):
            return SrcRef(ln, it.col, sec.id, bar_label, v.id, it.text)

        def flush_graces_to(principal: Event, it):
            nonlocal pending
            created = []
            for g in pending:
                for p, steps in g.pitches:
                    gid = new_id()
                    notated = steps / 4 if steps else None
                    if notated is None:
                        if g.style == "appoggiatura" and representable(principal.written * 2):
                            notated = principal.written / 2
                        else:
                            notated = F(1, 2)
                    ge = Event(gid, "grace", meas.m, cursor[0], F(0), notated,
                               [Head(f"{gid}.h0", p)],
                               grace=GraceInfo(g.style, notated), voice=v.id,
                               src=SrcRef(ln, g.col, sec.id, bar_label, v.id, g.text))
                    created.append(ge)
                    if g.style == "appoggiatura" and classical and principal.written >= 1:
                        self.d.add("I1613", "長い ap() です。実際の音価で書くと倚音として検証できます",
                                   line=ln, col=g.col, section=sec.id, track=v.id, bar=bar_label)
            pending = []
            return created

        def walk(seq, ratio, tids, depth):
            for it in seq:
                if isinstance(it, GraceItem):
                    pending.append(it)
                    continue
                if isinstance(it, TupletItem):
                    if not it.ok:
                        self._broken = True
                        continue
                    ws = [self.written_len(x) for x in it.items]
                    if any(x is None for x in ws) or not it.items:
                        self._broken = True
                        continue
                    W = sum(ws, F(0))
                    base = W / it.actual
                    if W == 0 or not is_pow2(base):
                        self.d.add("E1621", f"連符 {{{it.actual}:{it.normal} …}} の中の合計 "
                                            f"{fmt_steps(W)} ステップは {it.actual} 等分できず、"
                                            f"音価を表記できません",
                                   line=ln, col=it.col, section=sec.id, track=v.id, bar=bar_label,
                                   hint=f"中の音価の合計を {it.actual} × 2のべき（例 {it.actual * 2}）"
                                        f"ステップにしてください")
                        self._broken = True
                        continue
                    n = self._tcount.get(v.id, 0) + 1
                    self._tcount[v.id] = n
                    tid = f"{v.id}.t{n:02d}"
                    self.score.tuplets[tid] = Tuplet(tid, it.actual, it.normal, base / 4,
                                                     tids[-1] if tids else None, meas.m)
                    walk(it.items, ratio * F(it.normal, it.actual), tids + [tid], depth + 1)
                    continue
                if isinstance(it, RestItem):
                    if pending:
                        self.d.add("E1611", "装飾音の後ろが休符です", line=ln, col=pending[0].col,
                                   section=sec.id, track=v.id, bar=bar_label)
                        pending.clear()
                    if it.kind == "R":
                        if depth > 0:
                            self.d.add("E1600", "R は連符の中に書けません", line=ln, col=it.col,
                                       section=sec.id, track=v.id, bar=bar_label)
                            self._broken = True
                            continue
                        written = meas.len
                    else:
                        written = it.dur.steps / 4
                    eid = new_id()
                    e = Event(eid, "rest", meas.m, cursor[0], written * ratio, written,
                              tuplets=list(tids), voice=v.id, src=src(it))
                    if it.kind == "s":
                        e.flags.add("spacer")
                    if it.kind == "R":
                        e.flags.add("full_measure")
                    if it.sfx.fermata:
                        e.fermata = it.sfx.fermata
                    self._finish_event(e, it, tids, classical, sec, bar_label, ln)
                    v.events.append(e)
                    cursor[0] += e.dur
                    continue
                if isinstance(it, NoteItem):
                    written = it.dur.steps / 4
                    graces_pending = bool(pending)
                    eid_reserved = None
                    principal = Event("", "note", meas.m, cursor[0], written * ratio, written,
                                      tuplets=list(tids), voice=v.id, src=src(it))
                    graces = flush_graces_to(principal, it) if graces_pending else []
                    eid_reserved = new_id()
                    principal.id = eid_reserved
                    for g in graces:
                        g.grace.principal = eid_reserved
                        for t in tids:
                            self.score.tuplets[t].events.append(g.id)
                    principal.heads = [Head(f"{eid_reserved}.h{k}", p, tie_start=(it.sfx.tie or t_))
                                       for k, (p, t_, _) in enumerate(it.heads)]
                    s = it.sfx
                    principal.artic = set(s.artic) | ({"accent"} if s.accent else set())
                    principal.orns = list(s.orns)
                    principal.fermata = s.fermata
                    if s.ghost:
                        principal.flags.add("ghost")
                    principal.tags = dict(s.tags)
                    principal._slur_open, principal._slur_close = s.slur_open, s.slur_close
                    if any(o.kind == "arp" for o in s.orns) and not it.chord:
                        self.d.add("E1600", "@arp は和音にだけ付けられます", line=ln, col=it.col,
                                   section=sec.id, track=v.id, bar=bar_label)
                    self._finish_event(principal, it, tids, classical, sec, bar_label, ln)
                    v.events.extend(graces)
                    v.events.append(principal)
                    cursor[0] += principal.dur
                    continue

        walk(items, F(1), [], 0)
        if pending:
            self.d.add("E1611", "装飾音の後ろに音符がありません", line=ln, col=pending[0].col,
                       section=sec.id, track=v.id, bar=bar_label,
                       hint="装飾音は付ける音符の直前に書いてください")
        if not self._broken and cursor[0] != meas.len:
            self.d.add("E1602", f"小節の合計が {fmt_steps(cursor[0] * 4)} ステップです"
                                f"（{fmt_steps(meas.len * 4)} ステップが必要）",
                       line=ln, col=1, section=sec.id, track=v.id, bar=bar_label, m=meas.m,
                       number=meas.number,
                       hint=(f"あと {fmt_steps((meas.len - cursor[0]) * 4)} ステップ足りません"
                             if cursor[0] < meas.len else
                             f"{fmt_steps((cursor[0] - meas.len) * 4)} ステップ多すぎます")
                            + "。音価か小節線 | の位置を確認してください")

    def _finish_event(self, e: Event, it, tids, classical, sec, bar_label, ln):
        v = self.voices[e.voice]
        for t in tids:
            self.score.tuplets[t].events.append(e.id)
        if "full_measure" not in e.flags and not representable(e.written * 4):
            e.flags.add("split_export")
            if classical:
                self.d.add("I1606", f"音価 {fmt_steps(e.written * 4)} ステップは1つの記号で表せないため、"
                                    f"書き出し時にタイで分割します",
                           line=ln, col=it.col, section=sec.id, track=v.id, bar=bar_label)

    # ---------------- タイ・スラー
    def resolve_ties(self):
        for _, v in self.score.voices():
            evs = [e for e in v.events if e.kind != "grace"]
            for k, e in enumerate(evs):
                if e.kind != "note":
                    continue
                for h in e.heads:
                    if not h.tie_start:
                        continue
                    nxt = evs[k + 1] if k + 1 < len(evs) else None
                    tgt = None
                    if nxt is not None and nxt.kind == "note":
                        for h2 in nxt.heads:
                            if h2.pitch.midi == h.pitch.midi and not h2.tie_stop:
                                tgt = h2
                                break
                    s = e.src
                    if tgt is None:
                        self.d.add("E1616", f"{h.pitch.name} のタイの先に同じ音高がありません",
                                   line=s.line, col=s.col, section=s.section, track=v.id, bar=s.bar,
                                   hint="次の音を同じ音高にするか、~ を外してください")
                        h.tie_start = False
                        continue
                    tgt.tie_stop = True
                    if tgt.pitch != h.pitch:
                        self.d.add("W1617", f"タイでつないだ音の綴りが違います（{h.pitch.name} → "
                                            f"{tgt.pitch.name}）",
                                   line=s.line, col=s.col, section=s.section, track=v.id, bar=s.bar)

    def resolve_slurs(self):
        for _, v in self.score.voices():
            stack: List[Tuple[str, Event]] = []
            n = 0
            for e in v.events:
                if e.kind == "grace":
                    continue
                for _ in range(e._slur_close):
                    if not stack:
                        s = e.src
                        self.d.add("E1615", "始まりの無いスラーの終わり @) です", line=s.line,
                                   col=s.col, section=s.section, track=v.id, bar=s.bar)
                        continue
                    sid, _ = stack.pop()
                    e.slur_stop.append(sid)
                for _ in range(e._slur_open):
                    n += 1
                    sid = f"{v.id}.s{n:02d}"
                    if len(stack) >= 2:
                        s = e.src
                        self.d.add("E1615", "スラーの入れ子は1段までです", line=s.line, col=s.col,
                                   section=s.section, track=v.id, bar=s.bar)
                    stack.append((sid, e))
                    e.slur_start.append(sid)
            for sid, e in stack:
                s = e.src
                self.d.add("E1615", "終わりの無いスラー @( です", line=s.line, col=s.col,
                           section=s.section, track=v.id, bar=s.bar,
                           hint="同じトラックのどこかに @) を書いてください")
                e.slur_start.remove(sid)

    def collect_onsets(self):
        self.onsets: Dict[str, set] = {}
        for _, v in self.score.voices():
            self.onsets[v.id] = {(e.m, e.off) for e in v.events if e.kind == "note"}

    # ---------------- 記号行
    def parse_pos(self, text, sec: Section, ln, col, allow_end=False, track=None):
        mt = POS_RE.match(text)
        if not mt:
            self.d.add("E1600", f"位置 '{text}' を解釈できません（M.B または M.B+S）", line=ln,
                       col=col, section=sec.id, track=track)
            return None
        s2 = sec
        if mt.group("sec"):
            s2 = self.score.section(mt.group("sec"))
            if s2 is None:
                self.d.add("E1651", f"セクション '{mt.group('sec')}' がありません", line=ln, col=col,
                           section=sec.id)
                return None
        bar = int(mt.group("m"))
        m = s2.m_of_bar(bar)
        if m is None:
            self.d.add("E1651", f"位置 {text} の小節 {bar} はセクション {s2.id} の範囲外です",
                       line=ln, col=col, section=sec.id, bar=bar, track=track)
            return None
        meas = self.score.measure(m)
        if mt.group("b") == "end":
            return (m, meas.len)
        b = int(mt.group("b"))
        n_beats = meas.ts[0]
        if not 1 <= b <= n_beats:
            self.d.add("E1651", f"位置 {text} の拍 {b} は範囲外です（1–{n_beats}）", line=ln,
                       col=col, section=sec.id, bar=bar, track=track)
            return None
        s_steps = F(mt.group("s")) if mt.group("s") else F(0)
        full = (b - 1) * meas.beat_len + s_steps / 4
        off = full - meas.pad_left
        if off < 0 or off > meas.len or (off == meas.len and not allow_end):
            self.d.add("E1651", f"位置 {text} は小節の範囲外です", line=ln, col=col,
                       section=sec.id, bar=bar, track=track)
            return None
        return (m, off)

    def parse_all_marks(self, raws):
        # セクション見出しから来る記号（dyn=、tempo=）
        for s in self.score.sections:
            ex = self.section_extras.get(s.id, {})
            attrs = ex.get("attrs", {})
            m1 = s.m_of_bar(1)
            if "dyn" in attrs and not self.legacy and self.mode == "classical":
                val = attrs["dyn"]
                if val in DYN_LEVELS:
                    self.score.marks.append(DynamicMark((m1, F(0)), ("score", None), val,
                                                        src=SrcRef(ex["line"], ex["col"], s.id, 1)))
                else:
                    self.d.add("E1600", f"dyn={val} は使えません", line=ex["line"], col=ex["col"],
                               section=s.id)
            if "tempo" in attrs and not self.legacy:
                bpm, unit = None, F(1)
                for u in ("q", "h", "e", "q.", "h.", "e."):
                    if u in attrs:
                        try:
                            bpm, unit = F(attrs[u]), BEAT_UNITS[u]
                        except ValueError:
                            self.d.add("E1600", f"{u}= は数値で書いてください", line=ex["line"],
                                       col=ex["col"], section=s.id)
                self.score.marks.append(TempoMark((m1, F(0)), attrs["tempo"], bpm, unit,
                                                  src=SrcRef(ex["line"], ex["col"], s.id, 1)))
        for rs in raws:
            sec = getattr(rs, "section", None)
            if sec is None:
                continue
            for ln, kind, scope, body, col0 in getattr(rs, "mark_lines", []):
                getattr(self, f"marks_{kind}")(sec, ln, scope, body, col0)

    def _items(self, body):
        return [x.strip() for x in body.split(";") if x.strip()]

    def _scope(self, scope, sec, ln):
        if scope is None:
            if len(self.score.parts) == 1:
                return ("part", self.score.parts[0].id)
            self.d.add("E1600", "パートが複数あるときは dyn のスコープ（パート名かトラック名）が必要です",
                       line=ln, col=1, section=sec.id)
            return None
        if scope in self.parts:
            return ("part", scope)
        if scope in self.tracks:
            return ("voice", scope)
        self.d.add("E1600", f"スコープ '{scope}' はパートでもトラックでもありません", line=ln, col=1,
                   section=sec.id)
        return None

    def _scope_onsets(self, scope):
        if scope is None or scope[0] == "score":
            vids = list(self.onsets)
        elif scope[0] == "part":
            p = self.score.part(scope[1])
            vids = [v.id for v in p.voices] if p else []
        else:
            vids = [scope[1]]
        out = set()
        for vid in vids:
            out |= self.onsets.get(vid, set())
        return out

    def _check_onset(self, pos, scope, sec, ln, col, text):
        if pos not in self._scope_onsets(scope):
            self.d.add("W1652", f"位置 {text} に音の onset がありません（次の onset から有効になります）",
                       line=ln, col=col, section=sec.id, bar=self.score.measure(pos[0]).bar)

    def marks_dyn(self, sec, ln, scope_txt, body, col0):
        scope = self._scope(scope_txt, sec, ln)
        for item in self._items(body):
            toks = item.split()
            if len(toks) < 2:
                self.d.add("E1600", f"強弱の項目 '{item}' を解釈できません（位置 値）", line=ln,
                           col=col0, section=sec.id)
                continue
            passes = None
            if len(toks) >= 3 and toks[-1].startswith("pass="):
                try:
                    passes = {int(x) for x in toks[-1][5:].split(",")}
                except ValueError:
                    self.d.add("E1600", "pass= は整数で書いてください", line=ln, col=col0, section=sec.id)
                toks = toks[:-1]
            if len(toks) != 2:
                self.d.add("E1600", f"強弱の項目 '{item}' を解釈できません", line=ln, col=col0,
                           section=sec.id)
                continue
            pos = self.parse_pos(toks[0], sec, ln, col0)
            if pos is None:
                continue
            val = toks[1]
            src = SrcRef(ln, col0, sec.id, self.score.measure(pos[0]).bar, None, item)
            mt = re.fullmatch(r"(sub\.)?(ppp|pp|p|mp|mf|f|ff|fff|sfz|sfp|sf|fz|rfz|fp)", val)
            if mt:
                if scope is not None:
                    self.score.marks.append(DynamicMark(pos, scope, mt.group(2), bool(mt.group(1)),
                                                        passes, src))
                    self._check_onset(pos, scope, sec, ln, col0, toks[0])
                continue
            mt = re.fullmatch(r"(cresc|dim)(\.)?(?:>(\S+))?", val)
            if mt:
                style = "text" if mt.group(2) else "wedge"
                end = None
                if mt.group(3):
                    end = self.parse_pos(mt.group(3), sec, ln, col0, allow_end=True)
                    if end is None:
                        continue
                    if self.score.abs_w(end) <= self.score.abs_w(pos):
                        self.d.add("E1651", "ヘアピンの終点が始点より前です", line=ln, col=col0,
                                   section=sec.id)
                        continue
                elif style == "wedge":
                    self.d.add("E1600", f"楔形の {mt.group(1)} には終点（>位置）が必要です"
                                        f"（終点なしの文字表記は {mt.group(1)}.）",
                               line=ln, col=col0, section=sec.id)
                    continue
                if scope is not None:
                    self.score.marks.append(Hairpin(pos, end, scope, mt.group(1), style,
                                                    end is None, passes, src))
                continue
            self.d.add("E1600", f"強弱の値 '{val}' は使えません", line=ln, col=col0, section=sec.id)

    def marks_tempo(self, sec, ln, scope_txt, body, col0):
        if scope_txt:
            self.d.add("E1600", "tempo 行にはスコープを書けません", line=ln, col=1, section=sec.id)
        for item in self._items(body):
            toks = split_tokens(item)
            if not toks or len(toks) < 2:
                self.d.add("E1600", f"テンポの項目 '{item}' を解釈できません", line=ln, col=col0,
                           section=sec.id)
                continue
            postxt, rest = toks[0], toks[1:]
            # v0.7: 項目の後ろの pass=2 は、その通過だけで有効（第I部 §3.8 の共通の修飾）
            passes = None
            if len(rest) >= 2 and rest[-1].startswith("pass="):
                try:
                    passes = {int(x) for x in rest[-1][5:].split(",")}
                    if not passes or min(passes) < 1:
                        raise ValueError
                except ValueError:
                    self.d.add("E1600", "pass= は 1 以上の整数で書いてください", line=ln, col=col0, section=sec.id)
                    continue
                rest = rest[:-1]
            allow_end = rest[0].startswith("fermata")
            pos = self.parse_pos(postxt, sec, ln, col0, allow_end=allow_end)
            if pos is None:
                continue
            src = SrcRef(ln, col0, sec.id, self.score.measure(pos[0]).bar, None, item)
            bpm, unit, others = None, F(1), []
            for t in rest:
                um = UNIT_RE.match(t)
                if um:
                    bpm = F(um.group(3))
                    unit = BEAT_UNITS[um.group(1) + (um.group(2) or "")]
                else:
                    others.append(t)
            head = others[0] if others else None
            mt = re.fullmatch(r"(poco_|molto_)?(rit|rall|accel)>(\S+)", head or "")
            if mt:
                end = self.parse_pos(mt.group(3), sec, ln, col0, allow_end=True)
                if end is None:
                    continue
                if self.score.abs_w(end) <= self.score.abs_w(pos):
                    self.d.add("E1651", "テンポ変化の終点が始点より前です", line=ln, col=col0,
                               section=sec.id)
                    continue
                degree = {"poco_": "poco", "molto_": "molto", None: "normal"}[mt.group(1)]
                self.score.marks.append(TempoSpan(pos, end, mt.group(2), degree,
                                                  bpm * unit if bpm else None, src, passes=passes))
                continue
            if head and re.fullmatch(r"(rit|rall|accel|poco_rit|molto_rit|poco_accel|molto_accel"
                                     r"|poco_rall|molto_rall)", head):
                self.d.add("E1600", f"{head} には終点（>位置）が必要です", line=ln, col=col0,
                           section=sec.id)
                continue
            fm = re.fullmatch(r"fermata(?:\((short|long)\))?", head or "")
            if fm:
                at_bar = pos[1] == self.score.measure(pos[0]).len
                self.score.marks.append(FermataMark(pos, fm.group(1) or "normal", at_bar, src, passes=passes))
                if not at_bar:
                    self._check_onset(pos, ("score", None), sec, ln, col0, postxt)
                continue
            if head in ("caesura", "breath"):
                self.score.marks.append(Caesura(pos, head, src, passes=passes))
                continue
            if head in ("a_tempo", "tempo_primo", "meno_mosso", "piu_mosso"):
                self.score.marks.append(TempoMark(pos, None, bpm, unit, head, src=src, passes=passes))
                continue
            text = " ".join(others) if others else None
            if text is None and bpm is None:
                self.d.add("E1600", f"テンポの項目 '{item}' を解釈できません", line=ln, col=col0,
                           section=sec.id)
                continue
            self.score.marks.append(TempoMark(pos, text, bpm, unit, "set", src=src, passes=passes))

    # ---------------- v0.7（項目7-1）: 音型の繰り返しの省略記法
    def _pattern_def(self, val, ln):
        if not hasattr(self, "patterns"):
            self.patterns = {}
        mt = re.fullmatch(r"\s*([A-Za-z_][\w]*)\s*=\s*(.+?)\s*", val)
        if not mt:
            self.d.add("E1854", "pattern: は「名前 = 音の列」の形で書いてください（例 pattern: wave = C2 G2 C3）",
                       line=ln, col=1)
            return
        name, body = mt.group(1), mt.group(2)
        if name in self.patterns:
            self.d.add("E1854", f"音型 '{name}' が2回定義されています", line=ln, col=1)
            return
        if "$" in body or "|" in body or _group_open(body) is not None:
            self.d.add("E1854", f"音型 '{name}' の中に、別の音型・繰り返し・小節線は書けません", line=ln, col=1)
            return
        self.patterns[name] = body

    def expand_patterns(self, body: str, ln: int, col0: int, sec: str, track: str) -> str:
        """`( 音 … )xN:音価` と `$名前xN:音価` を、ふつうの音符の列に展開する。展開した結果は、
        同じ音を1つずつ書いた行と同じ IR になる（音価の無い音にだけ :音価 を付ける）。"""
        pats = getattr(self, "patterns", {})
        out, i, n = [], 0, len(body)

        def err(code, msg):
            self.d.add(code, msg, line=ln, col=col0 + i, section=sec, track=track)

        while i < n:
            ch = body[i]
            at_start = i == 0 or body[i - 1].isspace() or body[i - 1] in "|{"
            if ch == "(" and at_start:
                close = _group_close(body, i)
                if close is None:
                    err("E1854", "繰り返しの ( … ) が閉じていないか、小節線・入れ子の ( をまたいでいます")
                    return body
                inner = body[i + 1:close]
                mt = re.match(r"x(\d+)(:[^\s|{}]+)?", body[close + 1:])
                if not mt:
                    err("E1854", "( … ) の後ろに回数（例 x4）が必要です（例 (C2 G2 C3 Eb3)x4:1）")
                    return body
                if "$" in inner:
                    err("E1854", "繰り返しの中に音型 $名前 は書けません")
                    return body
                cnt = int(mt.group(1))
                if cnt < 1:
                    err("E1854", "繰り返しの回数は 1 以上です")
                    return body
                out.append(" ".join([_apply_dur(inner, mt.group(2))] * cnt))
                i = close + 1 + mt.end()
                continue
            if ch == "$" and at_start:
                # $wavex2:1 の「x2」は回数。名前そのものが x+数字で終わる場合（$fx2）は、定義にある名前を優先する
                mt = re.match(r"\$([A-Za-z_]\w*?)(?:x(\d+))?(:[^\s|{}]+)?(?=$|[\s|}])", body[i:])
                greedy = re.match(r"\$([A-Za-z_]\w*)(:[^\s|{}]+)?(?=$|[\s|}])", body[i:])
                if greedy and greedy.group(1) in pats and (not mt or mt.group(1) not in pats):
                    mt = re.match(r"\$([A-Za-z_]\w*)()(:[^\s|{}]+)?", body[i:])
                if not mt:
                    err("E1854", "$ の後に音型の名前が必要です（例 $wave:1、$wavex2:1）")
                    return body
                name = mt.group(1)
                if name not in pats:
                    err("E1853", f"音型 '{name}' は定義されていません（ヘッダに pattern: {name} = … を書いてください）")
                    return body
                cnt = int(mt.group(2) or 1)
                if cnt < 1:
                    err("E1854", "繰り返しの回数は 1 以上です")
                    return body
                out.append(" ".join([_apply_dur(pats[name], mt.group(3))] * cnt))
                i += mt.end()
                continue
            out.append(ch)
            i += 1
        return "".join(out)

    # ---------------- song-1.7 の演奏の指示（演奏層 §4、v0.6）
    def _perf_store(self) -> dict:
        if self.perf_dir is None:
            self.perf_dir = {"header": {}, "sections": {}, "ped": [], "bal": []}
        return self.perf_dir

    def _perf_opts(self, body, ln, sec, header=False):
        st = self._perf_store()
        out = st["header"] if header else st["sections"].setdefault(sec.id, {})
        sid = sec.id if sec is not None else None
        for tok in body.split():
            k, sep, v = tok.partition("=")
            if not sep or not v:
                self.d.add("E1850", f"perf: の項目 '{tok}' は key=value の形で書いてください", line=ln, col=1,
                           section=sid)
                continue
            if k == "profile":
                if not header:
                    self.d.add("E1850", "profile= はヘッダの perf: 行にだけ書けます", line=ln, col=1, section=sid)
                    continue
                from .performance.profiles import profile_exists
                if not profile_exists(v):
                    self.d.add("E1850", f"演奏のプロファイル '{v}' がありません", line=ln, col=1,
                               hint="neutral / generic / classical_early / romantic / pop_legacy")
                    continue
                out[k] = v
                continue
            if k not in PERF_KEYS:
                self.d.add("E1850", f"perf: のキー '{k}' は使えません（profile / rubato / pedal / lead / arch）",
                           line=ln, col=1, section=sid)
                continue
            if v not in PERF_KEYS[k]:
                self.d.add("E1850", f"perf: {k}= は {' / '.join(PERF_KEYS[k])} のどれかです（数値は書けません）",
                           line=ln, col=1, section=sid)
                continue
            if k in out:
                self.d.add("E1850", f"perf: の {k}= が2回あります", line=ln, col=1, section=sid)
                continue
            out[k] = v

    def _perf_part(self, scope_txt, sec, ln, what):
        if scope_txt in self.parts:
            return scope_txt
        if scope_txt in self.tracks:
            return self.tracks[scope_txt].part
        self.d.add(E_PERF[what], f"{what} 行にはパート名（かトラック名）が必要です", line=ln, col=1, section=sec.id)
        return None

    def marks_perf(self, sec, ln, scope_txt, body, col0):
        if scope_txt:
            self.d.add("E1850", "perf: にはスコープを付けられません", line=ln, col=1, section=sec.id)
            return
        self._perf_opts(body, ln, sec)

    def marks_ped(self, sec, ln, scope_txt, body, col0):
        part = self._perf_part(scope_txt, sec, ln, "ped")
        if part is None:
            return
        st = self._perf_store()
        for item in self._items(body):
            toks = item.split()
            if len(toks) == 3 and toks[1] == "up" and toks[2] == "down":
                # 設計アジャスト 2026-12-03 (C1): 既存コーパスにある「位置 up down」
                # （その位置で踏み替え）の併記形を change として受ける。
                toks = [toks[0], "change"]
            if len(toks) != 2:
                self.d.add("E1851", f"ペダルの項目 '{item}' を解釈できません（例 3.1 down、1.1 off>3.1）",
                           line=ln, col=col0, section=sec.id)
                continue
            pos = self.parse_pos(toks[0], sec, ln, col0)
            if pos is None:
                continue
            mt = re.fullmatch(r"(on|off)>(\S+)", toks[1])
            src = {"line": ln, "col": col0, "section": sec.id, "text": item}
            if mt:
                end = self.parse_pos(mt.group(2), sec, ln, col0, allow_end=True)
                if end is None:
                    continue
                if self.score.abs_w(end) <= self.score.abs_w(pos):
                    self.d.add("E1651", "ペダルの区間の終点が始点より前です", line=ln, col=col0, section=sec.id)
                    continue
                st["ped"].append({"part": part, "kind": mt.group(1), "start": pos, "end": end, "src": src})
            elif toks[1] in PED_KINDS:
                st["ped"].append({"part": part, "kind": toks[1], "start": pos, "end": None, "src": src})
            else:
                self.d.add("E1851", f"ペダルの指示 '{toks[1]}' は使えません（down / up / change / half / on>位置 / off>位置）",
                           line=ln, col=col0, section=sec.id)

    def marks_bal(self, sec, ln, scope_txt, body, col0):
        part = self._perf_part(scope_txt, sec, ln, "bal")
        if part is None:
            return
        st = self._perf_store()
        for item in self._items(body):
            mt = re.fullmatch(r"([A-Za-z_][\w\-]*)\s+([+-]\d+)", item.strip())
            if not mt:
                self.d.add("E1852", f"釣り合いの項目 '{item}' を解釈できません（例 rh +4）", line=ln, col=col0,
                           section=sec.id)
                continue
            tr = mt.group(1)
            if tr not in self.tracks or self.tracks[tr].part != part:
                self.d.add("E1852", f"トラック '{tr}' はパート {part} にありません", line=ln, col=col0, section=sec.id)
                continue
            st["bal"].append({"part": part, "track": tr, "value": int(mt.group(2)), "section": sec.id,
                              "src": {"line": ln, "col": col0, "section": sec.id, "text": item}})

    def marks_harm(self, sec, ln, scope_txt, body, col0):
        segs = body.split("|")
        if body.strip().endswith("|"):
            segs = segs[:-1]
        expected = len(sec.measure_ms)
        if len(segs) != expected:
            self.d.add("E1671", f"harm の区切りが {len(segs)} 個です（{expected} 小節）", line=ln,
                       col=col0, section=sec.id)
        cur_key = sec.key_name
        spec = sec.derived if sec.derived and sec.derived.get("ok") else None
        for i, seg in enumerate(segs[:expected]):
            m = sec.measure_ms[i]
            meas = self.score.measure(m)
            off = F(0)
            if seg.strip() == "%":
                if spec is None and sec.derived is not None:
                    continue  # derive= が不正（E1810 など）。E1812 は重ねない
                if spec is None:
                    self.d.add("E1812", "% は derive= のあるセクションでだけ使えます", line=ln, col=col0,
                               section=sec.id, bar=meas.bar)
                    continue
                src = self.score.section(spec["from"])
                m_src = src.measure_ms[i]
                for a in [x for x in self.score.annotations if isinstance(x, HarmonyAnn) and x.pos[0] == m_src]:
                    k2 = self._xkey(spec, a.key, sec, meas.bar)
                    self.score.annotations.append(HarmonyAnn((m, a.pos[1]), k2, a.rn,
                                                             src=SrcRef(ln, col0, sec.id, meas.bar, None, a.rn)))
                    cur_key = k2
                continue
            for tok in seg.split():
                km = re.fullmatch(r"([A-Ga-g])(#|b)?:", tok)
                if km:
                    letter = km.group(1)
                    cur_key = (letter.upper() + (km.group(2) or ""),
                               "major" if letter.isupper() else "minor")
                    continue
                bm = re.fullmatch(r"b(\d+)(?:\+(\d+(?:/\d+)?))?", tok)
                if bm:
                    b = int(bm.group(1))
                    s_steps = F(bm.group(2)) if bm.group(2) else F(0)
                    full = (b - 1) * meas.beat_len + s_steps / 4
                    o2 = full - meas.pad_left
                    if not 1 <= b <= meas.ts[0] or o2 < 0 or o2 >= meas.len:
                        self.d.add("E1651", f"harm の拍 {tok} は範囲外です", line=ln, col=col0,
                                   section=sec.id, bar=meas.bar)
                        continue
                    off = o2
                    continue
                if not RN_RE.match(tok):
                    self.d.add("E1672", f"和音記号 '{tok}' を解釈できません", line=ln, col=col0,
                               section=sec.id, bar=meas.bar,
                               hint="V65, ii6, V7/V, viio7, Ger65, N6, Cad64, NC, = などの形で書いてください")
                    continue
                self.score.annotations.append(
                    HarmonyAnn((m, off), cur_key, tok,
                               src=SrcRef(ln, col0, sec.id, meas.bar, None, tok)))
        if self.mode == "classical" and sec.legacy.get("chords"):
            self.d.add("W1673", "古典派モードでは harm を和声の正とし、chords: は無視します",
                       line=ln, col=1, section=sec.id)

    def marks_cad(self, sec, ln, scope_txt, body, col0):
        for item in self._items(body):
            toks = item.split()
            # v1.0（B2）: 3つ目に lead=トラック（その終止の旋律の声部）を書ける
            lead = None
            if len(toks) == 3 and toks[2].startswith("lead=") and toks[2][5:] in self.tracks:
                lead = toks[2][5:]
                toks = toks[:2]
            if len(toks) != 2 or toks[1] not in CAD_TYPES:
                self.d.add("E1600", f"終止の項目 '{item}' を解釈できません（位置 PAC/IAC/HC/DC/PC/EC [lead=トラック]）",
                           line=ln, col=col0, section=sec.id)
                continue
            pos = self.parse_pos(toks[0], sec, ln, col0)
            if pos is not None:
                self.score.annotations.append(
                    CadenceAnn(pos, toks[1], SrcRef(ln, col0, sec.id, self.score.measure(pos[0]).bar,
                                                    None, item), lead=lead))

    def marks_clef(self, sec, ln, scope_txt, body, col0):
        part = self.parts.get(scope_txt) if scope_txt else (
            self.score.parts[0] if len(self.score.parts) == 1 else None)
        if part is None:
            self.d.add("E1600", "clef 行にはパート名のスコープが必要です", line=ln, col=1, section=sec.id)
            return
        for item in self._items(body):
            toks = item.split()
            mt = re.fullmatch(r"(\d)=(G|F|C3|C4)", toks[1]) if len(toks) == 2 else None
            if not mt or not 1 <= int(mt.group(1)) <= len(part.staves):
                self.d.add("E1600", f"音部記号の項目 '{item}' を解釈できません（例 5.1 2=G）", line=ln,
                           col=col0, section=sec.id)
                continue
            pos = self.parse_pos(toks[0], sec, ln, col0)
            if pos is None:
                continue
            st = int(mt.group(1))
            self.score.marks.append(ClefChange(pos, part.id, st, mt.group(2),
                                               SrcRef(ln, col0, sec.id, None, None, item)))
            part.staves[st - 1].clef_changes.append((pos, mt.group(2)))

    def marks_scale(self, sec, ln, scope_txt, body, col0):
        """D-F5-1: scale: <name>[@<root>] [degrees=<csv>] 構文。seg 単位ではなく、
        プロップト/dynなどと同じように「そのセクション全体」に対する宣言（1行 = 1宣言）。
        scope_txt は本構文では使わない（セクション全体に固定。D判断の理由は
        docs/scale-set-declaration-spec.md を参照）。
        """
        if scope_txt:
            self.d.add("E1600", "scale: にスコープは不要です（セクション全体に固定）", line=ln,
                       col=1, section=sec.id, hint="scale: whole_tone@D のように、トラック名なしで書いてください")
            return
        toks = split_tokens(body)
        if not toks:
            self.d.add("E1600", "scale: の後に集合名が必要です（例 scale: whole_tone@D）", line=ln,
                       col=col0, section=sec.id)
            return
        head, kvs = toks[0], toks[1:]
        mt = SCALE_RE.match(head)
        if not mt:
            self.d.add("E1680", f"scale: の集合指定 '{head}' を解釈できません（例 whole_tone@D）",
                       line=ln, col=col0, section=sec.id,
                       hint="名前[@主音] の形で書いてください")
            return
        name, root_txt = mt.group(1), mt.group(2)
        if name not in SCALE_SETS:
            self.d.add("E1680", f"scale: の集合名 '{name}' が語彙にありません"
                                f"（{', '.join(sorted(SCALE_SETS))}）", line=ln, col=col0, section=sec.id,
                       hint="lint/profiles/*.json の scale_sets.sets と同じ名前を使ってください")
            return
        root = Pitch("C", 0, 4)
        if root_txt:
            rp = parse_pitch(root_txt if re.search(r"-?\d", root_txt) else root_txt + "4")
            if rp is None:
                self.d.add("E1680", f"scale: の主音 '{root_txt}' を解釈できません", line=ln,
                           col=col0, section=sec.id)
                return
            root = rp
        degrees_text = ""
        explicit_pcs = None
        for tok in kvs:
            k, sep, v = tok.partition("=")
            if not sep or k != "degrees":
                self.d.add("E1600", f"scale: の後のトークン '{tok}' を解釈できません"
                                    f"（degrees=だけが指定可）", line=ln, col=col0, section=sec.id)
                continue
            degrees_text = v
            pcs = set()
            bad = []
            for d in v.split(","):
                d = d.strip()
                if not d:
                    continue
                p = parse_pitch(d if re.search(r"-?\d", d) else d + "4")
                if p is None:
                    bad.append(d)
                    continue
                pcs.add(p.midi % 12)
            if bad:
                self.d.add("E1680", f"scale: の degrees= の音名 '{', '.join(bad)}' を解釈できません",
                           line=ln, col=col0, section=sec.id)
                continue
            explicit_pcs = pcs
        base = explicit_pcs if explicit_pcs is not None else {
            (root.midi + semi) % 12 for semi in SCALE_SETS[name]}
        if sec.id in getattr(self, "_scale_decl_seen", set()):
            self.d.add("W1680", f"セクション {sec.id} に scale: が複数回あります"
                                f"（最後の宣言だけが有効）", line=ln, col=col0, section=sec.id)
        self._scale_decl_seen = getattr(self, "_scale_decl_seen", set())
        self._scale_decl_seen.add(sec.id)
        self.score.scale_sets.append(
            ScaleSetDecl(sec.id, name, root, frozenset(base), degrees_text,
                        SrcRef(ln, col0, sec.id, None, None, body.strip())))

    # ---------------- フェルマータの配布・caesura の付与
    def distribute_fermatas(self):
        for mk in self.score.marks:
            if isinstance(mk, FermataMark) and not mk.at_barline:
                for _, v in self.score.voices():
                    for e in self.score.events_in(v, mk.pos[0]):
                        if e.kind != "grace" and e.off == mk.pos[1] and e.fermata is None:
                            e.fermata = mk.shape
                            if mk.passes:  # v0.7: その通過だけで鳴らす（記譜には付ける）
                                e.tags["fermata_passes"] = ",".join(map(str, sorted(mk.passes)))
            if isinstance(mk, Caesura):
                first = next((v for _, v in self.score.voices()), None)
                if first is None:
                    continue
                m, off = mk.pos
                cand = [e for e in self.score.events_in(first, m) if e.kind != "grace" and e.end == off]
                if not cand and off == 0:
                    prev = [x.m for x in self.score.measures if x.m < m]
                    if prev:
                        cand = [e for e in self.score.events_in(first, max(prev)) if e.kind != "grace"][-1:]
                if cand:
                    cand[-1].artic.add("caesura" if mk.kind == "caesura" else "breath")

    # ---------------- テンポの解決（書かれた順）
    def resolve_tempo(self):
        sc = self.score
        tms = sorted([mk for mk in sc.marks if isinstance(mk, TempoMark)],
                     key=lambda x: sc.abs_w(x.pos))
        initial = F(self.header_tempo or 120)
        first_pos = (sc.measures[0].m, F(0)) if sc.measures else None
        first_set = last_set = None
        cur = initial
        for tm in tms:
            if tm.passes:
                # v0.7: pass= 付きのテンポ記号は、その通過だけの値。書かれた順の解決（曲頭のテンポ・
                # a tempo・tempo primo の基準）は変えない（README D-148）
                if tm.kind == "set":
                    q = tm.bpm * tm.beat_unit if tm.bpm is not None else (
                        F(TEMPO_TABLE[tm.text.lower()]) if tm.text and tm.text.lower() in TEMPO_TABLE else cur)
                elif tm.kind == "a_tempo":
                    q = last_set or initial
                elif tm.kind == "tempo_primo":
                    q = first_set or initial
                else:
                    q = tm.bpm * tm.beat_unit if tm.bpm else cur * (F(85, 100) if tm.kind == "meno_mosso"
                                                                      else F(115, 100))
                tm.effective_qbpm = q
                continue
            if tm.kind == "set":
                if tm.bpm is not None:
                    q = tm.bpm * tm.beat_unit
                elif tm.text and tm.text.lower() in TEMPO_TABLE:
                    q = F(TEMPO_TABLE[tm.text.lower()])
                    if self.mode == "classical":
                        self._w(tm, "W1662", f"テンポ記号 '{tm.text}' に数値がありません"
                                             f"（q={q} で補いました）")
                else:
                    q = cur
                    if self.mode == "classical":
                        self._w(tm, "W1662", f"テンポ記号 '{tm.text}' に数値がありません"
                                             f"（直前のテンポ q={cur} のままにしました）")
                if tm.pos == first_pos or (sc.measures and tm.pos[0] == sc.measures[0].m and tm.pos[1] == 0):
                    if self.header_tempo is not None and tm.bpm is not None and q != self.header_tempo:
                        self._w(tm, "W1663", f"ヘッダの tempo: {self.header_tempo} と曲頭のテンポ記号 "
                                             f"q={q} が違います（テンポ記号を使います）")
                    sc.meta["initial_tempo"] = q
                first_set = q if first_set is None else first_set
                last_set = q
            elif tm.kind == "a_tempo":
                q = last_set or initial
            elif tm.kind == "tempo_primo":
                q = first_set or initial
            else:
                q = tm.bpm * tm.beat_unit if tm.bpm else cur * (F(85, 100) if tm.kind == "meno_mosso"
                                                                  else F(115, 100))
            tm.effective_qbpm = q
            cur = q

    def _w(self, mk, code, msg):
        s = mk.src
        self.d.add(code, msg, line=s.line if s else None, col=s.col if s else None,
                   section=s.section if s else None, bar=s.bar if s else None)

    # ---------------- 事後検査
    def post_checks(self):
        sc = self.score
        self.check_repeats()
        # W1632
        first = sc.sections[0] if sc.sections else None
        for s in sc.sections:
            if s.rep and (s.last is not None or (s is first and s.pickup is not None)):
                pk = s.pickup if s is first else None
                full = F(4 * s.ts[0], s.ts[1])
                if pk is None or s.last is None or pk + s.last != full:
                    self.d.add("W1632", f"セクション {s.id} の弱起（{fmt_steps((pk or 0) * 4)}）と最終小節"
                                        f"（{fmt_steps((s.last or full) * 4)}）を足しても1小節になりません",
                               section=s.id, line=s.src.line if s.src else None)
        # W1661
        tms = [mk for mk in sc.marks if isinstance(mk, TempoMark)]
        last_m = sc.measures[-1].m if sc.measures else 0
        for sp in [mk for mk in sc.marks if isinstance(mk, TempoSpan)]:
            end_abs = sc.abs_w(sp.end)
            nxt = [t for t in tms if sc.abs_w(t.pos) >= end_abs]
            near_end = sp.end[0] > last_m - 4
            if nxt:
                nm = min(nxt, key=lambda t: sc.abs_w(t.pos)).pos[0]
                bad = nm - sp.end[0] >= 4
            else:
                bad = not near_end
            if bad:
                self._w(sp, "W1661", f"{sp.kind} の後に a_tempo などテンポを戻す記号がありません")
        # 役割・声部数（古典派）
        if self.mode == "classical":
            roles = [v.role for _, v in sc.voices()]
            if "melody" not in roles or not ({"bass", "accomp", "figuration"} & set(roles)):
                self.d.add("W1641", "role=melody と role=bass（または accomp）の声部が必要です"
                                    "（検証器が音域で外声を推定します）")
            for p in sc.parts:
                for st in p.staves:
                    n = len([v for v in p.voices if v.staff == st.number])
                    if n >= 3:
                        self.d.add("W1642", f"パート {p.id} の第{st.number}段に {n} 声部あります"
                                            f"（古典派モードの推奨は2まで）")
            for _, v in sc.voices():
                if v.voice > 1 and not any(e.kind == "note" for e in v.events):
                    self.d.add("W1643", f"トラック '{v.id}' に音符がありません", track=v.id)
        # E1618（S3 に分類）
        for p, v in sc.voices():
            if not p.range:
                continue
            lo, hi = p.range
            for e in v.events:
                for h in e.heads:
                    if not lo.midi <= h.pitch.midi <= hi.midi:
                        s = e.src
                        self.d.add("E1618", f"{h.pitch.name} は {p.id} の音域 {lo.name}–{hi.name} の外です",
                                   line=s.line if s else None, col=s.col if s else None,
                                   section=s.section if s else None, bar=s.bar if s else None,
                                   track=v.id, m=e.m)

    def check_repeats(self):
        sc = self.score
        from .views import unfold
        sc.invalidate()
        if sc.sections and unfold(sc).overflow:
            self.d.add("E1631", "反復を展開すると書かれた小節数の8倍を超えます（反復かジャンプが循環しています）")
        groups = self.volta_groups()
        open_rep = False
        for i, s in enumerate(sc.sections):
            line = s.src.line if s.src else None
            if s.rep in ("start", "both"):
                if open_rep and s.rep == "start":
                    self.d.add("E1631", f"セクション {s.id} の反復の始まりの前に、前の反復が閉じていません",
                               section=s.id, line=line)
                open_rep = True
            if s.volta and not open_rep and min(s.volta) == 1:
                self.d.add("E1631", f"セクション {s.id} の volta の前に反復の始まり（rep=start）がありません",
                           section=s.id, line=line)
            implied_end = bool(s.volta) and max(s.volta) < groups.get(i, 0)
            if s.rep in ("end", "both") or implied_end:
                if not open_rep:
                    self.d.add("E1631", f"セクション {s.id} の反復の終わりに対応する始まりがありません",
                               section=s.id, line=line, hint="反復を始めるセクションに rep=start を書いてください")
                open_rep = bool(s.volta) and implied_end
            if s.volta and max(s.volta) == groups.get(i):
                open_rep = False
            if s.jump and s.jump.startswith("ds") and not any(x.segno for x in sc.sections):
                self.d.add("E1631", f"{s.jump} の飛び先 segno がありません", section=s.id, line=line)
            if s.jump == "ds_coda" and not (any(x.tocoda for x in sc.sections) and
                                            any(x.coda for x in sc.sections)):
                self.d.add("E1631", "ds_coda には tocoda と coda のセクションが必要です", section=s.id,
                           line=line)
            if s.jump in ("dc_fine", "ds_fine") and not any(x.fine for x in sc.sections):
                self.d.add("E1631", f"{s.jump} の終わり（fine）がありません", section=s.id, line=line)


def parse_song(text: str) -> ParseResult:
    return Parser(text).run()
