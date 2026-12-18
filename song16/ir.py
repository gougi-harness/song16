"""song-1.6 内部中間表現（IR）。記譜仕様 §2 に対応する。

- 時間は ql（4分音符 = 1）の Fraction で持つ（§2.1）。
- 本体は「書かれた楽譜」。反復の展開・テンポの秒換算などは views.py の派生ビューで計算する。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, fields as dc_fields
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

F = Fraction
Position = Tuple[int, Fraction]  # (m, 小節内オフセット ql)

STEP_BASE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
ALTER_TXT = {-2: "bb", -1: "b", 0: "", 1: "#", 2: "##"}
ACC_ALTER = {None: 0, "": 0, "#": 1, "##": 2, "x": 2, "b": -1, "bb": -2}
PITCH_RE = re.compile(r"^([A-G])(##|x|#|bb|b)?(-?\d+)$")
SHARP_SPELL = [("C", 0), ("C", 1), ("D", 0), ("D", 1), ("E", 0), ("F", 0),
               ("F", 1), ("G", 0), ("G", 1), ("A", 0), ("A", 1), ("B", 0)]


@dataclass(frozen=True)
class Pitch:
    step: str
    alter: int
    octave: int

    @property
    def midi(self) -> int:
        return 12 * (self.octave + 1) + STEP_BASE[self.step] + self.alter

    @property
    def name(self) -> str:
        return f"{self.step}{ALTER_TXT[self.alter]}{self.octave}"

    @staticmethod
    def from_midi(n: int) -> "Pitch":
        step, alter = SHARP_SPELL[n % 12]
        return Pitch(step, alter, n // 12 - 1)

    def __str__(self) -> str:  # pragma: no cover - 表示用
        return self.name


def parse_pitch(text: str) -> Optional[Pitch]:
    m = PITCH_RE.match(text)
    if not m:
        return None
    return Pitch(m.group(1), ACC_ALTER[m.group(2)], int(m.group(3)))


@dataclass(frozen=True)
class SrcRef:
    line: int
    col: int
    section: Optional[str] = None
    bar: Optional[int] = None
    track: Optional[str] = None
    text: str = ""


@dataclass
class Head:
    id: str
    pitch: Pitch
    tie_start: bool = False
    tie_stop: bool = False


@dataclass
class Ornament:
    kind: str  # trill|mordent|prall|turn|turn_after|invturn|arp
    aux_alter: Optional[int] = None
    start: Optional[str] = None  # upper|main|None
    nachschlag: bool = False


@dataclass
class GraceInfo:
    style: str  # acciaccatura|appoggiatura
    notated: Fraction  # 表記上の音価（ql）
    principal: str = ""


@dataclass
class Event:
    id: str
    kind: str  # note|rest|grace
    m: int
    off: Fraction
    dur: Fraction  # 実際に占める時間（連符比を掛けた後）。grace は 0
    written: Fraction  # 書かれた音価（連符比を掛ける前、ql）。grace は表記音価
    heads: List[Head] = field(default_factory=list)
    tuplets: List[str] = field(default_factory=list)  # 外側→内側
    grace: Optional[GraceInfo] = None
    artic: set = field(default_factory=set)
    orns: List[Ornament] = field(default_factory=list)
    fermata: Optional[str] = None  # normal|short|long
    slur_start: List[str] = field(default_factory=list)
    slur_stop: List[str] = field(default_factory=list)
    flags: set = field(default_factory=set)
    tags: Dict[str, str] = field(default_factory=dict)
    src: Optional[SrcRef] = None
    voice: str = ""  # 所属する声部（トラック）id
    # パース時の内部情報（スラーの解決用。IR JSON には出さない）
    _slur_open: int = 0
    _slur_close: int = 0

    @property
    def end(self) -> Fraction:
        return self.off + self.dur

    @property
    def is_note(self) -> bool:
        return self.kind == "note"


@dataclass
class Tuplet:
    id: str
    actual: int
    normal: int
    normal_type: Fraction  # 基準音符の ql
    parent: Optional[str]
    m: int
    events: List[str] = field(default_factory=list)


@dataclass
class Voice:
    id: str
    part: str
    staff: int
    voice: int
    role: str
    auto: bool
    events: List[Event] = field(default_factory=list)
    attrs: Dict[str, str] = field(default_factory=dict)  # 1.x のトラック属性（pan, level, style …）
    lane: Optional[str] = None  # grid: のレーン（bd, hh …）から作った声部なら、そのレーン名


@dataclass
class Staff:
    number: int
    clef: str = "G"
    clef_changes: List[Tuple[Position, str]] = field(default_factory=list)


@dataclass
class Part:
    id: str
    name: str
    source: str
    range: Optional[Tuple[Pitch, Pitch]]
    staves: List[Staff]
    voices: List[Voice] = field(default_factory=list)
    percussion: bool = False
    implicit: bool = False  # 1.5 互換で暗黙に作られたパート
    kind: Optional[str] = None  # v1.0（B3）: part: の kind=。None なら音源から推定する（song16.parts.part_kind）
    transpose: int = 0  # v1.0（B4）: 実音 = 記譜音 + transpose（半音）。楽譜は実音で書く。MusicXML だけが記譜音に直す


@dataclass
class Measure:
    m: int
    number: str
    section: str
    bar: int
    ts: Tuple[int, int]
    len: Fraction
    pad_left: Fraction = F(0)
    pad_right: Fraction = F(0)
    key: Tuple[int, str] = (0, "major")
    key_name: Tuple[str, str] = ("C", "major")
    bar_left: Optional[str] = None
    bar_right: str = "regular"
    endings: List[int] = field(default_factory=list)

    @property
    def full_len(self) -> Fraction:
        n, d = self.ts
        return F(4 * n, d)

    @property
    def beat_len(self) -> Fraction:
        return F(4, self.ts[1])


@dataclass
class Section:
    id: str
    first_m: int
    n_bars: int
    measure_ms: List[int]
    pickup: Optional[Fraction]
    last: Optional[Fraction]
    key: Tuple[int, str]
    key_name: Tuple[str, str]
    ts: Tuple[int, int]
    rep: Optional[str] = None  # start|end|both
    times: int = 2
    volta: List[int] = field(default_factory=list)
    fine: bool = False
    segno: bool = False
    coda: bool = False
    tocoda: bool = False
    jump: Optional[str] = None
    jump_repeats: bool = False
    bar: Optional[str] = None
    legacy: Dict[str, str] = field(default_factory=dict)
    derived: Optional[dict] = None  # lint 仕様 §10.5 A1（予約）
    src: Optional[SrcRef] = None

    def m_of_bar(self, bar: int) -> Optional[int]:
        if bar == 0:
            return self.measure_ms[0] if self.pickup is not None else None
        offset = 1 if self.pickup is not None else 0
        if 1 <= bar <= self.n_bars:
            return self.measure_ms[offset + bar - 1]
        return None


# ---- 記号（marks） ----
Scope = Tuple[str, Optional[str]]


@dataclass
class DynamicMark:
    pos: Position
    scope: Scope
    value: str
    subito: bool = False
    passes: Optional[set] = None
    src: Optional[SrcRef] = None
    type: str = "dynamic"


@dataclass
class Hairpin:
    start: Position
    end: Optional[Position]
    scope: Scope
    kind: str  # cresc|dim
    style: str  # wedge|text
    open_end: bool = False
    passes: Optional[set] = None
    src: Optional[SrcRef] = None
    type: str = "hairpin"


def in_pass(mk, pass_no) -> bool:
    """記号が、その通過（pass）で有効か（pass= の無い記号はすべての通過で有効）。"""
    ps = getattr(mk, "passes", None)
    return not ps or pass_no in ps


def event_fermata_passes(e) -> Optional[set]:
    """記号行の fermata pass=… から配ったフェルマータの通過（v0.7）。無ければ None。"""
    t = e.tags.get("fermata_passes") if e.tags else None
    return {int(x) for x in str(t).split(",")} if t else None


@dataclass
class TempoMark:
    pos: Position
    text: Optional[str]
    bpm: Optional[Fraction]
    beat_unit: Fraction = F(1)
    kind: str = "set"  # set|a_tempo|tempo_primo|meno_mosso|piu_mosso
    effective_qbpm: Optional[Fraction] = None  # 書かれた順で解決した4分音符換算の値
    src: Optional[SrcRef] = None
    type: str = "tempo"
    passes: Optional[set] = None  # v0.7: pass= の通過だけで有効（None = すべて）。IR JSON には None のとき出さない
    _json_omit_none = ("passes",)


@dataclass
class TempoSpan:
    start: Position
    end: Position
    kind: str  # rit|rall|accel
    degree: str = "normal"  # poco|normal|molto
    target_bpm: Optional[Fraction] = None  # 4分音符換算
    src: Optional[SrcRef] = None
    type: str = "tempo_span"
    passes: Optional[set] = None
    _json_omit_none = ("passes",)


@dataclass
class FermataMark:
    pos: Position
    shape: str = "normal"
    at_barline: bool = False
    src: Optional[SrcRef] = None
    type: str = "fermata"
    passes: Optional[set] = None
    _json_omit_none = ("passes",)


@dataclass
class Caesura:
    pos: Position
    kind: str  # caesura|breath
    src: Optional[SrcRef] = None
    type: str = "caesura"
    passes: Optional[set] = None
    _json_omit_none = ("passes",)


@dataclass
class ClefChange:
    pos: Position
    part: str
    staff: int
    clef: str
    src: Optional[SrcRef] = None
    type: str = "clef"


@dataclass
class SectionWord:
    """セクションに付く文字記号（Fine, D.C. など）。MusicXML 書き出し用。"""
    pos: Position
    kind: str  # fine|dc|dc_fine|ds|ds_fine|ds_coda|segno|coda|tocoda|section_tempo
    type: str = "section_word"


# ---- 注釈 ----
@dataclass
class HarmonyAnn:
    pos: Position
    key: Tuple[str, str]
    rn: str
    root: Optional[Pitch] = None  # S4 で music21 により埋める
    bass: Optional[Pitch] = None
    inversion: Optional[int] = None
    members: Optional[Dict[str, Pitch]] = None
    applied_to: Optional[str] = None
    src: Optional[SrcRef] = None
    type: str = "harmony"


@dataclass
class ChordSymbolAnn:
    """1.x の chords: 行のコード記号（ポップスのコード名。ローマ数字の HarmonyAnn とは別物）。"""
    pos: Position
    dur: Fraction
    symbol: str
    src: Optional[SrcRef] = None
    type: str = "chord_symbol"


@dataclass
class CadenceAnn:
    pos: Position
    ctype: str
    src: Optional[SrcRef] = None
    type: str = "cadence"
    lead: Optional[str] = None  # v1.0（B2）: cad: 8.1 PAC lead=v1。その終止だけ旋律の声部を指定する
    _json_omit_none = ("lead",)  # 書かなければ IR JSON に出さない


@dataclass
class ArrangementEvent:
    """編曲の仕掛け（v0.3）。fill（フィル）・kime（キメ）・drop（音抜き）。

    - fill: [start, end) の区間。tracks が None なら打楽器のトラック（ドラム）が叩く
    - kime: start の1点（end は None）。tracks が None なら全トラックがそろえて打つ
    - drop: [start, end) の区間、tracks のトラックを鳴らさない（tracks は必ず指定される）
    origin は "legacy"（1.x の見出し属性 fill= / kime= / solo= から写したもの）か "arr"（1.6 の arr: 行）。
    """
    kind: str
    start: Position
    end: Optional[Position]
    tracks: Optional[List[str]]
    section: str
    origin: str
    params: Dict[str, str] = field(default_factory=dict)
    passes: Optional[set] = None
    src: Optional[SrcRef] = None
    type: str = "arrangement"


@dataclass
class ScaleSetDecl:
    # song16 D-F5-1: 楽譜側で宣言する「音の集合」（全音音階・オクタトニック・教会旋法など）の宣言。
    # 1つの宣言が1つのセクション全体（そのセクションの全小節）に有効。曲全体への宣言は、
    # 対象のすべてのセクションに同じ ScaleSetDecl が個別に追加される形で表す
    # （IR の段階では常に「セクション単位」に正規化済み。parser.py の marks_scale を参照）。
    # pcs: 集合の各音の絶対ピッチクラス（0-11）の集合（root 転移済み）。
    # S4（lint/s4_harmony.py・lint/views4.py）はこの pcs を参照し、区間内の音が集合の元であれば
    # 「分類できない非和声音（W2121）」として扱わない。
    section: str
    name: str  # scale_sets.sets のキー（例 whole_tone）
    root: Pitch
    pcs: frozenset  # frozenset[int]。絶対 pc（0-11）の集合
    degrees_text: str = ""  # 宣言文中の degrees= の生テキスト（診断・表示用。無ければ空）
    src: Optional[SrcRef] = None
    type: str = "scale_set"


@dataclass
class Score:
    meta: Dict[str, object]
    measures: List[Measure] = field(default_factory=list)
    sections: List[Section] = field(default_factory=list)
    parts: List[Part] = field(default_factory=list)
    marks: list = field(default_factory=list)
    annotations: list = field(default_factory=list)
    tuplets: Dict[str, Tuplet] = field(default_factory=dict)
    arrangement: List[ArrangementEvent] = field(default_factory=list)
    plan: Optional[dict] = None  # 第III部 §31: ファイル内のプランをコンパイルした PlanIR v0.2（無ければ None）
    perf: Optional[dict] = None  # song-1.7 の演奏の指示（perf・ped・bal。演奏層 §4）。無ければ None
    scale_sets: List[ScaleSetDecl] = field(default_factory=list)  # D-F5-1: 音の集合の宣言（宣言がなければ空）

    # ---- 参照用 ----
    def measure(self, m: int) -> Measure:
        return self._mindex()[m]

    def _mindex(self) -> Dict[int, Measure]:
        idx = getattr(self, "_mi", None)
        if idx is None or len(idx) != len(self.measures):
            idx = {ms.m: ms for ms in self.measures}
            self._mi = idx
        return idx

    def section(self, sid: str) -> Optional[Section]:
        for s in self.sections:
            if s.id == sid:
                return s
        return None

    def section_of(self, m: int) -> Optional[Section]:
        ms = self._mindex().get(m)
        return self.section(ms.section) if ms else None

    def scale_set_of(self, section_id: str) -> Optional["ScaleSetDecl"]:
        """D-F5-1: あるセクションに宣言された ScaleSetDecl。無ければ None。
        同じセクションに複数宣言があった場合は最後のもの（parser.py が警告する）。"""
        decl = None
        for sd in self.scale_sets:
            if sd.section == section_id:
                decl = sd
        return decl

    def voices(self):
        for p in self.parts:
            for v in p.voices:
                yield p, v

    def voice(self, vid: str) -> Optional[Voice]:
        for _, v in self.voices():
            if v.id == vid:
                return v
        return None

    def part(self, pid: str) -> Optional[Part]:
        for p in self.parts:
            if p.id == pid:
                return p
        return None

    def abs_w(self, pos: Position) -> Fraction:
        """書かれた楽譜上の累積時刻（反復を展開しない）。"""
        m, off = pos
        t = F(0)
        for ms in self.measures:
            if ms.m == m:
                return t + off
            t += ms.len
        raise KeyError(m)

    def events_in(self, voice: Voice, m: int) -> List[Event]:
        cache = getattr(self, "_evidx", None)
        if cache is None:
            cache = {}
            for _, v in self.voices():
                d: Dict[int, List[Event]] = {}
                for e in v.events:
                    d.setdefault(e.m, []).append(e)
                cache[v.id] = d
            self._evidx = cache
        return cache.get(voice.id, {}).get(m, [])

    def invalidate(self):
        self._evidx = None
        self._mi = None

    @property
    def total_written(self) -> Fraction:
        return sum((ms.len for ms in self.measures), F(0))


# ---- JSON（§2.9） ----
def _fr(x) -> Optional[str]:
    if x is None:
        return None
    x = F(x)
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def _pos(p):
    return None if p is None else [p[0], _fr(p[1])]


def _src(s: Optional[SrcRef]):
    if s is None:
        return None
    return {"line": s.line, "col": s.col, "section": s.section, "bar": s.bar,
            "track": s.track, "text": s.text}


def event_to_json(e: Event) -> dict:
    d = {"id": e.id, "kind": e.kind, "m": e.m, "off": _fr(e.off), "dur": _fr(e.dur),
         "written": _fr(e.written),
         "heads": [{"id": h.id, "pitch": h.pitch.name, "midi": h.pitch.midi,
                    "tie_start": h.tie_start, "tie_stop": h.tie_stop} for h in e.heads],
         "tuplets": list(e.tuplets), "artic": sorted(e.artic),
         "orns": [{"kind": o.kind, "start": o.start, "nachschlag": o.nachschlag,
                   "aux_alter": o.aux_alter} for o in e.orns],
         "fermata": e.fermata, "slur_start": list(e.slur_start), "slur_stop": list(e.slur_stop),
         "flags": sorted(e.flags), "tags": dict(e.tags), "src": _src(e.src)}
    if e.grace:
        d["grace"] = {"style": e.grace.style, "notated": _fr(e.grace.notated),
                      "principal": e.grace.principal}
    return d


def mark_to_json(mk) -> dict:
    d = {"type": mk.type}
    for fld in dc_fields(mk):
        k, v = fld.name, getattr(mk, fld.name)
        if k in ("type",):
            continue
        if v is None and k in getattr(mk, "_json_omit_none", ()):
            continue
        if k in ("pos", "start", "end"):
            d[k] = _pos(v)
        elif k == "src":
            d[k] = _src(v)
        elif isinstance(v, Fraction):
            d[k] = _fr(v)
        elif isinstance(v, (set, frozenset)):
            d[k] = sorted(v)
        elif isinstance(v, Pitch):
            d[k] = v.name
        elif isinstance(v, dict):
            d[k] = {kk: (vv.name if isinstance(vv, Pitch) else vv) for kk, vv in v.items()}
        else:
            d[k] = v
    return d


def voice_to_json(v: Voice) -> dict:
    d = {"id": v.id, "staff": v.staff, "voice": v.voice, "role": v.role, "auto": v.auto,
         "events": [event_to_json(e) for e in v.events]}
    if v.attrs:
        d["attrs"] = dict(v.attrs)
    if v.lane:
        d["lane"] = v.lane
    return d


def part_to_json(p: Part) -> dict:
    d = {"id": p.id, "name": p.name, "source": p.source,
         "range": [p.range[0].name, p.range[1].name] if p.range else None,
         "staves": [{"number": st.number, "clef": st.clef,
                     "clef_changes": [[_pos(pos), c] for pos, c in st.clef_changes]}
                    for st in p.staves],
         "voices": [voice_to_json(v) for v in p.voices]}
    if p.percussion:
        d["percussion"] = True
    # v1.0: 書いたときだけ出す（書かない楽譜の IR JSON を v0.9 と同じバイト列に保つ）
    if p.kind:
        d["kind"] = p.kind
    if p.transpose:
        d["transpose"] = p.transpose
    return d


def score_to_json(score: Score, ir_version: str = "1.0") -> dict:
    return {
        "ir_version": ir_version,
        "format": score.meta.get("format"),
        "mode": score.meta.get("mode"),
        "meta": {k: (_fr(v) if isinstance(v, Fraction) else v) for k, v in score.meta.items()},
        "measures": [{"m": ms.m, "number": ms.number, "section": ms.section, "bar": ms.bar,
                      "ts": list(ms.ts), "len": _fr(ms.len), "pad_left": _fr(ms.pad_left),
                      "pad_right": _fr(ms.pad_right), "key": list(ms.key),
                      "bar_left": ms.bar_left, "bar_right": ms.bar_right,
                      "endings": list(ms.endings)} for ms in score.measures],
        "sections": [{"id": s.id, "first_m": s.first_m, "n_bars": s.n_bars,
                      "measures": list(s.measure_ms), "pickup": _fr(s.pickup), "last": _fr(s.last),
                      "key": list(s.key), "ts": list(s.ts), "rep": s.rep, "times": s.times,
                      "volta": list(s.volta), "fine": s.fine, "segno": s.segno, "coda": s.coda,
                      "tocoda": s.tocoda, "jump": s.jump, "jump_repeats": s.jump_repeats,
                      "legacy": dict(s.legacy)} for s in score.sections],
        "parts": [part_to_json(p) for p in score.parts],
        "tuplets": [{"id": t.id, "actual": t.actual, "normal": t.normal,
                     "normal_type": _fr(t.normal_type), "parent": t.parent, "m": t.m,
                     "events": list(t.events)} for t in score.tuplets.values()],
        "marks": [mark_to_json(mk) for mk in score.marks],
        "annotations": [mark_to_json(a) for a in score.annotations],
        # 編曲イベントは、ある場合だけ出す（無い楽譜の IR JSON を v0.2 と同じに保つため）
        **({"arrangement": [mark_to_json(a) for a in score.arrangement]} if score.arrangement else {}),
        # プランは、ある場合だけ出す（プランの無い楽譜の IR JSON を v0.4 と同じバイト列に保つため。§31.2）
        **({"plan": _plan_json(score.plan)} if score.plan else {}),
        # 演奏の指示も、ある場合だけ出す（song-1.7。1.6 以前の楽譜の IR JSON は変わらない）
        **({"perf": _perf_json(score.perf)} if score.perf else {}),
        # D-F5-1: 音の集合の宣言も、ある場合だけ出す（宣言のない楽譜の IR JSON は変わらない）
        **({"scale_sets": [mark_to_json(sd) for sd in score.scale_sets]} if score.scale_sets else {}),
    }


def _perf_json(d: dict) -> dict:
    out = {"header": dict(d.get("header", {})), "sections": {k: dict(v) for k, v in d.get("sections", {}).items()},
           "ped": [], "bal": [dict(b) for b in d.get("bal", [])]}
    for p in d.get("ped", []):
        q = dict(p)
        q["start"] = _pos(p["start"])
        q["end"] = _pos(p["end"]) if p.get("end") else None
        out["ped"].append(q)
    return out


def _plan_json(plan: dict) -> dict:
    """PlanIR を JSON に出せる形にする（内部用のキー `_` 始まりと、行番号は出さない）。"""
    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items() if not str(k).startswith("_") and k not in ("line", "ok")}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, Fraction):
            return _fr(x)
        if isinstance(x, set):
            return sorted(x)
        return x
    return clean(plan)
