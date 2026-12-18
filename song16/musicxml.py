"""MusicXML 4.0 書き出し（記譜仕様 §7）。標準ライブラリ（xml.etree）だけで書く。

- divisions は、曲中のすべての時間（音価・オフセット・小節長・記号の位置）の分母の最小公倍数。
  これで全ての <duration> が正確な整数になる（README「採用した判断」D-03）。
- 1つの記号で表せない音価（split_export）はタイで分割し、断片に {event_id}#k を振る。
- IR のイベントと MusicXML の音符の対応は *.map.json に書く（§7.1）。
"""
from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

from .ir import (Caesura, ClefChange, DynamicMark, Event, FermataMark, Hairpin, HarmonyAnn, Measure,
                 Part, Score, SectionWord, TempoMark, TempoSpan, Voice)

F = Fraction

TYPES = [(F(8), "breve"), (F(4), "whole"), (F(2), "half"), (F(1), "quarter"), (F(1, 2), "eighth"),
         (F(1, 4), "16th"), (F(1, 8), "32nd"), (F(1, 16), "64th"), (F(1, 32), "128th")]
DOT_MULT = [(0, F(1)), (1, F(3, 2)), (2, F(7, 4))]
CLEF_SIGN = {"G": ("G", "2"), "F": ("F", "4"), "C3": ("C", "3"), "C4": ("C", "4")}
ART_XML = {"staccato": "staccato", "staccatissimo": "staccatissimo", "tenuto": "tenuto",
           "portato": "detached-legato", "accent": "accent", "marcato": "strong-accent",
           "caesura": "caesura", "breath": "breath-mark"}
ORN_XML = {"mordent": "mordent", "prall": "inverted-mordent", "turn": "turn",
           "turn_after": "delayed-turn", "invturn": "inverted-turn"}
FERMATA_SHAPE = {"normal": "normal", "short": "angled", "long": "square"}
ACC_MARK = {1: "sharp", -1: "flat", 0: "natural", 2: "double-sharp", -2: "flat-flat"}
JUMP_WORDS = {"dc": "D.C.", "dc_fine": "D.C. al Fine", "ds": "D.S.", "ds_fine": "D.S. al Fine",
              "ds_coda": "D.S. al Coda"}
TEMPO_WORDS = {"a_tempo": "a tempo", "tempo_primo": "Tempo I", "meno_mosso": "meno mosso",
               "piu_mosso": "più mosso"}
UNIT_NAME = {F(1): ("quarter", 0), F(2): ("half", 0), F(1, 2): ("eighth", 0),
             F(3, 2): ("quarter", 1), F(3): ("half", 1), F(3, 4): ("eighth", 1)}
DOCTYPE = ('<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" '
           '"http://www.musicxml.org/dtds/partwise.dtd">')


def type_and_dots(written_ql: Fraction) -> Optional[Tuple[str, int]]:
    for base, name in TYPES:
        for dots, mult in DOT_MULT:
            if base * mult == written_ql:
                return name, dots
    return None


def split_written(w: Fraction) -> List[Fraction]:
    """表せない音価を、表せる音価の和に分ける（大きい順の貪欲法、付点まで）。"""
    cands = sorted({base * mult for base, _ in TYPES for _, mult in DOT_MULT[:2]}, reverse=True)
    out, rest = [], F(w)
    while rest > 0:
        for c in cands:
            if c <= rest:
                out.append(c)
                rest -= c
                break
        else:  # 128分音符より細かい残り（通常は起きない）
            out.append(rest)
            rest = F(0)
    return out


def _lcm(a: int, b: int) -> int:
    return a * b // math.gcd(a, b)


def compute_divisions(score: Score) -> int:
    d = 1
    vals = []
    for ms in score.measures:
        vals += [ms.len, ms.pad_left]
    for _, v in score.voices():
        for e in v.events:
            vals += [e.off, e.dur]
            if "split_export" in e.flags:
                ratio = e.dur / e.written if e.written else F(1)
                vals += [x * ratio for x in split_written(e.written)]
    for mk in score.marks:
        for attr in ("pos", "start", "end"):
            p = getattr(mk, attr, None)
            if p:
                vals.append(p[1])
    for a in score.annotations:
        vals.append(a.pos[1])
    for x in vals:
        d = _lcm(d, F(x).denominator)
    return d


class MusicXMLWriter:
    def __init__(self, score: Score):
        self.s = score
        self.div = compute_divisions(score)
        self.map: List[dict] = []
        self.unplaced_harmony: List[str] = []
        self._wedge_no = 0
        self._wedge_ids: Dict[int, int] = {}
        # 打楽器パート（gm:kit・grid:）は書き出さない（記譜仕様 §7.3。README D-45）
        self.xparts = [p for p in score.parts if not p.percussion]
        self.skipped_parts = [p.id for p in score.parts if p.percussion]

    def dur(self, ql: Fraction) -> int:
        v = F(ql) * self.div
        if v.denominator != 1:
            raise ValueError(f"divisions {self.div} で {ql} を表せません")
        return int(v)

    # ---------------------------------------------------------------- 全体
    def build(self) -> ET.Element:
        root = ET.Element("score-partwise", version="4.0")
        if self.s.meta.get("title"):
            work = ET.SubElement(root, "work")
            ET.SubElement(work, "work-title").text = str(self.s.meta["title"])
        ident = ET.SubElement(root, "identification")
        enc = ET.SubElement(ident, "encoding")
        ET.SubElement(enc, "software").text = "song16 stage0"
        pl = ET.SubElement(root, "part-list")
        self.pids = {}
        for k, p in enumerate(self.xparts, start=1):
            pid = f"P{k}"
            self.pids[p.id] = pid
            sp = ET.SubElement(pl, "score-part", id=pid)
            ET.SubElement(sp, "part-name").text = p.name
            si = ET.SubElement(sp, "score-instrument", id=f"{pid}-I1")
            ET.SubElement(si, "instrument-name").text = p.source
            mi = ET.SubElement(sp, "midi-instrument", id=f"{pid}-I1")
            ET.SubElement(mi, "midi-channel").text = str(10 if p.percussion else min(16, k))
            ET.SubElement(mi, "midi-program").text = str(self._program(p))
        self._prepare_directions()
        for p in self.xparts:
            self.write_part(root, p)
        return root

    @staticmethod
    def _program(p: Part) -> int:
        src = p.source.lower()
        if src.startswith("gm:"):
            try:
                return int(src[3:]) + 1
            except ValueError:
                return 1
        return 1

    def to_string(self) -> str:
        root = self.build()
        ET.indent(root, space="  ")
        body = ET.tostring(root, encoding="unicode")
        return '<?xml version="1.0" encoding="UTF-8"?>\n' + DOCTYPE + "\n" + body + "\n"

    # ---------------------------------------------------------------- 記号を小節ごとに集める
    def _prepare_directions(self):
        # dirs[part_id][m] = [(off, order, kind, obj)]
        self.dirs: Dict[str, Dict[int, list]] = {p.id: {} for p in self.s.parts}
        first_part = self.xparts[0].id if self.xparts else None

        def add(pid, m, off, order, kind, obj):
            if pid is None:
                return
            self.dirs[pid].setdefault(m, []).append((off, order, kind, obj))

        def scope_part(scope):
            if scope[0] == "part":
                return scope[1]
            if scope[0] == "voice":
                for p, v in self.s.voices():
                    if v.id == scope[1]:
                        return p.id
            return None

        for mk in self.s.marks:
            if isinstance(mk, DynamicMark):
                pids = [p.id for p in self.s.parts] if mk.scope[0] == "score" else [scope_part(mk.scope)]
                for pid in pids:
                    add(pid, mk.pos[0], mk.pos[1], 2, "dyn", mk)
            elif isinstance(mk, Hairpin):
                pids = [p.id for p in self.s.parts] if mk.scope[0] == "score" else [scope_part(mk.scope)]
                for pid in pids:
                    add(pid, mk.start[0], mk.start[1], 3, "hp_start", mk)
                    if mk.end is not None:
                        add(pid, mk.end[0], mk.end[1], 1, "hp_stop", mk)
            elif isinstance(mk, TempoMark):
                add(first_part, mk.pos[0], mk.pos[1], 4, "tempo", mk)
            elif isinstance(mk, TempoSpan):
                add(first_part, mk.start[0], mk.start[1], 4, "span_start", mk)
                add(first_part, mk.end[0], mk.end[1], 1, "span_stop", mk)
            elif isinstance(mk, ClefChange):
                add(mk.part, mk.pos[0], mk.pos[1], 0, "clef", mk)
            elif isinstance(mk, SectionWord):
                add(first_part, mk.pos[0], mk.pos[1], 5, "word", mk)

    # ---------------------------------------------------------------- パート
    def write_part(self, root, p: Part):
        pel = ET.SubElement(root, "part", id=self.pids[p.id])
        prev: Optional[Measure] = None
        voices = sorted(p.voices, key=lambda v: (v.staff, v.voice))
        harm_by_m: Dict[int, list] = {}
        for a in self.s.annotations:
            if isinstance(a, HarmonyAnn):
                harm_by_m.setdefault(a.pos[0], []).append(a)
        lowest_staff = len(p.staves)
        is_first_part = p is self.xparts[0]
        bar_fermatas = {mk.pos[0] for mk in self.s.marks if isinstance(mk, FermataMark) and mk.at_barline}
        for meas in self.s.measures:
            attrs = {"number": meas.number}
            if meas.m == 0:
                attrs["implicit"] = "yes"
            mel = ET.SubElement(pel, "measure", **attrs)
            self._left_barline(mel, meas)
            self._attributes(mel, meas, prev, p)
            cursor = F(0)
            first = True
            # 和声（歌詞として最低段に書く）
            harm_here = harm_by_m.get(meas.m, []) if is_first_part else []
            placed = set()
            for v in voices:
                evs = self.s.events_in(v, meas.m)
                if not evs:
                    if v.voice == 1 and not any(self.s.events_in(o, meas.m) for o in voices
                                                if o.staff == v.staff):
                        if not first and cursor:
                            self._backup(mel, cursor)
                        self._measure_rest(mel, meas, v, p)
                        cursor, first = meas.len, False
                    continue
                if not first and cursor:
                    self._backup(mel, cursor)
                cursor = F(0)
                xml_voice = (v.staff - 1) * 4 + v.voice
                idx = 0
                for e in evs:
                    lyric = None
                    if harm_here and v.staff == lowest_staff and e.kind == "note":
                        for a in harm_here:
                            if id(a) not in placed and a.pos[1] == e.off:
                                lyric = self._harm_text(a)
                                placed.add(id(a))
                    idx = self._write_event(mel, e, v, p, meas, xml_voice, idx, lyric)
                    cursor = e.off + e.dur
                first = False
            for a in harm_here:
                if id(a) not in placed:
                    # 最低段のその位置に音の onset が無い（保持音・休符）。表示は省き、.map.json に記録する
                    self.unplaced_harmony.append(f"m{meas.m}@{a.pos[1]}:{a.rn}")
            # 方向記号
            dl = sorted(self.dirs.get(p.id, {}).get(meas.m, []), key=lambda x: (x[0], x[1]))
            if dl:
                if cursor:
                    self._backup(mel, cursor)
                cursor = F(0)
                for off, _, kind, obj in dl:
                    if off > cursor:
                        fw = ET.SubElement(mel, "forward")
                        ET.SubElement(fw, "duration").text = str(self.dur(off - cursor))
                        ET.SubElement(fw, "voice").text = "1"
                        ET.SubElement(fw, "staff").text = "1"
                        cursor = off
                    self._direction(mel, kind, obj, p)
            self._right_barline(mel, meas, meas.m in bar_fermatas)
            prev = meas

    def _harm_text(self, a: HarmonyAnn) -> str:
        sec = self.s.section_of(a.pos[0])
        if sec and a.key != sec.key_name:
            t, mode = a.key
            k = t if mode == "major" else t[0].lower() + t[1:]
            return f"{k}: {a.rn}"
        return a.rn

    # ---------------------------------------------------------------- 小節の付属物
    def _attributes(self, mel, meas: Measure, prev: Optional[Measure], p: Part):
        first = prev is None
        need = first or prev.key != meas.key or prev.ts != meas.ts
        if not need:
            return
        at = ET.SubElement(mel, "attributes")
        if first:
            ET.SubElement(at, "divisions").text = str(self.div)
        if first or prev.key != meas.key:
            k = ET.SubElement(at, "key")
            ET.SubElement(k, "fifths").text = str(meas.key[0] + _fifths_shift(p.transpose))
            ET.SubElement(k, "mode").text = meas.key[1]
        if first or prev.ts != meas.ts:
            t = ET.SubElement(at, "time")
            ET.SubElement(t, "beats").text = str(meas.ts[0])
            ET.SubElement(t, "beat-type").text = str(meas.ts[1])
        if first:
            if len(p.staves) > 1:
                ET.SubElement(at, "staves").text = str(len(p.staves))
            for st in p.staves:
                c = ET.SubElement(at, "clef", number=str(st.number))
                sign, line = CLEF_SIGN[st.clef]
                ET.SubElement(c, "sign").text = sign
                ET.SubElement(c, "line").text = line
            if p.transpose:
                # v1.0 B4: 実音 = 記譜音 + transpose。MusicXML の <transpose> は「記譜音から実音へ」の量
                g, rem, octs = _transpose_parts(p.transpose)
                tr = ET.SubElement(at, "transpose")
                ET.SubElement(tr, "diatonic").text = str(g)
                ET.SubElement(tr, "chromatic").text = str(rem)
                if octs:
                    ET.SubElement(tr, "octave-change").text = str(octs)

    def _left_barline(self, mel, meas: Measure):
        sec = self.s.section_of(meas.m)
        is_first = sec is not None and sec.measure_ms[0] == meas.m
        rep = meas.bar_left == "repeat_start"
        ending = is_first and bool(meas.endings)
        if not (rep or ending):
            return
        bl = ET.SubElement(mel, "barline", location="left")
        if rep:
            ET.SubElement(bl, "bar-style").text = "heavy-light"
        if ending:
            ET.SubElement(bl, "ending", number=",".join(map(str, meas.endings)), type="start").text = \
                ",".join(map(str, meas.endings)) + "."
        if rep:
            ET.SubElement(bl, "repeat", direction="forward")

    def _right_barline(self, mel, meas: Measure, fermata: bool):
        sec = self.s.section_of(meas.m)
        is_last = sec is not None and sec.measure_ms[-1] == meas.m
        style = {"repeat_end": "light-heavy", "double": "light-light", "final": "light-heavy"}.get(
            meas.bar_right)
        ending = is_last and bool(meas.endings)
        if not (style or ending or fermata):
            return
        bl = ET.SubElement(mel, "barline", location="right")
        if style:
            ET.SubElement(bl, "bar-style").text = style
        if fermata:
            ET.SubElement(bl, "fermata", type="upright").text = "normal"
        if ending:
            etype = "stop" if meas.bar_right == "repeat_end" else "discontinue"
            ET.SubElement(bl, "ending", number=",".join(map(str, meas.endings)), type=etype)
        if meas.bar_right == "repeat_end":
            r = ET.SubElement(bl, "repeat", direction="backward")
            if sec and sec.times > 2 and not sec.volta:
                r.set("times", str(sec.times))

    def _backup(self, mel, amount):
        b = ET.SubElement(mel, "backup")
        ET.SubElement(b, "duration").text = str(self.dur(amount))

    def _measure_rest(self, mel, meas, v: Voice, p: Part):
        n = ET.SubElement(mel, "note")
        ET.SubElement(n, "rest", measure="yes")
        ET.SubElement(n, "duration").text = str(self.dur(meas.len))
        ET.SubElement(n, "voice").text = str((v.staff - 1) * 4 + 1)
        if len(p.staves) > 1:
            ET.SubElement(n, "staff").text = str(v.staff)

    # ---------------------------------------------------------------- 音符
    def _write_event(self, mel, e: Event, v: Voice, p: Part, meas: Measure, xml_voice: int,
                     idx: int, lyric: Optional[str]) -> int:
        if "spacer" in e.flags:
            fw = ET.SubElement(mel, "forward")
            ET.SubElement(fw, "duration").text = str(self.dur(e.dur))
            ET.SubElement(fw, "voice").text = str(xml_voice)
            if len(p.staves) > 1:
                ET.SubElement(fw, "staff").text = str(v.staff)
            return idx
        if e.kind == "rest" and "full_measure" in e.flags:
            n = ET.SubElement(mel, "note")
            ET.SubElement(n, "rest", measure="yes")
            ET.SubElement(n, "duration").text = str(self.dur(e.dur))
            ET.SubElement(n, "voice").text = str(xml_voice)
            if len(p.staves) > 1:
                ET.SubElement(n, "staff").text = str(v.staff)
            if e.fermata:
                nt = ET.SubElement(n, "notations")
                ET.SubElement(nt, "fermata", type="upright").text = FERMATA_SHAPE[e.fermata]
            self._map(p, meas, xml_voice, idx, e.id)
            return idx + 1
        ratio = e.dur / e.written if e.kind != "grace" and e.written else F(1)
        if "split_export" in e.flags:
            pieces = split_written(e.written)
        else:
            pieces = [e.written]
        for k, w in enumerate(pieces):
            frag_id = e.id if len(pieces) == 1 else f"{e.id}#{k + 1}"
            first, last = k == 0, k == len(pieces) - 1
            heads = e.heads if e.kind != "rest" else [None]
            for hi, h in enumerate(heads):
                n = ET.SubElement(mel, "note")
                if e.kind == "grace":
                    g = ET.SubElement(n, "grace")
                    if e.grace and e.grace.style == "acciaccatura":
                        g.set("slash", "yes")
                if hi > 0:
                    ET.SubElement(n, "chord")
                if h is None:
                    ET.SubElement(n, "rest")
                else:
                    pe = ET.SubElement(n, "pitch")
                    wp = _written(h.pitch, p.transpose) if p.transpose else h.pitch
                    ET.SubElement(pe, "step").text = wp.step
                    if wp.alter:
                        ET.SubElement(pe, "alter").text = str(wp.alter)
                    ET.SubElement(pe, "octave").text = str(wp.octave)
                if e.kind != "grace":
                    ET.SubElement(n, "duration").text = str(self.dur(w * ratio))
                tie_stop = (h is not None) and ((first and h.tie_stop) or not first)
                tie_start = (h is not None) and ((last and h.tie_start) or not last)
                if tie_stop:
                    ET.SubElement(n, "tie", type="stop")
                if tie_start:
                    ET.SubElement(n, "tie", type="start")
                ET.SubElement(n, "voice").text = str(xml_voice)
                td = type_and_dots(w if e.kind != "grace" else e.written)
                if td:
                    ET.SubElement(n, "type").text = td[0]
                    for _ in range(td[1]):
                        ET.SubElement(n, "dot")
                if e.tuplets:
                    tm = ET.SubElement(n, "time-modification")
                    act = nor = 1
                    for tid in e.tuplets:
                        t = self.s.tuplets[tid]
                        act *= t.actual
                        nor *= t.normal
                    inner = self.s.tuplets[e.tuplets[-1]]
                    ET.SubElement(tm, "actual-notes").text = str(act)
                    ET.SubElement(tm, "normal-notes").text = str(nor)
                    nt_ = type_and_dots(inner.normal_type)
                    if nt_:
                        ET.SubElement(tm, "normal-type").text = nt_[0]
                if len(p.staves) > 1:
                    ET.SubElement(n, "staff").text = str(v.staff)
                self._notations(n, e, h, hi == 0, first, last, tie_start, tie_stop)
                if lyric and hi == 0 and first:
                    ly = ET.SubElement(n, "lyric", number="1", placement="below")
                    ET.SubElement(ly, "syllabic").text = "single"
                    ET.SubElement(ly, "text").text = lyric
                if hi == 0:
                    self._map(p, meas, xml_voice, idx, frag_id)
                    idx += 1
        return idx

    def _map(self, p, meas, xml_voice, idx, eid):
        self.map.append({"part": self.pids[p.id], "measure_number": meas.number, "m": meas.m,
                         "voice": xml_voice, "index": idx, "event_id": eid})

    def _notations(self, n, e: Event, h, first_head, first_frag, last_frag, tie_start, tie_stop):
        nt = ET.Element("notations")
        if tie_stop:
            ET.SubElement(nt, "tied", type="stop")
        if tie_start:
            ET.SubElement(nt, "tied", type="start")
        if first_head:
            if first_frag:
                for sid in e.slur_start:
                    ET.SubElement(nt, "slur", type="start", number=self._slur_no(sid))
            if last_frag:
                for sid in e.slur_stop:
                    ET.SubElement(nt, "slur", type="stop", number=self._slur_no(sid))
            for level, tid in enumerate(e.tuplets, start=1):
                t = self.s.tuplets[tid]
                if t.events and t.events[0] == e.id and first_frag:
                    ET.SubElement(nt, "tuplet", type="start", number=str(level))
                if t.events and t.events[-1] == e.id and last_frag:
                    ET.SubElement(nt, "tuplet", type="stop", number=str(level))
            if first_frag:
                orn = None
                for o in e.orns:
                    if o.kind == "arp":
                        continue
                    if orn is None:
                        orn = ET.SubElement(nt, "ornaments")
                    if o.kind == "trill":
                        ET.SubElement(orn, "trill-mark")
                        ET.SubElement(orn, "wavy-line", type="start", number="1")
                        ET.SubElement(orn, "wavy-line", type="stop", number="1")
                    else:
                        ET.SubElement(orn, ORN_XML[o.kind])
                    if o.aux_alter is not None:
                        ET.SubElement(orn, "accidental-mark").text = ACC_MARK[o.aux_alter]
                arts = [a for a in sorted(e.artic) if a in ART_XML]
                if arts:
                    ae = ET.SubElement(nt, "articulations")
                    for a in arts:
                        ET.SubElement(ae, ART_XML[a])
            if e.fermata and last_frag:
                ET.SubElement(nt, "fermata", type="upright").text = FERMATA_SHAPE[e.fermata]
        if any(o.kind == "arp" for o in e.orns) and first_frag:
            ET.SubElement(nt, "arpeggiate")
        if len(nt):
            n.append(nt)

    def _slur_no(self, sid: str) -> str:
        if not hasattr(self, "_slurs"):
            self._slurs = {}
        if sid not in self._slurs:
            self._slurs[sid] = str((len(self._slurs) % 2) + 1)
        return self._slurs[sid]

    # ---------------------------------------------------------------- 方向記号
    def _direction(self, mel, kind: str, obj, p: Part):
        if kind == "clef":
            at = ET.SubElement(mel, "attributes")
            c = ET.SubElement(at, "clef", number=str(obj.staff))
            sign, line = CLEF_SIGN[obj.clef]
            ET.SubElement(c, "sign").text = sign
            ET.SubElement(c, "line").text = line
            return
        placement = "below" if kind in ("dyn", "hp_start", "hp_stop") else "above"
        d = ET.SubElement(mel, "direction", placement=placement)
        sound = None
        if kind == "dyn":
            mk: DynamicMark = obj
            if mk.passes:
                dt = ET.SubElement(d, "direction-type")
                ET.SubElement(dt, "words").text = f"{','.join(map(str, sorted(mk.passes)))}回目: " + \
                    ("sub. " if mk.subito else "") + mk.value
            else:
                if mk.subito:
                    dt = ET.SubElement(d, "direction-type")
                    ET.SubElement(dt, "words").text = "sub."
                dt = ET.SubElement(d, "direction-type")
                dy = ET.SubElement(dt, "dynamics")
                ET.SubElement(dy, mk.value)
        elif kind == "hp_start":
            mk: Hairpin = obj
            dt = ET.SubElement(d, "direction-type")
            if mk.style == "wedge":
                no = self._wedge_for(mk)
                ET.SubElement(dt, "wedge", type="crescendo" if mk.kind == "cresc" else "diminuendo",
                              number=str(no))
            else:
                ET.SubElement(dt, "words").text = "cresc." if mk.kind == "cresc" else "dim."
                if not mk.open_end:
                    dt2 = ET.SubElement(d, "direction-type")
                    ET.SubElement(dt2, "dashes", type="start", number=str(self._wedge_for(mk)))
        elif kind == "hp_stop":
            mk: Hairpin = obj
            dt = ET.SubElement(d, "direction-type")
            if mk.style == "wedge":
                ET.SubElement(dt, "wedge", type="stop", number=str(self._wedge_for(mk)))
            else:
                ET.SubElement(dt, "dashes", type="stop", number=str(self._wedge_for(mk)))
        elif kind == "tempo":
            mk: TempoMark = obj
            text = mk.text if mk.kind == "set" else TEMPO_WORDS.get(mk.kind)
            if mk.passes:  # v0.7: pass= の記号は文字で出し、再生用の意味（sound）は付けない（第I部 §7.3）
                dt = ET.SubElement(d, "direction-type")
                ET.SubElement(dt, "words").text = f"{','.join(map(str, sorted(mk.passes)))}回目:"
            if text:
                dt = ET.SubElement(d, "direction-type")
                ET.SubElement(dt, "words", **{"font-weight": "bold"}).text = text
            if mk.bpm is not None:
                dt = ET.SubElement(d, "direction-type")
                met = ET.SubElement(dt, "metronome")
                name, dots = UNIT_NAME.get(mk.beat_unit, ("quarter", 0))
                ET.SubElement(met, "beat-unit").text = name
                for _ in range(dots):
                    ET.SubElement(met, "beat-unit-dot")
                ET.SubElement(met, "per-minute").text = str(float(mk.bpm)).rstrip("0").rstrip(".")
            if not len(d):
                ET.SubElement(ET.SubElement(d, "direction-type"), "words").text = ""
            if mk.effective_qbpm and not mk.passes:
                sound = ET.Element("sound", tempo=_num(mk.effective_qbpm))
        elif kind == "span_start":
            mk: TempoSpan = obj
            word = {"rit": "rit.", "rall": "rall.", "accel": "accel."}[mk.kind]
            pre = {"poco": "poco ", "molto": "molto ", "normal": ""}[mk.degree]
            if mk.passes:
                pre = f"{','.join(map(str, sorted(mk.passes)))}回目: " + pre
            dt = ET.SubElement(d, "direction-type")
            ET.SubElement(dt, "words").text = pre + word
            dt2 = ET.SubElement(d, "direction-type")
            ET.SubElement(dt2, "dashes", type="start", number="3")
        elif kind == "span_stop":
            dt = ET.SubElement(d, "direction-type")
            ET.SubElement(dt, "dashes", type="stop", number="3")
        elif kind == "word":
            mk: SectionWord = obj
            dt = ET.SubElement(d, "direction-type")
            if mk.kind == "segno":
                ET.SubElement(dt, "segno")
                sound = ET.Element("sound", segno="s1")
            elif mk.kind == "coda":
                ET.SubElement(dt, "coda")
                sound = ET.Element("sound", coda="c1")
            elif mk.kind == "fine":
                ET.SubElement(dt, "words").text = "Fine"
                sound = ET.Element("sound", fine="yes")
            elif mk.kind == "tocoda":
                ET.SubElement(dt, "words").text = "To Coda"
                sound = ET.Element("sound", tocoda="c1")
            else:
                ET.SubElement(dt, "words").text = JUMP_WORDS[mk.kind]
                sound = ET.Element("sound", **({"dacapo": "yes"} if mk.kind.startswith("dc")
                                              else {"dalsegno": "s1"}))
        ET.SubElement(d, "staff").text = "1"
        if sound is not None:
            d.append(sound)

    def _wedge_for(self, mk) -> int:
        key = id(mk)
        if key not in self._wedge_ids:
            self._wedge_no = self._wedge_no % 6 + 1
            self._wedge_ids[key] = self._wedge_no
        return self._wedge_ids[key]


# ------------------------------------------------------------------ v1.0 B4: 移調楽器
_SEMI_TO_GEN = {0: 0, 1: 1, 2: 1, 3: 2, 4: 2, 5: 3, 6: 3, 7: 4, 8: 5, 9: 5, 10: 6, 11: 6}


def _transpose_parts(t: int):
    """transpose（半音、実音 - 記譜音）を MusicXML の (diatonic, chromatic, octave-change) にする。
    1オクターヴ未満の部分を diatonic・chromatic に、残りを octave-change に入れる（D-1010）。"""
    sign = -1 if t < 0 else 1
    octs, rem = divmod(abs(t), 12)
    return sign * _SEMI_TO_GEN[rem], sign * rem, sign * octs


def _written(pitch, t: int):
    """実音 pitch の記譜音（実音から transpose を引く）。綴りは度数で動かす（theory.transpose_real）。"""
    from .theory import transpose_real
    sign = -1 if t < 0 else 1
    octs, rem = divmod(abs(t), 12)
    g = sign * (7 * octs + _SEMI_TO_GEN[rem])
    return transpose_real(pitch, -g, -t)


def _fifths_shift(t: int) -> int:
    """記譜の調号を実音の調号から何個の5度ずらすか（オクターヴの移調なら 0）。"""
    rem = (-t) % 12
    if rem == 0:
        return 0
    f = (rem * 7) % 12
    return f - 12 if f > 6 else f


def _num(x: Fraction) -> str:
    f = float(x)
    return str(int(f)) if f == int(f) else f"{f:.3f}".rstrip("0").rstrip(".")


def write_musicxml(score: Score, path: str, map_path: Optional[str] = None) -> MusicXMLWriter:
    w = MusicXMLWriter(score)
    text = w.to_string()
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    if map_path:
        with open(map_path, "w", encoding="utf-8") as fh:
            d = {"divisions": w.div, "notes": w.map, "unplaced_harmony": w.unplaced_harmony}
            if w.skipped_parts:
                d["skipped_parts"] = w.skipped_parts
            json.dump(d, fh, ensure_ascii=False, indent=1)
    return w


def musicxml_string(score: Score) -> Tuple[str, MusicXMLWriter]:
    w = MusicXMLWriter(score)
    return w.to_string(), w
