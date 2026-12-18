"""形式プランの文法と PlanIR v0.2 へのコンパイル（第III部 §25–§28・§31、v0.5）。

パーサ（parser.py）が行を集めて渡し、楽譜を読み終えてから compile() で PlanIR（dict）を作る。
プランの照合（音符・注釈との突き合わせ）は lint/s5_form.py の責務で、ここでは文法と、
プランの中だけで決まる整合（敷き詰め・参照先・長さ）を S1・S2 の流儀で診断する。

- ヘッダ: `form:`（L0）、`motif:`（動機辞典）
- セクション内: `plan:`（L1）、`phrase:`・`idea:`（L2）、`motif スコープ:`（出現の宣言）
- `derive`（見出しの属性）は音符を作るのでパーサ本体（parser.py）が展開する。ここでは
  派生したセクションへ `phrase:`・`idea:`・`motif` を写す（書かれていなければ元から写す）。
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

from .ir import Pitch, Section, parse_pitch
from .motifsig import SigError, interval_to_gs, parse_signature
from .theory import Key, generic, semis

F = Fraction

PLAN_VERSION = "0.2"

FORM_TYPES = ("free", "period", "binary", "rounded_binary", "ternary", "minuet_trio", "rondo",
              "sonatina", "sonata", "variations", "concerto")  # v1.0（C1）: concerto
CLASSICAL_ROLES_PLAN = ("intro", "theme", "transition", "subordinate", "closing", "contrast", "trio",
                        "development", "retransition", "return", "coda", "variation", "free",
                        "ritornello", "cadenza")  # v1.0（C1）: 協奏曲の2つの役割
POP_ROLES = ("verse", "prechorus", "chorus", "bridge", "solo", "outro", "break")
ROLE_ABBR = {"intro": "INT", "theme": "P", "transition": "TR", "subordinate": "S", "closing": "C",
             "contrast": "B", "trio": "T", "development": "D", "retransition": "RT", "return": "R",
             "coda": "CO", "variation": "V", "free": "F", "ritornello": "RIT", "cadenza": "CAD"}
CAD_PLAN_TYPES = ("PAC", "IAC", "HC", "DC", "PC", "EC", "none", "I64", "trill")  # v1.0（C3）: I64・trill
PHRASE_TYPES = ("ant", "cons", "pres", "cont", "cadential", "trans", "seq", "free")
IDEA_TYPES = ("bi", "ci", "frag", "cad", "free")
RELATE_KINDS = ("restate", "vary", "contrast", "develop")
PLAN_KEYS = ("role", "key", "allow", "end", "len", "relate", "motifs", "cover",
             "fill", "kime", "drop", "texture", "arr",
             "figure", "topic",  # v0.9: figure=（図形の参照、V1）と topic=（トピック、M3）
             "forces", "lead", "dialog")  # v1.0（C1・C2）: 編成・主旋律のトラック・掛け合いの単位
FORCES = ("orch", "solo", "tutti", "solo_acc", "dialog")
ARRANGE_RE = re.compile(r"^arrange:([A-Za-z_][\w\-]*)(?:\[(\d+)-(\d+)>(\d+)-(\d+)\])?$")
LENGTH_RE = re.compile(r"^(\d+)-(\d+)(s|bars)?$")
FIGURE_ITEM_RE = re.compile(r"^(?:([A-Za-z_][\w\-]*):)?([a-z0-9_]+)(?:@(\d+)-(\d+))?$")
TOPIC_RE = re.compile(r"^[a-z0-9_]+$")
FORM_KEYS = ("home", "strict", "length", "arr")
PHRASE_KEYS = ("cad", "breath", "from", "op", "peak", "arch")
IDEA_KEYS = ("from", "op")
ARCHES = ("arch", "rise", "fall", "flat")
VOICE_ROLES = ("melody", "bass", "any")

POS_TXT = r"\d+\.(?:end|\d+)(?:\+\d+(?:/\d+)?)?"
POS_FULL = re.compile(rf"^{POS_TXT}$")
RANGE_RE = re.compile(r"^(\d+)(?:-(\d+))?$")
SECRANGE_RE = re.compile(r"^(?:([A-Za-z_][\w\-]*):)?(\d+)(?:-(\d+))?$")
RELATE_RE = re.compile(r"^(restate|vary|contrast|develop):([A-Za-z_][\w\-]*)(?:\[(\d+)-(\d+)>(\d+)-(\d+)\])?$")
CADV_RE = re.compile(r"^(PAC|IAC|HC|DC|PC|EC|none|I64|trill)(?::([A-Ga-g](?:#|b)?(?:m|min|minor|maj|major)?))?"
                     r"(?:@(\d+)(?:\+(\d+(?:/\d+)?))?)?$")
FROM_DEF_RE = re.compile(rf"^from\(\s*(?:([A-Za-z_][\w\-]*):)?({POS_TXT})-(?:([A-Za-z_][\w\-]*):)?({POS_TXT})"
                         r"\s+([A-Za-z_][\w\-]*)\s*\)$")
RHYTHM_RE = re.compile(r"^rhythm\(([^)]*)\)$")
NOTE_TOK = re.compile(r"^(r|[A-G](?:##|x|#|bb|b)?-?\d+):(\d+(?:/\d+)?|[whqe]\.?)([!,]*)$")
MOTIF_ID = re.compile(r"^[A-Za-z0-9_]+$")
DUR_NAMES = {"w": 16, "h": 8, "q": 4, "e": 2}


def fr(x) -> Optional[str]:
    if x is None:
        return None
    x = F(x)
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def key_name_of(text: str, parse_key) -> Optional[str]:
    """'C'・'Eb'・'a'・'f#'・'Am' を 'C major' / 'a minor' にする（parser.parse_key を使う）。"""
    pk = parse_key(text)
    if pk is None:
        return None
    (_, mode), (tonic, _) = pk
    return Key(tonic, mode).name()


def _steps(tok: str) -> Optional[Fraction]:
    if tok[0] in DUR_NAMES:
        v = F(DUR_NAMES[tok[0]])
        return v * F(3, 2) if tok.endswith(".") else v
    try:
        v = F(tok)
    except (ValueError, ZeroDivisionError):
        return None
    return v if v > 0 else None


@dataclass
class _SecPlan:
    sec: Section
    plan_line: Optional[Tuple[int, int, str]] = None
    plan: Dict[str, object] = field(default_factory=dict)
    phrases: List[dict] = field(default_factory=list)
    ideas: List[dict] = field(default_factory=list)
    occ: List[dict] = field(default_factory=list)
    has_phrase_line: bool = False
    has_idea_line: bool = False
    has_motif_line: bool = False
    extra_plan_lines: int = 0


class PlanBuilder:
    """パーサから行を受け取り、楽譜を読み終えた後で PlanIR を作る。"""

    def __init__(self, parser):
        self.P = parser
        self.d = parser.d
        self.any = False  # ファイル内にプランの要素が1つでもあるか（§31.3）
        self.form: Optional[dict] = None
        self.form_line: Optional[int] = None
        self.motif_lines: List[Tuple[int, str]] = []
        self.secs: Dict[str, _SecPlan] = {}

    # ------------------------------------------------------------ 行の受け取り
    def header_form(self, ln: int, val: str):
        self.any = True
        if self.form is not None:
            self.d.add("E1801", "form: 行は1つだけ書けます", line=ln, col=1)
            return
        self.form_line = ln
        toks = val.split()
        form = {"type": "free", "home": None, "strict": None, "length": None, "arr": "loose", "line": ln}
        if toks and "=" not in toks[0]:
            t = toks.pop(0)
            if t not in FORM_TYPES:
                self.d.add("E1803", f"形式の型 '{t}' は使えません（{', '.join(FORM_TYPES)}）", line=ln, col=1)
            else:
                form["type"] = t
        for tok in toks:
            k, sep, v = tok.partition("=")
            if not sep:
                self.d.add("E1801", f"form: の項目 '{tok}' は key=value の形で書いてください", line=ln, col=1)
                continue
            if k not in FORM_KEYS:
                self.d.add("E1802", f"form: のキー '{k}' は使えません（{', '.join(FORM_KEYS)}）", line=ln, col=1)
                continue
            if k == "home":
                kn = key_name_of(v, self.P.key_parser)
                if kn is None:
                    self.d.add("E1801", f"home={v} を調として解釈できません", line=ln, col=1)
                else:
                    form["home"] = kn
            elif k == "strict":
                if v not in ("yes", "no"):
                    self.d.add("E1801", "strict= は yes / no で書いてください", line=ln, col=1)
                else:
                    form["strict"] = (v == "yes")
            elif k == "length":
                # v1.0（C4）: 単位 s（秒）・bars（小節数）を書ける。両方をカンマで並べてもよい（50-70bars,90-150s）。
                # 単位の無い数字は後方互換で秒として読む（form の辞書には新しいキーを足さない。D-1011）
                items = v.split(",")
                ok_all = True
                got = {}
                for it in items:
                    m = LENGTH_RE.match(it)
                    if not m or int(m.group(1)) > int(m.group(2)) or (m.group(3) or "") in got:
                        ok_all = False
                        break
                    got[m.group(3) or ""] = [int(m.group(1)), int(m.group(2))]
                if not ok_all or ("" in got and len(got) > 1):
                    self.d.add("E1801", "length= は a-b（秒）、a-bs、a-bbars、または 50-70bars,90-150s の形で書いてください",
                               line=ln, col=1)
                else:
                    if "" in got:
                        form["length"] = got[""]
                    if "s" in got:
                        form["length"] = got["s"]
                    if "bars" in got:
                        form["length_bars"] = got["bars"]
                    if "s" in got or "bars" in got:
                        form["length_unit"] = ",".join(u for u in ("bars", "s") if u in got)
            elif k == "arr":
                if v not in ("strict", "loose"):
                    self.d.add("E1801", "arr= は strict / loose で書いてください", line=ln, col=1)
                else:
                    form["arr"] = v
        self.form = form

    def header_motif(self, ln: int, val: str):
        self.any = True
        self.motif_lines.append((ln, val))

    def _sp(self, sec: Section) -> _SecPlan:
        if sec.id not in self.secs:
            self.secs[sec.id] = _SecPlan(sec)
        return self.secs[sec.id]

    def section_line(self, sec: Section, ln: int, name: str, scope: Optional[str], body: str, col0: int):
        self.any = True
        sp = self._sp(sec)
        if name == "form":
            self.d.add("E1801", "form: はヘッダ（最初のセクションより前）に書いてください", line=ln, col=1,
                       section=sec.id)
            return
        if name == "motif":
            if scope is None:
                self.d.add("E1801", "動機の出現は `motif トラック: 位置 id 変形; …` の形で書いてください"
                                    "（スコープが必要。定義の motif: はヘッダに書きます）", line=ln, col=1,
                           section=sec.id)
                return
            sp.has_motif_line = True
            self._occ_line(sp, ln, scope, body, col0)
            return
        if scope is not None:
            self.d.add("E1801", f"{name}: にはスコープを付けられません", line=ln, col=1, section=sec.id)
            return
        if name == "plan":
            if sp.plan_line is not None:
                self.d.add("E1801", "plan: 行はセクションに1つだけ書けます", line=ln, col=1, section=sec.id)
                return
            sp.plan_line = (ln, col0, body)
            self._plan_line(sp, ln, body, col0)
        elif name == "phrase":
            sp.has_phrase_line = True
            self._phrase_line(sp, ln, body, col0, idea=False)
        elif name == "idea":
            sp.has_idea_line = True
            self._phrase_line(sp, ln, body, col0, idea=True)

    # ------------------------------------------------------------ plan:
    def _err(self, code, msg, ln, sec, col=1, hint=None):
        self.d.add(code, msg, line=ln, col=col, section=sec.id, hint=hint)

    def _plan_line(self, sp: _SecPlan, ln: int, body: str, col0: int):
        sec = sp.sec
        pl = sp.plan
        pl["line"] = ln
        drops = []
        for tok in body.split():
            k, sep, v = tok.partition("=")
            if not sep or not v:
                self._err("E1801", f"plan: の項目 '{tok}' は key=value の形で書いてください", ln, sec, col0)
                continue
            if k not in PLAN_KEYS:
                self._err("E1802", f"plan: のキー '{k}' は使えません", ln, sec, col0,
                          hint=f"使えるキー: {', '.join(PLAN_KEYS)}")
                continue
            if k == "drop":
                drops.append(v)
                continue
            if k in pl:
                self._err("E1801", f"plan: の {k}= が2回あります", ln, sec, col0)
                continue
            pl[k] = v
        out: Dict[str, object] = {}
        mode = self.P.mode
        role = pl.get("role", "free")
        allowed_roles = CLASSICAL_ROLES_PLAN + (POP_ROLES if mode != "classical" else ())
        if role not in allowed_roles:
            self._err("E1804", f"役割 '{role}' は使えません", ln, sec, col0,
                      hint=f"使える役割: {', '.join(allowed_roles)}")
            role = "free"
        out["role"] = role
        # 調
        kstart = kend = key_name_of("{}{}".format(*_key_txt(sec)), self.P.key_parser)
        out["key_explicit"] = False
        if "key" in pl:
            txt = str(pl["key"])
            parts = txt.split(">")
            names = [key_name_of(x, self.P.key_parser) for x in parts]
            if len(parts) > 2 or any(n is None for n in names):
                self._err("E1801", f"key={txt} を解釈できません（例 key=G、key=C>G）", ln, sec, col0)
            else:
                kstart, kend = names[0], names[-1]
                out["key_explicit"] = True
        out["key"] = {"start": kstart, "end": kend}
        allow = [kstart] if kstart == kend else [kstart, kend]
        if "allow" in pl:
            names = [key_name_of(x, self.P.key_parser) for x in str(pl["allow"]).split(",") if x]
            if not names or any(n is None for n in names):
                self._err("E1801", f"allow={pl['allow']} を調の一覧として解釈できません（例 allow=G,D,e）", ln, sec, col0)
            else:
                allow = names
        out["allowed_keys"] = allow
        # 終止
        out["end_cadence"] = None
        if "end" in pl:
            c = self._cad_value(str(pl["end"]), ln, sec, col0, allow_beat=False)
            if c is not None and c["type"] != "none":
                out["end_cadence"] = {"type": c["type"], "key": c["key"]}
            elif c is not None:
                out["end_cadence"] = {"type": "none", "key": None}
        # 長さ
        out["len"] = None
        if "len" in pl:
            if not str(pl["len"]).isdigit() or int(pl["len"]) < 1:
                self._err("E1801", "len= は小節数（1以上の整数）で書いてください", ln, sec, col0)
            else:
                out["len"] = int(pl["len"])
        # 関係
        rels = []
        arranges = []
        if "relate" in pl:
            for item in str(pl["relate"]).split(","):
                if item.startswith("arrange:"):
                    # v1.0（M2b）: 原曲（source:）との対応。照合は lint/s5_arrange.py
                    ma = ARRANGE_RE.match(item)
                    if not ma or (ma.group(2) and int(ma.group(3)) - int(ma.group(2)) != int(ma.group(5)) - int(ma.group(4))):
                        self._err("E1801", f"relate= の '{item}' を解釈できません（例 arrange:chopin_b56[9-24>1-16]。"
                                           f"両側の小節数を同じに）", ln, sec, col0)
                        continue
                    arranges.append({"source": ma.group(1),
                                     "bars": [[int(ma.group(2)), int(ma.group(3))], [int(ma.group(4)), int(ma.group(5))]]
                                     if ma.group(2) else None, "text": item})
                    continue
                m = RELATE_RE.match(item)
                if not m:
                    self._err("E1801", f"relate= の '{item}' を解釈できません（例 restate:A[1-6>1-6]、contrast:P）",
                              ln, sec, col0)
                    continue
                bars = None
                if m.group(3):
                    bars = [[int(m.group(3)), int(m.group(4))], [int(m.group(5)), int(m.group(6))]]
                rels.append({"kind": m.group(1), "target": m.group(2), "bars": bars, "line": ln})
        out["relations"] = rels
        if arranges:
            out["arrange"] = arranges
        out["motifs"] = [x for x in str(pl.get("motifs", "")).split(",") if x]
        out["cover"] = None
        if "cover" in pl:
            try:
                cv = float(str(pl["cover"]))
                if not 0 <= cv <= 1:
                    raise ValueError
                out["cover"] = cv
            except ValueError:
                self._err("E1801", "cover= は 0〜1 の数で書いてください", ln, sec, col0)
        # 編曲の計画（§30）
        arr = {"fill": None, "kime": [], "drop": [], "texture": None, "arr": None}
        if "fill" in pl:
            fv = str(pl["fill"])
            if mode == "classical":
                self._err("E1681", "古典派モードでは fill= を計画できません（drop= と texture= は使えます）", ln, sec, col0)
            elif fv in ("end", "half", "none"):
                arr["fill"] = fv
            elif re.fullmatch(r"\d+(?:,\d+)*", fv):
                bars_ = [int(x) for x in fv.split(",")]
                if any(not 1 <= b <= sec.n_bars for b in bars_):
                    self._err("E1801", f"fill={fv} の小節がセクションの外です", ln, sec, col0)
                else:
                    arr["fill"] = bars_
            elif "none" in fv.split(","):
                self._err("E1801", "fill=none と他の fill= の値は同時に書けません", ln, sec, col0)
            else:
                self._err("E1801", f"fill={fv} を解釈できません（end / half / none / 4,8）", ln, sec, col0)
        if "kime" in pl:
            if mode == "classical":
                self._err("E1681", "古典派モードでは kime= を計画できません", ln, sec, col0)
            else:
                for item in str(pl["kime"]).split(","):
                    if not POS_FULL.match(item):
                        self._err("E1801", f"kime= の位置 '{item}' を解釈できません（例 4.4+2）", ln, sec, col0)
                        continue
                    pos = self.P.parse_pos(item, sec, ln, col0)
                    if pos is not None:
                        arr["kime"].append({"pos": [pos[0], fr(pos[1])], "text": item})
        for dv in drops:
            tr_txt, at, rng = dv.partition("@")
            tracks = [x for x in tr_txt.split(",") if x]
            unknown = [x for x in tracks if x not in self.P.tracks]
            if not tracks or unknown:
                self._err("E1802", f"drop= のトラック {', '.join(unknown) or '(なし)'} は宣言されていません", ln, sec, col0)
                continue
            span = self._drop_range(rng if at else "", sec, ln, col0)
            if span is None:
                continue
            arr["drop"].append({"tracks": tracks, "start": [span[0][0], fr(span[0][1])],
                                "end": [span[1][0], fr(span[1][1])], "text": dv})
        if "texture" in pl:
            m = re.fullmatch(r"(\d+)(?:-(\d+))?", str(pl["texture"]))
            if not m or (m.group(2) and int(m.group(2)) < int(m.group(1))):
                self._err("E1801", "texture= は N か N-M で書いてください", ln, sec, col0)
            else:
                arr["texture"] = [int(m.group(1)), int(m.group(2) or m.group(1))]
        if "arr" in pl:
            if pl["arr"] not in ("strict", "loose"):
                self._err("E1801", "arr= は strict / loose で書いてください", ln, sec, col0)
            else:
                arr["arr"] = pl["arr"]
        out["arrangement"] = arr
        out["has_arrangement_plan"] = any(k in pl for k in ("fill", "kime", "texture")) or bool(drops)
        # v0.9: 図形とトピック。書いたときだけキーを足す（書かない楽譜の PlanIR と IR JSON を v0.8 と同じに保つ）
        if "figure" in pl:
            figs_ = []
            for item in str(pl["figure"]).split(","):
                m = FIGURE_ITEM_RE.match(item)
                if not m:
                    self._err("E1801", f"figure= の '{item}' を解釈できません（例 figure=lh:alberti_8th、"
                                       f"figure=lh:octave_ostinato_desc@1-4,lh:polonaise_bass_chords@5-8）", ln, sec, col0)
                    continue
                track = m.group(1)
                if track is not None and track not in self.P.tracks:
                    self._err("E1802", f"figure= のトラック {track} は宣言されていません", ln, sec, col0)
                    continue
                bars_ = None
                if m.group(3):
                    a, b = int(m.group(3)), int(m.group(4))
                    if not 1 <= a <= b <= sec.n_bars:
                        self._err("E1805", f"figure= の小節 {a}-{b} がセクションの外です", ln, sec, col0)
                        continue
                    bars_ = [a, b]
                figs_.append({"track": track, "figure": m.group(2), "bars": bars_, "text": item})
            out["figures"] = figs_
        # v1.0（C1・C2）: 編成と主旋律。書いたときだけキーを足す
        if "forces" in pl:
            if pl["forces"] not in FORCES:
                self._err("E1801", f"forces= は {' / '.join(FORCES)} で書いてください", ln, sec, col0)
            else:
                out["forces"] = pl["forces"]
        if "lead" in pl:
            leads = [x for x in str(pl["lead"]).split(",") if x]
            unknown = [x for x in leads if x not in self.P.tracks]
            if not leads or unknown:
                self._err("E1802", f"lead= のトラック {', '.join(unknown) or '(なし)'} は宣言されていません", ln, sec, col0)
            else:
                out["lead"] = leads
        if "dialog" in pl:
            md = re.fullmatch(r"(\d+)(?:\+(\d+))+", str(pl["dialog"]))
            if not md:
                self._err("E1801", "dialog= は 2+2 のように小節数を + で並べて書いてください", ln, sec, col0)
            else:
                out["dialog"] = [int(x) for x in str(pl["dialog"]).split("+")]
        if "topic" in pl:
            tv = str(pl["topic"])
            if not TOPIC_RE.match(tv):
                self._err("E1801", f"topic={tv} を解釈できません（例 topic=waltz）", ln, sec, col0)
            else:
                out["topic"] = tv
        sp.plan = out

    def _drop_range(self, txt: str, sec: Section, ln, col0):
        last = self.P.score.measure(sec.measure_ms[-1])
        whole = ((sec.measure_ms[0], F(0)), (last.m, last.len))
        if not txt:
            return whole
        m = re.fullmatch(r"(\d+)-(\d+)", txt)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            ma, mb = sec.m_of_bar(a), sec.m_of_bar(b)
            if ma is None or mb is None or b < a:
                self._err("E1801", f"drop= の範囲 {txt} がセクションの外です", ln, sec, col0)
                return None
            return (ma, F(0)), (mb, self.P.score.measure(mb).len)
        if ">" in txt:
            x, _, y = txt.partition(">")
            if POS_FULL.match(x) and POS_FULL.match(y):
                p0 = self.P.parse_pos(x, sec, ln, col0)
                p1 = self.P.parse_pos(y, sec, ln, col0, allow_end=True)
                if p0 is not None and p1 is not None and self.P.score.abs_w(p1) > self.P.score.abs_w(p0):
                    return p0, p1
        self._err("E1801", f"drop= の範囲 '{txt}' を解釈できません（a-b か M.B>M.B）", ln, sec, col0)
        return None

    def _cad_value(self, txt: str, ln, sec, col0, allow_beat=True):
        m = CADV_RE.match(txt)
        if not m or (m.group(3) and not allow_beat):
            self._err("E1801", f"終止の値 '{txt}' を解釈できません（例 PAC、HC:G、PAC@3）", ln, sec, col0)
            return None
        key = None
        if m.group(2):
            key = key_name_of(m.group(2), self.P.key_parser)
            if key is None:
                self._err("E1801", f"終止の調 '{m.group(2)}' を解釈できません", ln, sec, col0)
                return None
        beat = None
        if m.group(3):
            beat = m.group(3) + (f"+{m.group(4)}" if m.group(4) else "")
        return {"type": m.group(1), "key": key, "beat": beat}

    # ------------------------------------------------------------ phrase: / idea:
    def _phrase_line(self, sp: _SecPlan, ln: int, body: str, col0: int, idea: bool):
        sec = sp.sec
        kind = "idea" if idea else "phrase"
        types = IDEA_TYPES if idea else PHRASE_TYPES
        keys = IDEA_KEYS if idea else PHRASE_KEYS
        first_bar = 0 if sec.pickup is not None else 1
        for item in [x.strip() for x in body.split(";") if x.strip()]:
            toks = item.split()
            m = RANGE_RE.match(toks[0])
            if not m:
                self._err("E1801", f"{kind}: の項目 '{item}' は範囲（a-b か a）で始めてください", ln, sec, col0)
                continue
            a = int(m.group(1))
            b = int(m.group(2) or a)
            rest = toks[1:]
            typ = "free"
            if rest and "=" not in rest[0]:
                typ = rest.pop(0)
                if typ not in types:
                    self._err("E1801", f"{kind}: の型 '{typ}' は使えません（{', '.join(types)}）", ln, sec, col0)
                    typ = "free"
            if b < a or a < first_bar or b > sec.n_bars:
                self._err("E1805", f"{kind}: の範囲 {a}-{b} がセクション {sec.id}（{first_bar}–{sec.n_bars}小節）の外です",
                          ln, sec, col0)
                continue
            ent = {"bars": [a, b], "type": typ, "from": None, "op": None, "origin": "declared", "line": ln}
            if not idea:
                ent.update({"cad": None, "breath": None, "peak": None, "arch": None})
            kv = {}
            for tok in rest:
                k, sep, v = tok.partition("=")
                if not sep or not v:
                    self._err("E1801", f"{kind}: の '{tok}' は key=value の形で書いてください", ln, sec, col0)
                    continue
                if k not in keys:
                    code = "E1802"
                    msg = (f"idea: には {k}= を書けません（終止と呼吸はフレーズの単位で計画します）"
                           if idea and k in ("cad", "breath") else f"{kind}: のキー '{k}' は使えません")
                    self._err(code, msg, ln, sec, col0)
                    continue
                kv[k] = v
            if "cad" in kv:
                c = self._cad_value(kv["cad"], ln, sec, col0)
                if c is not None:
                    if c["beat"] is not None:
                        bm = re.fullmatch(r"(\d+)(?:\+(\d+(?:/\d+)?))?", c["beat"])
                        mm = sec.m_of_bar(b)
                        meas = self.P.score.measure(mm) if mm is not None else None
                        if meas is None or not 1 <= int(bm.group(1)) <= meas.ts[0]:
                            self._err("E1805", f"cad=@{c['beat']} の拍がセクションの外です", ln, sec, col0)
                            c = None
                    if c is not None:
                        ent["cad"] = None if c["type"] == "none" else c
            if not idea:
                br = kv.get("breath")
                if br is not None and br not in ("yes", "no", "elide"):
                    self._err("E1801", "breath= は yes / no / elide で書いてください", ln, sec, col0)
                    br = None
                ent["breath"] = br or ("yes" if ent["cad"] else "no")
                if "peak" in kv:
                    if not POS_FULL.match(kv["peak"]):
                        self._err("E1801", f"peak={kv['peak']} は位置 M.B[+S] で書いてください", ln, sec, col0)
                    else:
                        ent["peak"] = kv["peak"]
                if "arch" in kv:
                    if kv["arch"] not in ARCHES:
                        self._err("E1801", f"arch= は {' / '.join(ARCHES)} で書いてください", ln, sec, col0)
                    else:
                        ent["arch"] = kv["arch"]
            if "from" in kv:
                fm = SECRANGE_RE.match(kv["from"])
                if not fm:
                    self._err("E1801", f"from={kv['from']} は a-b か セクション:a-b で書いてください", ln, sec, col0)
                else:
                    ent["from"] = {"section": fm.group(1) or sec.id,
                                   "bars": [int(fm.group(2)), int(fm.group(3) or fm.group(2))]}
            if "op" in kv:
                try:
                    parse_signature(kv["op"])
                    ent["op"] = kv["op"]
                except SigError as exc:
                    self._err("E1831", f"op={kv['op']}: {exc}", ln, sec, col0)
            (sp.ideas if idea else sp.phrases).append(ent)

    # ------------------------------------------------------------ motif スコープ:
    def _occ_line(self, sp: _SecPlan, ln: int, scope: str, body: str, col0: int):
        sec = sp.sec
        if scope in self.P.tracks:
            sc = ["voice", scope]
        elif scope in self.P.parts:
            sc = ["part", scope]
        else:
            self._err("E1802", f"motif のスコープ '{scope}' はトラックでもパートでもありません", ln, sec, col0)
            return
        for item in [x.strip() for x in body.split(";") if x.strip()]:
            toks = item.split()
            if len(toks) not in (2, 3) or not POS_FULL.match(toks[0]):
                self._err("E1801", f"動機の出現 '{item}' は「位置 id [変形]」の形で書いてください（例 3.1 m1 tonal(+1)）",
                          ln, sec, col0)
                continue
            ops = toks[2] if len(toks) == 3 else ""
            if ops:
                try:
                    parse_signature(ops)
                except SigError as exc:
                    self._err("E1831", f"変形の記号 '{ops}': {exc}", ln, sec, col0)
                    continue
            pos = self.P.parse_pos(toks[0], sec, ln, col0)
            if pos is None:
                continue
            sp.occ.append({"motif": toks[1], "scope": sc, "pos": [pos[0], fr(pos[1])], "section": sec.id,
                           "ops": ops, "origin": "declared", "src": {"line": ln, "col": col0},
                           "text": toks[0]})

    # ------------------------------------------------------------ 動機辞典
    def _motif_defs(self, home: Optional[str]) -> List[dict]:
        out: List[dict] = []
        seen = set()
        for ln, val in self.motif_lines:
            ident, eq, body = val.partition("=")
            ident = ident.strip()
            if not eq or not MOTIF_ID.match(ident):
                self.d.add("E1801", "motif: は `motif: id = 音の列 [core=a-b] [key=K] [voice=V]` の形で書いてください",
                           line=ln, col=1)
                continue
            if ident in seen:
                self.d.add("E1821", f"動機の id '{ident}' が重複しています", line=ln, col=1)
                continue
            seen.add(ident)
            body = body.strip()
            opts: Dict[str, str] = {}
            # 末尾の key=value を外す（from(...) の中の空白は残す）
            toks = body.split()
            while toks and re.fullmatch(r"(core|key|voice)=\S+", toks[-1]):
                k, _, v = toks.pop().partition("=")
                opts[k] = v
            for t in toks:
                if re.fullmatch(r"[a-z]+=\S*", t):
                    self.d.add("E1802", f"motif: のキー '{t}' は使えません（core= / key= / voice=）", line=ln, col=1)
            toks = [t for t in toks if not re.fullmatch(r"[a-z]+=\S*", t)]
            main = " ".join(toks)
            md = {"id": ident, "kind": "melodic", "pitches": None, "g": [], "s": [], "ioi": [], "last_dur": None,
                  "core": None, "key": None, "voice": "any", "src": {"line": ln, "col": 1}, "from": None}
            notes = None  # [(pitch or None, onset, dur)]
            if main.startswith("from("):
                fm = FROM_DEF_RE.match(main)
                if not fm:
                    self.d.add("E1822", f"from() の範囲 '{main}' を解釈できません（例 from(A:1.1-2.1 rh)）", line=ln, col=1)
                    continue
                res = self._from_notes(fm, ln)
                if res is None:
                    continue
                notes, md["from"], fkey = res
                md["key"] = fkey
            elif RHYTHM_RE.match(main):
                vals = RHYTHM_RE.match(main).group(1).split()
                st = [_steps(x) for x in vals]
                if not st or any(x is None for x in st):
                    self.d.add("E1820", "rhythm(…) はステップ数の列で書いてください（例 rhythm(2 1 1 4)）", line=ln, col=1)
                    continue
                if len(st) < 3:
                    self.d.add("E1820", "リズム動機は onset が3つ以上必要です", line=ln, col=1)
                    continue
                md["kind"] = "rhythmic"
                t = F(0)
                notes = []
                for x in st:
                    notes.append((None, t, x / 4))
                    t += x / 4
            else:
                notes = []
                t = F(0)
                bad = False
                for tok in toks:
                    if any(c in tok for c in "[]{}~") or tok.startswith(("gr(", "ap(")):
                        self.d.add("E1820", f"動機の定義に和音・連符・タイ・装飾音は書けません（'{tok}'）", line=ln, col=1)
                        bad = True
                        break
                    tok = tok.split("@")[0]
                    nm = NOTE_TOK.match(tok)
                    stp = _steps(nm.group(2)) if nm else None
                    if not nm or stp is None:
                        self.d.add("E1820", f"動機の定義の '{tok}' を音符として解釈できません（例 G4:2、r:2）", line=ln, col=1)
                        bad = True
                        break
                    if nm.group(1) != "r":
                        p = parse_pitch(nm.group(1))
                        notes.append((p, t, stp / 4))
                    t += stp / 4
                if bad:
                    continue
            if notes is None:
                continue
            k = len(notes)
            if md["kind"] == "melodic" and not 3 <= k <= 16:
                self.d.add("E1820", f"動機 {ident} の音の数は {k} です（3〜16 にしてください）", line=ln, col=1)
                continue
            if md["kind"] == "melodic":
                ps = [n[0] for n in notes]
                md["pitches"] = [p.name for p in ps]
                md["g"] = [generic(ps[i], ps[i + 1]) for i in range(k - 1)]
                md["s"] = [semis(ps[i], ps[i + 1]) for i in range(k - 1)]
            md["ioi"] = [fr(notes[i + 1][1] - notes[i][1]) for i in range(k - 1)]
            md["last_dur"] = fr(notes[-1][2])
            if "core" in opts:
                cm = re.fullmatch(r"(\d+)-(\d+)", opts["core"])
                if not cm or not 1 <= int(cm.group(1)) <= int(cm.group(2)) <= k:
                    self.d.add("E1801", f"core={opts['core']} は 1〜{k} の範囲 a-b で書いてください", line=ln, col=1)
                else:
                    md["core"] = [int(cm.group(1)), int(cm.group(2))]
            if "key" in opts:
                kn = key_name_of(opts["key"], self.P.key_parser)
                if kn is None:
                    self.d.add("E1801", f"key={opts['key']} を調として解釈できません", line=ln, col=1)
                else:
                    md["key"] = kn
            if md["key"] is None:
                md["key"] = home
            if "voice" in opts:
                if opts["voice"] not in VOICE_ROLES:
                    self.d.add("E1801", "voice= は melody / bass / any で書いてください", line=ln, col=1)
                else:
                    md["voice"] = opts["voice"]
            out.append(md)
        return out

    def _from_notes(self, fm, ln):
        P = self.P
        s1 = P.score.section(fm.group(1)) if fm.group(1) else (P.score.sections[0] if P.score.sections else None)
        s2 = P.score.section(fm.group(3)) if fm.group(3) else s1
        track = fm.group(5)
        if s1 is None or s2 is None or track not in P.tracks:
            self.d.add("E1822", f"from() のセクションかトラックが見つかりません（'{fm.group(0)}'）", line=ln, col=1)
            return None
        n0 = len(self.d.items)
        p0 = P.parse_pos(fm.group(2), s1, ln, 1)
        p1 = P.parse_pos(fm.group(4), s2, ln, 1, allow_end=True)
        if p0 is None or p1 is None or P.score.abs_w(p1) <= P.score.abs_w(p0):
            del self.d.items[n0:]
            self.d.add("E1822", f"from() の範囲 '{fm.group(0)}' が不正です", line=ln, col=1)
            return None
        t0, t1 = P.score.abs_w(p0), P.score.abs_w(p1)
        v = P.voices[track]
        notes = []
        for e in v.events:
            if e.kind != "note":
                continue
            t = P.score.abs_w((e.m, e.off))
            if not t0 <= t < t1:
                continue
            p = (min if v.role == "bass" else max)((h.pitch for h in e.heads), key=lambda x: x.midi)
            if notes and all(h.tie_stop for h in e.heads) and notes[-1][1] + notes[-1][2] == t \
                    and notes[-1][0].midi == p.midi:
                notes[-1] = (notes[-1][0], notes[-1][1], notes[-1][2] + e.dur)
                continue
            notes.append((p, t, e.dur))
        if len(notes) <= 2:
            self.d.add("E1820", f"from() の範囲の音が {len(notes)} つしかありません（3つ以上必要）", line=ln, col=1)
            return None
        key = None
        from .ir import HarmonyAnn
        hs = [a for a in P.score.annotations if isinstance(a, HarmonyAnn) and P.score.abs_w(a.pos) <= t0]
        if hs:
            h = max(hs, key=lambda a: P.score.abs_w(a.pos))
            key = Key(h.key[0], h.key[1]).name()
        else:
            key = Key(*s1.key_name).name()
        src = {"section": s1.id, "start": [p0[0], fr(p0[1])], "end": [p1[0], fr(p1[1])], "track": track}
        return notes, src, key

    # ------------------------------------------------------------ コンパイル
    def compile(self) -> Optional[dict]:
        if not self.any:
            return None
        P = self.P
        sc = P.score
        secs = sc.sections
        form = dict(self.form) if self.form else {"type": "free", "home": None, "strict": None,
                                                    "length": None, "arr": "loose", "line": None}
        first = secs[0] if secs else None
        first_key = key_name_of("{}{}".format(*_key_txt(first)), P.key_parser) if first else None
        if form["home"] is None:
            sp0 = self.secs.get(first.id) if first else None
            form["home"] = (sp0.plan.get("key", {}).get("start") if sp0 and sp0.plan else None) or first_key
        if form["strict"] is None:
            form["strict"] = (P.mode == "classical")
        form.pop("line", None)
        motifs = self._motif_defs(form["home"])
        motif_ids = {m["id"] for m in motifs}
        out_secs = []
        occs = []
        for idx, sec in enumerate(secs):
            sp = self.secs.get(sec.id) or _SecPlan(sec)
            base = sp.plan if sp.plan else None
            kname = key_name_of("{}{}".format(*_key_txt(sec)), P.key_parser)
            ent = {"id": sec.id, "has_plan": base is not None,
                   "role": "free", "key": {"start": kname, "end": kname}, "key_explicit": False,
                   "allowed_keys": [], "end_cadence": None, "len": None, "relations": [], "motifs": [],
                   "cover": None,
                   "arrangement": {"fill": None, "kime": [], "drop": [], "texture": None, "arr": None},
                   "has_arrangement_plan": False, "derived": sec.derived, "phrases": [], "ideas": []}
            if base:
                ent.update({k: v for k, v in base.items() if k != "line"})
            # 派生したセクション: phrase・idea・motif は書かなければ元から写す（§26.3）
            phrases, ideas, occ = sp.phrases, sp.ideas, sp.occ
            if sec.derived and sec.derived.get("ok"):
                src = self.secs.get(sec.derived["from"])
                if src is not None:
                    if not sp.has_phrase_line:
                        phrases = [dict(p, origin="derived") for p in src.phrases]
                    if not sp.has_idea_line:
                        ideas = [dict(p, origin="derived") for p in src.ideas]
                    if not sp.has_motif_line:
                        occ = self._copy_occ(src, sec)
            ent["phrases"] = phrases
            ent["ideas"] = ideas
            occs.extend(occ)
            self._check_section(sec, ent, sp, motif_ids)
            out_secs.append(ent)
        self._check_refs(out_secs)
        for o in occs:
            if o["motif"] not in motif_ids:
                self.d.add("E1831", f"動機 '{o['motif']}' は motif: 行で定義されていません", line=o["src"]["line"],
                           col=o["src"]["col"], section=o["section"])
                continue
            self._check_onset(o)
        final = None
        if form["type"] != "free":
            final = {"type": "PAC", "key": form["home"]}
        plan = {"plan_version": PLAN_VERSION, "source": "file", "form": form, "sections": out_secs,
                "motifs": motifs, "occurrences": [o for o in occs if o["motif"] in motif_ids],
                "final_cadence": final}
        return plan

    def _copy_occ(self, src: _SecPlan, sec: Section) -> List[dict]:
        out = []
        patch = set(sec.derived.get("patch_bars", []))
        ssec = src.sec
        for o in src.occ:
            m, off = o["pos"]
            try:
                k = ssec.measure_ms.index(m)
            except ValueError:
                continue
            bar = self.P.score.measure(m).bar
            if bar in patch or k >= len(sec.measure_ms):
                continue
            out.append(dict(o, pos=[sec.measure_ms[k], off], section=sec.id, origin="derived",
                            src_section=ssec.id))
        return out

    def _check_section(self, sec: Section, ent: dict, sp: _SecPlan, motif_ids):
        ln = sp.plan.get("line") if sp.plan else (sec.src.line if sec.src else None)
        # 敷き詰め（E1806）
        phr = ent["phrases"]
        if phr and any(p.get("origin") == "declared" for p in phr):
            first_bar = phr[0]["bars"][0]
            ok = first_bar in ((0, 1) if sec.pickup is not None else (1,))
            prev = None
            for p in phr:
                a, b = p["bars"]
                if prev is not None:
                    want = prev["bars"][1] if prev.get("breath") == "elide" else prev["bars"][1] + 1
                    if a != want:
                        ok = False
                prev = p
            if prev is not None and prev["bars"][1] != sec.n_bars:
                ok = False
            if not ok:
                spans = ", ".join(f"{p['bars'][0]}-{p['bars'][1]}" for p in phr)
                self.d.add("E1806", f"phrase: の範囲（{spans}）がセクション {sec.id} の 1–{sec.n_bars} 小節を"
                                    f"隙間なく重ならずに覆っていません", line=phr[0].get("line"), col=1, section=sec.id,
                           hint="範囲を先頭から最後まで続けて書いてください（重ねてよいのは breath=elide の最後の小節だけ）")
        # idea: はどれかのフレーズに収まる（E1807）
        if phr:
            for it in ent["ideas"]:
                a, b = it["bars"]
                if not any(p["bars"][0] <= a and b <= p["bars"][1] for p in phr):
                    self.d.add("E1807", f"idea: の {a}-{b} がどのフレーズにも収まっていません", line=it.get("line"),
                               col=1, section=sec.id)
        # end= と最後のフレーズの cad=（E1808）
        ec = ent.get("end_cadence")
        if ec and phr and phr[-1].get("cad"):
            lc = phr[-1]["cad"]
            if ec["type"] != lc["type"] or (ec.get("key") and lc.get("key") and ec["key"] != lc["key"]):
                self.d.add("E1808", f"plan: end={ec['type']} と、最後のフレーズの cad={lc['type']} が食い違っています",
                           line=ln, col=1, section=sec.id)
        for mid in ent.get("motifs", []):
            if mid not in motif_ids:
                self.d.add("E1831", f"plan: motifs= の動機 '{mid}' は定義されていません", line=ln, col=1, section=sec.id)

    def _check_refs(self, secs: List[dict]):
        sc = self.P.score
        for ent in secs:
            sec = sc.section(ent["id"])
            for r in ent["relations"]:
                tgt = sc.section(r["target"])
                ln = r.get("line")
                if tgt is None or tgt.id == sec.id:
                    self.d.add("E1809", f"relate= の参照先 '{r['target']}' が" + ("自分自身です" if tgt else "ありません"),
                               line=ln, col=1, section=sec.id)
                    r["invalid"] = True
                    continue
                if r["bars"]:
                    (a, b), (c, d) = r["bars"]
                    if b - a != d - c:
                        self.d.add("E1809", f"relate= の対応 [{a}-{b}>{c}-{d}] の長さが違います", line=ln, col=1,
                                   section=sec.id)
                        r["invalid"] = True
                    elif not (1 <= a <= b <= sec.n_bars and 1 <= c <= d <= tgt.n_bars):
                        self.d.add("E1809", f"relate= の対応 [{a}-{b}>{c}-{d}] がセクションの外です", line=ln, col=1,
                                   section=sec.id)
                        r["invalid"] = True
                else:
                    n = min(sec.n_bars, tgt.n_bars)
                    r["bars"] = [[1, n], [1, n]]
                    r["default_bars"] = True
            for item in ent["phrases"] + ent["ideas"]:
                fm = item.get("from")
                if not fm or item.get("origin") != "declared":
                    continue
                tgt = sc.section(fm["section"])
                a, b = fm["bars"]
                if tgt is None or not (0 <= a <= b <= tgt.n_bars):
                    self.d.add("E1809", f"from={fm['section']}:{a}-{b} の参照先がありません", line=item.get("line"),
                               col=1, section=sec.id)
                    item["from"] = None

    def _check_onset(self, o: dict):
        P = self.P
        kind, sid = o["scope"]
        if kind == "voice":
            vids = [sid]
        else:
            p = P.score.part(sid)
            vids = [v.id for v in p.voices] if p else []
        pos = (o["pos"][0], F(o["pos"][1]))
        if not any(pos in P.onsets.get(v, set()) for v in vids):
            if o["origin"] == "declared":
                self.d.add("E1830", f"位置 {o['text']} に {sid} の音の onset がありません（動機 {o['motif']} の出現）",
                           line=o["src"]["line"], col=o["src"]["col"], section=o["section"],
                           hint="出現の位置は、その声部の音の頭に合わせてください")
            o["no_onset"] = True


def _key_txt(sec: Optional[Section]):
    if sec is None:
        return ("C", "")
    tonic, mode = sec.key_name
    return (tonic if mode == "major" else tonic[0].lower() + tonic[1:], "")


def derived_patch_ratio(sec: Section) -> float:
    if not sec.derived:
        return 0.0
    return len(sec.derived.get("patch_bars", [])) / max(1, sec.n_bars)
