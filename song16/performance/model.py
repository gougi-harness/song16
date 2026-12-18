"""PerfIR（演奏層 §3）。演奏コンパイラの結果を、検査できる形で持つ。

時間の単位: u は反復を展開した楽譜の位置（ql、Fraction）、秒は float。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

F = Fraction


def _r(x, nd=6):
    return None if x is None else round(float(x), nd)


def _fr(x) -> Optional[str]:
    if x is None:
        return None
    x = F(x)
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


@dataclass
class TempoSeg:
    """楽譜のテンポ（N0・N1）の区間。kind は const か ramp（q はランプの曲率。§6.1）。"""
    u0: Fraction
    u1: Fraction
    kind: str
    bpm0: float
    bpm1: float
    q: float = 1.0
    src: str = ""

    def bpm_at(self, u) -> float:
        if self.kind == "const" or self.u1 == self.u0:
            return self.bpm0
        x = float((F(u) - self.u0) / (self.u1 - self.u0))
        rho = self.bpm1 / self.bpm0
        return self.bpm0 * (1.0 + (rho ** self.q - 1.0) * x) ** (1.0 / self.q)


@dataclass
class Hold:
    """テンポの外に挿入する時間（フェルマータ・caesura・breath・間）。"""
    u: Fraction
    sec: float
    kind: str  # fermata|caesura|breath|gap|seam|barline


@dataclass
class RuleSpan:
    """規則によるテンポ（S、§6.2）の効いた区間（内訳の確認用）。"""
    kind: str
    u0: Fraction
    u1: Fraction
    param: Dict[str, object] = field(default_factory=dict)


class TempoCurve:
    """u → 秒。セル（1/grid ql）ごとに一定のテンポで積分し、Hold を足す。"""

    def __init__(self, total_u: Fraction, h: Fraction, bpm_cells: List[float], score_cells: List[float],
                 rule_cells: List[float], protected: List[bool], segments: List[TempoSeg], holds: List[Hold],
                 rule_spans: List[RuleSpan]):
        self.total_u = total_u
        self.h = h
        self.bpm = bpm_cells
        self.score_bpm = score_cells
        self.ratio = rule_cells
        self.protected = protected
        self.segments = segments
        self.holds = sorted(holds, key=lambda x: (x.u, 0 if x.kind == "fermata" else 1))
        self.rule_spans = rule_spans
        cum = [0.0]
        hf = float(h)
        for b in bpm_cells:
            cum.append(cum[-1] + 60.0 * hf / b)
        self.cum = cum

    # ---------------------------------------------------------------- 時刻
    def _cell(self, u) -> int:
        k = int(F(u) / self.h)
        return max(0, min(len(self.bpm) - 1, k))

    def integral(self, u) -> float:
        u = F(u)
        if u <= 0:
            return 0.0
        k = int(u / self.h)
        if k >= len(self.bpm):
            extra = float(u - self.h * len(self.bpm))
            return self.cum[-1] + 60.0 * extra / (self.bpm[-1] if self.bpm else 120.0)
        frac = float(u - self.h * k)
        return self.cum[k] + 60.0 * frac / self.bpm[k]

    def sec(self, u) -> float:
        u = F(u)
        return self.integral(u) + sum(x.sec for x in self.holds if x.u <= u)

    def sec_before(self, u) -> float:
        """u の直前（u に置いた Hold を含めない）。"""
        u = F(u)
        return self.integral(u) + sum(x.sec for x in self.holds if x.u < u)

    def sec_off(self, u) -> float:
        """音の終わり。u ちょうどのフェルマータは含め（伸ばす）、caesura・間は含めない（その前で切る）。"""
        u = F(u)
        return self.integral(u) + sum(x.sec for x in self.holds if x.u < u or (x.u == u and x.kind == "fermata"))

    def bpm_at(self, u) -> float:
        return self.bpm[self._cell(u)] if self.bpm else 120.0

    def ratio_at(self, u) -> float:
        return self.ratio[self._cell(u)] if self.ratio else 1.0

    @property
    def duration_sec(self) -> float:
        return self.sec(self.total_u)

    def to_json(self, sample=F(1, 2)) -> dict:
        samples = []
        u = F(0)
        while u < self.total_u:
            k = self._cell(u)
            samples.append({"u": _fr(u), "sec": _r(self.sec(u)), "bpm_score": _r(self.score_bpm[k], 3),
                            "ratio_rules": _r(self.ratio[k], 4), "bpm": _r(self.bpm[k], 3)})
            u += sample
        return {"grid": _fr(self.h), "total_u": _fr(self.total_u), "duration_sec": _r(self.duration_sec),
                "segments": [{"u0": _fr(s.u0), "u1": _fr(s.u1), "kind": s.kind, "bpm0": _r(s.bpm0, 3),
                              "bpm1": _r(s.bpm1, 3), "q": s.q, "src": s.src} for s in self.segments],
                "holds": [{"u": _fr(x.u), "sec": _r(x.sec), "kind": x.kind} for x in self.holds],
                "rule_spans": [{"kind": r.kind, "u0": _fr(r.u0), "u1": _fr(r.u1),
                                "param": {k: (_r(v, 4) if isinstance(v, float) else v) for k, v in r.param.items()}}
                               for r in self.rule_spans],
                "samples": samples}


@dataclass
class PerfNote:
    id: str
    part: str
    voice: str
    channel: int
    pitch: int
    on: float
    off: float
    velocity: int
    breakdown: Dict[str, object] = field(default_factory=dict)
    track: int = 0
    u: Optional[Fraction] = None
    kind: str = "note"  # note|grace|ornament

    def to_json(self) -> dict:
        b = {k: (_r(v, 3) if isinstance(v, float) else v) for k, v in self.breakdown.items()}
        return {"id": self.id, "part": self.part, "voice": self.voice, "channel": self.channel, "pitch": self.pitch,
                "u": _fr(self.u), "on": _r(self.on), "off": _r(self.off), "velocity": self.velocity,
                "kind": self.kind, "breakdown": b}


@dataclass
class PedalEvent:
    part: str
    channel: int
    t: float
    value: int  # CC64（0・64・127）
    reason: str  # harmony_change|manual|rest|blur_guard|legato_assist|seam|end
    track: int = 0

    def to_json(self) -> dict:
        return {"part": self.part, "channel": self.channel, "t": _r(self.t), "value": self.value, "reason": self.reason}


@dataclass
class PerfIR:
    profile: str
    profile_chain: List[str]
    tempo: TempoCurve
    notes: List[PerfNote]
    pedal: List[PedalEvent]
    findings: list
    options: dict = field(default_factory=dict)
    stats: Dict[str, object] = field(default_factory=dict)
    neutral: bool = False
    tracks: list = field(default_factory=list)
    title: Optional[str] = None

    def to_json(self) -> dict:
        return {"perf_version": "0.1", "profile": self.profile, "profile_chain": list(self.profile_chain),
                "neutral": self.neutral, "options": self.options, "tempo": self.tempo.to_json(),
                "notes": [n.to_json() for n in sorted(self.notes, key=lambda n: (n.on, n.track, n.pitch, n.id))],
                "pedal": [p.to_json() for p in self.pedal],
                "findings": [d.to_dict() for d in self.findings], "stats": self.stats}
