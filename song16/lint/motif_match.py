"""動機の照合（第III部 §28.2–§28.3・§28.6、v0.5）。

- 判定はすべて綴り（度数差・半音数）と有理数の時間で行い、近似は使わない。
  許容は tonal・inv・retro 系の半音差 ±1 と、プロファイルの rhythm_tol（既定 0）だけ（§28.3.2）。
- 変形の記号の構文は song16.motifsig（parse_signature）。ここでは照合だけを行う。
- 候補の列（§28.2）は S5 が views4 の voice_lines・real_voices から作って渡す。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from ..ir import Pitch, parse_pitch
from ..motifsig import AUG_C, DIM_C, PITCH_OPS, Signature
from ..theory import Key, generic, is_step, parse_key_name, semis

F = Fraction

TIME_CHOICES: List[Tuple[Optional[str], Fraction]] = [(None, F(1))] + [("aug", c) for c in AUG_C] + \
    [("dim", c) for c in DIM_C]
PITCH_RANK = {op: k for k, op in enumerate(PITCH_OPS)}
TIME_RANK = {None: 0, "aug": 1, "dim": 2}
LENGTH_RANK = {None: 0, "frag": 1, "orn": 2, "simp": 3}


# ------------------------------------------------------------------ 動機の定義
@dataclass
class MotifDef:
    id: str
    kind: str  # melodic|rhythmic
    pitches: Optional[List[Pitch]]
    g: List[int]
    s: List[int]
    ioi: List[Fraction]
    last_dur: Fraction
    core: Optional[Tuple[int, int]]
    key: Optional[Key]
    voice: str = "any"
    src_from: Optional[dict] = None
    auto: bool = False

    @property
    def k(self) -> int:
        return len(self.ioi) + 1

    def sub(self, a: int, b: int) -> "MotifDef":
        """a〜b 番目（1始まり）の音を新しい動機にする（frag）。"""
        return MotifDef(f"{self.id}[{a}-{b}]", self.kind,
                        self.pitches[a - 1:b] if self.pitches else None,
                        self.g[a - 1:b - 1], self.s[a - 1:b - 1], self.ioi[a - 1:b - 1],
                        self.last_dur, None, self.key, self.voice, self.src_from)


def motif_from_plan(d: dict) -> MotifDef:
    ps = [parse_pitch(x) for x in d["pitches"]] if d.get("pitches") else None
    return MotifDef(d["id"], d.get("kind", "melodic"), ps, list(d.get("g", [])), list(d.get("s", [])),
                    [F(x) for x in d.get("ioi", [])], F(d.get("last_dur") or 0),
                    tuple(d["core"]) if d.get("core") else None,
                    parse_key_name(d["key"]) if d.get("key") else None, d.get("voice", "any"), d.get("from"))


def motif_from_notes(mid: str, notes: Sequence, key: Optional[Key] = None, voice: str = "any") -> MotifDef:
    """楽譜の音の列（views4.Note）をその場の動機にする（§28.5 の from=、§28.6 の auto1）。"""
    ps = [n.pitch for n in notes]
    k = len(ps)
    return MotifDef(mid, "melodic", ps, [generic(ps[i], ps[i + 1]) for i in range(k - 1)],
                    [semis(ps[i], ps[i + 1]) for i in range(k - 1)],
                    [notes[i + 1].start - notes[i].start for i in range(k - 1)],
                    notes[-1].end - notes[-1].start, None, key, voice)


def frag_ok(M: MotifDef, a: int, b: int) -> bool:
    """断片化の同一性の条件（§28.3 の frag）。"""
    k = M.k
    if not 1 <= a <= b <= k or (a, b) == (1, k):
        return False
    if M.core:
        return a <= M.core[0] and M.core[1] <= b
    n = b - a + 1
    return (a == 1 or b == k) and n >= max(3, math.ceil(k / 2))


def frag_candidates(M: MotifDef) -> List[Tuple[int, int]]:
    k = M.k
    out = []
    for n in range(k - 1, 2, -1):
        for a in (1, k - n + 1):
            b = a + n - 1
            if frag_ok(M, a, b) and (a, b) not in out:
                out.append((a, b))
    if M.core:
        for a in range(1, M.core[0] + 1):
            for b in range(M.core[1], k + 1):
                if frag_ok(M, a, b) and (a, b) not in out and b - a + 1 >= 3:
                    out.append((a, b))
    return out


def default_frag(M: MotifDef) -> Tuple[int, int]:
    return (1, max(3, math.ceil(M.k / 2)))


# ------------------------------------------------------------------ 照合の結果
@dataclass
class MatchResult:
    motif: str
    voice: str
    start: Fraction
    end: Fraction
    notes: List[str]
    mapping: List[Optional[int]]
    added: List[int]
    removed: List[int]
    signature: Signature
    shift: Optional[int]
    metric_shift: bool
    origin: str = "declared"  # declared|inferred|derived
    units: Optional[List["MatchResult"]] = None
    bars: List[int] = field(default_factory=list)  # 被覆率に数える小節（通し番号 m）
    note_objs: list = field(default_factory=list)

    def to_dict(self) -> dict:
        d = {"motif": self.motif, "voice": self.voice, "start": _fr(self.start), "end": _fr(self.end),
             "signature": self.signature.text(), "origin": self.origin, "notes": list(self.notes),
             "shift": self.shift, "metric_shift": self.metric_shift, "bars": list(self.bars)}
        if self.added:
            d["added"] = list(self.added)
        if self.removed:
            d["removed"] = list(self.removed)
        if self.units:
            d["units"] = len(self.units)
        return d


def _fr(x):
    x = F(x)
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


@dataclass
class MatchCtx:
    """照合に要る楽譜側の情報。S5 が用意する。"""
    scale_ok: Callable[[object], bool]                 # 音が局所調の音階音か（§28.3.1）
    rhythm_tol: int = 0
    is_beat_head: Optional[Callable[[Fraction], bool]] = None
    bar_of: Optional[Callable[[Fraction], int]] = None
    chord_role: Optional[Callable[[object], Optional[str]]] = None   # 和声記号の役割（R・3・5・7）か None
    nct_label: Optional[Callable[[object], Optional[str]]] = None    # 非和声音のラベル（CT・S・APP…）
    weight: Optional[Callable[[Fraction], int]] = None
    harmony_ok: bool = True  # E2119 などで和声に頼る判定を止めるとき False
    reference: Optional[Callable[[str], Optional[list]]] = None      # reharm の比べる相手の音の列


# ------------------------------------------------------------------ 音高・時間の条件
def _sign(x: int) -> int:
    return (x > 0) - (x < 0)


def _pair_ok(op: str, i: int, n: int, Mg, Ms, xg: int, xs: int) -> bool:
    """i 番目の音程（X 側の xg・xs）が、M に対して op の条件を満たすか。n は音程の数。"""
    if op in ("rep", "real"):
        return xs == Ms[i]
    if op == "tonal":
        return xg == Mg[i] and abs(xs - Ms[i]) <= 1
    if op == "inv":
        return xg == -Mg[i] and abs(xs + Ms[i]) <= 1
    if op == "inv_real":
        return xs == -Ms[i]
    if op == "retro":
        j = n - 1 - i
        return xg == -Mg[j] and abs(xs + Ms[j]) <= 1
    if op == "retroinv":
        j = n - 1 - i
        return xg == Mg[j] and abs(xs - Ms[j]) <= 1
    if op == "rhy":
        return _sign(xg) == _sign(Mg[i])
    return False


def _start_ok(op: str, sig: Signature, p0: Optional[Pitch], q0: Pitch) -> bool:
    if p0 is None:
        return True
    if op == "rep":
        return q0.midi == p0.midi
    if op == "real":
        if sig.pitch == "real" and sig.pitch_arg is not None and q0.midi - p0.midi != sig.pitch_arg:
            return False
        if sig.pitch == "real" and sig.pitch_arg_g is not None and generic(p0, q0) != sig.pitch_arg_g:
            return False
        return True
    if op == "tonal":
        if sig.pitch == "tonal" and sig.pitch_arg is not None and generic(p0, q0) != sig.pitch_arg:
            return False
        return True
    return True


def _needs_scale(op: str) -> bool:
    return op in ("tonal", "inv")


def _rev(op: str) -> bool:
    return op in ("retro", "retroinv")


def _time_ok_seq(Mioi: List[Fraction], Xioi: List[Fraction], c: Fraction, rev: bool, tol: int) -> bool:
    n = len(Mioi)
    bad = 0
    for i in range(n):
        want = c * Mioi[n - 1 - i if rev else i]
        if Xioi[i] != want:
            bad += 1
            if bad > tol:
                return False
    return True


def _iv(X) -> Tuple[List[int], List[int], List[Fraction]]:
    g = [generic(X[i].pitch, X[i + 1].pitch) for i in range(len(X) - 1)]
    s = [semis(X[i].pitch, X[i + 1].pitch) for i in range(len(X) - 1)]
    r = [X[i + 1].start - X[i].start for i in range(len(X) - 1)]
    return g, s, r


def _pitch_ops(sig: Signature, M: MotifDef) -> List[str]:
    if M.kind == "rhythmic":
        return ["rhy"]
    if sig.pitch is None:
        return ["rep", "real", "tonal"]
    return [sig.pitch]


def _time_choices(sig: Signature) -> List[Tuple[Optional[str], Fraction]]:
    if sig.time is None:
        return [(None, F(1))]
    return [(sig.time, sig.time_c)]


def _result(M, X, op, tname, tc, sig, mapping, added, removed, ctx, origin, length=None, frag=None):
    q0 = X[0].pitch
    p0 = M.pitches[0] if M.pitches else None
    shift = None
    if p0 is not None and q0 is not None:
        if op in ("tonal", "inv", "retro", "retroinv"):
            shift = generic(p0, q0)
        elif op in ("real", "rep", "inv_real"):
            shift = q0.midi - p0.midi
    found = Signature(pitch=op if M.kind == "melodic" else "rhy",
                      pitch_arg=(sig.pitch_arg if sig.pitch == op else None),
                      pitch_arg_g=(sig.pitch_arg_g if sig.pitch == op else None),
                      time=tname, time_arg=(tc if tname and tc != (F(2) if tname == "aug" else F(1, 2)) else None),
                      length=length, length_arg=(frag if length == "frag" and frag else None),
                      frag_with=(frag if length in ("orn", "simp") and frag else None),
                      harm=sig.harm, seq=None)
    ms = False
    if ctx.is_beat_head is not None:
        ms = not ctx.is_beat_head(X[0].start)
    bars = sorted({ctx.bar_of(n.start) for n in X}) if ctx.bar_of else []
    return MatchResult(M.id, X[0].voice, X[0].start, X[-1].end, [n.event_id for n in X], mapping, added, removed,
                       found, shift, ms, origin, bars=bars, note_objs=list(X))


# ------------------------------------------------------------------ match
def match(M: MotifDef, X: Sequence, sig: Signature, ctx: MatchCtx, origin: str = "declared") -> Optional[MatchResult]:
    """X が M の sig による出現なら MatchResult を、そうでなければ None を返す（§28.3.2 の契約）。

    sig の seq は無視する（反復進行は match_seq で扱う）。length が frag のときは M を切り出してから照合する。
    """
    sig = sig.inner()
    Mx, frag = M, None
    if sig.length == "frag" or sig.frag_with is not None:
        a, b = (sig.length_arg if sig.length == "frag" else sig.frag_with) or (0, 0)
        if not a:
            a, b = default_frag(M)
        if not frag_ok(M, a, b):
            return None
        Mx, frag = M.sub(a, b), (a, b)
    length = sig.length if sig.length in ("orn", "simp") else ("frag" if frag else None)
    if length == "orn":
        r = _match_orn(Mx, X, sig, ctx, origin)
    elif length == "simp":
        r = _match_simp(Mx, X, sig, ctx, origin)
    else:
        if len(X) != Mx.k:
            return None
        r = _match_plain(Mx, X, sig, ctx, origin)
    if r is None:
        return None
    r.motif = M.id
    if frag:
        r.signature = replace(r.signature, length=("frag" if length == "frag" else r.signature.length),
                              length_arg=(frag if length == "frag" else None),
                              frag_with=(frag if length in ("orn", "simp") else None))
    if sig.harm == "reharm":
        if not _reharm_ok(M, X, r, ctx):
            return None
    return r


def _match_plain(M, X, sig, ctx, origin):
    Xg, Xs, Xr = _iv(X)
    n = len(Xg)
    for op in _pitch_ops(sig, M):
        if M.kind == "melodic":
            if not _start_ok(op, sig, M.pitches[0], X[0].pitch):
                continue
            if not all(_pair_ok(op, i, n, M.g, M.s, Xg[i], Xs[i]) for i in range(n)):
                continue
            if _needs_scale(op) and not all(ctx.scale_ok(x) for x in X):
                continue
        for tname, tc in _time_choices(sig):
            if _time_ok_seq(M.ioi, Xr, tc, _rev(op), ctx.rhythm_tol):
                return _result(M, X, op, tname, tc, sig, list(range(len(X))), [], [], ctx, origin)
    return None


def _match_orn(M, X, sig, ctx, origin):
    k = M.k
    extra = len(X) - k
    if not 1 <= extra <= 2 * (k - 1):
        return None
    for op in _pitch_ops(sig, M):
        if _rev(op):
            continue
        if M.kind == "melodic" and not _start_ok(op, sig, M.pitches[0], X[0].pitch):
            continue
        for tname, tc in _time_choices(sig):
            idx = _orn_search(M, X, op, tc, ctx)
            if idx is None:
                continue
            added = [j for j in range(len(X)) if j not in idx]
            # 付加した音は、X の中で前か後ろの音と順次進行か同じ音高（§28.3 の orn (3)）
            ok = True
            for j in added:
                nb = [X[x] for x in (j - 1, j + 1) if 0 <= x < len(X)]
                if not any(is_step(X[j].pitch, y.pitch) or X[j].pitch.midi == y.pitch.midi for y in nb):
                    ok = False
                    break
            if not ok:
                continue
            sel = [X[j] for j in idx]
            if _needs_scale(op) and not all(ctx.scale_ok(x) for x in sel):
                continue
            r = _result(M, sel, op, tname, tc, sig, idx, added, [], ctx, origin, length="orn")
            r.notes = [x.event_id for x in X]
            r.end = X[-1].end
            r.note_objs = list(X)
            r.bars = sorted({ctx.bar_of(x.start) for x in X}) if ctx.bar_of else r.bars
            return r
    return None


def _orn_search(M, X, op, c, ctx) -> Optional[List[int]]:
    """X の中から M と同じ数の音を順に選ぶ（最初と最後は X の最初と最後）。"""
    k, N = M.k, len(X)
    n = k - 1
    memo: Dict[Tuple[int, int, int], Optional[List[int]]] = {}

    def dfs(i, j, bad):
        # M の i 番目の音を X の j 番目に当てた。残りを当てる
        if i == k - 1:
            return [j] if j == N - 1 else None
        key = (i, j, bad)
        if key in memo:
            return memo[key]
        res = None
        for jj in range(j + 1, N - (k - 2 - i)):
            if i + 1 == k - 1 and jj != N - 1:
                continue
            if M.kind == "melodic":
                xg = generic(X[j].pitch, X[jj].pitch)
                xs = semis(X[j].pitch, X[jj].pitch)
                if not _pair_ok(op, i, n, M.g, M.s, xg, xs):
                    continue
            b2 = bad + (X[jj].start - X[j].start != c * M.ioi[i])
            if b2 > ctx.rhythm_tol:
                continue
            rest = dfs(i + 1, jj, b2)
            if rest is not None:
                res = [j] + rest
                break
        memo[key] = res
        return res

    return dfs(0, 0, 0)


def _match_simp(M, X, sig, ctx, origin):
    k = M.k
    nx = len(X)
    if not (math.ceil(k / 2) + 1 <= nx < k) or M.kind != "melodic":
        return None
    # 除ける音（M の中で前か後ろの音と順次進行か同じ音高）
    removable = set()
    for j in range(1, k - 1):
        p = M.pitches[j]
        if any(is_step(p, M.pitches[x]) or p.midi == M.pitches[x].midi for x in (j - 1, j + 1)):
            removable.add(j)
    on = [F(0)]
    for r in M.ioi:
        on.append(on[-1] + r)
    Xg, Xs, Xr = _iv(X)
    for op in _pitch_ops(sig, M):
        if _rev(op) or not _start_ok(op, sig, M.pitches[0], X[0].pitch):
            continue
        for tname, tc in _time_choices(sig):
            sel = _simp_search(M, X, op, tc, ctx, removable, on, Xg, Xs, Xr)
            if sel is None:
                continue
            if _needs_scale(op) and not all(ctx.scale_ok(x) for x in X):
                continue
            removed = [j for j in range(k) if j not in sel]
            mapping = [sel.index(j) if j in sel else None for j in range(k)]
            r = _result(M, X, op, tname, tc, sig, mapping, [], removed, ctx, origin, length="simp")
            return r
    return None


def _simp_search(M, X, op, c, ctx, removable, on, Xg, Xs, Xr):
    k, nx = M.k, len(X)
    n = nx - 1

    def dfs(i, j, bad):
        # X の i 番目の音を M の j 番目に当てた
        if i == nx - 1:
            return [j] if j == k - 1 else None
        for jj in range(j + 1, k - (nx - 2 - i)):
            if i + 1 == nx - 1 and jj != k - 1:
                continue
            if any(x not in removable for x in range(j + 1, jj)):
                continue
            mg = generic(M.pitches[j], M.pitches[jj])
            msm = semis(M.pitches[j], M.pitches[jj])
            if not _pair_ok(op, 0, 1, [mg], [msm], Xg[i], Xs[i]):
                continue
            b2 = bad + (Xr[i] != c * (on[jj] - on[j]))
            if b2 > ctx.rhythm_tol:
                continue
            rest = dfs(i + 1, jj, b2)
            if rest is not None:
                return [j] + rest
        return None

    return dfs(0, 0, 0)


def _reharm_ok(M, X, r: MatchResult, ctx: MatchCtx) -> bool:
    """reharm の条件（§28.3）。和声に頼れないとき（E2119 など）は判定できないので一致にしない。"""
    if not ctx.harmony_ok or ctx.chord_role is None or ctx.reference is None:
        return False
    ref = ctx.reference(M.id)
    if not ref:
        return False
    sel = [r.note_objs[j] for j in r.mapping if j is not None] if r.removed else \
        ([r.note_objs[j] for j in r.mapping] if r.added else list(r.note_objs))
    pairs = list(zip(ref, sel))
    if not pairs:
        return False
    roles_x = [ctx.chord_role(x) for _, x in pairs]
    roles_r = [ctx.chord_role(y) for y, _ in pairs]
    if all(a == b for a, b in zip(roles_x, roles_r)):
        return False  # 和声が実際には違わない
    for (y, x), rr, rx in zip(pairs, roles_r, roles_x):
        if rr is not None and rx is None:
            lab = ctx.nct_label(x) if ctx.nct_label else None
            if lab not in ("S", "APP"):
                return False
    if roles_x[0] is None:
        return False
    if ctx.weight is not None:
        strongest = min(range(len(sel)), key=lambda j: (ctx.weight(sel[j].start), j))
        if roles_x[strongest] is None:
            return False
    return True


# ------------------------------------------------------------------ canonical
def canonical(M: MotifDef, X: Sequence, ctx: MatchCtx, allowed: Optional[set] = None,
              origin: str = "inferred") -> Optional[MatchResult]:
    """正準の順（§28.3）に sig を試し、最初に一致したものを返す。allowed は試してよい変形の名前の集合。"""
    allowed = allowed or set(PITCH_OPS) | {"aug", "dim", "frag", "orn", "simp"}
    pitch_ops = ["rhy"] if M.kind == "rhythmic" else [op for op in PITCH_OPS if op in allowed]
    times = [(t, c) for t, c in TIME_CHOICES if t is None or t in allowed]
    lengths: List[Tuple[Optional[str], Optional[Tuple[int, int]]]] = [(None, None)]
    if "frag" in allowed:
        lengths += [("frag", ab) for ab in frag_candidates(M)]
    if "orn" in allowed:
        lengths.append(("orn", None))
    if "simp" in allowed:
        lengths.append(("simp", None))
    best = None
    for op in pitch_ops:
        for tname, tc in times:
            for ln, ab in lengths:
                if ln is None and len(X) != M.k:
                    continue
                if ln == "frag" and len(X) != ab[1] - ab[0] + 1:
                    continue
                if ln == "orn" and len(X) <= M.k:
                    continue
                if ln == "simp" and len(X) >= M.k:
                    continue
                sig = Signature(pitch=None if op == "rhy" else op, time=tname,
                                time_arg=tc if tname else None, length=ln, length_arg=ab)
                r = match(M, X, sig, ctx, origin)
                if r is not None:
                    return r
    return best


def sig_rank(sig: Signature) -> Tuple[int, int, int, int]:
    return (PITCH_RANK.get(sig.pitch or "rep", 0), TIME_RANK.get(sig.time, 0),
            LENGTH_RANK.get(sig.length, 0), 1 if sig.harm else 0)


# ------------------------------------------------------------------ 反復進行
def match_seq(M: MotifDef, line: Sequence, j0: int, sig: Signature, ctx: MatchCtx,
              origin: str = "declared") -> Tuple[Optional[MatchResult], int, Optional[int], Optional[Fraction]]:
    """line[j0:] から始まる反復進行を照合する。(結果, 見つかった単位の数, 度数差, 周期) を返す。

    単位の変形は sig の内側（無ければ tonal。seq_real は real）。単位は同じ声部の中で続く（隙間なく次の音から）。
    """
    delta, N, real = sig.seq
    inner = sig.inner()
    if inner.pitch is None:
        inner = replace(inner, pitch="real" if real else "tonal")
    units: List[MatchResult] = []
    j = j0
    deltas, periods = [], []
    while j < len(line):
        r = None
        for L in _unit_lengths(M, inner):
            X = line[j:j + L]
            if len(X) < L:
                continue
            r = match(M, X, inner, ctx, origin)
            if r is not None:
                break
        if r is None:
            break
        if units:
            d = (r.note_objs[0].pitch.midi - units[-1].note_objs[0].pitch.midi) if real else \
                generic(units[-1].note_objs[0].pitch, r.note_objs[0].pitch)
            per = r.start - units[-1].start
            if deltas and (d != deltas[0] or per != periods[0]):
                break
            deltas.append(d)
            periods.append(per)
        units.append(r)
        j += len(r.notes)
        if len(units) >= max(N, 2) + 8:
            break
    if not units:
        return None, 0, None, None
    d0 = deltas[0] if deltas else None
    p0 = periods[0] if periods else None
    whole = MatchResult(M.id, units[0].voice, units[0].start, units[-1].end,
                        [x for u in units for x in u.notes], [], [], [],
                        replace(units[0].signature, seq=(d0 if d0 is not None else delta, len(units), real)),
                        units[0].shift, units[0].metric_shift, origin, units,
                        sorted({b for u in units for b in u.bars}), [x for u in units for x in u.note_objs])
    return whole, len(units), d0, p0


def _unit_lengths(M: MotifDef, sig: Signature) -> List[int]:
    if sig.length == "frag" or sig.frag_with is not None:
        a, b = (sig.length_arg if sig.length == "frag" else sig.frag_with) or (0, 0)
        if not a:
            a, b = default_frag(M)
        k = b - a + 1
    else:
        k = M.k
    if sig.length == "orn":
        return list(range(k + 1, k + 2 * (k - 1) + 1))
    if sig.length == "simp":
        return list(range(k - 1, math.ceil(k / 2), -1))
    return [k]


def declared_lengths(M: MotifDef, sig: Signature) -> List[int]:
    """宣言した出現で、位置から取る候補の長さ（§28.4・§32.3）。"""
    return _unit_lengths(M, sig.inner())
