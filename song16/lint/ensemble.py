"""合奏の骨格とパートをまたぐ検査（v1.0、B1・B2・B3。02a §2・§1.5・§3.2）。

合奏の楽譜（song16.parts.is_ensemble。古典派モードで、音のあるパートが2つ以上）だけで動く。ピアノ独奏の楽譜では
作られないので、既存の診断は変わらない（D-1002）。

- 合奏の旋律の線: 各時刻で、(1) そのセクションの plan: lead=、(2) ヘッダの lead_order:、(3) role=melody の声部
  （パートの順）、(4) どれも鳴っていなければ melody・inner の声部のうち最も高い音、の順に選んで1本につなぐ（D-1004）。
- 合奏のバス: role=bass・accomp・figuration の全声部と、2段以上のパートの最下段の声部（パートを問わない）。
  figuration の規則（和声の区間の頭で鳴っている音）は views4.skeleton がそのまま使う。
- 外声の規則（W2201〜W2207）は、既定では「最初のパートの骨格に旋律かバスが無い時刻」だけに合奏の骨格で掛ける
  （s4.ensemble.outer = "gaps"。"full" にすると合奏の骨格を全時刻に掛ける。D-1003）。
- パートをまたぐ衝突（パートの違う2つの声部の対だけを見る）:
  W2447 ずれた重複: 同じリズム・同じ輪郭で3音以上並ぶ2声部が、どこかで2度・7度・増1度になる
  W2448 群をまたぐ変化音の衝突: 同じ時刻に、別パートの声部が同じ音名の違う変化（B と B♭）を鳴らす
  W2025 合奏の低音域の狭い音程: 別パートの音どうしが低音域で狭い音程になる（W2024 の合奏版。B3。
        既定では動かない。プロファイルの s4.ensemble.w2025=true で有効にする。D-1009）
"""
from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

from ..ir import Pitch, parse_pitch
from ..parts import is_ensemble, part_kind, pitched_parts
from ..theory import pc
from .views4 import Note, nct, skeleton, sounding_at, voice_lines

F = Fraction
DEFAULT_ENSEMBLE = {"status": "uncalibrated", "outer": "gaps", "clash_min_overlap_ql": 0.25,
                    "w2447_min_run": 3,
                    # W2025 は既定では動かさない（ピアノで決めた低音域の下限を弦の合奏に当てると、協奏曲2曲で
                    # 74 件・92 件になる見込み。弦の低音の校正データが無い。D-1009）
                    "w2025": False}


def ensemble_config(profile: dict) -> dict:
    cfg = dict(DEFAULT_ENSEMBLE)
    cfg.update(((profile or {}).get("s4") or {}).get("ensemble") or {})
    return cfg


class Ensemble:
    MEL = "ENS:melody"

    def __init__(self, a, ctx):
        sc = ctx.score
        self.a, self.ctx, self.s = a, ctx, sc
        self.cfg = ensemble_config(ctx.profile)
        self.tl, self.hx = a.tl, a.hx
        self.parts = pitched_parts(sc)
        self.part_of: Dict[str, str] = {}
        self.kind_of: Dict[str, str] = {}
        self.roles: Dict[str, str] = {}
        vids = []
        for p in self.parts:
            last_staff = len(p.staves)
            for v in p.voices:
                self.part_of[v.id] = p.id
                self.kind_of[v.id] = part_kind(p)
                self.roles[v.id] = v.role
                vids.append(v.id)
        self.lines = voice_lines(sc, self.tl, set(vids))
        self.bass_voices = [v.id for p in self.parts for v in p.voices
                            if v.role in ("bass", "accomp", "figuration")
                            or (len(p.staves) > 1 and v.staff == len(p.staves))]
        self.fig_voices = {v.id for p in self.parts for v in p.voices if v.role == "figuration"}
        self.order = self._order()
        self.lead_by_section = {}
        for ps in ((ctx.plan or {}).get("sections") or []):
            # forces=dialog の lead= は「交代の順」なので、旋律を選ぶ優先順には使わない（照合は W2444）
            if ps.get("lead") and ps.get("forces") != "dialog":
                self.lead_by_section[ps["id"]] = list(ps["lead"])
        self.mel_line, self.mel_voice_at = self._melody_line()
        lines = dict(self.lines)
        lines[self.MEL] = self.mel_line
        self.all_lines = lines
        ncts = nct(sc, self.tl, self.hx, {self.MEL: self.mel_line}, {self.MEL: "melody"})
        self.skel = skeleton(sc, self.tl, self.hx, lines, self.MEL, self.bass_voices, ncts, a.zones, self.fig_voices)
        self.skel_by_t = {p.t: p for p in self.skel}

    # ------------------------------------------------------------ 旋律の線
    def _order(self) -> List[str]:
        lo = [x for x in (getattr(self.s, "lead_order", None) or []) if x in self.lines]
        mel = [v for p in self.parts for v in [x.id for x in p.voices] if self.roles.get(v) == "melody"]
        return lo + [v for v in mel if v not in lo]

    def _pick(self, t) -> Optional[str]:
        sec = self.tl.measure_at(t).section
        for vid in self.lead_by_section.get(sec, []) + self.order:
            if sounding_at(self.lines.get(vid, []), t) is not None:
                return vid
        best, hi = None, -1
        for vid, notes in self.lines.items():
            if self.roles.get(vid) not in ("melody", "inner"):
                continue
            n = sounding_at(notes, t)
            if n is not None and n.pitch.midi > hi:
                best, hi = vid, n.pitch.midi
        return best

    def _melody_line(self):
        cuts = set()
        for notes in self.lines.values():
            for n in notes:
                cuts.add(n.start)
                cuts.add(n.end)
        cuts = sorted(cuts)
        out: List[Note] = []
        pick_at = []
        for t0, t1 in zip(cuts, cuts[1:]):
            vid = self._pick(t0)
            pick_at.append((t0, t1, vid))
            if vid is None:
                continue
            n = sounding_at(self.lines[vid], t0)
            if out and out[-1].event_id == n.event_id and out[-1].end == t0:
                out[-1].end = t1
                continue
            start = n.start if n.start >= t0 else t0
            rest_before = not out or out[-1].end != t0
            out.append(Note(n.voice, start, t1 if n.end > t1 else n.end, n.pitch, list(n.heads), n.event_id,
                            list(n.events), rest_before=rest_before if n.start == t0 else False))
        # 同じ音の続き（区切りで分かれた同じ event）を1つにする
        merged: List[Note] = []
        for n in out:
            if merged and merged[-1].event_id == n.event_id and merged[-1].end == n.start:
                merged[-1].end = n.end
            else:
                merged.append(n)
        return merged, pick_at

    def melody_voice_at(self, t) -> Optional[str]:
        for t0, t1, vid in self.mel_voice_at:
            if t0 <= t < t1:
                return vid
        return None

    def skel_at(self, t, lead: Optional[str] = None) -> Tuple[Optional[Pitch], Optional[Pitch]]:
        """時刻 t の合奏の (旋律, バス)。lead を渡せばその声部を旋律にする（cad: … lead=）。"""
        p = self.skel_by_t.get(t)
        if lead:
            n = sounding_at(self.lines.get(lead, []), t)
            s = n.pitch if n else None
        elif p is not None:
            s = p.s
        else:
            n = sounding_at(self.mel_line, t)
            s = n.pitch if n else None
        if p is not None:
            b = p.b
        else:
            bs = []
            for vid in self.bass_voices:
                x = sounding_at(self.lines.get(vid, []), t)
                if x is not None:
                    bs += x.heads
            b = min(bs, key=lambda q: q.midi) if bs else None
        return s, b

    def any_melody_at(self, t) -> bool:
        return sounding_at(self.mel_line, t) is not None


# ====================================================================== S4 から呼ぶ
def run_ensemble(stage, a, ctx) -> Optional[Ensemble]:
    """stage は S4Harmony（所見は stage.add で積む）。合奏の楽譜でなければ何もしない。"""
    if not is_ensemble(ctx.score, ctx.pr.mode):
        return None
    ens = Ensemble(a, ctx)
    ctx.s4_ensemble = ens
    st = ctx.stats.setdefault("S4", {})
    st["ensemble"] = {"status": ens.cfg["status"], "parts": [p.id for p in ens.parts],
                      "kinds": {p.id: part_kind(p) for p in ens.parts}, "melody_order": ens.order,
                      "bass_voices": ens.bass_voices, "outer": ens.cfg["outer"]}
    _outer(stage, a, ens)
    _clashes(stage, a, ens)
    _parallel_dissonant(stage, a, ens)
    if ens.cfg.get("w2025", False):
        _low_register(stage, a, ens, ctx)
    return ens


def _outer(stage, a, ens: Ensemble):
    full = ens.cfg.get("outer") == "full"
    piano = {p.t: p for p in a.skel}
    for p, q in zip(ens.skel, ens.skel[1:]):
        if not full:
            pp, pq = piano.get(p.t), piano.get(q.t)
            gap = lambda x: x is None or x.s is None or x.b is None
            if not (gap(pp) or gap(pq)):
                continue
        if _rest_between(ens, [ens.MEL], p.t, q.t):
            continue
        if _rest_between(ens, ens.bass_voices, p.t, q.t):
            continue

        def emit(code, msg, res, p=p, q=q):
            stage.add(code, msg + "（合奏の骨格）", q.t, q.s_note or q.b_note,
                      evidence={"s": [p.s.name, q.s.name], "b": [p.b.name, q.b.name], "res": res,
                                "skeleton": "ensemble",
                                "s_voice": q.s_note.voice if q.s_note else None,
                                "b_voice": q.b_note.voice if q.b_note else None},
                      downgrade=res)

        stage._pair_check(p, q, emit, q.t, None)


def _rest_between(ens: Ensemble, vids, t0, t1) -> bool:
    cover = []
    for vid in vids:
        for n in ens.all_lines.get(vid, []):
            if n.start < t1 and n.end > t0:
                cover.append((max(n.start, t0), min(n.end, t1)))
    cover.sort()
    cur = t0
    for s, e in cover:
        if s - cur >= 1:
            return True
        cur = max(cur, e)
    return t1 - cur >= 1


def _pname(p: Pitch) -> str:
    return p.step + {-2: "bb", -1: "b", 0: "", 1: "#", 2: "##"}[p.alter]


def _clashes(stage, a, ens: Ensemble):
    """W2448: 小節ごと・音名ごとに、別パートの声部が同時に違う変化を鳴らす箇所を1件にまとめる。"""
    min_ov = F(ens.cfg.get("clash_min_overlap_ql", 0.25)).limit_denominator(64)
    sc = ens.s
    tl = ens.tl
    for ms in sc.measures:
        t0 = tl.mstart[ms.m]
        t1 = t0 + ms.len
        items = []
        for vid, notes in ens.lines.items():
            for n in notes:
                if n.start < t1 and n.end > t0:
                    for h in n.heads:
                        items.append((vid, n, h))
        by_step = defaultdict(list)
        for it in items:
            by_step[it[2].step].append(it)
        for step, lst in sorted(by_step.items()):
            hits = []
            for i, (va, na, ha) in enumerate(lst):
                for vb, nb, hb in lst[i + 1:]:
                    if ha.alter == hb.alter or ens.part_of[va] == ens.part_of[vb]:
                        continue
                    ov = min(na.end, nb.end, t1) - max(na.start, nb.start, t0)
                    if ov >= min_ov:
                        hits.append(((va, na, ha), (vb, nb, hb), max(na.start, nb.start, t0)))
            if not hits:
                continue
            sides = defaultdict(set)
            for (va, na, ha), (vb, nb, hb), _ in hits:
                sides[ha.alter].add((va, ha.name))
                sides[hb.alter].add((vb, hb.name))
            t = min(h[2] for h in hits)
            first = min(hits, key=lambda h: h[2])
            desc = " と ".join(
                f"{'・'.join(sorted({v for v, _ in sides[al]}))} の {'・'.join(sorted({nm for _, nm in sides[al]}))}"
                for al in sorted(sides))
            stage.add("W2448", f"同じ時刻に、別のパートが {step} の違う変化を鳴らしています: {desc}", t, first[0][1],
                      evidence={"step": step, "sides": {str(al): sorted(f"{v}:{nm}" for v, nm in sides[al])
                                                        for al in sorted(sides)},
                                "pairs": len(hits), "status": ens.cfg["status"]},
                      hint="どちらかの声部の変化記号を直すか、片方を休ませてください（和声記号の構成音に揃える）",
                      point=False)


def _interval_bad(x: Pitch, y: Pitch) -> Optional[str]:
    if x.step == y.step and x.alter != y.alter:
        return "増1度"
    ic = abs(x.midi - y.midi) % 12
    if ic in (1, 2):
        return "2度"
    if ic in (10, 11):
        return "7度"
    return None


def _parallel_dissonant(stage, a, ens: Ensemble):
    """W2447: パートの違う2声部が、同じリズム（発音の時刻と長さが一致）・同じ輪郭（動きの向きが一致）で
    min_run 音以上並び、そのどこかで2度・7度・増1度になる。1つの並びにつき1件。"""
    k_min = int(ens.cfg.get("w2447_min_run", 3))
    # 重ねの対象は旋律の声部（melody・inner）だけ。伴奏・バスとの平行は重ねのつもりではない（D-1005）
    vids = [v for v in ens.lines if ens.roles.get(v) in ("melody", "inner")]
    for i, va in enumerate(vids):
        for vb in vids[i + 1:]:
            if ens.part_of[va] == ens.part_of[vb]:
                continue
            A, B = ens.lines[va], ens.lines[vb]
            bidx = {(n.start, n.end): j for j, n in enumerate(B)}
            run: List[Tuple[Note, Note]] = []

            def flush(run, va=va, vb=vb):
                if len(run) < k_min:
                    return
                bad = [(x, y, _interval_bad(x.pitch, y.pitch)) for x, y in run]
                bad = [b for b in bad if b[2]]
                if not bad or all((x.pitch.midi - y.pitch.midi) % 12 == 0 for x, y in run):
                    return
                # 重ねのつもりの並び: 並びの半分以上が同じ音程類（同度・オクターヴ・3度・6度の平行、または2度の平行）
                ics = Counter(abs(x.pitch.midi - y.pitch.midi) % 12 for x, y in run)
                if ics.most_common(1)[0][1] * 2 < len(run):
                    return
                x, y, lab = bad[0]
                names = ", ".join(f"{p.pitch.name}/{q.pitch.name}" for p, q in run)
                stage.add("W2447", f"{va} と {vb} が同じリズム・同じ輪郭で {len(run)} 音並び、そのうち {len(bad)} 音が"
                                   f"2度・7度・増1度です（{names}）。重ねるなら同度かオクターヴか3度・6度にしてください",
                          x.start, x,
                          evidence={"voices": [va, vb], "run": len(run), "dissonant": len(bad),
                                    "intervals": [_interval_bad(p.pitch, q.pitch) or "ok" for p, q in run],
                                    "status": ens.cfg["status"]},
                          hint="片方を3度・6度に直すか、同じ音（またはオクターヴ）で重ねてください", point=False)

            def same_dir(p0, p1):
                dx = p1[0].pitch.midi - p0[0].pitch.midi
                dy = p1[1].pitch.midi - p0[1].pitch.midi
                return (dx > 0) == (dy > 0) and (dx == 0) == (dy == 0)

            prev_j = None
            for x in A:
                j = bidx.get((x.start, x.end))
                if j is None:
                    flush(run)
                    run = []
                    prev_j = None
                    continue
                pair = (x, B[j])
                # 並びが続く条件: 両方の声部で直前の音の直後（休符なし）で、動きの向きが一致する（D-1005）
                cont = bool(run) and prev_j is not None and j == prev_j + 1 and not x.rest_before \
                    and not B[j].rest_before and same_dir(run[-1], pair)
                if not cont:
                    flush(run)
                    run = []
                run.append(pair)
                prev_j = j
            flush(run)


def _low_register(stage, a, ens: Ensemble, ctx):
    """W2025: 低音域の狭い音程を、別パートの音どうしで判定する（同じパートの中は W2024 のまま）。"""
    lims = ctx.profile.get("low_interval_limits") or {}
    lim = {int(k): parse_pitch(v).midi for k, v in lims.items()}
    if not lim:
        return
    seen = set()
    times = sorted({n.start for notes in ens.lines.values() for n in notes})
    for t in times:
        cur = []
        for vid, notes in ens.lines.items():
            n = sounding_at(notes, t)
            if n is not None:
                for h in n.heads:  # views4.Note.heads は Pitch の列（v1.0.1 の修正: h.pitch ではない）
                    cur.append((h.midi, vid, n, h))
        if not any(n.start == t for _, _, n, _ in cur):
            continue
        cur.sort(key=lambda x: x[0])
        for (ma, va, na, ha), (mb, vb, nb, hb) in zip(cur, cur[1:]):
            iv = mb - ma
            if not 1 <= iv <= 11 or ma >= lim.get(iv, -1):
                continue
            if ens.part_of[va] == ens.part_of[vb]:
                continue
            m = ens.tl.pos(t)[0]
            key = (m, ma, mb)
            if key in seen:
                continue
            seen.add(key)
            stage.add("W2025", f"合奏の低音域で音程が狭すぎます（{va} の {ha.name} と {vb} の {hb.name}、{iv} 半音。"
                               f"下限 {Pitch.from_midi(lim[iv]).name}）", t, nb,
                      evidence={"voices": [va, vb], "pitches": [ha.name, hb.name], "interval": iv,
                                "status": ens.cfg["status"]},
                      hint="どちらかを1オクターヴ動かすか、低い方を根音だけにしてください")
            break
