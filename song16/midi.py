"""Standard MIDI File の書き出しと読み込み（記譜仕様 §5.1）。

2種類を書き出す:
- mode="score"  … *.score.mid。tick = 反復展開後の書かれた位置（量子化のまま）。テンポは tempo_map を
                   MIDI のテンポイベントにする（rit./accel. は16分ごとの段階、フェルマータ・caesura は
                   その区間のテンポを下げて同じ時間を表す）。配布・確認用。CLI の既定
- mode="render" … *.mid。BPM 120 固定の上に、tempo_map の秒を焼き込む。REAPER・FluidSynth・sfizz 用

丸め規則（§2.1）: 音の始まりと終わりの絶対時刻を有理数で計算してから、1回だけ四捨五入する
（長さ = 丸めた終わり − 丸めた始まり。長さ自体は丸めない）。
トリルなどは主音として鳴る。

実音化（設計アジャスト 2026-12-03、C1–C3）:
- ped 行は CC64 として書き出す（down=127 / up=0 / change=離して即踏む / half=64 /
  on>位置 はその位置で離す）。ペダルが踏まれたまま終わる曲は末尾で離す。
- 装飾音（grace）は主音の直前に実音化する。各装飾音の長さは表記音価を
  1/16–1/2 ql に収めたもの、主音から遡る合計は最大 1 ql。velocity は主音の 0.9 倍。
- @arp の和音は低音→高音にずらす。ずらしの総幅は和音の実時間 ×0.20 を
  0.08–0.60 秒に収めたもの（耳判定レンダーの実績値）。
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

from .ir import Score
from .perf import Performance, round_half_up
from .views import TempoMap, Unfolded, sounding, tempo_map, unfold

F = Fraction
PPQ = 960
RENDER_BPM = 120
RENDER_TICKS_PER_SEC = PPQ * RENDER_BPM // 60  # 1920
RAMP_STEP = F(1, 4)  # rit./accel. をテンポイベントにするときの刻み（ql）
DRUM_CHANNEL = 9


@dataclass
class MidiNote:
    track: int
    channel: int
    tick: int
    length: int
    pitch: int
    velocity: int
    src: str = ""

    def key(self):
        return (self.track, self.channel, self.tick, self.length, self.pitch, self.velocity)


@dataclass
class TrackInfo:
    index: int
    part: str
    name: str
    channel: int
    program: Optional[int]  # 打楽器は None（プログラムチェンジを出さない）


@dataclass
class MidiPlan:
    mode: str
    tracks: List[TrackInfo]
    notes: List[MidiNote]
    tempos: List[Tuple[int, int]]  # (tick, µs/4分音符)
    timesigs: List[Tuple[int, int, int]]
    keysigs: List[Tuple[int, int, int]]
    title: Optional[str] = None
    adjusted: List[str] = field(default_factory=list)  # 重なりを詰めた音の src
    dropped: List[str] = field(default_factory=list)  # drop（音抜き）で鳴らさなかった音の src
    controllers: List[Tuple[int, int, int, int]] = field(default_factory=list)  # (track, channel, tick, CC64 value)


def tick_of(x) -> int:
    return round_half_up(F(x) * PPQ)


def _program(source: str) -> int:
    s = source.lower()
    if s.startswith("gm:") and s[3:].isdigit():
        return max(0, min(127, int(s[3:])))
    return 0  # Vital・サンプラーなど。レンダラが音源を差し替える


def channel_plan(score: Score) -> List[TrackInfo]:
    out, ch = [], 0
    for k, p in enumerate(score.parts, start=1):
        if p.percussion:
            out.append(TrackInfo(k, p.id, p.name, DRUM_CHANNEL, None))
            continue
        if ch == DRUM_CHANNEL:
            ch += 1
        out.append(TrackInfo(k, p.id, p.name, ch % 16, _program(p.source)))
        ch = (ch + 1) % 16
        if ch == DRUM_CHANNEL:
            ch += 1
    return out


def tempo_events(tm: TempoMap) -> List[Tuple[int, int]]:
    """tempo_map を (tick, µs/4分音符) の列にする。各区間 [x, y) のテンポは、その区間の実時間
    （挿入を含む）の平均。区切りは区間の境目・rit./accel. の16分刻み・挿入点とその吸収区間の始まり。"""
    pts = {F(0), F(tm.total_u)}
    for u0, u1, b0, b1 in tm.segs:
        pts.update((F(u0), F(u1)))
        if b0 != b1:
            x = F(u0)
            while x < u1:
                pts.add(x)
                x += RAMP_STEP
    for iu, _, _, span in tm.inserts:
        pts.update((F(iu), F(span)))
    pts = sorted(p for p in pts if 0 <= p <= tm.total_u)
    out: List[Tuple[int, int]] = []
    for x, y in zip(pts, pts[1:]):
        if y <= x:
            continue
        sec = tm.sec(y) - tm.sec(x)
        usec = max(1, min(0xFFFFFF, round_half_up(sec * 1e6 / float(y - x))))
        t = tick_of(x)
        if out and out[-1][0] == t:
            out[-1] = (t, usec)
        elif not out or out[-1][1] != usec:
            out.append((t, usec))
    if not out:
        out = [(0, 500000)]
    return out


def _fix_overlaps(notes: List[MidiNote], adjusted: List[str]) -> List[MidiNote]:
    """同じチャンネル・同じ音高の音が重なると note-off が曖昧になるので、前の音を次の音の直前で切る。
    同じ tick に同じ音高が2つあれば、長いほう・強いほうの1つにまとめる。"""
    by: Dict[Tuple[int, int], List[MidiNote]] = {}
    for n in notes:
        by.setdefault((n.channel, n.pitch), []).append(n)
    out: List[MidiNote] = []
    for lst in by.values():
        lst.sort(key=lambda n: (n.tick, -n.length))
        kept: List[MidiNote] = []
        for n in lst:
            if kept and kept[-1].tick == n.tick:
                k = kept[-1]
                k.length = max(k.length, n.length)
                k.velocity = max(k.velocity, n.velocity)
                adjusted.append(n.src)
                continue
            if kept and kept[-1].tick + kept[-1].length > n.tick:
                kept[-1].length = n.tick - kept[-1].tick
                adjusted.append(kept[-1].src)
            kept.append(n)
        out.extend(kept)
    out.sort(key=lambda n: (n.tick, n.track, n.pitch))
    return out


def midi_plan(score: Score, mode: str = "score") -> MidiPlan:
    if mode not in ("score", "render"):
        raise ValueError("mode は 'score' か 'render'")
    unf = unfold(score)
    tm = tempo_map(score, unf)
    perf = Performance(score, unf)
    tracks = channel_plan(score)
    tinfo = {t.part: t for t in tracks}
    pairs: List[Tuple[object, MidiNote]] = []
    drops = [ev for ev in score.arrangement if ev.kind == "drop"]
    evpos = {e.id: (e.m, e.off) for _, v in score.voices() for e in v.events}
    dropped: List[str] = []
    for sn in sounding(score, unf):
        if drops:
            from .lint.arrangement import base_track, drop_covers
            if any(drop_covers(score, ev, base_track(sn.voice), evpos[sn.src_event], sn.pass_no) for ev in drops):
                dropped.append(sn.id)
                continue
        t = tinfo[sn.part]
        g = perf.gate(sn.last_event)
        vel = perf.velocity(sn)
        if mode == "score":
            on = tick_of(sn.onset_u)
            off = tick_of(sn.onset_u + sn.dur_u - (1 - g) * sn.last_dur)
        else:
            on_s = tm.sec(sn.onset_u)
            full = tm.sec_off(sn.onset_u + sn.dur_u)
            last_on = tm.sec(sn.last_onset_u)
            off_s = full - float(1 - g) * (full - last_on)
            on = round_half_up(on_s * RENDER_TICKS_PER_SEC)
            off = round_half_up(off_s * RENDER_TICKS_PER_SEC)
        pairs.append((sn, MidiNote(t.index, t.channel, on, max(1, off - on), sn.midi, vel, sn.id)))

    def _ticks(on_u, off_u) -> Tuple[int, int]:
        if mode == "score":
            on, off = tick_of(on_u), tick_of(off_u)
        else:
            on = round_half_up(tm.sec(on_u) * RENDER_TICKS_PER_SEC)
            off = round_half_up(tm.sec(off_u) * RENDER_TICKS_PER_SEC)
        return on, max(1, off - on)

    # ---- @arp の実音化（C3）: 和音を低音→高音にずらす
    evmap = {e.id: e for _, v in score.voices() for e in v.events}
    by_ev: Dict[Tuple[str, int], list] = {}
    for sn, n in pairs:
        by_ev.setdefault((sn.src_event, sn.pass_no), []).append((sn, n))
    for (eid, _pn), lst in by_ev.items():
        ev = evmap.get(eid)
        if ev is None or len(lst) < 2 or not any(o.kind == "arp" for o in ev.orns):
            continue
        lst.sort(key=lambda x: x[1].pitch)
        onset = lst[0][0].onset_u
        dur = max(sn.dur_u for sn, _ in lst)
        span_sec = min(0.60, max(0.08, 0.20 * float(tm.sec(onset + dur) - tm.sec(onset))))
        cnt = len(lst)
        for i, (_sn, note) in enumerate(lst):
            if i == 0:
                continue
            shift_sec = span_sec * i / (cnt - 1)
            if mode == "render":
                shift = round_half_up(shift_sec * RENDER_TICKS_PER_SEC)
            else:
                spq = float(tm.sec(onset + 1) - tm.sec(onset)) or 0.5
                shift = round_half_up(shift_sec / spq * PPQ)
            note.tick += shift
            note.length = max(1, note.length - shift)

    notes: List[MidiNote] = [n for _, n in pairs]

    # ---- 装飾音（grace）の実音化（C2）: 主音の直前に置く
    grace_groups: Dict[Tuple[str, F], list] = {}
    for p, v in score.voices():
        for inst in unf.instances:
            for e in score.events_in(v, inst.m):
                if e.kind == "grace":
                    grace_groups.setdefault((v.id, inst.abs_u + e.off), []).append((p, e))
    vel_at: Dict[Tuple[int, int], int] = {}
    for n in notes:
        k = (n.track, n.tick)
        vel_at[k] = max(vel_at.get(k, 0), n.velocity)
    for (vid, up), items in grace_groups.items():
        spans = []
        for _, e in items:
            notated = e.grace.notated if e.grace is not None and e.grace.notated else F(1, 4)
            spans.append(min(max(notated, F(1, 16)), F(1, 2)))
        total = sum(spans, F(0))
        if total > 1:
            spans = [s / total for s in spans]
            total = F(1)
        cur = up - total
        for (p, e), sp in zip(items, spans):
            t = tinfo[p.id]
            on, ln = _ticks(cur, cur + sp)
            vel = max(1, round(vel_at.get((t.index, _ticks(up, up)[0]), 64) * 0.9))
            for h in e.heads:
                if not h.tie_stop:
                    notes.append(MidiNote(t.index, t.channel, on, ln, h.pitch.midi, vel, e.id))
            cur += sp

    # ---- ペダル（C1）: score.perf の ped を CC64 にする
    controllers: List[Tuple[int, int, int, int]] = []
    if score.perf:
        raw: List[Tuple[str, F, int]] = []
        for ent in score.perf.get("ped", []):
            part, kind, start, end = ent.get("part"), ent.get("kind"), ent.get("start"), ent.get("end")
            if start is None or kind is None:
                continue
            for inst in unf.instances:
                if inst.m != start[0]:
                    continue
                u = inst.abs_u + start[1]
                if kind == "down":
                    raw.append((part, u, 127))
                elif kind == "up":
                    raw.append((part, u, 0))
                elif kind == "half":
                    raw.append((part, u, 64))
                elif kind == "change":
                    raw.append((part, u, 0))
                    raw.append((part, u + F(1, 16), 127))
                elif kind == "on":
                    raw.append((part, u, 127))
                    if end is not None:
                        raw.append((part, u + (score.abs_w(end) - score.abs_w(start)), 0))
                elif kind == "off":
                    raw.append((part, u, 0))
        raw.sort(key=lambda x: (x[1], 0 if x[2] == 0 else 1))
        for part, u, val in raw:
            t = tinfo.get(part) or tracks[0]
            tick = tick_of(u) if mode == "score" else round_half_up(tm.sec(u) * RENDER_TICKS_PER_SEC)
            controllers.append((t.index, t.channel, tick, val))
        if controllers and controllers[-1][3] != 0:
            lt = controllers[-1]
            end_tick = tick_of(tm.total_u) if mode == "score" else round_half_up(tm.sec(tm.total_u) * RENDER_TICKS_PER_SEC)
            controllers.append((lt[0], lt[1], end_tick, 0))

    adjusted: List[str] = []
    notes = _fix_overlaps(notes, adjusted)
    timesigs, keysigs = [], []
    prev_ts = prev_key = None
    for inst in unf.instances:
        meas = score.measure(inst.m)
        tk = tick_of(inst.abs_u) if mode == "score" else 0
        if meas.ts != prev_ts and (mode == "score" or prev_ts is None):
            timesigs.append((tk, meas.ts[0], meas.ts[1]))
            prev_ts = meas.ts
        if meas.key != prev_key and (mode == "score" or prev_key is None):
            keysigs.append((tk, meas.key[0], 1 if meas.key[1] == "minor" else 0))
            prev_key = meas.key
    tempos = tempo_events(tm) if mode == "score" else [(0, 60_000_000 // RENDER_BPM)]
    title = score.meta.get("title")
    return MidiPlan(mode, tracks, notes, tempos, timesigs, keysigs,
                    str(title) if title else None, adjusted, dropped, controllers)


# ------------------------------------------------------------------ SMF のバイト列
def _vlq(n: int) -> bytes:
    if n < 0:
        raise ValueError(n)
    out = [n & 0x7F]
    n >>= 7
    while n:
        out.append(0x80 | (n & 0x7F))
        n >>= 7
    return bytes(reversed(out))


def _meta(kind: int, data: bytes) -> bytes:
    return bytes([0xFF, kind]) + _vlq(len(data)) + data


def _track_chunk(events: List[Tuple[int, int, bytes]]) -> bytes:
    events = sorted(events, key=lambda e: (e[0], e[1]))
    body, last = bytearray(), 0
    for tick, _, data in events:
        body += _vlq(tick - last) + data
        last = tick
    body += _vlq(0) + _meta(0x2F, b"")
    return b"MTrk" + struct.pack(">I", len(body)) + bytes(body)


def build_smf(plan: MidiPlan) -> bytes:
    cond: List[Tuple[int, int, bytes]] = []
    if plan.title:
        cond.append((0, 0, _meta(0x03, plan.title.encode("utf-8"))))
    for tk, n, d in plan.timesigs:
        cond.append((tk, 1, _meta(0x58, bytes([n, max(0, d.bit_length() - 1), 24, 8]))))
    for tk, sf, mi in plan.keysigs:
        cond.append((tk, 1, _meta(0x59, bytes([sf & 0xFF, mi]))))
    for tk, us in plan.tempos:
        cond.append((tk, 2, _meta(0x51, us.to_bytes(3, "big"))))
    chunks = [_track_chunk(cond)]
    by_track: Dict[int, List[MidiNote]] = {}
    for n in plan.notes:
        by_track.setdefault(n.track, []).append(n)
    by_ctrl: Dict[int, List[Tuple[int, int, int]]] = {}
    for trk_i, ch, tick, val in plan.controllers:
        by_ctrl.setdefault(trk_i, []).append((tick, ch, val))
    for t in plan.tracks:
        ev: List[Tuple[int, int, bytes]] = [(0, 0, _meta(0x03, t.name.encode("utf-8")))]
        if t.program is not None:
            ev.append((0, 1, bytes([0xC0 | t.channel, t.program])))
        for tick, ch, val in by_ctrl.get(t.index, []):
            ev.append((tick, 2, bytes([0xB0 | ch, 64, val])))
        for n in by_track.get(t.index, []):
            ev.append((n.tick, 3, bytes([0x90 | n.channel, n.pitch, n.velocity])))
            ev.append((n.tick + n.length, 2, bytes([0x80 | n.channel, n.pitch, 0])))
        chunks.append(_track_chunk(ev))
    header = b"MThd" + struct.pack(">IHHH", 6, 1, len(chunks), PPQ)
    return header + b"".join(chunks)


def write_midi(score: Score, path: str, mode: str = "score") -> MidiPlan:
    plan = midi_plan(score, mode)
    with open(path, "wb") as fh:
        fh.write(build_smf(plan))
    return plan


# ------------------------------------------------------------------ 読み込み（検証・回帰比較用）
def read_smf(data: bytes) -> dict:
    """SMF を読み、トラックごとの (絶対 tick, 種類, 値) の列を返す。ランニングステータスに対応。"""
    if data[:4] != b"MThd":
        raise ValueError("MThd がありません")
    hlen, fmt, ntrks, division = struct.unpack(">IHHH", data[4:14])
    pos = 8 + hlen
    tracks = []
    for _ in range(ntrks):
        if data[pos:pos + 4] != b"MTrk":
            raise ValueError("MTrk がありません")
        (ln,) = struct.unpack(">I", data[pos + 4:pos + 8])
        i, end = pos + 8, pos + 8 + ln
        tick, status, evs = 0, None, []
        while i < end:
            delta = 0
            while True:
                b = data[i]
                i += 1
                delta = (delta << 7) | (b & 0x7F)
                if not b & 0x80:
                    break
            tick += delta
            b = data[i]
            if b & 0x80:
                status = b
                i += 1
            if status == 0xFF:
                kind = data[i]
                i += 1
                n = 0
                while True:
                    c = data[i]
                    i += 1
                    n = (n << 7) | (c & 0x7F)
                    if not c & 0x80:
                        break
                evs.append((tick, "meta", (kind, data[i:i + n])))
                i += n
                status = None
            elif status in (0xF0, 0xF7):
                n = 0
                while True:
                    c = data[i]
                    i += 1
                    n = (n << 7) | (c & 0x7F)
                    if not c & 0x80:
                        break
                i += n
            else:
                hi = status & 0xF0
                nbytes = 1 if hi in (0xC0, 0xD0) else 2
                args = tuple(data[i:i + nbytes])
                i += nbytes
                evs.append((tick, hi, (status & 0x0F,) + args))
        tracks.append(evs)
        pos = end
    return {"format": fmt, "ntrks": ntrks, "division": division, "tracks": tracks}


def notes_from_smf(data: bytes) -> List[Tuple[int, int, int, int, int, int]]:
    """(track, channel, tick, length, pitch, velocity) の列。note-on と note-off を先入れ先出しで対にする。"""
    smf = read_smf(data)
    out = []
    for ti, evs in enumerate(smf["tracks"]):
        open_: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
        for tick, kind, args in evs:
            if kind == 0x90 and args[2] > 0:
                open_.setdefault((args[0], args[1]), []).append((tick, args[2]))
            elif kind == 0x80 or (kind == 0x90 and args[2] == 0):
                lst = open_.get((args[0], args[1]))
                if lst:
                    t0, vel = lst.pop(0)
                    out.append((ti, args[0], t0, tick - t0, args[1], vel))
    out.sort(key=lambda x: (x[2], x[0], x[4]))
    return out


def tempos_from_smf(data: bytes) -> List[Tuple[int, int]]:
    smf = read_smf(data)
    return [(t, int.from_bytes(a[1], "big")) for t, k, a in smf["tracks"][0] if k == "meta" and a[0] == 0x51]
