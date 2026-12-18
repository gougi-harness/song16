"""バリエーションの候補を作って並べる道具（v0.9、V3。02b §6 の段階制を道具にしたもの）。

1つのセクション（または曲全体）の1つのトラックに、変換（op）を当てた候補の楽譜を作り、候補ごとに
brief の診断の数・左手の型・音域・厚さ・ペダルを1つの表に並べる。選ぶのは人（と試聴）で、道具は候補と物差しまで。

変換（op）:
  original           元のまま（比較の基準）
  octave:+1 / -1     音域を1オクターヴ動かす
  rhythm:double      各音を同じ高さの2音に割る（音価が偶数の16分のときだけ）
  rhythm:half        同じ音価の隣り合う2音を1音にまとめる
  figure:NAME        図形ライブラリの NAME を、そのセクションの和声記号に当てて伴奏を作り直す（realize の書式）
  split_bass:TRACK   各小節の頭の最低音を新しいトラック（第2声部、role=bass）に移し、小節いっぱい保つ
  role:ROLE          トラックの役割（role=）を変える（曲全体）
文字の楽譜を書き換えるだけで、文法は増やさない（図形をマクロにしない。02b §5.3）。書き換えられない記法
（連符 {}、装飾音 gr()・ap()、音型 $・( )xN）を含む小節に当たったら、その候補は作らずに理由を返す。
"""
from __future__ import annotations

import os
import re
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

PITCH_RE = re.compile(r"([A-G](?:##|x|#|bb|b)?)(-?\d+)")
TOK_RE = re.compile(r"^(\[[^\]]*\]|r|R|[A-G](?:##|x|#|bb|b)?-?\d+):(\d+)((?:@\S*|~)*)$")
UNSUPPORTED = re.compile(r"[{}$]|\bgr\(|\bap\(|\)x\d")
STEP_BASE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
ACC = {"": 0, "#": 1, "##": 2, "x": 2, "b": -1, "bb": -2}
ACC_TXT = {-2: "bb", -1: "b", 0: "", 1: "#", 2: "##"}


class VariantError(ValueError):
    pass


# ------------------------------------------------------------------ 文字の楽譜の操作
def _is_header(line: str) -> bool:
    return line.lstrip().startswith("[")


def section_blocks(lines: List[str]) -> Dict[str, Tuple[int, int]]:
    out = {}
    cur, start = None, None
    for i, l in enumerate(lines):
        if _is_header(l):
            m = re.match(r"^\s*\[([^\s\]]+)", l)
            if cur is not None:
                out[cur] = (start, i)
            cur, start = (m.group(1) if m else None), i
    if cur is not None:
        out[cur] = (start, len(lines))
    return out


def _track_line_idx(lines, a, b, track) -> List[int]:
    pat = re.compile(rf"^\s*{re.escape(track)}\s*:")
    return [i for i in range(a + 1, b) if pat.match(lines[i])]


def get_bars(text: str, sid: str, track: str) -> Optional[List[str]]:
    lines = text.splitlines()
    blk = section_blocks(lines).get(sid)
    if blk is None:
        raise VariantError(f"セクション {sid} がありません")
    idx = _track_line_idx(lines, blk[0], blk[1], track)
    if not idx:
        return None
    body = " ".join(lines[i].split(":", 1)[1] for i in idx)
    bars = [x.strip() for x in body.split("|")]
    while bars and bars[-1] == "":
        bars.pop()
    return bars


def set_bars(text: str, sid: str, track: str, bars: List[str]) -> str:
    lines = text.splitlines()
    blk = section_blocks(lines)[sid]
    idx = _track_line_idx(lines, blk[0], blk[1], track)
    new = f"{track}: " + " | ".join(bars) + " |"
    if idx:
        lines[idx[0]] = new
        for i in reversed(idx[1:]):
            del lines[i]
    else:
        # 最後の音符の行の後ろ（無ければ見出しの直後）に足す
        notes = [i for i in range(blk[0] + 1, blk[1]) if re.match(r"^\s*[A-Za-z_][\w\-]*\s*:", lines[i])
                 and not re.match(r"^\s*(plan|phrase|idea|harm|dyn|tempo|motif|ped|bal|perf|cad|chords|arr)\b", lines[i])]
        at = (notes[-1] + 1) if notes else blk[0] + 1
        lines.insert(at, new)
    return "\n".join(lines) + "\n"


def written_sections(text: str, track: str) -> List[str]:
    lines = text.splitlines()
    return [sid for sid, (a, b) in section_blocks(lines).items() if _track_line_idx(lines, a, b, track)]


def tokens(bar: str) -> List[str]:
    return re.findall(r"\[[^\]]*\][^\s]*|\S+", bar)


def parse_tok(tok: str):
    m = TOK_RE.match(tok)
    if not m:
        raise VariantError(f"書き換えられないトークン '{tok}'")
    return m.group(1), int(m.group(2)), m.group(3)


def _shift_pitch(p: str, k: int) -> str:
    m = PITCH_RE.fullmatch(p)
    return f"{m.group(1)}{int(m.group(2)) + k}"


def _pitches(head: str) -> List[str]:
    return head.strip("[]").split() if head.startswith("[") else [head]


def _midi(p: str) -> int:
    m = PITCH_RE.fullmatch(p)
    letter, acc = m.group(1)[0], m.group(1)[1:]
    return 12 * (int(m.group(2)) + 1) + STEP_BASE[letter] + ACC[acc]


def _check(bar: str):
    if UNSUPPORTED.search(bar):
        raise VariantError(f"書き換えられない記法を含む小節: {bar}")


def op_octave(bar: str, k: int) -> str:
    if bar == "%":
        return bar
    _check(bar)
    out = []
    for t in tokens(bar):
        head, d, sfx = parse_tok(t)
        if head in ("r", "R"):
            out.append(t)
            continue
        ps = [_shift_pitch(p, k) for p in _pitches(head)]
        h = ps[0] if not head.startswith("[") else "[" + " ".join(ps) + "]"
        out.append(f"{h}:{d}{sfx}")
    return " ".join(out)


def op_rhythm_double(bar: str) -> str:
    if bar == "%":
        return bar
    _check(bar)
    out = []
    for t in tokens(bar):
        head, d, sfx = parse_tok(t)
        if head in ("r", "R") or d % 2 or "~" in sfx or "@(" in sfx or "@)" in sfx:
            out.append(t)
            continue
        out += [f"{head}:{d // 2}{sfx}", f"{head}:{d // 2}"]
    return " ".join(out)


def op_rhythm_half(bar: str) -> str:
    if bar == "%":
        return bar
    _check(bar)
    toks = tokens(bar)
    out, i = [], 0
    while i < len(toks):
        head, d, sfx = parse_tok(toks[i])
        if i + 1 < len(toks) and head not in ("r", "R") and "~" not in sfx:
            h2, d2, s2 = parse_tok(toks[i + 1])
            if d2 == d and h2 not in ("r", "R") and "~" not in s2 and "@(" not in s2 and "@)" not in s2:
                out.append(f"{head}:{2 * d}{sfx}")
                i += 2
                continue
        out.append(toks[i])
        i += 1
    return " ".join(out)


def op_split_bass(bar: str) -> Tuple[str, str]:
    """(元のトラックの小節, 新しい低音のトラックの小節)。タイは外す（候補の楽譜を壊さないため）。"""
    if bar == "%":
        return "%", "%"
    _check(bar)
    toks = [t.replace("~", "") for t in tokens(bar)]
    total = sum(parse_tok(t)[1] for t in toks)
    head, d, sfx = parse_tok(toks[0])
    if head in ("r", "R"):
        return " ".join(toks), f"r:{total}"
    ps = _pitches(head)
    if "@oct" in sfx:
        dn = "@oct(down)" in sfx
        ps = sorted(set(ps + [_shift_pitch(p, -1 if dn else 1) for p in ps]), key=_midi)
        sfx = sfx.replace("@oct(down)", "").replace("@oct", "")
    low = min(ps, key=_midi)
    rest_ps = [p for p in ps if p != low]
    if rest_ps:
        first = (rest_ps[0] if len(rest_ps) == 1 else "[" + " ".join(rest_ps) + "]") + f":{d}{sfx}"
    else:
        first = f"r:{d}"
    return " ".join([first] + toks[1:]), f"{low}:{total}"


def add_track_decl(text: str, like: str, new: str, role: str = "bass", voice: int = 2) -> str:
    lines = text.splitlines()
    for i, l in enumerate(lines):
        m = re.match(rf"^\s*track:\s*{re.escape(like)}\s*=\s*(\S+)(.*)$", l)
        if m:
            part = m.group(1)
            staff = re.search(r"staff=(\d+)", m.group(2))
            decl = f"track: {new} = {part} staff={staff.group(1) if staff else 2} voice={voice} role={role}"
            lines.insert(i + 1, decl)
            return "\n".join(lines) + "\n"
    raise VariantError(f"トラック {like} の宣言が見つかりません")


def set_role(text: str, track: str, role: str) -> str:
    lines = text.splitlines()
    for i, l in enumerate(lines):
        if re.match(rf"^\s*track:\s*{re.escape(track)}\s*=", l):
            if re.search(r"\brole=\S+", l):
                lines[i] = re.sub(r"\brole=\S+", f"role={role}", l)
            else:
                lines[i] = l + f" role={role}"
            return "\n".join(lines) + "\n"
    raise VariantError(f"トラック {track} の宣言が見つかりません")


# ------------------------------------------------------------------ 図形の当てはめ（figure:NAME）
REAL_TOK = re.compile(r"^(\[[^\]]*\]|[BR357][',]*):(\d+|bar)(\S*)$")


def parse_realize(spec: str) -> List[Tuple[List[str], object, str]]:
    out = []
    for t in re.findall(r"\[[^\]]*\][^\s]*|\S+", spec or ""):
        m = REAL_TOK.match(t)
        if not m:
            raise VariantError(f"realize の '{t}' を解釈できません")
        roles = m.group(1).strip("[]").split()
        out.append((roles, "bar" if m.group(2) == "bar" else int(m.group(2)), m.group(3)))
    if not out:
        raise VariantError("この図形には realize がありません（和声からは作れません）")
    return out


def _spell_at(p, midi: int) -> str:
    """和音の構成音 p（綴り）を、MIDI 番号 midi の高さで書く。"""
    base = STEP_BASE[p.step] + p.alter
    octave = (midi - base) // 12 - 1
    return f"{p.step}{ACC_TXT[p.alter]}{octave}"


def place(chord, role: str, bass_midi: int):
    mods = role[1:]
    r = role[0]
    if r == "B":
        p = chord.bass
        m = bass_midi
    else:
        key = {"R": "R", "3": "3", "5": "5", "7": "7"}[r]
        # 7音が無い三和音では根音、増六などの特殊な和音（R が無い）では低音で代える（D-912）
        p = chord.members.get(key) or chord.members.get("R") or chord.bass
        pcv = (STEP_BASE[p.step] + p.alter) % 12
        m = bass_midi + 1
        while m % 12 != pcv:
            m += 1
    m += 12 * mods.count("'") - 12 * mods.count(",")
    return _spell_at(p, m)


def realize_span(chord, pattern, length: int, reg_low: int) -> List[str]:
    bpc = (STEP_BASE[chord.bass.step] + chord.bass.alter) % 12
    bm = reg_low
    while bm % 12 != bpc:
        bm += 1
    out, t, i = [], 0, 0
    while t < length:
        roles, d, sfx = pattern[i % len(pattern)]
        d = length if d == "bar" else d
        d = min(d, length - t)
        ps = [place(chord, r, bm) for r in roles]
        head = ps[0] if len(ps) == 1 else "[" + " ".join(ps) + "]"
        out.append(f"{head}:{d}{sfx}")
        t += d
        i += 1
    return out


def realize_section(text: str, sid: str, fig: dict) -> List[str]:
    from .ir import HarmonyAnn
    from .parser import parse_song
    from .theory import key_of, resolve
    pr = parse_song(text)
    if not pr.ok:
        raise VariantError("元の楽譜にエラーがあるため、和声記号を読めません")
    sc = pr.score
    sec = sc.section(sid)
    pattern = parse_realize(fig.get("realize"))
    reg = (fig.get("register") or "C2-C4").split("-")[0]
    reg_low = _midi(reg)
    anns = sorted([a for a in sc.annotations if isinstance(a, HarmonyAnn)], key=lambda a: (a.pos[0], a.pos[1]))
    prev = None
    bars = []
    for m in sec.measure_ms:
        meas = sc.measure(m)
        L = int(meas.len * 4)
        here = [a for a in anns if a.pos[0] == m]
        if not here:
            if prev is None:
                bars.append(f"r:{L}")
                continue
            here_spans = [(0, L, prev)]
        else:
            here_spans = []
            if here[0].pos[1] > 0 and prev is not None:
                here_spans.append((0, int(here[0].pos[1] * 4), prev))
            for k, a in enumerate(here):
                a0 = int(a.pos[1] * 4)
                a1 = int(here[k + 1].pos[1] * 4) if k + 1 < len(here) else L
                if a.rn == "=":
                    ch = prev
                elif a.rn == "NC":
                    ch = None
                else:
                    ch = resolve(a.rn, key_of(tuple(a.key)))
                here_spans.append((a0, a1, ch))
                prev = ch if ch is not None else prev
        toks = []
        for a0, a1, ch in here_spans:
            if a1 <= a0:
                continue
            if ch is None or ch.bass is None:
                toks.append(f"r:{a1 - a0}")
            else:
                toks += realize_span(ch, pattern, a1 - a0, reg_low)
        bars.append(" ".join(toks))
    return bars


# ------------------------------------------------------------------ 候補の生成と比較
def apply_op(text: str, sections: List[str], track: str, op: str) -> Tuple[str, List[str]]:
    notes = []
    kind, _, arg = op.partition(":")
    if kind == "original":
        return text, notes
    if kind == "role":
        return set_role(text, track, arg), notes
    if kind == "split_bass":
        new = arg or f"{track}_bass"
        t = add_track_decl(text, track, new)
        for sid in sections:
            bars = get_bars(t, sid, track)
            if bars is None:
                continue
            pairs = [op_split_bass(b) for b in bars]
            t = set_bars(t, sid, track, [a for a, _ in pairs])
            t = set_bars(t, sid, new, [b for _, b in pairs])
        notes.append("タイは外しました（候補の楽譜を壊さないため）")
        return t, notes
    if kind == "figure":
        try:
            from .library import load_figures
        except ImportError:
            raise VariantError(
                "figure 変換には任意の library パッケージが必要です")
        fig = load_figures().get(arg)
        if fig is None:
            raise VariantError(f"図形 {arg} はライブラリにありません")
        t = text
        for sid in sections:
            if get_bars(t, sid, track) is None:
                continue
            t = set_bars(t, sid, track, realize_section(text, sid, fig))
        notes.append(f"図形 {arg} を和声記号から当てはめました（声部進行は見ていません。lint の結果を見てください）")
        return t, notes
    fn = {"octave": lambda b: op_octave(b, int(arg)), "rhythm": None}.get(kind)
    if kind == "rhythm":
        fn = {"double": op_rhythm_double, "half": op_rhythm_half}.get(arg)
    if fn is None:
        raise VariantError(f"未知の変換 {op}")
    t = text
    for sid in sections:
        bars = get_bars(t, sid, track)
        if bars is None:
            continue
        t = set_bars(t, sid, track, [fn(b) for b in bars])
    return t, notes


def candidate_stats(text: str, sections: List[str], track: str) -> dict:
    try:
        from .corpus import measure as M
        from .corpus.from_ir import piano_lh_voices, score_bars
    except ImportError:
        M = None
        piano_lh_voices = score_bars = None
    from .dryrun import dry_run
    from .parser import parse_song
    pr = parse_song(text)
    st = {"parse_ok": pr.ok}
    res = dry_run(text)
    ds = list(res.get("diagnostics") or []) + list((res.get("perf") or {}).get("findings") or [])
    st["E"] = sum(1 for d in ds if d.get("severity") == "error")
    st["W"] = sum(1 for d in ds if d.get("severity") == "warning")
    codes = {}
    for d in ds:
        if d.get("severity") in ("error", "warning"):
            codes[d["code"]] = codes.get(d["code"], 0) + 1
    st["codes"] = dict(sorted(codes.items(), key=lambda kv: -kv[1])[:6])
    if not pr.ok or M is None:
        return st
    sc = pr.score
    vs = piano_lh_voices(sc)
    bars = score_bars(sc, vs, sections=sections)
    snd = [b for b in bars if M.onset_type(b)]
    d = M.lh_distribution(bars) if bars else {}
    mids = [m for b in snd for x in b["notes"] for m in x["midi"]]
    heads = [len(x["midi"]) for b in snd for x in b["notes"] if x["midi"]]
    st.update({"lh_onset_types": d.get("onset_types_sounding"), "lh_top_share": d.get("top_share"),
               "lh_families": d.get("families"),
               "lh_range": [min(mids), max(mids)] if mids else None,
               "lh_heads_per_onset": round(sum(heads) / len(heads), 2) if heads else None,
               "lh_mean_dur_steps": round(sum(x["dur"] for b in snd for x in b["notes"] if x["midi"]) /
                                          max(1, sum(1 for b in snd for x in b["notes"] if x["midi"])), 2),
               "lh_voices": [v.id for v in vs]})
    try:
        from .performance import compile_performance
        st["pedal_events"] = len(compile_performance(pr).pedal)
    except Exception as exc:  # pragma: no cover - 演奏層の失敗で比較を止めない
        st["pedal_events"] = f"error: {exc!r}"
    return st


def make_variants(text: str, sections: List[str], track: str, ops: List[str], out_dir: Optional[str] = None,
                  name: str = "song") -> List[dict]:
    if sections == ["ALL"]:
        sections = written_sections(text, track)
    rows = []
    for k, op in enumerate(ops):
        row = {"op": op, "file": None}
        try:
            t, notes = apply_op(text, sections, track, op)
            row["notes"] = notes
            row["stats"] = candidate_stats(t, sections if op.split(":")[0] != "role" else sections, track)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
                safe = re.sub(r"[^A-Za-z0-9_+\-]", "_", op)
                p = os.path.join(out_dir, f"{name}.v{k + 1:02d}.{safe}.song")
                with open(p, "w", encoding="utf-8") as fh:
                    fh.write(t)
                row["file"] = p
        except VariantError as exc:
            row["error"] = str(exc)
        except Exception as exc:  # 和声記号の解決の失敗など。候補を1つ作れなくても他の候補は作る
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
    return rows


def _nm(m: int) -> str:
    n = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
    return f"{n[m % 12]}{m // 12 - 1}"


def compare_table(rows: List[dict]) -> str:
    out = ["| 候補 | E | W | 主な警告 | 左手の型（種類・最頻） | 族 | 音域 | 1発音あたりの音数 | 平均の音価（16分） | ペダル |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if "error" in r:
            out.append(f"| {r['op']} | — | — | 作れません: {r['error']} | | | | | | |")
            continue
        s = r["stats"]
        codes = ", ".join(f"{c}×{n}" for c, n in s.get("codes", {}).items())
        fam = ", ".join(f"{k}:{v}" for k, v in list((s.get("lh_families") or {}).items())[:3])
        rng = f"{_nm(s['lh_range'][0])}–{_nm(s['lh_range'][1])}" if s.get("lh_range") else ""
        top = s.get("lh_top_share")
        out.append(f"| {r['op']} | {s.get('E')} | {s.get('W')} | {codes} | {s.get('lh_onset_types')}・"
                   f"{'' if top is None else f'{top:.0%}'} | {fam} | {rng} | {s.get('lh_heads_per_onset')} | {s.get('lh_mean_dur_steps')} | {s.get('pedal_events')} |")
    return "\n".join(out)
