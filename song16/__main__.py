"""コマンドライン: python -m song16 dryrun FILE [--out DIR] [--level full|basic|off] [--full | --feedback] [--json PATH]
                     python -m song16 brief FILE [--all] [--code CODE] [--max-lines N]
                     python -m song16 musicxml FILE -o OUT.musicxml
                     python -m song16 midi FILE -o OUT.mid [--mode score|render|perf] [--perf PROFILE]
（--perf: 演奏層 song-1.7 のプロファイル。dryrun では perf.mid・perf.json も書き出す）
v0.8（D1）: dryrun の既定の標準出力は brief（診断の簡潔版、約25行）。従来の JSON の全体は --full で標準出力に、
--json PATH でファイルに書き出す。終了コードは従来どおり（合格 0、不合格 1）。
v0.9（素材の層）:
                     python -m song16 library [--figures | --topics | --seeds] [--for ROLE] [--query Q] [--figure NAME] [--topic ID]
                     python -m song16 card FILE [--section ID] [--bars A-B] [--voice V] [--json]
                     python -m song16 variants FILE --section ID|ALL --track T --op OP [--op OP …] [--out DIR]
                     python -m song16 calibrate [--profile-out PATH] [--rebuild] [--json]
                     python -m song16 corpus [--rebuild]
"""
import argparse
import json
import os
import sys

from .brief import DEFAULT_MAX_LINES, format_brief
from .dryrun import dry_run
from .midi import write_midi
from .musicxml import write_musicxml
from .parser import parse_song


def _add_brief_opts(p):
    p.add_argument("--all", action="store_true", help="brief の行の予算を外して全コードを出す")
    p.add_argument("--code", help="brief でこのコードだけを全位置で出す（例 W2201）")
    p.add_argument("--max-lines", type=int, default=DEFAULT_MAX_LINES, help="brief の行の予算（既定 25）")


def _measure_parsers(sub):
    """計測系サブコマンド（設計アジャスト 2026-12-03: stats / scan / contract / catalog）。"""
    st = sub.add_parser("stats", help="セクション別統計（attacks の単一定義、B1/B2）")
    st.add_argument("file")
    st.add_argument("--json", action="store_true")
    sc = sub.add_parser("scan", help="独創性スキャン（参照全体との最長一致、B3）")
    sc.add_argument("file")
    sc.add_argument("--refs", required=True, help="参照ディレクトリ（再帰的に .song を読む）")
    sc.add_argument("--cache", help="参照音列のキャッシュ JSON（mtime で差分更新）")
    sc.add_argument("--json", action="store_true")
    ct = sub.add_parser("contract", help="作曲契約の検査（A1–A5）")
    ct.add_argument("file")
    ct.add_argument("--cluster", help="クラスタ宣言 JSON（governing / contrast のファイルリスト）")
    ct.add_argument("--refs", help="クラスタのファイルを探す参照ディレクトリ")
    ct.add_argument("--theme", help="主題の音名列（空白区切り）")
    cg = sub.add_parser("catalog", help="カタログ生成（E1）")
    cg.add_argument("dir")
    cg.add_argument("--out", required=True, help="catalog-tags 形式 JSON の出力先（既存があれば tags を引き継ぐ）")
    cg.add_argument("--stats-out", help="統計 CSV の出力先")


def _run_measure(a) -> int:
    if a.cmd == "catalog":
        from .catalog import write_catalog
        n = write_catalog(a.dir, a.out, a.stats_out)
        print(f"{n} 件を {a.out} に書きました")
        return 0
    text = open(a.file, encoding="utf-8").read()
    pr = parse_song(text)
    if a.cmd == "stats":
        from .stats import compute_stats, format_stats
        stt = compute_stats(pr.score)
        print(json.dumps(stt, ensure_ascii=False, indent=1) if a.json else format_stats(stt))
        return 0
    if a.cmd == "scan":
        from .scan import format_scan, scan_against
        res = scan_against(pr.score, a.refs, self_path=a.file, cache_path=a.cache)
        print(json.dumps(res, ensure_ascii=False, indent=1, default=str) if a.json else format_scan(res))
        return 0
    if a.cmd == "contract":
        from .contract import check_contract, format_contract
        findings = check_contract(pr.score, a.cluster, a.refs, a.theme)
        print(format_contract(findings))
        return 1 if any(f["level"] == "WARN" for f in findings) else 0
    return 2


def _material_parsers(sub):
    lb = sub.add_parser("library", help="図形・トピック・動機の種を引く（v0.9）")
    g = lb.add_mutually_exclusive_group()
    g.add_argument("--figures", action="store_true")
    g.add_argument("--topics", action="store_true")
    g.add_argument("--seeds", action="store_true")
    lb.add_argument("--for", dest="role", default="", help="役割（theme・S・D など）で引く")
    lb.add_argument("--query", default="")
    lb.add_argument("--figure", help="1つの図形の目録と楽譜を全部出す")
    lb.add_argument("--topic", help="1つのトピックの署名を全部出す")
    cd = sub.add_parser("card", help="動機カード（v0.9）")
    cd.add_argument("file")
    cd.add_argument("--section")
    cd.add_argument("--bars", help="セクションの中の小節の範囲（例 1-8）")
    cd.add_argument("--voice")
    cd.add_argument("--json", action="store_true")
    vr = sub.add_parser("variants", help="バリエーションの候補と比較の表（v0.9）")
    vr.add_argument("file")
    vr.add_argument("--section", required=True, help="セクション id か ALL（トラックが書かれたすべてのセクション）")
    vr.add_argument("--track", required=True)
    vr.add_argument("--op", action="append", required=True)
    vr.add_argument("--out")
    vr.add_argument("--json", action="store_true")
    cb = sub.add_parser("calibrate", help="実曲コーパスから閾値を校正する（v0.9）")
    cb.add_argument("--profile-out", help="校正したプロファイルの上書きを書き出すパス")
    cb.add_argument("--rebuild", action="store_true", help="コーパスの記録を計測し直してから校正する（書き換えはしない）")
    cb.add_argument("--json", action="store_true")
    cp = sub.add_parser("corpus", help="コーパスの一覧と記録（v0.9）")
    cp.add_argument("--rebuild", action="store_true", help="記録を計測し直して書き換える")


def _optional(module):
    """Import an optional add-on package or exit with a clear message."""
    import importlib
    try:
        return importlib.import_module(module, __package__)
    except ImportError:
        print(f"{module} は任意の追加パッケージです。"
              "コア配布には含まれていません。", file=sys.stderr)
        raise SystemExit(2)


def _run_material(a) -> int:
    if a.cmd == "library":
        _lib = _optional('.library')
        load_figures, load_seeds, load_topics, search = (
            _lib.load_figures, _lib.load_seeds, _lib.load_topics, _lib.search)
        if a.figure:
            f = load_figures().get(a.figure)
            if f is None:
                print(f"図形 {a.figure} はありません", file=sys.stderr)
                return 1
            print(f["text"])
            return 0
        if a.topic:
            t = load_topics().get(a.topic)
            if t is None:
                print(f"トピック {a.topic} はありません", file=sys.stderr)
                return 1
            print(json.dumps(t, ensure_ascii=False, indent=1))
            return 0
        if a.seeds:
            print(json.dumps(load_seeds(), ensure_ascii=False, indent=1))
            return 0
        kind = "topic" if a.topics else "figure"
        for x in search(a.query, a.role, kind):
            if kind == "figure":
                print(f"{x['name']:<24} {x['family'] or '':<12} {x['meter'] or '':<5} 用途: {'、'.join(x['function'])}"
                      f" ／ 合わない: {'、'.join(x['not_for'])}")
            else:
                print(f"{x['id']:<18} {x['name'] or '':<14} {','.join(x['meters'] or [])}  合う: {','.join(x['fits'] or [])}"
                      f"  合わない: {','.join(x['not_for'] or [])}")
        return 0
    if a.cmd == "card":
        from .motifcard import card_for_section, format_card
        pr = parse_song(open(a.file, encoding="utf-8").read())
        if not pr.ok:
            print("楽譜にエラーがあります（dryrun で確かめてください）", file=sys.stderr)
            return 1
        plan = pr.score.plan or {}
        if a.section:
            sids = [a.section]
        else:
            seen, sids = set(), []
            for ps in plan.get("sections") or []:
                if ps.get("role") in ("theme", "subordinate") and ps["role"] not in seen:
                    seen.add(ps["role"])
                    sids.append(ps["id"])
            sids = sids or [pr.score.sections[0].id]
        bars = tuple(int(x) for x in a.bars.split("-")) if a.bars else None
        cards = [card_for_section(pr.score, plan, sid, a.voice, bars) for sid in sids]
        if a.json:
            print(json.dumps(cards, ensure_ascii=False, indent=1, default=str))
        else:
            for sid, c in zip(sids, cards):
                print(format_card(c, f"{os.path.basename(a.file)} {sid}（{c.get('voice')}）") + "\n")
        return 0
    if a.cmd == "variants":
        from .variants import compare_table, make_variants
        text = open(a.file, encoding="utf-8").read()
        name = os.path.splitext(os.path.basename(a.file))[0]
        rows = make_variants(text, [a.section], a.track, a.op, a.out, name)
        print(json.dumps(rows, ensure_ascii=False, indent=1, default=str) if a.json else compare_table(rows))
        return 0 if all("error" not in r for r in rows) else 1
    if a.cmd == "calibrate":
        rebuild_records = _optional('.corpus').rebuild_records
        _cal = _optional('.corpus.calibrate')
        calibrate, profile_overlay, table = (
            _cal.calibrate, _cal.profile_overlay, _cal.table)
        res = calibrate(rebuild_records(write=False) if a.rebuild else None)
        if a.json:
            print(json.dumps(res, ensure_ascii=False, indent=1))
        else:
            print(table(res))
        if a.profile_out:
            with open(a.profile_out, "w", encoding="utf-8") as fh:
                json.dump(profile_overlay(res), fh, ensure_ascii=False, indent=1)
        return 0
    if a.cmd == "corpus":
        _corpus = _optional('.corpus')
        load_manifest, rebuild_records = _corpus.load_manifest, _corpus.rebuild_records
        recs = rebuild_records(write=a.rebuild)
        man = {e["id"]: e for e in load_manifest().get("pieces", [])}
        for r in recs:
            e = man.get(r["id"], {})
            lh = r["lh"]
            print(f"{r['id']}: {e.get('work')}（{e.get('license')}）{r['bars']}小節 {r['meter']}  左手 onset 型 "
                  f"{lh['onset_types']}種・最頻 {lh['top_share']:.0%}・実効数 {lh['effective_types']:.2f}  "
                  f"右手の印の無い最長 {r['rh_articulation']['longest_unmarked_run']}小節")
        return 0
    return 2


def main(argv=None):
    ap = argparse.ArgumentParser(prog="song16")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ("dryrun", "brief"):
        d = sub.add_parser(cmd)
        d.add_argument("file")
        d.add_argument("--out")
        d.add_argument("--level", choices=["full", "basic", "off"])
        d.add_argument("--plan", help="PlanIR の JSON（lint 仕様 §12）")
        d.add_argument("--perf", help="演奏層のプロファイル（neutral / classical_early / romantic / pop_legacy / generic）")
        d.add_argument("--json", dest="json_path", help="dry-run の JSON の全体をこのファイルに書き出す")
        _add_brief_opts(d)
        if cmd == "dryrun":
            d.add_argument("--feedback", action="store_true", help="住人向けフィードバック文だけを表示")
            d.add_argument("--full", action="store_true", help="従来の JSON の全体を標準出力に出す（v0.7 までの既定）")
    x = sub.add_parser("musicxml")
    x.add_argument("file")
    x.add_argument("-o", "--output", required=True)
    mi = sub.add_parser("midi")
    mi.add_argument("file")
    mi.add_argument("-o", "--output", required=True)
    mi.add_argument("--mode", choices=["score", "render", "perf"], default="score",
                    help="score=テンポイベント付き（既定） render=BPM120 に秒を焼き込み perf=演奏層（song-1.7）")
    mi.add_argument("--perf", help="--mode perf のプロファイル（省略時は楽譜の既定）")
    _material_parsers(sub)
    _measure_parsers(sub)
    a = ap.parse_args(argv)
    if a.cmd in ("stats", "scan", "contract", "catalog"):
        return _run_measure(a)
    if a.cmd in ("library", "card", "variants", "calibrate", "corpus"):
        return _run_material(a)
    text = open(a.file, encoding="utf-8").read()
    if a.cmd in ("dryrun", "brief"):
        name = os.path.splitext(os.path.basename(a.file))[0]
        plan = None
        if a.plan:
            with open(a.plan, encoding="utf-8") as fh:
                plan = json.load(fh)
        res = dry_run(text, a.out, name, a.level, plan, a.perf)
        if a.json_path:
            with open(a.json_path, "w", encoding="utf-8") as fh:
                json.dump(res, fh, ensure_ascii=False, indent=1)
        if a.cmd == "dryrun" and a.full:
            print(json.dumps(res, ensure_ascii=False, indent=1))
        elif a.cmd == "dryrun" and a.feedback:
            for sid, t in res["lint"]["feedback_text"].items():
                print(t + "\n")
        else:
            print(format_brief(res, os.path.basename(a.file), max_lines=a.max_lines, all_lines=a.all, code=a.code))
        return 0 if res["ok"] else 1
    pr = parse_song(text)
    if not pr.ok:
        for dg in pr.diags:
            print(json.dumps(dg.to_dict(), ensure_ascii=False), file=sys.stderr)
        return 1
    if a.cmd == "midi":
        if a.mode == "perf":
            from .performance import compile_performance, write_perf_midi
            write_perf_midi(compile_performance(pr, a.perf), pr.score, a.output)
            return 0
        write_midi(pr.score, a.output, a.mode)
        return 0
    write_musicxml(pr.score, a.output, os.path.splitext(a.output)[0] + ".map.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
