# song16

A verifiable score notation for humans and AI: a strict text DSL for
music, a lint validator that checks bar arithmetic, harmony, voice
leading and playability, and exporters to MIDI and MusicXML.
Zero runtime dependencies; Python 3.11+.

```sh
pip install song16
song16 dryrun samples/bach-bwv849-prelude.song
song16 midi samples/bach-bwv849-prelude.song --out bwv849.mid
```

Commands: `dryrun` / `brief` (validate and summarize), `midi`,
`musicxml`, `stats`, `card`, `variants`, `contract`, `catalog`,
`scan`. The `library` / `corpus` / `calibrate` commands need optional
add-on packages that are not part of the core distribution.

Status: pre-alpha. Apache-2.0.
