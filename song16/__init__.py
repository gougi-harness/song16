"""song-1.6 段0 実装（パーサ・IR・MusicXML／MIDI 書き出し・lint S1–S3）。"""
from .parser import parse_song, ParseResult  # noqa: F401
from .dryrun import dry_run  # noqa: F401

__version__ = "0.7.0"
