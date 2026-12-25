import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("dashcheck", ROOT / "tools" / "dashcheck.py")
dashcheck = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dashcheck)


def test_flags_both_dashes_with_line_numbers(tmp_path: Path):
    p = tmp_path / "doc.md"
    p.write_text("fine - hyphen\nbad " + chr(0x2014) + "\nalso " + chr(0x2013) + " bad\n")
    hits = dashcheck.scan(p)
    assert hits == [f"{p}:2: U+2014", f"{p}:3: U+2013"]


def test_clean_file_and_exit_codes(tmp_path: Path):
    clean = tmp_path / "ok.py"
    clean.write_text("x = 1  # plain hyphen - only\n")
    dirty = tmp_path / "no.txt"
    dirty.write_text(chr(0x2014))
    assert dashcheck.scan(clean) == []
    assert dashcheck.main([str(clean)]) == 0
    assert dashcheck.main([str(clean), str(dirty)]) == 1


def test_binary_files_are_skipped(tmp_path: Path):
    image = tmp_path / "hero.gif"
    image.write_bytes(b"GIF89a\x00\x01" + chr(0x2013).encode() + b"\x00")
    assert dashcheck.scan(image) == []
