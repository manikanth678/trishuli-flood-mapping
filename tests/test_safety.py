"""Offline synthetic tests for src/safety.py: atomic writes, containment, ZIP guards, redaction."""
import json
import os
import stat
import zipfile
from pathlib import Path

import pytest

from src.safety import (SafetyError, atomic_write_json, atomic_write_text, extract_zip_safely,
                        extracted_matches_zip, is_within, map_archive_entry, redact_secrets,
                        sha256_json, validate_relative_parts, validate_zip)


def test_atomic_write_json_leaves_no_temp_files(tmp_path):
    p = tmp_path / "sub" / "a.json"
    atomic_write_json(p, {"b": 2, "a": 1})
    assert json.loads(p.read_text(encoding="utf-8")) == {"b": 2, "a": 1}
    assert [x.name for x in p.parent.iterdir()] == ["a.json"]
    atomic_write_text(p.with_suffix(".txt"), "hello")
    assert p.with_suffix(".txt").read_text(encoding="utf-8") == "hello"
    assert sha256_json({"a": 1, "b": 2}) == sha256_json({"b": 2, "a": 1})


def test_workspace_containment_and_relative_parts(tmp_path):
    root = tmp_path / "root"
    (root / "sub").mkdir(parents=True)
    assert is_within(root, root / "sub" / "x")
    assert not is_within(root, tmp_path / "outside")
    assert validate_relative_parts(["data", "processed"]) == ("data", "processed")
    for bad in ([".."], ["a", "."], [""], ["a/b"], ["C:", "x"], ["a\\b"], ["~user"]):
        with pytest.raises(SafetyError):
            validate_relative_parts(bad)


def test_map_archive_entry_allowlist_and_traversal():
    allowed = {("data", "processed"), ("outputs",)}
    assert map_archive_entry("data__processed", allowed) == ("data", "processed")
    assert map_archive_entry("outputs", allowed) == ("outputs",)
    for bad in ("../evil", "data__..__x", "unapproved", "data\\processed", "", "..", "C:__x"):
        with pytest.raises(SafetyError):
            map_archive_entry(bad, allowed)


def test_redact_secrets_masks_env_bearer_and_query_values(monkeypatch):
    monkeypatch.setenv("COPERNICUS_PASS", "hunter-secret-42")
    monkeypatch.setenv("MY_TOKEN", "tok_abcdef123456")
    s = "pass=hunter-secret-42 Authorization: Bearer abc.def.ghi https://x/?token=zzz&key=yyy"
    out = redact_secrets(s)
    for secret in ("hunter-secret-42", "abc.def.ghi", "zzz", "yyy"):
        assert secret not in out
    assert "[REDACTED]" in out


def _write_zip(path: Path, members: dict[str, bytes]):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in members.items():
            zf.writestr(name, data)


def test_zip_validation_rejects_traversal_absolute_symlink_and_bomb(tmp_path):
    p = tmp_path / "trav.zip"
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("../evil.txt", b"x")
    with pytest.raises(SafetyError, match="traversal"):
        validate_zip(p)

    p2 = tmp_path / "abs.zip"
    with zipfile.ZipFile(p2, "w") as zf:
        zf.writestr("/etc/passwd", b"x")
    with pytest.raises(SafetyError, match="absolute"):
        validate_zip(p2)

    p3 = tmp_path / "link.zip"
    with zipfile.ZipFile(p3, "w") as zf:
        info = zipfile.ZipInfo("link")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(info, b"target")
    with pytest.raises(SafetyError, match="symlink"):
        validate_zip(p3)

    p4 = tmp_path / "bomb.zip"
    _write_zip(p4, {"big.bin": b"0" * 200_000})
    with pytest.raises(SafetyError, match="ratio"):
        validate_zip(p4, ratio_min_bytes=1000, max_ratio=10)


def test_safe_extraction_success_and_existing_destination(tmp_path):
    z = tmp_path / "ok.zip"
    _write_zip(z, {"S1.SAFE/manifest.safe": b"<safe/>", "S1.SAFE/measurement/a.tif": b"12345"})
    dest = tmp_path / "S1.SAFE"
    extract_zip_safely(z, dest)
    assert (dest / "S1.SAFE" / "manifest.safe").read_text(encoding="utf-8") == "<safe/>"
    assert (dest / "S1.SAFE" / "measurement" / "a.tif").read_bytes() == b"12345"
    assert extracted_matches_zip(z, dest)
    with pytest.raises(FileExistsError):
        extract_zip_safely(z, dest)
    (dest / "S1.SAFE" / "measurement" / "a.tif").unlink()
    assert not extracted_matches_zip(z, dest)


def test_partial_extraction_leaves_no_destination_or_temp(tmp_path):
    z = tmp_path / "corrupt.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("a.txt", b"a" * 100)
        zf.writestr("z.txt", b"ZZZZZZZZZZ")
    raw = bytearray(z.read_bytes())
    idx = raw.rfind(b"ZZZZZZZZZZ")
    assert idx > 0
    raw[idx:idx + 10] = b"YYYYYYYYYY"            # CRC mismatch on the second member
    z.write_bytes(bytes(raw))
    dest = tmp_path / "out"
    with pytest.raises((SafetyError, zipfile.BadZipFile)):
        extract_zip_safely(z, dest)
    assert not dest.exists()
    assert not list(tmp_path.glob(".out.tmp-*"))
