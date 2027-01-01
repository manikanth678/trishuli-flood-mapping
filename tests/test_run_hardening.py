"""Offline synthetic tests for src/run.py restore/ZIP/from-stage/dirty-run guards."""
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.run import (_next_archive_dir, _validated_restore_entries, refuse_dirty, unzip_s1)
from src.safety import SafetyError

ROOT = Path(__file__).resolve().parents[1]


def test_restore_entries_validated_before_any_move(tmp_path):
    arc = tmp_path / "run_archive"; arc.mkdir()
    (arc / "outputs").mkdir()
    (arc / "outputs" / "a.json").write_text("{}", encoding="utf-8")
    (arc / "data__processed").mkdir()
    plans = _validated_restore_entries(arc)
    assert sorted("__".join(p) for _, p in plans) == ["data__processed", "outputs"]

    bad = tmp_path / "bad_archive"; bad.mkdir()
    (bad / "..__escape").write_text("x", encoding="utf-8")
    with pytest.raises(SafetyError):
        _validated_restore_entries(bad)
    empty = tmp_path / "empty_archive"; empty.mkdir()
    with pytest.raises(SafetyError):
        _validated_restore_entries(empty)


def _make_safe_zip(path: Path, stem: str, files: dict[str, bytes]):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in files.items():
            zf.writestr(name, data)


def test_unzip_s1_extracts_once_and_rejects_bad_or_incomplete(tmp_path):
    s1 = tmp_path / "s1"; (s1 / "pre").mkdir(parents=True)
    z = s1 / "pre" / "S1_TEST.SAFE.zip"
    _make_safe_zip(z, "S1_TEST.SAFE", {"S1_TEST.SAFE/manifest.safe": b"<safe/>"})
    unzip_s1(["pre"], s1_root=s1)
    assert (s1 / "pre" / "S1_TEST.SAFE" / "manifest.safe").read_bytes() == b"<safe/>"
    unzip_s1(["pre"], s1_root=s1)                      # idempotent when complete
    (s1 / "pre" / "S1_TEST.SAFE" / "manifest.safe").unlink()
    with pytest.raises(SystemExit, match="incomplete or corrupt"):
        unzip_s1(["pre"], s1_root=s1)

    # traversal ZIP is rejected before extraction
    s2 = tmp_path / "s2"; (s2 / "pre").mkdir(parents=True)
    with zipfile.ZipFile(s2 / "pre" / "EVIL.SAFE.zip", "w") as zf:
        zf.writestr("../escape.txt", b"x")
    with pytest.raises(SystemExit, match="ZIP rejected"):
        unzip_s1(["pre"], s1_root=s2)
    assert not (s2 / "escape.txt").exists()


def test_dirty_run_refusal_covers_profile_and_missing_run_json(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    a = SimpleNamespace(bbox="84.95,27.80,85.55,28.35", event_date="2026-08-26", profile="full", s1_source="snap")
    (tmp_path / "data" / "interim").mkdir(parents=True)
    with pytest.raises(SystemExit, match="holds data from a run without run.json"):
        refuse_dirty(a)
    (tmp_path / "data" / "interim").rmdir()
    (tmp_path / "run.json").write_text(json.dumps({"bbox": a.bbox, "event_date": a.event_date,
                                                   "s1_source": "snap", "profile": "fast"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="profile fast"):
        refuse_dirty(a)
    (tmp_path / "run.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(SystemExit, match="unreadable"):
        refuse_dirty(a)
    (tmp_path / "run.json").write_text(json.dumps({"bbox": a.bbox, "event_date": a.event_date,
                                                   "s1_source": "snap", "profile": "full"}), encoding="utf-8")
    refuse_dirty(a)                                     # matching run is accepted


def test_archive_dir_collision_safe(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    d1, d2 = _next_archive_dir(), _next_archive_dir()
    assert d1 != d2 and d1.is_dir() and d2.is_dir()


def test_cli_rejects_unknown_or_unresumable_from_stage_without_mutation(tmp_path):
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    r = subprocess.run([sys.executable, "-m", "src.run", "--bbox", "84.95,27.80,85.55,28.35",
                        "--event-date", "2026-08-26", "--from-stage", "bogus"],
                       cwd=tmp_path, env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "unknown --from-stage" in (r.stderr + r.stdout)
    assert not (tmp_path / "run.json").exists() and not (tmp_path / "runs").exists()
    r = subprocess.run([sys.executable, "-m", "src.run", "--bbox", "84.95,27.80,85.55,28.35",
                        "--event-date", "2026-08-26", "--from-stage", "detect"],
                       cwd=tmp_path, env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "cannot resume from detect" in (r.stderr + r.stdout)
    assert not (tmp_path / "run.json").exists() and not (tmp_path / "runs").exists()
