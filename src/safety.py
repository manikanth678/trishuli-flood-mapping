"""Small, dependency-light safety helpers shared by the pipeline.

No network access and no project data are required to import this module.  The helpers cover:
  * atomic text/JSON writes (a crash cannot leave a half-written manifest),
  * SHA-256 file fingerprints,
  * workspace path validation and safe archive-restore path mapping,
  * bounded ZIP validation/extraction (traversal, symlink, bomb and partial-extraction guards),
  * best-effort secret redaction for log messages.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

# Conservative defaults for Sentinel-1 SAFE archives.  Callers may pass smaller limits in tests.
MAX_ZIP_MEMBERS = 5_000
MAX_ZIP_UNCOMPRESSED = 8_000_000_000
MAX_ZIP_RATIO = 200.0
ZIP_RATIO_MIN_BYTES = 1_000_000


class SafetyError(ValueError):
    """Raised when an untrusted path, archive or manifest fails validation."""


def sha256_file(path: os.PathLike | str, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk_size)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_json(obj) -> str:
    return sha256_text(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True))


def atomic_write_text(path: os.PathLike | str, text: str, encoding: str = "utf-8") -> Path:
    """Write *text* to a sibling temp file, fsync it, then replace the destination atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        finally:
            raise
    return path


def atomic_write_json(path: os.PathLike | str, obj, indent: int = 2) -> Path:
    return atomic_write_text(path, json.dumps(obj, indent=indent, ensure_ascii=False) + "\n")


def is_within(root: os.PathLike | str, target: os.PathLike | str) -> bool:
    """True when *target* resolves inside *root* (both are resolved first)."""
    try:
        Path(target).resolve().relative_to(Path(root).resolve())
        return True
    except ValueError:
        return False


def validate_relative_parts(parts: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    """Validate path components from an archive filename; reject traversal and absolute/drive paths."""
    if not parts:
        raise SafetyError("empty archive path")
    out = []
    for part in parts:
        if not isinstance(part, str) or part in ("", ".", ".."):
            raise SafetyError(f"unsafe archive path component: {part!r}")
        if "/" in part or "\\" in part or "\x00" in part:
            raise SafetyError(f"path separators are not allowed in archive path components: {part!r}")
        if re.match(r"^[A-Za-z]:", part) or part.startswith("~"):
            raise SafetyError(f"absolute or drive-qualified archive path component: {part!r}")
        out.append(part)
    return tuple(out)


def map_archive_entry(name: str, allowed_parts: set[tuple[str, ...]]) -> tuple[str, ...]:
    """Map a flat ``a__b`` archive entry to an approved relative path.

    Only entries whose reconstructed path is one of *allowed_parts* are accepted.  Nothing is moved until
    every entry has passed this check (see :func:`validate_restore_entries`).
    """
    if not name or "/" in name or "\\" in name or name in (".", "..") or "\x00" in name:
        raise SafetyError(f"unsafe archive entry name: {name!r}")
    parts = validate_relative_parts(name.split("__"))
    if parts not in allowed_parts:
        raise SafetyError(f"archive entry is not part of the approved run state: {name!r}")
    return parts


def _zip_entries(zf: zipfile.ZipFile, max_members: int, max_uncompressed: int,
                 max_ratio: float, ratio_min_bytes: int) -> list[zipfile.ZipInfo]:
    infos = zf.infolist()
    if len(infos) > max_members:
        raise SafetyError(f"archive has {len(infos)} members (limit {max_members})")
    seen: set[str] = set()
    total = 0
    for info in infos:
        name = info.filename
        if "\x00" in name:
            raise SafetyError("archive member contains NUL")
        if "\\" in name:
            raise SafetyError(f"archive member uses backslashes: {name!r}")
        if name.startswith("/") or re.match(r"^[A-Za-z]:", name):
            raise SafetyError(f"absolute archive member: {name!r}")
        rel = name.rstrip("/")
        parts = rel.split("/") if rel else []
        if any(p in ("", ".", "..") for p in parts):
            raise SafetyError(f"archive traversal member: {name!r}")
        if info.flag_bits & 0x1:
            raise SafetyError(f"encrypted archive member is not supported: {name!r}")
        mode = (info.external_attr >> 16) & 0xFFFF
        if mode and stat.S_ISLNK(mode):
            raise SafetyError(f"symlink archive member is not allowed: {name!r}")
        if not info.is_dir():
            if name in seen:
                raise SafetyError(f"duplicate archive member: {name!r}")
            seen.add(name)
            total += max(int(info.file_size), 0)
            if total > max_uncompressed:
                raise SafetyError(f"archive expands to {total} bytes (limit {max_uncompressed})")
            if (info.file_size > ratio_min_bytes and info.compress_size > 0
                    and info.file_size / info.compress_size > max_ratio):
                raise SafetyError(f"archive member compression ratio too high: {name!r}")
    return infos


def validate_zip(path: os.PathLike | str, *, max_members: int = MAX_ZIP_MEMBERS,
                 max_uncompressed: int = MAX_ZIP_UNCOMPRESSED, max_ratio: float = MAX_ZIP_RATIO,
                 ratio_min_bytes: int = ZIP_RATIO_MIN_BYTES, verify_crc: bool = False) -> list[zipfile.ZipInfo]:
    """Validate archive structure/limits and return its ZipInfo list.

    ``verify_crc=True`` also decompresses every member to check CRCs.  Use it for cached downloads before
    trusting an existing file; fresh extraction checks CRCs as it reads.
    """
    try:
        with zipfile.ZipFile(path) as zf:
            infos = _zip_entries(zf, max_members, max_uncompressed, max_ratio, ratio_min_bytes)
            if verify_crc:
                bad = zf.testzip()
                if bad is not None:
                    raise SafetyError(f"archive CRC failure in member {bad!r}")
            return infos
    except zipfile.BadZipFile as e:
        raise SafetyError(f"invalid ZIP archive: {e}") from e


def extract_zip_safely(zip_path: os.PathLike | str, dest: os.PathLike | str, *,
                       max_members: int = MAX_ZIP_MEMBERS, max_uncompressed: int = MAX_ZIP_UNCOMPRESSED,
                       max_ratio: float = MAX_ZIP_RATIO, ratio_min_bytes: int = ZIP_RATIO_MIN_BYTES) -> Path:
    """Validate and extract a ZIP into a temporary sibling, renaming to *dest* only after full success."""
    zip_path, dest = Path(zip_path), Path(dest)
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    infos = validate_zip(zip_path, max_members=max_members, max_uncompressed=max_uncompressed,
                         max_ratio=max_ratio, ratio_min_bytes=ratio_min_bytes, verify_crc=False)
    tmp = Path(tempfile.mkdtemp(prefix=f".{dest.name}.tmp-", dir=str(dest.parent)))
    try:
        with zipfile.ZipFile(zip_path) as zf:
            for info in infos:
                rel = PurePosixPath(info.filename.rstrip("/"))
                target = tmp.joinpath(*rel.parts)
                if not is_within(tmp, target):
                    raise SafetyError(f"archive member escapes destination: {info.filename!r}")
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                written = 0
                with zf.open(info, "r") as src, open(target, "wb") as out:
                    while True:
                        block = src.read(1 << 20)
                        if not block:
                            break
                        out.write(block)
                        written += len(block)
                if written != info.file_size:
                    raise SafetyError(f"short extraction for {info.filename!r}: {written} != {info.file_size}")
        os.replace(tmp, dest)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return dest


def extracted_matches_zip(zip_path: os.PathLike | str, dest: os.PathLike | str, *,
                          max_members: int = MAX_ZIP_MEMBERS, max_uncompressed: int = MAX_ZIP_UNCOMPRESSED,
                          max_ratio: float = MAX_ZIP_RATIO, ratio_min_bytes: int = ZIP_RATIO_MIN_BYTES) -> bool:
    """Return True only when every file member of a valid ZIP exists under *dest* at its declared size."""
    dest = Path(dest)
    if not dest.is_dir():
        return False
    infos = validate_zip(zip_path, max_members=max_members, max_uncompressed=max_uncompressed,
                         max_ratio=max_ratio, ratio_min_bytes=ratio_min_bytes, verify_crc=False)
    for info in infos:
        if info.is_dir():
            continue
        target = dest.joinpath(*PurePosixPath(info.filename).parts)
        try:
            if not is_within(dest, target) or not target.is_file() or target.stat().st_size != info.file_size:
                return False
        except OSError:
            return False
    return True


def redact_secrets(text: str, extra_values: tuple[str, ...] = ()) -> str:
    """Best-effort redaction of environment secrets, bearer headers and signed URL query values."""
    text = str(text)
    values = set(v for v in extra_values if isinstance(v, str) and len(v) >= 4)
    for key, val in os.environ.items():
        if val and len(val) >= 6 and re.search(r"(PASS|SECRET|TOKEN|KEY|CREDENTIAL|COPERNICUS_USER)", key, re.I):
            values.add(val)
    for val in sorted(values, key=len, reverse=True):
        text = text.replace(val, "[REDACTED]")
    text = re.sub(r"(?i)(Bearer\s+)[A-Za-z0-9._~+/=-]+", r"\1[REDACTED]", text)
    text = re.sub(r"(?i)([?&](?:token|access_token|key|api_key|signature|sig|password|credential)=)[^&\s]+",
                  r"\1[REDACTED]", text)
    return text
