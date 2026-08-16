#!/usr/bin/env python3
"""Run lightweight integrity checks for the crDRP-Bench code repository."""

from __future__ import annotations

import csv
import hashlib
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TABLE_DIR = ROOT / "out" / "tables"
TABLE_MANIFEST = TABLE_DIR / "table_manifest.csv"

CORE_FILES = (
    ".github/workflows/validate.yml",
    ".gitattributes",
    ".gitignore",
    "README.md",
    "CITATION.cff",
    "DATA_DICTIONARY.md",
    "DATA_SOURCES.md",
    "ENVIRONMENT.md",
    "requirements.txt",
    "data/README.md",
    "out/tables/README.md",
    "out/tables/table_manifest.csv",
    "scripts/README.md",
    "src/io_utils.py",
    "src/nature_style.py",
    "tools/verify_repository.py",
    "assets/pipeline_overview.png",
    "assets/benchmark_summary.png",
)

TABLES = (
    "tbl_11_metabric_bplasma_stratified.csv",
    "tbl_11_tcga_bplasma_by_subtype.csv",
    "tbl_11_tcga_bplasma_KM.csv",
    "tbl_12_compartment_by_subtype.csv",
    "tbl_12_immune_hotcold_classification.csv",
)

TEXT_SUFFIXES = {".md", ".py", ".r", ".sh", ".ps1", ".yml", ".yaml", ".cff", ".txt", ".csv"}
CODE_SUFFIXES = {".py", ".r", ".sh", ".ps1"}
UNWANTED_BINARY_SUFFIXES = {".docx", ".pptx", ".pdf"}


class Checks:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.passes = 0

    def ok(self, message: str) -> None:
        self.passes += 1
        print(f"OK     {message}")

    def error(self, message: str) -> None:
        self.errors.append(message)
        print(f"ERROR  {message}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def csv_rows(path: Path) -> int:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        next(reader)
        return sum(1 for _ in reader)


def check_core_files(checks: Checks) -> None:
    absent = [name for name in CORE_FILES if not (ROOT / name).is_file()]
    if absent:
        checks.error("core files not found: " + ", ".join(absent))
    else:
        checks.ok(f"core file inventory ({len(CORE_FILES)} files)")

    empty = [name for name in CORE_FILES if (ROOT / name).is_file() and (ROOT / name).stat().st_size == 0]
    if empty:
        checks.error("empty core files: " + ", ".join(empty))
    else:
        checks.ok("core files are non-empty")


def check_sources(checks: Checks) -> None:
    source_files = [
        path
        for folder in (ROOT / "scripts", ROOT / "src", ROOT / "tools")
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in CODE_SUFFIXES
    ]
    if len(source_files) >= 35:
        checks.ok(f"source inventory ({len(source_files)} files)")
    else:
        checks.error(f"source inventory is unexpectedly small ({len(source_files)} files)")

    local_path_hits: list[str] = []
    secret_hits: list[str] = []
    local_patterns = (
        re.compile(r"[A-Za-z]:[\\/]Users[\\/]"),
        re.compile(r"/(?:Users|home|groups)/"),
        re.compile(r"OneDrive\s+-\s+"),
    )
    secret_patterns = (
        re.compile(r"AKIA[0-9A-Z]{16}"),
        re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
        re.compile(r"(?i)(?:api[_-]?key|access[_-]?token|secret)\s*=\s*['\"][^'\"]{8,}['\"]"),
    )
    for path in source_files:
        if path.resolve() == Path(__file__).resolve():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        relative = path.relative_to(ROOT).as_posix()
        if any(pattern.search(text) for pattern in local_patterns):
            local_path_hits.append(relative)
        if any(pattern.search(text) for pattern in secret_patterns):
            secret_hits.append(relative)

    if local_path_hits:
        checks.error("local absolute paths in source: " + ", ".join(sorted(local_path_hits)))
    else:
        checks.ok("source files use portable paths")

    if secret_hits:
        checks.error("possible credentials in source: " + ", ".join(sorted(secret_hits)))
    else:
        checks.ok("no obvious credentials in source")


def check_tables(checks: Checks) -> None:
    if not TABLE_MANIFEST.is_file():
        checks.error("table manifest not found")
        return

    with TABLE_MANIFEST.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != len(TABLES):
        checks.error(f"table manifest has {len(rows)} rows; expected {len(TABLES)}")
        return

    seen: set[str] = set()
    problems: list[str] = []
    for row in rows:
        relative_text = row.get("relative_path", "").strip().replace("\\", "/")
        relative = Path(relative_text)
        if not relative_text or relative.is_absolute() or ".." in relative.parts:
            problems.append(f"unsafe path: {relative_text or '<blank>'}")
            continue
        if relative_text in seen:
            problems.append(f"duplicate path: {relative_text}")
            continue
        seen.add(relative_text)
        path = ROOT / relative
        if not path.is_file():
            problems.append(f"file not found: {relative_text}")
            continue
        if path.name not in TABLES:
            problems.append(f"unexpected table: {relative_text}")
        if path.stat().st_size != int(row["bytes"]):
            problems.append(f"byte-size mismatch: {relative_text}")
        if csv_rows(path) != int(row["rows"]):
            problems.append(f"row-count mismatch: {relative_text}")
        if sha256(path) != row["sha256"].strip().lower():
            problems.append(f"checksum mismatch: {relative_text}")

    expected_paths = {f"out/tables/{name}" for name in TABLES}
    if seen != expected_paths:
        problems.append("table manifest paths do not match the committed CSV set")

    if problems:
        checks.error("table integrity: " + "; ".join(problems))
    else:
        checks.ok("five committed tables match row counts and checksums")


def check_links(checks: Checks) -> None:
    pattern = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    broken: list[str] = []
    for path in ROOT.rglob("*.md"):
        text = path.read_text(encoding="utf-8", errors="replace")
        for value in pattern.findall(text):
            target = value.strip().split("#", 1)[0]
            if not target or re.match(r"^(?:https?://|mailto:)", target, re.I):
                continue
            resolved = (path.parent / target).resolve()
            if not resolved.exists():
                broken.append(f"{path.relative_to(ROOT).as_posix()} -> {value}")
    if broken:
        checks.error("broken local links: " + ", ".join(broken))
    else:
        checks.ok("local Markdown links resolve")


def check_repository_hygiene(checks: Checks) -> None:
    unwanted_binary = [
        path.relative_to(ROOT).as_posix()
        for path in ROOT.rglob("*")
        if path.is_file() and path.suffix.lower() in UNWANTED_BINARY_SUFFIXES
    ]
    if unwanted_binary:
        checks.error("unwanted document binaries: " + ", ".join(unwanted_binary))
    else:
        checks.ok("no document or slide binaries")

    cache_names = {"__pycache__", ".pytest_cache"}
    stale = [
        path.relative_to(ROOT).as_posix()
        for path in ROOT.rglob("*")
        if path.name in cache_names or path.suffix.lower() in {".tmp", ".bak", ".log"}
    ]
    if stale:
        checks.error("temporary or cache artifacts: " + ", ".join(stale))
    else:
        checks.ok("no temporary or cache artifacts")


def main() -> int:
    checks = Checks()
    check_core_files(checks)
    check_sources(checks)
    check_tables(checks)
    check_links(checks)
    check_repository_hygiene(checks)

    print()
    if checks.errors:
        print(f"PROJECT CHECKS: ISSUES FOUND ({len(checks.errors)})")
        return 1
    print(f"PROJECT CHECKS: PASS ({checks.passes} checks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
