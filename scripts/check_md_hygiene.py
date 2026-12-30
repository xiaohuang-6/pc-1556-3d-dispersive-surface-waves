"""Hygiene checker: balanced $/$$, zero leaked internal paths, zero > ```math,
zero .pyc files, and optional issue-draft 18-header structural verification.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _guard  # noqa: E402,F401

ROOT = Path(__file__).resolve().parent.parent
LEAK_PATTERNS = [
    re.compile(r"/pscratch/"),
    re.compile(r"/global/homes/"),
    re.compile(r"answer_keys"),
    re.compile(r"/\.gemini/"),
    re.compile(r"/\.codex/"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"gho_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
]


def check_math_delimiters(text: str, name: str) -> list[str]:
    errs: list[str] = []
    # Strip fenced code blocks and inline code spans
    stripped = re.sub(r"```.*?```", "", text, flags=re.S)
    stripped = re.sub(r"`[^`\n]*`", "", stripped)
    # Count $$ (must be even)
    dd = len(re.findall(r"(?<!\\)\$\$", stripped))
    if dd % 2 != 0:
        errs.append(f"{name}: unbalanced $$ count={dd}")
    # Remove $$ blocks and count bare $ (must be even)
    no_dd = re.sub(r"(?<!\\)\$\$.*?(?<!\\)\$\$", "", stripped, flags=re.S)
    sd = len(re.findall(r"(?<!\\)\$", no_dd))
    if sd % 2 != 0:
        errs.append(f"{name}: unbalanced $ count={sd}")
    if "> ```math" in text:
        errs.append(f"{name}: forbidden '> ```math' block")
    return errs


def check_repo() -> int:
    errs: list[str] = []
    pyc_count = 0
    leak_hits = 0
    for p in sorted(ROOT.rglob("*")):
        rel = p.relative_to(ROOT)
        if ".git" in rel.parts:
            continue
        if p.suffix == ".pyc" or "__pycache__" in rel.parts:
            pyc_count += 1
        if not p.is_file():
            continue
        if rel.as_posix() == "cpp/crosscheck":
            continue
        if p.suffix in (".md", ".py", ".sh", ".json", ".jsonl", ".cpp", ".sbatch"):
            txt = p.read_text(encoding="utf-8", errors="replace")
            if p.name != "check_md_hygiene.py":
                for pat in LEAK_PATTERNS:
                    if pat.search(txt):
                        leak_hits += 1
                        errs.append(f"{rel}: leak pattern {pat.pattern}")
            if p.suffix == ".md":
                errs.extend(check_math_delimiters(txt, rel.as_posix()))
    if pyc_count != 0:
        errs.append(f"PYC_COUNT={pyc_count} != 0")
    print(f"PYC_COUNT={pyc_count}")
    print(f"LEAK_HITS={leak_hits}")
    if errs:
        for e in errs:
            sys.stderr.write(f"HYGIENE ERROR: {e}\n")
        return 1
    print("HYGIENE OK")
    return 0


def check_issue_body(path: Path) -> int:
    txt = path.read_text(encoding="utf-8")
    errs = check_math_delimiters(txt, path.name)
    h3 = re.findall(r"^### .*$", txt, flags=re.M)
    h4 = re.findall(r"^#### .*$", txt, flags=re.M)
    if len(h3) != 18:
        errs.append(f"{path.name}: expected 18 '### ' headers, got {len(h3)}: {h3}")
    if h4:
        errs.append(f"{path.name}: forbidden '#### ' headers: {h4}")
    if re.search(r"^\s+### ", txt, flags=re.M):
        errs.append(f"{path.name}: nested '### ' header detected")
    for pat in LEAK_PATTERNS:
        if pat.search(txt):
            errs.append(f"{path.name}: leak pattern {pat.pattern}")
    if errs:
        for e in errs:
            sys.stderr.write(f"ISSUE BODY ERROR: {e}\n")
        return 1
    print(f"ISSUE BODY OK: {len(h3)} top-level ### headers, balanced math, zero leaks")
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--issue":
        raise SystemExit(check_issue_body(Path(sys.argv[2])))
    raise SystemExit(check_repo())
