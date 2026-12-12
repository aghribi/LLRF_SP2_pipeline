#!/usr/bin/env python3
"""
Check report/sections/*.tex for hand-typed numbers and lost prose.

1. Every numeral in typeset text must come from a \\Metric... macro or be
   listed on its line by an allowlist comment naming the exact numbers it
   covers and why:
       ... k=5 folds ...  % MANUAL[5]: cross-validation folds, code constant
   Several numbers: % MANUAL[770;2109]: reason. A number not in the list is
   reported, so one marker cannot hide a second number on the same line.
2. Text after an unescaped % is a LaTeX comment and is never typeset. A
   trailing comment holding text commands (\\Metric..., \\texttt{, \\emph{)
   is reported as prose lost behind a comment. Whole-line comments are
   left alone (deliberately commented-out text).
3. A manifest generated before the last commit of its source notebook is
   reported (reran the notebook, forgot to regenerate, or the reverse).

Run manually or through `make sync` in report/:
    python report/code/check_no_hand_typed_numbers.py

Exits non-zero on any finding of kind 1 or 2.
"""

import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SECTIONS_DIR = REPO_ROOT / "report" / "sections"
MANIFEST_DIR = REPO_ROOT / "analysis" / "results_manifest"
NOTEBOOK_DIR = REPO_ROOT / "analysis" / "notebooks"
GENERATED_MACROS = SECTIONS_DIR / "_generated_macros.tex"

NUMBER_RE = re.compile(r"(?<![A-Za-z\\])\d+\.?\d*")
# The first % not escaped as \%.
COMMENT_RE = re.compile(r"(?<!\\)%")
MANUAL_RE = re.compile(r"MANUAL(?:\[([^\]]*)\])?:")
# Commands whose arguments are not prose numbers.
STRUCTURAL_COMMAND_RE = re.compile(
    r"\\(?:label|ref|cite|includegraphics|input|cref|underreview)\b"
    r"(?:\[[^\]]*\])?\{[^}]*\}"
)
LOST_PROSE_RE = re.compile(r"\\(?:Metric[A-Za-z]+|text[a-z]+\{|emph\{)")


def split_comment(line):
    """Return (typeset text, comment text) of one source line."""
    m = COMMENT_RE.search(line)
    if not m:
        return line, ""
    return line[:m.start()], line[m.end():]


def check_file(tex_path):
    """Return (bare numbers, lost-prose lines) of one .tex file."""
    numbers, lost = [], []
    for lineno, line in enumerate(tex_path.read_text().splitlines(), 1):
        body, comment = split_comment(line)
        marker = MANUAL_RE.search(comment)
        allowed = set()
        if marker:
            allowed = {x.strip() for x in (marker.group(1) or "").split(";")
                       if x.strip()}
        if body.strip() and LOST_PROSE_RE.search(comment):
            lost.append((lineno, comment.strip()))
        scannable = STRUCTURAL_COMMAND_RE.sub("", body)
        for m in NUMBER_RE.finditer(scannable):
            if m.group() not in allowed:
                numbers.append((lineno, body.strip(), m.group()))
    return numbers, lost


def check_sections():
    """Map each section file to its findings."""
    findings = {}
    for tex_path in sorted(SECTIONS_DIR.glob("*.tex")):
        if tex_path == GENERATED_MACROS:
            continue
        numbers, lost = check_file(tex_path)
        if numbers or lost:
            findings[tex_path] = (numbers, lost)
    return findings


def last_commit_time(path):
    """Unix time of the last commit touching path, or None."""
    out = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "log", "-1", "--format=%ct", "--",
         str(path)], capture_output=True, text=True,
        check=False).stdout.strip()
    return int(out) if out else None


def check_stale_manifests():
    """Manifests generated before the last commit of their notebook."""
    stale = []
    for mf in sorted(MANIFEST_DIR.glob("*.yaml")):
        manifest = yaml.safe_load(mf.read_text())
        phase = manifest.get("phase", mf.stem)
        candidates = (
            list(NOTEBOOK_DIR.glob(f"{phase}*.ipynb"))
            + list(NOTEBOOK_DIR.glob(f"{phase.split('_')[0]}_*.ipynb")))
        if not candidates:
            continue
        committed = last_commit_time(candidates[0])
        try:
            generated = datetime.fromisoformat(
                str(manifest.get("generated_at"))).timestamp()
        except ValueError:
            continue
        if committed and generated < committed:
            stale.append((mf, candidates[0]))
    return stale


def main():
    findings = check_sections()
    for tex_path, (numbers, lost) in findings.items():
        print(f"\n{tex_path.relative_to(REPO_ROOT)}:")
        for lineno, comment in lost:
            print(f"  L{lineno}: PROSE AFTER %: {comment[:100]}")
        for lineno, line, number in numbers:
            print(f"  L{lineno}: '{number}' in: {line[:100]}")
    if not findings:
        print("No hand-typed numbers or lost prose in "
              "report/sections/*.tex.")

    stale = check_stale_manifests()
    if stale:
        print("\nWARNING: manifest generated before the last commit of its "
              "notebook:")
        for mf, nb_path in stale:
            print(f"  {mf.relative_to(REPO_ROOT)}  "
                  f"(notebook {nb_path.relative_to(REPO_ROOT)})")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
