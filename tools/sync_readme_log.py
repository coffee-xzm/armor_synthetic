#!/usr/bin/env python3
"""Sync the latest `###` section of docs/log.md into README.md.

GitHub does not render dynamic includes, so README.md stores a static copy
between HTML marker comments. Run this script (or let the GitHub Actions
workflow run it on push) to refresh that copy.
"""

from __future__ import annotations

import argparse
import posixpath
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG_PATH = ROOT / "docs" / "log.md"
README_PATH = ROOT / "README.md"
BEGIN_MARKER = "<!-- BEGIN_LATEST_LOG -->"
END_MARKER = "<!-- END_LATEST_LOG -->"
LOCAL_FILE_PREFIX = "file:///home/coffee/armor_learning/"


def extract_latest_section(markdown: str) -> str:
    """Return the last `### ` section of the log (without trailing `---`)."""
    lines = markdown.splitlines()
    starts = [i for i, line in enumerate(lines) if re.match(r"^###\s+", line)]
    if not starts:
        raise ValueError(f"No '### ' section found in {LOG_PATH}")
    section: list[str] = [lines[starts[-1]]]
    for line in lines[starts[-1] + 1:]:
        if re.match(r"^#{1,3}\s+", line):
            break
        section.append(line)
    while section and not section[-1].strip():
        section.pop()
    while section and re.fullmatch(r"[-*_]{3,}\s*", section[-1]):
        section.pop()
        while section and not section[-1].strip():
            section.pop()
    return "\n".join(section)


def demote_headings(section: str) -> str:
    """Demote headings by one level so the section nests under '## current state'."""
    return re.sub(r"^(#{2,5})(\s)", r"#\1\2", section, flags=re.MULTILINE)


def rewrite_link(target: str) -> str:
    """Make links inside docs/log.md work when rendered from repository root."""
    if target.startswith(LOCAL_FILE_PREFIX):
        return target[len(LOCAL_FILE_PREFIX):]
    if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", target) or target.startswith(("/", "#")):
        return target
    path, sep, anchor = target.partition("#")
    resolved = posixpath.normpath(posixpath.join("docs", path))
    return resolved + sep + anchor


def rewrite_links(section: str) -> str:
    def replace(match: re.Match[str]) -> str:
        return match.group(1) + rewrite_link(match.group(2)) + match.group(3)

    return re.sub(r"(!?\[[^\]]*\]\()([^)\s]+)(\))", replace, section)


def render_section() -> str:
    section = extract_latest_section(LOG_PATH.read_text(encoding="utf-8"))
    section = demote_headings(section)
    return rewrite_links(section).strip()


def sync(check_only: bool = False) -> bool:
    readme = README_PATH.read_text(encoding="utf-8")
    if BEGIN_MARKER not in readme or END_MARKER not in readme:
        raise ValueError(
            f"{README_PATH} must contain {BEGIN_MARKER} and {END_MARKER} markers"
        )
    pattern = re.compile(
        re.escape(BEGIN_MARKER) + r".*?" + re.escape(END_MARKER), re.DOTALL
    )
    replacement = f"{BEGIN_MARKER}\n\n{render_section()}\n\n{END_MARKER}"
    updated = pattern.sub(lambda _: replacement, readme, count=1)
    changed = updated != readme
    if check_only:
        return not changed
    if changed:
        README_PATH.write_text(updated, encoding="utf-8")
    return changed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit non-zero if README.md is out of date instead of writing it.",
    )
    args = parser.parse_args()
    if args.check:
        up_to_date = sync(check_only=True)
        if not up_to_date:
            print("README.md is out of date; run python3 tools/sync_readme_log.py")
            return 1
        print("README.md is up to date")
        return 0
    changed = sync()
    print("README.md updated" if changed else "README.md already up to date")
    return 0


if __name__ == "__main__":
    sys.exit(main())
