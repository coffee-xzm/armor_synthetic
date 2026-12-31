#!/usr/bin/env python3
"""Sync images and tables from the latest `##` section of docs/log.md into README.md.

GitHub does not render dynamic includes, so README.md stores a static copy
between HTML marker comments. Run this script (or let the local pre-commit
hook run it) to refresh that copy.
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


def extract_latest_section(markdown: str) -> tuple[str, list[tuple[str, str]]]:
    """Return the last `## ` heading and its `### ` subsections."""
    lines = markdown.splitlines()
    starts = [i for i, line in enumerate(lines) if re.match(r"^##\s+", line)]
    if not starts:
        raise ValueError(f"No '## ' section found in {LOG_PATH}")
    top_heading = lines[starts[-1]]
    subsections: list[tuple[str, str]] = []
    current_heading: str | None = None
    current_lines: list[str] = []
    for line in lines[starts[-1] + 1:]:
        if re.match(r"^##\s+", line):
            break
        if re.match(r"^###\s+", line):
            if current_heading is not None:
                subsections.append((current_heading, "\n".join(current_lines)))
            current_heading = line
            current_lines = []
        elif current_heading is not None:
            current_lines.append(line)
    if current_heading is not None:
        subsections.append((current_heading, "\n".join(current_lines)))
    return top_heading, subsections


def extract_images(text: str) -> list[str]:
    images: list[str] = []
    for line in text.splitlines():
        match = re.match(r"^\s*(?:[-*]\s+)?(!\[[^\]]*\]\([^)]+\))\s*$", line)
        if match:
            images.append(match.group(1))
    return images


def extract_tables(text: str) -> list[str]:
    lines = text.splitlines()
    tables: list[str] = []
    i = 0
    while i < len(lines):
        if not lines[i].lstrip().startswith("|"):
            i += 1
            continue
        table: list[str] = []
        while i < len(lines) and lines[i].lstrip().startswith("|"):
            table.append(lines[i].rstrip())
            i += 1
        if len(table) >= 2 and re.match(
            r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$", table[1]
        ):
            tables.append("\n".join(table))
    return tables


def demote(heading: str) -> str:
    return "#" + heading


def extract_latest_images_and_tables(markdown: str) -> str:
    top_heading, subsections = extract_latest_section(markdown)
    latest_images: tuple[str, list[str]] | None = None
    latest_tables: tuple[str, list[str]] | None = None
    for heading, content in subsections:
        images = extract_images(content)
        if images:
            latest_images = (heading, images)
        tables = extract_tables(content)
        if tables:
            latest_tables = (heading, tables)

    blocks = [demote(top_heading)]
    if latest_images is not None:
        heading, images = latest_images
        blocks.append(demote(heading))
        blocks.extend(images)
    if latest_tables is not None:
        heading, tables = latest_tables
        blocks.append(demote(heading))
        blocks.extend(tables)
    return "\n\n".join(blocks)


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
    markdown = LOG_PATH.read_text(encoding="utf-8")
    return rewrite_links(extract_latest_images_and_tables(markdown)).strip()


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
