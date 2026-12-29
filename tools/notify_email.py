#!/usr/bin/env python3
"""Minimal stdlib SMTP email notifier.

Credentials and recipient address are loaded from environment variables or a
gitignored env file (default: `.notify.env` in the repo root, or
`~/.config/armor_learning/notify.env`). No email addresses or secrets are
stored in this file.
"""

from __future__ import annotations

import argparse
import mimetypes
import os
import smtplib
import ssl
import sys
from email.message import EmailMessage
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENV_FILES = (
    REPO_ROOT / ".notify.env",
    Path.home() / ".config" / "armor_learning" / "notify.env",
)


def _parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip()
        if len(v) >= 2 and ((v[0] == v[-1] == '"') or (v[0] == v[-1] == "'")):
            v = v[1:-1]
        values[k] = v
    return values


def load_config(env_file: str | Path | None = None) -> dict[str, str]:
    cfg: dict[str, str] = {}
    candidates = [Path(env_file)] if env_file else list(DEFAULT_ENV_FILES)
    for p in candidates:
        if p.is_file():
            cfg.update(_parse_env_file(p))
            break
    # Explicit environment variables override file values.
    for key in (
        "NOTIFY_EMAIL_TO",
        "SMTP_HOST",
        "SMTP_PORT",
        "SMTP_SSL",
        "SMTP_USER",
        "SMTP_PASS",
        "SMTP_FROM",
    ):
        env_val = os.environ.get(key)
        if env_val is not None and env_val != "":
            cfg[key] = env_val
    return cfg


def is_configured(cfg: dict[str, str]) -> bool:
    return bool(cfg.get("NOTIFY_EMAIL_TO") and cfg.get("SMTP_USER") and cfg.get("SMTP_PASS"))


def send_email(
    subject: str,
    body: str,
    *,
    attachments: list[str | Path] | None = None,
    env_file: str | Path | None = None,
    dry_run: bool = False,
    quiet_if_unconfigured: bool = False,
) -> bool:
    cfg = load_config(env_file)
    to_addr = cfg.get("NOTIFY_EMAIL_TO", "").strip()
    smtp_host = cfg.get("SMTP_HOST", "smtp.qq.com").strip()
    smtp_port = int(cfg.get("SMTP_PORT", "465").strip() or "465")
    use_ssl = cfg.get("SMTP_SSL", "1").strip().lower() not in ("0", "false", "no")
    smtp_user = cfg.get("SMTP_USER", "").strip()
    smtp_pass = cfg.get("SMTP_PASS", "").strip()
    from_addr = cfg.get("SMTP_FROM", smtp_user).strip() or smtp_user

    missing = [
        name
        for name, val in (
            ("NOTIFY_EMAIL_TO", to_addr),
            ("SMTP_USER", smtp_user),
            ("SMTP_PASS", smtp_pass),
        )
        if not val
    ]
    if missing:
        msg = f"[notify_email] Not configured (missing: {', '.join(missing)})."
        if quiet_if_unconfigured:
            print(msg + " Skipping email.")
            return False
        raise RuntimeError(msg)

    email_msg = EmailMessage()
    email_msg["Subject"] = subject
    email_msg["From"] = from_addr
    email_msg["To"] = to_addr
    email_msg.set_content(body)

    for att in attachments or []:
        p = Path(att)
        if not p.is_file():
            print(f"[notify_email] WARN: attachment not found: {p}", file=sys.stderr)
            continue
        mime_type, _ = mimetypes.guess_type(str(p))
        if mime_type:
            maintype, subtype = mime_type.split("/", 1)
        else:
            maintype, subtype = "application", "octet-stream"
        email_msg.add_attachment(
            p.read_bytes(),
            maintype=maintype,
            subtype=subtype,
            filename=p.name,
        )

    if dry_run:
        print(
            f"[notify_email] DRY RUN via {smtp_host}:{smtp_port} "
            f"(ssl={use_ssl}) -> recipient configured (len={len(to_addr)}), subject={subject!r}"
        )
        return True

    context = ssl.create_default_context()
    if use_ssl:
        with smtplib.SMTP_SSL(smtp_host, smtp_port, context=context, timeout=20) as server:
            server.login(smtp_user, smtp_pass)
            server.send_message(email_msg)
    else:
        with smtplib.SMTP(smtp_host, smtp_port, timeout=20) as server:
            server.ehlo()
            server.starttls(context=context)
            server.ehlo()
            server.login(smtp_user, smtp_pass)
            server.send_message(email_msg)

    print(f"[notify_email] Sent email: {subject!r}")
    return True


def main() -> int:
    p = argparse.ArgumentParser(description="Send notification email via SMTP (config from gitignored env file).")
    p.add_argument("--subject", required=True, help="Email subject")
    p.add_argument("--body", default="", help="Email plain-text body")
    p.add_argument("--body-file", default="", help="Read email body from file")
    p.add_argument("--attach", nargs="*", default=[], help="Optional attachment paths")
    p.add_argument("--env-file", default="", help="Optional path to env config file")
    p.add_argument("--dry-run", action="store_true", help="Validate config without connecting to SMTP")
    p.add_argument(
        "--quiet-if-unconfigured",
        action="store_true",
        help="Exit 0 with warning if SMTP config is incomplete",
    )
    args = p.parse_args()

    body = args.body
    if args.body_file:
        body = Path(args.body_file).read_text(encoding="utf-8")

    try:
        send_email(
            subject=args.subject,
            body=body,
            attachments=args.attach,
            env_file=args.env_file or None,
            dry_run=args.dry_run,
            quiet_if_unconfigured=args.quiet_if_unconfigured,
        )
    except Exception as exc:
        print(f"[notify_email] ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
