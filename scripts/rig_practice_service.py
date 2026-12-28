"""Install or remove the local, low-priority user timer for Rig discovery."""

from __future__ import annotations

import argparse
import io
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

from rigai.compiler import default_rigc_bin
from rigai.rigtrain.autonomy import _atomic, home

NAME = "rigai-practice"
MARKER = "# Managed by RigAI rig_practice_service.py"
ROOT = Path(__file__).resolve().parents[1]


def snapshot(entry="rig_autonomy.py"):
    """Package a fixed copy. The scheduled job never executes a changing checkout."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.write(ROOT / "scripts" / entry, "__main__.py")
        for path in sorted((ROOT / "src/rigai").rglob("*.py")):
            z.write(path, path.relative_to(ROOT / "src"))
    return buf.getvalue()


def _quoted(path):
    value = str(path)
    if any(c in value for c in ("\n", "\r", '"', "\\", "$", "%")):
        raise ValueError(f"Unsupported systemd path {path!s}")
    return '"' + value + '"'


def units(bundle, rigc, pulse, root, *, name=NAME):
    subject = {"rigai-bank": "bank", "rigai-language": "language"}.get(name, "discovery")
    service = f"""{MARKER}
[Unit]
Description=RigAI local {subject} practice
ConditionPathExists=!{root}/paused

[Service]
Type=oneshot
ExecStart={_quoted(sys.executable)} -I {_quoted(bundle)} run --rigc {_quoted(rigc)} --state {_quoted(root)}
Environment={_quoted("PATH=" + str(pulse.parent) + ":/usr/local/bin:/usr/bin:/bin")}
Environment=CUDA_VISIBLE_DEVICES=
Nice=15
IOSchedulingClass=idle
MemoryMax=768M
TasksMax=64
TimeoutStartSec=5min
NoNewPrivileges=yes
UMask=0077
"""
    timer = f"""{MARKER}
[Unit]
Description=Practice Rig {subject} when the host is quiet

[Timer]
OnActiveSec=30min
OnUnitInactiveSec=30min
AccuracySec=1min
Unit={name}.service

[Install]
WantedBy=timers.target
"""
    return service, timer


def systemctl(*args):
    subprocess.run(["systemctl", "--user", *args], check=True)


def manage(command, rigc, *, bank=False, language=False):
    if language:
        from rigai.rigtrain import lex_practice

        name, entry, folder, root = "rigai-language", "rig_language.py", "language", lex_practice.home()
    elif bank:
        from rigai.rigtrain import bank_practice

        name, entry, folder, root = "rigai-bank", "rig_bank.py", "bank", bank_practice.home()
    else:
        name, entry, folder, root = NAME, "rig_autonomy.py", "autonomy", home()
    config = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "systemd/user"
    bundle = (
        Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
        / "rigai"
        / folder
        / "practice.pyz"
    )
    service = config / (name + ".service")
    timer = config / (name + ".timer")
    for path in (service, timer):
        if path.exists() and not path.read_text().startswith(MARKER + "\n"):
            raise ValueError(f"Refusing to overwrite an unrelated unit {path}")
    if command == "remove":
        if timer.exists():
            systemctl("disable", "--now", timer.name)
        if service.exists():
            systemctl("stop", service.name)
        service.unlink(missing_ok=True)
        timer.unlink(missing_ok=True)
        bundle.unlink(missing_ok=True)
        systemctl("daemon-reload")
        return
    pulse = shutil.which("pulse")
    if not pulse or not os.access(rigc, os.X_OK):
        raise ValueError("Both pulse and an executable Rig compiler are required")
    texts = units(bundle, rigc.resolve(), Path(pulse), root, name=name)
    if command == "refresh" and (
        not bundle.is_file() or service.read_text() != texts[0] or timer.read_text() != texts[1]
    ):
        raise ValueError("Refresh requires matching installed practice units")
    contents = snapshot(entry)
    with TemporaryDirectory() as temporary:
        candidate = Path(temporary) / "practice.pyz"
        candidate.write_bytes(contents)
        subprocess.run([sys.executable, "-I", str(candidate), "status", "--rigc", str(rigc)], check=True)
    _atomic(bundle, contents)
    if command == "refresh":
        return
    for path, body in zip((service, timer), texts, strict=True):
        _atomic(path, body.encode())
    systemctl("daemon-reload")
    systemctl("enable", "--now", timer.name)
    # A language initialized interactively has already run a cycle.
    if not language or not (root / "state.gz").exists():
        systemctl("start", "--no-block", service.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("install", "refresh", "remove"))
    parser.add_argument("--rigc", type=Path, default=default_rigc_bin())
    subject = parser.add_mutually_exclusive_group()
    subject.add_argument("--bank", action="store_true", help="Manage only RigBank practice")
    subject.add_argument("--language", action="store_true", help="Manage only macro language practice")
    args = parser.parse_args()
    manage(args.command, args.rigc, bank=args.bank, language=args.language)
