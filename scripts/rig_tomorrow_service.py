"""Schedule one local morning audit of the existing practice service."""

import argparse
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from rig_practice_service import _quoted, snapshot, systemctl

from rigai.compiler import default_rigc_bin
from rigai.rigtrain import autonomy

MARKER = "# Managed by RigAI rig_tomorrow_service.py"


def units(when, folder, rigc, pulse, root):
    name = "rigai-tomorrow-" + when.strftime("%Y%m%d-%H%M")
    service = f"""{MARKER}
[Unit]
Description=Audit the frozen RigAI practice window
ConditionPathExists=!{folder}/report.json
StartLimitIntervalSec=6h
StartLimitBurst=24

[Service]
Type=oneshot
ExecStart={_quoted(sys.executable)} -I {_quoted(folder / "audit.pyz")} close --rigc {_quoted(rigc)} --state {_quoted(root)} --match {_quoted(folder)}
Environment={_quoted("PATH=" + str(pulse.parent) + ":/usr/local/bin:/usr/bin:/bin")}
Environment=CUDA_VISIBLE_DEVICES=
Restart=no
RestartForceExitStatus=75
RestartSec=10min
Nice=15
IOSchedulingClass=idle
MemoryMax=768M
TasksMax=64
TimeoutStartSec=20min
NoNewPrivileges=yes
UMask=0077
"""
    timer = f"""{MARKER}
[Unit]
Description=One morning RigTomorrow comparison

[Timer]
OnCalendar={when:%Y-%m-%d %H:%M}:00
Persistent=true
AccuracySec=30s
Unit={name}.service

[Install]
WantedBy=timers.target
"""
    return name, service, timer


def manage(command, when, rigc, *, exclude=()):
    root = autonomy.home()
    folder = root.parent / "tomorrow" / when.strftime("%Y%m%d-%H%M")
    config = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "systemd/user"
    config.mkdir(exist_ok=True, parents=True)
    pulse = shutil.which("pulse")
    name, service, timer = units(when, folder, rigc.resolve(), Path(pulse or "pulse"), root)
    paths = [config / (name + suffix) for suffix in (".service", ".timer")]
    for path in paths:
        if path.exists() and not path.read_text().startswith(MARKER + "\n"):
            raise ValueError(f"Unmanaged unit {path}")
    if command == "remove":
        if paths[1].exists():
            systemctl("disable", "--now", paths[1].name)
        if paths[0].exists():
            systemctl("stop", paths[0].name)
        for path in paths:
            path.unlink(missing_ok=True)
        systemctl("daemon-reload")
        return
    if not pulse or not os.access(rigc, os.X_OK) or when <= datetime.now():
        raise ValueError("Need pulse, an executable rigc and a future local time")
    systemctl("is-active", "--quiet", "rigai-practice.timer")
    if folder.exists() or any(p.exists() for p in paths):
        raise FileExistsError("Use a new time to preserve the existing match")
    bundle = folder / "audit.pyz"
    autonomy._atomic(bundle, snapshot("rig_tomorrow.py"))
    subprocess.run(
        [
            sys.executable,
            "-I",
            str(bundle),
            "freeze",
            "--rigc",
            str(rigc.resolve()),
            "--match",
            str(folder),
            "--state",
            str(root),
            *(a for path in exclude for a in ("--exclude", str(path.resolve()))),
        ],
        check=True,
    )
    for path, body in zip(paths, (service, timer), strict=True):
        autonomy._atomic(path, body.encode())
    systemctl("daemon-reload")
    systemctl("enable", "--now", paths[1].name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("install", "remove"))
    parser.add_argument("--at", required=True, type=lambda s: datetime.strptime(s, "%Y-%m-%d %H:%M"))
    parser.add_argument("--rigc", type=Path, default=default_rigc_bin())
    parser.add_argument("--exclude", type=Path, action="append", default=[])
    args = parser.parse_args()
    manage(args.command, args.at, args.rigc, exclude=args.exclude)
