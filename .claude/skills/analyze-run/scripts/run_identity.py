"""Create (once) and print the archive folder of a training run.

Usage: run_identity.py RUN [--tracking-uri URI] [--host HOST]
                       [--command "python -m music_diffusion model ..."]
Run it on the machine that trains, while the run is in progress: the launch
command and the uncommitted diff can only be captured then.
"""

import argparse
import shlex
import socket
import sys
from datetime import datetime
from pathlib import Path

import md_run

UNKNOWN = "unknown"


def running_command(run_name: str, proc: Path = Path("/proc")) -> str | None:
    for entry in proc.glob("[0-9]*/cmdline"):
        try:
            words = entry.read_bytes().decode(errors="replace").split("\0")
        except OSError:
            continue
        words = [w for w in words if w]
        if (
            any("music_diffusion" in w for w in words)
            and "train" in words
            and run_name in words
        ):
            return shlex.join(words)
    return None


def describe(commit: dict[str, str] | None) -> str:
    return f"`{commit['hash']}` — {commit['subject']}" if commit else UNKNOWN


def launch_diff(running: bool, folder: Path) -> str:
    if not running:
        return f"{UNKNOWN} (identity recorded after the run ended)"
    if not md_run.git("status", "--porcelain", "--", *md_run.SOURCE_PATHS):
        return "none (clean tree, run in progress)"
    patch = md_run.git("diff", "HEAD", "--", *md_run.SOURCE_PATHS)
    (folder / "launch.patch").write_text(patch + "\n")
    stamp = datetime.now().isoformat(sep=" ", timespec="seconds")
    return f"uncommitted — `launch.patch` captured {stamp}, run in progress"


def create(run: md_run.Run, host: str, imported: bool, command: str) -> Path:
    context = md_run.build_context(run)
    stamp = run.launch.strftime("%Y-%m-%d-%H-%M-%S")
    folder = md_run.KNOWLEDGE_RUNS / f"{stamp}_{host}_{md_run.slug(run.name)}"
    folder.mkdir(parents=True)
    candidates = [
        c for c in context["commits_during_run"] if c["maybe_run_code"]
    ]
    diff = UNKNOWN if imported else launch_diff(context["running"], folder)
    rows = [
        ("machine", host),
        ("launch", run.launch.isoformat(sep=" ", timespec="seconds")),
        ("mlflow run", f"`{run.name}` (`{run.run_id}`)"),
        ("command", f"`{command}`" if command != UNKNOWN else UNKNOWN),
        ("commit at launch", describe(context["commit_at_launch"])),
        (
            "commits ≤ 90 min after",
            ", ".join(f"`{c['hash']}`" for c in candidates) or "none",
        ),
        ("diff at launch", diff),
        ("dataset", f"`{run.params.get('input_dataset', UNKNOWN)}`"),
        ("raw data", f"MLflow store and output directory on {host}"),
    ]
    lines = [f"# {run.name}", "", "| | |", "|---|---|"]
    lines += [f"| {key} | {value} |" for key, value in rows]
    lines += ["", "## Established facts", "", ""]
    (folder / "run.md").write_text("\n".join(lines))
    return folder


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", help="MLflow run name or id")
    parser.add_argument("--tracking-uri")
    parser.add_argument("--host", help="the run was trained on another host")
    parser.add_argument("--command", help="the launch command, if not running")
    args = parser.parse_args(argv)
    run = md_run.load_run(args.run, args.tracking_uri)
    host = args.host or socket.gethostname()
    folder = md_run.knowledge_dir(run, host)
    if folder is None:
        command = args.command or running_command(run.name) or UNKNOWN
        folder = create(run, host, args.host is not None, command)
    print(folder.relative_to(md_run.REPO))
    return 0


if __name__ == "__main__":
    sys.exit(main())
