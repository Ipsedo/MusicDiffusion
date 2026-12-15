"""Comparative tables of several training runs read from MLflow.

Usage: compare_runs.py REF RUN [RUN ...] [--tracking-uri URI]
                       [--points N] [--half-width N] [--metrics a,b] [--json]
The reference comes first. Windows are centred on common steps.
"""

import argparse
import json
import socket
import sys
from pathlib import Path
from typing import Any

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "analyze-run" / "scripts")
)

import md_run  # noqa: E402

SEEN_KEYS = ("batch_size", "step_batch_size")


def per_step(run: md_run.Run) -> dict[str, int | None]:
    values: dict[str, int | None] = {}
    for key in SEEN_KEYS:
        raw = run.params.get(key)
        values[key] = int(raw) if raw and raw.isdigit() else None
    return values


def equal_step_points(runs: list[md_run.Run], nb: int) -> list[int]:
    reach = min(run.last_step for run in runs)
    if reach <= 0:
        return []
    return [round(reach * (i + 1) / nb) for i in range(nb)]


def at_equal_step(
    runs: list[md_run.Run], metric: str, steps: list[int], half_width: int
) -> list[dict[str, Any]]:
    rows = []
    for step in steps:
        cells = {}
        for run in runs:
            values = md_run.between(
                run.metrics.get(metric, []),
                step - half_width,
                step + half_width,
            )
            cells[run.name] = md_run.stats(values)
        rows.append({"step": step, "runs": cells})
    return rows


def analysis_state(run: md_run.Run, host: str) -> str:
    folder = md_run.knowledge_dir(run, host)
    if folder is None:
        return "no archive folder"
    analysis = folder / "analysis.md"
    if not analysis.exists():
        return "no analysis.md"
    if analysis.stat().st_mtime < run.last_write.timestamp():
        return "analysis.md older than the last metric"
    return "analysis.md up to date"


def compare(
    runs: list[md_run.Run],
    metrics: list[str] | None,
    nb_points: int,
    half_width: int,
    host: str,
) -> dict[str, Any]:
    reference = runs[0]
    for run in runs:
        md_run.build_context(run)
    keys = metrics or sorted({k for run in runs for k in run.metrics})
    steps = equal_step_points(runs, nb_points)
    return {
        "runs": [
            {
                "run": run.name,
                "context": run.context,
                "per_step": per_step(run),
                "missing_metrics": [k for k in keys if k not in run.metrics],
                "analysis": analysis_state(run, host),
                "signals": md_run.signals(run),
            }
            for run in runs
        ],
        "same_step_unit": all(
            per_step(run) == per_step(reference) for run in runs
        ),
        "differences": [
            {
                "run": run.name,
                "params": md_run.params_diff(reference, run),
                "code": md_run.code_diff(reference, run),
            }
            for run in runs[1:]
        ],
        "at_equal_step": {
            key: at_equal_step(runs, key, steps, half_width) for key in keys
        },
    }


def print_report(result: dict[str, Any]) -> None:
    names = [r["run"] for r in result["runs"]]
    print("runs (reference first)")
    for run in result["runs"]:
        context = run["context"]
        commit = context["effective_commit"]
        state = "running" if context["running"] else "stopped"
        print(
            f"  {run['run']}: {state}, step {context['last_step']}, "
            f"{md_run.fmt(context['steps_per_hour'])} steps/h, commit "
            f"{commit['hash'] if commit else 'unknown'}, {run['analysis']}"
        )
        for key in run["missing_metrics"]:
            print(f"    ! no metric {key}")
        for line in run["signals"]:
            print(f"    signal: {line}")
    if not result["same_step_unit"]:
        print(
            "! batch_size or step_batch_size differ: a step is not the same "
            "amount of data, equal step is not equal training"
        )
    for diff in result["differences"]:
        print(f"\n{names[0]} -> {diff['run']}")
        for key, (old, new) in diff["params"].items():
            print(f"  param {key}: {old} -> {new}")
        code = diff["code"]
        for line in code.get("log", []):
            print(f"  commit {line}")
        for name, (added, removed) in code.get("files", {}).items():
            print(f"  file {name}  +{added} -{removed}")
        changes = len(diff["params"]) + len(code.get("files", {}))
        if changes > 1:
            print(f"  ! {changes} differences: confounded")
    for key, rows in result["at_equal_step"].items():
        print(f"\n{key} at equal step (mean ± sd, n)")
        body = [
            [row["step"]]
            + [
                (
                    f"{md_run.fmt(cell['mean'])} ± {md_run.fmt(cell['sd'])} "
                    f"({cell['n']})"
                )
                for cell in (row["runs"][name] for name in names)
            ]
            for row in rows
        ]
        print(md_run.table(["step"] + names, body))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", help="reference first")
    parser.add_argument("--tracking-uri")
    parser.add_argument("--points", type=int, default=8)
    parser.add_argument("--half-width", type=int, default=2000)
    parser.add_argument("--metrics", help="comma-separated metric names")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if len(args.runs) < 2:
        parser.error("at least two runs, the reference first")
    runs = [md_run.load_run(name, args.tracking_uri) for name in args.runs]
    result = compare(
        runs,
        args.metrics.split(",") if args.metrics else None,
        args.points,
        args.half_width,
        socket.gethostname(),
    )
    if args.json:
        print(json.dumps(result, indent=1))
    else:
        print_report(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
