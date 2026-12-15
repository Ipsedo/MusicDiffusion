"""Numeric summary of a training run read from MLflow.

Usage: analyze_run.py RUN [--tracking-uri URI] [--prev RUN]
                      [--output-dir DIR] [--save-every N]
                      [--at STEP] [--half-width N] [--windows N] [--json]
"""

import argparse
import json
import sys
from typing import Any

import md_run


def print_context(context: dict[str, Any]) -> None:
    state = "running" if context["running"] else "stopped"
    print(
        f"launch {context['launch']}  last write {context['last_write']}  "
        f"{state} (mlflow: {context['mlflow_status']})"
    )
    print(
        f"last step {context['last_step']}  {context['hours']} h  "
        f"{md_run.fmt(context['steps_per_hour'])} steps/h"
    )
    if context["homonyms"] > 1:
        print(
            f"! {context['homonyms']} MLflow runs share this name: "
            "the most recent one is read"
        )
    commit = context["commit_at_launch"]
    if commit:
        print(
            f"commit at launch ({context['commit_source']}): "
            f"{commit['hash']} {commit['subject']}"
        )
    else:
        print("commit at launch: unknown")
    for other in context["commits_during_run"]:
        mark = "  may hold the run's code" if other["maybe_run_code"] else ""
        print(
            f"  +{other['minutes_after_launch']} min {other['hash']} "
            f"{other['subject']}{mark}"
        )
    effective = context["effective_commit"]
    if effective and effective != commit:
        print(f"estimated effective commit: {effective['hash']}")


def print_summary(result: dict[str, Any]) -> None:
    print(f"# {result['run']}  ({result['run_id']})")
    print_context(result["context"])
    print("\nparams")
    for key, value in sorted(result["params"].items()):
        print(f"  {key} = {value}")
    for key, metric in result["metrics"].items():
        print(f"\n{key}  ({metric['points']} points)")
        print(
            md_run.table(
                ["from", "to", "n", "mean", "sd"],
                [
                    [r["from"], r["to"], r["n"], r["mean"], r["sd"]]
                    for r in metric["windows"]
                ],
            )
        )
        lowest = metric["lowest_window"]
        if lowest:
            print(
                f"lowest window: {md_run.fmt(lowest['mean'])} on steps "
                f"[{lowest['from']}, {lowest['to']})"
            )
        if metric["trend"]:
            print(f"last third: {metric['trend']['verdict']}")
    print("\nsignals")
    for line in result["signals"] or ["none"]:
        print(f"  {line}")


def print_diff(run: md_run.Run, previous: md_run.Run) -> dict[str, Any]:
    params = md_run.params_diff(previous, run)
    code = md_run.code_diff(previous, run)
    print(f"\nagainst {previous.name}")
    print("params differing")
    for key, (old, new) in params.items():
        print(f"  {key}: {old} -> {new}")
    if not params:
        print("  none logged (not every CLI option is logged)")
    if code:
        print(f"code {code['from']}..{code['to']}")
        for line in code["log"]:
            print(f"  {line}")
        for name, (added, removed) in code["files"].items():
            print(f"  {name}  +{added} -{removed}")
        if not code["files"]:
            print("  no substantive change in the sources")
    return {"params": params, "code": code}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", help="MLflow run name or id")
    parser.add_argument("--tracking-uri")
    parser.add_argument("--prev", help="reference run, for the differences")
    parser.add_argument("--output-dir", help="the run's --output-dir")
    parser.add_argument("--save-every", type=int)
    parser.add_argument("--at", type=int, help="cross-read around this step")
    parser.add_argument("--half-width", type=int, default=2000)
    parser.add_argument("--windows", type=int, default=10)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    run = md_run.load_run(args.run, args.tracking_uri)

    if args.at is not None:
        cross = {
            key: md_run.at_step(points, args.at, args.half_width)
            for key, points in run.metrics.items()
        }
        if args.json:
            print(json.dumps(cross, indent=1))
            return 0
        for key, rows in cross.items():
            print(f"\n{key} around step {args.at}")
            print(
                md_run.table(
                    ["from", "to", "n", "mean", "sd"],
                    [
                        [r["from"], r["to"], r["n"], r["mean"], r["sd"]]
                        for r in rows
                    ],
                )
            )
        return 0

    result = md_run.summary(run, args.windows)
    if args.output_dir:
        result["saves"] = md_run.saves(args.output_dir, args.save_every)
    previous = (
        md_run.load_run(args.prev, args.tracking_uri) if args.prev else None
    )
    if args.json:
        if previous:
            result["against"] = {
                "run": previous.name,
                "params": md_run.params_diff(previous, run),
                "code": md_run.code_diff(previous, run),
            }
        print(json.dumps(result, indent=1))
        return 0
    print_summary(result)
    for save in result.get("saves", []):
        print(
            f"  save {save['save']}  step {md_run.fmt(save['step'])}  "
            f"written {save['written']}"
        )
    if previous:
        print_diff(run, previous)
    return 0


if __name__ == "__main__":
    sys.exit(main())
