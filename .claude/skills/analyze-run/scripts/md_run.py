"""A MusicDiffusion training run, read from MLflow, and its numeric readings."""

import math
import re
import subprocess
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from statistics import mean, median, pstdev
from typing import Any

REPO = Path(
    subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=Path(__file__).resolve().parent,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
)
KNOWLEDGE_RUNS = REPO / ".claude" / "knowledge" / "runs"
EXPERIMENT = "music_diffusion"
SOURCE_PATHS = ["src", "pyproject.toml", "uv.lock"]

RUNNING_THRESHOLD_S = 15 * 60
UNCOMMITTED_WINDOW_S = 90 * 60
SPIKE_FACTOR = 10.0

# (step, value, unix time in seconds)
Point = tuple[int, float, float]


@dataclass
class Run:
    run_id: str
    name: str
    status: str
    launch: datetime
    params: dict[str, str]
    tags: dict[str, str]
    metrics: dict[str, list[Point]]
    homonyms: int = 1
    context: dict[str, Any] = field(default_factory=dict)

    @property
    def last_step(self) -> int:
        return max(
            (pts[-1][0] for pts in self.metrics.values() if pts), default=0
        )

    @property
    def last_write(self) -> datetime:
        stamps = [pts[-1][2] for pts in self.metrics.values() if pts]
        return datetime.fromtimestamp(max(stamps)) if stamps else self.launch


def slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-")


def git(*args: str, repo: Path | str = REPO) -> str:
    res = subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, check=False
    )
    return res.stdout.strip()


def load_run(arg: str, tracking_uri: str | None = None) -> Run:
    # mlflow is slow to import: only the loader pays for it
    from mlflow.exceptions import MlflowException
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        raise SystemExit(
            f"no experiment '{EXPERIMENT}' in this MLflow store: run from "
            "the directory the training was launched from, or pass "
            "--tracking-uri"
        )
    name = arg.replace("'", "\\'")
    found = list(
        client.search_runs(
            [experiment.experiment_id],
            filter_string=f"attributes.run_name = '{name}'",
            order_by=["attributes.start_time DESC"],
        )
    )
    if not found:
        try:
            found = [client.get_run(arg)]
        except MlflowException as error:
            raise SystemExit(f"no run named or identified '{arg}'") from error
    info, data = found[0].info, found[0].data
    metrics = {
        key: sorted(
            (m.step, float(m.value), m.timestamp / 1000.0)
            for m in client.get_metric_history(info.run_id, key)
        )
        for key in sorted(data.metrics)
    }
    return Run(
        run_id=info.run_id,
        name=info.run_name or arg,
        status=info.status,
        launch=datetime.fromtimestamp(info.start_time / 1000.0),
        params=dict(data.params),
        tags=dict(data.tags),
        metrics=metrics,
        homonyms=len(found),
    )


def knowledge_dir(run: Run, host: str) -> Path | None:
    matches = sorted(KNOWLEDGE_RUNS.glob(f"*_{host}_{slug(run.name)}"))
    return matches[0] if matches else None


def commit_info(ref: str) -> dict[str, str] | None:
    out = git("log", "-1", "--format=%h|%ci|%s", ref)
    if not out:
        return None
    short, date, subject = out.split("|", 2)
    return {"hash": short, "date": date, "subject": subject}


def commits_between(start: datetime, end: datetime) -> list[dict[str, Any]]:
    out = git(
        "log",
        f"--since={start.isoformat()}",
        f"--until={end.isoformat()}",
        "--reverse",
        "--format=%h|%ci|%s",
        "HEAD",
    )
    commits = []
    for line in out.splitlines():
        short, date, subject = line.split("|", 2)
        commits.append({"hash": short, "date": date, "subject": subject})
    return commits


def build_context(run: Run, now: datetime | None = None) -> dict[str, Any]:
    now = now or datetime.now()
    tagged = run.tags.get("mlflow.source.git.commit")
    at_launch = commit_info(tagged) if tagged else None
    if at_launch is None:
        before = git(
            "rev-list", "-1", f"--before={run.launch.isoformat()}", "HEAD"
        )
        at_launch = commit_info(before) if before else None
    after = commits_between(run.launch, run.last_write)
    for commit in after:
        date = datetime.fromisoformat(commit["date"]).replace(tzinfo=None)
        delta = (date - run.launch).total_seconds()
        commit["minutes_after_launch"] = round(delta / 60)
        commit["maybe_run_code"] = delta <= UNCOMMITTED_WINDOW_S
    candidates = [c for c in after if c["maybe_run_code"]]
    stamped = [pts for pts in run.metrics.values() if len(pts) > 1]
    hours = (
        max((pts[-1][2] - pts[0][2] for pts in stamped), default=0.0) / 3600
    )
    steps = max((pts[-1][0] - pts[0][0] for pts in stamped), default=0)
    idle = (now - run.last_write).total_seconds()
    run.context = {
        "launch": run.launch.isoformat(timespec="minutes"),
        "last_write": run.last_write.isoformat(timespec="minutes"),
        "running": idle < RUNNING_THRESHOLD_S,
        "mlflow_status": run.status,
        "hours": round(hours, 2),
        "last_step": run.last_step,
        "steps_per_hour": round(steps / hours) if hours > 0 else None,
        "commit_at_launch": at_launch,
        "commit_source": "mlflow tag" if tagged else "date of launch",
        "effective_commit": candidates[-1] if candidates else at_launch,
        "commits_during_run": after,
        "homonyms": run.homonyms,
    }
    return run.context


def _trivial(line: str) -> bool:
    body = line[1:].strip()
    return not body or body.startswith("#")


def substantive_diff(
    a: str, b: str, paths: list[str] | None = None
) -> dict[str, Any]:
    out = git(
        "diff",
        "-w",
        "--ignore-blank-lines",
        "-U0",
        "--no-color",
        a,
        b,
        "--",
        *(paths or SOURCE_PATHS),
    )
    files: dict[str, list[int]] = {}
    current = None
    for line in out.splitlines():
        if line.startswith("diff --git"):
            current = line.split(" b/", 1)[1]
            files[current] = [0, 0]
        elif current is None or line.startswith(("+++", "---")):
            continue
        elif line.startswith("+") and not _trivial(line):
            files[current][0] += 1
        elif line.startswith("-") and not _trivial(line):
            files[current][1] += 1
    changed = {f: c for f, c in files.items() if c[0] or c[1]}
    return {
        "files": changed,
        "comment_only_files": len(files) - len(changed),
    }


def code_diff(run_a: Run, run_b: Run) -> dict[str, Any]:
    commit_a = (run_a.context or build_context(run_a))["effective_commit"]
    commit_b = (run_b.context or build_context(run_b))["effective_commit"]
    if not commit_a or not commit_b:
        return {}
    start, end = commit_a["hash"], commit_b["hash"]
    log = git("log", "--reverse", "--format=%h %ci %s", f"{start}..{end}")
    return {
        "from": start,
        "to": end,
        "log": log.splitlines(),
        **substantive_diff(start, end),
    }


def params_diff(run_a: Run, run_b: Run) -> dict[str, tuple[Any, Any]]:
    keys = sorted(set(run_a.params) | set(run_b.params))
    return {
        k: (run_a.params.get(k), run_b.params.get(k))
        for k in keys
        if run_a.params.get(k) != run_b.params.get(k)
    }


def stats(values: list[float]) -> dict[str, Any]:
    finite = [v for v in values if math.isfinite(v)]
    if not finite:
        return {"n": 0, "mean": None, "sd": None}
    return {"n": len(finite), "mean": mean(finite), "sd": pstdev(finite)}


def between(points: list[Point], start: int, end: int) -> list[float]:
    return [v for s, v, _ in points if start <= s < end]


def windows(points: list[Point], nb: int = 10) -> list[dict[str, Any]]:
    if not points:
        return []
    first, last = points[0][0], points[-1][0] + 1
    width = max(1, math.ceil((last - first) / nb))
    rows = []
    for start in range(first, last, width):
        end = min(start + width, last)
        rows.append(
            {"from": start, "to": end, **stats(between(points, start, end))}
        )
    return rows


def at_step(
    points: list[Point], step: int, half_width: int, nb: int = 5
) -> list[dict[str, Any]]:
    width = 2 * half_width
    first = step - half_width - (nb // 2) * width
    rows = []
    for index in range(nb):
        start = first + index * width
        rows.append(
            {
                "from": start,
                "to": start + width,
                **stats(between(points, start, start + width)),
            }
        )
    return rows


def trend(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    rows = [r for r in rows if r["n"]]
    if len(rows) < 3:
        return None
    reference, last = rows[(2 * len(rows)) // 3 - 1], rows[-1]
    gap = last["mean"] - reference["mean"]
    error = math.sqrt(
        last["sd"] ** 2 / last["n"] + reference["sd"] ** 2 / reference["n"]
    )
    if abs(gap) <= 2 * error:
        verdict = "flat"
    else:
        verdict = "rising" if gap > 0 else "falling"
    return {
        "verdict": verdict,
        "gap": gap,
        "standard_error": error,
        "reference": [reference["from"], reference["to"]],
        "last": [last["from"], last["to"]],
    }


def signals(run: Run) -> list[str]:
    found = []
    for key, points in run.metrics.items():
        bad = [(s, v) for s, v, _ in points if not math.isfinite(v)]
        if bad:
            found.append(
                f"{key}: {len(bad)} non-finite values, first at step "
                f"{bad[0][0]}"
            )
        values = [v for _, v, _ in points if math.isfinite(v)]
        if len(values) < 10:
            continue
        center = median(values)
        spikes = [
            (s, v)
            for s, v, _ in points
            if math.isfinite(v) and center > 0 and v > SPIKE_FACTOR * center
        ]
        if spikes:
            found.append(
                f"{key}: {len(spikes)} values over {SPIKE_FACTOR:g} x median "
                f"({center:.4g}), first at step {spikes[0][0]}, "
                f"last at step {spikes[-1][0]}"
            )
        direction = trend(windows(points))
        if direction and direction["verdict"] == "rising":
            found.append(
                f"{key}: rising over the last third "
                f"(+{direction['gap']:.4g}, "
                f"se {direction['standard_error']:.2g})"
            )
    return found


def saves(
    output_dir: Path | str, save_every: int | None
) -> list[dict[str, Any]]:
    pattern = re.compile(r"^denoiser_ema_(\d+)\.pt$")
    found = []
    for path in Path(output_dir).iterdir():
        match = pattern.match(path.name)
        if match:
            index = int(match.group(1))
            found.append(
                {
                    "save": index,
                    "step": (
                        (index + 1) * save_every - 1 if save_every else None
                    ),
                    "written": datetime.fromtimestamp(
                        path.stat().st_mtime
                    ).isoformat(timespec="minutes"),
                }
            )
    return sorted(found, key=lambda s: s["save"])


def summary(run: Run, nb_windows: int = 10) -> dict[str, Any]:
    context = run.context or build_context(run)
    per_metric = {}
    for key, points in run.metrics.items():
        rows = windows(points, nb_windows)
        filled = [r for r in rows if r["n"]]
        per_metric[key] = {
            "points": len(points),
            "windows": rows,
            "lowest_window": (
                min(filled, key=lambda r: r["mean"]) if filled else None
            ),
            "trend": trend(rows),
        }
    return {
        "run": run.name,
        "run_id": run.run_id,
        "context": context,
        "params": run.params,
        "metrics": per_metric,
        "signals": signals(run),
    }


def fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def table(header: list[str], rows: list[list[Any]]) -> str:
    cells = [header] + [[fmt(c) for c in row] for row in rows]
    widths = [max(len(r[i]) for r in cells) for i in range(len(header))]
    return "\n".join(
        "  ".join(c.rjust(w) for c, w in zip(row, widths)) for row in cells
    )
