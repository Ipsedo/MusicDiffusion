import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import compare_runs  # noqa: E402
import md_run  # noqa: E402

LAUNCH = datetime(2031, 1, 1, 12, 0, 0)


def make_run(
    name: str, series: list[float], params: dict[str, str]
) -> md_run.Run:
    start = LAUNCH.timestamp()
    return md_run.Run(
        run_id=f"id-{name}",
        name=name,
        status="FINISHED",
        launch=LAUNCH,
        params=params,
        tags={},
        metrics={
            "loss": [(step, v, start + step) for step, v in enumerate(series)]
        },
    )


def test_equal_step_points_stop_at_the_least_advanced_run() -> None:
    runs = [
        make_run("ref", [1.0] * 1001, {}),
        make_run("b", [1.0] * 401, {}),
    ]
    assert compare_runs.equal_step_points(runs, 4) == [100, 200, 300, 400]


def test_comparison_reads_each_run_in_the_same_window() -> None:
    ref = make_run("ref", [1.0] * 400, {"batch_size": "12"})
    run = make_run("b", [1.0] * 200 + [3.0] * 200, {"batch_size": "12"})
    result = compare_runs.compare([ref, run], None, 2, 50, "host")
    rows = result["at_equal_step"]["loss"]
    assert [row["step"] for row in rows] == [200, 399]
    assert rows[0]["runs"]["ref"]["mean"] == 1.0
    assert rows[0]["runs"]["b"]["mean"] == 2.0
    assert rows[1]["runs"]["b"]["mean"] == 3.0
    assert result["same_step_unit"] is True
    assert result["differences"][0]["params"] == {}


def test_a_different_batch_size_is_flagged_as_another_step_unit() -> None:
    ref = make_run("ref", [1.0] * 10, {"batch_size": "12"})
    run = make_run("b", [1.0] * 10, {"batch_size": "24"})
    result = compare_runs.compare([ref, run], ["loss", "kl"], 2, 2, "host")
    assert result["same_step_unit"] is False
    assert result["differences"][0]["params"] == {"batch_size": ("12", "24")}
    assert result["runs"][1]["missing_metrics"] == ["kl"]
    assert result["runs"][0]["analysis"] == "no archive folder"
