import math
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import analyze_run  # noqa: E402
import md_run  # noqa: E402
import run_identity  # noqa: E402

LAUNCH = datetime(2031, 1, 1, 12, 0, 0)


def make_run(
    name: str,
    values: dict[str, list[float]],
    params: dict[str, str] | None = None,
    seconds_per_step: float = 1.0,
) -> md_run.Run:
    start = LAUNCH.timestamp()
    return md_run.Run(
        run_id=f"id-{name}",
        name=name,
        status="FINISHED",
        launch=LAUNCH,
        params=params or {},
        tags={},
        metrics={
            key: [
                (step, value, start + step * seconds_per_step)
                for step, value in enumerate(series)
            ]
            for key, series in values.items()
        },
    )


def test_slug_keeps_a_run_name_usable_as_a_folder() -> None:
    assert md_run.slug("bach v2 / z=32") == "bach-v2-z-32"


def test_windows_split_the_step_range_and_ignore_non_finite() -> None:
    run = make_run("a", {"loss": [1.0] * 50 + [3.0] * 49 + [math.nan]})
    rows = md_run.windows(run.metrics["loss"], nb=2)
    assert [(r["from"], r["to"], r["n"]) for r in rows] == [
        (0, 50, 50),
        (50, 100, 49),
    ]
    assert [r["mean"] for r in rows] == [1.0, 3.0]


def test_at_step_centres_its_windows_on_the_step() -> None:
    run = make_run("a", {"loss": [float(i >= 100) for i in range(200)]})
    rows = md_run.at_step(run.metrics["loss"], 100, half_width=10, nb=3)
    assert [(r["from"], r["to"]) for r in rows] == [
        (70, 90),
        (90, 110),
        (110, 130),
    ]
    assert [r["mean"] for r in rows] == [0.0, 0.5, 1.0]


@pytest.mark.parametrize(
    "tail, verdict", [(1.0, "flat"), (2.0, "rising"), (0.5, "falling")]
)
def test_trend_reads_the_last_window_against_the_two_thirds_one(
    tail: float, verdict: str
) -> None:
    noise = [0.01 * ((i * 7) % 5 - 2) for i in range(300)]
    series = [1.0 + n for n in noise[:270]] + [tail + n for n in noise[270:]]
    run = make_run("a", {"loss": series})
    found = md_run.trend(md_run.windows(run.metrics["loss"]))
    assert found is not None and found["verdict"] == verdict


def test_signals_report_non_finite_spikes_and_rise() -> None:
    series = [1.0] * 200
    series[40] = math.inf
    series[120] = 50.0
    run = make_run("a", {"grad_norm": series, "loss": [1.0] * 200})
    found = md_run.signals(run)
    assert len(found) == 2
    assert "1 non-finite values, first at step 40" in found[0]
    assert "first at step 120" in found[1]


def test_context_dates_throughput_and_running_state() -> None:
    run = make_run("a", {"loss": [1.0] * 7201}, seconds_per_step=0.5)
    context = md_run.build_context(
        run, now=LAUNCH + timedelta(hours=1, minutes=5)
    )
    assert context["hours"] == 1.0
    assert context["steps_per_hour"] == 7200
    assert context["running"] is True
    assert context["commit_source"] == "date of launch"
    later = md_run.build_context(run, now=LAUNCH + timedelta(hours=2))
    assert later["running"] is False


def test_context_reads_the_commit_mlflow_tagged() -> None:
    run = make_run("a", {"loss": [1.0, 1.0]})
    head = md_run.git("rev-parse", "HEAD")
    run.tags["mlflow.source.git.commit"] = head
    context = md_run.build_context(run)
    assert context["commit_source"] == "mlflow tag"
    assert head.startswith(context["commit_at_launch"]["hash"])


def test_params_diff_lists_only_what_differs() -> None:
    ref = make_run("a", {}, {"batch_size": "12", "z_size": "32"})
    run = make_run("b", {}, {"batch_size": "12", "z_size": "0", "new": "1"})
    assert md_run.params_diff(ref, run) == {
        "new": (None, "1"),
        "z_size": ("32", "0"),
    }


def test_saves_map_an_index_to_its_step(tmp_path: Path) -> None:
    for name in ("denoiser_ema_0.pt", "denoiser_ema_10.pt", "denoiser_2.pt"):
        (tmp_path / name).write_bytes(b"")
    found = md_run.saves(tmp_path, save_every=16384)
    assert [(s["save"], s["step"]) for s in found] == [
        (0, 16383),
        (10, 180223),
    ]
    assert md_run.saves(tmp_path, None)[0]["step"] is None


def test_running_command_is_read_from_the_process_table(
    tmp_path: Path,
) -> None:
    words = ["python", "-m", "music_diffusion", "model", "train", "bach_v2"]
    for pid, command in (("11", words), ("12", ["sleep", "bach_v2"])):
        (tmp_path / pid).mkdir()
        (tmp_path / pid / "cmdline").write_bytes(
            "\0".join(command).encode() + b"\0"
        )
    found = run_identity.running_command("bach_v2", tmp_path)
    assert found == "python -m music_diffusion model train bach_v2"
    assert run_identity.running_command("other", tmp_path) is None


@pytest.fixture(name="store", scope="module")
def get_store(tmp_path_factory: pytest.TempPathFactory) -> str:
    from mlflow.tracking import MlflowClient

    uri = f"sqlite:///{tmp_path_factory.mktemp('mlflow')}/mlflow.db"
    client = MlflowClient(tracking_uri=uri)
    experiment = client.create_experiment(md_run.EXPERIMENT)
    for name, level in (("ref", 1.0), ("ref", 2.0), ("other", 3.0)):
        created = client.create_run(experiment, run_name=name)
        run_id = created.info.run_id
        client.log_param(run_id, "batch_size", "12")
        for step in range(20):
            client.log_metric(run_id, "loss", level, step=step)
            client.log_metric(run_id, "grad_norm", 0.5, step=step)
        client.set_terminated(run_id)
    return uri


def test_load_run_reads_the_latest_run_of_that_name(store: str) -> None:
    run = md_run.load_run("ref", store)
    assert run.homonyms == 2
    assert sorted(run.metrics) == ["grad_norm", "loss"]
    assert [v for _, v, _ in run.metrics["loss"]] == [2.0] * 20
    assert run.last_step == 19
    assert run.params == {"batch_size": "12"}
    assert md_run.load_run(run.run_id, store).name == "ref"


def test_load_run_refuses_an_unknown_run(store: str) -> None:
    with pytest.raises(SystemExit):
        md_run.load_run("absent", store)


def test_analyze_run_prints_summary_and_differences(
    store: str, capsys: pytest.CaptureFixture[str]
) -> None:
    code = analyze_run.main(
        ["other", "--tracking-uri", store, "--prev", "ref"]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "# other" in out
    assert "loss  (20 points)" in out
    assert "against ref" in out
    assert (
        analyze_run.main(["other", "--tracking-uri", store, "--at", "10"]) == 0
    )
    assert "loss around step 10" in capsys.readouterr().out
