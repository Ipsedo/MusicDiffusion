import json
import math
import sys
from pathlib import Path

import pytest
import torch as th
from ema_pytorch import EMA

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import probe_checkpoint as pc  # noqa: E402
import product_cli  # noqa: E402

TINY = ["--steps", "8", "--unet-channels", "[(2, 4)]"]
TINY += ["--unet-group-norm-nums", "[2]", "--time-size", "2"]
SIZE = 32


class ZeroDenoiser:
    def encode(self, x_ref: th.Tensor) -> th.Tensor:
        return th.zeros(x_ref.size(0), 3)

    def __call__(
        self, x_t: th.Tensor, t: th.Tensor, z: th.Tensor | None = None
    ) -> tuple[th.Tensor, th.Tensor]:
        return th.zeros_like(x_t), th.zeros_like(x_t)


@pytest.fixture(name="dataset", scope="module")
def get_dataset(tmp_path_factory: pytest.TempPathFactory) -> str:
    folder = tmp_path_factory.mktemp("dataset")
    th.manual_seed(0)
    for song in range(2):
        for chunk in range(3):
            th.save(
                th.rand(2, SIZE, SIZE) * 2.0 - 1.0,
                folder / f"magn_phase_{song}_{chunk}.pt",
            )
    return str(folder)


def checkpoints(folder: Path, z_size: int) -> tuple[str, str, list[str]]:
    model_args = TINY + ["--z-size", str(z_size)]
    denoiser = product_cli.model_options(model_args).new_denoiser()
    ema = EMA(denoiser, include_online_model=True)
    th.save(denoiser.state_dict(), folder / "denoiser_0.pt")
    th.save(ema.state_dict(), folder / "denoiser_ema_0.pt")
    return (
        str(folder / "denoiser_0.pt"),
        str(folder / "denoiser_ema_0.pt"),
        model_args,
    )


def test_model_options_are_the_product_command_line_s() -> None:
    options = product_cli.model_options(TINY + ["--z-size", "3"])
    assert options.steps == 8
    assert options.unet_channels == [(2, 4)]
    assert options.z_size == 3
    assert options.cuda is False
    defaults = product_cli.model_options([])
    assert defaults.unet_channels[0][0] == 2
    assert len(defaults.unet_channels) == len(defaults.unet_group_norm_nums)


def test_buckets_cover_every_noise_level_once() -> None:
    assert pc.buckets(8, 4) == [(0, 2), (2, 4), (4, 6), (6, 8)]
    assert pc.buckets(3, 8) == [(0, 1), (1, 2), (2, 3)]
    levels = pc.buckets(4096, 7)
    assert levels[0][0] == 0 and levels[-1][1] == 4096
    assert all(a[1] == b[0] for a, b in zip(levels, levels[1:]))


def test_spread_takes_chunks_across_the_whole_dataset() -> None:
    assert pc.spread(10, 4) == [0, 3, 6, 9]
    assert pc.spread(2, 5) == [0, 1]
    assert pc.spread(7, 1) == [0]


def test_a_zero_prediction_sits_exactly_on_the_floor(dataset: str) -> None:
    th.manual_seed(0)
    noiser = product_cli.model_options(TINY).new_noiser()
    batches = pc.load_batches(dataset, 4, 2, "cpu")
    rows = pc.probe(ZeroDenoiser(), noiser, batches, pc.buckets(8, 2))
    assert len(rows) == 4
    for row in rows:
        assert row["n"] == 4
        assert row["floor"] > 0.0
        assert row["with_z"] == row["floor"]
        assert row["null_z"] == row["floor"]


@pytest.mark.parametrize("ema", [False, True])
def test_probe_of_a_checkpoint_writes_its_report(
    dataset: str, tmp_path: Path, ema: bool
) -> None:
    online, averaged, model_args = checkpoints(tmp_path, 3)
    output = tmp_path / "probe.json"
    argv = [averaged if ema else online, "--dataset", dataset]
    argv += ["--chunks", "4", "--buckets", "2", "--output", str(output)]
    argv += ["--ema"] if ema else []
    assert pc.main(argv + ["--", *model_args]) == 0
    report = json.loads(output.read_text())
    assert report["weights"] == ("ema" if ema else "online")
    assert report["chunks"] == 4
    assert report["model_args"] == model_args
    assert [(r["t_from"], r["channel"]) for r in report["rows"]] == [
        (0, "magnitude"),
        (0, "phase"),
        (4, "magnitude"),
        (4, "phase"),
    ]
    for row in report["rows"]:
        for key in ("floor", "with_z", "null_z"):
            assert math.isfinite(row[key]) and row[key] >= 0.0


def test_same_seed_same_reading(dataset: str, tmp_path: Path) -> None:
    online, _, model_args = checkpoints(tmp_path, 3)
    reports = []
    for name, seed in (("a", "1"), ("b", "1"), ("c", "2")):
        output = tmp_path / f"{name}.json"
        argv = [online, "--dataset", dataset, "--chunks", "4"]
        argv += ["--buckets", "2", "--seed", seed, "--output", str(output)]
        pc.main(argv + ["--", *model_args])
        reports.append(json.loads(output.read_text())["rows"])
    assert reports[0] == reports[1]
    assert reports[0] != reports[2]


def test_a_model_without_condition_has_no_null_reading(
    dataset: str, tmp_path: Path
) -> None:
    online, _, model_args = checkpoints(tmp_path, 0)
    options = product_cli.model_options(model_args)
    denoiser = product_cli.load_denoiser(options, online, ema=False)
    th.manual_seed(0)
    rows = pc.probe(
        denoiser,
        options.new_noiser(),
        pc.load_batches(dataset, 2, 2, "cpu"),
        pc.buckets(8, 1),
    )
    assert all("null_z" not in row and "with_z" in row for row in rows)
