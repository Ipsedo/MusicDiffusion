import json
import sys
from pathlib import Path

import pytest
import torch as th
from ema_pytorch import EMA

from music_diffusion.options import ModelOptions

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import render  # noqa: E402

MODEL = ["--steps", "4", "--unet-channels", "[(2, 4)]"]
MODEL += ["--unet-group-norm-nums", "[2]", "--time-size", "2", "--z-size", "3"]


@pytest.fixture(name="checkpoint", scope="module")
def get_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> str:
    options = ModelOptions(
        steps=4,
        unet_channels=[(2, 4)],
        unet_group_norm_nums=[2],
        time_size=2,
        z_size=3,
        cuda=False,
    )
    path = tmp_path_factory.mktemp("states") / "denoiser_ema_0.pt"
    ema = EMA(options.new_denoiser(), include_online_model=True)
    th.save(ema.state_dict(), path)
    return str(path)


def command(checkpoint: str, out_dir: Path) -> list[str]:
    return ["model", *MODEL, "generate", checkpoint, str(out_dir)] + [
        "--ema",
        "--fast-sample",
        "2",
        "--frames",
        "1",
        "--musics",
        "2",
    ]


def test_same_seed_same_audio_other_seed_other_audio(
    checkpoint: str, tmp_path: Path
) -> None:
    for name, seed in (("a", 7), ("b", 7), ("c", 8)):
        render.render(seed, command(checkpoint, tmp_path / name))
    first = (tmp_path / "a" / "sound_0.wav").read_bytes()
    assert first == (tmp_path / "b" / "sound_0.wav").read_bytes()
    assert first != (tmp_path / "c" / "sound_0.wav").read_bytes()


def test_manifest_carries_the_conditions_of_the_test(
    checkpoint: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "out"
    argv = ["--seed", "3", "--", *command(checkpoint, out_dir)]
    assert render.main(argv) == 0
    assert capsys.readouterr().out.strip().endswith("listening_test.json")
    manifest = json.loads((out_dir / render.MANIFEST).read_text())
    assert manifest["seed"] == 3
    assert manifest["weights"] == "ema"
    assert manifest["chain"] == "2 sub-sampled steps"
    assert manifest["frames"] == 1
    assert manifest["checkpoint"] == checkpoint
    assert manifest["files"] == ["sound_0.wav", "sound_1.wav"]


def test_anything_but_a_generation_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        render.render(0, ["create_data", "x", str(tmp_path)])
    with pytest.raises(SystemExit):
        render.render(0, ["model", "train", "name"])
