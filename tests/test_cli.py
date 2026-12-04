"""Exercise the public training command on both population environments."""

import json
from pathlib import Path

import pytest
import torch

from train import main

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("preset", [
    "cucker_smale/ct_ddpg_mfc_h1e-3.yaml",
    "liquidation/ct_ddpg_mfc_h5e-4_noise0.01.yaml",
])
def test_cpu_cli_trains_and_saves_portable_artifacts(tmp_path, monkeypatch, preset):
    # PyTorch optimizers may query availability internally even for CPU tensors.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    output = tmp_path / "run"
    main(["--config", str(ROOT / "configs" / preset), "--device", "cpu",
          "--episodes", "4", "--num-envs", "2", "--n-agent", "5",
          "--dt", ".01", "--horizon", ".04", "--hidden-dim", "16",
          "--feature-hidden-dim", "8", "--batch-size", "4",
          "--eval-every", "2", "--eval-episodes", "1", "--output", str(output)])
    history = json.loads((output / "history.json").read_text())
    metadata = json.loads((output / "metadata.json").read_text())
    checkpoint = torch.load(output / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert history["episode"] == [2, 4]
    assert metadata["algorithm"] == "CT-DDPG_MFC"
    assert metadata["device"] == "cpu"
    assert checkpoint["n_ep"] == 4
    assert checkpoint["policy_optimizer"]["state"]
    assert checkpoint["value_optimizer"]["state"]
    assert checkpoint["qnet_optimizer"]["state"]
    assert (output / "config.yaml").is_file()
    assert (output / "stdout.txt").is_file()


def test_cli_preserves_an_existing_output_directory(tmp_path):
    marker = tmp_path / "important.txt"
    marker.write_text("keep this")
    with pytest.raises(FileExistsError, match="output already exists"):
        main(["--config", str(ROOT / "configs/cucker_smale/ct_ddpg_mfc_h1e-3.yaml"),
              "--device", "cpu", "--output", str(tmp_path)])
    assert marker.read_text() == "keep this"
