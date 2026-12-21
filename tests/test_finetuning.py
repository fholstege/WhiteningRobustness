"""Exercise the training CLI without external datasets or pretrained weights."""

import math
import pickle
from pathlib import Path
import subprocess
import sys

import torch


def test_waterbirds_cpu_checkpoint(tmp_path):
    source = tmp_path / "data/WB/data_WB_95.pkl"
    source.parent.mkdir(parents=True)
    data = {}
    for split in ("train", "val", "test"):
        data[f"X_{split}"] = torch.linspace(-1, 1, 2 * 3 * 32 * 32).reshape(2, 3, 32, 32)
        data[f"y_{split}"] = torch.tensor([0, 1])
        data[f"c_{split}"] = torch.tensor([1, 0])
    source.write_bytes(pickle.dumps(data))

    script = Path(__file__).resolve().parents[1] / "finetuning/finetune.py"
    subprocess.run([
        sys.executable, str(script), "--dataset", "wb", "--model", "resnet18",
        "--device", "cpu", "--no-pretrained", "--epochs", "1", "--seed", "1",
        "--batch_size", "2", "--num_workers", "0",
    ], cwd=tmp_path, check=True, timeout=120)
    checkpoint = torch.load(tmp_path / "models/resnet18_wb_seed1.pt",
                            map_location="cpu", weights_only=True)
    assert checkpoint["model_state_dict"]["fc.weight"].shape == (1, 512)
    assert math.isfinite(checkpoint["training_metrics"][0]["train_loss"])
    assert math.isfinite(checkpoint["training_info"]["test_loss"])


def test_paper_plan(capsys, monkeypatch):
    import paper_inputs as paper

    monkeypatch.setattr(sys, "argv", ["paper_inputs.py", "plan"])
    paper.main()
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 92
    assert sum(len(paper.FAMILIES[f]) for f in paper.HEADS) == 25
    assert "--cifar-full-train" in paper.train_args("CIFAR10/resnet50", 0, Path("model.pt"))
    assert "--no_spurious" in paper.train_args("WB_no_spurious/resnet50", 1, Path("model.pt"))


def test_checkpoint_to_probe_inputs(tmp_path, monkeypatch):
    import hashlib
    import numpy as np
    import pytest
    from types import SimpleNamespace
    import paper_inputs as paper
    from finetuning.finetune import get_model

    monkeypatch.chdir(tmp_path)
    source = tmp_path / "data/WB/data_WB_95.pkl"
    source.parent.mkdir(parents=True)
    data = {}
    for split in paper.SPLITS:
        data[f"X_{split}"] = torch.randn(4, 3, 32, 32)
        data[f"y_{split}"] = torch.tensor([0, 0, 1, 1])
        data[f"c_{split}"] = torch.tensor([0, 1, 0, 1])
    source.write_bytes(pickle.dumps(data))
    digest = hashlib.sha256(np.array([0, 0, 1, 1, 0, 1, 2, 3] * 3, dtype="<i8").tobytes())
    monkeypatch.setitem(paper.LABELS, "WB", digest.hexdigest())

    model = get_model("resnet50", 1, pretrained=False).eval()
    info = dict(dataset="wb", model="resnet50", seed=1, num_classes=1)
    checkpoint = tmp_path / "model.pt"
    torch.save(dict(model_state_dict=model.model.state_dict(), training_info=info), checkpoint)
    args = SimpleNamespace(batch_size=4, workers=0, device="cpu")
    root = tmp_path / "artifacts"
    paper.export("WB/resnet50", 1, checkpoint, root, args)
    paper.check(root, "WB/resnet50", 1)
    features = np.load(root / "embeddings/WB/resnet50/seed_001/X_test.npy")
    head = root / "last_layers/WB/resnet50/seed_001"
    logits = features @ np.load(head / "weight.npy").T + np.load(head / "bias.npy")
    with torch.inference_mode():
        np.testing.assert_allclose(logits, model(data["X_test"]).numpy(), atol=1e-5)
    with pytest.raises(FileExistsError):
        paper.export("WB/resnet50", 1, checkpoint, root, args)
