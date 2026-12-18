import json

import pytest

from omol.config import load_config
from omol.data.convert import convert
from omol.train import EXIT_REQUEUE, train
from tests.test_convert import FakeSource


def test_train_deadline_resume(tmp_path, monkeypatch):
    convert("fake", tmp_path / "packed/train_4M", workers=0, source=FakeSource(400, seed=1))
    convert("fake", tmp_path / "packed/val", workers=0, source=FakeSource(100, seed=2), stats_from=tmp_path / "packed/train_4M")
    monkeypatch.setenv("OMOL_PACKED", str(tmp_path / "packed"))
    cfg = load_config("configs/debug.yaml", [
        f"train.run_dir={tmp_path}/run", "model.attn_impl=sdpa", "train.precision=fp32", "train.compile=false",
        "data.num_workers=0", "optim.name=adamw", "train.max_steps=6", "train.log_every=2", "train.eval_every=3",
        "train.ckpt_every=100", "optim.warmup_steps=2", "data.micro_rows=2", "data.batch_rows=4", "data.row_len=128",
    ])
    monkeypatch.setenv("OMOL_DEADLINE", "1")
    with pytest.raises(SystemExit) as e:
        train(cfg)
    assert e.value.code == EXIT_REQUEUE
    monkeypatch.delenv("OMOL_DEADLINE")
    train(cfg)
    info = json.loads((tmp_path / "run/info.json").read_text())
    assert info["resumed_from"]["step"] == 1 and info["accum"] == 2
    recs = [json.loads(l) for l in (tmp_path / "run/metrics.jsonl").read_text().splitlines()]
    assert recs[-1]["step"] == 6 and "val/force_l2_mev" in recs[-1]
    logged = [r for r in recs if "train/force_mae_mev" in r]
    assert logged and all(0 < r["train/force_mae_mev"] <= r["train/force_l2_mev"] for r in logged)
    assert (tmp_path / "run/DONE").exists()


def test_train_with_rollout_loss(tmp_path, monkeypatch):
    convert("fake", tmp_path / "packed/train_4M", workers=0, source=FakeSource(200, seed=1))
    convert("fake", tmp_path / "packed/val", workers=0, source=FakeSource(50, seed=2), stats_from=tmp_path / "packed/train_4M")
    monkeypatch.setenv("OMOL_PACKED", str(tmp_path / "packed"))
    cfg = load_config("configs/debug.yaml", [
        f"train.run_dir={tmp_path}/run", "model.attn_impl=sdpa", "train.precision=fp32", "train.compile=false",
        "data.num_workers=0", "optim.name=adamw", "train.max_steps=4", "train.log_every=2", "train.eval_every=4",
        "optim.warmup_steps=1", "data.micro_rows=2", "data.batch_rows=4", "data.row_len=128",
        "rollout.weight=0.1",
    ])
    assert cfg.model.energy_head
    train(cfg)
    recs = [json.loads(l) for l in (tmp_path / "run/metrics.jsonl").read_text().splitlines()]
    logged = [r for r in recs if "train/rollout_dH_rms_mev" in r]
    assert logged and all(r["train/rollout_dK_rms_mev"] > 0 for r in logged)
    final = recs[-1]
    assert final["step"] == 4 and final["val/rollout_dK_rms_mev"] > 0
    assert final["val/rollout_fp16_err_mev"] < 1e-3  # fp32 run: the "fp16" pass is identical
