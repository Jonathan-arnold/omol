import importlib.util
import json
from pathlib import Path

import numpy as np

from omol.config import load_config
from omol.train import lr_lambda

spec = importlib.util.spec_from_file_location("escape_time", Path(__file__).parents[1] / "scripts/common/escape_time.py")
et = importlib.util.module_from_spec(spec)
spec.loader.exec_module(et)


def write_run(root, name, params, ratio, key="train/zero_ratio", scale=1.0):
    run = root / name
    run.mkdir()
    steps = range(10, 6001, 10)
    (run / "metrics.jsonl").write_text("".join(
        json.dumps({"step": s, "train/force_l2_mev": 1067 * ratio(s), key: scale * ratio(s)}) + "\n" for s in steps))
    (run / "info.json").write_text(json.dumps({"params_non_embedding": params}))
    (run / "config.yaml").write_text("optim:\n  lr: 0.001\n  min_lr_ratio: 0.1\n")
    (run / "DONE").touch()
    return et.load_run(run, window=100, hold=300, baseline=1067.0)


def test_escape_relapse_and_censoring(tmp_path):
    r = write_run(tmp_path, "escaped", 1e6, lambda s: 1.0 if s < 2000 else 0.6)
    assert abs(r["esc"][0.9] - 2000) <= 50 and r["relapse"] is None and r["lr"] == 1e-3
    r = write_run(tmp_path, "stuck", 1e6, lambda s: 1.0)
    assert r["esc"][0.9] is None and r["last"] == 6000
    r = write_run(tmp_path, "dip", 1e6, lambda s: 0.6 if 1000 <= s < 1100 else 1.0)
    assert r["esc"][0.9] is None  # too short to count
    r = write_run(tmp_path, "relapsed", 1e6, lambda s: 0.6 if 1000 <= s < 3000 else 1.0)
    assert abs(r["esc"][0.9] - 1000) <= 50 and abs(r["relapse"] - 3000) <= 50
    # Old runs without zero_ratio fall back to the fixed baseline.
    r = write_run(tmp_path, "old", 1e6, lambda s: 1.0 if s < 2000 else 0.6, key="other")
    assert abs(r["esc"][0.9] - 2000) <= 50


def test_summary_fit(tmp_path, capsys):
    runs = [write_run(tmp_path, f"{n}-{j}", n * 1e6, lambda s, t=1000 * n**0.5: 1.0 if s < t else 0.6)
            for n in (1, 2, 4, 9) for j in range(2)]
    et.summarize(runs)
    out = capsys.readouterr().out
    assert "T ~ N^0.5" in out and "held-out check" in out
    et.summarize(runs + [write_run(tmp_path, "stuck", 9e6, lambda s: 1.0)])
    assert "no fit" in capsys.readouterr().out


def test_plateau_config_has_constant_lr_after_warmup():
    f = lr_lambda(load_config("configs/plateau.yaml"), 6699)
    assert f(0) == 1 / 300 and np.allclose([f(s) for s in range(300, 6700)], 1.0)
