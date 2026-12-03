import json
import math

import pytest
from test_calibrate import models  # noqa: F401
from test_calibrate import run as train_run
from test_calibrate import write as train_write

from fitcheck import hub, serve
from fitcheck.calibrate import main
from fitcheck.model import from_config

GIB = 1024**3
MIB = 2**20
LENGTH, BLOCK, BLOCKS = 1024, 16, 4000
# What the runs below log: context 0.5 GiB, persistent 0.25 GiB, and CUDA
# graphs at 50 MiB plus 2 MiB per graph, 3 MiB more per graph with NCCL.
CONTEXT, PERSISTENT = GIB // 2, GIB // 4
BASE, PER, NCCL = 50 * MIB, 2 * MIB, 3 * MIB


@pytest.fixture(autouse=True)
def no_profile_model(monkeypatch):
    monkeypatch.setattr(serve, "profile_peak", lambda *a, **k: 0)
    monkeypatch.setattr(serve, "penalty_buffer_bytes", lambda *a: 0)


def serve_run(model, name, *, eager=False, status="ok", v2=True, **setup):
    setup = serve.ServeSetup(
        gpu_mem=15 * GIB,
        dtype="fp16",
        max_model_len=LENGTH,
        enforce_eager=eager,
        **setup,
    )
    n = serve.cudagraph_count(setup)
    graphs = BASE + n * (PER + NCCL * (setup.tp > 1)) if n else 0
    measured = {
        "model_loading_gib": [(0.25,)] * setup.tp,
        "profile_gib": [(0.5, 0.0, 0.5, 0.25)] * setup.tp,
        "budget": [(14.5, 0.92, 13.8)] * setup.tp,
        # The estimate as vLLM logs it: the utilization without it.
        "cudagraph_util": [(0.92, 0.92 - graphs / (15 * GIB))] * setup.tp if n else [],
        "custom_allreduce_off": [()] * setup.tp if setup.tp > 1 else [],
        "v2_runner": [()] if v2 else [],
        "available_kv_gib": [(1.0,)],
        "kv_cache": [(int(BLOCKS / math.ceil(LENGTH / BLOCK) * LENGTH), LENGTH, 1.0)],
    }
    return {
        "kind": "serve",
        "run": name,
        "status": status,
        "model": model,
        "revision": "main",
        "setup": setup.__dict__,
        "env": {
            "vllm": "0.32.0",
            "torch": "2.9.0",
            "cuda": "12.8",
            "triton": "3.5.0",
            "gpu": "Tesla T4",
            "driver": "570",
            "total_memory": [15 * GIB] * 2,
        },
        "measured": measured if status == "ok" else {},
    }


def fit(tmp_path, runs, out=None):
    results = tmp_path / "serve_results.jsonl"
    results.write_text("".join(json.dumps(r) + "\n" for r in runs))
    out = out or tmp_path / "calibration.json"
    main([str(results), "--out", str(out)])
    return json.loads(out.read_text())


def test_fits_constants_and_reports_kv_error(tmp_path, models, capsys):  # noqa: F811
    small, large = models
    runs = [
        serve_run(small, "a"),
        serve_run(large, "b", max_num_seqs=64),
        serve_run(large, "c", eager=True),
        serve_run(large, "d", status="failed"),
        serve_run(large, "e", v2=False),  # V1 runner: not what FitCheck models
        serve_run(large, "f", tp=2),
    ]
    cal = fit(tmp_path, runs)["serving"]
    assert cal["context_bytes"] == CONTEXT
    assert cal["persistent_bytes"] == PERSISTENT
    # A line through 86 and 30 graphs; the eager run has none, and the tp 2
    # run without P2P gives the NCCL cost. The logged utilization has 4
    # decimals in vLLM, exact here, so only float rounding is left.
    assert cal["cudagraph_base_bytes"] == pytest.approx(BASE, abs=64)
    assert cal["cudagraph_per_graph_bytes"] == pytest.approx(PER, abs=2)
    assert cal["cudagraph_nccl_per_graph_bytes"] == pytest.approx(NCCL, abs=2)

    consts = {k: cal[k] for k in cal if k.endswith("_bytes")}
    errors = []
    for path in (small, large):
        config, tensors = hub.load(path)
        model = from_config(path, config, tensors)
        est = serve.estimate(model, serve.ServeSetup(**runs[0]["setup"]), consts)
        errors.append(
            abs(est.kv_memory / (BLOCKS * est.kv_bytes_per_token * BLOCK) - 1)
        )
    err = cal["kv_error"]
    assert err["runs"] == 4
    assert err["per_model"][small]["max_abs_error"] == pytest.approx(
        errors[0], abs=1e-4
    )
    assert err["per_model"][large]["runs"] == 3

    prov = cal["provenance"]
    assert (prov["runs"], prov["valid_runs"]) == (6, 4)
    assert prov["vllm"] == ["0.32.0"] and prov["gpu"] == ["Tesla T4"]
    assert prov["models"] == sorted(models) and len(prov["results_sha256"]) == 64
    assert "kv err" in capsys.readouterr().out


def test_serving_fit_keeps_training_keys(tmp_path, models):  # noqa: F811
    out = tmp_path / "calibration.json"
    out.write_text(json.dumps({"cuda_context_bytes": 7, "provenance": {"x": 1}}))
    cal = fit(tmp_path, [serve_run(models[0], "a")], out)
    assert cal["cuda_context_bytes"] == 7 and cal["provenance"] == {"x": 1}
    assert "serving" in cal


def test_training_fit_keeps_serving_key(tmp_path, models):  # noqa: F811
    out = tmp_path / "calibration.json"
    out.write_text(json.dumps({"serving": {"context_bytes": 5}}))
    runs = [train_run(m, 1.01) for m in models]
    results = train_write(tmp_path, runs, check=True)
    main([results, "--out", str(out)])
    cal = json.loads(out.read_text())
    assert cal["serving"] == {"context_bytes": 5}
    assert cal["cuda_context_bytes"] == 400 * MIB
