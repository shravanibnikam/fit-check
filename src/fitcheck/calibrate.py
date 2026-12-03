"""fitcheck calibrate RESULTS: compare predictions with measured runs, then fit
the CUDA context constant into calibration.json.

RESULTS is the results.jsonl that calibrate/sweep.py writes, one line per run.
For every run this prints the predicted peak allocated memory (what PyTorch
allocates, `Estimate.allocated`) against the measured max_memory_allocated, the
larger of the ranks. The target is within 2% of it. Reserved memory is printed
for information only: DeepSpeed's initialize leaves freed blocks in PyTorch's
cache, and PyTorch frees that cache and retries before it raises an OOM, so
reserved is not a limit.

The one fitted constant is CUDA_CONTEXT_BYTES, device memory outside the
allocator (CUDA context, cuBLAS and NCCL buffers): the median over ranks of
device memory in use minus memory reserved, at the end of each run. The fits
verdict is predicted allocated plus that constant against each GPU's memory.

A run is valid when it finished with at least MIN_APPLIED_STEPS optimizer steps
that fp16 overflow did not skip.

It refuses to fit until the CUDA saved-tensor check (scripts/saved_tensors.py
--device cuda --json) has passed on the same torch as the runs, because the
constant would otherwise sit next to a formula error. --ignore-cuda-check fits
anyway and records why in calibration.json.

A results file from calibrate/serve_sweep.py (every line "kind": "serve") fits
the serving constants instead, from the numbers vLLM logs at startup: the
CUDA context before its budget is taken, what it holds beyond the weights
after profiling, and its CUDA graph estimate as a base plus a cost per graph
(and a further cost per graph with NCCL all-reduce). It reports, per run, predicted
against measured weights, profile peak, CUDA graphs and KV cache memory (the
target, within 2%), and writes them under the "serving" key of
calibration.json, keeping the training fit. The training fit keeps an existing
"serving" key too.
"""

import argparse
import datetime
import hashlib
import json
import math
import os
import statistics
import sys
from importlib.resources import files

from fitcheck import hub, serve
from fitcheck.estimate import Setup, estimate
from fitcheck.model import from_config

GIB = 1024**3
MIN_APPLIED_STEPS = 4
TARGET = 0.02  # within 2% of measured allocated memory


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="fitcheck calibrate",
        description="Compare predictions with measured runs and fit calibration.json.",
    )
    parser.add_argument("results", help="results.jsonl from calibrate/sweep.py")
    parser.add_argument(
        "--saved-tensors",
        help="JSON from the CUDA saved-tensor check "
        "(default: saved_tensors_cuda.json next to RESULTS)",
    )
    parser.add_argument(
        "--out",
        default=str(files("fitcheck") / "calibration.json"),
        help="where to write the fitted constants (default: the package's own)",
    )
    parser.add_argument(
        "--ignore-cuda-check",
        action="store_true",
        help="fit even if the CUDA saved-tensor check is missing or failed",
    )
    args = parser.parse_args(argv)

    with open(args.results, "rb") as f:
        raw = f.read()
    runs = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    models = {}
    if runs and all(run.get("kind") == "serve" for run in runs):
        return _main_serve(args, raw, runs, models)
    rows = [_row(run, models) for run in runs]
    valid = [r for r in rows if r["valid"]]
    _print_report(rows)
    _print_host_memory(rows)
    if not valid:
        sys.exit("fitcheck calibrate: no valid runs to fit")

    check_path = args.saved_tensors or os.path.join(
        os.path.dirname(args.results), "saved_tensors_cuda.json"
    )
    check, problem = _cuda_check(check_path, runs)
    if problem and not args.ignore_cuda_check:
        sys.exit(
            f"fitcheck calibrate: not fitting: {problem}. Fix or explain the "
            "formula first, or pass --ignore-cuda-check."
        )
    if problem:
        check["overridden"] = problem

    outside = [x for r in valid for x in r["outside"]]
    context = round(statistics.median(outside))
    errors = _allocated_error(valid)
    print()
    print(f"Fitted on {len(valid)} valid runs of {len(rows)}:")
    print(f"  CUDA context  {context / GIB:.2f} GiB (median over ranks)")
    print("Predicted allocated against measured allocated, absolute error:")
    for model, e in errors["per_model"].items():
        print(f"  {model}: {_summary(e)}")
    print(f"  all: {_summary(errors)}")
    _print_verdicts(rows, context)

    envs = [run["env"] for run in runs if run.get("env")]

    def values(key):
        return sorted({e[key] for e in envs if e.get(key)})

    dates = values("date")
    calibration = {
        "cuda_context_bytes": context,
        "allocated_error": errors,
        "provenance": {
            "fitted": datetime.datetime.now(datetime.timezone.utc).date().isoformat(),
            "results_file": os.path.basename(args.results),
            "results_sha256": hashlib.sha256(raw).hexdigest(),
            "runs": len(rows),
            "valid_runs": len(valid),
            "models": sorted({r["model"] for r in valid}),
            "measured": [dates[0], dates[-1]] if dates else None,
            **{
                key: values(key)
                for key in (
                    "gpu",
                    "driver",
                    "torch",
                    "cuda",
                    "deepspeed",
                    "transformers",
                    "peft",
                    "fitcheck_commit",
                )
            },
            "cuda_check": check,
        },
    }
    old = _read_json(args.out)
    if "serving" in old:
        calibration["serving"] = old["serving"]
    _write_json(args.out, calibration)


def _read_json(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def _write_json(path: str, data: dict) -> None:
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    print(f"Wrote {path}")


def _row(run: dict, models: dict) -> dict:
    """Prediction and measurements for one run, in bytes."""
    key = (run["model"], run["revision"])
    if key not in models:
        config, tensors = hub.load(run["model"], revision=run["revision"])
        models[key] = from_config(run["model"], config, tensors)
    est = estimate(models[key], Setup(**run["setup"]))
    ranks = run.get("ranks") or []
    applied = run.get("applied_steps") or 0
    row = {
        "run": run["run"],
        "model": run["model"],
        "status": run["status"],
        "applied": applied,
        # Bare theory: PyTorch's peak allocated, without the CUDA context.
        "predicted": est.allocated,
        "valid": run["status"] == "ok" and applied >= MIN_APPLIED_STEPS,
        "total_memory": min((r["total_memory"] for r in ranks), default=None),
        "offload": run["setup"]["offload_optimizer"] or run["setup"]["offload_param"],
        # Offloaded optimizer and parameter state on the host, all ranks.
        "cpu_predicted": est.cpu,
        # Peak resident memory summed over ranks, unless a rank wrote nothing
        # (killed by the host's OOM killer, for instance).
        "cpu_measured": (
            sum(r["peak_host_rss"] for r in ranks)
            if len(ranks) == run["setup"]["num_gpus"]
            and all("peak_host_rss" in r for r in ranks)
            else None
        ),
    }
    if run["status"] == "ok":
        # The rank that needed the most, as that is the one that runs out.
        row["allocated"] = max(r["max_allocated"] for r in ranks)
        row["reserved"] = max(r["max_reserved"] for r in ranks)
        row["outside"] = [r["device_used_end"] - r["reserved_end"] for r in ranks]
    return row


def _allocated_error(valid: list[dict]) -> dict:
    """Median and max absolute error of predicted against measured allocated."""

    def stats(rows):
        e = [abs(r["predicted"] / r["allocated"] - 1) for r in rows]
        return {
            "median_abs_error": round(statistics.median(e), 4),
            "max_abs_error": round(max(e), 4),
            "within_target": sum(x <= TARGET for x in e),
            "runs": len(e),
        }

    per_model = {
        m: stats([r for r in valid if r["model"] == m])
        for m in sorted({r["model"] for r in valid})
    }
    return {**stats(valid), "per_model": per_model}


def _summary(e: dict) -> str:
    return (
        f"median {e['median_abs_error']:.1%}, max {e['max_abs_error']:.1%}, "
        f"{e['within_target']} of {e['runs']} within {TARGET:.0%}"
    )


def _cuda_check(path: str, runs: list[dict]) -> tuple[dict, str | None]:
    """What the CUDA saved-tensor check found, and why it blocks a fit, if it does."""
    if not os.path.exists(path):
        return {"file": None}, f"no CUDA saved-tensor check at {path}"
    with open(path, "rb") as f:
        raw = f.read()
    check = json.loads(raw)
    info = {
        "file": os.path.basename(path),
        "sha256": hashlib.sha256(raw).hexdigest(),
        **{k: check.get(k) for k in ("device", "gpu", "torch", "all_match")},
    }
    if check.get("device") != "cuda":
        return info, f"{path} is a {check.get('device')} check, not a CUDA one"
    if not check.get("all_match"):
        bad = [
            f"{c['config']} {'lora' if c['lora_rank'] else 'full'} {c['attn']}"
            for c in check["cases"]
            if not c["ok"]
        ]
        return (
            info,
            f"{len(bad)} CUDA saved-tensor case(s) don't match: {', '.join(bad)}",
        )
    torches = sorted({run["env"]["torch"] for run in runs if run.get("env")})
    if torches != [check.get("torch")]:
        return info, (
            f"the CUDA check ran on torch {check.get('torch')}, "
            f"the runs on {', '.join(torches)}"
        )
    return info, None


def _print_report(rows: list[dict]) -> None:
    print(
        f"{'run':<42} {'status':<8}{'applied':>7}{'predicted':>11}{'allocated':>11}"
        f"{'error':>8}{'reserved':>10}{'res/alloc':>10}"
    )
    for r in rows:
        line = f"{r['run']:<42} {r['status']:<8}{r['applied']:>7}"
        line += f"{r['predicted'] / GIB:>11.2f}"
        if "allocated" in r:
            line += f"{r['allocated'] / GIB:>11.2f}"
            line += f"{r['predicted'] / r['allocated'] - 1:>+8.1%}"
            line += f"{r['reserved'] / GIB:>10.2f}"
            line += f"{r['reserved'] / r['allocated']:>10.2f}"
        if r["status"] == "ok" and not r["valid"]:
            line += f"  (invalid: under {MIN_APPLIED_STEPS} applied steps)"
        print(line)
    print(
        "GiB per GPU. error: predicted against measured allocated, the target. "
        "reserved and res/alloc are for information only."
    )


def _print_host_memory(rows: list[dict]) -> None:
    """Offload runs: predicted against measured host memory. Reported, not fitted."""
    offload = [r for r in rows if r["offload"]]
    if not offload:
        return
    print()
    print("Host memory of the offload runs, all ranks (reported, not fitted):")
    print(f"{'run':<42} {'status':<8}{'predicted':>11}{'measured':>10}")
    for r in offload:
        measured = r["cpu_measured"]
        print(
            f"{r['run']:<42} {r['status']:<8}{r['cpu_predicted'] / GIB:>11.2f}"
            + (f"{measured / GIB:>10.2f}" if measured is not None else f"{'n/a':>10}")
        )
    print(
        "GiB. predicted: the offloaded optimizer and parameter state. measured: "
        "each rank's peak resident memory, summed, which also holds the model "
        "as loaded on the CPU and the Python, PyTorch and CUDA runtimes."
    )


def _print_verdicts(rows: list[dict], context: int) -> None:
    """Whether predicted allocated plus the CUDA context gets fits / doesn't fit right on every run."""
    wrong = []
    checked = 0
    for r in rows:
        if r["status"] not in ("ok", "oom") or r["total_memory"] is None:
            continue
        checked += 1
        fits = r["predicted"] + context <= r["total_memory"]
        if fits != (r["status"] == "ok"):
            wrong.append(
                f"{r['run']} ({r['status']}, predicted {'fit' if fits else 'no fit'})"
            )
    print(f"Fits verdict right on {checked - len(wrong)} of {checked} runs.")
    for w in wrong:
        print(f"  wrong: {w}")


def _main_serve(args, raw: bytes, runs: list[dict], models: dict) -> None:
    rows = [_serve_row(run, models) for run in runs]
    valid = [r for r in rows if r["valid"]]
    if not valid:
        sys.exit("fitcheck calibrate: no valid runs to fit")
    consts = {
        "context_bytes": _context(valid),
        "persistent_bytes": _persistent(valid),
        **_cudagraphs(valid),
    }
    for r in valid:
        _predict(r, consts)
    errors = _kv_error(valid)
    _print_serve_report(valid, consts, errors)

    envs = [run["env"] for run in runs if run.get("env")]

    def values(key):
        found = set()
        for e in envs:
            v = e.get(key)
            found.update(v if isinstance(v, list) else [v] if v else [])
        return sorted(found)

    calibration = _read_json(args.out)
    calibration["serving"] = {
        **consts,
        "kv_error": errors,
        "provenance": {
            "fitted": datetime.datetime.now(datetime.timezone.utc).date().isoformat(),
            "results_file": os.path.basename(args.results),
            "results_sha256": hashlib.sha256(raw).hexdigest(),
            "runs": len(rows),
            "valid_runs": len(valid),
            "models": sorted({r["model"] for r in valid}),
            **{
                k: values(k)
                for k in ("vllm", "torch", "cuda", "triton", "gpu", "driver")
            },
        },
    }
    _write_json(args.out, calibration)


def _serve_row(run: dict, models: dict) -> dict:
    """One serving run's measurements per rank, in bytes."""
    key = (run["model"], run["revision"])
    if key not in models:
        config, tensors = hub.load(run["model"], revision=run["revision"])
        models[key] = from_config(run["model"], config, tensors)
    m = run.get("measured") or {}
    tp = run["setup"]["tp"]
    # vLLM logs "Custom allreduce is disabled" when the GPUs lack P2P.
    p2p = tp > 1 and not m.get("custom_allreduce_off")
    row = {
        "run": run["run"],
        "model": run["model"],
        "status": run["status"],
        # The formulas follow vLLM's V2 model runner; a V1 run would not fit.
        "valid": run["status"] == "ok"
        and bool(m.get("kv_cache"))
        and bool(m.get("v2_runner")),
        "_model": models[key],
        "_setup": {**run["setup"], "p2p": p2p},
        # vLLM loaded the compiled model from its cache: no compile peak.
        "compile_cached": bool(m.get("compile_cache_hit")),
    }
    if not row["valid"]:
        return row
    total = min(run["env"]["total_memory"])
    loading = [g * GIB for (g,) in m["model_loading_gib"]]
    profile = [[g * GIB for g in p] for p in m["profile_gib"]]
    row["total_memory"] = total
    # What was in use before vLLM's first snapshot: the CUDA context.
    row["context"] = [total - free * GIB for free, _, _ in m["budget"]]
    # Held after profiling beyond the loaded weights and the penalty buffers.
    setup = serve.ServeSetup(**{**row["_setup"], "gpu_mem": total})
    penalty = serve.penalty_buffer_bytes(models[key], setup)
    row["persistent"] = [p[2] - w - penalty for p, w in zip(profile, loading)]
    # The profile run's transient peak (non_kv minus total_consumed).
    row["peak"] = [p[0] - p[2] for p in profile]
    row["weights"] = loading
    # vLLM's CUDA graph estimate per rank, from the utilization it logs as
    # equivalent without it; 0 with --enforce-eager.
    row["cudagraphs"] = [
        (util - without) * total for util, without in m.get("cudagraph_util", [])
    ] or [0] * tp
    row["graphs"] = serve.cudagraph_count(setup)
    tokens, length, _ = m["kv_cache"][0]
    bs = run["setup"]["block_size"]
    row["num_blocks"] = round(tokens * math.ceil(length / bs) / length)
    return row


def _context(valid: list[dict]) -> int:
    # Device memory in use before the budget is taken (CONTEXT_BYTES).
    return round(statistics.median(x for r in valid for x in r["context"]))


def _persistent(valid: list[dict]) -> int:
    # Held after profiling besides the weights (PERSISTENT_BYTES).
    return round(statistics.median(x for r in valid for x in r["persistent"]))


def _cudagraphs(valid: list[dict]) -> dict:
    """The CUDA graph constants: a least-squares line through each rank's
    estimate against the number of graphs, on runs that don't use NCCL for
    the all-reduce, then the median extra per graph on runs that do."""
    graphs = [r for r in valid if r["graphs"]]
    plain = [
        (r["graphs"], x)
        for r in graphs
        if r["_setup"]["tp"] == 1 or r["_setup"]["p2p"]
        for x in r["cudagraphs"]
    ]
    base, per = 0.0, 0.0
    if len({n for n, _ in plain}) >= 2:
        n_mean = statistics.fmean(n for n, _ in plain)
        x_mean = statistics.fmean(x for _, x in plain)
        per = sum((n - n_mean) * (x - x_mean) for n, x in plain)
        per /= sum((n - n_mean) ** 2 for n, _ in plain)
        base = x_mean - per * n_mean
    elif plain:
        per = statistics.median(x / n for n, x in plain)
    nccl = [
        (x - base - per * r["graphs"]) / r["graphs"]
        for r in graphs
        if r["_setup"]["tp"] > 1 and not r["_setup"]["p2p"]
        for x in r["cudagraphs"]
    ]
    return {
        "cudagraph_base_bytes": round(base),
        "cudagraph_per_graph_bytes": round(per),
        "cudagraph_nccl_per_graph_bytes": round(statistics.median(nccl)) if nccl else 0,
    }


def _predict(r: dict, consts: dict) -> None:
    setup = serve.ServeSetup(**{**r["_setup"], "gpu_mem": r["total_memory"]})
    est = serve.estimate(r["_model"], setup, consts)
    peak = est.cached_peak if r["compile_cached"] else est.profile_peak
    r["p_weights"] = est.weights
    r["p_peak"] = peak
    r["p_graphs"] = est.cudagraphs
    r["p_kv"] = est.kv_memory + est.profile_peak - peak
    r["m_kv"] = r["num_blocks"] * est.kv_bytes_per_token * est.block_size
    r["kv_error"] = r["p_kv"] / r["m_kv"] - 1


def _kv_error(valid: list[dict]) -> dict:
    """Median and max absolute error of predicted against measured KV memory."""

    def stats(rows):
        e = [abs(r["kv_error"]) for r in rows]
        return {
            "median_abs_error": round(statistics.median(e), 4),
            "max_abs_error": round(max(e), 4),
            "within_target": sum(x <= TARGET for x in e),
            "runs": len(e),
        }

    per_model = {
        m: stats([r for r in valid if r["model"] == m])
        for m in sorted({r["model"] for r in valid})
    }
    return {**stats(valid), "per_model": per_model}


def _print_serve_report(valid: list[dict], consts: dict, errors: dict) -> None:
    def err(p, m):
        return f"{p / m - 1:>+7.1%}" if m else f"{'n/a':>7}"

    print(
        f"{'run':<42}{'weights':>8}{'peak':>8}{'graphs':>8}{'kv pred':>9}{'kv meas':>9}{'kv err':>8}"
    )
    for r in valid:
        w, p, g = r["weights"][0], r["peak"][0], r["cudagraphs"][0]
        print(
            f"{r['run']:<42}{err(r['p_weights'], w):>8}{err(r['p_peak'], p):>8}"
            f"{err(r['p_graphs'], g):>8}{r['p_kv'] / GIB:>9.2f}{r['m_kv'] / GIB:>9.2f}"
            f"{r['kv_error']:>+8.1%}"
        )
    print(
        "weights, peak, graphs: predicted against measured, rank 0. kv: GiB per "
        "GPU, predicted with the fitted constants against num_blocks x bytes per block."
    )
    print()
    print(f"Fitted on {len(valid)} valid runs:")
    for name, value in consts.items():
        print(f"  {name:<31}{value / 2**20:>8.1f} MiB")
    print("Predicted KV cache memory against measured, absolute error:")
    for model, e in errors["per_model"].items():
        print(f"  {model}: {_summary(e)}")
    print(f"  all: {_summary(errors)}")
