"""Run the Phase 5 serving sweep on Kaggle's T4s: start `vllm serve` with the
command `fitcheck serve` writes, read vLLM's own memory numbers from its
startup log, stop it, and append one line per run to the results file.

    python calibrate/serve_sweep.py --results /kaggle/working/serve_results.jsonl \\
        --work-dir /kaggle/working/serve_runs

vLLM logs, at VLLM_LOGGING_LEVEL=DEBUG, every number its KV cache budget is
built from (determine_available_memory in vllm/v1/worker/gpu_worker.py):
the weights it loaded, the memory profile, the CUDA graph estimate (as the
utilization it is equivalent to, to 4 decimals), and the KV cache size in
tokens. The GiB numbers are rounded to 0.01 GiB; the token count is exact, so
the KV cache memory is known to within one block. Runs already in the results
file are skipped, --only runs just the named runs, --dry-run prints the
commands, and --reparse rereads the saved logs into the results file, for
when PATTERNS changes.
"""

import argparse
import dataclasses
import json
import os
import re
import shlex
import signal
import subprocess
import time
import urllib.request

from fitcheck import serve
from fitcheck.serve import ServeSetup

# Pinned revisions. The two Qwen2.5 models are the training calibration's.
MODELS = {
    "qwen2.5-0.5b": ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987"),
    "qwen2.5-1.5b": ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"),
    "qwen3-1.7b": ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"),
}
# One T4's total memory as torch reports it (calibrate/sweep.py T4_BYTES).
T4_BYTES = 15_636_037_632
TIMEOUT_S = 900
PORT = 8000


def grid() -> list[tuple[str, ServeSetup]]:
    """Per model: vllm serve's defaults on one T4, then one change at a time,
    each chosen to move one term of the budget."""
    runs = []
    for key in MODELS:
        base = ServeSetup(gpu_mem=T4_BYTES, dtype="fp16", max_model_len=4096)
        runs += [
            (key, base),
            (key, dataclasses.replace(base, tp=2)),  # weights and KV heads split
            (key, dataclasses.replace(base, gpu_memory_utilization=0.8)),  # budget
            (key, dataclasses.replace(base, max_num_batched_tokens=8192)),  # forward
            (key, dataclasses.replace(base, max_num_seqs=64)),  # sampler, graphs
            (key, dataclasses.replace(base, enforce_eager=True)),  # no graphs
            (key, dataclasses.replace(base, max_model_len=16384)),
        ]
    return runs


def run_id(key: str, s: ServeSetup) -> str:
    parts = [key, f"tp{s.tp}", f"u{s.gpu_memory_utilization:g}"]
    parts += [f"seqs{s.max_num_seqs}", f"bt{s.max_num_batched_tokens}"]
    parts += [f"len{s.max_model_len}"] + ["eager"] * s.enforce_eager
    return "-".join(parts)


def command(key: str, s: ServeSetup) -> list[str]:
    """fitcheck serve's command, plus the pinned revision and the port."""
    model, revision = MODELS[key]
    text = serve.command(model, s, s.max_model_len).replace("\\\n", " ")
    return shlex.split(text) + ["--revision", revision, "--port", str(PORT)]


# Each pattern's groups, in order, as numbers. TP workers log the same lines,
# so each key holds one tuple per line found.
PATTERNS = {
    "model_loading_gib": r"Model loading took ([\d.]+) GiB",
    # (non KV cache, torch peak increase, total consumed, weights), GiB
    "profile_gib": (
        r"Total non KV cache memory: ([\d.]+)GiB; torch peak memory increase: "
        r"([\d.]+)GiB; total consumed \(from mem_get_info\): ([\d.]+)GiB; "
        r"weights memory: ([\d.]+)GiB"
    ),
    # (initial free GiB, utilization, requested GiB)
    "budget": (
        r"Initial free memory: ([\d.]+) GiB; Requested memory: ([\d.]+) \(util\), "
        r"([\d.]+) GiB"
    ),
    # (utilization, the same without the CUDA graph estimate): the estimate
    # is their difference times total memory (gpu_worker.py, V2 runner).
    "cudagraph_util": (
        r"--gpu-memory-utilization=([\d.]+) is equivalent to "
        r"--gpu-memory-utilization=([\d.]+) without CUDA graph memory profiling"
    ),
    # (actual, estimated) GiB, after the real capture
    "graph_pool_gib": (
        r"CUDA graph pool memory: ([\d.]+) GiB \(actual\), ([\d.]+) GiB \(estimated\)"
    ),
    # Present when the GPUs lack peer-to-peer access (custom_all_reduce.py).
    "custom_allreduce_off": r"Custom allreduce is disabled",
    "v2_runner": r"Using V2 Model Runner",
    # Present when vLLM loads the compiled model from its cache (decorators.py).
    "compile_cache_hit": r"Directly load AOT compilation",
    "available_kv_gib": r"Available KV cache memory: ([\d.]+) GiB",
    # (tokens, max_model_len, concurrency)
    "kv_cache": (
        r"GPU KV cache size: ([\d,]+) tokens, Maximum concurrency for ([\d,]+) "
        r"tokens per request: ([\d.]+)x"
    ),
}


def parse(log: str) -> dict:
    """vLLM's memory numbers from its startup log."""
    out = {}
    for key, pattern in PATTERNS.items():
        out[key] = [
            tuple(float(g.replace(",", "")) for g in m.groups())
            for m in re.finditer(pattern, log)
        ]
    return out


def reparse(results: str, work_dir: str) -> None:
    """Replace each run's measured numbers with a fresh parse of its log."""
    with open(results) as f:
        lines = [json.loads(line) for line in f if line.strip()]
    for line in lines:
        with open(
            os.path.join(work_dir, line["run"], "log.txt"), errors="replace"
        ) as f:
            line["measured"] = parse(f.read())
    with open(results, "w") as f:
        f.writelines(json.dumps(line) + "\n" for line in lines)


def gpu_totals() -> list[int]:
    """Each GPU's total memory as torch reports it, from a fresh process."""
    code = (
        "import json, torch; print(json.dumps([torch.cuda.mem_get_info(i)[1] "
        "for i in range(torch.cuda.device_count())]))"
    )
    out = subprocess.run(
        ["python", "-c", code], capture_output=True, text=True, check=True
    )
    return json.loads(out.stdout.strip().splitlines()[-1])


def launch(cmd: list[str], s: ServeSetup, out_dir: str) -> tuple[str, float]:
    """Start vLLM, wait until it serves or fails, stop it. Status and seconds."""
    env = dict(os.environ, VLLM_LOGGING_LEVEL="DEBUG")
    env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(s.tp))
    start = time.time()
    status = "timeout"
    with open(os.path.join(out_dir, "log.txt"), "w") as log:
        # Its own session, so one killpg reaches the API server, the engine
        # core and every worker it started.
        proc = subprocess.Popen(
            cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True
        )
        while time.time() - start < TIMEOUT_S:
            if proc.poll() is not None:
                status = "error"
                break
            if _healthy():
                status = "ok"
                break
            time.sleep(5)
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
    _wait_gpus_free()
    return status, time.time() - start


def _healthy() -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5):
            return True
    except OSError:
        return False


def _wait_gpus_free(limit_mib: int = 1024, timeout_s: int = 120) -> None:
    """Wait until the stopped server's workers have released the GPUs."""
    end = time.time() + timeout_s
    while time.time() < end:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout
        if all(int(x) < limit_mib for x in out.split()):
            return
        time.sleep(5)


def versions() -> dict:
    code = (
        "import json, torch, vllm, transformers, triton; print(json.dumps({"
        "'vllm': vllm.__version__, 'torch': torch.__version__, "
        "'cuda': torch.version.cuda, 'transformers': transformers.__version__, "
        "'triton': triton.__version__, "
        "'gpu': torch.cuda.get_device_name(0)}))"
    )
    out = subprocess.run(
        ["python", "-c", code], capture_output=True, text=True, check=True
    )
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.split()
    return {**json.loads(out.stdout.strip().splitlines()[-1]), "driver": smi[0]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True, help="results file to append to")
    p.add_argument("--work-dir", required=True, help="per-run vLLM logs")
    p.add_argument("--only", nargs="+", metavar="RUN", help="run only these run ids")
    p.add_argument("--dry-run", action="store_true", help="print the commands only")
    p.add_argument(
        "--reparse", action="store_true", help="reread the saved logs, run nothing"
    )
    args = p.parse_args()
    if args.reparse:
        return reparse(args.results, args.work_dir)

    runs = grid()
    unknown = set(args.only or []) - {run_id(*r) for r in runs}
    if unknown:
        p.error(f"not in the grid: {', '.join(sorted(unknown))}")
    done = set()
    if os.path.exists(args.results):
        with open(args.results) as f:
            done = {json.loads(line)["run"] for line in f if line.strip()}
    env = None if args.dry_run else {**versions(), "total_memory": gpu_totals()}
    for i, (key, setup) in enumerate(runs):
        rid = run_id(key, setup)
        if rid in done or (args.only and rid not in args.only):
            continue
        cmd = command(key, setup)
        print(f"[{i + 1}/{len(runs)}] {shlex.join(cmd)}", flush=True)
        if args.dry_run:
            continue
        out_dir = os.path.join(args.work_dir, rid)
        os.makedirs(out_dir, exist_ok=True)
        status, seconds = launch(cmd, setup, out_dir)
        with open(os.path.join(out_dir, "log.txt"), errors="replace") as f:
            log = f.read()
        model, revision = MODELS[key]
        line = {
            "kind": "serve",
            "run": rid,
            "status": status,
            "seconds": round(seconds),
            "model": model,
            "revision": revision,
            "setup": dataclasses.asdict(setup),
            "command": shlex.join(cmd),
            "env": env,
            "measured": parse(log),
        }
        if status != "ok":
            line["log_tail"] = log[-3000:]
        with open(args.results, "a") as f:
            f.write(json.dumps(line) + "\n")
        print(f"    {status} in {seconds:.0f} s", flush=True)


if __name__ == "__main__":
    main()
