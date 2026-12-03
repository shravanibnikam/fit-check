"""Peak memory and time of linear + cross-entropy, forward and backward, on CUDA.

Three methods on the same fp16 inputs (x [N, H], weight [V, H], targets [N]):

- pytorch: F.linear, then F.cross_entropy on the logits upcast to fp32, as
  transformers' ForCausalLMLoss does (loss/loss_utils.py).
- chunked: Liger-style. Chunks of tokens; each chunk materializes its
  [chunk, V] logits, computes the loss and its gradients right away, and adds
  into grad_weight in place (modeled on liger_kernel/ops/fused_linear_cross_entropy.py).
- helion: kernels/fused_linear_ce.py, autotuned once per shape first.

Peak is torch.cuda.max_memory_allocated during one forward + backward, minus
what was allocated before it (the inputs). It includes the gradients, which
every method produces. Appends one JSON line per case and method to --results.

    python kernels/bench.py --results helion_results.jsonl [--autotune-effort quick] [--only 896x2048]
"""

import argparse
import datetime
import json
import math
import os
import statistics
import subprocess
import sys
import time
from importlib.metadata import version

import torch
import torch.nn.functional as F

V = 151936  # Qwen2.5's vocabulary
CASES = [(h, n) for h in (896, 1536) for n in (2048, 4096, 8192)]
IGNORE_INDEX = -100


def pytorch_ref(x, weight, targets):
    logits = F.linear(x, weight).float()
    F.cross_entropy(logits, targets, ignore_index=IGNORE_INDEX).backward()


@torch.no_grad()  # gradients by hand, as Liger does
def chunked(x, weight, targets):
    n, h = x.shape
    v = weight.shape[0]
    # Liger's chunk size: next power of two of N / ceil(V / H), so one chunk's
    # logits are about as large as x itself.
    chunk = 2 ** math.ceil(math.log2(math.ceil(n / math.ceil(v / h))))
    num_valid = (targets != IGNORE_INDEX).sum()
    grad_x = torch.empty_like(x)
    grad_weight = torch.zeros_like(weight)
    loss = torch.zeros((), device=x.device)
    for start in range(0, n, chunk):
        xc = x[start : start + chunk]
        tc = targets[start : start + chunk]
        valid = tc != IGNORE_INDEX
        logits = (xc @ weight.T).float()
        lse = torch.logsumexp(logits, dim=1)
        rows = torch.arange(len(tc), device=x.device)
        target_logit = logits[rows, tc.clamp(min=0)]
        loss += ((lse - target_logit) * valid).sum()
        # softmax - onehot, in place over the logits, scaled before the fp16 cast.
        grad = logits.sub_(lse[:, None]).exp_()
        grad[rows, tc.clamp(min=0)] -= 1.0
        grad *= (valid / num_valid)[:, None]
        grad = grad.to(x.dtype)
        grad_x[start : start + chunk] = grad @ weight
        grad_weight.addmm_(grad.T, xc)
    x.grad = grad_x
    weight.grad = grad_weight
    return loss / num_valid


def helion_fused(x, weight, targets):
    from fused_linear_ce import fused_linear_cross_entropy

    fused_linear_cross_entropy(x, weight, targets, IGNORE_INDEX).backward()


METHODS = {"pytorch": pytorch_ref, "chunked": chunked, "helion": helion_fused}


def timed_autotune(kernel, args):
    start = time.perf_counter()
    # force=True skips Helion's on-disk cache, so the time is a real search
    # (Kernel.autotune and the backend's autotune in helion 1.6.0). Later calls
    # with the same shapes run the config it returns.
    config = kernel.autotune(args, force=True)
    return round(time.perf_counter() - start, 1), json.loads(config.to_json())


def autotune_helion(x, weight, targets):
    """Autotune the three kernels for this shape, in order (the backward needs lse)."""
    from fused_linear_ce import ce_forward, ce_grad_weight, ce_grad_x

    x, weight = x.detach(), weight.detach()
    seconds, configs = {}, {}
    fwd_args = (x, weight, targets, IGNORE_INDEX)
    seconds["forward"], configs["forward"] = timed_autotune(ce_forward, fwd_args)
    _, lse = ce_forward(*fwd_args)
    bwd_args = (x, weight, targets, lse, IGNORE_INDEX)
    seconds["grad_x"], configs["grad_x"] = timed_autotune(ce_grad_x, bwd_args)
    seconds["grad_weight"], configs["grad_weight"] = timed_autotune(
        ce_grad_weight, bwd_args
    )
    return seconds, configs


def measure(fn, x, weight, targets, reps):
    def clear():
        x.grad = None
        weight.grad = None

    fn(x, weight, targets)  # warmup, and the compile for Helion
    clear()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn(x, weight, targets)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    clear()
    times = []
    for _ in range(reps):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn(x, weight, targets)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
        clear()
    return peak, statistics.median(times)


def environment():
    import triton
    from fused_linear_ce import ce_forward

    def first_line(*cmd):
        out = subprocess.run(cmd, capture_output=True, text=True, check=False).stdout
        return out.strip().splitlines()[0] if out.strip() else None

    return {
        "date": datetime.datetime.now(datetime.timezone.utc).isoformat(
            timespec="seconds"
        ),
        "gpu": torch.cuda.get_device_name(),
        "capability": ".".join(map(str, torch.cuda.get_device_capability())),
        "driver": first_line(
            "nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"
        ),
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
        "triton": triton.__version__,
        "helion": version("helion"),
        "backend": ce_forward.settings.backend,
        "python": sys.version.split()[0],
        "fitcheck_commit": first_line("git", "rev-parse", "HEAD"),
        "helion_env": {k: v for k, v in os.environ.items() if k.startswith("HELION_")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", required=True, help="JSON lines file to append to")
    parser.add_argument(
        "--autotune-effort",
        default="full",
        choices=("none", "quick", "full"),
        help="Helion's preset (settings.autotune_effort); full is its default",
    )
    parser.add_argument("--only", nargs="*", help="cases as HxN, e.g. 896x2048")
    parser.add_argument("--methods", nargs="*", default=list(METHODS), choices=METHODS)
    parser.add_argument("--reps", type=int, default=5)
    args = parser.parse_args()

    # Helion reads its settings when @helion.kernel runs, so set this before
    # fused_linear_ce is imported (the imports inside the functions above).
    os.environ["HELION_AUTOTUNE_EFFORT"] = args.autotune_effort

    cases = CASES
    if args.only:
        cases = [tuple(int(s) for s in c.split("x")) for c in args.only]
    env = environment()
    print(json.dumps(env))

    for h, n in cases:
        torch.manual_seed(0)
        x = torch.randn(n, h, device="cuda", dtype=torch.float16, requires_grad=True)
        weight = (torch.randn(V, h, device="cuda") / h**0.5).half().requires_grad_()
        targets = torch.randint(0, V, (n,), device="cuda")
        targets[::10] = IGNORE_INDEX
        for method in args.methods:
            row = {"method": method, "V": V, "H": h, "N": n, "dtype": "float16"}
            if method == "helion":
                seconds, configs = autotune_helion(x, weight, targets)
                row["autotune"] = {
                    "effort": args.autotune_effort,
                    "seconds": seconds,
                    "configs": configs,
                }
                torch.cuda.empty_cache()
            try:
                peak, median = measure(METHODS[method], x, weight, targets, args.reps)
                row.update(
                    status="ok", peak_bytes=peak, median_s=median, reps=args.reps
                )
            except torch.cuda.OutOfMemoryError:
                x.grad = weight.grad = None
                row.update(status="oom", peak_bytes=None, median_s=None)
            torch.cuda.empty_cache()
            row["env"] = env
            print(
                method, h, n, row["status"], row.get("peak_bytes"), row.get("median_s")
            )
            with open(args.results, "a") as f:
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
