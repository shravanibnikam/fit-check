"""Command line: fitcheck MODEL [options], fitcheck recommend MODEL [options],
fitcheck serve MODEL [options], or fitcheck calibrate RESULTS."""

import argparse
import json
import sys

from fitcheck import hub, recommend, serve
from fitcheck.estimate import CALIBRATION, DTYPE_BYTES, Setup, estimate, unmodeled
from fitcheck.model import LORA_TARGETS, from_config

GIB = 1024**3


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["calibrate"]:
        from fitcheck import calibrate

        return calibrate.main(argv[1:])
    if argv[:1] == ["recommend"]:
        return recommend_main(argv[1:])
    if argv[:1] == ["serve"]:
        return serve_main(argv[1:])
    parser = argparse.ArgumentParser(
        prog="fitcheck",
        description="Estimate per-GPU training memory for a Hugging Face model.",
    )
    _add_common(parser)
    parser.add_argument(
        "--zero", type=int, default=0, choices=range(4), help="ZeRO stage"
    )
    parser.add_argument("--offload-optimizer", action="store_true")
    parser.add_argument("--offload-param", action="store_true")
    parser.add_argument(
        "--checkpointing", action="store_true", help="activation checkpointing"
    )
    args = parser.parse_args(argv)
    setup, model = _load(
        args,
        zero_stage=args.zero,
        offload_optimizer=args.offload_optimizer,
        offload_param=args.offload_param,
        checkpointing=args.checkpointing,
    )
    est = estimate(model, setup)

    _print_model(model)
    task = "full fine-tune" if args.lora_rank is None else f"LoRA r={args.lora_rank}"
    offload = [
        name
        for name, on in [
            ("optimizer", args.offload_optimizer),
            ("params", args.offload_param),
        ]
        if on
    ]
    print(
        f"{task} ({_count(est.trainable_params)} trainable), {args.dtype}, "
        f"ZeRO-{args.zero} on {args.gpus} GPU(s)"
        + (f", offload {' and '.join(offload)}" if offload else "")
    )
    ckpt = "checkpointing" if args.checkpointing else "no checkpointing"
    print(
        f"micro-batch {args.micro_batch} x {args.seq_len} tokens, "
        f"{args.attn} attention, {ckpt}, gradient accumulation {args.grad_accum}"
        + (f", loss on last {args.loss_tokens} tokens" if args.loss_tokens else "")
    )
    print()
    # The breakdown of whichever moment is the peak, so the rows add up.
    if est.peak_at == "backward":
        act, logits = est.activations or 0, est.logits or 0
        held = est.backward - est.weights - est.optimizer - est.buffers
        held -= est.gathered + est.bucket + act + logits
        rows = [
            ("weights", est.weights),
            ("gradients", held),
            ("optimizer", est.optimizer),
            ("DeepSpeed buffers", est.buffers + est.gathered + est.bucket),
            ("activations", est.activations),
            ("logits and loss", est.logits),
        ]
        where = "start of backward"
    else:
        rows = [
            ("weights", est.weights),
            ("gradients", est.grads),
            ("optimizer", est.optimizer),
            ("DeepSpeed buffers", est.buffers),
            ("fp32 grad copies", est.step),
        ]
        if est.activations is None:
            rows.append(("activations", None))
        where = "optimizer step"
    print(f"Per GPU, at the {where}   GiB")
    for label, value in rows + [("overhead", est.overhead), ("total", est.gpu_total)]:
        shown = "n/a" if value is None else f"{value / GIB:.2f}"
        print(f"  {label:<18}{shown:>7}")
    if est.cpu:
        print(f"CPU RAM for offload, all ranks: {est.cpu / GIB:.2f} GiB")
    print()
    _print_caveats(model, setup, args)
    gaps = unmodeled(model, setup)
    if est.peak_at == "step" and est.activations is not None:
        print(
            "The peak is at the optimizer step, after activations are freed: "
            "the gradients and their temporary fp32 copies count instead."
        )
    if args.gpu_mem is not None:
        fits = est.gpu_total <= args.gpu_mem * GIB
        # What is left out only adds memory, so "no" holds; "yes" would not.
        if not fits and gaps:
            verdict = "no, even without what is not modeled"
        elif not fits:
            verdict = "no"
        elif gaps:
            verdict = "unknown, because the estimate leaves out what is listed above"
        else:
            verdict = "yes"
        print(f"Fits in {args.gpu_mem:g} GiB: {verdict}")
    _print_calibration()


def recommend_main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="fitcheck recommend",
        description="Rank the DeepSpeed setups that fit, cheapest first, and "
        "write the best one's ds_config.json.",
    )
    _add_common(parser)
    parser.add_argument(
        "--host-mem", type=float, help="host RAM in GiB, for all GPUs together"
    )
    parser.add_argument(
        "--lr", type=float, default=1e-5, help="AdamW learning rate (default 1e-5)"
    )
    parser.add_argument(
        "--out", default="ds_config.json", help="where to write the config"
    )
    args = parser.parse_args(argv)
    if args.gpu_mem is None or args.gpu_mem <= 0:
        parser.error("--gpu-mem is required and must be above 0")
    if args.host_mem is not None and args.host_mem < 0:
        parser.error("--host-mem must not be negative")
    base, model = _load(args)
    host = None if args.host_mem is None else args.host_mem * GIB
    opts = recommend.options(model, base, args.gpu_mem * GIB, host)
    pick = recommend.best(opts)

    _print_model(model)
    task = "full fine-tune" if args.lora_rank is None else f"LoRA r={args.lora_rank}"
    print(
        f"{task} ({_count(opts[0].estimate.trainable_params)} trainable), "
        f"{args.dtype} on {args.gpus} GPU(s) of {args.gpu_mem:g} GiB, "
        f"micro-batch {args.micro_batch} x {args.seq_len} tokens, {args.attn} "
        f"attention, gradient accumulation {args.grad_accum}"
        + (f", loss on last {args.loss_tokens} tokens" if args.loss_tokens else "")
    )
    print()
    print(f"  {'setup, cheapest first':<52}{'GPU GiB':>8}{'host GiB':>10}  fits")
    for o in opts:
        e = o.estimate
        host_gib = f"{e.cpu / GIB:.2f}" if e.cpu else "-"
        fits = f"{o.fits} ({o.reason})" if o.reason else o.fits
        if o.fits == "yes" and e.cpu:
            fits = "yes (GPU; host RAM unchecked)"
        mark = "*" if o is pick else " "
        print(
            f"{mark} {_setup_label(o.setup):<52}{e.gpu_total / GIB:>8.2f}"
            f"{host_gib:>10}  {fits}"
        )
    print()
    margin = ""
    if recommend.MARGIN:
        margin = f" plus {recommend.MARGIN:.1%}, the worst calibration error,"
    print(
        f"A setup fits when its peak allocated memory{margin} and the CUDA "
        f"context fit in {args.gpu_mem:g} GiB. The order is a rule of thumb: "
        "offload, then checkpointing, then a higher ZeRO stage."
    )
    print(
        "Host GiB is the offloaded state only. It leaves out the model as "
        "loaded on the CPU and the Python and CUDA runtimes, so it is a lower "
        "bound: a setup over --host-mem is ruled out, one under it is not "
        "checked. The measured offload runs needed about twice the estimate "
        "(docs/memory-model.md)."
    )
    _print_caveats(model, base, args)
    _print_calibration()
    print()
    if pick is None:
        if any(o.fits == "unknown" for o in opts):
            sys.exit(
                "fitcheck: can't recommend a setup, because the estimate leaves "
                "out what is listed above. No config written."
            )
        sys.exit("fitcheck: no setup fits. No config written.")

    try:
        with open(args.out, "w") as f:
            json.dump(recommend.ds_config(pick.setup, lr=args.lr), f, indent=2)
            f.write("\n")
    except OSError as err:
        sys.exit(f"fitcheck: can't write {args.out}: {err}")
    print(f"Best: {_setup_label(pick.setup)}. Wrote {args.out}.")
    if pick.estimate.cpu:
        print(
            f"It needs more than {pick.estimate.cpu / GIB:.2f} GiB of host RAM "
            "over all ranks; check that you have about twice that."
        )
    print("Also set in the training script, which the config can't hold:")
    print(f'  from_pretrained(..., attn_implementation="{args.attn}")')
    if pick.setup.checkpointing:
        # from_pretrained returns the model in eval mode, and HF only
        # checkpoints in training mode (transformers/modeling_layers.py).
        print("  model.gradient_checkpointing_enable(), then model.train()")
    if args.lora_rank is not None:
        print(
            f"  peft LoraConfig(r={args.lora_rank}, "
            f"target_modules={list(LORA_TARGETS)})"
        )
    if args.loss_tokens:
        print(f"  model(..., logits_to_keep={args.loss_tokens + 1})")
    if CALIBRATION:
        # Older torch runs SDPA's math path for grouped-query attention on GPUs
        # without flash attention (docs/memory-model.md, "Second check").
        prov = CALIBRATION["provenance"]
        versions = ", ".join(
            f"{lib} {'/'.join(prov[lib])}" for lib in ("torch", "deepspeed")
        )
        print(f"The estimate holds for the calibrated versions: {versions}.")


def serve_main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="fitcheck serve",
        description="Estimate vLLM's KV cache capacity per GPU and write the "
        "vllm serve command.",
    )
    parser.add_argument("model", help="Hub model id (org/name) or a local folder")
    parser.add_argument("--revision", default="main", help="Hub branch, tag or commit")
    parser.add_argument(
        "--gpus", type=int, default=1, help="--tensor-parallel-size (default 1)"
    )
    parser.add_argument(
        "--gpu-mem",
        type=float,
        required=True,
        help="total memory per GPU in GiB, as torch.cuda.mem_get_info reports it",
    )
    parser.add_argument("--dtype", default="bf16", choices=sorted(serve.DTYPE_BYTES))
    parser.add_argument(
        "--kv-cache-dtype", default="auto", choices=["auto", *sorted(serve.DTYPE_BYTES)]
    )
    parser.add_argument(
        "--max-model-len", type=int, help="default: the model's max_position_embeddings"
    )
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    parser.add_argument("--max-num-seqs", type=int, default=256)
    parser.add_argument("--max-num-batched-tokens", type=int, default=2048)
    parser.add_argument("--enforce-eager", action="store_true", help="no CUDA graphs")
    parser.add_argument(
        "--p2p",
        action="store_true",
        help="the GPUs have peer-to-peer access, so vLLM uses its custom all-reduce",
    )
    args = parser.parse_args(argv)
    try:
        setup = serve.ServeSetup(
            gpu_mem=round(args.gpu_mem * GIB),
            tp=args.gpus,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
            max_num_seqs=args.max_num_seqs,
            max_num_batched_tokens=args.max_num_batched_tokens,
            dtype=args.dtype,
            kv_cache_dtype=args.kv_cache_dtype,
            enforce_eager=args.enforce_eager,
            p2p=args.p2p,
        )
        config, tensors = hub.load(args.model, revision=args.revision)
        model = from_config(args.model, config, tensors)
        est = serve.estimate(model, setup)
    except (ValueError, OSError) as err:
        sys.exit(f"fitcheck: {err}")

    _print_model(model)
    print(
        f"vLLM serving, {args.dtype} on {args.gpus} GPU(s) of {args.gpu_mem:g} GiB, "
        f"gpu_memory_utilization {args.gpu_memory_utilization:g}, "
        f"max_num_seqs {args.max_num_seqs}, "
        f"max_num_batched_tokens {args.max_num_batched_tokens}"
    )
    print()
    print("Per GPU                      GiB")
    rows = [
        (f"budget ({args.gpu_memory_utilization:g} x {args.gpu_mem:g})", est.requested),
        ("weights", est.weights),
        ("other buffers", est.persistent),
        ("profile run peak", est.profile_peak),
        ("CUDA graphs", est.cudagraphs),
        ("KV cache", est.kv_memory),
    ]
    for label, value in rows:
        print(f"  {label:<24}{value / GIB:>7.2f}")
    print()
    print(
        f"KV cache: {est.kv_bytes_per_token:,} bytes per token per GPU, "
        f"{est.tokens:,} tokens, {est.max_concurrency:.2f} sequences of "
        f"{est.max_model_len:,} tokens at once."
    )
    print(f"Longest context that fits: {est.max_fitting_len:,} tokens.")
    if est.profile_peak > est.cached_peak:
        print(
            "This is the first start, when vLLM compiles the model. A start that "
            "loads it from vLLM's compile cache leaves "
            f"{(est.profile_peak - est.cached_peak) / GIB:.2f} GiB more for the KV cache."
        )
    if setup.tp > 1 and not setup.enforce_eager:
        how = (
            "with peer-to-peer access (vLLM's custom all-reduce)"
            if setup.p2p
            else "without peer-to-peer access (NCCL all-reduce; --p2p if they have it)"
        )
        print(f"CUDA graphs assume GPUs {how}.")
    gaps = serve.unmodeled(model)
    for reason in gaps:
        print(f"Not modeled: {reason}.")
    # vLLM refuses to start if the budget is more than is free at startup.
    starts = est.context + est.requested <= setup.gpu_mem
    if not starts:
        print(
            "vLLM won't start: the budget is more than the memory still free "
            "after the CUDA context. Lower --gpu-memory-utilization."
        )
    # Unlike training, what is not modeled here can go either way: a sliding
    # window needs fewer blocks per sequence, MLA a different page size.
    if gaps:
        fits = "unknown, because of what is listed above"
    else:
        fits = "yes" if starts and est.fits else "no"
    print(f"max_model_len {est.max_model_len:,} fits: {fits}")
    _print_serve_calibration()
    # No command when the numbers can't be trusted or nothing fits.
    if gaps or not starts or est.max_fitting_len == 0:
        return
    length = min(est.max_model_len, est.max_fitting_len)
    print()
    if not est.fits:
        print(f"The longest context that fits instead, {length:,} tokens:")
    print(serve.command(args.model, setup, length))


def _print_serve_calibration() -> None:
    cal = (CALIBRATION or {}).get("serving")
    if cal:
        prov = cal["provenance"]
        err = cal["kv_error"]["max_abs_error"]
        print(
            f"Calibrated against vLLM {', '.join(prov['vllm'])} on "
            f"{', '.join(prov['gpu'])}: KV cache memory within {err:.1%} on "
            f"{cal['kv_error']['runs']} runs. Other GPUs and versions are "
            "extrapolated."
        )
    else:
        print(
            "Not yet calibrated against vLLM: CUDA graphs and vLLM's other "
            "buffers count as 0, so the KV cache is overestimated."
        )


def _add_common(parser: argparse.ArgumentParser) -> None:
    """Options shared by the estimate and recommend commands."""
    parser.add_argument("model", help="Hub model id (org/name) or a local folder")
    parser.add_argument("--revision", default="main", help="Hub branch, tag or commit")
    parser.add_argument(
        "--gpus", type=int, default=1, help="number of GPUs (default 1)"
    )
    parser.add_argument("--gpu-mem", type=float, help="memory per GPU in GiB, e.g. 16")
    parser.add_argument(
        "--lora-rank", type=int, help="LoRA rank on q/k/v/o; omit for full"
    )
    parser.add_argument("--dtype", default="bf16", choices=sorted(DTYPE_BYTES))
    parser.add_argument(
        "--seq-len", type=int, default=2048, help="tokens per sequence (default 2048)"
    )
    parser.add_argument(
        "--micro-batch", type=int, default=1, help="sequences per GPU per step"
    )
    parser.add_argument(
        "--grad-accum", type=int, default=1, help="micro-batches per optimizer step"
    )
    parser.add_argument("--attn", default="sdpa", choices=["sdpa", "eager"])
    parser.add_argument(
        "--loss-tokens",
        type=int,
        help="loss on the last N tokens only (logits_to_keep=N + 1); default all",
    )


def _load(args, **setup):
    """The Setup from the common options plus `setup`, and the model."""
    try:
        s = Setup(
            num_gpus=args.gpus,
            lora_rank=args.lora_rank,
            dtype=args.dtype,
            micro_batch=args.micro_batch,
            seq_len=args.seq_len,
            attn=args.attn,
            grad_accum=args.grad_accum,
            loss_tokens=args.loss_tokens,
            **setup,
        )
        config, tensors = hub.load(args.model, revision=args.revision)
        return s, from_config(args.model, config, tensors)
    except (ValueError, OSError) as err:
        sys.exit(f"fitcheck: {err}")


def _print_model(model) -> None:
    kv = f" ({model.num_kv_heads} KV)" if model.num_kv_heads != model.num_heads else ""
    print(
        f"{model.name}: {_count(model.num_params)} params, {model.num_layers} layers, "
        f"hidden {model.hidden_size}, {model.num_heads} heads{kv} of {model.head_dim}"
    )


def _print_caveats(model, setup, args) -> None:
    """What the estimate leaves out or assumes about this model and setup."""
    for reason in unmodeled(model, setup):
        print(f"Not modeled: {reason}.")
    if args.lora_rank is not None:
        # Group targets missing from the same layers into one line.
        gaps = {}
        for target, layers in model.lora_missing.items():
            gaps.setdefault(tuple(layers), []).append(target)
        for layers, targets in gaps.items():
            print(
                f"LoRA: {len(layers)} of {model.num_layers} layers have no "
                f"{', '.join(targets)} (layers {_ranges(layers)}); only the "
                "targets found are counted."
            )
    if model.family == "qwen3_5":
        print(
            "Linear-attention layers are counted for transformers' PyTorch "
            "fallback, used when flash-linear-attention is not installed."
        )


def _setup_label(s: Setup) -> str:
    parts = [f"ZeRO-{s.zero_stage}"]
    if s.offload_param:
        parts.append("offload optimizer and params")
    elif s.offload_optimizer:
        parts.append("offload optimizer")
    if s.checkpointing:
        parts.append("checkpointing")
    return ", ".join(parts)


def _print_calibration() -> None:
    if CALIBRATION:
        prov = CALIBRATION["provenance"]
        err = CALIBRATION["allocated_error"]
        held = (
            f"; allocated memory within {err['max_abs_error']:.0%} on "
            f"{err['runs']} measured runs, the allocator may reserve more"
        )
        print(
            f"Calibrated on {', '.join(prov['models'])} runs on {', '.join(prov['gpu'])}"
            f"{held}. Other models and GPUs are extrapolated."
        )
    else:
        print("Not yet calibrated against measured runs.")


def _count(n: int) -> str:
    return f"{n / 1e9:.2f}B" if n >= 1e9 else f"{n / 1e6:.1f}M"


def _ranges(ns) -> str:
    """[0, 1, 2, 4, 5, 7] -> "0-2, 4-5, 7"."""
    out, start = [], ns[0]
    for a, b in zip(ns, [*ns[1:], None]):
        if b != a + 1:
            out.append(f"{start}-{a}" if a > start else f"{start}")
            start = b
    return ", ".join(out)
