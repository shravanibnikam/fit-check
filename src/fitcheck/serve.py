"""vLLM serving memory per GPU: weights, KV cache, and what fits.

Follows how vLLM v0.32.0 sizes its KV cache at startup (derivation and
sources in docs/memory-model.md, "Serving"):

    requested = ceil(total * gpu_memory_utilization)
    kv_memory = requested - weights - persistent - profile_peak - cudagraphs
    num_blocks = kv_memory // (block_size * KV bytes per token)

(determine_available_memory in vllm/v1/worker/gpu_worker.py,
memory_profiling in vllm/utils/mem_utils.py, get_kv_cache_config_from_groups
in vllm/v1/core/kv_cache_utils.py.) Only dense models whose every layer is
full softmax attention are modeled.
"""

import math
from dataclasses import dataclass

from fitcheck.activations import _windows
from fitcheck.estimate import CALIBRATION
from fitcheck.model import EXPERT_FIELDS, Model

MIB = 1024**2
DTYPE_BYTES = {"fp16": 2, "bf16": 2, "fp32": 4}
# vLLM's --dtype names for FitCheck's.
VLLM_DTYPE = {"fp16": "half", "bf16": "bfloat16", "fp32": "float32"}
# VocabParallelEmbedding pads the vocabulary to a multiple of this
# (DEFAULT_VOCAB_PADDING_SIZE in vocab_parallel_embedding.py).
VOCAB_PADDING = 64
# Architectures whose decoder layer is attention plus a gated MLP, with every
# layer's K/V cached for every token, as vLLM runs them.
DENSE_TYPES = ("llama", "mistral", "qwen2", "qwen3")


def _serving_constants() -> dict:
    return (CALIBRATION or {}).get("serving", {})


# CALIBRATE: fitted by `fitcheck calibrate` from vLLM's own startup log on a
# T4. Until then they are 0 and the KV cache is overestimated.
_C = _serving_constants()
# Device memory in use before vLLM's first snapshot (CUDA context, NCCL). Not
# taken from the budget, but vLLM refuses to start if the budget is larger
# than what is still free (request_memory in vllm/v1/worker/utils.py).
CONTEXT_BYTES = _C.get("context_bytes", 0)
# Memory vLLM holds after its profile run besides the weights and the
# buffers counted below: cuBLAS and Triton workspaces, kernels, allocator
# rounding.
PERSISTENT_BYTES = _C.get("persistent_bytes", 0)
# vLLM's estimate of CUDA graph memory, taken from the budget before the KV
# cache (profile_cudagraph_memory in gpu_model_runner.py). 0 with
# --enforce-eager.
CUDAGRAPH_BYTES = _C.get("cudagraph_bytes", 0)


@dataclass(frozen=True)
class ServeSetup:
    gpu_mem: int  # bytes per GPU, the total torch.cuda.mem_get_info reports
    tp: int = 1  # --tensor-parallel-size
    gpu_memory_utilization: float = 0.92
    max_model_len: int | None = None  # None: the model's max_position_embeddings
    max_num_seqs: int = 256
    max_num_batched_tokens: int = 2048  # vllm serve's default below 70 GiB
    dtype: str = "fp16"
    kv_cache_dtype: str = "auto"  # "auto" is the model dtype
    block_size: int = 16
    enforce_eager: bool = False

    def __post_init__(self):
        if self.dtype not in DTYPE_BYTES:
            raise ValueError(f"dtype must be one of {sorted(DTYPE_BYTES)}")
        if self.kv_cache_dtype not in ("auto", *DTYPE_BYTES):
            raise ValueError("kv_cache_dtype must be auto, fp16, bf16 or fp32")
        if not 0 < self.gpu_memory_utilization <= 1:
            raise ValueError("gpu_memory_utilization must be in (0, 1]")
        if self.tp < 1 or self.gpu_mem <= 0:
            raise ValueError("tp and gpu_mem must be positive")
        if self.max_num_seqs < 1 or self.max_num_batched_tokens < 1:
            raise ValueError("max_num_seqs and max_num_batched_tokens must be positive")
        if self.max_model_len is not None and self.max_model_len < 1:
            raise ValueError("max_model_len must be at least 1")


@dataclass(frozen=True)
class ServeEstimate:
    """Bytes per GPU unless named otherwise."""

    weights: int  # weights and the rotary cos/sin cache
    persistent: int
    profile_peak: int
    cudagraphs: int
    requested: int  # the gpu_memory_utilization budget
    kv_memory: int  # what is left for the KV cache, negative if nothing is
    kv_bytes_per_token: int
    block_size: int
    num_blocks: int
    max_model_len: int  # the context length vLLM is started with
    context: int  # device memory in use before the budget is taken

    @property
    def max_concurrency(self) -> float:
        """Sequences of max_model_len tokens at once, as vLLM logs it
        (get_max_concurrency_for_kv_cache_config in kv_cache_utils.py)."""
        return self.num_blocks / math.ceil(self.max_model_len / self.block_size)

    @property
    def tokens(self) -> int:
        """KV cache size in tokens, as vLLM logs it (get_kv_cache_capacity)."""
        return int(self.max_concurrency * self.max_model_len)

    @property
    def max_fitting_len(self) -> int:
        """The longest max_model_len vLLM starts with. One sequence must fit
        beside the null block that BlockPool holds back
        (check_enough_kv_cache_memory in kv_cache_utils.py)."""
        return max(self.num_blocks - 1, 0) * self.block_size

    @property
    def fits(self) -> bool:
        return self.max_fitting_len >= self.max_model_len


def unmodeled(model: Model) -> tuple[str, ...]:
    """What the serving estimate leaves out for this model, in plain words."""
    cfg = model.config
    kind = cfg.get("model_type")
    out = tuple(r for r in model.unmodeled if r.startswith("quantized"))
    if kind not in DENSE_TYPES or _moe(cfg) or cfg.get("kv_lora_rank"):
        name = repr(kind) if kind else "this model"
        reason = (
            f"vLLM serving of {name}: only dense models with full attention "
            f"in every layer ({', '.join(DENSE_TYPES)}) are modeled"
        )
        out += (reason,)
    elif any(_windows(cfg, model.num_layers)) or cfg.get("use_sliding_window"):
        reason = (
            "sliding-window layers: vLLM's hybrid KV cache manager sizes them "
            "differently, and FitCheck does not model that yet"
        )
        out += (reason,)
    return out


def kv_heads_per_gpu(model: Model, tp: int) -> int:
    """K/V heads each GPU caches. With fewer KV heads than GPUs, each head is
    replicated (QKVParallelLinear in linear.py, get_num_kv_heads in
    vllm/config/model.py)."""
    return max(1, model.num_kv_heads // tp)


def weights_per_gpu(model: Model, tp: int, b: int) -> int:
    """Weight bytes on each GPU under vLLM's tensor parallelism.

    Column- and row-parallel linears split by tp. K/V projections split by KV
    head, or are replicated when there are fewer KV heads than GPUs. The
    embedding and an untied head pad the vocabulary to a multiple of 64 and
    split it. Norms and row-parallel biases stay whole.
    """
    vocab = model.config.get("vocab_size")
    padded = model.vocab_params
    if vocab:
        padded = padded * _pad(vocab, VOCAB_PADDING) // vocab
    kv_heads = kv_heads_per_gpu(model, tp)
    kv = model.kv_proj_params * kv_heads // model.num_kv_heads
    split = model.num_params - model.vocab_params - model.kv_proj_params
    split -= model.replicated_params
    elements = split // tp + kv + model.replicated_params + padded // tp
    # One rotary cos/sin cache for the whole model, in the model dtype:
    # max_position_embeddings x rotary_dim (RotaryEmbeddingBase in
    # rotary_embedding/base.py; get_rope shares one instance).
    cfg = model.config
    rotary = int(model.head_dim * cfg.get("partial_rotary_factor", 1))
    elements += cfg.get("max_position_embeddings", 0) * rotary
    return elements * b


def estimate(
    model: Model, setup: ServeSetup, constants: dict | None = None
) -> ServeEstimate:
    """constants: context_bytes, persistent_bytes, cudagraph_bytes to use
    instead of the module's (`fitcheck calibrate` passes the ones it fits)."""
    c = constants or {
        "context_bytes": CONTEXT_BYTES,
        "persistent_bytes": PERSISTENT_BYTES,
        "cudagraph_bytes": CUDAGRAPH_BYTES,
    }
    b = DTYPE_BYTES[setup.dtype]
    kv_b = b if setup.kv_cache_dtype == "auto" else DTYPE_BYTES[setup.kv_cache_dtype]
    _check_tp(model, setup.tp)
    max_len = setup.max_model_len or model.config.get("max_position_embeddings")
    if not max_len:
        raise ValueError(
            "config.json has no max_position_embeddings; give max_model_len"
        )

    weights = weights_per_gpu(model, setup.tp, b)
    peak = profile_peak(model, setup, b)
    graphs = 0 if setup.enforce_eager else c["cudagraph_bytes"]
    requested = math.ceil(setup.gpu_mem * setup.gpu_memory_utilization)
    kv_memory = requested - weights - c["persistent_bytes"] - peak - graphs

    # One page per layer per block: block_size tokens of K and V for this
    # GPU's heads (AttentionSpec.page_size_bytes in vllm/v1/kv_cache_interface.py).
    per_token = model.num_layers * 2 * kv_heads_per_gpu(model, setup.tp)
    per_token *= model.head_dim * kv_b
    num_blocks = max(kv_memory, 0) // (per_token * setup.block_size)
    return ServeEstimate(
        weights=weights,
        persistent=c["persistent_bytes"],
        profile_peak=peak,
        cudagraphs=graphs,
        requested=requested,
        kv_memory=kv_memory,
        kv_bytes_per_token=per_token,
        block_size=setup.block_size,
        num_blocks=num_blocks,
        max_model_len=max_len,
        context=c["context_bytes"],
    )


def profile_peak(model: Model, setup: ServeSetup, b: int) -> int:
    """Transient memory of vLLM's startup profile run, above what stays
    allocated after it: the larger of the sampler's and the forward pass's.
    See "Serving" in docs/memory-model.md.

    The profile run is one forward pass over max_num_batched_tokens tokens
    split into R requests, then the sampler, twice, on each request's last
    token (profile_run and _dummy_sampler_run in gpu_model_runner.py).
    """
    t = setup.max_num_batched_tokens
    r = min(t, setup.max_num_seqs)
    h = model.hidden_size
    vocab = model.config.get("vocab_size", 0)
    padded = _pad(vocab, VOCAB_PADDING)
    # Sampler, at random_sample's q. Every rank gathers the full logits
    # (use_all_gather on CUDA), so this doesn't shrink with tp. Alive: the
    # logits in the model dtype, then three fp32 [R, V] tensors: the fp32
    # cast (Sampler.forward), softmax probs (forward_native) and q
    # (random_sample). Top-k/top-p runs in place in Triton, without a sort.
    # Also the forward's hidden states [T, h], the last-token rows [R, h] and
    # their rand_like copy.
    sampler = _alloc(r * padded * b) + 3 * _alloc(4 * r * vocab)
    sampler += _alloc(t * h * b) + 2 * _alloc(r * h * b)
    # Forward, in the MLP of a layer, as torch.compile runs it: gate_up
    # [T, 2I/tp], the SiLU-and-mul output [T, I/tp], the attention output
    # [T, q/tp] and two residuals [T, h]. Inferred from the graph, not traced.
    inter = model.config.get("intermediate_size", 0)
    q = model.num_heads * model.head_dim
    forward = t * b * ((3 * inter + q) // setup.tp + 2 * h)
    return max(sampler, forward)


def _alloc(n: int) -> int:
    """Bytes PyTorch's allocator counts for an n-byte tensor while vLLM
    profiles with max_split_size_mb=20 (gpu_worker._scoped_allocator_max_split):
    blocks of 20 MiB or more are never split, so they count as their whole
    segment, rounded up to 2 MiB (CUDACachingAllocator.cpp, should_split and
    get_allocation_size). Smaller ones round up to 512 bytes."""
    if n >= 20 * MIB:
        return _pad(n, 2 * MIB)
    return _pad(n, 512)


def command(model_id: str, setup: ServeSetup, max_model_len: int) -> str:
    """The `vllm serve` command for this setup."""
    parts = [f"vllm serve {model_id}", f"--dtype {VLLM_DTYPE[setup.dtype]}"]
    if setup.kv_cache_dtype != "auto":
        parts.append(f"--kv-cache-dtype {VLLM_DTYPE[setup.kv_cache_dtype]}")
    parts.append(f"--max-model-len {max_model_len}")
    parts.append(f"--gpu-memory-utilization {setup.gpu_memory_utilization:g}")
    parts.append(f"--max-num-seqs {setup.max_num_seqs}")
    parts.append(f"--max-num-batched-tokens {setup.max_num_batched_tokens}")
    if setup.tp > 1:
        parts.append(f"--tensor-parallel-size {setup.tp}")
    if setup.enforce_eager:
        parts.append("--enforce-eager")
    return " \\\n    ".join(parts)


def _check_tp(model: Model, tp: int) -> None:
    # vLLM's own checks: heads split evenly, and KV heads either split evenly
    # or divide tp (verify_with_parallel_config in config/model.py, divide()
    # in QKVParallelLinear).
    kv = model.num_kv_heads
    if model.num_heads % tp or (kv % tp and tp % kv):
        raise ValueError(
            f"tensor parallel size {tp} doesn't divide {model.num_heads} "
            f"attention heads and {kv} KV heads the way vLLM needs"
        )


def _moe(cfg: dict) -> bool:
    return any((cfg.get(k) or 0) > 1 for k in EXPERT_FIELDS)


def _pad(n: int, to: int) -> int:
    return -(-n // to) * to
