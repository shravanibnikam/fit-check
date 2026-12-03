"""vLLM serving memory per GPU: weights, KV cache, and what fits.

Follows how vLLM v0.32.0 sizes its KV cache at startup (derivation and
sources in docs/memory-model.md, "Serving"):

    requested = ceil(total * gpu_memory_utilization)
    kv_memory = requested - weights - persistent - profile_peak - cudagraphs
    num_blocks = kv_memory // (block_size * KV bytes per token)

(determine_available_memory in vllm/v1/worker/gpu_worker.py,
memory_profiling in vllm/utils/mem_utils.py, get_kv_cache_config_from_groups
in vllm/v1/core/kv_cache_utils.py.) The profile run and the CUDA graph
estimate are those of vLLM's V2 model runner (vllm/v1/worker/gpu/), the
default in v0.32.0. Only dense models whose every layer is full softmax
attention are modeled.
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
# penalty buffers (penalty_buffer_bytes): the runner's input and request
# buffers, the cuBLAS workspace, allocator rounding.
PERSISTENT_BYTES = _C.get("persistent_bytes", 0)
# vLLM's estimate of CUDA graph memory, taken from the budget before the KV
# cache (profile_cudagraph_memory in vllm/v1/worker/gpu/cudagraph_utils.py).
# vLLM measures it by capturing the graphs once, so FitCheck fits it as a
# base plus a cost per graph, and a further cost per graph when tensor
# parallelism falls back to NCCL for its all-reduce. 0 with --enforce-eager.
CUDAGRAPH_BASE_BYTES = _C.get("cudagraph_base_bytes", 0)
CUDAGRAPH_PER_GRAPH_BYTES = _C.get("cudagraph_per_graph_bytes", 0)
CUDAGRAPH_NCCL_PER_GRAPH_BYTES = _C.get("cudagraph_nccl_per_graph_bytes", 0)
# vLLM's default ceiling on CUDA graph batch sizes, in tokens (1024 on
# compute capability 10.x, which FitCheck doesn't distinguish yet).
MAX_CAPTURE_SIZE = 512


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
    # The GPUs have peer-to-peer access, so with tp > 1 vLLM uses its custom
    # all-reduce. Without it (custom_all_reduce.py logs "Custom allreduce is
    # disabled"), the all-reduce runs in NCCL and the CUDA graphs take more.
    p2p: bool = False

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
    persistent: int  # penalty buffers and the other buffers vLLM keeps
    profile_peak: int  # on the first start, when vLLM compiles the model
    cached_peak: int  # when vLLM loads the compiled model from its cache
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
    vocab_params = model.vocab_params
    # A checkpoint can carry lm_head.weight although config.json ties it
    # (Qwen3-1.7B): vLLM then shares the embedding and skips the stored head
    # (load_weights in models/qwen3.py, skip_prefixes "lm_head.").
    skipped = 0
    if model.config.get("tie_word_embeddings") and not model.tied_embeddings:
        skipped = vocab_params // 2
        vocab_params -= skipped
    padded = vocab_params
    if vocab:
        padded = padded * _pad(vocab, VOCAB_PADDING) // vocab
    kv_heads = kv_heads_per_gpu(model, tp)
    kv = model.kv_proj_params * kv_heads // model.num_kv_heads
    split = model.num_params - skipped - vocab_params - model.kv_proj_params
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
    """constants: the module's CALIBRATE constants by their calibration.json
    names, to use instead (`fitcheck calibrate` passes the ones it fits)."""
    c = constants or {
        "context_bytes": CONTEXT_BYTES,
        "persistent_bytes": PERSISTENT_BYTES,
        "cudagraph_base_bytes": CUDAGRAPH_BASE_BYTES,
        "cudagraph_per_graph_bytes": CUDAGRAPH_PER_GRAPH_BYTES,
        "cudagraph_nccl_per_graph_bytes": CUDAGRAPH_NCCL_PER_GRAPH_BYTES,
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
    persistent = c["persistent_bytes"] + penalty_buffer_bytes(model, setup)
    peak = profile_peak(model, setup, b)
    graphs = cudagraph_bytes(setup, c)
    requested = math.ceil(setup.gpu_mem * setup.gpu_memory_utilization)
    kv_memory = requested - weights - persistent - peak - graphs

    # One page per layer per block: block_size tokens of K and V for this
    # GPU's heads (AttentionSpec.page_size_bytes in vllm/v1/kv_cache_interface.py).
    per_token = model.num_layers * 2 * kv_heads_per_gpu(model, setup.tp)
    per_token *= model.head_dim * kv_b
    num_blocks = max(kv_memory, 0) // (per_token * setup.block_size)
    return ServeEstimate(
        weights=weights,
        persistent=persistent,
        profile_peak=peak,
        cached_peak=profile_peak(model, setup, b, cached=True),
        cudagraphs=graphs,
        requested=requested,
        kv_memory=kv_memory,
        kv_bytes_per_token=per_token,
        block_size=setup.block_size,
        num_blocks=num_blocks,
        max_model_len=max_len,
        context=c["context_bytes"],
    )


def penalty_buffer_bytes(model: Model, setup: ServeSetup) -> int:
    """The V2 sampler's penalty state, allocated whether or not a request
    asks for penalties: output token counts [max_num_seqs, V] and a prompt
    token bitmask [max_num_seqs, V/32], both int32, on every rank
    (gpu/sample/penalties.py). 0.15 GiB at 256 sequences and Qwen's vocabulary."""
    vocab = model.config.get("vocab_size", 0)
    return setup.max_num_seqs * (vocab + -(-vocab // 32)) * 4


def profile_peak(model: Model, setup: ServeSetup, b: int, cached: bool = False) -> int:
    """Transient memory of vLLM's startup profile run, above what stays
    allocated after it: the largest of the sampler's, the forward pass's and,
    when vLLM compiles the model at TP=1 (not cached, not --enforce-eager),
    the compile's. See "Serving" in docs/memory-model.md.

    The V2 runner's profile run is one forward pass over max_num_batched_tokens
    tokens split into R requests, then the sampler once on each request's last
    token (profile_run and _dummy_sampler_run in vllm/v1/worker/gpu/model_runner.py).
    """
    t = setup.max_num_batched_tokens
    r = min(t, setup.max_num_seqs)
    h = model.hidden_size
    padded = _pad(model.config.get("vocab_size", 0), VOCAB_PADDING)
    # Sampler. The logits [R, V] stay in the model dtype, and with default
    # sampling parameters the sampler neither copies them nor runs top-k,
    # top-p or softmax: Gumbel sampling allocates under 1 MiB
    # (gpu/sample/sampler.py, gumbel.py). With tp > 1 each rank computes
    # [R, V/tp] and all-gathers them into a [tp*R, V/tp] buffer, then copies
    # that into [R, V], with the shard still alive (all_gather in
    # base_device_communicator.py). Also alive: the forward's hidden states
    # [T, h] and the last-token rows [R, h].
    sampler = _alloc(t * h * b) + _alloc(r * h * b)
    if setup.tp == 1:
        sampler += _alloc(r * padded * b)
    else:
        sampler += _alloc(r * padded // setup.tp * b) + 2 * _alloc(r * padded * b)
    # Forward, in the MLP of a layer, as torch.compile runs it: gate_up
    # [T, 2I/tp], the SiLU-and-mul output [T, I/tp], the attention output
    # [T, q/tp] and two residuals [T, h]. Inferred from the graph, not traced.
    inter = model.config.get("intermediate_size", 0)
    q = model.num_heads * model.head_dim
    forward = t * b * ((3 * inter + q) // setup.tp + 2 * h)
    peak = max(sampler, forward)
    if cached or setup.enforce_eager or setup.tp > 1:
        return peak
    # Compile. On Kaggle's T4s, every TP=1 run that compiled peaked at one
    # copy of the embedding [V, h] plus the embedding output [T, h]; runs that
    # loaded the compiled model from vLLM's cache, ran eagerly, or used TP=2
    # didn't (calibrate/results/2026-12-02-serve). Measured, not traced: which
    # step makes the copy is not known yet.
    return max(peak, _alloc(padded * h * b) + _alloc(t * h * b))


def cudagraph_count(setup: ServeSetup) -> int:
    """CUDA graphs vLLM captures: one piecewise graph per capture size, and
    a full decode graph per capture size up to max_num_seqs.

    Capture sizes are 1, 2, 4, then steps of 8 below 256 and steps of 16 from
    256, up to min(2 x max_num_seqs, 512, max_num_batched_tokens), plus
    max_num_batched_tokens and max_num_seqs when they are within it
    (_set_cudagraph_sizes in vllm/config/vllm.py; full decode graphs in
    CudaGraphManager._init_candidates, gpu/cudagraph_utils.py). Full decode
    graphs need an attention backend that supports them, as TRITON_ATTN on a
    T4 does.
    """
    if setup.enforce_eager:
        return 0
    t, seqs = setup.max_num_batched_tokens, setup.max_num_seqs
    top = min(2 * seqs, MAX_CAPTURE_SIZE, t)
    sizes = {s for s in (1, 2, 4) if s <= top}
    sizes |= set(range(8, min(top + 1, 256), 8)) | set(range(256, top + 1, 16))
    sizes |= {s for s in (t, seqs) if s <= top}
    return len(sizes) + sum(s <= seqs for s in sizes)


def cudagraph_bytes(setup: ServeSetup, c: dict) -> int:
    """vLLM's CUDA graph estimate per GPU, taken from the KV cache budget."""
    n = cudagraph_count(setup)
    if n == 0:
        return 0
    per_graph = c["cudagraph_per_graph_bytes"]
    if setup.tp > 1 and not setup.p2p:
        per_graph += c["cudagraph_nccl_per_graph_bytes"]
    return c["cudagraph_base_bytes"] + n * per_graph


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
