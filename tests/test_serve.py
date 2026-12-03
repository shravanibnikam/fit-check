import pytest

from fitcheck import serve
from fitcheck.model import Model, from_config

GIB = 2**30

QWEN_CONFIG = {
    "model_type": "qwen2",
    "hidden_size": 896,
    "num_hidden_layers": 24,
    "num_attention_heads": 14,
    "num_key_value_heads": 2,
    "vocab_size": 151936,
    "max_position_embeddings": 32768,
}


def qwen(**over) -> Model:
    """Qwen2.5-0.5B's shapes, read from the Hub headers."""
    fields = {
        "name": "Qwen/Qwen2.5-0.5B",
        "num_params": 494_032_768,
        "hidden_size": 896,
        "num_layers": 24,
        "num_heads": 14,
        "num_kv_heads": 2,
        "head_dim": 64,
        "config": QWEN_CONFIG,
        "kv_proj_params": 5_511_168,
        "vocab_params": 136_134_656,
        "replicated_params": 43_904,
    }
    fields.update(over)
    return Model(**fields)


def test_weights_tp1_is_params_plus_rotary_cache():
    # 494,032,768 params + 32768 * 64 rotary cos/sin = 496,129,920 elements.
    # tp 1 splits nothing, and 151936 is a multiple of 64, so no padding.
    assert serve.weights_per_gpu(qwen(), 1, 2) == 496_129_920 * 2


def test_weights_tp2_keeps_one_kv_head_per_gpu():
    # 2 KV heads / 2 = 1 per GPU, so the K/V projections are split in half:
    #   kv       = 5,511,168 * 1 // 2                      =   2,755,584
    #   split    = 494,032,768 - 136,134,656 - 5,511,168 - 43,904
    #            = 352,343,040, halved                     = 176,171,520
    #   vocab    = 136,134,656 // 2                        =  68,067,328
    #   whole    = replicated                              =      43,904
    #   rotary   = 32768 * 64                              =   2,097,152
    # Sum 249,135,488 elements, 2 bytes each.
    assert serve.weights_per_gpu(qwen(), 2, 2) == 249_135_488 * 2


def test_weights_one_kv_head_at_tp2_replicates_and_vocab_is_padded():
    cfg = {"vocab_size": 100}  # no max_position_embeddings: no rotary cache
    m = Model(
        name="t",
        num_params=10_000,
        hidden_size=64,
        num_layers=2,
        num_heads=4,
        num_kv_heads=1,
        head_dim=16,
        config=cfg,
        kv_proj_params=400,
        vocab_params=1000,
        replicated_params=100,
    )
    # 1 KV head at tp 2: every GPU keeps the whole head, kv = 400 * 1 // 1 = 400.
    # split  = 10,000 - 1000 - 400 - 100 = 8500, halved = 4250.
    # vocab 100 pads to 128: 1000 * 128 // 100 = 1280, halved = 640.
    # 4250 + 400 + 100 + 640 = 5390 elements * 2 bytes.
    assert serve.kv_heads_per_gpu(m, 2) == 1
    assert serve.weights_per_gpu(m, 2, 2) == 5390 * 2


def test_weights_skip_a_stored_head_that_config_ties():
    # Qwen3-1.7B stores lm_head.weight but ties it in config.json: vLLM
    # shares the embedding and never loads the head, so drop one of the two
    # equal vocab tensors (68,067,328 elements) from the tp 1 count above.
    m = qwen(config={**QWEN_CONFIG, "tie_word_embeddings": True}, tied_embeddings=False)
    assert serve.weights_per_gpu(m, 1, 2) == (496_129_920 - 68_067_328) * 2


def test_kv_heads_per_gpu():
    assert serve.kv_heads_per_gpu(qwen(), 1) == 2
    assert serve.kv_heads_per_gpu(qwen(), 2) == 1
    assert serve.kv_heads_per_gpu(qwen(num_kv_heads=1), 2) == 1


MIB = 2**20
QWEN_MLP = {**QWEN_CONFIG, "intermediate_size": 4864}


def test_profile_peak_tp1_cached_is_the_sampler():
    # R = min(2048, 256) = 256 requests, V = 151936 (a multiple of 64).
    #   logits [256, V] fp16 = 77,791,232 B, >= 20 MiB: 38 whole 2 MiB pages
    #   hidden states [2048, 896] fp16 = 3,670,016 B; rows [256, 896] = 458,752 B
    # Forward: 2048 * 2 * (3 * 4864 + 896 + 2 * 896) = 70,778,880 B, smaller.
    m = qwen(config=QWEN_MLP)
    setup = serve.ServeSetup(gpu_mem=GIB)
    sampler = 38 * 2 * MIB + 3_670_016 + 458_752
    assert serve.profile_peak(m, setup, 2, cached=True) == sampler
    eager = serve.ServeSetup(gpu_mem=GIB, enforce_eager=True)
    assert serve.profile_peak(m, eager, 2) == sampler


def test_profile_peak_tp1_first_start_is_the_compile_copy():
    # Embedding copy [V, 896] fp16 = 272,269,312 B -> 130 pages of 2 MiB,
    # plus the embedding output [2048, 896] = 3,670,016 B.
    m = qwen(config=QWEN_MLP)
    setup = serve.ServeSetup(gpu_mem=GIB)
    assert serve.profile_peak(m, setup, 2) == 130 * 2 * MIB + 3_670_016


def test_profile_peak_tp2_is_the_gathered_logits():
    # Shard [256, V/2] = 38,895,616 B -> 19 pages of 2 MiB; the gather buffer
    # and the [256, V] copy, 38 pages each; plus the hidden states and rows.
    # No compile term at tp 2.
    m = qwen(config=QWEN_MLP)
    setup = serve.ServeSetup(gpu_mem=GIB, tp=2)
    expected = (19 + 2 * 38) * 2 * MIB + 3_670_016 + 458_752
    assert serve.profile_peak(m, setup, 2) == expected


def test_penalty_buffers_scale_with_max_num_seqs():
    # 256 * (151936 counts + 4748 bitmask words) * 4 bytes
    setup = serve.ServeSetup(gpu_mem=GIB)
    assert serve.penalty_buffer_bytes(qwen(), setup) == 256 * (151_936 + 4_748) * 4
    est = serve.estimate(qwen(), setup, dict.fromkeys(CONSTANT_NAMES, 0))
    assert est.persistent == 256 * (151_936 + 4_748) * 4


CONSTANT_NAMES = (
    "context_bytes",
    "persistent_bytes",
    "cudagraph_base_bytes",
    "cudagraph_per_graph_bytes",
    "cudagraph_nccl_per_graph_bytes",
)


def test_cudagraph_count():
    # max_num_seqs 256: sizes 1, 2, 4, 8..248 by 8, 256..512 by 16 = 51
    # piecewise graphs, and the 35 sizes up to 256 get a full decode graph.
    assert serve.cudagraph_count(serve.ServeSetup(gpu_mem=GIB)) == 51 + 35
    # max_num_seqs 64: up to 128, 19 sizes, 11 of them up to 64.
    assert (
        serve.cudagraph_count(serve.ServeSetup(gpu_mem=GIB, max_num_seqs=64)) == 19 + 11
    )
    # 100 batched tokens cap the sizes at 100 and add 100: 1, 2, 4, 8..96, 100.
    few = serve.ServeSetup(gpu_mem=GIB, max_num_batched_tokens=100)
    assert serve.cudagraph_count(few) == 16 + 16
    assert serve.cudagraph_count(serve.ServeSetup(gpu_mem=GIB, enforce_eager=True)) == 0


def test_cudagraph_bytes_add_nccl_cost_only_without_p2p():
    c = {
        "cudagraph_base_bytes": 1000,
        "cudagraph_per_graph_bytes": 10,
        "cudagraph_nccl_per_graph_bytes": 5,
    }
    one = serve.ServeSetup(gpu_mem=GIB)
    assert serve.cudagraph_bytes(one, c) == 1000 + 86 * 10
    nccl = serve.ServeSetup(gpu_mem=GIB, tp=2)
    assert serve.cudagraph_bytes(nccl, c) == 1000 + 86 * 15
    p2p = serve.ServeSetup(gpu_mem=GIB, tp=2, p2p=True)
    assert serve.cudagraph_bytes(p2p, c) == 1000 + 86 * 10
    eager = serve.ServeSetup(gpu_mem=GIB, enforce_eager=True)
    assert serve.cudagraph_bytes(eager, c) == 0


@pytest.fixture
def fixed_peak(monkeypatch):
    monkeypatch.setattr(serve, "profile_peak", lambda *a, **k: 7_740_160)
    monkeypatch.setattr(serve, "penalty_buffer_bytes", lambda *a: 0)


def test_estimate_tp1(fixed_peak):
    setup = serve.ServeSetup(
        gpu_mem=4_000_000_000,
        gpu_memory_utilization=0.5,
        dtype="fp16",
        max_model_len=4096,
    )
    est = serve.estimate(qwen(), setup)
    # budget 4e9 * 0.5 = 2,000,000,000
    # weights 496,129,920 * 2 = 992,259,840; peak 7,740,160
    # kv_memory = 2e9 - 992,259,840 - 7,740,160 = 1,000,000,000
    assert est.requested == 2_000_000_000
    assert est.weights == 992_259_840
    assert est.kv_memory == 1_000_000_000
    # per token: 24 layers * 2 (K and V) * 2 KV heads * 64 * 2 bytes = 12,288
    assert est.kv_bytes_per_token == 12_288
    # block = 16 * 12,288 = 196,608 bytes; 1e9 // 196,608 = 5086
    assert est.num_blocks == 5086
    # max_model_len 4096 = 256 blocks: 5086 / 256 sequences, 5086 * 16 tokens.
    assert est.max_concurrency == 5086 / 256
    assert est.tokens == 81_376
    # one block is the null block: (5086 - 1) * 16
    assert est.max_fitting_len == 81_360
    assert est.fits


def test_estimate_tokens_for_a_length_that_is_not_a_block_multiple(fixed_peak):
    setup = serve.ServeSetup(
        gpu_mem=4_000_000_000,
        gpu_memory_utilization=0.5,
        dtype="fp16",
        max_model_len=1000,
    )
    est = serve.estimate(qwen(), setup)
    # ceil(1000 / 16) = 63 blocks per sequence; int(5086 / 63 * 1000) = 80,730
    assert est.tokens == 80_730


def test_estimate_does_not_fit_when_max_model_len_exceeds_the_cache(fixed_peak):
    setup = serve.ServeSetup(
        gpu_mem=4_000_000_000,
        gpu_memory_utilization=0.5,
        dtype="fp16",
        max_model_len=100_000,
    )
    est = serve.estimate(qwen(), setup)
    assert est.max_fitting_len == 81_360
    assert not est.fits


def test_estimate_tp2_halves_kv_bytes_per_token(fixed_peak):
    setup = serve.ServeSetup(gpu_mem=4_000_000_000, tp=2, dtype="fp16")
    # 24 * 2 * 1 KV head * 64 * 2 bytes = 6144
    assert serve.estimate(qwen(), setup).kv_bytes_per_token == 6_144


def test_estimate_kv_cache_dtype_overrides_model_dtype(fixed_peak):
    setup = serve.ServeSetup(gpu_mem=4_000_000_000, dtype="fp16", kv_cache_dtype="fp32")
    # 24 * 2 * 2 * 64 * 4 bytes = 24,576
    assert serve.estimate(qwen(), setup).kv_bytes_per_token == 24_576


def test_negative_kv_memory_gives_zero_blocks(fixed_peak):
    # 1e9 - 992,259,840 - 7,740,160 = 0, so one byte less is negative:
    setup = serve.ServeSetup(
        gpu_mem=10**9 - 1, gpu_memory_utilization=1.0, dtype="fp16", max_model_len=4096
    )
    est = serve.estimate(qwen(), setup)
    assert est.kv_memory == -1
    assert est.num_blocks == 0
    assert est.max_fitting_len == 0
    assert est.max_concurrency == 0
    assert est.tokens == 0
    assert not est.fits


def test_requested_is_rounded_up(fixed_peak):
    setup = serve.ServeSetup(
        gpu_mem=1001, gpu_memory_utilization=0.92, dtype="fp16", max_model_len=16
    )
    # 1001 * 0.92 = 920.92 -> 921
    assert serve.estimate(qwen(), setup).requested == 921


def test_estimate_needs_a_context_length(fixed_peak):
    m = qwen(config={**QWEN_CONFIG, "max_position_embeddings": None})
    with pytest.raises(ValueError, match="max_model_len"):
        serve.estimate(m, serve.ServeSetup(gpu_mem=4 * GIB))


def test_estimate_defaults_to_max_position_embeddings(fixed_peak):
    est = serve.estimate(qwen(), serve.ServeSetup(gpu_mem=4 * GIB))
    assert est.max_model_len == 32768


def test_check_tp_rejects_heads_that_do_not_divide(fixed_peak):
    with pytest.raises(ValueError, match="tensor parallel size 4"):
        # 14 heads % 4 != 0
        serve.estimate(qwen(), serve.ServeSetup(gpu_mem=4 * GIB, tp=4))


def test_check_tp_rejects_kv_heads_that_neither_divide_nor_are_divided():
    # 12 heads split by 3, but 2 KV heads: 2 % 3 != 0 and 3 % 2 != 0.
    m = qwen(num_heads=12, num_kv_heads=2)
    with pytest.raises(ValueError, match="KV heads"):
        serve._check_tp(m, 3)


def test_check_tp_accepts_tp_that_is_a_multiple_of_kv_heads():
    # 8 heads, 2 KV heads, tp 4: 4 % 2 == 0, so KV heads are replicated.
    serve._check_tp(qwen(num_heads=8, num_kv_heads=2), 4)


def test_unmodeled_is_empty_for_plain_qwen2():
    assert serve.unmodeled(qwen()) == ()


def test_unmodeled_unsupported_family():
    m = qwen(config={**QWEN_CONFIG, "model_type": "gemma4_text"})
    (reason,) = serve.unmodeled(m)
    assert "'gemma4_text'" in reason


def test_unmodeled_moe():
    m = qwen(config={**QWEN_CONFIG, "model_type": "llama", "num_local_experts": 8})
    (reason,) = serve.unmodeled(m)
    assert "only dense models" in reason


def test_unmodeled_mla():
    m = qwen(config={**QWEN_CONFIG, "model_type": "llama", "kv_lora_rank": 512})
    (reason,) = serve.unmodeled(m)
    assert "only dense models" in reason


def test_unmodeled_sliding_window():
    mistral = qwen(
        config={**QWEN_CONFIG, "model_type": "mistral", "sliding_window": 4096}
    )
    (reason,) = serve.unmodeled(mistral)
    assert reason.startswith("sliding-window")
    qwen2 = qwen(config={**QWEN_CONFIG, "use_sliding_window": True})
    (reason,) = serve.unmodeled(qwen2)
    assert reason.startswith("sliding-window")


def test_unmodeled_passes_quantized_reason_through():
    note = "quantized weights (gptq): sizes are wrong"
    assert serve.unmodeled(qwen(unmodeled=(note, "something else"))) == (note,)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dtype": "int8"},
        {"kv_cache_dtype": "fp8"},
        {"gpu_memory_utilization": 0},
        {"gpu_memory_utilization": 1.5},
        {"tp": 0},
        {"gpu_mem": 0},
        {"max_num_seqs": 0},
        {"max_num_batched_tokens": 0},
        {"max_model_len": 0},
    ],
)
def test_setup_validation(kwargs):
    with pytest.raises(ValueError):
        serve.ServeSetup(**{"gpu_mem": GIB, **kwargs})


def test_command_tp1():
    setup = serve.ServeSetup(gpu_mem=GIB, dtype="fp16")
    assert serve.command("Qwen/Qwen2.5-0.5B", setup, 4096) == (
        "vllm serve Qwen/Qwen2.5-0.5B \\\n"
        "    --dtype half \\\n"
        "    --max-model-len 4096 \\\n"
        "    --gpu-memory-utilization 0.92 \\\n"
        "    --max-num-seqs 256 \\\n"
        "    --max-num-batched-tokens 2048"
    )


def test_command_tp2_enforce_eager():
    setup = serve.ServeSetup(
        gpu_mem=GIB, tp=2, dtype="bf16", enforce_eager=True, kv_cache_dtype="fp16"
    )
    assert serve.command("a/b", setup, 1000) == (
        "vllm serve a/b \\\n"
        "    --dtype bfloat16 \\\n"
        "    --kv-cache-dtype half \\\n"
        "    --max-model-len 1000 \\\n"
        "    --gpu-memory-utilization 0.92 \\\n"
        "    --max-num-seqs 256 \\\n"
        "    --max-num-batched-tokens 2048 \\\n"
        "    --tensor-parallel-size 2 \\\n"
        "    --enforce-eager"
    )


def test_from_config_counts_serving_tensors():
    shapes = {
        "model.embed_tokens.weight": [100, 8],  # 800, vocab
        "lm_head.weight": [100, 8],  # 800, vocab
        "model.layers.0.self_attn.k_proj.weight": [4, 8],  # 32
        "model.layers.0.self_attn.k_proj.bias": [4],  # 4
        "model.layers.0.self_attn.v_proj.weight": [4, 8],  # 32
        "model.layers.0.self_attn.v_proj.bias": [4],  # 4
        "model.layers.0.self_attn.q_proj.weight": [8, 8],
        "model.layers.0.self_attn.q_proj.bias": [8],  # split with q: not replicated
        "model.layers.0.self_attn.o_proj.weight": [8, 8],
        "model.layers.0.self_attn.o_proj.bias": [8],  # replicated
        "model.layers.0.mlp.down_proj.weight": [8, 16],
        "model.layers.0.mlp.down_proj.bias": [8],  # replicated
        "model.layers.0.input_layernorm.weight": [8],  # replicated
        "model.layers.0.post_attention_layernorm.weight": [8],  # replicated
        "model.norm.weight": [8],  # replicated
    }
    tensors = {k: {"dtype": "BF16", "shape": v} for k, v in shapes.items()}
    cfg = {
        "hidden_size": 8,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
    }
    m = from_config("t", cfg, tensors)
    assert m.kv_proj_params == 32 + 4 + 32 + 4
    assert m.vocab_params == 800 + 800
    assert m.replicated_params == 8 + 8 + 8 + 8 + 8
