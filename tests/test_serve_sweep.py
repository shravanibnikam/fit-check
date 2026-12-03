import json

import serve_sweep


def test_grid_ids_are_unique_and_setups_valid():
    runs = serve_sweep.grid()
    ids = [serve_sweep.run_id(key, s) for key, s in runs]
    assert len(ids) == len(set(ids)) == 7 * len(serve_sweep.MODELS)
    assert "qwen2.5-0.5b-tp1-u0.92-seqs256-bt2048-len4096" in ids
    assert "qwen2.5-0.5b-tp2-u0.92-seqs256-bt2048-len4096" in ids
    assert all(s.dtype == "fp16" and s.max_model_len for _, s in runs)  # valid: built


def test_command_for_each_setup():
    for key, s in serve_sweep.grid():
        cmd = serve_sweep.command(key, s)
        text = " ".join(cmd)
        model, revision = serve_sweep.MODELS[key]
        assert cmd[:3] == ["vllm", "serve", model]
        assert cmd[cmd.index("--dtype") + 1] == "half"
        assert cmd[cmd.index("--max-model-len") + 1] == str(s.max_model_len)
        assert cmd[cmd.index("--revision") + 1] == revision
        assert cmd[cmd.index("--port") + 1] == str(serve_sweep.PORT)
        assert ("--tensor-parallel-size" in cmd) == (s.tp > 1)
        assert ("--enforce-eager" in cmd) == s.enforce_eager
        assert "\\" not in text and "\n" not in text


W0 = "(Worker_TP0 pid=123) DEBUG 11-15 10:00:00 [gpu_worker.py:760] "
W1 = "(Worker_TP1 pid=124) DEBUG 11-15 10:00:00 [gpu_worker.py:760] "
PROFILE = (
    "Memory profiling takes %.2f seconds. Total non KV cache memory: %sGiB; "
    "torch peak memory increase: %sGiB; total consumed (from mem_get_info): %sGiB; "
    "weights memory: %sGiB."
)
# Real V2-runner lines from the Kaggle T4 logs (calibrate/results/2026-12-02-serve).
UTIL = (
    "CUDA graph memory profiling is enabled (default since v0.21.0). The current "
    "--gpu-memory-utilization=0.9200 is equivalent to --gpu-memory-utilization=0.8690 "
    "without CUDA graph memory profiling. To maintain the same effective KV cache size "
    "as before, increase --gpu-memory-utilization to 0.9710."
)
POOL = (
    "CUDA graph pool memory: 0.32 GiB (actual), 0.74 GiB (estimated), "
    "difference: 0.42 GiB (130.3%)."
)
NO_P2P = (
    "(Worker pid=588) WARNING 12-02 22:52:49 [custom_all_reduce.py:286] Custom "
    "allreduce is disabled because your platform lacks GPU P2P capability or P2P "
    "test failed."
)
V2 = "(Worker pid=588) INFO 12-02 22:52:49 [v1/worker/gpu_worker.py:518] Using V2 Model Runner"
AOT = (
    "(EngineCore pid=939) INFO 12-02 22:54:56 [compilation/decorators.py:319] "
    "[backbone] Directly load AOT compilation from path /root/.cache/vllm/x/model"
)


def synthetic_log(cached=False):
    lines = ["INFO 11-15 10:00:00 [api_server.py:1] vLLM starting", V2, NO_P2P]
    lines += [AOT] if cached else []
    for prefix, weights in ((W0, "0.47"), (W1, "0.48")):
        lines += [
            prefix + f"Model loading took {weights} GiB memory and 3.250000 seconds",
            prefix + PROFILE % (0.5, "4.5", "1.25", "4.5", weights),
            prefix
            + "Initial free memory: 14.56 GiB; Requested memory: 0.920000 (util), 13.40 GiB",
            prefix + UTIL,
            prefix + "Available KV cache memory: 7.89 GiB",
            prefix + POOL,
        ]
    size = f"{1_234_567:,}"
    lines.append(
        f"GPU KV cache size: {size} tokens, Maximum concurrency for "
        f"{4096:,} tokens per request: {301.4:.2f}x"
    )
    return "\n".join(lines)


def test_parse_reads_both_workers_and_the_v2_lines():
    m = serve_sweep.parse(synthetic_log())
    assert m["model_loading_gib"] == [(0.47,), (0.48,)]
    assert m["profile_gib"] == [(4.5, 1.25, 4.5, 0.47), (4.5, 1.25, 4.5, 0.48)]
    assert m["budget"] == [(14.56, 0.92, 13.4)] * 2
    assert m["cudagraph_util"] == [(0.92, 0.869)] * 2
    assert m["graph_pool_gib"] == [(0.32, 0.74)] * 2
    assert m["custom_allreduce_off"] == [()]
    assert m["v2_runner"] == [()]
    assert m["compile_cache_hit"] == []
    assert m["available_kv_gib"] == [(7.89,)] * 2
    assert m["kv_cache"] == [(1234567.0, 4096.0, 301.4)]
    assert serve_sweep.parse(synthetic_log(cached=True))["compile_cache_hit"] == [()]


def test_parse_of_an_empty_log_finds_nothing():
    assert all(v == [] for v in serve_sweep.parse("Traceback ...").values())


def test_reparse_replaces_measured_from_the_logs(tmp_path):
    results = tmp_path / "r.jsonl"
    results.write_text('{"run": "a", "status": "ok", "measured": {}}\n')
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "log.txt").write_text(synthetic_log())
    serve_sweep.reparse(str(results), str(tmp_path))
    (line,) = [json.loads(x) for x in results.read_text().splitlines()]
    assert line["status"] == "ok"
    assert line["measured"]["cudagraph_util"] == [[0.92, 0.869]] * 2
