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
GRAPH = "Estimated %s CUDA graph memory: %.2f MiB first-capture + (%d-1) × %.2f MiB per-graph"


def synthetic_log():
    lines = ["INFO 11-15 10:00:00 [api_server.py:1] vLLM starting"]
    for prefix, weights in ((W0, "0.47"), (W1, "0.48")):
        lines += [
            prefix + f"Model loading took {weights} GiB memory and 3.250000 seconds",
            prefix + PROFILE % (0.5, "4.5", "1.25", "4.5", weights),
            prefix
            + "Initial free memory: 14.56 GiB; Requested memory: 0.920000 (util), 13.40 GiB",
            prefix + GRAPH % ("PIECEWISE", 0.0, 35, 3.5),
            prefix + GRAPH % ("FULL", 12.5, 51, 0.25),
            prefix + "Available KV cache memory: 7.89 GiB",
        ]
    size = f"{1_234_567:,}"
    lines.append(
        f"GPU KV cache size: {size} tokens, Maximum concurrency for "
        f"{4096:,} tokens per request: {301.4:.2f}x"
    )
    return "\n".join(lines)


def test_parse_reads_both_workers_and_both_graph_modes():
    m = serve_sweep.parse(synthetic_log())
    assert m["model_loading_gib"] == [(0.47,), (0.48,)]
    assert m["profile_gib"] == [(4.5, 1.25, 4.5, 0.47), (4.5, 1.25, 4.5, 0.48)]
    assert m["budget"] == [(14.56, 0.92, 13.4)] * 2
    assert m["cudagraph_mib"] == [(0.0, 35.0, 3.5), (12.5, 51.0, 0.25)] * 2
    assert m["available_kv_gib"] == [(7.89,)] * 2
    assert m["kv_cache"] == [(1234567.0, 4096.0, 301.4)]


def test_parse_of_an_empty_log_finds_nothing():
    assert all(v == [] for v in serve_sweep.parse("Traceback ...").values())
