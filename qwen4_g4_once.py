#!/usr/bin/env python3
"""One exclusive Colab G4 assignment for SGLang Qwen4 NVFP4 + DFlash2."""

import argparse
import asyncio
import hashlib
import json
import os
import random
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path


ENGINE = "87c7111d60cd96885c2df5a4f0b6f7ceefd45c95"
TARGET = ("RadixArk/Qwen4-35B-A3B-NVFP4", "b5e5f103d0413640b83981af5b9cb932fd0e6d53")
DRAFT = ("RadixArk/Qwen4-35B-A3B-Dflash2", "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8")
CONCURRENCIES = (1, 8, 32, 64)
CONTEXTS = (1024, 8192, 32768)
OUTPUT_TOKENS = 256
GEMMS = (
    (1, 1024, 2048), (32, 1024, 2048), (256, 1024, 2048), (2048, 1024, 2048),
    (256, 2048, 512), (2048, 2048, 512),
    (1024, 8192, 4096), (4096, 4096, 4096), (4096, 8192, 8192),
)
PYTORCH_INDEX = "https://download.pytorch.org/whl/cu130"
FLASHINFER_INDEX = "https://flashinfer.ai/whl/cu130"
REMOTE_LIMIT = 1560
CLI_LIMIT = REMOTE_LIMIT + 150
MEASUREMENT = {
    "version": 1,
    "prefill": "Cold distinct token IDs, one output, sum(uncached prompt tokens) / seconds from launch barrier to last first-token event. Includes admission, first sampling and loopback transport.",
    "decode": "Replay same token IDs and per-request cache salt, 256 forced output tokens with DFlash2. Discard first and last quarters of the intersection of all requests' first-to-last token times. Count delivered token deltas in this common window.",
    "fixture": "Seeded distinct offsets in the pinned SGLang Python source corpus, raw code continuation with no chat template, greedy, ignore EOS. No shared prompt KV between requests.",
    "gemm": "Synthetic one-GPU BF16 cuBLAS vs packed NVFP4 W4A4 FlashInfer CUTLASS, BF16 output; prepacked and online A quantization timed separately; graph-resident inputs, CUDA events.",
}


def record(kind, **data):
    print("RECEIPT " + json.dumps({"kind": kind, "utc": datetime.now(timezone.utc).isoformat(), **data}, sort_keys=True), flush=True)


def call(argv, seconds, *, check=True, **kwargs):
    return subprocess.run(argv, timeout=seconds, text=True, check=check, **kwargs)


def retire(process):
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=6)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=6)


def startup(argv, env, root):
    return subprocess.Popen(argv, env=env, cwd=root, start_new_session=True)


def device_query(fields):
    return call(["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits"], 7, capture_output=True).stdout.strip()


def sample_gpu(stop):
    fields = "uuid,utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm,clocks.mem"
    while not stop.is_set():
        try:
            record("gpu_sample", fields=fields.split(","), sample=device_query(fields).split(", "))
        except (subprocess.SubprocessError, OSError) as error:
            record("gpu_sample_unavailable", reason=str(error))
        stop.wait(5)


def provision(root, env):
    start = time.monotonic()
    row = device_query("name,uuid,pci.bus_id,compute_cap,driver_version,memory.total,power.limit")
    assert "RTX PRO 6000" in row and "Blackwell" in row and "\n" not in row, row
    assert ", 12.0," in row and int(row.split(", ")[-2]) >= 90000, row
    gpu_info = call(["nvidia-smi"], 7, capture_output=True).stdout
    disk_gib = shutil.disk_usage(root).free / 2**30
    record("device", query=row, summary=gpu_info, free_disk_gib=round(disk_gib, 2), python=sys.version.split()[0])
    if disk_gib < 62:
        raise RuntimeError(f"need at least 62 GiB free for model, draft, runtime and JIT; have {disk_gib:.1f}")
    if int(row.split(", ")[4].split(".")[0]) < 580:
        raise RuntimeError("the pinned CUDA 13 runtime requires an R580-or-newer NVIDIA driver")
    env.update({"PYTHONUNBUFFERED": "1", "PIP_DISABLE_PIP_VERSION_CHECK": "1", "UV_HTTP_TIMEOUT": "50",
                "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_HUB_DOWNLOAD_TIMEOUT": "45", "HF_XET_HIGH_PERFORMANCE": "1",
                "HF_HOME": str(root / "hf"), "UV_CACHE_DIR": str(root / "uv"), "SGLANG_CACHE_DIR": str(root / "kernel-cache"),
                "CUDA_VISIBLE_DEVICES": "0", "SGLANG_BUILD_RUST_EXTS": "none",
                "SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG": f"0.0.0.dev1+g{ENGINE[:9]}"})
    call([sys.executable, "-m", "venv", str(root / ".venv")], 40, env=env)
    bin_dir = root / ".venv" / "bin"
    python = str(bin_dir / "python")
    call([python, "-m", "pip", "install", "--no-cache-dir", "uv"], 90, env=env)
    uv = [str(bin_dir / "uv"), "pip", "install", "--python", python]
    call(uv + ["huggingface-hub", "hf-xet"], 90, env=env)
    download = startup([python, __file__, "--download"], env, root)
    try:
        record("phase", stage="install", detail="SGLang, CUDA 13, and SM120 JIT cache; model downloads in parallel")
        archive = root / "sglang.tar.gz"
        call(["curl", "-fLsS", "--connect-timeout", "10", "--max-time", "80", "-o", str(archive),
              f"https://codeload.github.com/sgl-project/sglang/tar.gz/{ENGINE}"], 85, env=env)
        call(["tar", "-xzf", str(archive), "-C", str(root)], 45, env=env)
        source = root / f"sglang-{ENGINE}"
        with archive.open("rb") as handle:
            record("source", commit=ENGINE, archive_sha256=hashlib.file_digest(handle, "sha256").hexdigest())
        call(uv + ["--index", PYTORCH_INDEX, "torch==2.14.1+cu130", "torchvision==0.29.1+cu130", "torchaudio==2.11.0+cu130"], 400, env=env)
        call(uv + ["setuptools>=61", "setuptools-scm>=8", "setuptools-rust>=1.11", "wheel", "ninja"], 90, env=env)
        call(uv + ["--no-build-isolation", str(source / "python")], 350, env=env)
        call(uv + ["--index", FLASHINFER_INDEX, "flashinfer-jit-cache==0.7.4+cu130", "flashinfer-jit-cache-sm120f==0.7.4+cu130"], 210, env=env)
        cuda_wheel = next((root / ".venv" / "lib").glob("python*/site-packages/nvidia/cu13"), None)
        if cuda_wheel and (cuda_wheel / "bin" / "nvcc").exists():
            for link, target in ((cuda_wheel / "lib64", "lib"), (cuda_wheel / "lib" / "libcudart.so", "libcudart.so.13")):
                if not link.exists() and (link.parent / target).exists():
                    link.symlink_to(target)
            env["CUDA_HOME"] = str(cuda_wheel)
            env["PATH"] = f"{cuda_wheel / 'bin'}:{env['PATH']}"
        packages = call([str(bin_dir / "uv"), "pip", "freeze", "--python", python], 20, capture_output=True, env=env).stdout.splitlines()
        record("packages", rows=packages, cuda_home=env.get("CUDA_HOME"))
        call([python, __file__, "--gemm"], 240, cwd=root, env=env)
        record("phase", stage="wait_weights")
        if download.wait(timeout=max(10, 840 - (time.monotonic() - start))) != 0:
            raise RuntimeError("pinned checkpoint download failed")
        call([python, __file__, "--model"], max(60, REMOTE_LIMIT - 35 - (time.monotonic() - start)), cwd=root, env=env)
    finally:
        retire(download)


def download_models():
    from concurrent.futures import ThreadPoolExecutor
    from huggingface_hub import snapshot_download

    def download(item):
        folder, (repo, revision) = item
        path = Path(snapshot_download(repo, revision=revision, local_dir=folder, max_workers=6,
                                      allow_patterns=["*.safetensors", "*.json", "*.model", "*.py", "*.txt", "*.jinja", "LICENSE"]))
        shards = list(path.glob("*.safetensors"))
        if not shards or not (path / "config.json").is_file():
            raise RuntimeError(f"missing checkpoint files for {repo}")
        record("checkpoint", repo=repo, revision=revision, shards=len(shards), bytes=sum(p.stat().st_size for p in shards))

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(download, (("target", TARGET), ("draft", DRAFT))))


def gemm_suite():
    import torch
    from flashinfer import SfLayout, mm_fp4, nvfp4_quantize

    record("phase", stage="gemm")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("PyTorch must see exactly one SM120 device")
    record("cuda", torch=torch.__version__, cuda=torch.version.cuda, capability=torch.cuda.get_device_capability())
    torch.manual_seed(18061)

    def event_time(operation, loops):
        for _ in range(4):
            operation()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(loops):
                operation()
        graph.replay()
        samples = []
        for _ in range(3):
            first, last = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            first.record()
            graph.replay()
            last.record()
            last.synchronize()
            samples.append(first.elapsed_time(last) / loops)
        return samples

    for m, n, k in GEMMS:
        a = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
        b = torch.randn((n, k), dtype=torch.bfloat16, device="cuda")
        ref, out = (torch.empty((m, n), dtype=torch.bfloat16, device="cuda") for _ in range(2))
        a_scale = (448 * 6) / a.abs().amax().float()
        b_scale = (448 * 6) / b.abs().amax().float()

        def quantize(tensor, scale):
            return nvfp4_quantize(tensor, scale, sfLayout=SfLayout.layout_128x4, do_shuffle=False)

        aq, a_sf = quantize(a, a_scale)
        bq, b_sf = quantize(b, b_scale)
        alpha = (a_scale * b_scale).reciprocal()

        def fp4(aq, sf):
            return mm_fp4(aq, bq.T, sf, b_sf.t(), alpha, torch.bfloat16, out=out, backend="cutlass")

        fp4(aq, a_sf)
        torch.mm(a, b.T, out=ref)
        probe, baseline = out[:min(m, 64)].float(), ref[:min(m, 64)].float()
        nrmse = float(((probe - baseline).square().mean() / baseline.square().mean()).sqrt())
        if not 0 <= nrmse < 0.25:
            record("gemm", status="FAILED", m=m, n=n, k=k, nrmse=str(nrmse))
            continue
        loops = 32 if m < 1024 else 8
        timings = {"bf16": event_time(lambda: torch.mm(a, b.T, out=ref), loops),
                   "nvfp4_prepacked": event_time(lambda: fp4(aq, a_sf), loops),
                   "nvfp4_with_a_quant": event_time(lambda: fp4(*quantize(a, a_scale)), loops)}
        record("gemm", status="PASS", m=m, n=n, k=k, nrmse=nrmse, ms=timings,
               tflops={label: 2 * m * n * k / (1e9 * statistics.median(samples)) for label, samples in timings.items()})

    source = torch.empty(256 * 2**20, dtype=torch.uint8, device="cuda").fill_(1)
    destination = torch.empty_like(source)
    timings = event_time(lambda: destination.copy_(source), 8)
    record("bandwidth_reference", method="CUDA D2D copy, logical read+write", bytes_per_copy=source.numel() * 2,
           ms=timings, gb_s=source.numel() * 2 / (1e6 * statistics.median(timings)))


def http(url, path, seconds=10):
    with urllib.request.urlopen(url + path, timeout=seconds) as response:
        return response.read()


def closest(samples, p):
    return sorted(samples)[round((len(samples) - 1) * p)]


def common_decode(rows):
    first, last = max(r["events"][0][0] for r in rows), min(r["events"][-1][0] for r in rows)
    if last <= first:
        return {"status": "INCOMPLETE", "reason": "no shared decode window"}
    a, b = first + (last - first) / 4, last - (last - first) / 4
    counts = [sum(v - previous for (_, previous), (t, v) in zip(r["events"], r["events"][1:]) if a < t <= b) for r in rows]
    if min(counts) <= 0:
        return {"status": "INCOMPLETE", "reason": "a request delivered no tokens in the common window", "tokens_per_request": counts}
    durations = [(r["events"][-1][0] - r["events"][0][0]) * 1000 / (r["events"][-1][1] - r["events"][0][1]) for r in rows]
    return {"status": "PASS", "window_s": b - a, "window_bounds": [a, b], "tokens_per_request": counts,
            "tok_s": sum(counts) / (b - a), "tok_s_per_request": sum(counts) / (b - a) / len(rows),
            "tpot_p50_ms": closest(durations, 0.5), "tpot_p99_ms": closest(durations, 0.99)}


async def stream_wave(url, prompts, salts, outputs):
    import aiohttp

    start = asyncio.Event()
    origins = []
    timeout = aiohttp.ClientTimeout(total=220, connect=12, sock_read=120)
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=len(prompts))) as client:
        async def request(ids, salt):
            await start.wait()
            sent = time.monotonic()
            events, info = [], {}
            data = {"input_ids": ids, "cache_salt": salt, "stream": True,
                    "sampling_params": {"max_new_tokens": outputs, "temperature": 0, "ignore_eos": True}}
            async with client.post(url + "/generate", json=data) as response:
                if response.status != 200:
                    raise RuntimeError(f"/generate HTTP {response.status}: {(await response.text())[:430]}")
                async for line in response.content:
                    if not line.startswith(b"data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == b"[DONE]":
                        break
                    frame = json.loads(payload)
                    if "error" in frame:
                        raise RuntimeError(str(frame["error"])[:430])
                    info = frame["meta_info"]
                    count = int(info["completion_tokens"])
                    if count and (not events or count > events[-1][1]):
                        events.append((time.monotonic() - origins[0], count))
            if not events or events[-1][1] != outputs or info.get("prompt_tokens") != len(ids):
                raise RuntimeError(f"token counts failed: C={len(ids)} O={outputs} meta={info}")
            return {"sent_s": sent - origins[0], "events": events, "meta": info,
                    "prompt_sha256": hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()}

        tasks = [asyncio.create_task(request(ids, salt)) for ids, salt in zip(prompts, salts, strict=True)]
        origins.append(time.monotonic())
        start.set()
        return await asyncio.gather(*tasks)


def read_log_tail(path, count=30):
    with path.open("rb") as handle:
        handle.seek(max(0, path.stat().st_size - 32768))
        return handle.read().decode(errors="replace").splitlines()[-count:]


def model_suite(root):
    from tokenizers import Tokenizer

    cfg = json.loads((root / "target" / "config.json").read_text())
    quant = json.dumps(cfg["quantization_config"])
    if "NVFP4" not in quant or "FP8" not in quant:
        raise RuntimeError("checkpoint config does not advertise NVFP4 experts and FP8 PLE")
    tokenizer = Tokenizer.from_file(str(root / "target" / "tokenizer-compat" / "tokenizer.json"))
    corpus_parts, characters = [], 0
    for path in sorted((root / f"sglang-{ENGINE}" / "python" / "sglang" / "srt").rglob("*.py")):
        content = path.read_text(encoding="utf-8")
        corpus_parts.append(content)
        characters += len(content)
        if characters >= 2_500_000:
            break
    corpus = "\n\n".join(corpus_parts)
    pool = tokenizer.encode(corpus, add_special_tokens=False).ids
    if len(pool) < 2 * max(CONTEXTS):
        raise RuntimeError("input fixture too short")
    record("fixture", tokens=len(pool), corpus_sha256=hashlib.sha256(corpus.encode()).hexdigest(), measurement=MEASUREMENT,
           measurement_sha256=hashlib.sha256(json.dumps(MEASUREMENT, separators=(",", ":"), sort_keys=True).encode()).hexdigest())

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    argv = [sys.executable, "-m", "sglang.launch_server", "--model-path", str(root / "target"),
            "--trust-remote-code", "--tp", "1", "--qsa-indexer-dtype", "fp8_e4m3",
            "--linear-attn-prefill-backend", "flashinfer", "--linear-attn-decode-backend", "flashinfer",
            "--mamba-ssm-dtype", "bfloat16", "--no-ple-offload-embedding", "--mem-fraction-static", "0.85",
            "--chunked-prefill-size", "8192", "--max-running-requests", str(max(CONCURRENCIES)),
            "--context-length", str(max(CONTEXTS) + 512), "--decode-log-interval", "8",
            "--speculative-algorithm", "DFLASH", "--speculative-draft-model-path", str(root / "draft"),
            "--speculative-dflash-block-size", "8", "--speculative-draft-kv-cache-dtype", "bf16",
            "--speculative-use-block-verification", "--host", "127.0.0.1", "--port", str(port)]
    record("phase", stage="launch", argv=argv)
    log_path = root / "engine.log"
    with log_path.open("w") as engine_log:
        engine = subprocess.Popen(argv, cwd=root, stdout=engine_log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic() + 325
            while time.monotonic() < deadline and engine.poll() is None:
                try:
                    http(url, "/health_generate", 5)
                    break
                except (OSError, urllib.error.URLError):
                    time.sleep(4)
            else:
                raise RuntimeError("SGLang did not pass readiness")
            server_info = json.loads(http(url, "/get_server_info"))
            fields = ("quantization", "moe_runner_backend", "kv_cache_dtype", "page_size", "max_total_num_tokens", "max_total_tokens",
                      "max_running_requests", "attention_backend", "disable_radix_cache", "speculative_algorithm", "speculative_dflash_block_size",
                      "internal_states", "model_path", "context_length", "disable_cuda_graph", "speculative_use_block_verification")
            record("server", **{name: server_info[name] for name in fields if name in server_info})
            record("startup_log", lines=[line[:550] for line in read_log_tail(log_path, 150)
                                         if re.search(r"[Mm]arlin|[Dd][Ff]lash|[Cc][Uu][Dd][Aa] [Gg]raph|[Kk][Vv] [Cc]ache|max_running_requests|[Pp][Ll][Ee]", line)][-24:])
            smoke = asyncio.run(stream_wave(url, [pool[:256]], ["warmup"], 20))[0]
            spec = {k: v for k, v in smoke["meta"].items() if k.startswith("spec_")}
            if not spec or not any("verify" in k or "accept" in k for k in spec):
                raise RuntimeError(f"DFlash did not expose live verification in the warmup: {spec}")
            record("smoke", spec=spec)
            for n in CONCURRENCIES:
                for c in CONTEXTS:
                    if engine.poll() is not None:
                        raise RuntimeError("server exited before the matrix completed")
                    record("phase", stage="cell", n=n, c=c)
                    try:
                        run_cell(url, pool, n, c, log_path)
                    except (TimeoutError, OSError, RuntimeError, ValueError) as error:
                        record("cell", n=n, c=c, status="FAILED", reason=str(error)[:1200])
                        # A timeout can leave requests queued. Do not contaminate a later cell.
                        raise
        finally:
            record("engine_log_tail", lines=read_log_tail(log_path, 34))
            retire(engine)


def run_cell(url, pool, n, c, log_path):
    rng = random.Random(7103 + c)
    offsets = rng.sample(range(len(pool) - c), n)
    prompts = [pool[offset:offset + c] for offset in offsets]
    salts = [f"{n}-{c}-{i}" for i in range(n)]
    http(url, "/flush_cache", 15)
    cold = asyncio.run(stream_wave(url, prompts, salts, 1))
    misses = [x["meta"]["prompt_tokens"] - x["meta"]["cached_tokens"] for x in cold]
    first_times = [x["events"][0][0] for x in cold]
    prefill = {"status": "PASS" if all(x == c for x in misses) else "INCOMPLETE", "uncached_tokens": sum(misses),
               "seconds": max(first_times), "tok_s": sum(misses) / max(first_times),
               "ttft_p50_ms": closest([(t - x["sent_s"]) * 1000 for t, x in zip(first_times, cold)], 0.5),
               "ttft_p99_ms": closest([(t - x["sent_s"]) * 1000 for t, x in zip(first_times, cold)], 0.99)}
    record("prefill", n=n, c=c, **prefill)
    with log_path.open() as log:
        log.seek(0, os.SEEK_END)
        warm = asyncio.run(stream_wave(url, prompts, salts, OUTPUT_TOKENS))
        engine_rows = [line.strip() for line in log if "Decode batch" in line]
    cached = [x["meta"]["cached_tokens"] for x in warm]
    decode = common_decode(warm)
    running = [int(m.group(1)) for line in engine_rows if (m := re.search(r"#running-req(?:s)?:\s*(\d+)", line))]
    verify = [x["meta"].get("spec_verify_ct") for x in warm]
    spec = [{k: v for k, v in x["meta"].items() if k.startswith("spec_")} for x in warm]
    if min(cached) < c - max(256, c // 8) or not running or max(running) != n or any(not x for x in verify):
        decode.update(status="INCOMPLETE", reason="requested concurrency, warm-cache coverage, or DFlash verification was not proven")
    accepted = [x.get("spec_accept_length") for x in spec if isinstance(x.get("spec_accept_length"), (int, float))]
    record("decode", n=n, c=c, n_observed=max(running, default=None), n_observed_p50=closest(running, 0.5) if running else None,
           cached_tokens_min=min(cached), cached_tokens_max=max(cached), output_tokens=sum(x["events"][-1][1] for x in warm),
           spec_verify_ct=sum(verify) if all(v is not None for v in verify) else None,
           spec_accept_length=statistics.mean(accepted) if accepted else None, **decode)
    receipt = {"n": n, "c": c, "sources": {"engine": ENGINE, "target": TARGET, "draft": DRAFT},
               "prefill_rows": cold, "decode_rows": warm, "engine_decode_log": engine_rows}
    # Emit compressed per-cell raw evidence before the VM is released.
    import base64
    import gzip

    packed = gzip.compress(json.dumps(receipt, separators=(",", ":")).encode(), mtime=0)
    encoded = base64.b64encode(packed).decode()
    for index, offset in enumerate(range(0, len(encoded), 6000)):
        record("raw", n=n, c=c, index=index, part=encoded[offset:offset + 6000], sha256=hashlib.sha256(packed).hexdigest())


def remote(root):
    env = os.environ.copy()
    stop = threading.Event()
    sampler = threading.Thread(target=sample_gpu, args=(stop,), daemon=True)
    sampler.start()
    try:
        provision(root, env)
    finally:
        stop.set()
        sampler.join(timeout=8)


def allocation_snapshot(cli, env):
    return call(cli + ["sessions"], 100, env=env, capture_output=True).stdout


def launch_colab(project, high_mem=False):
    if not shutil.which("colab"):
        raise RuntimeError("colab CLI is required")
    session = datetime.now(timezone.utc).strftime("g4-qwen4-%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    receipts = project / "output" / session
    scratch = project / ".tmp" / session
    receipts.mkdir(parents=True)
    scratch.mkdir(parents=True)
    cli = ["colab", "--auth=adc"]
    env = dict(os.environ, NO_COLOR="1", COLAB_CLI_REQUEST_TIMEOUT="75", COLAB_CLI_ASSIGN_RETRIES="0")
    before = allocation_snapshot(cli, env)
    (receipts / "sessions-before.txt").write_text(before)
    if re.search(r"\| Hardware: G4 \|", before):
        raise RuntimeError("there is already an active G4 assignment on the account")

    template = scratch / "payload.py"
    source = Path(__file__).read_text()
    (scratch / "OWNER.md").write_text(f"Owner: Codex. Purpose: single G4 assignment {session}. Delete this staging payload after release is verified.\n")
    template.write_text(
        "from pathlib import Path\nimport subprocess\nimport sys\n"
        f"root = Path({('/content/' + session)!r})\nroot.mkdir()\n"
        f"script = root / 'qwen4_g4_once.py'\nscript.write_text({source!r})\n"
        f"with subprocess.Popen(['timeout','--kill-after=8s','{REMOTE_LIMIT}s',sys.executable,'-u',str(script),'--remote'], "
        "cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as process:\n"
        "    for line in process.stdout:\n        print(line, end='', flush=True)\n"
        "    sys.exit(process.wait())\n"
    )
    run_info = {"assignment": session, "high_mem": high_mem, "receipts": str(receipts),
                "source_sha256": hashlib.sha256(source.encode()).hexdigest(), "engine": ENGINE, "target": TARGET, "draft": DRAFT}
    (receipts / "manifest.json").write_text(json.dumps(run_info, indent=2) + "\n")
    record("local_run", **run_info)
    stdout = receipts / "colab.log"
    shape_flags = ["--high-mem"] if high_mem else []
    command = ["timeout", "--signal=INT", "--kill-after=50s", f"{CLI_LIMIT}s", *cli,
               "run", "--gpu", "G4", *shape_flags, "--session", session, "--timeout", "115", str(template)]
    process = None
    try:
        with stdout.open("w") as raw:
            process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in process.stdout:
                line = re.sub(r"(https?://[^\s?\"']+)\?[^\s\"']+", r"\1?[redacted]", line)
                raw.write(line)
                raw.flush()
                if '"kind": "raw"' not in line:
                    print(line, end="", flush=True)
            returncode = process.wait(timeout=8)
    finally:
        if process is not None and process.poll() is None:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=35)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=8)
        # The CLI normally releases in its own finally. Retry only this named assignment.
        try:
            after = allocation_snapshot(cli, env)
        except (subprocess.SubprocessError, OSError):
            call(cli + ["stop", "-s", session], 100, env=env, check=False)
            after = allocation_snapshot(cli, env)
        if f"[{session}]" in after:
            call(cli + ["stop", "-s", session], 100, env=env, check=False)
            after = allocation_snapshot(cli, env)
        (receipts / "sessions-after.txt").write_text(after)
        new = set(after.splitlines()) - set(before.splitlines())
        clear = f"[{session}]" not in after and not any("Hardware: G4" in line for line in new)
        record("release", assignment=session, verified=clear)
        if clear:
            template.unlink()
            (scratch / "OWNER.md").unlink()
            scratch.rmdir()
        else:
            raise RuntimeError(f"cannot verify allocation release; check {receipts / 'sessions-after.txt'}")
    return returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="Display sources and shape matrix without a GPU reservation")
    parser.add_argument("--high-mem", action="store_true", help="Request the G4 high-memory VM shape")
    stages = parser.add_mutually_exclusive_group()
    for flag in ("remote", "download", "gemm", "model"):
        stages.add_argument("--" + flag, action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.plan:
        record("plan", gpu="Colab G4: one RTX PRO 6000 Blackwell", engine=ENGINE, target=TARGET, draft=DRAFT,
               spec="DFlash2, block 8, block verification", concurrencies=CONCURRENCIES, contexts=CONTEXTS,
               output_tokens=OUTPUT_TOKENS, gemms=GEMMS, remote_limit_s=REMOTE_LIMIT, measurement=MEASUREMENT)
    elif args.remote:
        remote(Path.cwd())
    elif args.download:
        download_models()
    elif args.gemm:
        gemm_suite()
    elif args.model:
        model_suite(Path.cwd())
    else:
        def interrupt(_signum, _frame):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, interrupt)
        return launch_colab(Path(__file__).resolve().parents[1], args.high_mem)
    return 0


if __name__ == "__main__":
    sys.exit(main())
