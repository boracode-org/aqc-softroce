#!/usr/bin/env python3
"""Benchmark Homegrown RLX vs llama.cpp on Qwen4-35B-A3B-UD-IQ4_XS (30 GiB) + dflash2.

Runs repeated warm greedy trials across 2048, 4096, and 8192 token prompts:
  1. llama.cpp (llama-server Metal on Mac Studio M2 Ultra)
  2. RLX single-node AR (rlx-openai Metal on Mac Studio M2 Ultra)
  3. RLX single-node local DFlash2 (rlx-openai Metal + dflash2)
  4. RLX disaggregated prefill: Linux ROCm R9700 -> Mac M2 Ultra
     (both --rdma-backend aqc-softroce --require-rdma and 10GbE rlxsnap2:// TCP)
  5. RLX remote DFlash2 speculative decoding: Linux R9700 --dflash-worker <->
     Mac M2 Ultra --dflash-remote over --rdma-backend aqc-softroce --require-rdma

All host/path parameters default cleanly and can be overridden via AQC_* env vars.
Never touches live fleet ports (always uses ephemeral 18411-18426) and always
terminates Ring-1 holders with SIGINT/SIGTERM (never SIGKILL).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

SSH_OPTS = [
    "-o", "BatchMode=yes",
    "-o", "ConnectTimeout=10",
    "-o", "ControlMaster=no",
    "-o", "ControlPath=none",
]

MAC_SSH = os.environ.get("AQC_MAC_SSH", "reckon@10.0.0.150")
MAC_IP = os.environ.get("AQC_MAC_IP", "10.0.0.150")
GPU_SSH = os.environ.get("AQC_GPU_SSH", "reckon@10.0.0.31")
GPU_IP = os.environ.get("AQC_GPU_IP", "10.0.0.31")

MAC_RLX_BIN = os.environ.get("AQC_MAC_RLX_BIN", "/Volumes/Terminal/zeus-qwen4-speed/src/rlx-aqc-wt/target/release/rlx-openai")
MAC_LLAMA_BIN = os.environ.get("AQC_MAC_LLAMA_BIN", "/Users/reckon/builds/llama-b12898/llama-b12898/llama-server")
MAC_WEIGHTS = os.environ.get("AQC_MAC_WEIGHTS", "/Volumes/Terminal/local-skydive-models/qwen4-35b-a3b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
MAC_DFLASH = os.environ.get("AQC_MAC_DFLASH", "/Volumes/Terminal/local-skydive-models/qwen4-35b-a3b/dflash2")
MAC_AQC_LIB = os.environ.get("AQC_MAC_LIB", "/Users/reckon/projects/ron/aqc-softroce/rocev2/libaqc_roce.dylib")
MAC_IFACE = os.environ.get("AQC_MAC_IFACE", "en0")

GPU_RLX_BIN = os.environ.get("AQC_GPU_RLX_BIN", "/mnt/nvme/horde/cache/rlx-aqc-wt/target-gfx1201/release/rlx-openai")
GPU_WEIGHTS = os.environ.get("AQC_GPU_WEIGHTS", "/mnt/nvme/models/qwen4-35b-a3b/gguf/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
GPU_DFLASH = os.environ.get("AQC_GPU_DFLASH", "/mnt/nvme/models/qwen4-35b-a3b/dflash2")
GPU_PEER_LIB = os.environ.get("AQC_GPU_LIB", "/mnt/nvme/build/aqc-softroce/libibv_roce_peer.so")
GPU_IB_DEV = os.environ.get("AQC_GPU_IB_DEV", "roceo1")
GPU_GID_IDX = os.environ.get("AQC_GPU_GID_IDX", "3")
GPU_HIP_DEV = os.environ.get("AQC_GPU_HIP_DEV", "0")
GPU_IFACE = os.environ.get("AQC_GPU_IFACE", "eno1np0")

MODEL_ID = "qwen4"
CAP = 4096
MAX_TOKENS = 64
PREFILL_CHUNK = 128

# Base deterministic paragraph repeated to hit exact approximate prompt token targets.
_BASE_PARA = (
    "In a disaggregated large language model serving system, prefill nodes process long "
    "context prompts in parallel using high-FLOP accelerators while decode nodes generate "
    "output tokens autoregressively using high-bandwidth unified memory. Transferring "
    "recurrent state and attention KV snapshots over a low-latency RoCEv2 link allows "
    "each phase to execute on the silicon best suited to its arithmetic intensity. "
)


def make_prompt(approx_tokens: int) -> str:
    target_chars = approx_tokens * 4
    body = (_BASE_PARA * ((target_chars // len(_BASE_PARA)) + 2))[:target_chars]
    return (
        f"Technical document ({approx_tokens} tokens target):\n\n"
        f"{body}\n\n"
        "Question: Based only on the text above, list the three main roles of prefill nodes, "
        "decode nodes, and the RoCEv2 link in one concise numbered list."
    )


def ssh_cmd(host: str, cmd: str, timeout: float = 60.0, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["ssh", *SSH_OPTS, host, cmd],
        text=True, capture_output=True, timeout=timeout, check=check,
    )


def start_remote(host: str, cmd: str, log_path: str) -> subprocess.Popen[str]:
    remote = f"exec > {log_path} 2>&1; {cmd}"
    return subprocess.Popen(
        ["ssh", *SSH_OPTS, host, remote],
        text=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def stop_remote_pattern(host: str, pattern: str, use_sudo: bool = False) -> None:
    prefix = "sudo -n " if use_sudo else ""
    safe = f"[{pattern[0]}]{pattern[1:]}" if pattern and pattern[0].isalnum() else pattern
    # Always SIGTERM first (never SIGKILL on Ring-1 holders).
    ssh_cmd(host, f"{prefix}pkill -TERM -f '{safe}' || true", timeout=15, check=False)
    time.sleep(2.0)


def wait_health(url: str, timeout_s: float = 240.0, proc: subprocess.Popen[str] | None = None) -> None:
    deadline = time.monotonic() + timeout_s
    last_err = ""
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"remote process exited early rc={proc.returncode} waiting for {url}")
        try:
            with urllib.request.urlopen(url, timeout=3.0) as r:
                if r.status == 200:
                    return
        except Exception as exc:
            last_err = str(exc)
        time.sleep(1.0)
    raise TimeoutError(f"timeout waiting for {url}: {last_err}")


def stream_chat(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int = MAX_TOKENS,
    timeout_s: float = 180.0,
    cache_prompt: bool = False,
) -> dict[str, Any]:
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_prompt": cache_prompt,
        "seed": 42,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft_ms: float | None = None
    chunks: list[str] = []
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                obj = json.loads(body)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("timings"):
                timings = obj["timings"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or ""
                if txt:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    chunks.append(txt)
    total_ms = (time.perf_counter() - t0) * 1000.0
    text = "".join(chunks)
    if ttft_ms is None:
        ttft_ms = total_ms
    decode_ms = max(0.001, total_ms - ttft_ms)
    comp_tokens = int(usage.get("completion_tokens") or 0)
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    if timings.get("predicted_per_second"):
        decode_tok_s = float(timings["predicted_per_second"])
    elif comp_tokens > 1:
        decode_tok_s = (comp_tokens - 1) / (decode_ms / 1000.0)
    else:
        decode_tok_s = comp_tokens / (total_ms / 1000.0)
    return {
        "ttft_ms": round(ttft_ms, 2),
        "total_ms": round(total_ms, 2),
        "decode_ms": round(decode_ms, 2),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": comp_tokens,
        "prompt_tok_s": round(prompt_tokens / max(0.001, ttft_ms / 1000.0), 2) if prompt_tokens else None,
        "decode_tok_s": round(decode_tok_s, 2),
        "text": text,
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
        "timings": timings,
    }


def post_json(url: str, body: dict[str, Any], timeout_s: float = 180.0) -> tuple[dict[str, Any], float]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as r:
            raw = r.read()
    except urllib.error.HTTPError as exc:
        body_err = exc.read().decode("utf-8", "replace")
        raise RuntimeError(f"POST {url} HTTP {exc.code}: {body_err}") from exc
    ms = (time.perf_counter() - t0) * 1000.0
    return json.loads(raw.decode("utf-8", "replace")), ms


def ping_en0_loss() -> dict[str, Any]:
    r = subprocess.run(["ping", "-c", "20", "-i", "0.1", MAC_IP], text=True, capture_output=True, check=False)
    m = re.search(r"([0-9.]+)% packet loss", r.stdout)
    loss = float(m.group(1)) if m else None
    rtt = re.search(r"min/avg/max/stddev = ([0-9.]+)/([0-9.]+)/([0-9.]+)/([0-9.]+)", r.stdout)
    return {
        "loss_pct": loss,
        "rtt_avg_ms": float(rtt.group(2)) if rtt else None,
    }


def agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def med(key: str) -> float | None:
        vals = [float(r[key]) for r in rows if r.get(key) is not None]
        return round(statistics.median(vals), 2) if vals else None
    return {
        "runs": len(rows),
        "prompt_tokens": rows[0]["prompt_tokens"] if rows else None,
        "completion_tokens": rows[0]["completion_tokens"] if rows else None,
        "ttft_ms_median": med("ttft_ms"),
        "ttft_ms_all": [r["ttft_ms"] for r in rows],
        "total_ms_median": med("total_ms"),
        "prompt_tok_s_median": med("prompt_tok_s"),
        "decode_tok_s_median": med("decode_tok_s"),
        "decode_tok_s_all": [r["decode_tok_s"] for r in rows],
        "text_sha256": rows[0]["text_sha256"] if rows else None,
        "sample_text": (rows[0]["text"] or "")[:240] if rows else "",
    }


def gather_provenance() -> dict[str, Any]:
    llama_ver = ssh_cmd(MAC_SSH, f"{MAC_LLAMA_BIN} --version 2>&1 | head -n 5", check=False).stdout.strip()
    mac_rlx_stat = ssh_cmd(MAC_SSH, f"ls -lh {MAC_RLX_BIN} && shasum -a 256 {MAC_RLX_BIN} | cut -c1-16", check=False).stdout.strip()
    gpu_rlx_stat = ssh_cmd(GPU_SSH, f"ls -lh {GPU_RLX_BIN} && sha256sum {GPU_RLX_BIN} | cut -c1-16", check=False).stdout.strip()
    mac_chip = ssh_cmd(MAC_SSH, "sysctl -n machdep.cpu.brand_string hw.memsize", check=False).stdout.strip()
    return {
        "mac_host": MAC_IP,
        "gpu_host": GPU_IP,
        "model": "Qwen4-35B-A3B-UD-IQ4_XS (30 GiB) + dflash2 (754 MiB)",
        "cap": CAP,
        "max_tokens": MAX_TOKENS,
        "llama_cpp_version": llama_ver,
        "mac_rlx_bin": MAC_RLX_BIN,
        "mac_rlx_info": mac_rlx_stat,
        "gpu_rlx_bin": GPU_RLX_BIN,
        "gpu_rlx_info": gpu_rlx_stat,
        "mac_hw": mac_chip,
    }


def save_out(out_path: Path, data: dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2) + "\n")
    print(f"[saved] {out_path}", flush=True)


def run_llama_baseline(prompt_lens: list[int], iters: int) -> dict[str, Any]:
    print("\n=== 1) llama.cpp (llama-server b12649, Metal on Zeus M2 Ultra) ===", flush=True)
    port = 18411
    log = "/tmp/bench_llama_qwen4.log"
    stop_remote_pattern(MAC_SSH, "llama-server.*18411")
    cmd = (
        f"{MAC_LLAMA_BIN} --model {MAC_WEIGHTS} --alias {MODEL_ID} "
        f"--host 0.0.0.0 --port {port} --ctx-size {CAP} -ngl 999 -fa on -np 1 --no-warmup"
    )
    proc = start_remote(MAC_SSH, cmd, log)
    try:
        wait_health(f"http://{MAC_IP}:{port}/health", timeout_s=180.0, proc=proc)
        # Warmup
        _ = stream_chat(f"http://{MAC_IP}:{port}", MODEL_ID, "Say OK.", max_tokens=8)
        results: dict[str, Any] = {}
        for plen in prompt_lens:
            prompt = make_prompt(plen)
            _ = stream_chat(f"http://{MAC_IP}:{port}", MODEL_ID, prompt, max_tokens=8)
            rows = []
            for i in range(iters):
                r = stream_chat(f"http://{MAC_IP}:{port}", MODEL_ID, prompt, max_tokens=MAX_TOKENS)
                rows.append(r)
                print(f"  llama.cpp p={plen} iter={i+1}/{iters}: ptok={r['prompt_tokens']} ttft={r['ttft_ms']}ms decode={r['decode_tok_s']}tok/s", flush=True)
            results[str(plen)] = agg(rows)
        return {"engine": "llama.cpp (b12649 Metal)", "results": results}
    finally:
        stop_remote_pattern(MAC_SSH, "llama-server.*18411")


def run_rlx_single(prompt_lens: list[int], iters: int, use_dflash: bool) -> dict[str, Any]:
    tag = "dflash2" if use_dflash else "ar"
    port = 18412 if not use_dflash else 18413
    print(f"\n=== 2{('b' if use_dflash else 'a')}) RLX single-node ({tag}, Metal on Zeus M2 Ultra) ===", flush=True)
    log = f"/tmp/bench_rlx_{tag}_qwen4.log"
    stop_remote_pattern(MAC_SSH, f"rlx-openai.*{port}")
    dflash_arg = f"--dflash {MAC_DFLASH}" if use_dflash else ""
    cmd = (
        f"{MAC_RLX_BIN} --host 0.0.0.0 --port {port} --max-tokens {MAX_TOKENS} "
        f"--engine qwen4exp --weights {MAC_WEIGHTS} --model-id {MODEL_ID} "
        f"--device metal --cap {CAP} --qsa-long-ctx --prefill-chunk {PREFILL_CHUNK} {dflash_arg}"
    )
    proc = start_remote(MAC_SSH, cmd, log)
    try:
        wait_health(f"http://{MAC_IP}:{port}/health", timeout_s=240.0, proc=proc)
        _ = stream_chat(f"http://{MAC_IP}:{port}", MODEL_ID, "Say OK.", max_tokens=8)
        results: dict[str, Any] = {}
        for plen in prompt_lens:
            prompt = make_prompt(plen)
            _ = stream_chat(f"http://{MAC_IP}:{port}", MODEL_ID, prompt, max_tokens=8)
            rows = []
            for i in range(iters):
                r = stream_chat(f"http://{MAC_IP}:{port}", MODEL_ID, prompt, max_tokens=MAX_TOKENS)
                rows.append(r)
                print(f"  RLX-{tag} p={plen} iter={i+1}/{iters}: ptok={r['prompt_tokens']} ttft={r['ttft_ms']}ms decode={r['decode_tok_s']}tok/s", flush=True)
            results[str(plen)] = agg(rows)
        return {"engine": f"RLX (rlx-openai Metal {tag})", "results": results}
    finally:
        stop_remote_pattern(MAC_SSH, f"rlx-openai.*{port}")


def run_rlx_disagg(prompt_lens: list[int], iters: int, backend: str) -> dict[str, Any]:
    """Run Odin R9700 ROCm prefill -> Zeus M2 Ultra Metal decode (aqc-softroce or 10GbE TCP)."""
    print(f"\n=== 3) RLX Disagg P/D: Odin R9700 -> Zeus M2 Ultra ({backend}) ===", flush=True)
    odin_port = 18421
    odin_push_port = 18422
    zeus_port = 18414
    zeus_push_port = 18415
    odin_log = f"/mnt/nvme/horde/cache/aqc113-voice/bench_rlx_odin_pd_{backend}.log"
    zeus_log = f"/tmp/bench_rlx_zeus_pd_{backend}.log"
    use_sudo = backend == "aqc-softroce"

    stop_remote_pattern(GPU_SSH, f"rlx-openai.*{odin_port}")
    stop_remote_pattern(MAC_SSH, f"rlx-openai.*{zeus_port}", use_sudo=True)

    if backend == "aqc-softroce":
        ssh_cmd(GPU_SSH, f"ping6 -c 1 -I {GPU_IFACE} fe80::8c:ee81:ea81:c64b", check=False)
        odin_env = (
            f"HIP_VISIBLE_DEVICES={GPU_HIP_DEV} LD_LIBRARY_PATH=/opt/rocm/lib "
            f"RLX_AQC_ROCE_LIB={GPU_PEER_LIB} RLX_AQC_ROCE_IFACE={GPU_IFACE}"
        )
        odin_rdma = f"--rdma-backend aqc-softroce --rdma-device {GPU_IB_DEV} --rdma-gid-index {GPU_GID_IDX} --require-rdma"
        zeus_env = f"sudo -n env RLX_AQC_ROCE_LIB={MAC_AQC_LIB} RLX_AQC_ROCE_IFACE={MAC_IFACE}"
        zeus_rdma = "--rdma-backend aqc-softroce --require-rdma"
        target_uri = f"rlxrdma://{MAC_IP}:{zeus_push_port}/{MODEL_ID}"
    else:
        odin_env = f"HIP_VISIBLE_DEVICES={GPU_HIP_DEV} LD_LIBRARY_PATH=/opt/rocm/lib"
        odin_rdma = "--rdma-backend tcp"
        zeus_env = ""
        zeus_rdma = "--rdma-backend tcp"
        target_uri = f"rlxsnap2://{MAC_IP}:{zeus_push_port}/{MODEL_ID}"

    odin_cmd = (
        f"{odin_env} {GPU_RLX_BIN} --host 0.0.0.0 --port {odin_port} --max-tokens 16 "
        f"--internal-session-routes --session-push-port {odin_push_port} {odin_rdma} "
        f"--engine qwen4exp --prefill-only --weights {GPU_WEIGHTS} --model-id {MODEL_ID} "
        f"--device rocm --ple-ram --host-embed --cap {CAP} --qsa-long-ctx --prefill-chunk {PREFILL_CHUNK} "
        f"--dflash-tap-layers auto --dflash-taps-from {GPU_DFLASH}/config.json"
    )
    zeus_cmd = (
        f"{zeus_env} {MAC_RLX_BIN} --host 0.0.0.0 --port {zeus_port} --max-tokens {MAX_TOKENS} "
        f"--internal-session-routes --session-push-port {zeus_push_port} {zeus_rdma} "
        f"--engine qwen4exp --weights {MAC_WEIGHTS} --model-id {MODEL_ID} "
        f"--device metal --cap {CAP} --qsa-long-ctx --prefill-chunk {PREFILL_CHUNK} --dflash {MAC_DFLASH}"
    )

    p_odin = start_remote(GPU_SSH, odin_cmd, odin_log)
    p_zeus = start_remote(MAC_SSH, zeus_cmd, zeus_log)
    try:
        wait_health(f"http://{MAC_IP}:{zeus_port}/health", timeout_s=240.0, proc=p_zeus)
        wait_health(f"http://{GPU_IP}:{odin_port}/health", timeout_s=240.0, proc=p_odin)
        results: dict[str, Any] = {}
        for plen in prompt_lens:
            prompt = make_prompt(plen)
            # Warmup 1 pass
            _ = stream_chat(f"http://{GPU_IP}:{odin_port}", MODEL_ID, prompt, max_tokens=1, cache_prompt=True)
            _, _ = post_json(f"http://{GPU_IP}:{odin_push_port}/v1/internal/session/push", {"target": target_uri, "model": MODEL_ID})
            rows = []
            for i in range(iters):
                # 1. Prefill on Odin R9700 (generate 1 token to commit state)
                pf = stream_chat(f"http://{GPU_IP}:{odin_port}", MODEL_ID, prompt, max_tokens=1, cache_prompt=True)
                # 2. Push snapshot Odin -> Zeus
                push_resp, push_ms = post_json(
                    f"http://{GPU_IP}:{odin_push_port}/v1/internal/session/push",
                    {"target": target_uri, "model": MODEL_ID},
                )
                # 3. Decode continuation on Zeus M2 Ultra
                dec = stream_chat(
                    f"http://{MAC_IP}:{zeus_port}", MODEL_ID, prompt, max_tokens=MAX_TOKENS, cache_prompt=True
                )
                # Wait: compute handoff metrics honestly from prefill + push + Zeus response
                wire_bytes = int(push_resp.get("bytes") or push_resp.get("wire_bytes") or 0)
                row = {
                    "odin_prefill_ms": pf["total_ms"],
                    "prompt_tokens": pf["prompt_tokens"],
                    "push_ms": round(push_ms, 2),
                    "push_resp": push_resp,
                    "wire_mb": round(wire_bytes / (1024 * 1024), 2) if wire_bytes else None,
                    "handoff_ttft_ms": round(pf["total_ms"] + push_ms, 2),
                    "zeus_ttft_ms": dec["ttft_ms"],
                    "zeus_decode_tok_s": dec["decode_tok_s"],
                    "zeus_text": dec["text"],
                    "text_sha256": dec["text_sha256"],
                }
                rows.append(row)
                print(
                    f"  RLX-PD({backend}) p={plen} iter={i+1}/{iters}: "
                    f"odin_pf={row['odin_prefill_ms']}ms push={row['push_ms']}ms "
                    f"wire={row['wire_mb']}MB total_handoff={row['handoff_ttft_ms']}ms "
                    f"zeus_ttft={row['zeus_ttft_ms']}ms zeus_dec={row['zeus_decode_tok_s']}tok/s",
                    flush=True,
                )
            results[str(plen)] = {
                "runs": len(rows),
                "prompt_tokens": rows[0]["prompt_tokens"],
                "odin_prefill_ms_median": round(statistics.median(r["odin_prefill_ms"] for r in rows), 2),
                "push_ms_median": round(statistics.median(r["push_ms"] for r in rows), 2),
                "wire_mb": rows[0]["wire_mb"],
                "handoff_ttft_ms_median": round(statistics.median(r["handoff_ttft_ms"] for r in rows), 2),
                "zeus_ttft_ms_median": round(statistics.median(r["zeus_ttft_ms"] for r in rows), 2),
                "zeus_decode_tok_s_median": round(statistics.median(r["zeus_decode_tok_s"] for r in rows), 2),
                "text_sha256": rows[0]["text_sha256"],
                "push_sample": rows[0]["push_resp"],
            }
        en0 = ping_en0_loss()
        return {"engine": f"RLX Disagg P/D ({backend})", "en0_ping": en0, "results": results}
    finally:
        stop_remote_pattern(GPU_SSH, f"rlx-openai.*{odin_port}")
        stop_remote_pattern(MAC_SSH, f"rlx-openai.*{zeus_port}", use_sudo=use_sudo)


def run_rlx_remote_dflash(prompt_lens: list[int], iters: int) -> dict[str, Any]:
    """Run Odin R9700 --dflash-worker <-> Zeus M2 Ultra --dflash-remote over aqc-softroce."""
    print("\n=== 4) RLX Remote DFlash2: Odin R9700 drafter <-> Zeus M2 Ultra (aqc-softroce) ===", flush=True)
    worker_port = 18423
    zeus_port = 18416
    odin_log = "/mnt/nvme/horde/cache/aqc113-voice/bench_rlx_odin_dflash.log"
    zeus_log = "/tmp/bench_rlx_zeus_remote_dflash.log"

    stop_remote_pattern(GPU_SSH, f"rlx-openai.*{worker_port}")
    stop_remote_pattern(MAC_SSH, f"rlx-openai.*{zeus_port}", use_sudo=True)
    ssh_cmd(GPU_SSH, f"ping6 -c 1 -I {GPU_IFACE} fe80::8c:ee81:ea81:c64b", check=False)

    odin_cmd = (
        f"HIP_VISIBLE_DEVICES={GPU_HIP_DEV} LD_LIBRARY_PATH=/opt/rocm/lib "
        f"RLX_AQC_ROCE_LIB={GPU_PEER_LIB} RLX_AQC_ROCE_IFACE={GPU_IFACE} "
        f"{GPU_RLX_BIN} --rdma-backend aqc-softroce --rdma-device {GPU_IB_DEV} --rdma-gid-index {GPU_GID_IDX} "
        f"--dflash-worker 0.0.0.0:{worker_port} "
        f"--engine qwen4exp --weights {GPU_WEIGHTS} --dflash {GPU_DFLASH} "
        f"--device rocm --cap {CAP} --qsa-long-ctx"
    )
    zeus_cmd = (
        f"sudo -n env RLX_AQC_ROCE_LIB={MAC_AQC_LIB} RLX_AQC_ROCE_IFACE={MAC_IFACE} "
        f"{MAC_RLX_BIN} --host 0.0.0.0 --port {zeus_port} --max-tokens {MAX_TOKENS} "
        f"--rdma-backend aqc-softroce --require-rdma "
        f"--engine qwen4exp --weights {MAC_WEIGHTS} --model-id {MODEL_ID} "
        f"--device metal --cap {CAP} --qsa-long-ctx --prefill-chunk {PREFILL_CHUNK} "
        f"--dflash-taps-from {MAC_DFLASH}/config.json "
        f"--dflash-remote rlxrdma://{GPU_IP}:{worker_port}"
    )

    p_odin = start_remote(GPU_SSH, odin_cmd, odin_log)
    # Poll TCP port until Odin standalone DFlash2 worker finishes loading Qwen4-35B-A3B
    deadline = time.monotonic() + 240.0
    ready = False
    while time.monotonic() < deadline:
        if p_odin.poll() is not None:
            raise RuntimeError(f"Odin dflash-worker exited early rc={p_odin.returncode}")
        try:
            with socket.create_connection((GPU_IP, worker_port), timeout=2.0):
                ready = True
                break
        except OSError:
            time.sleep(2.0)
    if not ready:
        raise TimeoutError(f"Odin dflash-worker did not open {GPU_IP}:{worker_port} within 240s")
    print(f"  Odin dflash-worker listening on {GPU_IP}:{worker_port}", flush=True)
    p_zeus = start_remote(MAC_SSH, zeus_cmd, zeus_log)
    try:
        wait_health(f"http://{MAC_IP}:{zeus_port}/health", timeout_s=240.0, proc=p_zeus)
        _ = stream_chat(f"http://{MAC_IP}:{zeus_port}", MODEL_ID, "Say OK.", max_tokens=8)
        results: dict[str, Any] = {}
        for plen in prompt_lens:
            prompt = make_prompt(plen)
            _ = stream_chat(f"http://{MAC_IP}:{zeus_port}", MODEL_ID, prompt, max_tokens=8)
            rows = []
            for i in range(iters):
                r = stream_chat(f"http://{MAC_IP}:{zeus_port}", MODEL_ID, prompt, max_tokens=MAX_TOKENS)
                rows.append(r)
                print(
                    f"  RLX-remote-dflash p={plen} iter={i+1}/{iters}: "
                    f"ptok={r['prompt_tokens']} ttft={r['ttft_ms']}ms decode={r['decode_tok_s']}tok/s",
                    flush=True,
                )
            results[str(plen)] = agg(rows)
        en0 = ping_en0_loss()
        worker_tail = ssh_cmd(GPU_SSH, f"tail -n 20 {odin_log}", check=False).stdout.strip()
        return {"engine": "RLX Remote DFlash2 (aqc-softroce)", "en0_ping": en0, "worker_log_tail": worker_tail, "results": results}
    finally:
        stop_remote_pattern(MAC_SSH, f"rlx-openai.*{zeus_port}", use_sudo=True)
        stop_remote_pattern(GPU_SSH, f"rlx-openai.*{worker_port}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "docs" / "rlx_vs_llamacpp_qwen4_receipt.json"))
    ap.add_argument("--prompt-lens", default="2048,4096,8192")
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--modes", default="llama,rlx_ar,rlx_dflash,pd_aqc,pd_tcp,remote_dflash")
    args = ap.parse_args()

    prompt_lens = [int(x) for x in args.prompt_lens.split(",") if x.strip()]
    modes = {m.strip() for m in args.modes.split(",") if m.strip()}
    out_path = Path(args.out)

    existing_runs: dict[str, Any] = {}
    if out_path.exists() and len(modes) < 6:
        try:
            existing = json.loads(out_path.read_text())
            if isinstance(existing.get("runs"), dict):
                existing_runs = existing["runs"]
        except Exception:
            pass
    doc: dict[str, Any] = {
        "provenance": gather_provenance(),
        "prompt_lens": prompt_lens,
        "iters": args.iters,
        "runs": existing_runs,
    }
    save_out(out_path, doc)

    steps = [
        ("llama", lambda: run_llama_baseline(prompt_lens, args.iters)),
        ("rlx_ar", lambda: run_rlx_single(prompt_lens, args.iters, use_dflash=False)),
        ("rlx_dflash", lambda: run_rlx_single(prompt_lens, args.iters, use_dflash=True)),
        ("pd_aqc", lambda: run_rlx_disagg(prompt_lens, args.iters, backend="aqc-softroce")),
        ("pd_tcp", lambda: run_rlx_disagg(prompt_lens, args.iters, backend="tcp")),
        ("remote_dflash", lambda: run_rlx_remote_dflash(prompt_lens, args.iters)),
    ]
    for name, fn in steps:
        if name not in modes:
            continue
        try:
            doc["runs"][name] = fn()
        except Exception as exc:
            print(f"[ERROR] mode={name}: {exc}", file=sys.stderr, flush=True)
            doc["runs"][name] = {"error": str(exc)}
        save_out(out_path, doc)

    print("\n=== DONE ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
