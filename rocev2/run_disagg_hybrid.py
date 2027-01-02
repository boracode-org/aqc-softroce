#!/usr/bin/env python3
"""Orchestrate Cross-Vendor Hybrid Disaggregated Prefill (Qwen3.5-4B BF16:
NVIDIA RTX 4090 PyTorch CUDA prefill -> ABI v2 RoCEv2 stream / 10GbE TCP -> Apple Silicon M2 Ultra Metal MLX decode).
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAC = os.environ.get("AQC_MAC_SSH", "user@mac-host")
GPU = os.environ.get("AQC_GPU_SSH", "user@linux-gpu-host")
MAC_DIR = os.environ.get("AQC_MAC_DIR", "$HOME/aqc-softroce")
GPU_DIR = os.environ.get("AQC_GPU_DIR", "$HOME/aqc-softroce")
MAC_PY = os.environ.get("AQC_MAC_PYTHON", "python3")
GPU_PY = os.environ.get("AQC_GPU_PYTHON", "python3")
MAC_MODEL = os.environ.get("AQC_MAC_MODEL", f"{MAC_DIR}/models/qwen3.5-4b-chat")
GPU_MODEL = os.environ.get("AQC_GPU_MODEL", f"{GPU_DIR}/models/qwen3.5-4b-chat")
GPU_CUDA_DEV = os.environ.get("AQC_GPU_CUDA_DEV", "1")

MAC_ETH = os.environ.get("AQC_MAC_ETH", "00:00:5e:00:53:01")
GPU_ETH = os.environ.get("AQC_GPU_ETH", "00:00:5e:00:53:03")
GPU_LL_IP6 = os.environ.get("AQC_GPU_LL_IP6", "fe80::3")
GPU_IFACE = os.environ.get("AQC_GPU_IFACE", "enp4s0f1np1")
GPU_IB_DEV = os.environ.get("AQC_GPU_IB_DEV", "rocep4s0f1")
GPU_GID_IDX = int(os.environ.get("AQC_GPU_GID_IDX", "-1"))
GPU_TCP_HOST = os.environ.get("AQC_GPU_TCP_HOST", "192.0.2.30")

PROMPT_LENS = os.environ.get("AQC_PROMPT_LENS", "1024,2048,4096,8192")
OUT_JSON = os.environ.get("AQC_OUT_JSON", str(ROOT / "logs" / "disagg_hybrid_qwen35_4b.json"))

SSH_OPTS = [
    "-o", "BatchMode=yes",
    "-o", "ConnectTimeout=10",
    "-o", "StrictHostKeyChecking=no",
    "-o", "UserKnownHostsFile=/dev/null",
    "-o", "ControlMaster=no",
    "-o", "ControlPath=none",
]


def ip6_to_hex(addr: str) -> str:
    return socket.inet_pton(socket.AF_INET6, addr).hex()


def run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, text=True, capture_output=True, check=check)


def main() -> int:
    print("==> Staging disagg_hybrid_prefill.py + ABI v2 libs...", flush=True)
    run(["scp", *SSH_OPTS,
         str(ROOT / "rocev2/disagg_hybrid_prefill.py"),
         str(ROOT / "rocev2/aqc_roce_transport.py"),
         f"{MAC}:{MAC_DIR}/rocev2/"])
    run(["scp", *SSH_OPTS,
         str(ROOT / "rocev2/disagg_hybrid_prefill.py"),
         str(ROOT / "rocev2/aqc_roce_transport.py"),
         f"{GPU}:{GPU_DIR}/"])

    mac_ll = run(["ssh", *SSH_OPTS, MAC,
                  "ifconfig en0 | awk '/inet6 fe80::/{sub(/%.*/, \"\", $2); print $2; exit}'"]).stdout.strip()
    run(["ssh", *SSH_OPTS, GPU, f"ping6 -c 2 -I {GPU_IFACE} {mac_ll}"], check=False)

    print(f"=== 1) SINGLE-NODE BASELINE: Mac M2 Ultra Qwen3.5-4B BF16 ({PROMPT_LENS}) ===", flush=True)
    sr = run(["ssh", *SSH_OPTS, MAC,
              f"{MAC_PY} {MAC_DIR}/rocev2/disagg_hybrid_prefill.py "
              f"--role single --model {MAC_MODEL} --prompt-lens {PROMPT_LENS} --decode-tokens 32"])
    single = None
    for ln in sr.stdout.splitlines():
        if ln.startswith("HYBRID_SINGLE "):
            single = json.loads(ln[len("HYBRID_SINGLE "):])
            for k, v in single.items():
                print(f"  single n={k}: ttft={v['ttft_ms']} ms ({v['prefill_tok_s']} tok/s) decode={v['decode_tok_s']} tok/s", flush=True)
    if not single:
        print("SINGLE FAILED:", sr.stdout, sr.stderr)
        return 1

    all_out: dict[str, object] = {"single_zeus": single}
    for idx, transport in enumerate(("roce", "tcp")):
        print(f"\n=== {idx+2}) DISAGG HYBRID PREFILL: RTX 4090 -> Mac M2 Ultra ({transport.upper()}) ===", flush=True)
        port = 19890 + idx
        gpu_cmd = (
            f"CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES={GPU_CUDA_DEV} "
            f"{GPU_PY} {GPU_DIR}/disagg_hybrid_prefill.py --role odin --transport {transport} "
            f"--model {GPU_MODEL} --lib {GPU_DIR}/libibv_roce_peer.so --ib-dev {GPU_IB_DEV} "
            f"--gid-idx {GPU_GID_IDX} --tcp-bind {GPU_TCP_HOST} --tcp-port {port}"
        )
        proc = subprocess.Popen(
            ["ssh", *SSH_OPTS, GPU, gpu_cmd],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        assert proc.stdout and proc.stdin
        if transport == "roce":
            pinfo = None
            for ln in proc.stdout:
                if ln.startswith("PEER_INFO "):
                    pinfo = json.loads(ln[len("PEER_INFO "):])
                    break
            if not pinfo:
                raise RuntimeError(f"no PEER_INFO: {proc.stderr.read() if proc.stderr else ''}")
            local_qpn = 0x19910 + idx
            local_psn = 0x7100 + idx * 0x100
            proc.stdin.write(f"0x{local_qpn:x} 0x{local_psn:x} {ip6_to_hex(mac_ll)}\n")
            proc.stdin.flush()
            for ln in proc.stdout:
                if ln.strip() == "PEER_ARMED":
                    break
            mac_cmd = (
                f"sudo -n {MAC_PY} {MAC_DIR}/rocev2/disagg_hybrid_prefill.py --role zeus --transport roce "
                f"--model {MAC_MODEL} --prompt-lens {PROMPT_LENS} --decode-tokens 32 "
                f"--lib {MAC_DIR}/rocev2/libaqc_roce.dylib --src-mac {MAC_ETH} --dst-mac {GPU_ETH} "
                f"--local-ip6 {mac_ll} --peer-ip6 {GPU_LL_IP6} "
                f"--local-qpn 0x{local_qpn:x} --local-psn 0x{local_psn:x} "
                f"--remote-qpn {pinfo['qpn']} --remote-psn {pinfo['psn']} "
                f"--remote-rkey {pinfo['rkey']} --remote-vaddr {pinfo['vaddr']}"
            )
        else:
            for ln in proc.stdout:
                if ln.startswith("TCP_LISTENING "):
                    break
            mac_cmd = (
                f"{MAC_PY} {MAC_DIR}/rocev2/disagg_hybrid_prefill.py --role zeus --transport tcp "
                f"--model {MAC_MODEL} --prompt-lens {PROMPT_LENS} --decode-tokens 32 "
                f"--tcp-host {GPU_TCP_HOST} --tcp-port {port}"
            )

        zr = run(["ssh", *SSH_OPTS, MAC, mac_cmd], check=False)
        proc.wait(timeout=30)
        if zr.returncode != 0:
            print(f"{transport.upper()} FAILED:", zr.stdout, zr.stderr, proc.stderr.read() if proc.stderr else "")
            return 1

        res = None
        for ln in zr.stdout.splitlines():
            if ln.startswith("HYBRID_DISAGG "):
                res = json.loads(ln[len("HYBRID_DISAGG "):])
                for k, v in res.items():
                    s_ttft = single[k]["ttft_ms"]
                    match = sum(a == b for a, b in zip(v["token_ids"], single[k]["token_ids"]))
                    v["parity_vs_single"] = f"{match}/{len(v['token_ids'])}"
                    v["ttft_speedup_vs_single"] = round(s_ttft / v["ttft_ms"], 2)
                    print(
                        f"  {transport.upper()} n={k}: ttft={v['ttft_ms']} ms (single={s_ttft} ms, "
                        f"speedup={v['ttft_speedup_vs_single']}x) prefill={v['odin_prefill_ms']}ms "
                        f"pack={v['odin_pack_ms']}ms wire={v['wire_ms']}ms ({v['wire_gbps']} Gb/s) "
                        f"load={v['zeus_load_ms']}ms parity={v['parity_vs_single']}",
                        flush=True,
                    )
        all_out[transport] = res

    out_path = Path(OUT_JSON)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_out, indent=2) + "\n")
    print(f"\nSaved receipt: {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
