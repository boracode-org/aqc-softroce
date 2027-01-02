#!/usr/bin/env python3
"""Orchestrate Zeus (Apple M2 Ultra Metal MLX) <-> Odin (NVIDIA RTX 4090 CUDA MLX) split Qwen3.5-4B-4bit inference.

Compiles libaqc_roce.dylib (Zeus) and libibv_roce_peer.so (Odin), runs single-node Zeus baseline,
then runs split 16+16 layer inference over Ring-1 SoftRoCE vs TCP_NODELAY and verifies token parity.
"""
from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ZEUS = os.environ.get("AQC_MAC_SSH", "user@mac-host")
ODIN = os.environ.get("AQC_GPU_SSH", "user@linux-gpu-host")
ZEUS_DIR = os.environ.get("AQC_MAC_DIR", "$HOME/aqc-softroce")
ODIN_DIR = os.environ.get("AQC_GPU_DIR", "$HOME/aqc-softroce")

ZEUS_PY = os.environ.get("AQC_MAC_PYTHON", "python3")
ODIN_PY = os.environ.get("AQC_GPU_PYTHON", "python3")
ZEUS_MODEL = os.environ.get("AQC_MAC_MODEL", "mlx-community/Qwen3.5-4B-4bit")
ODIN_MODEL = os.environ.get("AQC_GPU_MODEL", f"{ODIN_DIR}/models")
ODIN_TCP_IP = os.environ.get("AQC_GPU_IP", "192.0.2.30")

ZEUS_MAC = os.environ.get("AQC_MAC_ETH", "00:00:5e:00:53:01")
ODIN_MAC = os.environ.get("AQC_GPU_ETH", "00:00:5e:00:53:03")
ODIN_LL_IP6 = os.environ.get("AQC_GPU_LL_IP6", "fe80::3")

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
    print("==> Building libaqc_roce.dylib on Zeus and libibv_roce_peer.so on Odin...", flush=True)
    run(["scp", *SSH_OPTS,
         str(ROOT / "rocev2/roce_wire.h"),
         str(ROOT / "rocev2/libaqc_roce.h"),
         str(ROOT / "rocev2/libaqc_roce.c"),
         str(ROOT / "rocev2/aqc_roce_transport.py"),
         str(ROOT / "rocev2/split_qwen_infer.py"),
         f"{ZEUS}:{ZEUS_DIR}/rocev2/"])
    run(["ssh", *SSH_OPTS, ZEUS,
         f"cc -O3 -mcpu=apple-m2 -shared -fPIC -Wall -Wextra -I{ZEUS_DIR}/kext "
         f"-framework IOKit -framework CoreFoundation "
         f"{ZEUS_DIR}/rocev2/libaqc_roce.c -o {ZEUS_DIR}/rocev2/libaqc_roce.dylib"])

    run(["scp", *SSH_OPTS,
         str(ROOT / "rocev2/libibv_roce_peer.c"),
         str(ROOT / "rocev2/aqc_roce_transport.py"),
         str(ROOT / "rocev2/split_qwen_infer.py"),
         f"{ODIN}:{ODIN_DIR}/"])
    run(["ssh", *SSH_OPTS, ODIN,
         f"gcc -O3 -shared -fPIC -Wall -Wextra {ODIN_DIR}/libibv_roce_peer.c "
         f"-o {ODIN_DIR}/libibv_roce_peer.so -libverbs"])

    zeus_ll = run(["ssh", *SSH_OPTS, ZEUS,
                   "ifconfig en0 | awk '/inet6 fe80::/{sub(/%.*/, \"\", $2); print $2; exit}'"]).stdout.strip()
    print(f"==> Zeus en0 IPv6 LL: {zeus_ll} (priming Odin enp4s0f1np1 NDP)...", flush=True)
    run(["ssh", *SSH_OPTS, ODIN, f"ping6 -c 2 -I enp4s0f1np1 {zeus_ll}"], check=False)

    print("\n=== 1) SINGLE-NODE BASELINE (Zeus M2 Ultra Metal MLX, all 32 layers) ===", flush=True)
    s_out = run(["ssh", *SSH_OPTS, ZEUS,
                 f"{ZEUS_PY} {ZEUS_DIR}/rocev2/split_qwen_infer.py --role single --model {ZEUS_MODEL} --max-tokens 48"])
    single = None
    for line in s_out.stdout.splitlines():
        if line.startswith("SINGLE_RESULT "):
            single = json.loads(line[len("SINGLE_RESULT "):])
            print(line, flush=True)
    if not single:
        print("SINGLE FAILED:", s_out.stdout, s_out.stderr)
        return 1

    results = {"single": single}
    for transport in ("roce", "tcp"):
        print(f"\n=== 2) SPLIT 16+16 INFERENCE: Zeus (M2 Ultra) <-> Odin (RTX 4090) over {transport.upper()} ===", flush=True)
        odin_cmd = (
            f"{ODIN_PY} {ODIN_DIR}/split_qwen_infer.py --role odin --transport {transport} "
            f"--model {ODIN_MODEL} --split-layer 16 --lib {ODIN_DIR}/libibv_roce_peer.so "
            f"--ib-dev rocep4s0f1 --gid-idx 1 --tcp-port 19876"
        )
        proc = subprocess.Popen(
            ["ssh", *SSH_OPTS, ODIN, odin_cmd],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        assert proc.stdin and proc.stdout
        try:
            ready = proc.stdout.readline().strip()
            print("ODIN:", ready, flush=True)
            if transport == "roce":
                m = re.match(
                    r"ODIN_READY qpn=(0x[0-9a-f]+) psn=(0x[0-9a-f]+) rkey=(0x[0-9a-f]+) vaddr=(0x[0-9a-f]+) gid=([0-9a-f]{32})",
                    ready,
                )
                if not m:
                    raise RuntimeError(f"bad ODIN_READY: {ready!r} err={proc.stderr.read() if proc.stderr else ''!r}")
                rem_qpn, rem_psn, rkey, vaddr, _rem_gid = m.groups()
                local_qpn, local_psn = 0x16601, 0x4000
                run(["ssh", *SSH_OPTS, ODIN, f"ping6 -c 1 -I enp4s0f1np1 {zeus_ll}"], check=False)
                proc.stdin.write(f"PEER {local_qpn:x} {local_psn:x} {ip6_to_hex(zeus_ll)}\n")
                proc.stdin.flush()
                armed = proc.stdout.readline().strip()
                if armed != "ODIN_ARMED":
                    raise RuntimeError(f"expected ODIN_ARMED, got {armed!r} err={proc.stderr.read() if proc.stderr else ''!r}")

                z_cmd = (
                    f"sudo -n {ZEUS_PY} {ZEUS_DIR}/rocev2/split_qwen_infer.py --role zeus --transport roce "
                    f"--model {ZEUS_MODEL} --split-layer 16 --max-tokens 48 --tp-sync-iters 256 "
                    f"--lib {ZEUS_DIR}/rocev2/libaqc_roce.dylib "
                    f"--src-mac {ZEUS_MAC} --dst-mac {ODIN_MAC} "
                    f"--local-ip6 {zeus_ll} --peer-ip6 {ODIN_LL_IP6} "
                    f"--local-qpn 0x{local_qpn:x} --local-psn 0x{local_psn:x} "
                    f"--remote-qpn {rem_qpn} --remote-psn {rem_psn} --rkey {rkey} --vaddr {vaddr} "
                    f"--keep-l0-ns 9000"
                )
            else:
                if not ready.startswith("ODIN_TCP_READY"):
                    raise RuntimeError(f"bad ODIN_TCP_READY: {ready!r} err={proc.stderr.read() if proc.stderr else ''!r}")
                z_cmd = (
                    f"{ZEUS_PY} {ZEUS_DIR}/rocev2/split_qwen_infer.py --role zeus --transport tcp "
                    f"--model {ZEUS_MODEL} --split-layer 16 --max-tokens 48 --tp-sync-iters 256 "
                    f"--tcp-host {ODIN_TCP_IP} --tcp-port 19876"
                )

            z_res = run(["ssh", *SSH_OPTS, ZEUS, z_cmd], check=False)
            if z_res.stderr.strip():
                print("ZEUS STDERR:", z_res.stderr.strip(), flush=True)
            parsed = None
            for line in z_res.stdout.splitlines():
                if line.startswith("SPLIT_RESULT "):
                    parsed = json.loads(line[len("SPLIT_RESULT "):])
                    print(line, flush=True)
            if z_res.returncode != 0 or not parsed:
                print(f"[{transport} FAILED rc={z_res.returncode}] stdout={z_res.stdout}", flush=True)
                err_txt = proc.stderr.read() if proc.stderr else ""
                if err_txt.strip():
                    print("ODIN STDERR:", err_txt.strip(), flush=True)
                return 2
            matches = sum(a == b for a, b in zip(single["token_ids"], parsed["token_ids"]))
            print(f"==> {transport.upper()} TOKEN PARITY vs SINGLE ZEUS: {matches}/{len(single['token_ids'])} exact match", flush=True)
            results[transport] = parsed
            proc.wait(timeout=10)
        finally:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                proc.kill()

    out_path = ROOT / "logs/split_qwen35_4b_zeus_odin.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\n==> Saved full receipt to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
