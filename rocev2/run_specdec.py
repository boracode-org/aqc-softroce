#!/usr/bin/env python3
"""Orchestrate Distributed Speculative Decoding (Odin RTX 4090 4-bit drafter <-> Zeus M2 Ultra BF16 target)."""
from __future__ import annotations

import json
import os
import re
import socket
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ZEUS = os.environ.get("AQC_MAC_SSH", "user@mac-host")
ODIN = os.environ.get("AQC_GPU_SSH", "user@linux-gpu-host")
ZEUS_DIR = os.environ.get("AQC_MAC_DIR", "$HOME/aqc-softroce")
ODIN_DIR = os.environ.get("AQC_GPU_DIR", "$HOME/aqc-softroce")

ZEUS_PY = os.environ.get("AQC_MAC_PYTHON", "python3")
ODIN_PY = os.environ.get("AQC_GPU_PYTHON", "python3")
ZEUS_TARGET = os.environ.get("AQC_MAC_MODEL", f"{ZEUS_DIR}/models/Qwen3-1.7B")
ODIN_DRAFT = os.environ.get("AQC_GPU_MODEL", f"{ODIN_DIR}/models/Qwen3-1.7B-4bit")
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
    run(["scp", *SSH_OPTS, str(ROOT / "rocev2/specdec_worker.py"), f"{ZEUS}:{ZEUS_DIR}/rocev2/"])
    run(["scp", *SSH_OPTS, str(ROOT / "rocev2/specdec_worker.py"), f"{ODIN}:{ODIN_DIR}/"])

    zeus_ll = run(["ssh", *SSH_OPTS, ZEUS,
                   "ifconfig en0 | awk '/inet6 fe80::/{sub(/%.*/, \"\", $2); print $2; exit}'"]).stdout.strip()
    run(["ssh", *SSH_OPTS, ODIN, f"ping6 -c 2 -I enp4s0f1np1 {zeus_ll}"], check=False)

    print("=== 1) SINGLE-NODE BASELINE: Zeus M2 Ultra BF16 Qwen3-1.7B (128 tokens) ===", flush=True)
    sr = run(["ssh", *SSH_OPTS, ZEUS,
              f"{ZEUS_PY} {ZEUS_DIR}/rocev2/specdec_worker.py --role single --model {ZEUS_TARGET} --max-tokens 128"])
    single = None
    for ln in sr.stdout.splitlines():
        if ln.startswith("SPECDEC_SINGLE "):
            single = json.loads(ln[len("SPECDEC_SINGLE "):])
            print(ln, flush=True)
    if not single:
        print("SINGLE FAILED:", sr.stdout, sr.stderr)
        return 1

    results: dict[str, object] = {"single": single}
    for transport in ("roce", "tcp"):
        for k_draft in (6, 8):
            key = f"{transport}_k{k_draft}"
            print(f"\n=== 2) SPECDEC K={k_draft}: Odin RTX 4090 (4-bit) -> Zeus M2 Ultra (BF16) over {transport.upper()} ===", flush=True)
            o_cmd = (
                f"{ODIN_PY} {ODIN_DIR}/specdec_worker.py --role odin --transport {transport} "
                f"--model {ODIN_DRAFT} --lib {ODIN_DIR}/libibv_roce_peer.so "
                f"--ib-dev rocep4s0f1 --gid-idx 1 --tcp-port 19880"
            )
            proc = subprocess.Popen(
                ["ssh", *SSH_OPTS, ODIN, o_cmd],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            assert proc.stdin and proc.stdout
            try:
                ready = proc.stdout.readline().strip()
                if transport == "roce":
                    m = re.match(
                        r"ODIN_READY qpn=(0x[0-9a-f]+) psn=(0x[0-9a-f]+) rkey=(0x[0-9a-f]+) vaddr=(0x[0-9a-f]+) gid=([0-9a-f]{32})",
                        ready,
                    )
                    if not m:
                        raise RuntimeError(f"bad ODIN_READY: {ready!r} err={proc.stderr.read() if proc.stderr else ''!r}")
                    rem_qpn, rem_psn, rkey, vaddr, _ = m.groups()
                    local_qpn, local_psn = 0x18801 + k_draft, 0x6000
                    run(["ssh", *SSH_OPTS, ODIN, f"ping6 -c 1 -I enp4s0f1np1 {zeus_ll}"], check=False)
                    proc.stdin.write(f"PEER {local_qpn:x} {local_psn:x} {ip6_to_hex(zeus_ll)}\n")
                    proc.stdin.flush()
                    if proc.stdout.readline().strip() != "ODIN_ARMED":
                        raise RuntimeError(f"ODIN_ARMED missing: {proc.stderr.read() if proc.stderr else ''!r}")
                    z_cmd = (
                        f"sudo -n {ZEUS_PY} {ZEUS_DIR}/rocev2/specdec_worker.py --role zeus --transport roce "
                        f"--model {ZEUS_TARGET} --max-tokens 128 --k-draft {k_draft} "
                        f"--lib {ZEUS_DIR}/rocev2/libaqc_roce.dylib "
                        f"--src-mac {ZEUS_MAC} --dst-mac {ODIN_MAC} "
                        f"--local-ip6 {zeus_ll} --peer-ip6 {ODIN_LL_IP6} "
                        f"--local-qpn 0x{local_qpn:x} --local-psn 0x{local_psn:x} "
                        f"--remote-qpn {rem_qpn} --remote-psn {rem_psn} --rkey {rkey} --vaddr {vaddr}"
                    )
                else:
                    if ready != "ODIN_TCP_READY":
                        raise RuntimeError(f"bad ODIN_TCP_READY: {ready!r}")
                    z_cmd = (
                        f"{ZEUS_PY} {ZEUS_DIR}/rocev2/specdec_worker.py --role zeus --transport tcp "
                        f"--model {ZEUS_TARGET} --max-tokens 128 --k-draft {k_draft} "
                        f"--tcp-host {ODIN_TCP_IP} --tcp-port 19880"
                    )
                zr = run(["ssh", *SSH_OPTS, ZEUS, z_cmd], check=False)
                if zr.stderr.strip():
                    print("ZEUS STDERR:", zr.stderr.strip(), flush=True)
                parsed = None
                for ln in zr.stdout.splitlines():
                    if ln.startswith("SPECDEC_RESULT "):
                        parsed = json.loads(ln[len("SPECDEC_RESULT "):])
                        print(ln, flush=True)
                if zr.returncode != 0 or not parsed:
                    print(f"[{key} FAILED rc={zr.returncode}] stdout={zr.stdout} odin_err={proc.stderr.read() if proc.stderr else ''}", flush=True)
                    return 2
                matches = sum(a == b for a, b in zip(single["token_ids"], parsed["token_ids"]))
                uplift = parsed["decode_tok_s"] / single["decode_tok_s"]
                print(
                    f"==> {key}: {parsed['decode_tok_s']} tok/s vs {single['decode_tok_s']} tok/s single-node "
                    f"({uplift:.2f}x uplift!), accept={parsed['accept_rate']*100:.1f}%, "
                    f"wire_p50={parsed['wire_p50_us']} us, parity={matches}/{len(single['token_ids'])}",
                    flush=True,
                )
                results[key] = parsed
                proc.wait(timeout=10)
            finally:
                try:
                    proc.terminate()
                    proc.wait(timeout=3)
                except Exception:
                    proc.kill()

    out_path = ROOT / "logs/specdec_qwen3_1p7b_zeus_odin.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\n==> Saved {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
