#!/usr/bin/env python3
"""Apples-to-apples 10G vs 10G activation-tensor sync benchmark: Zeus (AQC113 en0) <-> z840 (mlx5_2 10G).

Measures 5,120-byte bfloat16 hidden-state syncs ([1, 2560], Qwen3.5-4B layer boundary) over:
  1. AQC113 Ring-1 poll-mode SoftRoCE (libaqc_roce.dylib <-> libibv_roce_peer.so on mlx5_2)
  2. Standard kernel TCP_NODELAY over the exact same 10G physical path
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
Z840 = os.environ.get("AQC_LINUX_SSH", "user@linux-host")
BUILD_HOST = os.environ.get("AQC_BUILD_SSH", Z840)
ZEUS_DIR = os.environ.get("AQC_MAC_DIR", "$HOME/aqc-softroce")
Z840_DIR = os.environ.get("AQC_LINUX_DIR", "$HOME/aqc-softroce")
BUILD_DIR = os.environ.get("AQC_BUILD_DIR", Z840_DIR)
ZEUS_PY = os.environ.get("AQC_MAC_PYTHON", "python3")
Z840_TCP_IP = os.environ.get("AQC_LINUX_IP", "192.0.2.20")

ZEUS_MAC = os.environ.get("AQC_MAC_ETH", "00:00:5e:00:53:01")
Z840_MAC = os.environ.get("AQC_LINUX_ETH", "00:00:5e:00:53:02")
Z840_LL_IP6 = os.environ.get("AQC_LINUX_LL_IP6", "fe80::2")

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
    run(["scp", *SSH_OPTS,
         str(ROOT / "rocev2/aqc_roce_transport.py"),
         str(ROOT / "rocev2/tp_sync_worker.py"),
         f"{Z840}:{Z840_DIR}/"])
    if BUILD_HOST != Z840:
        run(["ssh", *SSH_OPTS, BUILD_HOST,
             f"scp -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null "
             f"{BUILD_DIR}/libibv_roce_peer.so {Z840}:{Z840_DIR}/"])
    run(["scp", *SSH_OPTS,
         str(ROOT / "rocev2/aqc_roce_transport.py"),
         str(ROOT / "rocev2/tp_sync_worker.py"),
         f"{ZEUS}:{ZEUS_DIR}/rocev2/"])

    zeus_ll = run(["ssh", *SSH_OPTS, ZEUS,
                   "ifconfig en0 | awk '/inet6 fe80::/{sub(/%.*/, \"\", $2); print $2; exit}'"]).stdout.strip()
    run(["ssh", *SSH_OPTS, Z840, f"ping6 -c 2 -I ens5f1np1 {zeus_ll}"], check=False)

    out: dict[str, object] = {}
    for transport in ("roce", "tcp"):
        p_cmd = (
            f"python3 {Z840_DIR}/tp_sync_worker.py --role peer --transport {transport} "
            f"--lib {Z840_DIR}/libibv_roce_peer.so --ib-dev mlx5_2 --gid-idx 3 --tcp-port 19878"
        )
        proc = subprocess.Popen(
            ["ssh", *SSH_OPTS, Z840, p_cmd],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        assert proc.stdin and proc.stdout
        try:
            ready = proc.stdout.readline().strip()
            if transport == "roce":
                m = re.match(
                    r"PEER_READY qpn=(0x[0-9a-f]+) psn=(0x[0-9a-f]+) rkey=(0x[0-9a-f]+) vaddr=(0x[0-9a-f]+) gid=([0-9a-f]{32})",
                    ready,
                )
                if not m:
                    raise RuntimeError(f"bad PEER_READY: {ready!r} err={proc.stderr.read() if proc.stderr else ''!r}")
                rem_qpn, rem_psn, rkey, vaddr, _ = m.groups()
                local_qpn, local_psn = 0x17701, 0x5000
                proc.stdin.write(f"PEER {local_qpn:x} {local_psn:x} {ip6_to_hex(zeus_ll)}\n")
                proc.stdin.flush()
                if proc.stdout.readline().strip() != "PEER_ARMED":
                    raise RuntimeError("PEER_ARMED missing")
                z_cmd = (
                    f"sudo -n {ZEUS_PY} {ZEUS_DIR}/rocev2/tp_sync_worker.py "
                    f"--role zeus --transport roce --lib {ZEUS_DIR}/rocev2/libaqc_roce.dylib "
                    f"--src-mac {ZEUS_MAC} --dst-mac {Z840_MAC} "
                    f"--local-ip6 {zeus_ll} --peer-ip6 {Z840_LL_IP6} "
                    f"--local-qpn 0x{local_qpn:x} --local-psn 0x{local_psn:x} "
                    f"--remote-qpn {rem_qpn} --remote-psn {rem_psn} --rkey {rkey} --vaddr {vaddr}"
                )
            else:
                if ready != "PEER_TCP_READY":
                    raise RuntimeError(f"bad PEER_TCP_READY: {ready!r}")
                z_cmd = (
                    f"{ZEUS_PY} {ZEUS_DIR}/rocev2/tp_sync_worker.py "
                    f"--role zeus --transport tcp --tcp-host {Z840_TCP_IP} --tcp-port 19878"
                )
            zr = run(["ssh", *SSH_OPTS, ZEUS, z_cmd], check=False)
            if zr.returncode != 0:
                print(transport, "FAILED:", zr.stdout, zr.stderr)
                return 1
            for ln in zr.stdout.splitlines():
                if ln.startswith("TP_SYNC_10G "):
                    print(ln, flush=True)
                    out[transport] = json.loads(ln[len("TP_SYNC_10G "):])
            proc.wait(timeout=10)
        finally:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                proc.kill()

    p = ROOT / "logs/tp_sync_10g_zeus_z840.json"
    p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
