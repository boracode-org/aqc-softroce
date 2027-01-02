#!/usr/bin/env python3
"""Build and run IPv4 SoftRoCE (SOCK_RAW IP_HDRINCL + SOCK_DGRAM RX) on macOS en0 <-> Linux libibverbs."""
from __future__ import annotations

import os
import re
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ZEUS = os.environ.get("AQC_MAC_SSH", "user@mac-host")
Z840 = os.environ.get("AQC_LINUX_SSH", "user@linux-host")
ZEUS_DIR = os.environ.get("AQC_MAC_DIR", "$HOME/aqc-softroce") + "/rocev2"
Z840_DIR = os.environ.get("AQC_LINUX_DIR", "$HOME/aqc-softroce")
ZEUS_IP4 = os.environ.get("AQC_MAC_IP", "192.0.2.10")
Z840_IP4 = os.environ.get("AQC_LINUX_IP", "192.0.2.20")

SSH_OPTS = [
    "-o", "BatchMode=yes",
    "-o", "ConnectTimeout=8",
    "-o", "StrictHostKeyChecking=no",
    "-o", "UserKnownHostsFile=/dev/null",
    "-o", "ControlMaster=no",
    "-o", "ControlPath=none",
]


def ip4_mapped_gid_hex(ip4: str) -> str:
    return (b"\x00" * 10 + b"\xff\xff" + socket.inet_pton(socket.AF_INET, ip4)).hex()


def run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, text=True, capture_output=True, check=check)


def main() -> int:
    print("==> Staging and building zeus_softroce_v4 on zeus...", flush=True)
    run(["ssh", *SSH_OPTS, ZEUS, f"mkdir -p {ZEUS_DIR}"])
    run(["scp", *SSH_OPTS, str(ROOT / "rocev2/roce_wire.h"), str(ROOT / "rocev2/zeus_softroce_v4.c"), f"{ZEUS}:{ZEUS_DIR}/"])
    r = run(["ssh", *SSH_OPTS, ZEUS, f"cc -O3 -mcpu=apple-m2 -Wall -Wextra {ZEUS_DIR}/zeus_softroce_v4.c -o {ZEUS_DIR}/zeus_softroce_v4"])
    if r.stderr:
        print(r.stderr, flush=True)

    zeus_gid_hex = ip4_mapped_gid_hex(ZEUS_IP4)
    tests = [
        ("write",    64,   1000, 100, 0,      0,   1,  "0x00", 1),
        ("write",    64,   1000, 100, 0,      0,   1,  "0xb8", 1),
        ("write",    64,   1000, 100, 0,      0,   1,  "0x00", 0),
        ("read",     64,   1000, 100, 0,      0,   1,  "0x00", 1),
        ("write",    1024, 1000, 100, 0,      0,   1,  "0x00", 1),
        ("read",     1024, 1000, 100, 0,      0,   1,  "0x00", 1),
        ("bw_write", 1024, 0,    0,   50000,  64,  16, "0x00", 1),
        ("bw_write", 1024, 0,    0,   100000, 128, 32, "0x00", 1),
        ("bw_write", 1024, 0,    0,   100000, 256, 64, "0x00", 1),
    ]

    for idx, (mode, size, iters, warmup, bw_pkts, bw_win, batch, tos, spin) in enumerate(tests):
        local_qpn = 0x13300 + idx
        local_psn = 0x2000 + idx * 10
        print(f"\n=== TEST mode={mode} size={size} tos={tos} spin={spin} bw_pkts={bw_pkts} win={bw_win} batch={batch} ===", flush=True)
        proc = subprocess.Popen(
            ["ssh", *SSH_OPTS, Z840, f"{Z840_DIR}/z840_rc_responder --dev mlx5_2 --gid-idx 5 --mtu 1024"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        assert proc.stdin and proc.stdout
        try:
            ready = proc.stdout.readline().strip()
            m = re.match(r"READY qpn=(0x[0-9a-f]+) psn=(0x[0-9a-f]+) rkey=(0x[0-9a-f]+) vaddr=(0x[0-9a-f]+) gid=([0-9a-f]{32})", ready)
            if not m:
                err = proc.stderr.read() if proc.stderr else ""
                raise RuntimeError(f"bad READY: {ready!r} err={err!r}")
            rem_qpn, _rem_psn, rkey, vaddr, _rem_gid = m.groups()
            proc.stdin.write(f"PEER {local_qpn:x} {local_psn:x} {zeus_gid_hex}\n")
            proc.stdin.flush()
            armed = proc.stdout.readline().strip()
            if armed != "ARMED":
                raise RuntimeError(f"expected ARMED, got {armed!r}")

            cmd = (
                f"sudo -n {ZEUS_DIR}/zeus_softroce_v4 en0 {ZEUS_IP4} {Z840_IP4} "
                f"0x{local_qpn:x} 0x{local_psn:x} {rem_qpn} {rkey} {vaddr} "
                f"{size} {iters} {warmup} {mode} {bw_pkts} {bw_win} {batch} {tos} {spin}"
            )
            res = run(["ssh", *SSH_OPTS, ZEUS, cmd], check=False)
            print(res.stdout.strip(), flush=True)
            if res.stderr.strip():
                print("STDERR:", res.stderr.strip(), flush=True)

            proc.stdin.write(f"VERIFY 0 {size}\n")
            proc.stdin.flush()
            chk = proc.stdout.readline().strip()
            print("Z840_VERIFY:", chk, flush=True)
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()

            if res.returncode != 0:
                c = run(["ssh", *SSH_OPTS, Z840, "grep -H '' /sys/class/infiniband/mlx5_2/ports/1/hw_counters/rx_icrc_encapsulated /sys/class/infiniband/mlx5_2/ports/1/hw_counters/rx_write_requests 2>/dev/null || true"], check=False)
                print(c.stdout.strip(), flush=True)
                break
        finally:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                proc.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
