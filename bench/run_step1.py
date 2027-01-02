#!/usr/bin/env python3
"""Step 1 baseline runner: symmetric UDP RTT across zeus (AQC113) <-> S7008F <-> z840 (CX-4 Lx)."""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "bench" / "udp_lat.c"

ZEUS_HOST = os.environ.get("AQC_MAC_SSH", "user@mac-host")
ZEUS_DIR = os.environ.get("AQC_MAC_DIR", "/tmp/aqc-softroce")
ZEUS_IP = os.environ.get("AQC_MAC_IP", "192.0.2.10")

Z840_HOST = os.environ.get("AQC_LINUX_SSH", "user@linux-host")
Z840_DIR = os.environ.get("AQC_LINUX_DIR", "/tmp/aqc-softroce")
Z840_IP = os.environ.get("AQC_LINUX_IP", "192.0.2.20")
Z840_IFACE = os.environ.get("AQC_LINUX_IFACE", "eth0")

SSH_OPTS = [
    "-o", "ConnectTimeout=5",
    "-o", "BatchMode=yes",
    "-o", "ControlMaster=no",
    "-o", "ControlPath=none",
]


def run_ssh(host: str, cmd: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    res = subprocess.run(
        ["ssh", *SSH_OPTS, host, cmd],
        text=True,
        capture_output=True,
    )
    if check and res.returncode != 0:
        raise RuntimeError(
            f"ssh {host} {cmd!r} failed (rc={res.returncode}): stdout={res.stdout!r} stderr={res.stderr!r}"
        )
    return res


def stage_and_build() -> None:
    print("==> Staging and building udp_lat on macOS and Linux peers...")
    run_ssh(ZEUS_HOST, f"mkdir -p {shlex.quote(ZEUS_DIR)}")
    run_ssh(Z840_HOST, f"mkdir -p {shlex.quote(Z840_DIR)} {shlex.quote(Z840_DIR + '/tmp')}")

    subprocess.run(["scp", *SSH_OPTS, str(SRC), f"{ZEUS_HOST}:{ZEUS_DIR}/udp_lat.c"], check=True)
    subprocess.run(["scp", *SSH_OPTS, str(SRC), f"{Z840_HOST}:{Z840_DIR}/udp_lat.c"], check=True)

    run_ssh(
        ZEUS_HOST,
        f"clang -O3 -Wall -Wextra -o {ZEUS_DIR}/udp_lat {ZEUS_DIR}/udp_lat.c",
    )
    run_ssh(
        Z840_HOST,
        f"TMPDIR={Z840_DIR}/tmp gcc -O3 -Wall -Wextra -o {Z840_DIR}/udp_lat {Z840_DIR}/udp_lat.c",
    )
    print("==> Build complete on both hosts.")


def run_case(port: int, size: int, iters: int, warmup: int, spin: bool, busy_poll: int) -> str:
    srv_args = [
        f"{Z840_DIR}/udp_lat", "server",
        "--bind", Z840_IP,
        "--iface", Z840_IFACE,
        "--port", str(port),
        "--max-pkts", str(iters + warmup + 10),
    ]
    if spin:
        srv_args.append("--spin")
    if busy_poll > 0:
        srv_args.extend(["--busy-poll", str(busy_poll)])

    cli_args = [
        f"{ZEUS_DIR}/udp_lat", "client",
        "--bind", ZEUS_IP,
        "--peer", Z840_IP,
        "--port", str(port),
        "--size", str(size),
        "--iters", str(iters),
        "--warmup", str(warmup),
        "--quit",
    ]
    if spin:
        cli_args.append("--spin")

    srv = subprocess.Popen(
        ["ssh", *SSH_OPTS, Z840_HOST, " ".join(shlex.quote(a) for a in srv_args)],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    time.sleep(0.6)
    try:
        cli = subprocess.run(
            ["ssh", *SSH_OPTS, ZEUS_HOST, " ".join(shlex.quote(a) for a in cli_args)],
            text=True,
            capture_output=True,
            timeout=30,
        )
        out = cli.stdout.strip()
        err = cli.stderr.strip()
        if cli.returncode != 0:
            raise RuntimeError(f"client failed (rc={cli.returncode}): stdout={out!r} stderr={err!r}")
        return out
    finally:
        try:
            srv.wait(timeout=5)
        except subprocess.TimeoutExpired:
            srv.kill()
            srv.wait()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=14791)
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--warmup", type=int, default=200)
    args = ap.parse_args()

    stage_and_build()
    cases = [
        (64, False, 0),
        (64, True, 50),
        (1024, True, 50),
        (1400, True, 50),
    ]
    print(f"==> Running symmetric UDP baseline on port {args.port} (zeus {ZEUS_IP} en0 <-> z840 {Z840_IP} {Z840_IFACE})")
    for size, spin, bp in cases:
        res = run_case(args.port, size, args.iters, args.warmup, spin, bp)
        print(f"[size={size:4d} spin={int(spin)} z840_bp={bp:2d}] {res}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
