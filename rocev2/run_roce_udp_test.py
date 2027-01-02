#!/usr/bin/env python3
"""Run real RoCEv2 RC RDMA_WRITE + RDMA_READ from zeus macOS (en0 UDP/4791) -> z840 hardware mlx5_2."""

from __future__ import annotations

import argparse
import os
import re
import shlex
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ROCE_DIR = ROOT / "rocev2"

ZEUS_HOST = os.environ.get("AQC_MAC_SSH", "user@mac-host")
ZEUS_DIR = os.environ.get("AQC_MAC_DIR", "$HOME/aqc-softroce")
ZEUS_LL_IP6 = os.environ.get("AQC_MAC_LL_IP6", "fe80::1")

Z840_HOST = os.environ.get("AQC_LINUX_SSH", "user@linux-host")
Z840_DIR = os.environ.get("AQC_LINUX_DIR", "$HOME/aqc-softroce")
Z840_LL_IP6 = os.environ.get("AQC_LINUX_LL_IP6", "fe80::2")
Z840_GID_IDX = int(os.environ.get("AQC_LINUX_GID_IDX", "3"))

ODIN_HOST = os.environ.get("AQC_BUILD_SSH", Z840_HOST)
ODIN_DIR = os.environ.get("AQC_BUILD_DIR", Z840_DIR)

SSH_OPTS = [
    "-o", "ConnectTimeout=5",
    "-o", "BatchMode=yes",
    "-o", "ControlMaster=no",
    "-o", "ControlPath=none",
]


def ip6_to_hex(addr: str) -> str:
    return socket.inet_pton(socket.AF_INET6, addr).hex()


def run_ssh(host: str, cmd: str) -> str:
    res = subprocess.run(["ssh", *SSH_OPTS, host, cmd], text=True, capture_output=True)
    if res.returncode != 0:
        raise RuntimeError(f"ssh {host} {cmd!r} failed (rc={res.returncode}): {res.stderr}")
    return res.stdout


def build_all() -> None:
    print("==> Staging rdma-core headers and building z840_rc_responder...")
    run_ssh(Z840_HOST, f"mkdir -p {Z840_DIR}/include/infiniband {Z840_DIR}/tmp")
    local_inc = ROOT / "rocev2" / ".inc_stage"
    local_inc.mkdir(exist_ok=True)
    for hdr in ("verbs.h", "verbs_api.h", "arch.h", "ib_user_ioctl_verbs.h", "tm_types.h", "opcode.h"):
        dst = local_inc / hdr
        subprocess.run(["scp", *SSH_OPTS, f"{ODIN_HOST}:/usr/include/infiniband/{hdr}", str(dst)], check=True)
        subprocess.run(["scp", *SSH_OPTS, str(dst), f"{Z840_HOST}:{Z840_DIR}/include/infiniband/{hdr}"], check=True)
        dst.unlink(missing_ok=True)
    local_inc.rmdir()

    subprocess.run(["scp", *SSH_OPTS, str(ROCE_DIR / "z840_rc_responder.c"), f"{Z840_HOST}:{Z840_DIR}/z840_rc_responder.c"], check=True)
    run_ssh(
        Z840_HOST,
        f"TMPDIR={Z840_DIR}/tmp gcc -O2 -Wall -Wextra -I{Z840_DIR}/include "
        f"-o {Z840_DIR}/z840_rc_responder {Z840_DIR}/z840_rc_responder.c /lib/x86_64-linux-gnu/libibverbs.so.1",
    )

    print("==> Building zeus_softroce_bpf on zeus (ARMv8 hardware CRC32, L2 BPF)...")
    run_ssh(ZEUS_HOST, f"mkdir -p {shlex.quote(ZEUS_DIR)}")
    subprocess.run(
        ["scp", *SSH_OPTS, str(ROCE_DIR / "roce_wire.h"), str(ROCE_DIR / "zeus_softroce_bpf.c"), f"{ZEUS_HOST}:{ZEUS_DIR}/"],
        check=True,
    )
    run_ssh(ZEUS_HOST, f"clang -O3 -mcpu=apple-m2 -Wall -Wextra -o {ZEUS_DIR}/zeus_softroce_bpf {ZEUS_DIR}/zeus_softroce_bpf.c")
    print("==> Builds complete.")


def run_size(size: int, iters: int, warmup: int, blocking: bool = False, bw_pkts: int = 0) -> None:
    local_qpn = 0x12345
    local_psn = 0x2000
    zeus_gid_hex = ip6_to_hex(ZEUS_LL_IP6)

    proc = subprocess.Popen(
        [
            "ssh", *SSH_OPTS, Z840_HOST,
            f"{Z840_DIR}/z840_rc_responder --dev mlx5_2 --gid-idx {Z840_GID_IDX} --mtu 1024",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdin is not None and proc.stdout is not None
    try:
        ready = proc.stdout.readline().strip()
        m = re.match(r"READY qpn=(0x[0-9a-f]+) psn=(0x[0-9a-f]+) rkey=(0x[0-9a-f]+) vaddr=(0x[0-9a-f]+) gid=([0-9a-f]{32})", ready)
        if not m:
            err = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"unexpected READY line: {ready!r} stderr={err!r}")
        remote_qpn, _remote_psn, rkey, vaddr, remote_gid = m.groups()
        proc.stdin.write(f"PEER {local_qpn:x} {local_psn:x} {zeus_gid_hex}\n")
        proc.stdin.flush()
        armed = proc.stdout.readline().strip()
        if armed != "ARMED":
            err = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"expected ARMED, got {armed!r} stderr={err!r}")

        cmd = (
            f"sudo -n {ZEUS_DIR}/zeus_softroce_bpf"
            f" --local-ip6 {ZEUS_LL_IP6}"
            f" --peer-ip6 {Z840_LL_IP6}"
            f" --iface en0"
            f" --local-qpn 0x{local_qpn:x}"
            f" --local-psn 0x{local_psn:x}"
            f" --remote-qpn {remote_qpn}"
            f" --rkey {rkey}"
            f" --vaddr {vaddr}"
            f" --size {size}"
            f" --iters {iters}"
            f" --warmup {warmup}"
            + (" --blocking" if blocking else "")
            + (f" --bw-pkts {bw_pkts}" if bw_pkts > 0 else "")
        )
        res = subprocess.run(["ssh", *SSH_OPTS, ZEUS_HOST, cmd], text=True, capture_output=True, timeout=30)
        if res.stderr.strip():
            print(f"  [zeus stderr] {res.stderr.strip()}")
        if res.returncode != 0:
            raise RuntimeError(f"zeus_softroce_bpf failed (rc={res.returncode}): stdout={res.stdout!r}")
        for line in res.stdout.strip().splitlines():
            print(f"  {line}")

        m_fnv = re.search(r"fnv=(0x[0-9a-f]+)", res.stdout)
        expected_fnv = m_fnv.group(1) if m_fnv else ""
        if bw_pkts == 0:
            proc.stdin.write(f"VERIFY 0 {size}\n")
            proc.stdin.flush()
            ver = proc.stdout.readline().strip()
            print(f"  [z840 hardware RAM] {ver}")
            if expected_fnv and f"fnv={expected_fnv}" not in ver:
                raise RuntimeError(f"FNV mismatch! zeus wrote {expected_fnv}, z840 saw {ver}")
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
    finally:
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--skip-build", action="store_true")
    args = ap.parse_args()

    if not args.skip_build:
        build_all()

    run_ssh(ZEUS_HOST, f"ping6 -c 2 {Z840_LL_IP6}%en0")

    for size, blocking, bw_pkts in (
        (64, False, 0),
        (64, True, 0),
        (256, False, 0),
        (1024, False, 20000),
    ):
        print(f"\n==> Hardware RoCEv2 RC test: zeus (en0 AQC113 L2 BPF) <-> S7008F <-> z840 (mlx5_2 hardware ASIC) size={size}B blocking={blocking}")
        run_size(size, args.iters, args.warmup, blocking=blocking, bw_pkts=bw_pkts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
