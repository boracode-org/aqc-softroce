#!/usr/bin/env python3
"""Build and run zero-syscall poll-mode AQC113 Ring-1 SoftRoCE via AqcDirectRing.kext (en0 stays 100% live!)."""
from __future__ import annotations

import os
import re
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ZEUS = os.environ.get("AQC_MAC_SSH", "user@mac-host")
ZEUS_DIR = os.environ.get("AQC_MAC_DIR", "$HOME/aqc-softroce")
ZEUS_MAC = os.environ.get("AQC_MAC_ETH", "00:00:5e:00:53:01")
ZEUS_LL_IP6 = os.environ.get("AQC_MAC_LL_IP6", "fe80::1")

PEERS = {
    "peer0": {
        "ssh": os.environ.get("AQC_LINUX_SSH", "user@linux-host"),
        "dir": os.environ.get("AQC_LINUX_DIR", "$HOME/aqc-softroce"),
        "mac": os.environ.get("AQC_LINUX_ETH", "00:00:5e:00:53:02"),
        "ll_ip6": os.environ.get("AQC_LINUX_LL_IP6", "fe80::2"),
        "iface": os.environ.get("AQC_LINUX_IFACE", "eth0"),
        "ib_dev": os.environ.get("AQC_LINUX_IB_DEV", "mlx5_0"),
        "gid_idx": int(os.environ.get("AQC_LINUX_GID_IDX", "3")),
    },
}

SSH_OPTS = [
    "-o", "BatchMode=yes",
    "-o", "ConnectTimeout=8",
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
    peer_name = "peer0"
    diag = "--diag" in sys.argv[1:]
    keep_l0_ns = None
    for i, a in enumerate(sys.argv[1:]):
        if a == "--keep-l0-ns" and i + 2 < len(sys.argv):
            keep_l0_ns = sys.argv[i + 2]
        elif a == "--peer" and i + 2 < len(sys.argv):
            peer_name = sys.argv[i + 2]
    peer = PEERS[peer_name]

    print(f"==> Staging and building zeus_softroce_aqc on zeus (peer={peer_name})...", flush=True)
    run(["scp", *SSH_OPTS,
         str(ROOT / "kext/AqcUCIO.h"),
         f"{ZEUS}:{ZEUS_DIR}/kext/"])
    run(["scp", *SSH_OPTS,
         str(ROOT / "rocev2/roce_wire.h"),
         str(ROOT / "rocev2/zeus_softroce_aqc.c"),
         f"{ZEUS}:{ZEUS_DIR}/rocev2/"])
    b = run(["ssh", *SSH_OPTS, ZEUS,
             f"cc -O3 -mcpu=apple-m2 -Wall -Wextra -I{ZEUS_DIR}/kext -framework IOKit -framework CoreFoundation "
             f"{ZEUS_DIR}/rocev2/zeus_softroce_aqc.c -o {ZEUS_DIR}/rocev2/zeus_softroce_aqc"])
    if b.stderr.strip():
        print(b.stderr.strip(), flush=True)

    # Ensure responder exists on peer
    run(["ssh", *SSH_OPTS, peer["ssh"], f"mkdir -p {peer['dir']}"])
    run(["scp", *SSH_OPTS, str(ROOT / "rocev2/z840_rc_responder.c"), f"{peer['ssh']}:{peer['dir']}/"])
    run(["ssh", *SSH_OPTS, peer["ssh"],
         f"gcc -O2 -Wall {peer['dir']}/z840_rc_responder.c -o {peer['dir']}/z840_rc_responder -libverbs"])

    # Discover live Zeus en0 link-local IPv6 and prime peer NDP cache
    ll_out = run(["ssh", *SSH_OPTS, ZEUS, "ifconfig en0 | awk '/inet6 fe80::/{sub(/%.*/, \"\", $2); print $2; exit}'"]).stdout.strip()
    zeus_ll_ip6 = ll_out or ZEUS_LL_IP6
    print(f"==> Zeus en0 live IPv6 LL: {zeus_ll_ip6} (priming {peer_name} {peer['iface']} NDP)...", flush=True)
    run(["ssh", *SSH_OPTS, peer["ssh"], f"ping6 -c 2 -I {peer['iface']} {zeus_ll_ip6}"], check=False)

    zeus_gid_hex = ip6_to_hex(zeus_ll_ip6)
    if peer_name == "odin":
        matrix = [
            (64,   1000, 100, 0,     64),
            (1024, 1000, 100, 20000, 64),
        ]
    else:
        matrix = [
            (64,   2000, 200, 0,      64),
            (256,  2000, 200, 0,      64),
            (1024, 2000, 200, 100000, 128),
            (1024, 500,  100, 200000, 192),
        ]
    if diag or "--quick" in sys.argv[1:]:
        matrix = [(64, 500, 100, 0, 64)]

    for idx, (size, iters, warmup, bw_pkts, bw_win) in enumerate(matrix):
        local_qpn = 0x15500 + idx
        local_psn = 0x3000 + idx * 10
        print(f"\n=== RING-1 POLL-MODE zeus<->{peer_name} size={size} iters={iters} warmup={warmup} bw_pkts={bw_pkts} win={bw_win} ===", flush=True)
        proc = subprocess.Popen(
            ["ssh", *SSH_OPTS, peer["ssh"],
             f"{peer['dir']}/z840_rc_responder --dev {peer['ib_dev']} --gid-idx {peer['gid_idx']} --mtu 1024"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        assert proc.stdin and proc.stdout
        try:
            ready = proc.stdout.readline().strip()
            m = re.match(r"READY qpn=(0x[0-9a-f]+) psn=(0x[0-9a-f]+) rkey=(0x[0-9a-f]+) vaddr=(0x[0-9a-f]+) gid=([0-9a-f]{32})", ready)
            if not m:
                raise RuntimeError(f"bad READY: {ready!r} err={proc.stderr.read() if proc.stderr else ''!r}")
            rem_qpn, _rem_psn, rkey, vaddr, _rem_gid = m.groups()
            proc.stdin.write(f"PEER {local_qpn:x} {local_psn:x} {zeus_gid_hex}\n")
            proc.stdin.flush()
            armed = proc.stdout.readline().strip()
            if armed != "ARMED":
                raise RuntimeError(f"expected ARMED, got {armed!r}")

            cmd = (
                f"sudo -n {ZEUS_DIR}/rocev2/zeus_softroce_aqc"
                f" --sidecar-q 1"
                f" --src-mac {ZEUS_MAC} --dst-mac {peer['mac']}"
                f" --local-ip6 {zeus_ll_ip6} --peer-ip6 {peer['ll_ip6']}"
                f" --local-qpn 0x{local_qpn:x} --local-psn 0x{local_psn:x}"
                f" --remote-qpn {rem_qpn} --rkey {rkey} --vaddr {vaddr}"
                f" --size {size} --iters {iters} --warmup {warmup}"
                f" --bw-pkts {bw_pkts} --bw-win {bw_win}"
                + (f" --keep-l0-ns {keep_l0_ns}" if keep_l0_ns else "")
                + (" --diag" if diag else "")
            )
            res = run(["ssh", *SSH_OPTS, ZEUS, cmd], check=False)
            if res.stdout.strip():
                print(res.stdout.strip(), flush=True)
            if res.stderr.strip():
                print("STDERR:", res.stderr.strip(), flush=True)

            proc.stdin.write(f"VERIFY 0 {size}\n")
            proc.stdin.flush()
            print(f"{peer_name.upper()}_VERIFY:", proc.stdout.readline().strip(), flush=True)
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            if res.returncode != 0:
                print(f"[FAILED rc={res.returncode}]", flush=True)
                return res.returncode
        finally:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                proc.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
