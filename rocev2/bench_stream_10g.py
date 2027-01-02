#!/usr/bin/env python3
"""10GbE RLXSNAP2 bulk streaming benchmark: z840 (mlx5_2 10G) -> Zeus (AQC113 Ring-1 en0)
comparing ABI v2 `ibv_peer_send_stream` / `aqc_roce_recv_stream` vs 10G TCP_NODELAY
across 64 KiB, 1.5 MiB (taps_preseed), 22 MiB, 32 MiB, and 64 MiB + two-stage RLXSNAP2.
"""
from __future__ import annotations

import json
import os
import re
import socket
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ZEUS = os.environ.get("AQC_MAC_SSH", "user@mac-host")
Z840 = os.environ.get("AQC_LINUX_SSH", "user@linux-host")
ODIN = os.environ.get("AQC_BUILD_SSH", Z840)
ZEUS_DIR = os.environ.get("AQC_MAC_DIR", "$HOME/aqc-softroce")
Z840_DIR = os.environ.get("AQC_LINUX_DIR", "$HOME/aqc-softroce")
ODIN_DIR = os.environ.get("AQC_BUILD_DIR", Z840_DIR)
ZEUS_PY = os.environ.get("AQC_MAC_PYTHON", "python3")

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
    print("==> Building ABI v2 libibv_roce_peer.so on odin (CPU-only) and staging to z840...", flush=True)
    run(["scp", *SSH_OPTS,
         str(ROOT / "rocev2/libibv_roce_peer.h"),
         str(ROOT / "rocev2/libibv_roce_peer.c"),
         f"{ODIN}:{ODIN_DIR}/"])
    r = run(["ssh", *SSH_OPTS, ODIN,
             f"cd {ODIN_DIR} && gcc -O3 -shared -fPIC -Wall -Wextra libibv_roce_peer.c -o libibv_roce_peer.so -libverbs && "
             f"scp -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null "
             f"libibv_roce_peer.so libibv_roce_peer.h {Z840}:{Z840_DIR}/"], check=False)
    if r.returncode != 0:
        print("ODIN BUILD FAILED:", r.stdout, r.stderr)
        return 1

    print("==> Building ABI v2 libaqc_roce.dylib on zeus...", flush=True)
    run(["scp", *SSH_OPTS,
         str(ROOT / "rocev2/roce_wire.h"),
         str(ROOT / "rocev2/libaqc_roce.h"),
         str(ROOT / "rocev2/libaqc_roce.c"),
         str(ROOT / "rocev2/aqc_roce_transport.py"),
         str(ROOT / "rocev2/stream_bench_worker.py"),
         f"{ZEUS}:{ZEUS_DIR}/rocev2/"])
    run(["scp", *SSH_OPTS,
         str(ROOT / "rocev2/aqc_roce_transport.py"),
         str(ROOT / "rocev2/stream_bench_worker.py"),
         f"{Z840}:{Z840_DIR}/"])
    r = run(["ssh", *SSH_OPTS, ZEUS,
             f"cd {ZEUS_DIR}/rocev2 && cc -O3 -mcpu=apple-m2 -shared -fPIC -Wall -Wextra "
             f"-I../kext -framework IOKit -framework CoreFoundation libaqc_roce.c -o libaqc_roce.dylib"],
            check=False)
    if r.returncode != 0:
        print("ZEUS BUILD FAILED:", r.stdout, r.stderr)
        return 1

    zeus_ll = run(["ssh", *SSH_OPTS, ZEUS,
                   "ifconfig en0 | awk '/inet6 fe80::/{sub(/%.*/, \"\", $2); print $2; exit}'"]).stdout.strip()
    run(["ssh", *SSH_OPTS, Z840, f"ping6 -c 2 -I ens5f1np1 {zeus_ll}"], check=False)

    out: dict[str, object] = {}
    for transport in ("roce", "tcp"):
        tcp_peer_bind = f"{Z840_LL_IP6}%ens5f1np1"
        tcp_zeus_dst = f"{Z840_LL_IP6}%en0"
        p_cmd = (
            f"ulimit -l unlimited 2>/dev/null; "
            f"python3 {Z840_DIR}/stream_bench_worker.py --role peer --transport {transport} "
            f"--lib {Z840_DIR}/libibv_roce_peer.so --ib-dev mlx5_2 --gid-idx -1 --mtu 1024 "
            f"--tcp-host {tcp_peer_bind} --tcp-port 19879"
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
                    r"PEER_READY abi=(\d+) gid_idx=(\d+) qpn=(0x[0-9a-f]+) psn=(0x[0-9a-f]+) rkey=(0x[0-9a-f]+) vaddr=(0x[0-9a-f]+) gid=([0-9a-f]{32})",
                    ready,
                )
                if not m:
                    raise RuntimeError(f"bad PEER_READY: {ready!r} err={proc.stderr.read() if proc.stderr else ''!r}")
                abi_v, auto_gid, rem_qpn, rem_psn, rkey, vaddr, peer_gid_hex = m.groups()
                peer_ip6 = socket.inet_ntop(socket.AF_INET6, bytes.fromhex(peer_gid_hex))
                print(f"==> z840 peer ready: ABI v{abi_v}, auto-discovered RoCEv2 LL gid_idx={auto_gid} ({peer_ip6})", flush=True)
                local_qpn, local_psn = 0x17702, 0x5000
                proc.stdin.write(f"PEER {local_qpn:x} {local_psn:x} {ip6_to_hex(zeus_ll)}\n")
                proc.stdin.flush()
                if proc.stdout.readline().strip() != "PEER_ARMED":
                    raise RuntimeError("PEER_ARMED missing")
                z_cmd = (
                    f"sudo -n {ZEUS_PY} {ZEUS_DIR}/rocev2/stream_bench_worker.py "
                    f"--role zeus --transport roce --lib {ZEUS_DIR}/rocev2/libaqc_roce.dylib "
                    f"--src-mac {ZEUS_MAC} --dst-mac {Z840_MAC} "
                    f"--local-ip6 {zeus_ll} --peer-ip6 {peer_ip6} "
                    f"--local-qpn 0x{local_qpn:x} --local-psn 0x{local_psn:x} "
                    f"--remote-qpn {rem_qpn} --remote-psn {rem_psn} --rkey {rkey} --vaddr {vaddr} --mtu 1024"
                )
            else:
                if ready != "PEER_TCP_READY":
                    raise RuntimeError(f"bad PEER_TCP_READY: {ready!r}")
                z_cmd = (
                    f"{ZEUS_PY} {ZEUS_DIR}/rocev2/stream_bench_worker.py "
                    f"--role zeus --transport tcp --tcp-host {tcp_zeus_dst} --tcp-port 19879"
                )
            zr = run(["ssh", *SSH_OPTS, ZEUS, z_cmd], check=False)
            if zr.returncode != 0:
                print(transport, "FAILED:", zr.stdout, zr.stderr)
                return 1
            for ln in zr.stdout.splitlines():
                if ln.startswith("STREAM_10G "):
                    print(ln, flush=True)
                    parsed = json.loads(ln[len("STREAM_10G "):])
                    if transport == "roce":
                        parsed["peer_auto_gid_idx"] = int(auto_gid)
                    out[transport] = parsed
            proc.wait(timeout=15)
        finally:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                proc.kill()

    p = ROOT / "logs/stream_10g_zeus_z840.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2))
    print(f"Saved receipt to {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
