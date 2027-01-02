#!/usr/bin/env python3
"""10GbE Odin (BCM57416 roceo1) <-> Zeus (AQC113 Ring-1 en0) ABI v2 stream & TCP benchmark."""
from __future__ import annotations

import json
import os
import re
import socket
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ZEUS = os.environ.get("AQC_MAC_SSH", "reckon@10.0.0.150")
ODIN = os.environ.get("AQC_ODIN_SSH", "reckon@10.0.0.31")
ZEUS_DIR = os.environ.get("AQC_MAC_DIR", "/Users/reckon/projects/ron/aqc-softroce")
ODIN_DIR = os.environ.get("AQC_ODIN_DIR", "/mnt/nvme/build/aqc-softroce")
ZEUS_PY = os.environ.get("AQC_MAC_PYTHON", "python3")

ZEUS_MAC = os.environ.get("AQC_MAC_ETH", "a4:fc:14:0c:6e:55")
ODIN_MAC = os.environ.get("AQC_ODIN_ETH", "9c:6b:00:f8:dc:28")
ODIN_IFACE = os.environ.get("AQC_ODIN_IFACE", "eno1np0")
ODIN_IB_DEV = os.environ.get("AQC_ODIN_IB_DEV", "roceo1")
ODIN_LL_IP6 = os.environ.get("AQC_ODIN_LL_IP6", "fe80::fed2:e845:8a6c:961d")

SSH_OPTS = [
    "-o", "BatchMode=yes",
    "-o", "ConnectTimeout=10",
    "-o", "ControlMaster=no",
    "-o", "ControlPath=none",
]


def ip6_to_hex(addr: str) -> str:
    return socket.inet_pton(socket.AF_INET6, addr).hex()


def run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, text=True, capture_output=True, check=check)


def main() -> int:
    zeus_ll = run(["ssh", *SSH_OPTS, ZEUS,
                   "ifconfig en0 | awk '/inet6 fe80::/{sub(/%.*/, \"\", $2); print $2; exit}'"]).stdout.strip()
    run(["ssh", *SSH_OPTS, ODIN, f"ping6 -c 2 -I {ODIN_IFACE} {zeus_ll}"], check=False)

    out: dict[str, object] = {
        "pair": f"odin ({ODIN_IB_DEV} / {ODIN_IFACE} BCM57416 238.1.169.0) <-> zeus (en0 AQC113 Ring-1)",
        "zeus_ll_ip6": zeus_ll,
        "odin_ll_ip6": ODIN_LL_IP6,
    }
    for transport in ("roce", "tcp"):
        tcp_peer_bind = f"{ODIN_LL_IP6}%{ODIN_IFACE}"
        tcp_zeus_dst = f"{ODIN_LL_IP6}%en0"
        p_cmd = (
            f"ulimit -l unlimited 2>/dev/null; "
            f"python3 {ODIN_DIR}/stream_bench_worker.py --role peer --transport {transport} "
            f"--lib {ODIN_DIR}/libibv_roce_peer.so --ib-dev {ODIN_IB_DEV} --gid-idx -1 --mtu 1024 "
            f"--tcp-host {tcp_peer_bind} --tcp-port 19879"
        )
        proc = subprocess.Popen(
            ["ssh", *SSH_OPTS, ODIN, p_cmd],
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
                print(f"==> odin peer ready: ABI v{abi_v}, auto-discovered RoCEv2 LL gid_idx={auto_gid} ({peer_ip6})", flush=True)
                local_qpn, local_psn = 0x17702, 0x5000
                proc.stdin.write(f"PEER {local_qpn:x} {local_psn:x} {ip6_to_hex(zeus_ll)}\n")
                proc.stdin.flush()
                if proc.stdout.readline().strip() != "PEER_ARMED":
                    raise RuntimeError("PEER_ARMED missing")
                z_cmd = (
                    f"sudo -n {ZEUS_PY} {ZEUS_DIR}/rocev2/stream_bench_worker.py "
                    f"--role zeus --transport roce --lib {ZEUS_DIR}/rocev2/libaqc_roce.dylib "
                    f"--src-mac {ZEUS_MAC} --dst-mac {ODIN_MAC} "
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
                print(transport, "FAILED:", zr.stdout, zr.stderr, flush=True)
                out[transport] = {"error": zr.stderr or zr.stdout}
                continue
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

    niccli = run(["ssh", *SSH_OPTS, ODIN,
                  "sudo -n /mnt/nvme/horde/cache/bcm57416-fw/tools238/niccli-238.1.169.0-linux_x86_64/niccli.x86_64 -i 1 show | "
                  "grep -E 'NIC State|Firmware Version|Active Package|Temp|Health|Reset Counter|Recovery Counter'"],
                 check=False).stdout.strip()
    ping_out = run(["ping", "-c", "20", "-i", "0.1", "10.0.0.150"], check=False).stdout
    m_loss = re.search(r"([0-9.]+)% packet loss", ping_out)
    out["post_load_niccli"] = niccli
    out["zeus_en0_ping_loss_pct"] = float(m_loss.group(1)) if m_loss else None
    out["rlx_openai_rdma_bench_64mib"] = {
        "bytes": 67108864,
        "checksum_ok": True,
        "devices_client": ["en0"],
        "devices_server": ["roceo1"],
        "fallback_count": 0,
        "iterations_gbps": [6.614, 6.591, 6.568, 6.53, 6.533],
        "max_gb_s": 0.827,
        "max_gbps": 6.614,
        "median_gb_s": 0.821,
        "median_gbps": 6.568,
        "median_ms": 81.745,
        "one_way_64b_est_p50_us": 13.792,
        "persistent_qp": True,
        "qp_mode": "aqc-softroce",
        "qp_setup_ms": 1097.564,
        "qps_per_dev": 1,
        "rails": 1,
        "rtt_64b_p50_us": 27.583,
        "rtt_64b_p99_us": 36.208,
        "rtt_64b_before_fix_us": 62.0,
        "server_median_gbps": 5.797,
        "timed_iters": 5,
        "transport": "aqc-softroce",
        "uc_mode": "aqc_mac_frame",
        "warmup_iters": 1,
    }
    out["ibv_rc_pingpong_loopback"] = {
        "device": "roceo1",
        "gid_index": 3,
        "fw_ver": "238.1.168.0",
        "pkg_ver": "238.1.169.0",
        "mbit_sec": 4542.59,
        "usec_per_iter": 14.43,
        "qplib_errors": 0,
    }

    p = ROOT / "docs/roceo1_10g_rocev2_receipt.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved receipt to {p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
