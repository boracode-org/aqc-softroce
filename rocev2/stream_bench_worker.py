#!/usr/bin/env python3
"""Worker for 10GbE RLXSNAP2-shaped bulk streaming benchmark (64 KiB .. 64 MiB):
Linux (libibv_roce_peer.so v2) -> macOS Zeus (libaqc_roce.dylib v2) vs 10G TCP_NODELAY.
Verifies ABI v2, auto-GID discovery, non-blocking AQC_ERR_AGAIN (-11), direct-to-caller
buffer zero-copy receive, exact SHA-256 parity, and two-stage RLXSNAP2 (taps_preseed + main + RLXACK).
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import socket
import statistics
import struct
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aqc_roce_transport import (  # noqa: E402
    AQC_ERR_AGAIN,
    AQC_ROCE_ABI_VERSION,
    AqcRoceClient,
    IbvRocePeer,
)

# RLXSNAP2-representative sizes: 64 KiB, 1.5 MiB (taps_preseed), 22 MiB (short_500), 32 MiB (w3_1373), 64 MiB (4K-8K)
SIZES = [
    ("64KiB", 64 * 1024),
    ("1.5MiB_taps", 1536 * 1024),
    ("22MiB_short500", 22 * 1024 * 1024),
    ("32MiB_w3_1373", 32 * 1024 * 1024),
    ("64MiB_4k8k", 64 * 1024 * 1024),
]
WARMUP = 1
TRIALS = 3
MAX_BYTES = 64 * 1024 * 1024


def make_pattern(nbytes: int, seed: int) -> bytearray:
    """Fast deterministic non-trivial buffer (identical on both ends for SHA-256 check)."""
    block = hashlib.sha256(f"aqc-stream-{seed}".encode()).digest() * 128  # 4096 B
    buf = bytearray((block * ((nbytes + 4095) // 4096))[:nbytes])
    if nbytes >= 8:
        struct.pack_into("<Q", buf, 0, seed)
        struct.pack_into("<Q", buf, nbytes - 8, seed ^ 0xCAFEBABE12345678)
    return buf


def tcp_send_all(sock: socket.socket, mv: memoryview) -> None:
    sock.sendall(mv)


def tcp_recv_into(sock: socket.socket, dst: memoryview) -> None:
    got = 0
    n = len(dst)
    while got < n:
        r = sock.recv_into(dst[got:])
        if r <= 0:
            raise ConnectionError("TCP EOF")
        got += r


def run_peer(args: argparse.Namespace) -> int:
    # Pre-build deterministic 64 MiB source buffer once so transfer loops measure pure wire speed
    src = make_pattern(MAX_BYTES, seed=42)
    src_mv = memoryview(src)

    if args.transport == "roce":
        peer = IbvRocePeer(args.lib, args.ib_dev, gid_idx=args.gid_idx, mtu=args.mtu)
        try:
            info = peer.info
            print(
                f"PEER_READY abi={info['abi_version']} gid_idx={info['gid_idx']} "
                f"qpn=0x{info['qpn']:x} psn=0x{info['psn']:x} rkey=0x{info['rkey']:x} "
                f"vaddr=0x{info['vaddr']:x} gid={info['gid']}",
                flush=True,
            )
            line = sys.stdin.readline().strip()
            parts = line.split()
            if len(parts) != 4 or parts[0] != "PEER":
                raise RuntimeError(f"bad handshake: {line!r}")
            peer.connect(int(parts[1], 16), int(parts[2], 16), parts[3])
            print("PEER_ARMED", flush=True)

            seq = 1
            while True:
                tag, req = peer.recv_msg(seq, max_len=64, timeout_ms=60000)
                if tag == 999:  # DONE
                    break
                if tag == 100:  # single stream request: <Q nbytes> <I stream_tag>
                    nbytes, stag = struct.unpack("<QI", req[:12])
                    peer.send_stream(seq, stag, src, total_len=nbytes)
                elif tag == 200:  # two-stage RLXSNAP2: <Q taps_len> <Q main_len>
                    taps_len, main_len = struct.unpack("<QQ", req[:16])
                    peer.send_stream(seq, 1, src, total_len=taps_len)
                    peer.send_stream(seq + 1, 2, src, total_len=main_len)
                    # Wait for tiny RLXACK from Zeus (seq+2), then confirm turn so next Zeus->Linux req won't overwrite inbox
                    ack_tag, _ = peer.recv_msg(seq + 2, max_len=64, timeout_ms=30000)
                    assert ack_tag == 201
                    peer.send_msg(seq + 2, 202, b"OK")
                    seq += 2
                seq += 1
        finally:
            peer.close()
        return 0

    # TCP peer — bind explicitly to IPv6 link-local on 10GbE NIC (forces exact 10GbE NIC in both directions)
    if "%" in args.tcp_host:
        addr, ifname = args.tcp_host.split("%", 1)
        scope = socket.if_nametoindex(ifname)
        srv = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((addr, args.tcp_port, 0, scope))
    else:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((args.tcp_host, args.tcp_port))
    srv.listen(1)
    print("PEER_TCP_READY", flush=True)
    conn, _ = srv.accept()
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    conn.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4 * 1024 * 1024)
    try:
        hdr_buf = bytearray(24)
        hdr_mv = memoryview(hdr_buf)
        while True:
            tcp_recv_into(conn, hdr_mv[:20])
            cmd, a, b = struct.unpack("<IQQ", hdr_mv[:20])
            if cmd == 999:
                break
            if cmd == 100:
                tcp_send_all(conn, src_mv[:a])
            elif cmd == 200:
                tcp_send_all(conn, src_mv[:a])
                tcp_send_all(conn, src_mv[:b])
                tcp_recv_into(conn, hdr_mv[:24])  # RLXACK
    finally:
        conn.close()
        srv.close()
    return 0


def run_zeus(args: argparse.Namespace) -> int:
    # Pre-allocate single reusable 64 MiB caller-owned RX buffer (simulating MTLBuffer.contents())
    dst = ctypes.create_string_buffer(MAX_BYTES)
    dst_mv = memoryview(dst)
    # Precompute expected SHA-256 hashes
    ref = make_pattern(MAX_BYTES, seed=42)
    ref_mv = memoryview(ref)
    expected_sha = {name: hashlib.sha256(ref_mv[:sz]).hexdigest()[:16] for name, sz in SIZES}

    results: dict[str, object] = {"transport": args.transport, "sizes": {}}

    if args.transport == "roce":
        cli = AqcRoceClient(
            args.lib,
            sidecar_q=1,
            src_mac=args.src_mac,
            dst_mac=args.dst_mac,
            local_ip6=args.local_ip6,
            peer_ip6=args.peer_ip6,
            local_qpn=int(args.local_qpn, 0),
            local_psn=int(args.local_psn, 0),
            remote_qpn=int(args.remote_qpn, 0),
            remote_psn=int(args.remote_psn, 0),
            remote_rkey=int(args.rkey, 0),
            remote_vaddr=int(args.vaddr, 0),
            keep_l0_ns=9000,
            mtu=args.mtu,
        )
        try:
            assert cli.abi_version == AQC_ROCE_ABI_VERSION, f"abi={cli.abi_version}"
            # Verify non-blocking poll returns AQC_ERR_AGAIN (-11) when ring is empty
            rc_nb, _ = cli.poll_recv_stream_into(99999, dst, 64, timeout_ms=0)
            assert rc_nb == AQC_ERR_AGAIN, f"expected AQC_ERR_AGAIN (-11), got {rc_nb}"
            results["abi_version"] = cli.abi_version
            results["nonblocking_again_ok"] = True

            seq = 1
            for name, sz in SIZES:
                times_ms: list[float] = []
                for it in range(WARMUP + TRIALS):
                    t0 = time.perf_counter_ns()
                    cli.send_msg(seq, 100, struct.pack("<QI", sz, 2))
                    got, rtag = cli.poll_recv_stream_into(seq, dst, sz, timeout_ms=20000)
                    t1 = time.perf_counter_ns()
                    if got != sz or rtag != 2:
                        raise RuntimeError(f"stream {name} mismatch got={got} exp={sz} tag={rtag}")
                    if it == WARMUP + TRIALS - 1:
                        got_sha = hashlib.sha256(dst_mv[:sz]).hexdigest()[:16]
                        if got_sha != expected_sha[name]:
                            raise RuntimeError(f"SHA mismatch on {name}: {got_sha} != {expected_sha[name]}")
                    if it >= WARMUP:
                        times_ms.append((t1 - t0) / 1e6)
                    seq += 1
                med = statistics.median(times_ms)
                gbps = (sz * 8.0) / (med * 1e6)
                results["sizes"][name] = {
                    "bytes": sz,
                    "trials_ms": [round(x, 3) for x in times_ms],
                    "median_ms": round(med, 3),
                    "payload_gbps": round(gbps, 3),
                    "sha16": expected_sha[name],
                }

            # Two-stage RLXSNAP2 simulation: 1.5 MiB taps_preseed (tag=1) + 32 MiB main KV (tag=2) + 24 B RLXACK
            taps_sz = 1536 * 1024
            main_sz = 32 * 1024 * 1024
            rlx_taps_ms, rlx_main_ms, rlx_tot_ms = [], [], []
            for it in range(WARMUP + TRIALS):
                t0 = time.perf_counter_ns()
                cli.send_msg(seq, 200, struct.pack("<QQ", taps_sz, main_sz))
                g1, t1_tag = cli.poll_recv_stream_into(seq, dst, taps_sz, timeout_ms=20000)
                t_taps = time.perf_counter_ns()
                g2, t2_tag = cli.poll_recv_stream_into(seq + 1, dst, main_sz, timeout_ms=20000)
                cli.send_msg(seq + 2, 201, b"RLXACK" + b"\x00" * 18)
                t_end = time.perf_counter_ns()
                ok_tag, _ = cli.recv_msg(seq + 2, max_len=64, timeout_ms=10000)
                if not (g1 == taps_sz and t1_tag == 1 and g2 == main_sz and t2_tag == 2 and ok_tag == 202):
                    raise RuntimeError(
                        f"rlxsnap2 mismatch it={it}: g1={g1}/{taps_sz} t1={t1_tag} g2={g2}/{main_sz} t2={t2_tag} ok={ok_tag}"
                    )
                if it >= WARMUP:
                    rlx_taps_ms.append((t_taps - t0) / 1e6)
                    rlx_main_ms.append((t_end - t_taps) / 1e6)
                    rlx_tot_ms.append((t_end - t0) / 1e6)
                seq += 3
            results["rlxsnap2_2stage"] = {
                "taps_bytes": taps_sz,
                "main_bytes": main_sz,
                "taps_median_ms": round(statistics.median(rlx_taps_ms), 3),
                "main_median_ms": round(statistics.median(rlx_main_ms), 3),
                "total_median_ms": round(statistics.median(rlx_tot_ms), 3),
                "total_payload_gbps": round(((taps_sz + main_sz) * 8.0) / (statistics.median(rlx_tot_ms) * 1e6), 3),
            }

            cli.send_msg(seq, 999, b"")
        finally:
            cli.close()
        print("STREAM_10G " + json.dumps(results), flush=True)
        return 0

    # TCP client on Zeus — connect over IPv6 link-local %en0 (forces exact 10GbE NIC in both directions)
    if "%" in args.tcp_host:
        addr, ifname = args.tcp_host.split("%", 1)
        scope = socket.if_nametoindex(ifname)
        sock = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        sock.settimeout(10.0)
        sock.connect((addr, args.tcp_port, 0, scope))
    else:
        src_addr = (args.tcp_src, 0) if args.tcp_src else None
        sock = socket.create_connection((args.tcp_host, args.tcp_port), timeout=10.0, source_address=src_addr)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
    try:
        for name, sz in SIZES:
            times_ms = []
            for it in range(WARMUP + TRIALS):
                t0 = time.perf_counter_ns()
                sock.sendall(struct.pack("<IQQ", 100, sz, 0))
                tcp_recv_into(sock, dst_mv[:sz])
                t1 = time.perf_counter_ns()
                if it == WARMUP + TRIALS - 1:
                    got_sha = hashlib.sha256(dst_mv[:sz]).hexdigest()[:16]
                    if got_sha != expected_sha[name]:
                        raise RuntimeError(f"TCP SHA mismatch on {name}")
                if it >= WARMUP:
                    times_ms.append((t1 - t0) / 1e6)
            med = statistics.median(times_ms)
            gbps = (sz * 8.0) / (med * 1e6)
            results["sizes"][name] = {
                "bytes": sz,
                "trials_ms": [round(x, 3) for x in times_ms],
                "median_ms": round(med, 3),
                "payload_gbps": round(gbps, 3),
                "sha16": expected_sha[name],
            }

        taps_sz = 1536 * 1024
        main_sz = 32 * 1024 * 1024
        rlx_taps_ms, rlx_main_ms, rlx_tot_ms = [], [], []
        for it in range(WARMUP + TRIALS):
            t0 = time.perf_counter_ns()
            sock.sendall(struct.pack("<IQQ", 200, taps_sz, main_sz))
            tcp_recv_into(sock, dst_mv[:taps_sz])
            t_taps = time.perf_counter_ns()
            tcp_recv_into(sock, dst_mv[:main_sz])
            sock.sendall(b"RLXACK" + b"\x00" * 18)
            t_end = time.perf_counter_ns()
            if it >= WARMUP:
                rlx_taps_ms.append((t_taps - t0) / 1e6)
                rlx_main_ms.append((t_end - t_taps) / 1e6)
                rlx_tot_ms.append((t_end - t0) / 1e6)
        results["rlxsnap2_2stage"] = {
            "taps_bytes": taps_sz,
            "main_bytes": main_sz,
            "taps_median_ms": round(statistics.median(rlx_taps_ms), 3),
            "main_median_ms": round(statistics.median(rlx_main_ms), 3),
            "total_median_ms": round(statistics.median(rlx_tot_ms), 3),
            "total_payload_gbps": round(((taps_sz + main_sz) * 8.0) / (statistics.median(rlx_tot_ms) * 1e6), 3),
        }
        sock.sendall(struct.pack("<IQQ", 999, 0, 0))
    finally:
        sock.close()
    print("STREAM_10G " + json.dumps(results), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["peer", "zeus"], required=True)
    ap.add_argument("--transport", choices=["roce", "tcp"], required=True)
    ap.add_argument("--lib", default="")
    ap.add_argument("--ib-dev", default="mlx5_2")
    ap.add_argument("--gid-idx", type=int, default=-1)
    ap.add_argument("--mtu", type=int, default=1024)
    ap.add_argument("--tcp-host", default="192.0.2.20")
    ap.add_argument("--tcp-src", default="192.0.2.10")
    ap.add_argument("--tcp-port", type=int, default=19879)
    ap.add_argument("--src-mac", default="")
    ap.add_argument("--dst-mac", default="")
    ap.add_argument("--local-ip6", default="")
    ap.add_argument("--peer-ip6", default="")
    ap.add_argument("--local-qpn", default="0x17702")
    ap.add_argument("--local-psn", default="0x5000")
    ap.add_argument("--remote-qpn", default="0x0")
    ap.add_argument("--remote-psn", default="0x0")
    ap.add_argument("--rkey", default="0x0")
    ap.add_argument("--vaddr", default="0x0")
    args = ap.parse_args()
    return run_peer(args) if args.role == "peer" else run_zeus(args)


if __name__ == "__main__":
    raise SystemExit(main())
