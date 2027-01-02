#!/usr/bin/env python3
"""Worker for apples-to-apples 10G activation-tensor sync benchmark (RoCE Ring-1 vs TCP_NODELAY)."""
from __future__ import annotations

import argparse
import json
import socket
import struct
import sys
import time

from aqc_roce_transport import AqcRoceClient, IbvRocePeer

TAG_SYNC = 2
TAG_QUIT = 99


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        r = sock.recv_into(mv[got:])
        if r <= 0:
            raise EOFError("TCP closed")
        got += r
    return bytes(buf)


class TcpLink:
    def __init__(self, sock: socket.socket) -> None:
        self.sock = sock
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def send_msg(self, seq: int, tag: int, data: bytes) -> None:
        self.sock.sendall(struct.pack("<QII", seq, len(data), tag) + data)

    def recv_msg(self, expected_seq: int, max_len: int = 1048576, timeout_ms: int = 15000) -> tuple[int, bytes]:
        self.sock.settimeout(timeout_ms / 1000.0)
        seq, nbytes, tag = struct.unpack("<QII", recv_exact(self.sock, 16))
        if seq != expected_seq:
            raise RuntimeError(f"seq mismatch {seq} != {expected_seq}")
        return tag, recv_exact(self.sock, nbytes) if nbytes else b""

    def close(self) -> None:
        self.sock.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["zeus", "peer"], required=True)
    ap.add_argument("--transport", choices=["roce", "tcp"], required=True)
    ap.add_argument("--lib", default="")
    ap.add_argument("--ib-dev", default="mlx5_2")
    ap.add_argument("--gid-idx", type=int, default=3)
    ap.add_argument("--src-mac", default="")
    ap.add_argument("--dst-mac", default="")
    ap.add_argument("--local-ip6", default="")
    ap.add_argument("--peer-ip6", default="")
    ap.add_argument("--local-qpn", default="0x17701")
    ap.add_argument("--local-psn", default="0x5000")
    ap.add_argument("--remote-qpn", default="0")
    ap.add_argument("--remote-psn", default="0")
    ap.add_argument("--rkey", default="0")
    ap.add_argument("--vaddr", default="0")
    ap.add_argument("--tcp-host", default="192.0.2.20")
    ap.add_argument("--tcp-port", type=int, default=19877)
    args = ap.parse_args()

    sizes = [64, 5120, 16384]
    iters = 500
    warmup = 50

    if args.role == "peer":
        if args.transport == "roce":
            peer = IbvRocePeer(args.lib, args.ib_dev, args.gid_idx, 1024)
            info = peer.info
            print(
                f"PEER_READY qpn=0x{info['qpn']:x} psn=0x{info['psn']:x} "
                f"rkey=0x{info['rkey']:x} vaddr=0x{info['vaddr']:x} gid={info['gid']}",
                flush=True,
            )
            parts = sys.stdin.readline().strip().split()
            peer.connect(int(parts[1], 16), int(parts[2], 16), parts[3])
            print("PEER_ARMED", flush=True)
            link = peer
        else:
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("0.0.0.0", args.tcp_port))
            srv.listen(1)
            print("PEER_TCP_READY", flush=True)
            conn, _ = srv.accept()
            srv.close()
            link = TcpLink(conn)
        try:
            seq = 1
            while True:
                tag, pay = link.recv_msg(seq)
                if tag == TAG_QUIT:
                    break
                link.send_msg(seq, TAG_SYNC, pay)
                seq += 1
        finally:
            link.close()
        return 0

    if args.transport == "roce":
        link = AqcRoceClient(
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
        )
    else:
        link = TcpLink(socket.create_connection((args.tcp_host, args.tcp_port), timeout=15))

    try:
        seq = 1
        summary = {"transport": args.transport, "sizes": {}}
        for sz in sizes:
            buf = bytes((i * 31) & 0xFF for i in range(sz))
            lat_us: list[float] = []
            for k in range(warmup + iters):
                t0 = time.perf_counter()
                link.send_msg(seq, TAG_SYNC, buf)
                _t, r = link.recv_msg(seq)
                dt = (time.perf_counter() - t0) * 1e6
                if len(r) != sz:
                    raise RuntimeError(f"size mismatch {len(r)} != {sz}")
                if k >= warmup:
                    lat_us.append(dt)
                seq += 1
            lat_us.sort()
            p50 = lat_us[len(lat_us) // 2]
            summary["sizes"][str(sz)] = {
                "min_us": round(lat_us[0], 2),
                "p50_us": round(p50, 2),
                "p95_us": round(lat_us[int(len(lat_us) * 0.95)], 2),
                "p99_us": round(lat_us[int(len(lat_us) * 0.99)], 2),
                "tp_64syncs_ms": round(p50 * 64.0 / 1000.0, 3),
            }
        link.send_msg(seq, TAG_QUIT, b"")
        print("TP_SYNC_10G " + json.dumps(summary), flush=True)
    finally:
        link.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
