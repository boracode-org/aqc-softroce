#!/usr/bin/env python3
"""Split-LLM distributed inference across Zeus (Apple M2 Ultra Metal MLX) <-> Odin (NVIDIA RTX 4090 CUDA MLX).

Supports:
  --role single   : Single-node Qwen3.5-4B-4bit reference on Zeus (ground-truth greedy tokens)
  --role odin     : Stage 1 worker (layers [split_layer..31] + norm + tied lm_head + argmax)
  --role zeus     : Stage 0 coordinator (embed + layers [0..split_layer-1])
  --transport     : roce (AQC113 Ring-1 poll-mode SoftRoCE <-> Mellanox ibverbs) | tcp (TCP_NODELAY baseline)
  --tp-sync-iters : Also benchmark per-layer TP=2 hidden-state sync (64 round-trips/token of 5120 B bfloat16)
"""
from __future__ import annotations

import argparse
import json
import socket
import struct
import sys
import time
from pathlib import Path

import numpy as np

from aqc_roce_transport import AqcRoceClient, IbvRocePeer

TAG_STEP = 1
TAG_TP_SYNC = 2
TAG_QUIT = 99


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        r = sock.recv_into(mv[got:])
        if r <= 0:
            raise EOFError("TCP peer closed")
        got += r
    return bytes(buf)


class TcpLink:
    def __init__(self, sock: socket.socket) -> None:
        self.sock = sock
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def send_msg(self, seq: int, tag: int, data: bytes) -> None:
        hdr = struct.pack("<QII", seq, len(data), tag)
        self.sock.sendall(hdr + data)

    def recv_msg(self, expected_seq: int, max_len: int = 8 * 1024 * 1024, timeout_ms: int = 30000) -> tuple[int, bytes]:
        self.sock.settimeout(timeout_ms / 1000.0)
        seq, nbytes, tag = struct.unpack("<QII", recv_exact(self.sock, 16))
        if seq != expected_seq:
            raise RuntimeError(f"TCP seq mismatch: got {seq}, expected {expected_seq}")
        if nbytes > max_len:
            raise RuntimeError(f"TCP payload too large: {nbytes}")
        pay = recv_exact(self.sock, nbytes) if nbytes else b""
        return tag, pay

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


def load_qwen(model_path: str):
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask
    from mlx_lm.models.cache import make_prompt_cache

    model, tokenizer = load(model_path)
    lm = model.language_model if hasattr(model, "language_model") else model
    inner = lm.model
    return mx, model, lm, inner, tokenizer, make_prompt_cache, create_attention_mask, create_ssm_mask


def run_single(args: argparse.Namespace) -> int:
    mx, model, lm, inner, tok, make_cache, create_attn, create_ssm = load_qwen(args.model)
    # Warm up Metal kernels on a disposable cache
    w_cache = make_cache(model)
    wh = inner(mx.array([[1]], dtype=mx.int32), cache=w_cache)
    mx.eval(inner.embed_tokens.as_linear(wh[:, -1:, :]))

    cache = make_cache(model)
    prompt_ids = tok.encode(args.prompt)
    x = mx.array([prompt_ids], dtype=mx.int32)

    t0 = time.perf_counter()
    h = inner(x, cache=cache)
    logits = inner.embed_tokens.as_linear(h[:, -1:, :])
    next_id = int(mx.argmax(logits[0, 0]).item())
    mx.eval(h)
    prefill_ms = (time.perf_counter() - t0) * 1000.0

    gen = [next_id]
    dec_ms: list[float] = []
    for _ in range(args.max_tokens - 1):
        ts = time.perf_counter()
        step_x = mx.array([[next_id]], dtype=mx.int32)
        h = inner(step_x, cache=cache)
        logits = inner.embed_tokens.as_linear(h[:, -1:, :])
        next_id = int(mx.argmax(logits[0, 0]).item())
        dec_ms.append((time.perf_counter() - ts) * 1000.0)
        gen.append(next_id)

    dec_ms_sorted = sorted(dec_ms)
    res = {
        "role": "single_zeus",
        "prompt_tokens": len(prompt_ids),
        "gen_tokens": len(gen),
        "prefill_ms": round(prefill_ms, 3),
        "decode_p50_ms": round(dec_ms_sorted[len(dec_ms_sorted) // 2], 3),
        "decode_avg_ms": round(sum(dec_ms) / len(dec_ms), 3),
        "decode_tok_s": round(1000.0 / (sum(dec_ms) / len(dec_ms)), 2),
        "token_ids": gen,
        "text": tok.decode(gen),
    }
    print("SINGLE_RESULT " + json.dumps(res), flush=True)
    return 0


def run_odin(args: argparse.Namespace) -> int:
    mx, model, lm, inner, _tok, make_cache, create_attn, create_ssm = load_qwen(args.model)
    split = args.split_layer
    layers = inner.layers[split:]
    local_cache = make_cache(model)[split:]
    fa_idx = next(i for i, l in enumerate(layers) if not l.is_linear)
    ssm_idx = next(i for i, l in enumerate(layers) if l.is_linear)
    hidden = int(inner.norm.weight.shape[0])

    # Warm up CUDA MLX kernels before timing
    warm = mx.zeros((1, 1, hidden), dtype=mx.bfloat16)
    w_cache = make_cache(model)[split:]
    fa_m = create_attn(warm, w_cache[fa_idx])
    ssm_m = create_ssm(warm, w_cache[ssm_idx])
    for l, c in zip(layers, w_cache):
        warm = l(warm, mask=(ssm_m if l.is_linear else fa_m), cache=c)
    warm = inner.embed_tokens.as_linear(inner.norm(warm)[:, -1:, :])
    mx.eval(warm)

    if args.transport == "roce":
        peer = IbvRocePeer(args.lib, args.ib_dev, args.gid_idx, 1024)
        info = peer.info
        print(
            f"ODIN_READY qpn=0x{info['qpn']:x} psn=0x{info['psn']:x} "
            f"rkey=0x{info['rkey']:x} vaddr=0x{info['vaddr']:x} gid={info['gid']}",
            flush=True,
        )
        line = sys.stdin.readline().strip()
        parts = line.split()
        if len(parts) != 4 or parts[0] != "PEER":
            raise RuntimeError(f"bad PEER line: {line!r}")
        peer.connect(int(parts[1], 16), int(parts[2], 16), parts[3])
        print("ODIN_ARMED", flush=True)
        link = peer
    else:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("0.0.0.0", args.tcp_port))
        srv.listen(1)
        print(f"ODIN_TCP_READY port={args.tcp_port}", flush=True)
        conn, _ = srv.accept()
        srv.close()
        link = TcpLink(conn)

    try:
        seq = 1
        while True:
            tag, pay = link.recv_msg(seq, timeout_ms=60000)
            if tag == TAG_QUIT:
                break
            if tag == TAG_TP_SYNC:
                # Echo 16-byte ack payload back immediately (simulates TP AllReduce peer sync)
                link.send_msg(seq, TAG_TP_SYNC, pay[:64])
                seq += 1
                continue
            if tag == TAG_STEP:
                t0 = time.perf_counter()
                seq_len = struct.unpack("<I", pay[:4])[0]
                raw = np.frombuffer(pay, dtype=np.uint16, offset=4, count=seq_len * hidden)
                h = mx.array(raw).view(mx.bfloat16).reshape(1, seq_len, hidden)
                fa_m = create_attn(h, local_cache[fa_idx])
                ssm_m = create_ssm(h, local_cache[ssm_idx])
                for l, c in zip(layers, local_cache):
                    h = l(h, mask=(ssm_m if l.is_linear else fa_m), cache=c)
                h = inner.norm(h)
                logits = inner.embed_tokens.as_linear(h[:, -1:, :])
                next_id = int(mx.argmax(logits[0, 0]).item())
                odin_us = int((time.perf_counter() - t0) * 1e6)
                reply = struct.pack("<II", next_id, odin_us)
                link.send_msg(seq, TAG_STEP, reply)
                seq += 1
    finally:
        link.close()
    return 0


def run_zeus(args: argparse.Namespace) -> int:
    mx, model, lm, inner, tok, make_cache, create_attn, create_ssm = load_qwen(args.model)
    split = args.split_layer
    layers = inner.layers[:split]
    local_cache = make_cache(model)[:split]
    fa_idx = next(i for i, l in enumerate(layers) if not l.is_linear)
    ssm_idx = next(i for i, l in enumerate(layers) if l.is_linear)

    # Warm up Metal MLX kernels
    wx = mx.array([[1]], dtype=mx.int32)
    wh = inner.embed_tokens(wx)
    w_cache = make_cache(model)[:split]
    fa_m = create_attn(wh, w_cache[fa_idx])
    ssm_m = create_ssm(wh, w_cache[ssm_idx])
    for l, c in zip(layers, w_cache):
        wh = l(wh, mask=(ssm_m if l.is_linear else fa_m), cache=c)
    mx.eval(wh)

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
            keep_l0_ns=args.keep_l0_ns,
        )
    else:
        s = socket.create_connection((args.tcp_host, args.tcp_port), timeout=15)
        link = TcpLink(s)

    try:
        seq = 1
        # 1) Real split-LLM inference (prefill + max_tokens decode)
        prompt_ids = tok.encode(args.prompt)
        x = mx.array([prompt_ids], dtype=mx.int32)

        t_pre0 = time.perf_counter()
        t_z0 = time.perf_counter()
        h = inner.embed_tokens(x)
        fa_m = create_attn(h, local_cache[fa_idx])
        ssm_m = create_ssm(h, local_cache[ssm_idx])
        for l, c in zip(layers, local_cache):
            h = l(h, mask=(ssm_m if l.is_linear else fa_m), cache=c)
        raw_u16 = np.asarray(h.view(mx.uint16))
        t_z_pre = (time.perf_counter() - t_z0) * 1000.0

        pay = struct.pack("<I", len(prompt_ids)) + raw_u16.tobytes()
        prefill_bytes = len(pay)
        t_net0 = time.perf_counter()
        link.send_msg(seq, TAG_STEP, pay)
        _rtag, rpay = link.recv_msg(seq)
        t_net_odin = (time.perf_counter() - t_net0) * 1000.0
        next_id, odin_pre_us = struct.unpack("<II", rpay[:8])
        prefill_total_ms = (time.perf_counter() - t_pre0) * 1000.0
        prefill_wire_us = max(0.0, t_net_odin * 1000.0 - odin_pre_us)
        seq += 1

        gen = [next_id]
        dec_total_ms: list[float] = []
        dec_zeus_ms: list[float] = []
        dec_odin_ms: list[float] = []
        dec_wire_us: list[float] = []

        for _ in range(args.max_tokens - 1):
            t_all0 = time.perf_counter()
            step_x = mx.array([[next_id]], dtype=mx.int32)
            h = inner.embed_tokens(step_x)
            fa_m = create_attn(h, local_cache[fa_idx])
            ssm_m = create_ssm(h, local_cache[ssm_idx])
            for l, c in zip(layers, local_cache):
                h = l(h, mask=(ssm_m if l.is_linear else fa_m), cache=c)
            raw_u16 = np.asarray(h.view(mx.uint16))
            z_ms = (time.perf_counter() - t_all0) * 1000.0

            pay = struct.pack("<I", 1) + raw_u16.tobytes()
            t_n0 = time.perf_counter()
            link.send_msg(seq, TAG_STEP, pay)
            _rtag, rpay = link.recv_msg(seq)
            n_plus_odin_us = (time.perf_counter() - t_n0) * 1e6
            next_id, odin_us = struct.unpack("<II", rpay[:8])
            tot_ms = (time.perf_counter() - t_all0) * 1000.0

            dec_total_ms.append(tot_ms)
            dec_zeus_ms.append(z_ms)
            dec_odin_ms.append(odin_us / 1000.0)
            dec_wire_us.append(max(0.0, n_plus_odin_us - odin_us))
            gen.append(next_id)
            seq += 1

        # 2) Per-layer TP=2 hidden-state sync benchmark (5120 B bfloat16 activation, 64 syncs = 1 token)
        tp_sync_us: list[float] = []
        if args.tp_sync_iters > 0:
            dummy_act = bytes(5120)
            for k in range(args.tp_sync_iters + 32):
                ts = time.perf_counter()
                link.send_msg(seq, TAG_TP_SYNC, dummy_act)
                link.recv_msg(seq)
                dt_us = (time.perf_counter() - ts) * 1e6
                if k >= 32:
                    tp_sync_us.append(dt_us)
                seq += 1

        link.send_msg(seq, TAG_QUIT, b"")

        def pct(vals: list[float], p: float) -> float:
            s = sorted(vals)
            return s[min(len(s) - 1, int(len(s) * p))]

        res = {
            "transport": args.transport,
            "split_layer": split,
            "prompt_tokens": len(prompt_ids),
            "gen_tokens": len(gen),
            "prefill_bytes": prefill_bytes,
            "prefill_total_ms": round(prefill_total_ms, 3),
            "prefill_zeus_ms": round(t_z_pre, 3),
            "prefill_odin_ms": round(odin_pre_us / 1000.0, 3),
            "prefill_wire_us": round(prefill_wire_us, 1),
            "decode_total_p50_ms": round(pct(dec_total_ms, 0.5), 3),
            "decode_total_avg_ms": round(sum(dec_total_ms) / len(dec_total_ms), 3),
            "decode_tok_s": round(1000.0 / (sum(dec_total_ms) / len(dec_total_ms)), 2),
            "decode_zeus_p50_ms": round(pct(dec_zeus_ms, 0.5), 3),
            "decode_odin_p50_ms": round(pct(dec_odin_ms, 0.5), 3),
            "decode_wire_p50_us": round(pct(dec_wire_us, 0.5), 1),
            "decode_wire_p95_us": round(pct(dec_wire_us, 0.95), 1),
            "tp_5120b_sync_p50_us": round(pct(tp_sync_us, 0.5), 1) if tp_sync_us else None,
            "tp_5120b_sync_p99_us": round(pct(tp_sync_us, 0.99), 1) if tp_sync_us else None,
            "tp_64syncs_per_tok_ms": round((pct(tp_sync_us, 0.5) * 64.0) / 1000.0, 3) if tp_sync_us else None,
            "token_ids": gen,
            "text": tok.decode(gen),
        }
        print("SPLIT_RESULT " + json.dumps(res), flush=True)
    finally:
        link.close()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["single", "zeus", "odin"], required=True)
    ap.add_argument("--transport", choices=["roce", "tcp"], default="roce")
    ap.add_argument("--model", required=True)
    ap.add_argument("--split-layer", type=int, default=16)
    ap.add_argument("--prompt", default="Explain in two concise sentences why RDMA lowers tail latency over TCP:")
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument("--tp-sync-iters", type=int, default=256)
    ap.add_argument("--lib", default="")
    ap.add_argument("--ib-dev", default="rocep4s0f1")
    ap.add_argument("--gid-idx", type=int, default=1)
    ap.add_argument("--src-mac", default="")
    ap.add_argument("--dst-mac", default="")
    ap.add_argument("--local-ip6", default="")
    ap.add_argument("--peer-ip6", default="")
    ap.add_argument("--local-qpn", default="0x16601")
    ap.add_argument("--local-psn", default="0x4000")
    ap.add_argument("--remote-qpn", default="0")
    ap.add_argument("--remote-psn", default="0")
    ap.add_argument("--rkey", default="0")
    ap.add_argument("--vaddr", default="0")
    ap.add_argument("--keep-l0-ns", type=int, default=9000)
    ap.add_argument("--tcp-host", default="192.0.2.30")
    ap.add_argument("--tcp-port", type=int, default=19876)
    args = ap.parse_args()

    if args.role == "single":
        return run_single(args)
    if args.role == "odin":
        return run_odin(args)
    return run_zeus(args)


if __name__ == "__main__":
    raise SystemExit(main())
