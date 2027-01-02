#!/usr/bin/env python3
"""Distributed Speculative Decoding: Odin (RTX 4090, 4-bit drafter) <-> Zeus (M2 Ultra, full BF16 target).

100% lossless exact BF16 target greedy output:
  - Odin generates K draft tokens per round with Qwen3-1.7B-4bit (CUDA MLX) and sends 64 B over Ring-1 SoftRoCE (or TCP).
  - Zeus verifies all K+1 tokens in a single batched BF16 forward pass (Metal MLX), accepts the longest matching prefix
    plus 1 exact bonus/corrected BF16 token, trims its KVCache, and sends 64 B feedback back to Odin.
"""
from __future__ import annotations

import argparse
import json
import socket
import struct
import sys
import time

from aqc_roce_transport import AqcRoceClient, IbvRocePeer

TAG_PROMPT = 1
TAG_DRAFT = 2
TAG_FEEDBACK = 3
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
        self.sock.sendall(struct.pack("<QII", seq, len(data), tag) + data)

    def recv_msg(self, expected_seq: int, max_len: int = 1048576, timeout_ms: int = 30000) -> tuple[int, bytes]:
        self.sock.settimeout(timeout_ms / 1000.0)
        seq, nbytes, tag = struct.unpack("<QII", recv_exact(self.sock, 16))
        if seq != expected_seq:
            raise RuntimeError(f"TCP seq mismatch {seq} != {expected_seq}")
        return tag, recv_exact(self.sock, nbytes) if nbytes else b""

    def close(self) -> None:
        self.sock.close()


def run_single(args: argparse.Namespace) -> int:
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache

    model, tok = load(args.model)
    # Warm up Metal kernels
    wc = make_prompt_cache(model)
    mx.eval(model(mx.array([[1, 2, 3, 4]], dtype=mx.int32), cache=wc))

    prompt_ids = tok.encode(args.prompt)
    cache = make_prompt_cache(model)
    t0 = time.perf_counter()
    logits = model(mx.array([prompt_ids], dtype=mx.int32), cache=cache)
    next_id = int(mx.argmax(logits[0, -1]).item())
    prefill_ms = (time.perf_counter() - t0) * 1000.0

    gen = [next_id]
    t_dec0 = time.perf_counter()
    for _ in range(args.max_tokens - 1):
        logits = model(mx.array([[next_id]], dtype=mx.int32), cache=cache)
        next_id = int(mx.argmax(logits[0, -1]).item())
        gen.append(next_id)
    dec_ms = (time.perf_counter() - t_dec0) * 1000.0

    res = {
        "role": "single_zeus_bf16",
        "prompt_tokens": len(prompt_ids),
        "gen_tokens": len(gen),
        "prefill_ms": round(prefill_ms, 2),
        "decode_ms": round(dec_ms, 2),
        "decode_tok_s": round((len(gen) - 1) / (dec_ms / 1000.0), 2),
        "token_ids": gen,
        "text": tok.decode(gen),
    }
    print("SPECDEC_SINGLE " + json.dumps(res), flush=True)
    return 0


def run_odin_drafter(args: argparse.Namespace) -> int:
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache

    model, _tok = load(args.model)
    # Warm up CUDA MLX kernels
    wc = make_prompt_cache(model)
    mx.eval(model(mx.array([[1, 2, 3, 4]], dtype=mx.int32), cache=wc))
    mx.eval(model(mx.array([[5]], dtype=mx.int32), cache=wc))

    if args.transport == "roce":
        peer = IbvRocePeer(args.lib, args.ib_dev, args.gid_idx, 1024)
        info = peer.info
        print(
            f"ODIN_READY qpn=0x{info['qpn']:x} psn=0x{info['psn']:x} "
            f"rkey=0x{info['rkey']:x} vaddr=0x{info['vaddr']:x} gid={info['gid']}",
            flush=True,
        )
        parts = sys.stdin.readline().strip().split()
        peer.connect(int(parts[1], 16), int(parts[2], 16), parts[3])
        print("ODIN_ARMED", flush=True)
        link = peer
    else:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("0.0.0.0", args.tcp_port))
        srv.listen(1)
        print("ODIN_TCP_READY", flush=True)
        conn, _ = srv.accept()
        srv.close()
        link = TcpLink(conn)

    try:
        seq = 1
        # Receive initial prompt_ids + first target token
        tag, pay = link.recv_msg(seq, timeout_ms=60000)
        assert tag == TAG_PROMPT
        n_prompt, first_tok, k_draft = struct.unpack("<III", pay[:12])
        prompt_ids = list(struct.unpack(f"<{n_prompt}I", pay[12 : 12 + 4 * n_prompt]))

        cache = make_prompt_cache(model)
        # Prefill prompt_ids on drafter
        mx.eval(model(mx.array([prompt_ids], dtype=mx.int32), cache=cache))
        # Notify Zeus drafter is ready with first K drafts starting from first_tok
        cur_tok = first_tok

        while True:
            t0 = time.perf_counter()
            drafts: list[int] = []
            # Feed cur_tok and generate k_draft speculative tokens
            x = cur_tok
            for _ in range(k_draft):
                logits = model(mx.array([[x]], dtype=mx.int32), cache=cache)
                x = int(mx.argmax(logits[0, -1]).item())
                drafts.append(x)
            draft_us = int((time.perf_counter() - t0) * 1e6)

            # Cache now has prompt + ... + cur_tok + drafts[0..k_draft-2] (k_draft entries added).
            # Send 64 B draft packet: [k_draft, draft_us, d_0, ..., d_{k-1}]
            pkt = struct.pack(f"<II{k_draft}I", k_draft, draft_us, *drafts)
            pkt = pkt.ljust(64, b"\x00")
            link.send_msg(seq, TAG_DRAFT, pkt)
            seq += 1

            # Wait for Zeus's 64 B verification feedback: [done, accepted_m, bonus_tok]
            tag, fb = link.recv_msg(seq, timeout_ms=60000)
            if tag == TAG_QUIT:
                break
            done, accepted_m, bonus_tok = struct.unpack("<III", fb[:12])
            if done:
                break
            # Synchronize drafter KV cache:
            # Before this round, cache ended right BEFORE cur_tok.
            # This round pushed: cur_tok, drafts[0], ..., drafts[k_draft - 2] (total k_draft tokens).
            # Target accepted cur_tok + drafts[0..accepted_m-1] (total 1 + accepted_m tokens),
            # and emitted bonus_tok right after drafts[accepted_m-1].
            if accepted_m < k_draft:
                # We pushed k_draft tokens, want to keep (1 + accepted_m) tokens => trim (k_draft - 1 - accepted_m)
                to_trim = k_draft - 1 - accepted_m
                if to_trim > 0:
                    for c in cache:
                        c.trim(to_trim)
            else:
                # All k_draft accepted! Drafter hasn't fed drafts[k_draft - 1] yet; feed it now before bonus_tok
                mx.eval(model(mx.array([[drafts[-1]]], dtype=mx.int32), cache=cache))
            cur_tok = bonus_tok
    finally:
        link.close()
    return 0


def run_zeus_verifier(args: argparse.Namespace) -> int:
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache

    model, tok = load(args.model)
    wc = make_prompt_cache(model)
    mx.eval(model(mx.array([[1, 2, 3, 4]], dtype=mx.int32), cache=wc))
    mx.eval(model(mx.array([[1] * (args.k_draft + 1)], dtype=mx.int32), cache=wc))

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
        prompt_ids = tok.encode(args.prompt)
        cache = make_prompt_cache(model)
        t_pre0 = time.perf_counter()
        logits = model(mx.array([prompt_ids], dtype=mx.int32), cache=cache)
        first_tok = int(mx.argmax(logits[0, -1]).item())
        prefill_ms = (time.perf_counter() - t_pre0) * 1000.0

        seq = 1
        k_draft = args.k_draft
        init_pay = struct.pack(f"<III{len(prompt_ids)}I", len(prompt_ids), first_tok, k_draft, *prompt_ids)
        link.send_msg(seq, TAG_PROMPT, init_pay)

        gen = [first_tok]
        cur_tok = first_tok
        rounds = 0
        total_drafted = 0
        total_accepted = 0
        verify_ms_list: list[float] = []
        draft_ms_list: list[float] = []
        wire_us_list: list[float] = []

        # Wait for first round to finish drafter prefill before starting decode timer?
        # No: measure full honest decode time starting right as round 1 drafts begin, OR exclude one-time drafter prefill!
        first_round = True
        t_dec0 = 0.0
        while len(gen) < args.max_tokens:
            t_wait0 = time.perf_counter()
            tag, pkt = link.recv_msg(seq, max_len=256, timeout_ms=30000)
            assert tag == TAG_DRAFT
            wait_us = (time.perf_counter() - t_wait0) * 1e6
            kd, draft_us = struct.unpack("<II", pkt[:8])
            drafts = list(struct.unpack(f"<{kd}I", pkt[8 : 8 + 4 * kd]))
            if first_round:
                # Start decode timer right before verifying round 1 (plus its draft time, excluding one-time drafter prefill)
                t_dec0 = time.perf_counter() - (draft_us / 1e6)
                first_round = False
            else:
                wire_us_list.append(max(0.0, wait_us - draft_us))
            draft_ms_list.append(draft_us / 1000.0)

            # Single batched BF16 target forward pass over [cur_tok, d_0, ..., d_{kd-1}]
            t_v0 = time.perf_counter()
            inp = mx.array([[cur_tok] + drafts], dtype=mx.int32)
            logits = model(inp, cache=cache)
            preds = mx.argmax(logits[0], axis=-1).tolist()
            verify_ms_list.append((time.perf_counter() - t_v0) * 1000.0)

            # Compare target predictions preds[0..kd-1] against drafts[0..kd-1]
            accepted_m = 0
            for i in range(kd):
                if preds[i] == drafts[i]:
                    accepted_m += 1
                else:
                    break
            bonus_tok = int(preds[accepted_m])

            # Emit accepted drafts + bonus_tok
            for i in range(accepted_m):
                if len(gen) < args.max_tokens:
                    gen.append(drafts[i])
            if len(gen) < args.max_tokens:
                gen.append(bonus_tok)

            # Trim rejected target KV entries:
            # Target fed (1 + kd) tokens and wants cache to keep (1 + accepted_m) tokens => trim (kd - accepted_m)
            trim_n = kd - accepted_m
            if trim_n > 0:
                for c in cache:
                    c.trim(trim_n)

            rounds += 1
            total_drafted += kd
            total_accepted += accepted_m
            cur_tok = bonus_tok

            done = 1 if len(gen) >= args.max_tokens else 0
            seq += 1
            fb = struct.pack("<III", done, accepted_m, bonus_tok).ljust(64, b"\x00")
            link.send_msg(seq, TAG_FEEDBACK, fb)

        dec_ms = (time.perf_counter() - t_dec0) * 1000.0
        wire_sorted = sorted(wire_us_list) if wire_us_list else [0.0]

        res = {
            "transport": args.transport,
            "k_draft": k_draft,
            "gen_tokens": len(gen),
            "rounds": rounds,
            "accept_rate": round(total_accepted / max(1, total_drafted), 4),
            "avg_tokens_per_round": round((len(gen) - 1) / max(1, rounds), 2),
            "decode_ms": round(dec_ms, 2),
            "decode_tok_s": round((len(gen) - 1) / (dec_ms / 1000.0), 2),
            "draft_avg_ms": round(sum(draft_ms_list) / len(draft_ms_list), 3),
            "verify_avg_ms": round(sum(verify_ms_list) / len(verify_ms_list), 3),
            "wire_p50_us": round(wire_sorted[len(wire_sorted) // 2], 1),
            "wire_p95_us": round(wire_sorted[int(len(wire_sorted) * 0.95)], 1),
            "token_ids": gen,
            "text": tok.decode(gen),
        }
        print("SPECDEC_RESULT " + json.dumps(res), flush=True)
    finally:
        link.close()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["single", "odin", "zeus"], required=True)
    ap.add_argument("--transport", choices=["roce", "tcp"], default="roce")
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", default="Write a clear technical explanation of how RDMA zero-copy transfers work over Ethernet:")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--k-draft", type=int, default=6)
    ap.add_argument("--lib", default="")
    ap.add_argument("--ib-dev", default="rocep4s0f1")
    ap.add_argument("--gid-idx", type=int, default=1)
    ap.add_argument("--src-mac", default="")
    ap.add_argument("--dst-mac", default="")
    ap.add_argument("--local-ip6", default="")
    ap.add_argument("--peer-ip6", default="")
    ap.add_argument("--local-qpn", default="0x18801")
    ap.add_argument("--local-psn", default="0x6000")
    ap.add_argument("--remote-qpn", default="0")
    ap.add_argument("--remote-psn", default="0")
    ap.add_argument("--rkey", default="0")
    ap.add_argument("--vaddr", default="0")
    ap.add_argument("--tcp-host", default="192.0.2.30")
    ap.add_argument("--tcp-port", type=int, default=19880)
    args = ap.parse_args()

    if args.role == "single":
        return run_single(args)
    if args.role == "odin":
        return run_odin_drafter(args)
    return run_zeus_verifier(args)


if __name__ == "__main__":
    raise SystemExit(main())
