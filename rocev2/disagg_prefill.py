#!/usr/bin/env python3
"""Disaggregated Prefill: Odin (RTX 4090 PyTorch CUDA BF16, 162 TFLOPS) -> Zeus (M2 Ultra Metal MLX decode).

Odin prefills a long prompt (1024 / 2048 / 4096 tokens) using PyTorch CUDA Flash SDPA in BF16,
streams all 28 layers of KV cache over Ring-1 SoftRoCE (or TCP) directly into Zeus's MLX KVCache,
and Zeus decodes 32 tokens with exact token parity against single-node Zeus BF16.
Supports both full BF16 KV and symmetric per-head int8 quantized KV (2x fewer wire bytes).
"""
from __future__ import annotations

import argparse
import json
import socket
import struct
import sys
import time

import numpy as np

from aqc_roce_transport import AqcRoceClient, IbvRocePeer

TAG_PREFILL_REQ = 10
TAG_KV_CHUNK = 11
TAG_PREFILL_DONE = 12
TAG_QUIT = 99

CHUNK_BYTES = 4 * 1024 * 1024  # fits cleanly inside 8 MiB outbox MR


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

    def recv_msg(self, expected_seq: int, max_len: int = 8 * 1024 * 1024, timeout_ms: int = 60000) -> tuple[int, bytes]:
        self.sock.settimeout(timeout_ms / 1000.0)
        seq, nbytes, tag = struct.unpack("<QII", recv_exact(self.sock, 16))
        if seq != expected_seq:
            raise RuntimeError(f"TCP seq mismatch {seq} != {expected_seq}")
        return tag, recv_exact(self.sock, nbytes) if nbytes else b""

    def close(self) -> None:
        self.sock.close()


def make_long_prompt(tok, target_len: int) -> list[int]:
    base = (
        "Remote Direct Memory Access over Converged Ethernet (RoCEv2) encapsulates InfiniBand "
        "transport headers inside UDP datagrams on port 4791 so host software can read and write "
        "remote memory with zero kernel transitions and deterministic microsecond tail latency. "
        "When pairing an Apple Silicon Mac Studio with an NVIDIA RTX 4090 over 10GbE, prefill is "
        "compute-bound while decode is memory-bandwidth-bound. "
    )
    ids = tok.encode(base)
    out: list[int] = []
    while len(out) < target_len - 20:
        out.extend(ids)
    tail = tok.encode("\nSummarize the key hardware trade-off in one sentence:")
    out = out[: target_len - len(tail)] + tail
    return out


def run_single(args: argparse.Namespace) -> int:
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache

    model, tok = load(args.model)
    wc = make_prompt_cache(model)
    mx.eval(model(mx.array([[1, 2, 3, 4]], dtype=mx.int32), cache=wc))

    out = {}
    for plen in (1024, 2048, 4096, 8192):
        prompt_ids = make_long_prompt(tok, plen)
        cache = make_prompt_cache(model)
        t0 = time.perf_counter()
        logits = model(mx.array([prompt_ids], dtype=mx.int32), cache=cache)
        first_tok = int(mx.argmax(logits[0, -1]).item())
        ttft_ms = (time.perf_counter() - t0) * 1000.0

        gen = [first_tok]
        cur = first_tok
        td0 = time.perf_counter()
        for _ in range(args.decode_tokens - 1):
            logits = model(mx.array([[cur]], dtype=mx.int32), cache=cache)
            cur = int(mx.argmax(logits[0, -1]).item())
            gen.append(cur)
        dec_ms = (time.perf_counter() - td0) * 1000.0
        out[str(plen)] = {
            "prompt_len": len(prompt_ids),
            "ttft_ms": round(ttft_ms, 2),
            "prefill_tok_s": round(len(prompt_ids) / (ttft_ms / 1000.0), 1),
            "decode_tok_s": round((len(gen) - 1) / (dec_ms / 1000.0), 2),
            "token_ids": gen,
        }
    print("DISAGG_SINGLE " + json.dumps(out), flush=True)
    return 0


def run_odin_prefiller(args: argparse.Namespace) -> int:
    import torch
    from transformers import AutoModelForCausalLM

    torch.cuda.set_device(0)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda:0").eval()

    # Warm up Flash SDPA + CUDA GEMM
    with torch.no_grad():
        w = torch.ones((1, 128), dtype=torch.long, device="cuda:0")
        _ = model(input_ids=w, use_cache=True)
        torch.cuda.synchronize()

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
        while True:
            tag, pay = link.recv_msg(seq, timeout_ms=60000)
            if tag == TAG_QUIT:
                break
            assert tag == TAG_PREFILL_REQ
            n_prompt, quant_kv = struct.unpack("<II", pay[:8])
            prompt_ids = np.frombuffer(pay, dtype=np.uint32, offset=8, count=n_prompt).astype(np.int64)

            t0 = time.perf_counter()
            inp = torch.from_numpy(prompt_ids).unsqueeze(0).to("cuda:0", non_blocking=True)
            with torch.no_grad():
                out = model(input_ids=inp, use_cache=True)
                first_tok = int(torch.argmax(out.logits[0, -1]).item())
                pkv = out.past_key_values
                n_layers = len(pkv)
                # Pack all 28 layers on GPU into ONE contiguous tensor -> single fast PCIe D2H transfer!
                ks_all = []
                vs_all = []
                for li in range(n_layers):
                    if hasattr(pkv, "layers"):
                        ks_all.append(pkv.layers[li].keys)
                        vs_all.append(pkv.layers[li].values)
                    else:
                        ks_all.append(pkv[li][0])
                        vs_all.append(pkv[li][1])
                k_stack = torch.stack(ks_all, dim=0)  # [L, 1, H, T, D]
                v_stack = torch.stack(vs_all, dim=0)
                if quant_kv:
                    # Symmetric per-(layer, head, token) int8 quantization on GPU (162 TFLOPS!)
                    k_scale = (k_stack.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-6).to(torch.float16)
                    v_scale = (v_stack.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-6).to(torch.float16)
                    k_q = torch.round(k_stack / k_scale.to(torch.bfloat16)).clamp(-127, 127).to(torch.int8)
                    v_q = torch.round(v_stack / v_scale.to(torch.bfloat16)).clamp(-127, 127).to(torch.int8)
                    # Single D2H copy per tensor (4 transfers total instead of 112!)
                    full_kv = (
                        k_q.contiguous().cpu().numpy().tobytes()
                        + k_scale.contiguous().cpu().numpy().tobytes()
                        + v_q.contiguous().cpu().numpy().tobytes()
                        + v_scale.contiguous().cpu().numpy().tobytes()
                    )
                else:
                    kv_both = torch.stack([k_stack, v_stack], dim=0).view(torch.uint16).contiguous()
                    full_kv = kv_both.cpu().numpy().tobytes()
            torch.cuda.synchronize()
            prefill_us = int((time.perf_counter() - t0) * 1e6)

            total_bytes = len(full_kv)
            n_chunks = (total_bytes + CHUNK_BYTES - 1) // CHUNK_BYTES
            hdr = struct.pack("<IIII", first_tok, prefill_us, total_bytes, n_chunks)
            link.send_msg(seq, TAG_PREFILL_DONE, hdr)
            seq += 1
            for ci in range(n_chunks):
                off = ci * CHUNK_BYTES
                chunk = full_kv[off : off + CHUNK_BYTES]
                link.send_msg(seq, TAG_KV_CHUNK, chunk)
                seq += 1
    finally:
        link.close()
    return 0


def run_zeus_decoder(args: argparse.Namespace) -> int:
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache

    model, tok = load(args.model)
    wc = make_prompt_cache(model)
    mx.eval(model(mx.array([[1, 2, 3, 4]], dtype=mx.int32), cache=wc))
    n_layers = len(wc)
    n_kv_heads = 8
    head_dim = 128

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
        out = {}
        for plen in (1024, 2048, 4096, 8192):
            prompt_ids = make_long_prompt(tok, plen)
            req = struct.pack(f"<II{len(prompt_ids)}I", len(prompt_ids), args.quant_kv, *prompt_ids)

            t0 = time.perf_counter()
            link.send_msg(seq, TAG_PREFILL_REQ, req)
            tag, hdr = link.recv_msg(seq, max_len=256, timeout_ms=60000)
            assert tag == TAG_PREFILL_DONE
            first_tok, odin_prefill_us, total_bytes, n_chunks = struct.unpack("<IIII", hdr[:16])
            seq += 1

            t_kv0 = time.perf_counter()
            parts: list[bytes] = []
            for _ in range(n_chunks):
                ctag, cdata = link.recv_msg(seq, max_len=CHUNK_BYTES + 64, timeout_ms=60000)
                assert ctag == TAG_KV_CHUNK
                parts.append(cdata)
                seq += 1
            kv_wire_ms = (time.perf_counter() - t_kv0) * 1000.0
            full_kv = b"".join(parts)

            # Hydrate Zeus MLX KVCache from stacked KV buffer
            t_hyd0 = time.perf_counter()
            cache = make_prompt_cache(model)
            mv = memoryview(full_kv)
            if args.quant_kv:
                q_sz = n_layers * n_kv_heads * plen * head_dim
                s_sz = n_layers * n_kv_heads * plen * 2
                kq = mx.array(np.frombuffer(mv[:q_sz], dtype=np.int8)).reshape(n_layers, 1, n_kv_heads, plen, head_dim)
                ks = mx.array(np.frombuffer(mv[q_sz : q_sz + s_sz], dtype=np.float16)).reshape(n_layers, 1, n_kv_heads, plen, 1)
                vq = mx.array(np.frombuffer(mv[q_sz + s_sz : 2 * q_sz + s_sz], dtype=np.int8)).reshape(n_layers, 1, n_kv_heads, plen, head_dim)
                vs = mx.array(np.frombuffer(mv[2 * q_sz + s_sz :], dtype=np.float16)).reshape(n_layers, 1, n_kv_heads, plen, 1)
                k_all = kq.astype(mx.bfloat16) * ks.astype(mx.bfloat16)
                v_all = vq.astype(mx.bfloat16) * vs.astype(mx.bfloat16)
                for li in range(n_layers):
                    cache[li].keys = k_all[li]
                    cache[li].values = v_all[li]
                    cache[li].offset = plen
            else:
                half = total_bytes // 2
                k_all = mx.array(np.frombuffer(mv[:half], dtype=np.uint16)).view(mx.bfloat16).reshape(n_layers, 1, n_kv_heads, plen, head_dim)
                v_all = mx.array(np.frombuffer(mv[half:], dtype=np.uint16)).view(mx.bfloat16).reshape(n_layers, 1, n_kv_heads, plen, head_dim)
                for li in range(n_layers):
                    cache[li].keys = k_all[li]
                    cache[li].values = v_all[li]
                    cache[li].offset = plen
            mx.eval([c.keys for c in cache], [c.values for c in cache])
            hydrate_ms = (time.perf_counter() - t_hyd0) * 1000.0
            ttft_ms = (time.perf_counter() - t0) * 1000.0

            # Decode 32 tokens locally on Zeus M2 Ultra from hydrated KV cache!
            gen = [first_tok]
            cur = first_tok
            td0 = time.perf_counter()
            for _ in range(args.decode_tokens - 1):
                logits = model(mx.array([[cur]], dtype=mx.int32), cache=cache)
                cur = int(mx.argmax(logits[0, -1]).item())
                gen.append(cur)
            dec_ms = (time.perf_counter() - td0) * 1000.0

            out[str(plen)] = {
                "prompt_len": plen,
                "quant_kv": bool(args.quant_kv),
                "kv_bytes": total_bytes,
                "odin_prefill_ms": round(odin_prefill_us / 1000.0, 2),
                "kv_wire_ms": round(kv_wire_ms, 2),
                "kv_wire_gbps": round((total_bytes * 8.0) / (kv_wire_ms * 1e6), 3),
                "hydrate_ms": round(hydrate_ms, 2),
                "ttft_total_ms": round(ttft_ms, 2),
                "decode_tok_s": round((len(gen) - 1) / (dec_ms / 1000.0), 2),
                "token_ids": gen,
            }
        link.send_msg(seq, TAG_QUIT, b"")
        print("DISAGG_RESULT " + json.dumps({"transport": args.transport, "quant_kv": bool(args.quant_kv), "runs": out}), flush=True)
    finally:
        link.close()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["single", "odin", "zeus"], required=True)
    ap.add_argument("--transport", choices=["roce", "tcp"], default="roce")
    ap.add_argument("--model", required=True)
    ap.add_argument("--decode-tokens", type=int, default=32)
    ap.add_argument("--quant-kv", type=int, default=0)
    ap.add_argument("--lib", default="")
    ap.add_argument("--ib-dev", default="rocep4s0f1")
    ap.add_argument("--gid-idx", type=int, default=1)
    ap.add_argument("--src-mac", default="")
    ap.add_argument("--dst-mac", default="")
    ap.add_argument("--local-ip6", default="")
    ap.add_argument("--peer-ip6", default="")
    ap.add_argument("--local-qpn", default="0x19901")
    ap.add_argument("--local-psn", default="0x7000")
    ap.add_argument("--remote-qpn", default="0")
    ap.add_argument("--remote-psn", default="0")
    ap.add_argument("--rkey", default="0")
    ap.add_argument("--vaddr", default="0")
    ap.add_argument("--tcp-host", default="192.0.2.30")
    ap.add_argument("--tcp-port", type=int, default=19882)
    args = ap.parse_args()

    if args.role == "single":
        return run_single(args)
    if args.role == "odin":
        return run_odin_prefiller(args)
    return run_zeus_decoder(args)


if __name__ == "__main__":
    raise SystemExit(main())
