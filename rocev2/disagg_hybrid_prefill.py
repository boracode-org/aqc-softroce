#!/usr/bin/env python3
"""Cross-vendor, cross-framework Disaggregated Prefill for Hybrid GatedDeltaNet + Full-Attention LLMs
(e.g. Qwen3.5-4B BF16: NVIDIA RTX 4090 PyTorch CUDA prefill -> ABI v2 RoCEv2 zero-copy stream / 10G TCP ->
Apple Silicon M2 Ultra Metal MLX decode).

Packs both:
  - 24 GatedDeltaNet linear-attention layers: conv_state (bf16) + recurrent_state (bf16, transposed [B,H,Dk,Dv]->[B,H,Dv,Dk])
  - 8 Full-attention GQA layers: per-head int8-quantized K/V + fp16 scales

And streams the entire hybrid snapshot in ONE ABI v2 `ibv_peer_send_stream` -> `aqc_roce_recv_stream` call.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import socket
import struct
import time
from pathlib import Path

import numpy as np

PROMPTS = [
    (
        "You are a senior systems and networking architect. Below is a detailed technical dossier on "
        "zero-syscall poll-mode RoCEv2 RDMA over built-in 10GbE Ethernet controllers on Apple Silicon "
        "interoperating with Linux hardware HCAs for heterogeneous LLM inference. "
    ),
]


def build_prompt_ids(tokenizer, target_len: int) -> list[int]:
    base = (
        "In heterogeneous distributed LLM inference, offloading long-context prefill to a high-FLOPS "
        "discrete CUDA GPU while running memory-bandwidth-bound autoregressive decode on high-capacity "
        "unified memory requires low-overhead cache transfer across the network. Hybrid architectures "
        "combining GatedDeltaNet linear attention with periodic grouped-query full attention keep the "
        "recurrent state constant regardless of sequence length while bounding KV cache growth. "
    )
    tail = "\nQuestion: Summarize in one concise sentence why hybrid linear+full attention helps disaggregated prefill.\nAnswer:"
    tail_ids = tokenizer.encode(tail, add_special_tokens=False)
    body_ids = tokenizer.encode(base, add_special_tokens=False)
    ids: list[int] = list(tokenizer.encode(PROMPTS[0], add_special_tokens=True))
    while len(ids) + len(tail_ids) < target_len:
        ids.extend(body_ids)
    ids = ids[: target_len - len(tail_ids)] + tail_ids
    return ids[:target_len]


def tcp_send_blob(conn: socket.socket, blob: memoryview | bytes) -> None:
    conn.sendall(struct.pack("<Q", len(blob)))
    conn.sendall(blob)


def tcp_recv_blob_into(conn: socket.socket, buf: bytearray) -> int:
    hdr = bytearray(8)
    mv = memoryview(hdr)
    got = 0
    while got < 8:
        n = conn.recv_into(mv[got:])
        if n <= 0:
            raise EOFError("peer closed")
        got += n
    (total,) = struct.unpack("<Q", hdr)
    if total > len(buf):
        raise ValueError(f"blob {total} > buffer {len(buf)}")
    bmv = memoryview(buf)
    got = 0
    while got < total:
        n = conn.recv_into(bmv[got:total])
        if n <= 0:
            raise EOFError("peer closed mid-blob")
        got += n
    return total


def run_single_zeus(model_path: str, prompt_lens: list[int], decode_tokens: int) -> None:
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache

    model, tokenizer = load(model_path)
    # Warmup
    wc = make_prompt_cache(model)
    mx.eval(model(mx.array([[100, 200, 300, 400] * 16]), cache=wc))
    del wc

    results: dict[str, object] = {}
    for plen in prompt_lens:
        ids = build_prompt_ids(tokenizer, plen)
        cache = make_prompt_cache(model)
        x = mx.array([ids])
        t0 = time.perf_counter()
        logits = model(x, cache=cache)
        tok = mx.argmax(logits[:, -1:, :], axis=-1)
        mx.eval(tok)
        ttft_ms = (time.perf_counter() - t0) * 1000.0
        first_tok = int(tok.item())

        gen = [first_tok]
        td0 = time.perf_counter()
        for _ in range(decode_tokens - 1):
            logits = model(tok, cache=cache)
            tok = mx.argmax(logits[:, -1:, :], axis=-1)
            mx.eval(tok)
            gen.append(int(tok.item()))
        dec_ms = (time.perf_counter() - td0) * 1000.0
        results[str(plen)] = {
            "prompt_len": plen,
            "ttft_ms": round(ttft_ms, 2),
            "prefill_tok_s": round(plen / (ttft_ms / 1000.0), 1),
            "decode_tok_s": round((decode_tokens - 1) / (dec_ms / 1000.0), 2),
            "token_ids": gen,
            "text": tokenizer.decode(gen),
        }
        del cache
        mx.clear_cache()
    print("HYBRID_SINGLE " + json.dumps(results), flush=True)


def run_odin_prefill(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda:0").eval()

    # Warmup Triton/CUDA kernels before timing
    with torch.inference_mode():
        w_ids = torch.tensor([[100, 200, 300, 400] * 64], device="cuda:0")
        _ = model(w_ids, use_cache=True)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    srv = None
    conn = None
    peer = None
    if args.transport == "roce":
        from aqc_roce_transport import IbvRocePeer

        peer = IbvRocePeer(args.lib, args.ib_dev, gid_idx=args.gid_idx, mtu=1024)
        print("PEER_INFO " + json.dumps(peer.info), flush=True)
        line = input().strip()
        qpn_s, psn_s, gid_s = line.split()[-3:]
        peer.connect(int(qpn_s, 16), int(psn_s, 16), gid_s)
        print("PEER_ARMED", flush=True)
    else:
        srv = socket.socket(socket.AF_INET6 if ":" in args.tcp_bind else socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if ":" in args.tcp_bind:
            srv.bind(("::", args.tcp_port))
        else:
            srv.bind(("0.0.0.0", args.tcp_port))
        srv.listen(1)
        print(f"TCP_LISTENING {args.tcp_port}", flush=True)
        conn, _ = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 8 * 1024 * 1024)
        conn.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 * 1024 * 1024)

    # Pre-allocate reusable pinned staging buffer for zero-overhead packing (up to 256 MiB)
    staging = bytearray(256 * 1024 * 1024)

    seq = 1
    while True:
        if peer is not None:
            tag, req = peer.recv_msg(expected_seq=seq, max_len=262144, timeout_ms=120000)
            if tag == 99:
                break
        else:
            assert conn is not None
            n = tcp_recv_blob_into(conn, staging)
            if n == 4 and staging[:4] == b"QUIT":
                break
            req = bytes(staging[:n])

        plen = struct.unpack("<I", req[:4])[0]
        ids_np = np.frombuffer(req[4 : 4 + plen * 4], dtype=np.int32).copy()
        input_ids = torch.from_numpy(ids_np).long().unsqueeze(0).to("cuda:0")

        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model(input_ids, use_cache=True)
            first_tok = int(out.logits[0, -1, :].argmax().item())
            cache = out.past_key_values

            # Vectorized GPU packing:
            # 1) 8 full-attention layers -> stack K, V -> per-head int8 quantization on GPU
            full_idx = [i for i, l in enumerate(cache.layers) if hasattr(l, "keys")]
            lin_idx = [i for i, l in enumerate(cache.layers) if hasattr(l, "conv_states")]
            n_full = len(full_idx)
            n_lin = len(lin_idx)

            ks = torch.stack([cache.layers[i].keys.squeeze(0) for i in full_idx], dim=0)    # [L_f, H, S, D]
            vs = torch.stack([cache.layers[i].values.squeeze(0) for i in full_idx], dim=0)  # [L_f, H, S, D]
            # Per-(layer, head) maxabs scale
            k_scale = (ks.abs().amax(dim=(2, 3), keepdim=True).float() / 127.0).clamp(min=1e-8)
            v_scale = (vs.abs().amax(dim=(2, 3), keepdim=True).float() / 127.0).clamp(min=1e-8)
            k_q = torch.clamp(torch.round(ks.float() / k_scale), -127, 127).to(torch.int8).contiguous()
            v_q = torch.clamp(torch.round(vs.float() / v_scale), -127, 127).to(torch.int8).contiguous()
            k_s_f16 = k_scale.squeeze(-1).squeeze(-1).to(torch.float16).contiguous()  # [L_f, H]
            v_s_f16 = v_scale.squeeze(-1).squeeze(-1).to(torch.float16).contiguous()

            # 2) 24 GDN layers -> conv_state last 3 steps [L_l, 3, D] bf16 + recurrent_state [L_l, H, Dv, Dk] bf16
            convs = torch.stack(
                [cache.layers[i].conv_states[0].squeeze(0)[:, -3:].transpose(0, 1) for i in lin_idx],
                dim=0,
            ).to(torch.bfloat16).contiguous()  # [L_l, 3, 8192]
            recs = torch.stack(
                [cache.layers[i].recurrent_states[0].squeeze(0).transpose(-1, -2) for i in lin_idx],
                dim=0,
            ).to(torch.bfloat16).contiguous()  # [L_l, 32, 128, 128]
            # Pack all 6 tensors into ONE contiguous uint8 buffer on GPU -> single PCIe DMA transfer!
            flat_gpu = torch.cat([
                k_s_f16.view(torch.uint8).reshape(-1),
                v_s_f16.view(torch.uint8).reshape(-1),
                k_q.view(torch.uint8).reshape(-1),
                v_q.view(torch.uint8).reshape(-1),
                convs.view(torch.uint8).reshape(-1),
                recs.view(torch.uint8).reshape(-1),
            ])
            torch.cuda.synchronize()
            t_gpu = time.perf_counter()

            # Header: magic(4), first_tok(I), plen(I), n_full(I), n_lin(I),
            #         k_heads(I), head_dim(I), conv_dim(I), gdn_heads(I), gdn_dim(I),
            #         prefill_ms(d), pack_ms(d)
            _, k_heads, _, head_dim = ks.shape
            conv_dim = convs.shape[-1]
            gdn_heads = recs.shape[1]
            gdn_dim = recs.shape[2]
            hdr_sz = struct.calcsize("<4sIIIIIIIIIIdd")
            body_n = flat_gpu.numel()
            off = hdr_sz + body_n
            # Single direct DMA into pre-allocated staging buffer (zero extra copies!)
            dst_t = torch.frombuffer(staging, dtype=torch.uint8, count=body_n, offset=hdr_sz)
            dst_t.copy_(flat_gpu, non_blocking=False)

        t_pack = time.perf_counter()
        prefill_ms = (t_gpu - t0) * 1000.0
        pack_ms = (t_pack - t_gpu) * 1000.0
        struct.pack_into(
            "<4sIIIIIIIIIIdd",
            staging,
            0,
            b"HYB1",
            first_tok,
            plen,
            n_full,
            n_lin,
            k_heads,
            head_dim,
            conv_dim,
            gdn_heads,
            gdn_dim,
            0,
            prefill_ms,
            pack_ms,
        )

        tx0 = time.perf_counter()
        if peer is not None:
            peer.send_stream(seq=seq, tag=1, data=staging, total_len=off)
        else:
            assert conn is not None
            tcp_send_blob(conn, memoryview(staging)[:off])
        tx_ms = (time.perf_counter() - tx0) * 1000.0
        print(
            f"ODIN_HYBRID plen={plen} prefill_ms={prefill_ms:.1f} pack_ms={pack_ms:.1f} "
            f"tx_ms={tx_ms:.1f} bytes={off} gbps={(off * 8.0) / (tx_ms * 1e6):.3f}",
            flush=True,
        )
        del out, cache, ks, vs, k_q, v_q, convs, recs
        torch.cuda.empty_cache()
        seq += 1

    if peer is not None:
        peer.close()
    if conn is not None:
        conn.close()
    if srv is not None:
        srv.close()


def run_zeus_decode(args: argparse.Namespace) -> None:
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache

    model, tokenizer = load(args.model)
    # Warmup MLX decode kernels
    wc = make_prompt_cache(model)
    mx.eval(model(mx.array([[100, 200, 300, 400] * 16]), cache=wc))
    del wc

    client = None
    conn = None
    rx_buf = ctypes.create_string_buffer(256 * 1024 * 1024)
    rx_ba = bytearray(256 * 1024 * 1024)

    if args.transport == "roce":
        from aqc_roce_transport import AqcRoceClient

        client = AqcRoceClient(
            args.lib,
            sidecar_q=1,
            src_mac=args.src_mac,
            dst_mac=args.dst_mac,
            local_ip6=args.local_ip6,
            peer_ip6=args.peer_ip6,
            local_qpn=args.local_qpn,
            local_psn=args.local_psn,
            remote_qpn=args.remote_qpn,
            remote_psn=args.remote_psn,
            remote_rkey=args.remote_rkey,
            remote_vaddr=args.remote_vaddr,
            keep_l0_ns=9000,
        )
    else:
        af = socket.AF_INET6 if ":" in args.tcp_host else socket.AF_INET
        conn = socket.socket(af, socket.SOCK_STREAM)
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 8 * 1024 * 1024)
        conn.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 * 1024 * 1024)
        if af == socket.AF_INET6:
            addrinfo = socket.getaddrinfo(args.tcp_host, args.tcp_port, socket.AF_INET6, socket.SOCK_STREAM)[0]
            conn.connect(addrinfo[4])
        else:
            conn.connect((args.tcp_host, args.tcp_port))

    prompt_lens = [int(x) for x in args.prompt_lens.split(",")]
    results: dict[str, object] = {}
    seq = 1
    try:
        for plen in prompt_lens:
            ids = build_prompt_ids(tokenizer, plen)
            req = struct.pack("<I", plen) + np.asarray(ids, dtype=np.int32).tobytes()

            t0 = time.perf_counter()
            if client is not None:
                client.send_msg(seq=seq, tag=1, data=req)
                nbytes, _ = client.poll_recv_stream_into(
                    expected_seq=seq, dst_buf=rx_buf, max_len=len(rx_buf), timeout_ms=120000
                )
                if nbytes < 0:
                    raise RuntimeError(f"aqc_roce_recv_stream failed rc={nbytes}")
                raw_mv = memoryview(rx_buf)[:nbytes]
            else:
                assert conn is not None
                tcp_send_blob(conn, req)
                nbytes = tcp_recv_blob_into(conn, rx_ba)
                raw_mv = memoryview(rx_ba)[:nbytes]
            t_rx = time.perf_counter()

            hdr_sz = struct.calcsize("<4sIIIIIIIIIIdd")
            (
                magic,
                first_tok,
                r_plen,
                n_full,
                n_lin,
                k_heads,
                head_dim,
                conv_dim,
                gdn_heads,
                gdn_dim,
                _pad,
                odin_prefill_ms,
                odin_pack_ms,
            ) = struct.unpack_from("<4sIIIIIIIIIIdd", raw_mv, 0)
            assert magic == b"HYB1" and r_plen == plen

            off = hdr_sz
            s_bytes = n_full * k_heads * 2
            k_s = np.frombuffer(raw_mv[off : off + s_bytes], dtype=np.float16).reshape(n_full, k_heads, 1, 1)
            off += s_bytes
            v_s = np.frombuffer(raw_mv[off : off + s_bytes], dtype=np.float16).reshape(n_full, k_heads, 1, 1)
            off += s_bytes

            kv_bytes = n_full * k_heads * plen * head_dim
            k_q = np.frombuffer(raw_mv[off : off + kv_bytes], dtype=np.int8).reshape(n_full, k_heads, plen, head_dim)
            off += kv_bytes
            v_q = np.frombuffer(raw_mv[off : off + kv_bytes], dtype=np.int8).reshape(n_full, k_heads, plen, head_dim)
            off += kv_bytes

            conv_bytes = n_lin * 3 * conv_dim * 2
            conv_u16 = np.frombuffer(raw_mv[off : off + conv_bytes], dtype=np.uint16).reshape(n_lin, 3, conv_dim)
            off += conv_bytes

            rec_bytes = n_lin * gdn_heads * gdn_dim * gdn_dim * 2
            rec_u16 = np.frombuffer(raw_mv[off : off + rec_bytes], dtype=np.uint16).reshape(n_lin, gdn_heads, gdn_dim, gdn_dim)
            off += rec_bytes

            # Load straight into MLX prompt cache (GPU dequantize K/V + cast GDN recurrent state to fp32)
            cache = make_prompt_cache(model)
            k_all = (mx.array(k_q).astype(mx.float16) * mx.array(k_s)).astype(mx.bfloat16)
            v_all = (mx.array(v_q).astype(mx.float16) * mx.array(v_s)).astype(mx.bfloat16)
            conv_all = mx.array(conv_u16).view(mx.bfloat16)
            rec_all = mx.array(rec_u16).view(mx.bfloat16).astype(mx.float32)

            fi = 0
            li = 0
            for ci in cache:
                if hasattr(ci, "keys"):
                    ci.keys = k_all[fi : fi + 1]
                    ci.values = v_all[fi : fi + 1]
                    ci.offset = plen
                    fi += 1
                else:
                    ci[0] = conv_all[li : li + 1]
                    ci[1] = rec_all[li : li + 1]
                    li += 1
            mx.eval([x for ci in cache for x in (ci.state if hasattr(ci, "state") else ()) if x is not None])
            t_load = time.perf_counter()

            ttft_ms = (t_load - t0) * 1000.0
            rx_total_ms = (t_rx - t0) * 1000.0
            wire_ms = max(0.1, rx_total_ms - odin_prefill_ms - odin_pack_ms)
            load_ms = (t_load - t_rx) * 1000.0

            gen = [first_tok]
            tok = mx.array([[first_tok]])
            td0 = time.perf_counter()
            for _ in range(args.decode_tokens - 1):
                logits = model(tok, cache=cache)
                tok = mx.argmax(logits[:, -1:, :], axis=-1)
                mx.eval(tok)
                gen.append(int(tok.item()))
            dec_ms = (time.perf_counter() - td0) * 1000.0

            results[str(plen)] = {
                "prompt_len": plen,
                "ttft_ms": round(ttft_ms, 2),
                "odin_prefill_ms": round(odin_prefill_ms, 2),
                "odin_pack_ms": round(odin_pack_ms, 2),
                "wire_ms": round(wire_ms, 2),
                "zeus_load_ms": round(load_ms, 2),
                "snapshot_bytes": off,
                "wire_gbps": round((off * 8.0) / (wire_ms * 1e6), 3),
                "decode_tok_s": round((args.decode_tokens - 1) / (dec_ms / 1000.0), 2),
                "token_ids": gen,
                "text": tokenizer.decode(gen),
            }
            del cache, k_all, v_all, conv_all, rec_all
            mx.clear_cache()
            seq += 1

        if client is not None:
            client.send_msg(seq=seq, tag=99, data=b"QUIT")
        else:
            assert conn is not None
            tcp_send_blob(conn, b"QUIT")
    finally:
        if client is not None:
            client.close()
        if conn is not None:
            conn.close()

    print("HYBRID_DISAGG " + json.dumps(results), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=("single", "odin", "zeus"), required=True)
    ap.add_argument("--transport", choices=("roce", "tcp"), default="roce")
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt-lens", default="1024,2048,4096,8192")
    ap.add_argument("--decode-tokens", type=int, default=32)
    ap.add_argument("--lib", default="")
    ap.add_argument("--ib-dev", default="rocep4s0f1")
    ap.add_argument("--gid-idx", type=int, default=-1)
    ap.add_argument("--src-mac", default="")
    ap.add_argument("--dst-mac", default="")
    ap.add_argument("--local-ip6", default="")
    ap.add_argument("--peer-ip6", default="")
    ap.add_argument("--local-qpn", type=lambda x: int(x, 0), default=0x19901)
    ap.add_argument("--local-psn", type=lambda x: int(x, 0), default=0x7000)
    ap.add_argument("--remote-qpn", type=lambda x: int(x, 0), default=0)
    ap.add_argument("--remote-psn", type=lambda x: int(x, 0), default=0)
    ap.add_argument("--remote-rkey", type=lambda x: int(x, 0), default=0)
    ap.add_argument("--remote-vaddr", type=lambda x: int(x, 0), default=0)
    ap.add_argument("--tcp-host", default="192.0.2.30")
    ap.add_argument("--tcp-bind", default="0.0.0.0")
    ap.add_argument("--tcp-port", type=int, default=19890)
    args = ap.parse_args()

    if args.role == "single":
        run_single_zeus(args.model, [int(x) for x in args.prompt_lens.split(",")], args.decode_tokens)
    elif args.role == "odin":
        run_odin_prefill(args)
    else:
        run_zeus_decode(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
