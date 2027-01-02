# aqc-softroce

Clean-room poll-mode RoCEv2 RC transport for Apple Silicon built-in 10GbE (`AQC113`, PCI `1d6a:04c0`) interoperating with Linux `libibverbs` HCAs over standard 10G Ethernet switches.

## Layout

- `kext/` — Minimal `arm64e` auxiliary IOKit kext (`AqcDirectRing.kext`, `AqcUCIO.h`, `Makefile`, `Info.plist`) built strictly against public `Kernel.framework/Headers` KPIs, attaching to `IOResources` without disturbing `en0`, plus `aqc_itr_tool.c` for live ring/ITR/filter inspection.
- `rocev2/roce_wire.h` — IBTA Annex A17 RoCEv2 (`UDP/4791`) IPv6/IPv4 BTH/RETH/AETH encoder with ARMv8 hardware IEEE CRC-32 (`__crc32d`) ICRC.
- `rocev2/libaqc_roce.h`, `rocev2/libaqc_roce.c` — Reusable macOS shared library (`libaqc_roce.dylib`, ABI v2) implementing one-sided `RDMA_WRITE`/`RDMA_READ`, bidirectional tensor `send_msg`/`recv_msg`, zero-copy multi-chunk `recv_stream`, non-blocking polls, and async-signal-safe ART row 15 teardown.
- `rocev2/libibv_roce_peer.h`, `rocev2/libibv_roce_peer.c` — Matching Linux `libibverbs` shared library (`libibv_roce_peer.so`, ABI v2) with auto-GID discovery, zero-syscall DRAM-poll RX, and pipelined `IBV_WR_SEND` TX.
- `rocev2/aqc_roce_transport.py` — Pre-allocated Python `ctypes` bindings for `libaqc_roce.dylib` and `libibv_roce_peer.so`.
- `rocev2/zeus_softroce_aqc.c`, `rocev2/run_roce_directring.py` — Sidecar Ring-1 wire latency and pipelined bandwidth benchmark suite.
- `rocev2/zeus_softroce_bpf.c`, `rocev2/zeus_softroce_v4.c`, `rocev2/zeus_softroce_udp.c`, `rocev2/z840_rc_responder.c` — Non-bypass `/dev/bpf`, `SOCK_RAW`, and `SOCK_DGRAM` baselines plus Linux hardware `libibverbs` RC responder.
- `rocev2/bench_tp_sync_10g.py`, `rocev2/tp_sync_worker.py` — Apples-to-apples 10G bidirectional activation-tensor sync benchmark (`64 B`, `5,120 B`, `16,384 B`).
- `rocev2/bench_stream_10g.py`, `rocev2/stream_bench_worker.py` — Apples-to-apples 10G bulk streaming benchmark (`64 KiB` to `64 MiB`).
- `rocev2/bench_roceo1_10g.py` — Odin onboard Broadcom BCM57416 (`roceo1` / `eno1np0`, fw `238.1.169.0`) ↔ Zeus Ring-1 (`en0`) 10G ABI v2 stream & TCP benchmark plus thermal telemetry receipt writer.
- `rocev2/split_qwen_infer.py`, `rocev2/disagg_prefill.py`, `rocev2/disagg_hybrid_prefill.py`, `rocev2/specdec_worker.py` (and `run_*.py`) — Cross-vendor distributed LLM benchmarks (Metal MLX ↔ CUDA MLX / PyTorch, including hybrid GatedDeltaNet + Full-Attention ABI v2 streaming disaggregated prefill).
- `rocev2/bench_rlx_vs_llamacpp_qwen4.py` — Apples-to-apples `Qwen4-35B-A3B-UD-IQ4_XS` (`30 GiB`) + `dflash2` benchmark comparing `llama.cpp` (`llama-server` Metal) vs homegrown `RLX` (`rlx-openai` single-node AR, local DFlash2, Odin R9700 → Zeus M2 Ultra disaggregated prefill over `aqc-softroce` & 10GbE TCP, and remote DFlash2 over `aqc-softroce`).
- `rocev2/download_broadcom_fw.mjs` — Headless Chrome CDP helper to download public Shareable-License Broadcom NetXtreme-E firmware packages (`docs.broadcom.com`) without bypassing logins or CAPTCHAs.
- `bench/udp_lat.c`, `bench/run_step1.py` — Symmetric UDP/4791 RTT baseline.
- `docs/INFERENCE_TRANSPORT_INTEGRATION.md` — Drop-in C ABI v2 & Python integration guide.
- `receipts/` — Captured JSON benchmark receipts.

## Operational Rules

- All runner scripts read hostnames, paths, IPs, and MAC addresses from `AQC_*` environment variables (never hardcode personal credentials or workstation paths).
- Never use private Apple kernel headers, private KPIs, private entitlements, or private syscalls; keep `kext/` strictly on public `Kernel.framework/Headers`.
- Always release AQC113 semaphore `0x03AC` cleanly without reading it back (read-to-lock, write-1-to-unlock) and write non-matching sentinel `(0xFFFFFFFF, 0xFFFFFFFF, 0)` to ART row 15 on close when originally empty.
- All benchmarks record interface, MTU, payload size, sample count, warmup count, and min/p50/p95/p99/max.
