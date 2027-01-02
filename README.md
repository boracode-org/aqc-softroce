# aqc-softroce — Poll-Mode RoCEv2 RDMA on Apple Silicon's Built-in 10GbE (`AQC113`)

Zero-syscall, poll-mode userspace **RoCEv2 RC (Reliable Connection)** RDMA directly on the Mac Studio M2 Ultra's built-in 10GbE NIC (**Apple/Marvell AQC113**, `pci1d6a,4c0`, `en0`), interoperating with standard Linux `libibverbs` hardware HCAs (Mellanox ConnectX-4 Lx) across a commodity 10G managed switch (Hyanet S7008F / Realtek RTL9300) **while keeping macOS `en0` 100% live**.

## Headline Measured Results

All benchmarks run live across an Apple Mac Studio M2 Ultra (`en0` AQC113, macOS arm64e) ↔ Hyanet S7008F 10G switch ↔ Linux Mellanox ConnectX-4 Lx (`libibverbs` RC QPs, MTU 1500 / RoCEv2 1024 B payload, exact remote RAM FNV-1a verification, 0 drops / 0 mismatches):

### 1. Wire-Level RoCEv2 RC Microbenchmarks (10GbE, M2 Ultra `en0` ↔ ConnectX-4 Lx)

| Transport on Mac Studio `en0` | 64 B `RDMA_WRITE` RTT (`min / p50 / p99`) | 64 B One-Way (`p50`) | 64 B `RDMA_READ` RTT (`min / p50`) | 1024 B Pipelined `RDMA_WRITE` BW |
|---|---:|---:|---:|---:|
| `/dev/bpf` IPv6 (`zeus_softroce_bpf.c`) | `76.6 / 130.4 / 180.6 µs` | `65.2 µs` | `103.8 / 128.3 µs` | `1.152 Gbit/s` (`140 kpps`) |
| `SOCK_RAW` IPv4 (`zeus_softroce_v4.c`) | `92.0 / 137.0 / 183.0 µs` | `68.5 µs` | `95.0 / 163.0 µs` | `1.092 Gbit/s` payload / `1.176 Gbit/s` wire |
| **`AqcDirectRing` Ring-1 Poll-Mode (`zeus_softroce_aqc.c`)** | **`14.46 / 15.58 / 15.96 µs`** | **`7.79 µs`** | **`14.92 / 16.04 µs`** | **`8.963 Gbit/s` payload / `9.821 Gbit/s` wire (`1.094 Mpps`)** |

- **99.96% of 10GbE physical line rate** at 1024 B RoCEv2 payload (`9.821 Gbit/s` Ethernet wire rate out of `9.825 Gbit/s` theoretical ceiling after 20 B preamble + IFG).
- **8.4x lower median RTT** and **11.3x lower `p99` RTT** than `/dev/bpf`.
- **256 B** `RDMA_WRITE`: `15.33 / 16.42 / 16.83 µs` (`8.21 µs` one-way); **1024 B** `RDMA_WRITE`: `18.29 / 19.33 / 19.79 µs` (`9.67 µs` one-way).

### 2. Bidirectional Activation-Tensor Sync & Pipelined Bulk Stream (10G RoCE ABI v2 vs 10G TCP)

End-to-end apples-to-apples over the same 10GbE path (`zeus` AQC113 `en0` ↔ S7008F ↔ `z840` `mlx5_2` `ens5f1np1`, L2 MTU 1500, SHA-256 verified):

| Regime / Payload | Ring-1 SoftRoCE ABI v2 (`1024 B` RoCE MTU) | 10G `TCP_NODELAY` (`1428 B` IPv6 MSS) | Speedup / Notes |
|---|---:|---:|---|
| `64 B` bidir sync (`tp_sync_10g`) | **`63.83 / 64.50 µs`** (`p50/p99`) | `393.67 / 528.46 µs` | **`6.2x / 8.2x`** (`4.09 ms` vs `25.20 ms` / 64 syncs) |
| `5,120 B` (`[1, 2560]` `bf16`) | **`69.88 / 74.71 µs`** | `533.75 / 711.46 µs` | **`7.6x / 9.5x`** (`4.47 ms` vs `34.16 ms` / 64 syncs) |
| `16,384 B` (`[1, 8192]` `bf16`) | **`89.79 / 95.71 µs`** | `780.71 / 1,026.54 µs` | **`8.7x / 10.7x`** (`5.75 ms` vs `49.97 ms` / 64 syncs) |
| `64 KiB` bulk stream (`bench_stream_10g`) | **`0.117 ms`** (`4.496 Gbit/s`) | `0.577 ms` (`0.909 Gbit/s`) | **`4.93x` faster** |
| `1.5 MiB` `taps_preseed` stream | **`1.601 ms`** (`7.860 Gbit/s`) | `1.875 ms` (`6.712 Gbit/s`) | **`1.17x` faster** |
| `22 MiB` / `32 MiB` / `64 MiB` KV stream | **`20.66 / 30.01 / 59.63 ms` (`9.003 Gbit/s`)** | `20.08 / 29.17 / 58.04 ms` (`9.250 Gbit/s`) | **100% of RoCE MTU-1024 ceiling**, `±0.01 ms` jitter, zero-copy into caller `dst_buf` (`MTLBuffer.contents()`) |

*(At L2 MTU 1500, IBTA RoCEv2 payload MTU is 1024 B = `89.67%` wire efficiency vs TCP's 1428 B IPv6 MSS = `93.82%`. ABI v2 supports `aqc_roce_set_mtu(ctx, 4096)` for MTU 9000 jumbo frames, lifting RoCEv2 efficiency to `97.2%`.)*

### 3. Split-LLM Distributed Inference: Apple M2 Ultra (Metal MLX) ↔ NVIDIA RTX 4090 (CUDA MLX)

Real 32-layer **`Qwen3.5-4B-4bit`** split 16 layers on Apple M2 Ultra (Metal MLX) + 16 layers on NVIDIA RTX 4090 (CUDA MLX), generating 48 greedy tokens:

| Configuration | Decode Speed | Decode `p50` | Wire Latency (`p50 / p95`) | Token Parity vs Single Node |
|---|---:|---:|---:|---:|
| Single-node M2 Ultra (all 32 layers) | `122.29 tok/s` | `8.12 ms/tok` | — | reference (`48/48`) |
| **Split 16+16 over Ring-1 SoftRoCE** *(peer CX-4 Lx at 1G AutoNego)* | **`86.50 tok/s`** | **`11.13 ms/tok`** (`4.41 ms` Mac + `6.52 ms` 4090) | **`183.5 / 189.5 µs`** (1.6% of step) | **`48/48` exact match** |
| Split 16+16 over `TCP_NODELAY` *(peer on 10G NIC)* | `43.70 tok/s` | `23.55 ms/tok` | `823.9 / 1,015.4 µs` | `48/48` exact match |

Even with the RTX 4090 host's Mellanox port currently linked at 1G (`AutoNego` on a 25G passive DAC), Ring-1 SoftRoCE delivered **1.98x higher decode throughput** (`86.50` vs `43.70 tok/s`) and **4.5x lower wire latency** than 10G TCP across the same switch. Note: for a 4B model that already fits on a single M2 Ultra, single-node decode (`122.29 tok/s`) remains faster than batch=1 sequential pipeline parallelism because one GPU idles while the other runs.

### 4. Hybrid & Dense Disaggregated Prefill + Distributed SpecDec (Honest Uplift Envelope)

- **Hybrid GatedDeltaNet + Full-Attention Disaggregated Prefill (`Qwen3.5-4B` BF16, `8.8 GiB`, 24 GDN + 8 Full-Attention layers, Odin RTX 4090 PyTorch CUDA → Zeus M2 Ultra Metal MLX decode, `n = 1024..8192`):**
  - Packs all 24 GDN states (`conv_state` + transposed `recurrent_state` in `bf16`, constant `25.1 MiB` at any prompt length) + 8 per-head `int8` full-attention KV layers into one contiguous GPU buffer and streams the entire `43–161 MiB` snapshot in a single ABI v2 `ibv_peer_send_stream` → `aqc_roce_recv_stream` call:
  - **Over real hardware RoCEv2 ABI v2 (even with Odin's Mellanox port capped at 1G AutoNego, `0.908 Gbit/s` = 99.8% of 1G RoCE ceiling):** **`2.64x` TTFT speedup over single-node M2 Ultra** at `n=8192` (`2,328.4 ms` vs `6,152.2 ms`, **`32/32` exact tokens**), `2.12x` at `n=4096` (`1,340.1 ms` vs `2,842.1 ms`), `1.84x` at `n=2048` (`755.4 ms` vs `1,392.2 ms`, `32/32` exact), `1.27x` at `n=1024` (`557.4 ms` vs `706.8 ms`, `32/32` exact).
  - **Over 10GbE (`eno1np0` `9.16–9.18 Gbit/s`, matching Ring-1 SoftRoCE ABI v2's `9.003 Gbit/s` 10GbE ceiling):** **`6.07x` TTFT speedup over single-node M2 Ultra** at `n=8192` (`1,013.5 ms` vs `6,152.2 ms`, `wire = 140.2 ms`, `pack = 50.8 ms`, `load = 28.6 ms`, **`32/32` exact tokens**), `4.87x` at `n=4096` (`583.8 ms` vs `2,842.1 ms`), and `5.11x` at `n=2048` (`272.7 ms` vs `1,392.2 ms`, `32/32` exact).
- **Dense Transformer Disaggregated Prefill (`Qwen3-1.7B` BF16, `n=4096`, `32/32` exact tokens):**
  - Over 10GbE (`int8` per-head KV quantization, `9.17 Gbit/s`): **`1.29x` TTFT uplift over single-node Zeus** (`939.8 ms` vs `1,216.1 ms`; `1.21x` at `n=1024`; `1.18x` at `n=2048`).
- **Distributed SpecDec (`Qwen3-1.7B` BF16 target on Zeus ↔ `Qwen3-1.7B-4bit` drafter on Odin, `K=6`):**
  - Ring-1 SoftRoCE cut per-round wire latency **`3.7x`** vs TCP (`140.0 µs` vs `524.3 µs`), but drafting a 1.7B target (`8.0 ms/tok`) with a 1.7B-4bit `mlx-cuda` drafter (`5.45 ms/tok`) gives `t_draft / t_target = 0.68` — below SpecDec break-even (`77.3 tok/s` vs `124.9 tok/s` single-node). Real SpecDec single-node uplift requires a large pure-attention target paired with a native CUDA-graph drafter (`t_draft / t_target < 0.15`).

### 5. Unlocked Onboard 10G Broadcom `BCM957416N4160C` (`roceo1`, fw `238.1.169.0`) & RTT Fixes

Odin's onboard 10GBASE-T Broadcom `BCM57416` (`eno1np0` / `roceo1`, `14e4:16d8`, `BCM957416N4160C`) shipped with 2021 firmware (`221.0.113.0`) that rejected `bnxt_re` `ibv_reg_mr` with `QPLIB: cmdq[0xe]=0xf status 0x3` on Linux `6.17`. After saving a full NVM rollback backup and stepping through Broadcom's public Shareable-License packages **`221.0.113.0 → 228.1.111.0 → 238.1.169.0`** (`fw.roce 238.1.168.0`), `ibv_rc_pingpong -d roceo1 -g 3` passed at **`4,542.59 Mbit/s` (`14.43 µs/iter`, `0` `QPLIB` errors)** and passive thermals stayed steady at **`71–73 °C` MAC / `77–79 °C` PHY (`Device Health: Good`)**.

Three transport fixes landed in `libaqc_roce.c` and `libibv_roce_peer.c` to make Broadcom `bnxt_re` and `rlx-openai` run cleanly over a stock flow-control-none 10G switch:

1. **TX Go-Back-N PSN/RNR NAK recovery + AIMD (`libaqc_roce.c`):** `aqc_roce_write` previously returned `AQC_ERR_PROTO` on the first `0x60` PSN NAK from `bnxt_re`. It now rewinds to the NAKed PSN, throttles the window down to a floor of 16, and recovers back up to 96 on clean ACKs.
2. **ASPM L1 `keep_l0_ns` clamp (`libaqc_roce.c`):** Default `keep_l0_ns=9000` let the first poke fire past Apple Silicon's `~9 µs` PCIe ASPM L1 idle cliff in `recv_msg`/`recv_stream`. Clamping to `5000 ns` (`4000 ns` first poke, cap `200`) eliminated the `+40 µs` step.
3. **`IBV_SEND_INLINE` + async 8-slot outbox (`libibv_roce_peer.c`):** Eliminated blocking `ibv_poll_cq` waits for the peer's RC ACK inside `ibv_peer_send_msg` and added `IBV_SEND_INLINE` (`256 B` cap with graceful fallback to `0`).

Measured live between **Odin `roceo1` (`238.1.169.0`) ↔ Zeus `en0` (AQC113 Ring 1)** ([`docs/roceo1_10g_rocev2_receipt.json`](docs/roceo1_10g_rocev2_receipt.json), `0.0%` `zeus en0` loss, exact SHA-256 parity):

| Metric | Before RTT Fix | After Fix (RoCEv2 `roceo1`) | 10G `TCP_NODELAY` | Notes |
|---|---:|---:|---:|---|
| `rlx-openai` 64 B RTT (`p50 / p99`) | `62.0 / 64.9 µs` | **`27.58 / 36.21 µs`** (`13.79 µs` 1-way) | — | **`2.25x` lower** RTT, zero Rust rebuild |
| `rlx-openai` `64 MiB` RDMA bench (`en0 → roceo1`) | `6.526 Gbit/s` | **`6.568 Gbit/s`** (`6.614` max) | — | `checksum_ok=true`, `fallback_count=0`, `5.797 Gbit/s` reverse |
| `64 KiB` bulk stream (`bench_roceo1_10g.py`) | `0.118 ms` (`4.46 Gbit/s`) | **`0.097 ms` (`5.419 Gbit/s`)** | `0.479 ms` (`1.094 Gbit/s`) | **`4.94x` faster** than 10G TCP |
| `1.5 MiB` `taps_preseed` stream | `1.465 ms` | **`1.470 ms` (`8.558 Gbit/s`)** | `1.705 ms` (`7.381 Gbit/s`) | **`1.16x` faster** |
| `64 MiB` / 2-stage `RLXSNAP2` stream | — | **`59.46 ms` (`9.029 Gbit/s`) / `31.38 ms` (`8.957 Gbit/s`)** | `58.09 ms` (`9.242 Gbit/s`) | `99.3%` of MTU-1024 RoCE ceiling |

### 6. Homegrown `RLX` vs `llama.cpp` on `Qwen4-35B-A3B-UD-IQ4_XS` (`30 GiB`) + `dflash2` (`754 MiB`)

Benchmarked across `p=1024 / 1536 / 3072` (`834 / 1,214 / 2,357` actual prompt tokens, 64 greedy tokens, 3 warm trials per cell, `--cap 4096 --qsa-long-ctx --prefill-chunk 128`, [`docs/rlx_vs_llamacpp_qwen4_receipt.json`](docs/rlx_vs_llamacpp_qwen4_receipt.json)):

| Engine / Mode | `p=834` Decode (TTFT) | `p=1214` Decode (TTFT) | `p=2357` Decode (TTFT) | Greedy SHA-256 Parity |
|---|---:|---:|---:|---|
| `llama.cpp` (`llama-server` b12649 & b12898 `a3f7cb2b9`) | *fails to load* | *fails to load* | *fails to load* | `unknown pre-tokenizer type: 'qwen4'` |
| `RLX` single-node AR (Zeus M2 Ultra Metal) | `34.79 tok/s` (`3.73 s`) | `34.00 tok/s` (`5.35 s`) | `32.12 tok/s` (`10.36 s`) | ref (`5b4c2a31`, `5d5470f8`, `aa216565`) |
| `RLX` local DFlash2 (Zeus M2 Ultra Metal) | `40.69 tok/s` (`3.80 s`) | `38.34 tok/s` (`5.30 s`) | `40.11 tok/s` (`10.22 s`) | **3/3 exact match** (`+13%` to `+25%` vs AR) |
| **`RLX` remote DFlash2 (Odin R9700 drafter ↔ Zeus M2 Ultra, 10G `roceo1` `aqc-softroce`)** | **`56.02 tok/s`** (`3.81 s`) | **`55.12 tok/s`** (`5.32 s`) | **`53.49 tok/s`** (`10.30 s`) | **3/3 exact match** (**`+61%` to `+67%` vs AR**, **`+33%` to `+44%` vs local DFlash2**) |

- `rlx-openai` profiler logged **`6.45–6.93 Gbit/s`** effective end-to-end tap transfers over 10G `roceo1` (`18.37 MB` in `21.24 ms`, `26.15 MB` in `30.18 ms`, `43.23 MB` in `53.64 ms`).
- **Disaggregated P/D note:** `pd_aqc` / `pd_tcp` on `qwen4exp --prefill-only` currently fail session export in `rlx-openai` (`push.rs:1789`: `no active or parked session snapshot available to export`), recorded verbatim in the receipt.

---

## How It Works

```
  macOS Userspace (libaqc_roce.dylib / Python MLX)
        │  1) Build L2+IPv6+UDP/4791+RoCEv2 BTH/RETH + ARM64 __crc32d ICRC
        │  2) Write descriptor into 4 MiB DART-mapped DMA slab
        │  3) Single BAR0 MMIO doorbell write (TX Queue 1: 0x7C50)
        │  4) One-shot posted MWr at +9 µs to 0x5A44 -> prevents PCIe ASPM L1!
        ▼
  Apple AQC113 (pci1d6a,4c0) — Sidecar Queue 1 (Apple en0 owns Queues 0, 8, 16)
        │  L4 Filter #3 (dst UDP 4791 -> tag 2) + ART Row 15 -> RX Queue 1
        │  All other traffic continues uninterrupted on Apple's en0 Queue 0
        ▼
  10G Ethernet Switch (standard L2/L3 switch — no DCB/PFC/custom firmware needed)
        ▼
  Linux Hardware HCA (Mellanox ConnectX-4 Lx / libibverbs RC QP)
        │  Inbound RDMA_WRITE DMAs payload + 16 B doorbell directly into ibv_mr
        │  Linux peer polls local DRAM (~100 ns wakeup), replies via IBV_WR_SEND
        ▼
  Back to AQC113 RX Queue 1 -> userspace zero-syscall poll on wb->status
```

### Key Hardware Findings That Made This Possible

1. **Sidecar Ring 1 beats replacing Apple's driver:** `AppleEthernetAquantiaAqtion113` has `OSBundleRequired=Root` + `IOMatchedAtBoot=Yes` inside the immutable Boot Kernel Collection and refuses runtime stop (`kOSKextReturnStopError`). `AqcDirectRing.kext` attaches to `IOResources`, maps BAR0 + a contiguous 4 MiB DART IOMMU slab (`IOMapper::copyMapperForDevice`), and borrows unused Queue 1 without touching `en0`.
2. **The 40 µs PCIe ASPM L1 trap:** Apple Silicon sets `pci-aspm-default = 2` on `lan-10gb@0`. During a 10–15 µs wire RTT, the PCIe link drops into L1 and adds a rigid **40.0 µs** wake penalty (`p50 = 55.4 µs` vs `min = 15.5 µs`). Sending a tiny fire-and-forget posted MMIO write to unused Ring-1 RX ITR (`0x5A44 = 0`) every `9 µs` during RX wait keeps the link in L0 with zero bus stall and drops `p50` to **`15.58 µs` (`p99 = 15.96 µs`)**.
3. **ART Row 15 teardown trap:** On clean macOS `en0`, ART row 15 (`0x140F0..0x140F8`) reads `(0, 0, 0)` (unused), so committing `(0, 0, 0)` via `0x03AC` on close installs a wildcard `ACTION_DROP` rule ahead of Apple's rows 16–26 and blackholes `en0`. `libaqc_roce` disables L4 filter #3 first and writes a non-matching sentinel `(0xFFFFFFFF, 0xFFFFFFFF, 0)` whenever row 15 was originally empty.
4. **Hardware ring-head persistence:** AQC113 retains `RDM_DESCDHD` (`0x5B2C`) and `TDM_DESCDHD` (`0x7C4C`) across disable/enable on sidecar rings. Software initializes `rx_head` and `tx_tail` from the live hardware heads on every open.

---

## Repository Layout

- **[kext/AqcDirectRing.cpp](kext/AqcDirectRing.cpp)** & **[kext/AqcUCIO.h](kext/AqcUCIO.h)** — Minimal `arm64e` sidecar IOKit kext (public `Kernel.framework/Headers` KPIs only) exposing BAR0 MMIO + 4 MiB DART-mapped DMA slab (`AqcDirectRing`).
- **[kext/aqc_itr_tool.c](kext/aqc_itr_tool.c)** — Live AQC113 ring, ITR, L4 filter, and register inspection tool.
- **[rocev2/roce_wire.h](rocev2/roce_wire.h)** — RoCEv2 (IBTA Annex A17) packet encoder/decoder + ARMv8 hardware `__crc32d` ICRC.
- **[rocev2/libaqc_roce.h](rocev2/libaqc_roce.h)** & **[rocev2/libaqc_roce.c](rocev2/libaqc_roce.c)** — Reusable macOS shared library (`libaqc_roce.dylib`) implementing one-sided `RDMA_WRITE`/`RDMA_READ` and bidirectional tensor `send_msg`/`recv_msg`.
- **[rocev2/libibv_roce_peer.c](rocev2/libibv_roce_peer.c)** — Matching Linux `libibverbs` shared library (`libibv_roce_peer.so`) with zero-syscall DRAM-poll RX and `IBV_WR_SEND` TX.
- **[rocev2/aqc_roce_transport.py](rocev2/aqc_roce_transport.py)** — Zero-allocation Python `ctypes` bindings for both ends.
- **[rocev2/zeus_softroce_aqc.c](rocev2/zeus_softroce_aqc.c)** & **[rocev2/run_roce_directring.py](rocev2/run_roce_directring.py)** — Wire-level latency & line-rate bandwidth benchmark suite.
- **[rocev2/split_qwen_infer.py](rocev2/split_qwen_infer.py)** & **[rocev2/run_split_infer.py](rocev2/run_split_infer.py)** — Split-LLM distributed inference demo (Apple Silicon MLX ↔ NVIDIA CUDA MLX).
- **[docs/INFERENCE_TRANSPORT_INTEGRATION.md](docs/INFERENCE_TRANSPORT_INTEGRATION.md)** — Drop-in integration guide for distributed inference engines and agents.

## Integration Guide for Inference Engines

See **[docs/INFERENCE_TRANSPORT_INTEGRATION.md](docs/INFERENCE_TRANSPORT_INTEGRATION.md)** for the complete C ABI, Python `ctypes` API, QP handshake protocol, memory layout, and copy-pasteable integration example.

## Requirements & Security Notes

- **macOS side:** Apple Silicon Mac with built-in AQC113 10GbE (`pci1d6a,4c0`), Reduced Security enabled in macOS Recovery to load a user-approved auxiliary kext (`kmutil load`), and root privileges (`sudo`) for processes opening the `AqcDirectRing` user client.
- **Linux side:** Any `libibverbs`-capable RoCEv2 NIC (tested with Mellanox ConnectX-4 Lx `mlx5`). No root required on Linux once `ulimit -l unlimited` is set.
- **Network:** Standard L2 Ethernet reachability between the Mac's `en0` IPv6 link-local (`fe80::`) and the Linux HCA's RoCEv2 IPv6 link-local GID. No custom switch firmware, PFC, or ECN required for single-flow RC inference/benchmarking.

## License, Clean-Room Provenance & Trademarks

- **License:** [MIT License](LICENSE).
- **Clean-room provenance:** All source code in this repository is original work implementing the public IBTA InfiniBand / RoCEv2 Annex A17 wire protocol and interacting with the Marvell/Aquantia AQC113 Ethernet controller registers (`PCI 1d6a:04c0`). No Apple source code, Apple binaries, SDK headers, or private APIs/entitlements are distributed or used; `AqcDirectRing.kext` compiles strictly against Apple's public `Kernel.framework/Headers` and links only public macOS KPIs (`IOPCIFamily`, `bsd`, `iokit`, `libkern`, `mach`). Users build and load it locally on hardware they own via Apple's documented Recovery Reduced Security and `kmutil` approval workflow.
- **Trademarks:** This is an independent open-source project and is not affiliated with, endorsed by, or sponsored by Apple Inc., Marvell Technology, or NVIDIA Corporation. Apple, Mac Studio, macOS, Apple Silicon, and Metal are trademarks of Apple Inc.; Marvell and Aquantia are trademarks of Marvell; NVIDIA, Mellanox, and ConnectX are trademarks of NVIDIA Corporation; InfiniBand and RoCE are trademarks of the InfiniBand Trade Association.
