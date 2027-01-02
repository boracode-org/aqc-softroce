# Integrating `aqc-softroce` into Distributed Inference Engines

This document gives another engineer or coding agent everything needed to drop **Apple Silicon AQC113 Ring-1 Poll-Mode SoftRoCE** into a distributed inference or collective runtime (e.g., MLX ↔ PyTorch/ROCm/CUDA, TensorFold, XTL, or llama.cpp) talking to Linux `libibverbs` peers over standard 10GbE.

---

## 1. What You Get Out of the Box

- **Mac side (`rocev2/libaqc_roce.dylib`, ABI v2):** Zero-syscall userspace RoCEv2 RC engine on Apple Silicon's built-in 10GbE (`AQC113`, `en0`) using hardware sidecar **Queue 1**. Supports one-sided `RDMA_WRITE`/`RDMA_READ`, small/medium `send_msg`/`recv_msg`, zero-copy multi-chunk `recv_stream` (directly into caller memory including `MTLBuffer.contents()`), non-blocking `AQC_ERR_AGAIN` polls, and async-signal-safe teardown. macOS `en0` stays 100% live.
- **Linux side (`rocev2/libibv_roce_peer.so`, ABI v2):** Standard `libibverbs` RC QP peer with a 24 MiB registered MR (`8 MiB` inbox + `8 × 2 MiB` pipelined stream outbox), auto-discovery of the live RoCEv2 IPv6 link-local GID (`ibv_peer_find_rocev2_ll_gid`), zero-syscall DRAM-poll RX (`<100 ns` wakeup), and hardware `IBV_WR_SEND` TX.
- **Python bindings (`rocev2/aqc_roce_transport.py`):** Pre-allocated zero-per-call-allocation `ctypes` wrappers (`AqcRoceClient` and `IbvRocePeer`).
- **Measured envelope (live, verified 0 drops):**
  - Wire `64 B` `RDMA_WRITE` RTT (10G): **`15.58 µs` p50 (`7.79 µs` one-way), `15.96 µs` p99**.
  - Wire `1024 B` pipelined `RDMA_WRITE` BW (10G): **`8.963 Gbit/s` payload / `9.821 Gbit/s` wire (`1.094 Mpps`)**.
  - Python bidirectional activation sync (10G, `5,120 B` `bfloat16`): **`69.88 µs` p50 / `74.71 µs` p99** (`7.6x` faster than 10G TCP's `533.8 µs`; 64 TP syncs/token = `4.47 ms` vs `34.16 ms`).
  - Python bidirectional activation sync (10G, `16,384 B` `bfloat16`): **`89.79 µs` p50 / `95.71 µs` p99** (`8.7x` faster than 10G TCP's `780.7 µs`).
  - Real `Qwen3.5-4B-4bit` 16+16 split (Apple M2 Ultra Metal MLX ↔ NVIDIA RTX 4090 CUDA MLX, 48/48 exact tokens): **`86.50 tok/s`** over Ring-1 SoftRoCE vs **`43.70 tok/s`** over TCP (`183.5 µs` vs `823.9 µs` wire p50, even with the 4090's Mellanox port currently at 1G AutoNego).

---

## 2. Build Commands

### macOS (Apple Silicon Mac with `AqcDirectRing.kext` loaded)
```bash
make -C kext
sudo kmutil load -p kext/build/AqcDirectRing.kext

cc -O3 -mcpu=apple-m2 -shared -fPIC -Wall -Wextra \
  -Ikext -framework IOKit -framework CoreFoundation \
  rocev2/libaqc_roce.c -o rocev2/libaqc_roce.dylib
```

Verify the kext is loaded and `en0` is healthy:
```bash
sudo /path/to/aqc-softroce/kext/build/aqc_itr_tool dump
# Expect: AQC113 PCI 1d6a:04c0 ... DMA slab: 4194304 bytes in 1 DART segs
#         RX q=0, 8, 16 active (Queue 1 is free for SoftRoCE)
```

### Linux Peer (Mellanox ConnectX / Broadcom / any RoCEv2 `libibverbs` NIC)
```bash
gcc -O3 -shared -fPIC -Wall -Wextra \
  rocev2/libibv_roce_peer.c -o libibv_roce_peer.so -libverbs
```
*(If a Linux host lacks `libibverbs-dev` headers, compile on any same-arch Linux host with `libibverbs-dev` and copy `libibv_roce_peer.so`; only `libibverbs.so.1` runtime is needed.)*

---

## 3. Control-Plane Handshake Protocol (5 Fields)

Before sending tensors, exchange QP coordinates over your existing TCP/SSH/A2A control channel:

1. **Discover Mac `en0` IPv6 link-local & MAC:**
   ```bash
   ifconfig en0 | awk '/inet6 fe80::/{sub(/%.*/, "", $2); print $2; exit}'
   ifconfig en0 | awk '/ether /{print $2; exit}'
   ```
   Convert IPv6 link-local to 32-char lowercase hex (`socket.inet_pton(AF_INET6, ip6).hex()`).
2. **Prime Linux IPv6 NDP cache** (mandatory before `ibv_modify_qp(..., IBV_QPS_RTR)` — Mellanox resolves the destination MAC from Linux's neighbor table during RTR!):
   ```bash
   ping6 -c 2 -I <linux_roce_iface> <mac_fe80_ip6>
   ```
3. **Linux peer calls `ibv_peer_open(dev_name, gid_idx, 1024)`** (use the RoCEv2 IPv6 link-local GID index from `show_gids`, e.g. `gid_idx=1` on `rocep4s0f1` or `gid_idx=3` on `mlx5_2`) and sends 5 values to Mac:
   - `remote_qpn`, `remote_psn`, `remote_rkey`, `remote_vaddr`, `remote_gid_hex` (+ Linux interface MAC & `fe80::` IPv6).
4. **Mac picks any 24-bit `local_qpn` and `local_psn`** (e.g. `0x16601`, `0x4000`), sends `(local_qpn, local_psn, mac_gid_hex)` to Linux.
5. **Linux calls `ibv_peer_connect(local_qpn, local_psn, mac_gid_hex)`** (`INIT → RTR → RTS`), then **Mac calls `aqc_roce_open(...)`**. Both sides are now armed!

---

## 4. C ABI v2 Reference (`rocev2/libaqc_roce.h` & `rocev2/libibv_roce_peer.h`)

### Versioning, MTU, Auto-GID, and Emergency Teardown
```c
uint32_t aqc_roce_abi_version(void);           // returns 2
uint32_t ibv_peer_abi_version(void);           // returns 2
int      aqc_roce_set_mtu(aqc_roce_ctx_t *ctx, uint32_t mtu_bytes); // 1024, 2048, or 4096
int      ibv_peer_find_rocev2_ll_gid(const char *dev_name);         // pass gid_idx=-1 to auto-select
void     aqc_roce_emergency_close_all(void);   // async-signal-safe raw MMIO teardown (registered via atexit)
```

### Two-Sided Tensor Messaging & Pipelined Bulk Streaming
```c
// Mac -> Linux (<= 64 KiB fires in ONE pipelined TX doorbell; > 64 KiB up to 7 MiB uses sliding-window RDMA_WRITE)
int aqc_roce_send_msg(aqc_roce_ctx_t *ctx, uint64_t seq, uint32_t tag, const void *buf, uint32_t len);

// Linux -> Mac small/medium (up to 7 MiB); timeout_ms == 0 returns AQC_ERR_AGAIN (-11) if empty
int aqc_roce_recv_msg(aqc_roce_ctx_t *ctx, uint64_t expected_seq, uint32_t *out_tag,
                      void *buf, uint32_t max_len, uint32_t timeout_ms);

// Linux -> Mac arbitrary-length bulk stream (> 7 MiB, zero-copy into caller dst_buf / MTLBuffer.contents())
int     ibv_peer_send_stream(ibv_roce_peer_t *p, uint64_t seq, uint32_t tag, const void *src_buf, uint64_t total_len);
int64_t aqc_roce_recv_stream(aqc_roce_ctx_t *ctx, uint64_t expected_seq, uint32_t *out_tag,
                             void *dst_buf, uint64_t max_len, uint32_t timeout_ms);
```

### Stable Negative Error Codes
- `AQC_ERR_IO (-5)`, `AQC_ERR_AGAIN (-11)`, `AQC_ERR_PARAM (-22)`, `AQC_ERR_PROTO (-71)`, `AQC_ERR_OVERFLOW (-75)`, `AQC_ERR_TIMEOUT (-110)`.

### Thread-Safety & Inbox Contracts
- A single `aqc_roce_ctx_t *` is **not** internally mutexed (RX emits RC ACKs/NAKs on the sidecar TX ring). Guard shared contexts with an external mutex.
- `aqc_roce_send_msg` writes into a single Linux inbox slot (`remote_vaddr + 0x00`); wait for the peer turn/ACK before issuing another consecutive `aqc_roce_send_msg`.

### One-Sided RDMA Verbs (For Direct Ring-Buffer / KV-Cache / Parameter Access)
```c
// Arbitrary-length RC RDMA_WRITE (configured MTU chunking, sliding window win=128, hardware ACK verified)
int aqc_roce_write(aqc_roce_ctx_t *ctx, uint64_t remote_off, const void *buf, uint32_t len);

// Arbitrary-length RC RDMA_READ (configured MTU chunking)
int aqc_roce_read(aqc_roce_ctx_t *ctx, uint64_t remote_off, void *buf, uint32_t len);
```

### Wire Memory Layout inside Linux `ibv_mr` (24 MiB)
| Offset | Size | Purpose |
|---|---:|---|
| `0x000000` | `64 B` | `aqc_msg_hdr_t { uint64_t seq; uint32_t nbytes; uint32_t tag; }` — Mac writes this last; Linux spins on `hdr->seq` with `__ATOMIC_ACQUIRE`. |
| `0x000040` | `~7 MiB` | Inbound payload buffer (Mac → Linux `RDMA_WRITE_ONLY` destination). |
| `0x800000` | `16 MiB` | Outbound payload ring (`8 × 2 MiB` slots) for Linux → Mac `IBV_WR_SEND` (`ibv_peer_send_msg` / `ibv_peer_send_stream`). |

---

## 5. Minimal Python Integration Example (MLX `bfloat16` Tensor Exchange)

```python
import mlx.core as mx
import numpy as np
from aqc_roce_transport import AqcRoceClient  # on Mac (sudo required)

# Send a bfloat16 activation tensor bit-for-bit without float32 upcast:
raw = np.asarray(hidden_bf16.view(mx.uint16)).tobytes()
client.send_msg(seq=step, tag=1, data=raw)

# Receive peer reply (token ID or next activation tensor):
tag, reply_bytes = client.recv_msg(expected_seq=step, max_len=65536, timeout_ms=15000)
```

On the Linux side (`IbvRocePeer`, no `sudo` required):
```python
from aqc_roce_transport import IbvRocePeer

tag, raw = peer.recv_msg(expected_seq=step)
h = mx.array(np.frombuffer(raw, dtype=np.uint16)).view(mx.bfloat16).reshape(1, seq_len, hidden)
# ... run GPU layers on CUDA/ROCm ...
peer.send_msg(seq=step, tag=1, data=reply_bytes)
```

---

## 6. Critical Operational Rules & Gotchas

1. **Always call `aqc_roce_close(ctx)` (or use `with AqcRoceClient(...)`) on exit:**
   `aqc_roce_open` saves AQC113 ART row 15 (`0x140F0..0x140F8`) and `aqc_roce_close` restores it cleanly. Never zero ART row 15 (`0/0/0`), as that installs a wildcard `ACTION_DROP` ahead of Apple's `en0` rows 16–26.
2. **One process owns Ring 1 at a time:** Sidecar Queue 1 + L4 filter #3 (`UDP dst 4791`) are process-exclusive on the Mac. If you need multiple logical streams/ranks on the Mac, multiplex them over one `AqcRoceClient` (or assign Queue 2 + L4 filter #4 + ART row 14 for a second concurrent QP).
3. **Keep `keep_l0_ns=9000` enabled:** Apple Silicon enables PCIe ASPM L1 (`pci-aspm-default = 2`) on `lan-10gb@0`. Without the 9 µs posted MMIO keepalive to `0x5A44`, idle RTT jumps by a fixed `+40.0 µs`.
4. **Pre-allocate RX buffers in Python:** Never call `ctypes.create_string_buffer(N)` per token (`aqc_roce_transport.py` already pre-allocates one reusable scratch buffer).
5. **MTU is 1024 B RoCEv2 (fits standard 1500 B Ethernet MTU):** Works across any L2 Ethernet switch without jumbo frames. For 4096 B RoCEv2 MTU, enable MTU 9000 end-to-end on Mac `en0`, the switch ports, and the Linux NIC, and raise `AQC_MTU` to `4096u`.
6. **1G vs 10G passive DAC pitfall on RTL9300 switches:** A 25G passive DAC (`SFP-H25G-CU2M`) plugged into an `AutoNego` 10G SFP+ port on Realtek RTL9300 switches (e.g. Hyanet S7008F) negotiates **1G** until pinned (`speed full-10000` + `dac 300cm enable`). Check `ethtool <iface> | grep Speed` on Linux before trusting bandwidth numbers.
7. **Monotonic `seq` numbers:** Start `seq = 1` and increment by `1` on every `send_msg`/`recv_msg` pair (`seq = 0` is the initial zeroed MR sentinel).
8. **Hardware CRC32C:** Always compile `libaqc_roce.c` with `-mcpu=apple-m2` (or `-march=armv8-a+crc`) so `ROCE_HW_CRC32=1` uses ARMv8 `__crc32d` instructions (~10x faster than scalar CRC32).
