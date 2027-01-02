// Reusable zero-syscall poll-mode RoCEv2 RC transport library for Apple Silicon AQC113 (en0).
// Uses AqcDirectRing.kext sidecar Ring q (default 1) + L4 UDP/4791 hardware steering so macOS en0 stays 100% live.
//
// Thread-safety contract:
//   A single `aqc_roce_ctx_t *` is NOT internally mutexed (TX and RX share `tx_tail` because
//   RX emits RC_ACKNOWLEDGE / NAK packets on the sidecar TX ring). Callers sharing one context
//   across threads MUST guard calls with an external Mutex.
#ifndef AQC_LIBAQC_ROCE_H
#define AQC_LIBAQC_ROCE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AQC_ROCE_ABI_VERSION   2u

// Stable negative return codes (matching POSIX errno magnitudes where applicable)
#define AQC_ERR_IO             (-5)    // hardware / IOKit / verbs failure
#define AQC_ERR_AGAIN          (-11)   // non-blocking poll (timeout_ms == 0): RX ring empty
#define AQC_ERR_PARAM          (-22)   // invalid argument or payload size limit
#define AQC_ERR_PROTO          (-71)   // malformed header, unexpected opcode, or remote NAK
#define AQC_ERR_OVERFLOW       (-75)   // incoming message/stream exceeds caller max_len
#define AQC_ERR_TIMEOUT        (-110)  // deadline expired waiting for message/ACK

// Wire header placed at remote_vaddr + 0x00 (for Zeus->Linux RDMA_WRITE_ONLY doorbell)
// and at byte 0 of Linux->Zeus IBV_WR_SEND small messages (`aqc_roce_recv_msg`).
typedef struct __attribute__((packed)) {
    uint64_t seq;
    uint32_t nbytes;
    uint32_t tag;
} aqc_msg_hdr_t;

// Wire header placed at byte 0 of chunk 0 for multi-chunk bulk streams
// (`ibv_peer_send_stream` -> `aqc_roce_recv_stream`, arbitrary >7 MiB payloads).
#define AQC_STREAM_MAGIC       0x5354524Du // "STRM"
typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint32_t tag;
    uint64_t seq;
    uint64_t total_len;
} aqc_stream_hdr_t;

#define AQC_MSG_INBOX_HDR_OFF  0x000000ULL
#define AQC_MSG_INBOX_DATA_OFF 0x000040ULL
#define AQC_MSG_MAX_PAYLOAD    (7u * 1024u * 1024u)

typedef struct aqc_roce_ctx aqc_roce_ctx_t;

// Returns AQC_ROCE_ABI_VERSION (2) for runtime dlopen/dlsym compatibility checks.
uint32_t aqc_roce_abi_version(void);

// Async-signal-safe, idempotent emergency teardown of all open sidecar rings on this process.
// Disables L4 filter #3, installs the non-matching ART row 15 sentinel, and disables TX/RX Ring q
// via direct MMIO writes (zero heap/IOKit calls) so macOS en0 stays live on SIGTERM/SIGINT.
void aqc_roce_emergency_close_all(void);

// Open AqcDirectRing sidecar Ring q and initialize RC QP state (default RoCE MTU = 1024 B).
// keep_l0_ns: posted-write delay in ns to keep Apple PCIe ASPM out of L1 (recommended: 9000; 0 disables).
aqc_roce_ctx_t *aqc_roce_open(
    uint32_t sidecar_q,
    const char *src_mac,
    const char *dst_mac,
    const char *local_ip6,
    const char *peer_ip6,
    uint32_t local_qpn,
    uint32_t local_psn,
    uint32_t remote_qpn,
    uint32_t remote_psn,
    uint32_t remote_rkey,
    uint64_t remote_vaddr,
    uint64_t keep_l0_ns
);

// Override RoCEv2 payload MTU (1024, 2048, or 4096 bytes; requires matching switch/NIC L2 MTU).
// Returns 0 on success, AQC_ERR_PARAM on unsupported value.
int aqc_roce_set_mtu(aqc_roce_ctx_t *ctx, uint32_t mtu_bytes);

// One-sided RC RDMA_WRITE of arbitrary length (chunked at configured MTU, pipelined sliding window).
// Returns 0 on success (hardware ACK verified), negative AQC_ERR_* on error/timeout.
int aqc_roce_write(aqc_roce_ctx_t *ctx, uint64_t remote_off, const void *buf, uint32_t len);

// One-sided RC RDMA_READ of arbitrary length (chunked at configured MTU) into buf.
// Returns 0 on success, negative AQC_ERR_* on error/timeout.
int aqc_roce_read(aqc_roce_ctx_t *ctx, uint64_t remote_off, void *buf, uint32_t len);

// High-level Zeus -> Linux message push (up to AQC_MSG_MAX_PAYLOAD = 7 MiB):
//   1) Pipelined RDMA_WRITE of `buf[0..len)` to remote_vaddr + AQC_MSG_INBOX_DATA_OFF
//   2) Single RDMA_WRITE of 16-byte aqc_msg_hdr_t{seq, len, tag} to remote_vaddr + AQC_MSG_INBOX_HDR_OFF
// Returns 0 on success, negative AQC_ERR_* on error.
int aqc_roce_send_msg(aqc_roce_ctx_t *ctx, uint64_t seq, uint32_t tag, const void *buf, uint32_t len);

// High-level Linux -> Zeus message receive (from peer's ibv_peer_send_msg):
//   Reassembles SEND_ONLY or SEND_FIRST/MIDDLE/LAST directly from AQC113 Ring q into `buf`,
//   replies with hardware-valid RC ACKNOWLEDGE (and PSN NAK recovery), strips aqc_msg_hdr_t.
//   timeout_ms == 0 performs a single non-blocking ring poll, returning AQC_ERR_AGAIN (-11) if empty.
//   expected_seq == 0 accepts any sequence number.
// Returns payload byte count (>= 0) on success, negative AQC_ERR_* on error/timeout.
int aqc_roce_recv_msg(
    aqc_roce_ctx_t *ctx,
    uint64_t expected_seq,
    uint32_t *out_tag,
    void *buf,
    uint32_t max_len,
    uint32_t timeout_ms
);

// Pipelined bulk stream receive (from peer's ibv_peer_send_stream, arbitrary >7 MiB payloads):
//   Writes incoming RoCEv2 payload bytes directly into caller-owned `dst_buf` (including page-aligned
//   Apple Metal `MTLBuffer.contents()` unified memory) with zero intermediate host buffer copy,
//   batched RX ring recycles, coalesced RC ACKs, and hardware Go-Back-N PSN NAK recovery.
//   timeout_ms == 0 performs a single non-blocking poll, returning AQC_ERR_AGAIN (-11) if empty.
//   expected_seq == 0 accepts any sequence number.
// Returns total received payload bytes (>= 0) on success, negative AQC_ERR_* on error/timeout.
int64_t aqc_roce_recv_stream(
    aqc_roce_ctx_t *ctx,
    uint64_t expected_seq,
    uint32_t *out_tag,
    void *dst_buf,
    uint64_t max_len,
    uint32_t timeout_ms
);

// Cleanly disable Ring q, clear L4 filter #3 + restore/sentinel ART row 15, and close IOKit connection.
void aqc_roce_close(aqc_roce_ctx_t *ctx);

#ifdef __cplusplus
}
#endif

#endif // AQC_LIBAQC_ROCE_H
