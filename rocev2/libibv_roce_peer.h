// Linux libibverbs RoCEv2 RC peer shared library header for Zeus AQC113 Ring-1 SoftRoCE.
// Matches AQC_ROCE_ABI_VERSION = 2 (libaqc_roce.h).
#ifndef AQC_LIBIBV_ROCE_PEER_H
#define AQC_LIBIBV_ROCE_PEER_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AQC_ROCE_ABI_VERSION  2u

#define AQC_ERR_IO            (-5)
#define AQC_ERR_AGAIN         (-11)
#define AQC_ERR_PARAM         (-22)
#define AQC_ERR_PROTO         (-71)
#define AQC_ERR_OVERFLOW      (-75)
#define AQC_ERR_TIMEOUT       (-110)

typedef struct ibv_roce_peer ibv_roce_peer_t;

// Returns AQC_ROCE_ABI_VERSION (2) for runtime dlopen/dlsym checks.
uint32_t ibv_peer_abi_version(void);

// Auto-discover the RoCEv2 IPv6 link-local (fe80::) GID index on `dev_name` (port 1).
// Works across Mellanox (mlx5/rocep4s0f1) and Broadcom (bnxt_re0) HCAs.
// Returns gid_idx (>= 0) on success, or negative AQC_ERR_* if not found.
int ibv_peer_find_rocev2_ll_gid(const char *dev_name);

// Open RDMA device, allocate 24 MiB MR (8 MiB inbox + 16 MiB quad/octa-buffered outbox), create RC QP.
// If gid_idx < 0, automatically calls ibv_peer_find_rocev2_ll_gid(dev_name).
// mtu_bytes: 1024 (default for 1500 L2 MTU), 2048, or 4096 (for 9000 L2 MTU).
ibv_roce_peer_t *ibv_peer_open(const char *dev_name, int gid_idx, int mtu_bytes);

uint32_t    ibv_peer_qpn(const ibv_roce_peer_t *p);
uint32_t    ibv_peer_psn(const ibv_roce_peer_t *p);
uint32_t    ibv_peer_rkey(const ibv_roce_peer_t *p);
uint64_t    ibv_peer_vaddr(const ibv_roce_peer_t *p);
const char *ibv_peer_gid(const ibv_roce_peer_t *p);
int         ibv_peer_gid_index(const ibv_roce_peer_t *p);

// Transition RC QP INIT -> RTR -> RTS targeting Zeus's QPN, PSN, and 32-hex-char IPv6 GID.
int ibv_peer_connect(ibv_roce_peer_t *p, uint32_t rem_qpn, uint32_t rem_psn, const char *rem_gid_hex);

// Zero-syscall DRAM-poll receive of Zeus -> Linux message (aqc_roce_send_msg).
// timeout_ms == 0 performs a single non-blocking atomic check, returning AQC_ERR_AGAIN (-11) if not ready.
// Returns payload byte count (>= 0), or negative AQC_ERR_*.
int ibv_peer_recv_msg(
    ibv_roce_peer_t *p,
    uint64_t expected_seq,
    uint32_t *out_tag,
    void *dst_buf,
    uint32_t max_len,
    uint32_t timeout_ms
);

// Hardware IBV_WR_SEND small/medium message (up to 7 MiB) Linux -> Zeus (aqc_roce_recv_msg).
int ibv_peer_send_msg(
    ibv_roce_peer_t *p,
    uint64_t seq,
    uint32_t tag,
    const void *src_buf,
    uint32_t len
);

// Pipelined multi-chunk bulk stream Linux -> Zeus (arbitrary length: 64 KiB .. 1+ GiB).
// Copies internally into 8 x 2 MiB registered outbox slots with 4 WRs pipelined in flight
// so the HCA sustains 10GbE line rate with zero inter-chunk RTT bubbles.
// Pairs with `aqc_roce_recv_stream` on macOS.
int ibv_peer_send_stream(
    ibv_roce_peer_t *p,
    uint64_t seq,
    uint32_t tag,
    const void *src_buf,
    uint64_t total_len
);

void ibv_peer_close(ibv_roce_peer_t *p);

#ifdef __cplusplus
}
#endif

#endif // AQC_LIBIBV_ROCE_PEER_H
