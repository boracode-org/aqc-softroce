// Reusable zero-syscall poll-mode RoCEv2 RC transport library for Apple Silicon AQC113 (en0).
// ABI v2: pipelined bulk stream (>7 MiB, zero-copy to caller pointer / MTLBuffer.contents()),
// non-blocking poll codes (AQC_ERR_AGAIN / AQC_ERR_TIMEOUT), hardware RC PSN NAK recovery,
// and async-signal-safe ART row 15 emergency teardown.
//
// Build on macOS:
//   cc -O3 -mcpu=apple-m2 -shared -fPIC -Wall -Wextra -I../kext \
//      -framework IOKit -framework CoreFoundation libaqc_roce.c -o libaqc_roce.dylib
#include "libaqc_roce.h"
#include "roce_wire.h"
#include "../kext/AqcUCIO.h"

#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <arpa/inet.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define AQC_TX_RING_SZ    256u
#define AQC_TX_RING_MASK  (AQC_TX_RING_SZ - 1u)
#define AQC_RX_RING_SZ    512u
#define AQC_RX_RING_MASK  (AQC_RX_RING_SZ - 1u)
#define AQC_BUF_SZ        4096u
#define AQC_DEFAULT_MTU   1024u

// DMA slab layout inside the 4 MiB DART-mapped slab (0x400000 bytes):
//   0x000000..0x001000 : TX ring (256 * 16 B = 4 KiB)
//   0x004000..0x006000 : RX ring (512 * 16 B = 8 KiB)
//   0x010000..0x110000 : TX bufs (256 * 4096 B = 1 MiB)
//   0x110000..0x310000 : RX bufs (512 * 4096 B = 2 MiB)
#define AQC_TX_RING_OFF   0x000000u
#define AQC_RX_RING_OFF   0x004000u
#define AQC_TX_BUFS_OFF   0x010000u
#define AQC_RX_BUFS_OFF   0x110000u

#define AQC_MAX_ACTIVE_CTXS 8

typedef struct __attribute__((packed)) {
    uint64_t buf_addr;
    uint32_t ctl;
    uint32_t ctl2;
} aqc_txd_t;

typedef struct __attribute__((packed)) {
    uint64_t buf_addr;
    uint64_t hdr_addr;
} aqc_rxd_t;

typedef struct __attribute__((packed)) {
    uint32_t type;
    uint32_t rss_hash;
    uint16_t status;
    uint16_t pkt_len;
    uint16_t next_desc_ptr;
    uint16_t vlan;
} aqc_rxd_wb_t;

struct aqc_roce_ctx {
    io_connect_t conn;
    struct aqc_info_resp info;
    volatile uint32_t *mmio;
    uint64_t mmio_size;
    uint8_t *dma_va;
    uint64_t dma_size;

    aqc_txd_t *tx_ring;
    uint64_t   tx_ring_iova;
    aqc_rxd_t *rx_ring;
    uint64_t   rx_ring_iova;
    uint8_t   *tx_bufs;
    uint8_t   *rx_bufs;

    uint32_t q;
    uint32_t mtu;
    uint32_t tx_tail;
    uint32_t rx_head;
    uint32_t rx_tail;

    uint8_t  src_mac[6];
    uint8_t  dst_mac[6];
    uint8_t  local_ip6[16];
    uint8_t  peer_ip6[16];
    uint32_t local_qpn;
    uint32_t tx_psn;
    uint32_t remote_qpn;
    uint32_t rx_psn;
    uint32_t rx_msn;
    uint32_t remote_rkey;
    uint64_t remote_vaddr;
    uint64_t keep_l0_ns;
    uint32_t saved_art15_tag;
    uint32_t saved_art15_mask;
    uint32_t saved_art15_act;
    volatile int hw_active;
    double   tb_ns;
};

static aqc_roce_ctx_t *g_active_ctxs[AQC_MAX_ACTIVE_CTXS];
static pthread_once_t g_atexit_once = PTHREAD_ONCE_INIT;

static inline uint32_t tx_base(const aqc_roce_ctx_t *d) { return 0x7C00u + d->q * 0x40u; }
static inline uint32_t rx_base(const aqc_roce_ctx_t *d) { return 0x5B00u + d->q * 0x20u; }
static inline uint64_t now_ns(const aqc_roce_ctx_t *d) { return (uint64_t)((double)mach_absolute_time() * d->tb_ns); }
static inline void dmb_osh(void)   { __asm__ volatile("dmb osh"   ::: "memory"); }
static inline void dmb_oshst(void) { __asm__ volatile("dmb oshst" ::: "memory"); }
static inline void dmb_oshld(void) { __asm__ volatile("dmb oshld" ::: "memory"); }

static inline uint32_t aqc_r32(const aqc_roce_ctx_t *d, uint32_t off) {
    return d->mmio[off >> 2];
}
static inline void aqc_w32(const aqc_roce_ctx_t *d, uint32_t off, uint32_t val) {
    d->mmio[off >> 2] = val;
}
static inline void aqc_wbits(const aqc_roce_ctx_t *d, uint32_t off, uint32_t mask, uint32_t shift, uint32_t val) {
    uint32_t cur = aqc_r32(d, off);
    cur = (cur & ~mask) | ((val << shift) & mask);
    aqc_w32(d, off, cur);
}

static uint64_t dma_va_to_iova(const aqc_roce_ctx_t *d, uint64_t offset) {
    uint64_t acc = 0;
    for (uint32_t i = 0; i < d->info.dma_seg_count; i++) {
        if (offset < acc + d->info.segs[i].len) {
            return d->info.segs[i].iova + (offset - acc);
        }
        acc += d->info.segs[i].len;
    }
    return 0;
}

// Async-signal-safe variant (uses bounded spin instead of usleep).
// NOTE: AQC113 register 0x03AC (Action Resolver Table firmware semaphore) is read-to-lock,
// write-1-to-unlock. Always barrier and release 0x03AC cleanly without reading it back.
static void aqc_art_set_nosleep(const aqc_roce_ctx_t *d, uint8_t idx, uint32_t tag, uint32_t mask, uint32_t action) {
    int acquired = 0;
    for (int i = 0; i < 100000; i++) {
        if (aqc_r32(d, 0x03ACu) == 1u) {
            acquired = 1;
            break;
        }
        __asm__ volatile("yield" ::: "memory");
    }
    if (!acquired) {
        // Recover a stale semaphore left by a killed process before writing ART
        aqc_w32(d, 0x03ACu, 1u);
        dmb_osh();
        for (int i = 0; i < 1000; i++) {
            if (aqc_r32(d, 0x03ACu) == 1u) break;
            __asm__ volatile("yield" ::: "memory");
        }
    }
    aqc_w32(d, 0x14000u + (uint32_t)idx * 0x10u, tag);
    aqc_w32(d, 0x14004u + (uint32_t)idx * 0x10u, mask);
    aqc_w32(d, 0x14008u + (uint32_t)idx * 0x10u, action);
    dmb_osh();
    aqc_w32(d, 0x03ACu, 1u);
    dmb_osh();
}

static void aqc_hw_teardown_nosleep(aqc_roce_ctx_t *d) {
    if (!d || !d->mmio) return;
    if (__atomic_exchange_n(&d->hw_active, 0, __ATOMIC_ACQ_REL) == 0) return;
    // Disable L4 filter #3 first so no packets receive tag 2.
    aqc_w32(d, 0x652Cu, 0u);
    aqc_w32(d, 0x542Cu, 0u);
    // Restore original ART row 15 ONLY if it held a real rule.
    // On clean macOS en0, row 15 reads 0/0/0 (unused); committing 0/0/0 via
    // 0x03AC installs a wildcard ACTION_DROP ahead of Apple's row 16 and blackholes en0!
    if (d->saved_art15_mask != 0u || d->saved_art15_act != 0u) {
        aqc_art_set_nosleep(d, 15u, d->saved_art15_tag, d->saved_art15_mask, d->saved_art15_act);
    } else {
        aqc_art_set_nosleep(d, 15u, 0xFFFFFFFFu, 0xFFFFFFFFu, 0u);
    }
    aqc_wbits(d, tx_base(d) + 0x08u, 0x80000000u, 31u, 0u);
    aqc_wbits(d, rx_base(d) + 0x08u, 0x80000000u, 31u, 0u);
    dmb_osh();
}

uint32_t aqc_roce_abi_version(void) {
    return AQC_ROCE_ABI_VERSION;
}

void aqc_roce_emergency_close_all(void) {
    for (int i = 0; i < AQC_MAX_ACTIVE_CTXS; i++) {
        aqc_roce_ctx_t *d = __atomic_exchange_n(&g_active_ctxs[i], NULL, __ATOMIC_ACQ_REL);
        if (d) aqc_hw_teardown_nosleep(d);
    }
}

static void register_atexit_once(void) {
    atexit(aqc_roce_emergency_close_all);
}

static void track_ctx_add(aqc_roce_ctx_t *d) {
    pthread_once(&g_atexit_once, register_atexit_once);
    for (int i = 0; i < AQC_MAX_ACTIVE_CTXS; i++) {
        aqc_roce_ctx_t *expected = NULL;
        if (__atomic_compare_exchange_n(&g_active_ctxs[i], &expected, d, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
            return;
        }
    }
}

static void track_ctx_remove(aqc_roce_ctx_t *d) {
    for (int i = 0; i < AQC_MAX_ACTIVE_CTXS; i++) {
        aqc_roce_ctx_t *expected = d;
        if (__atomic_compare_exchange_n(&g_active_ctxs[i], &expected, NULL, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
            return;
        }
    }
}

static int parse_mac(const char *s, uint8_t out[6]) {
    unsigned int v[6];
    if (sscanf(s, "%x:%x:%x:%x:%x:%x", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5]) != 6) return -1;
    for (int i = 0; i < 6; i++) out[i] = (uint8_t)v[i];
    return 0;
}

static inline size_t wrap_l2_ipv6_udp(
    uint8_t *frame,
    const aqc_roce_ctx_t *d,
    uint16_t src_port,
    uint16_t dst_port,
    size_t udp_payload_len
) {
    memcpy(frame, d->dst_mac, 6);
    memcpy(frame + 6, d->src_mac, 6);
    frame[12] = 0x86;
    frame[13] = 0xDD;
    roce_ip6_hdr_t *ip6 = (roce_ip6_hdr_t *)(frame + 14);
    ip6->vtf[0] = 0x60;
    ip6->vtf[1] = 0;
    ip6->vtf[2] = 0;
    ip6->vtf[3] = 0;
    uint16_t udp_len = (uint16_t)(8 + udp_payload_len);
    ip6->payload_len = htons(udp_len);
    ip6->next_hdr = 17;
    ip6->hop_limit = 64;
    memcpy(ip6->src, d->local_ip6, 16);
    memcpy(ip6->dst, d->peer_ip6, 16);
    roce_udp_hdr_t *udp = (roce_udp_hdr_t *)(frame + 54);
    udp->src_port = htons(src_port);
    udp->dst_port = htons(dst_port);
    udp->len = htons(udp_len);
    udp->check = 0x0000;
    return 62 + udp_payload_len;
}

static inline void aqc_tx_submit_one(aqc_roce_ctx_t *d, uint32_t slot, uint32_t frame_len) {
    aqc_txd_t *txd = &d->tx_ring[slot];
    txd->buf_addr = dma_va_to_iova(d, AQC_TX_BUFS_OFF + (uint64_t)slot * AQC_BUF_SZ);
    txd->ctl  = 1u | ((frame_len & 0xFFFFu) << 4) | (1u << 21) | (1u << 27);
    txd->ctl2 = (frame_len << 14);
    dmb_oshst();
    d->tx_tail = (slot + 1u) & AQC_TX_RING_MASK;
    aqc_w32(d, tx_base(d) + 0x10u, d->tx_tail);
}

static inline void aqc_rx_recycle_noreg(aqc_roce_ctx_t *d) {
    uint32_t t = d->rx_tail;
    d->rx_ring[t].buf_addr = dma_va_to_iova(d, AQC_RX_BUFS_OFF + (uint64_t)t * AQC_BUF_SZ);
    d->rx_ring[t].hdr_addr = 0;
    d->rx_tail = (t + 1u) & AQC_RX_RING_MASK;
}

static inline void aqc_rx_flush_tail(aqc_roce_ctx_t *d) {
    dmb_oshst();
    aqc_w32(d, rx_base(d) + 0x10u, d->rx_tail);
}

static inline void aqc_rx_recycle(aqc_roce_ctx_t *d) {
    aqc_rx_recycle_noreg(d);
    aqc_rx_flush_tail(d);
}

static inline const uint8_t *aqc_rx_poll_roce(aqc_roce_ctx_t *d, size_t *out_udp_len) {
    for (;;) {
        volatile aqc_rxd_wb_t *wb = (volatile aqc_rxd_wb_t *)&d->rx_ring[d->rx_head];
        uint16_t st = wb->status;
        if ((st & 1u) == 0) return NULL;
        dmb_oshld();
        uint16_t plen = wb->pkt_len;
        uint32_t slot = d->rx_head;
        d->rx_head = (d->rx_head + 1u) & AQC_RX_RING_MASK;

        const uint8_t *pkt = d->rx_bufs + (size_t)slot * AQC_BUF_SZ;
        int is_roce = (plen >= 14 + 40 + 8 + 16 &&
                       pkt[12] == 0x86 && pkt[13] == 0xDD &&
                       pkt[14 + 6] == 17 &&
                       pkt[14 + 40 + 2] == 0x12 && pkt[14 + 40 + 3] == 0xB7);
        if (is_roce) {
            *out_udp_len = (size_t)plen - (14 + 40 + 8);
            return pkt + 14 + 40 + 8;
        }
        aqc_rx_recycle(d);
    }
}

static inline void aqc_send_ack(aqc_roce_ctx_t *d, uint32_t psn, uint32_t msn) {
    uint32_t slot = d->tx_tail;
    uint8_t *frame = d->tx_bufs + (size_t)slot * AQC_BUF_SZ;
    size_t ulen = roce_build_rc_ack_v6(
        frame + 62, d->local_ip6, d->peer_ip6,
        ROCE_V2_UDP_PORT, d->remote_qpn, psn, msn
    );
    size_t flen = wrap_l2_ipv6_udp(frame, d, ROCE_V2_UDP_PORT, ROCE_V2_UDP_PORT, ulen);
    aqc_tx_submit_one(d, slot, (uint32_t)flen);
}

static inline void aqc_send_nak_psn(aqc_roce_ctx_t *d, uint32_t expected_psn, uint32_t msn) {
    uint32_t slot = d->tx_tail;
    uint8_t *frame = d->tx_bufs + (size_t)slot * AQC_BUF_SZ;
    size_t ulen = roce_build_rc_nak_psn_v6(
        frame + 62, d->local_ip6, d->peer_ip6,
        ROCE_V2_UDP_PORT, d->remote_qpn, expected_psn, msn
    );
    size_t flen = wrap_l2_ipv6_udp(frame, d, ROCE_V2_UDP_PORT, ROCE_V2_UDP_PORT, ulen);
    aqc_tx_submit_one(d, slot, (uint32_t)flen);
}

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
) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    aqc_roce_ctx_t *d = (aqc_roce_ctx_t *)calloc(1, sizeof(*d));
    if (!d) return NULL;

    mach_timebase_info_data_t tbi;
    mach_timebase_info(&tbi);
    d->tb_ns = (double)tbi.numer / (double)tbi.denom;
    d->q = sidecar_q;
    d->mtu = AQC_DEFAULT_MTU;
    d->local_qpn = local_qpn;
    d->tx_psn = local_psn & 0xFFFFFFu;
    d->remote_qpn = remote_qpn;
    d->rx_psn = remote_psn & 0xFFFFFFu;
    d->rx_msn = 0;
    d->remote_rkey = remote_rkey;
    d->remote_vaddr = remote_vaddr;
    d->keep_l0_ns = keep_l0_ns;

    if (parse_mac(src_mac, d->src_mac) != 0 || parse_mac(dst_mac, d->dst_mac) != 0) {
        free(d);
        return NULL;
    }
    if (inet_pton(AF_INET6, local_ip6, d->local_ip6) != 1 ||
        inet_pton(AF_INET6, peer_ip6, d->peer_ip6) != 1) {
        free(d);
        return NULL;
    }

    io_service_t svc = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AqcDirectRing"));
    if (!svc) {
        fprintf(stderr, "libaqc_roce: AqcDirectRing service not found\n");
        free(d);
        return NULL;
    }
    kern_return_t kr = IOServiceOpen(svc, mach_task_self(), 0, &d->conn);
    IOObjectRelease(svc);
    if (kr != KERN_SUCCESS) {
        fprintf(stderr, "libaqc_roce: IOServiceOpen failed: 0x%x\n", kr);
        free(d);
        return NULL;
    }
    size_t sz = sizeof(d->info);
    kr = IOConnectCallStructMethod(d->conn, kAqcMethodGetInfo, NULL, 0, &d->info, &sz);
    if (kr != KERN_SUCCESS) {
        IOServiceClose(d->conn);
        free(d);
        return NULL;
    }
    mach_vm_address_t bar_va = 0, dma_va = 0;
    mach_vm_size_t bar_sz = 0, dma_sz = 0;
    kr = IOConnectMapMemory64(d->conn, kAqcMemTypeBar0, mach_task_self(), &bar_va, &bar_sz, kIOMapAnywhere);
    if (kr != KERN_SUCCESS || !bar_va || bar_sz < 0x15000u) {
        IOServiceClose(d->conn);
        free(d);
        return NULL;
    }
    d->mmio = (volatile uint32_t *)(uintptr_t)bar_va;
    d->mmio_size = bar_sz;

    kr = IOConnectMapMemory64(d->conn, kAqcMemTypeDma, mach_task_self(), &dma_va, &dma_sz, kIOMapAnywhere);
    if (kr != KERN_SUCCESS || !dma_va || dma_sz < AQC_DMA_SLAB_BYTES) {
        IOServiceClose(d->conn);
        free(d);
        return NULL;
    }
    d->dma_va = (uint8_t *)(uintptr_t)dma_va;
    d->dma_size = dma_sz;
    memset(d->dma_va, 0, AQC_DMA_SLAB_BYTES);

    d->tx_ring      = (aqc_txd_t *)(d->dma_va + AQC_TX_RING_OFF);
    d->tx_ring_iova = dma_va_to_iova(d, AQC_TX_RING_OFF);
    d->rx_ring      = (aqc_rxd_t *)(d->dma_va + AQC_RX_RING_OFF);
    d->rx_ring_iova = dma_va_to_iova(d, AQC_RX_RING_OFF);
    d->tx_bufs      = d->dma_va + AQC_TX_BUFS_OFF;
    d->rx_bufs      = d->dma_va + AQC_RX_BUFS_OFF;

    uint32_t tb = tx_base(d);
    uint32_t rb = rx_base(d);

    aqc_wbits(d, tb + 0x08u, 0x80000000u, 31u, 0u);
    aqc_wbits(d, rb + 0x08u, 0x80000000u, 31u, 0u);
    aqc_w32(d, 0x7C28u + d->q * 0x40u, 0u);
    aqc_w32(d, 0x5A40u + d->q * 4u, 0u);
    dmb_osh();
    usleep(1000);

    // Configure 512-entry RX ring
    aqc_w32(d, rb + 0x00u, (uint32_t)(d->rx_ring_iova & 0xFFFFFFFFu));
    aqc_w32(d, rb + 0x04u, (uint32_t)(d->rx_ring_iova >> 32));
    aqc_w32(d, rb + 0x08u, (1u << 25) | ((AQC_RX_RING_SZ / 8u) << 3));
    dmb_osh();
    aqc_w32(d, rb + 0x08u, ((AQC_RX_RING_SZ / 8u) << 3));
    aqc_w32(d, rb + 0x18u, (AQC_BUF_SZ / 1024u));
    aqc_w32(d, rb + 0x1Cu, 0u);
    for (uint32_t i = 0; i < AQC_RX_RING_SZ; i++) {
        d->rx_ring[i].buf_addr = dma_va_to_iova(d, AQC_RX_BUFS_OFF + (uint64_t)i * AQC_BUF_SZ);
        d->rx_ring[i].hdr_addr = 0;
    }
    dmb_oshst();
    uint32_t hw_rx_hd = aqc_r32(d, rb + 0x0Cu) & AQC_RX_RING_MASK;
    d->rx_head = hw_rx_hd;
    d->rx_tail = (hw_rx_hd + AQC_RX_RING_SZ - 1u) & AQC_RX_RING_MASK;
    aqc_w32(d, rb + 0x10u, d->rx_tail);

    // Configure 256-entry TX ring
    aqc_w32(d, tb + 0x00u, (uint32_t)(d->tx_ring_iova & 0xFFFFFFFFu));
    aqc_w32(d, tb + 0x04u, (uint32_t)(d->tx_ring_iova >> 32));
    aqc_w32(d, tb + 0x08u, (1u << 28) | ((AQC_TX_RING_SZ / 8u) << 3));
    aqc_w32(d, tb + 0x14u, 0x0000000du);
    aqc_w32(d, tb + 0x18u, 0x00000000u);
    aqc_w32(d, tb + 0x1Cu, 0x00104000u);
    uint32_t hw_tx_hd = aqc_r32(d, tb + 0x0Cu) & AQC_TX_RING_MASK;
    d->tx_tail = hw_tx_hd;
    aqc_w32(d, tb + 0x10u, d->tx_tail);

    aqc_wbits(d, rb + 0x08u, 0x80000000u, 31u, 1u);
    aqc_wbits(d, tb + 0x08u, 0x80000000u, 31u, 1u);

    d->saved_art15_tag  = aqc_r32(d, 0x140F0u);
    d->saved_art15_mask = aqc_r32(d, 0x140F4u);
    d->saved_art15_act  = aqc_r32(d, 0x140F8u);
    // If previous run left our sentinel (0xFFFFFFFF/0xFFFFFFFF/0), treat as empty
    if (d->saved_art15_tag == 0xFFFFFFFFu && d->saved_art15_mask == 0xFFFFFFFFu && d->saved_art15_act == 0u) {
        d->saved_art15_tag = 0u;
        d->saved_art15_mask = 0u;
        d->saved_art15_act = 0u;
    }

    aqc_w32(d, 0x542Cu, ROCE_V2_UDP_PORT);
    aqc_w32(d, 0x652Cu, (2u << 4) | 0x3u);
    aqc_art_set_nosleep(d, 15u, 2u << 21, 7u << 21, (1u << 8) | (d->q << 2) | 1u);
    dmb_osh();
    (void)aqc_r32(d, 0x10u);

    __atomic_store_n(&d->hw_active, 1, __ATOMIC_RELEASE);
    track_ctx_add(d);
    return d;
}

int aqc_roce_set_mtu(aqc_roce_ctx_t *d, uint32_t mtu_bytes) {
    if (!d) return AQC_ERR_PARAM;
    if (mtu_bytes != 1024u && mtu_bytes != 2048u && mtu_bytes != 4096u) return AQC_ERR_PARAM;
    d->mtu = mtu_bytes;
    return 0;
}

void aqc_roce_close(aqc_roce_ctx_t *d) {
    if (!d) return;
    track_ctx_remove(d);
    aqc_hw_teardown_nosleep(d);
    IOServiceClose(d->conn);
    free(d);
}

int aqc_roce_write(aqc_roce_ctx_t *d, uint64_t remote_off, const void *buf, uint32_t len) {
    if (!d) return AQC_ERR_PARAM;
    const uint8_t *src = (const uint8_t *)buf;
    const uint32_t mtu = d->mtu;
    uint32_t total_pkts = (len == 0) ? 1u : ((len + mtu - 1u) / mtu);

    // Fast path for single-packet write (<= mtu) with bounded PSN/RNR NAK retry
    if (total_pkts == 1u) {
        uint32_t cur_psn = d->tx_psn;
        uint32_t slot = d->tx_tail;
        uint8_t *frame = d->tx_bufs + (size_t)slot * AQC_BUF_SZ;
        size_t ulen = roce_build_rc_write_only_v6(
            frame + 62, d->local_ip6, d->peer_ip6,
            ROCE_V2_UDP_PORT, d->remote_qpn, cur_psn,
            d->remote_vaddr + remote_off, d->remote_rkey,
            src, len, 1
        );
        size_t flen = wrap_l2_ipv6_udp(frame, d, ROCE_V2_UDP_PORT, ROCE_V2_UDP_PORT, ulen);
        for (int attempt = 0; attempt < 8; attempt++) {
            uint64_t t0 = now_ns(d);
            uint64_t next_poke = d->keep_l0_ns ? (t0 + d->keep_l0_ns) : UINT64_MAX;
            int poked = 0;
            int retry = 0;
            slot = d->tx_tail;
            uint8_t *txf = d->tx_bufs + (size_t)slot * AQC_BUF_SZ;
            if (txf != frame) memcpy(txf, frame, flen);
            aqc_tx_submit_one(d, slot, (uint32_t)flen);
            for (;;) {
                if (d->keep_l0_ns && !poked && now_ns(d) >= next_poke) {
                    aqc_w32(d, 0x5A40u + d->q * 4u, 0u);
                    poked = 1;
                }
                size_t rlen = 0;
                const uint8_t *rp = aqc_rx_poll_roce(d, &rlen);
                if (rp) {
                    const roce_bth_t *rbth = (const roce_bth_t *)rp;
                    uint32_t rpsn = roce_get_be24(rbth->psn);
                    uint32_t rqpn = roce_get_be24(rbth->dst_qpn);
                    int is_ack = (rbth->opcode == IB_OP_RC_ACKNOWLEDGE && rqpn == d->local_qpn);
                    uint8_t syn = ((const roce_aeth_t *)(rp + 12))->syndrome;
                    aqc_rx_recycle(d);
                    if (is_ack) {
                        uint8_t syn_type = (syn >> 5) & 3u;
                        if (rpsn == cur_psn && syn_type == 0u) {
                            d->tx_psn = (cur_psn + 1u) & 0xFFFFFFu;
                            return 0;
                        }
                        if (syn == 0x60u || syn_type == 1u) {
                            if (rpsn == ((cur_psn + 1u) & 0xFFFFFFu)) {
                                d->tx_psn = (cur_psn + 1u) & 0xFFFFFFu;
                                return 0;
                            }
                            retry = 1;
                            break;
                        }
                        fprintf(stderr, "libaqc_roce: write(1pkt) fatal NAK syn=0x%02x rpsn=0x%x cur_psn=0x%x\n",
                                syn, rpsn, cur_psn);
                        return AQC_ERR_PROTO;
                    }
                } else if (now_ns(d) - t0 > 5000000ULL) {
                    retry = 1;
                    break;
                }
            }
            if (!retry) break;
        }
        fprintf(stderr, "libaqc_roce: write(1pkt) timeout after retries cur_psn=0x%x\n", cur_psn);
        return AQC_ERR_TIMEOUT;
    }

    // Multi-packet pipelined sliding-window RDMA_WRITE_ONLY with Go-Back-N PSN/RNR NAK recovery + gentle AIMD.
    const uint32_t max_win = 96u;
    uint32_t win = max_win;
    const uint32_t ack_stride = 24u;
    const uint32_t base_psn = d->tx_psn;
    uint32_t sent = 0, acked = 0, in_flight = 0;
    uint32_t last_ack_psn = (base_psn - 1u) & 0xFFFFFFu;
    uint32_t nak_retries = 0;
    uint32_t clean_acks = 0;
    uint32_t last_nak_psn = 0xFFFFFFFFu;
    uint64_t last_nak_ns = 0;
    uint64_t last_progress = now_ns(d);

    while (acked < total_pkts) {
        uint32_t can = (in_flight < win) ? (win - in_flight) : 0u;
        uint32_t rem = total_pkts - sent;
        if (can > rem) can = rem;
        if (can > 32u) can = 32u;

        if (can > 0) {
            for (uint32_t k = 0; k < can; k++) {
                uint32_t pkt_idx = sent + k;
                uint32_t off = pkt_idx * mtu;
                uint32_t chunk = (len - off > mtu) ? mtu : (len - off);
                uint32_t cur_psn = (base_psn + pkt_idx) & 0xFFFFFFu;
                int ack = (((pkt_idx + 1u) % ack_stride) == 0) || (pkt_idx + 1u == total_pkts);
                uint32_t slot = d->tx_tail;
                uint8_t *frame = d->tx_bufs + (size_t)slot * AQC_BUF_SZ;
                size_t ulen = roce_build_rc_write_only_v6(
                    frame + 62, d->local_ip6, d->peer_ip6,
                    ROCE_V2_UDP_PORT, d->remote_qpn, cur_psn,
                    d->remote_vaddr + remote_off + off, d->remote_rkey,
                    src + off, chunk, ack
                );
                size_t flen = wrap_l2_ipv6_udp(frame, d, ROCE_V2_UDP_PORT, ROCE_V2_UDP_PORT, ulen);
                aqc_txd_t *txd = &d->tx_ring[slot];
                txd->buf_addr = dma_va_to_iova(d, AQC_TX_BUFS_OFF + (uint64_t)slot * AQC_BUF_SZ);
                txd->ctl  = 1u | (((uint32_t)flen & 0xFFFFu) << 4) | (1u << 21) | (ack ? (1u << 27) : 0u);
                txd->ctl2 = ((uint32_t)flen << 14);
                d->tx_tail = (slot + 1u) & AQC_TX_RING_MASK;
            }
            dmb_oshst();
            aqc_w32(d, tx_base(d) + 0x10u, d->tx_tail);
            sent += can;
            in_flight += can;
        }

        for (;;) {
            size_t rlen = 0;
            const uint8_t *rp = aqc_rx_poll_roce(d, &rlen);
            if (!rp) break;
            const roce_bth_t *rbth = (const roce_bth_t *)rp;
            uint32_t rpsn = roce_get_be24(rbth->psn);
            uint32_t rqpn = roce_get_be24(rbth->dst_qpn);
            int is_ack = (rbth->opcode == IB_OP_RC_ACKNOWLEDGE && rqpn == d->local_qpn);
            uint8_t syn = ((const roce_aeth_t *)(rp + 12))->syndrome;
            aqc_rx_recycle(d);
            if (is_ack) {
                uint8_t syn_type = (syn >> 5) & 3u;
                if (syn_type == 0u) {
                    uint32_t adv = (rpsn - last_ack_psn) & 0xFFFFFFu;
                    if (adv > 0 && adv <= in_flight) {
                        acked += adv;
                        in_flight -= adv;
                        last_ack_psn = rpsn;
                        last_progress = now_ns(d);
                        clean_acks++;
                        if ((clean_acks & 3u) == 0u && win < max_win) {
                            win = (win + 2u > max_win) ? max_win : (win + 2u);
                        }
                    }
                } else if (syn == 0x60u || syn_type == 1u) {
                    uint64_t cur = now_ns(d);
                    if (rpsn == last_nak_psn && (cur - last_nak_ns) < 50000ULL) {
                        continue;
                    }
                    uint32_t exp_idx = (rpsn - base_psn) & 0xFFFFFFu;
                    if (exp_idx <= sent && exp_idx < total_pkts && nak_retries < 256u) {
                        if (exp_idx > acked) acked = exp_idx;
                        sent = exp_idx;
                        in_flight = 0;
                        clean_acks = 0;
                        last_ack_psn = (base_psn + exp_idx - 1u) & 0xFFFFFFu;
                        uint32_t next_win = (win * 3u) / 4u;
                        win = (next_win < 16u) ? 16u : next_win;
                        nak_retries++;
                        last_nak_psn = rpsn;
                        last_nak_ns = cur;
                        last_progress = cur;
                        break;
                    }
                    fprintf(stderr, "libaqc_roce: write NAK abort syn=0x%02x rpsn=0x%x base=0x%x exp_idx=%u sent=%u acked=%u total=%u retries=%u\n",
                            syn, rpsn, base_psn, exp_idx, sent, acked, total_pkts, nak_retries);
                    return AQC_ERR_PROTO;
                } else {
                    fprintf(stderr, "libaqc_roce: write fatal NAK syn=0x%02x rpsn=0x%x base=0x%x sent=%u acked=%u total=%u\n",
                            syn, rpsn, base_psn, sent, acked, total_pkts);
                    return AQC_ERR_PROTO;
                }
            }
        }
        if (in_flight > 0 && now_ns(d) - last_progress > 5000000ULL) {
            if (nak_retries < 256u) {
                sent = acked;
                in_flight = 0;
                uint32_t next_win = (win * 3u) / 4u;
                win = (next_win < 16u) ? 16u : next_win;
                nak_retries++;
                last_progress = now_ns(d);
            } else {
                fprintf(stderr, "libaqc_roce: write stalled acked=%u/%u sent=%u retries=%u\n",
                        acked, total_pkts, sent, nak_retries);
                return AQC_ERR_TIMEOUT;
            }
        } else if (now_ns(d) - last_progress > 2000000000ULL) {
            return AQC_ERR_TIMEOUT;
        }
    }
    d->tx_psn = (base_psn + total_pkts) & 0xFFFFFFu;
    return 0;
}

int aqc_roce_read(aqc_roce_ctx_t *d, uint64_t remote_off, void *buf, uint32_t len) {
    if (!d) return AQC_ERR_PARAM;
    uint8_t *dst = (uint8_t *)buf;
    const uint32_t mtu = d->mtu;
    uint32_t off = 0;
    while (off < len) {
        uint32_t chunk = (len - off > mtu) ? mtu : (len - off);
        uint32_t cur_psn = d->tx_psn;
        d->tx_psn = (d->tx_psn + 1u) & 0xFFFFFFu;
        uint32_t slot = d->tx_tail;
        uint8_t *frame = d->tx_bufs + (size_t)slot * AQC_BUF_SZ;
        size_t ulen = roce_build_rc_read_req_v6(
            frame + 62, d->local_ip6, d->peer_ip6,
            ROCE_V2_UDP_PORT, d->remote_qpn, cur_psn,
            d->remote_vaddr + remote_off + off, d->remote_rkey, chunk
        );
        size_t flen = wrap_l2_ipv6_udp(frame, d, ROCE_V2_UDP_PORT, ROCE_V2_UDP_PORT, ulen);
        uint64_t t0 = now_ns(d);
        uint64_t next_poke = d->keep_l0_ns ? (t0 + d->keep_l0_ns) : UINT64_MAX;
        int poked = 0;
        aqc_tx_submit_one(d, slot, (uint32_t)flen);
        for (;;) {
            if (d->keep_l0_ns && !poked && now_ns(d) >= next_poke) {
                aqc_w32(d, 0x5A40u + d->q * 4u, 0u);
                poked = 1;
            }
            size_t rlen = 0;
            const uint8_t *rp = aqc_rx_poll_roce(d, &rlen);
            if (rp) {
                const roce_bth_t *rbth = (const roce_bth_t *)rp;
                uint32_t rpsn = roce_get_be24(rbth->psn);
                uint32_t rqpn = roce_get_be24(rbth->dst_qpn);
                int ok = (rlen >= 16u + chunk + 4u &&
                          rbth->opcode == IB_OP_RC_RDMA_READ_RESP_ONLY &&
                          rqpn == d->local_qpn && rpsn == cur_psn);
                if (ok) memcpy(dst + off, rp + 16, chunk);
                aqc_rx_recycle(d);
                if (ok) break;
            } else if (now_ns(d) - t0 > 1000000000ULL) {
                return AQC_ERR_TIMEOUT;
            }
        }
        off += chunk;
    }
    return 0;
}

// High-level Zeus -> Linux message push (up to AQC_MSG_MAX_PAYLOAD = 7 MiB).
int aqc_roce_send_msg(aqc_roce_ctx_t *d, uint64_t seq, uint32_t tag, const void *buf, uint32_t len) {
    if (!d || len > AQC_MSG_MAX_PAYLOAD) return AQC_ERR_PARAM;
    const uint8_t *src = (const uint8_t *)buf;
    const uint32_t mtu = d->mtu;
    aqc_msg_hdr_t hdr = { .seq = seq, .nbytes = len, .tag = tag };
    uint32_t data_pkts = (len == 0) ? 0u : ((len + mtu - 1u) / mtu);
    uint32_t total_pkts = data_pkts + 1u; // +1 for final 16 B doorbell header

    if (total_pkts <= 64u) {
        for (uint32_t k = 0; k < total_pkts; k++) {
            uint32_t cur_psn = d->tx_psn;
            d->tx_psn = (d->tx_psn + 1u) & 0xFFFFFFu;
            int is_hdr = (k == data_pkts);
            const uint8_t *chunk_ptr = is_hdr ? (const uint8_t *)&hdr : (src + k * mtu);
            uint32_t chunk_len = is_hdr ? (uint32_t)sizeof(hdr) :
                                 ((len - k * mtu > mtu) ? mtu : (len - k * mtu));
            uint64_t dst_off = is_hdr ? AQC_MSG_INBOX_HDR_OFF : (AQC_MSG_INBOX_DATA_OFF + (uint64_t)k * mtu);

            uint32_t slot = d->tx_tail;
            uint8_t *frame = d->tx_bufs + (size_t)slot * AQC_BUF_SZ;
            size_t ulen = roce_build_rc_write_only_v6(
                frame + 62, d->local_ip6, d->peer_ip6,
                ROCE_V2_UDP_PORT, d->remote_qpn, cur_psn,
                d->remote_vaddr + dst_off, d->remote_rkey,
                chunk_ptr, chunk_len, 0
            );
            size_t flen = wrap_l2_ipv6_udp(frame, d, ROCE_V2_UDP_PORT, ROCE_V2_UDP_PORT, ulen);
            aqc_txd_t *txd = &d->tx_ring[slot];
            txd->buf_addr = dma_va_to_iova(d, AQC_TX_BUFS_OFF + (uint64_t)slot * AQC_BUF_SZ);
            txd->ctl  = 1u | (((uint32_t)flen & 0xFFFFu) << 4) | (1u << 21) | (is_hdr ? (1u << 27) : 0u);
            txd->ctl2 = ((uint32_t)flen << 14);
            d->tx_tail = (slot + 1u) & AQC_TX_RING_MASK;
        }
        dmb_oshst();
        aqc_w32(d, tx_base(d) + 0x10u, d->tx_tail);
        return 0;
    }

    if (len > 0) {
        int rc = aqc_roce_write(d, AQC_MSG_INBOX_DATA_OFF, buf, len);
        if (rc != 0) return rc;
    }
    return aqc_roce_write(d, AQC_MSG_INBOX_HDR_OFF, &hdr, (uint32_t)sizeof(hdr));
}

int aqc_roce_recv_msg(
    aqc_roce_ctx_t *d,
    uint64_t expected_seq,
    uint32_t *out_tag,
    void *buf,
    uint32_t max_len,
    uint32_t timeout_ms
) {
    if (!d) return AQC_ERR_PARAM;
    uint8_t *dst = (uint8_t *)buf;
    uint64_t t0 = now_ns(d);
    uint64_t deadline = (timeout_ms == 0) ? t0 : (t0 + (uint64_t)timeout_ms * 1000000ULL);
    uint64_t poke_ns = (d->keep_l0_ns > 5000ULL) ? 5000ULL : d->keep_l0_ns;
    uint64_t first_poke_ns = (poke_ns > 4000ULL) ? 4000ULL : poke_ns;
    uint64_t next_poke = (poke_ns && timeout_ms > 0) ? (t0 + first_poke_ns) : UINT64_MAX;
    int poked = 0;

    int in_msg = 0;
    uint32_t got = 0;
    uint32_t unacked = 0;
    uint32_t rx_recycled = 0;
    uint64_t last_nak_ns = 0;
    aqc_msg_hdr_t hdr = {0};

    for (;;) {
        if (poke_ns && timeout_ms > 0 && poked < 200 && !in_msg) {
            uint64_t cur = now_ns(d);
            if (cur >= next_poke) {
                aqc_w32(d, 0x5A40u + d->q * 4u, 0u);
                next_poke = cur + poke_ns;
                poked++;
            }
        }
        size_t rlen = 0;
        const uint8_t *rp = aqc_rx_poll_roce(d, &rlen);
        if (!rp) {
            if (rx_recycled > 0) {
                aqc_rx_flush_tail(d);
                rx_recycled = 0;
            }
            if (!in_msg && timeout_ms == 0) return AQC_ERR_AGAIN;
            uint64_t cur = now_ns(d);
            uint64_t eff_deadline = in_msg ? (t0 + 5000000000ULL) : deadline;
            if (cur >= eff_deadline) {
                if (timeout_ms > 0) {
                    fprintf(stderr, "libaqc_roce: recv_msg timeout exp_seq=%llu rx_head=%u hw_rx_hd=%u\n",
                            (unsigned long long)expected_seq, d->rx_head,
                            aqc_r32(d, rx_base(d) + 0x0Cu) & AQC_RX_RING_MASK);
                }
                return AQC_ERR_TIMEOUT;
            }
            continue;
        }
        const roce_bth_t *rbth = (const roce_bth_t *)rp;
        uint32_t rqpn = roce_get_be24(rbth->dst_qpn);
        uint32_t rpsn = roce_get_be24(rbth->psn);
        uint8_t op = rbth->opcode;
        uint32_t pad = (rbth->se_m_pad_tver >> 4) & 3u;
        int ack_req = (rbth->ack_rsv7 & 0x80u) != 0;

        if (rqpn != d->local_qpn || rlen < 16u ||
            (op != IB_OP_RC_SEND_ONLY && op != IB_OP_RC_SEND_FIRST &&
             op != IB_OP_RC_SEND_MIDDLE && op != IB_OP_RC_SEND_LAST)) {
            aqc_rx_recycle(d);
            continue;
        }

        if (rpsn != d->rx_psn) {
            uint32_t behind = (d->rx_psn - rpsn) & 0xFFFFFFu;
            aqc_rx_recycle(d);
            if (behind > 0 && behind < 0x800000u) {
                aqc_send_ack(d, (d->rx_psn - 1u) & 0xFFFFFFu, d->rx_msn);
            } else {
                uint64_t cur = now_ns(d);
                if (cur - last_nak_ns > 50000ULL) {
                    aqc_send_nak_psn(d, d->rx_psn, d->rx_msn);
                    last_nak_ns = cur;
                }
            }
            continue;
        }

        size_t pay_len = rlen - 12u - 4u - pad;
        const uint8_t *pay = rp + 12u;

        if (op == IB_OP_RC_SEND_ONLY || op == IB_OP_RC_SEND_FIRST) {
            if (pay_len < sizeof(aqc_msg_hdr_t)) {
                aqc_rx_recycle(d);
                return AQC_ERR_PROTO;
            }
            memcpy(&hdr, pay, sizeof(hdr));
            pay += sizeof(hdr);
            pay_len -= sizeof(hdr);
            got = 0;
            in_msg = 1;
        }
        if (in_msg && pay_len > 0) {
            if (got + pay_len <= max_len) {
                memcpy(dst + got, pay, pay_len);
            }
            got += (uint32_t)pay_len;
        }

        d->rx_psn = (d->rx_psn + 1u) & 0xFFFFFFu;
        int is_end = (op == IB_OP_RC_SEND_ONLY || op == IB_OP_RC_SEND_LAST);
        if (is_end) d->rx_msn = (d->rx_msn + 1u) & 0xFFFFFFu;

        aqc_rx_recycle_noreg(d);
        rx_recycled++;
        unacked++;
        if (rx_recycled >= 16u || is_end) {
            aqc_rx_flush_tail(d);
            rx_recycled = 0;
        }
        if (is_end || ack_req || unacked >= 48u) {
            aqc_send_ack(d, rpsn, d->rx_msn);
            unacked = 0;
        }
        if (is_end && in_msg) {
            in_msg = 0;
            if (expected_seq == 0 || hdr.seq == expected_seq) {
                if (out_tag) *out_tag = hdr.tag;
                if (hdr.nbytes > max_len) return AQC_ERR_OVERFLOW;
                return (int)hdr.nbytes;
            }
        }
    }
}

// Pipelined bulk stream receive (>7 MiB, zero intermediate copy into caller dst_buf / MTLBuffer.contents()).
int64_t aqc_roce_recv_stream(
    aqc_roce_ctx_t *d,
    uint64_t expected_seq,
    uint32_t *out_tag,
    void *dst_buf,
    uint64_t max_len,
    uint32_t timeout_ms
) {
    if (!d || (!dst_buf && max_len > 0)) return AQC_ERR_PARAM;
    uint8_t *dst = (uint8_t *)dst_buf;
    uint64_t t0 = now_ns(d);
    uint64_t deadline = (timeout_ms == 0) ? t0 : (t0 + (uint64_t)timeout_ms * 1000000ULL);
    uint64_t poke_ns = (d->keep_l0_ns > 5000ULL) ? 5000ULL : d->keep_l0_ns;
    uint64_t first_poke_ns = (poke_ns > 4000ULL) ? 4000ULL : poke_ns;
    uint64_t next_poke = (poke_ns && timeout_ms > 0) ? (t0 + first_poke_ns) : UINT64_MAX;
    int poked = 0;

    int in_stream = 0;
    int overflow = 0;
    uint64_t got = 0;
    uint32_t unacked = 0;
    uint32_t rx_recycled = 0;
    uint64_t last_progress = t0;
    uint64_t last_nak_ns = 0;
    aqc_stream_hdr_t hdr = {0};

    for (;;) {
        if (poke_ns && timeout_ms > 0 && poked < 200 && !in_stream) {
            uint64_t cur = now_ns(d);
            if (cur >= next_poke) {
                aqc_w32(d, 0x5A40u + d->q * 4u, 0u);
                next_poke = cur + poke_ns;
                poked++;
            }
        }
        size_t rlen = 0;
        const uint8_t *rp = aqc_rx_poll_roce(d, &rlen);
        if (!rp) {
            if (rx_recycled > 0) {
                aqc_rx_flush_tail(d);
                rx_recycled = 0;
            }
            if (!in_stream && timeout_ms == 0) return AQC_ERR_AGAIN;
            uint64_t cur = now_ns(d);
            if (!in_stream) {
                if (cur >= deadline) return AQC_ERR_TIMEOUT;
            } else {
                // Once stream has started, allow up to max(timeout_ms, 5000ms) stall budget
                uint64_t stall_limit = (timeout_ms > 5000u ? (uint64_t)timeout_ms : 5000ULL) * 1000000ULL;
                if (cur - last_progress >= stall_limit) {
                    fprintf(stderr, "libaqc_roce: recv_stream stalled got=%llu/%llu rx_psn=0x%x\n",
                            (unsigned long long)got, (unsigned long long)hdr.total_len, d->rx_psn);
                    return AQC_ERR_TIMEOUT;
                }
            }
            continue;
        }

        const roce_bth_t *rbth = (const roce_bth_t *)rp;
        uint32_t rqpn = roce_get_be24(rbth->dst_qpn);
        uint32_t rpsn = roce_get_be24(rbth->psn);
        uint8_t op = rbth->opcode;
        uint32_t pad = (rbth->se_m_pad_tver >> 4) & 3u;
        int ack_req = (rbth->ack_rsv7 & 0x80u) != 0;

        if (rqpn != d->local_qpn || rlen < 16u ||
            (op != IB_OP_RC_SEND_ONLY && op != IB_OP_RC_SEND_FIRST &&
             op != IB_OP_RC_SEND_MIDDLE && op != IB_OP_RC_SEND_LAST)) {
            aqc_rx_recycle(d);
            continue;
        }

        if (rpsn != d->rx_psn) {
            uint32_t behind = (d->rx_psn - rpsn) & 0xFFFFFFu;
            aqc_rx_recycle_noreg(d);
            rx_recycled++;
            if (rx_recycled >= 16u) {
                aqc_rx_flush_tail(d);
                rx_recycled = 0;
            }
            if (behind > 0 && behind < 0x800000u) {
                aqc_send_ack(d, (d->rx_psn - 1u) & 0xFFFFFFu, d->rx_msn);
            } else {
                uint64_t cur = now_ns(d);
                if (cur - last_nak_ns > 50000ULL) {
                    aqc_send_nak_psn(d, d->rx_psn, d->rx_msn);
                    last_nak_ns = cur;
                }
            }
            continue;
        }

        size_t pay_len = rlen - 12u - 4u - pad;
        const uint8_t *pay = rp + 12u;

        if (!in_stream) {
            if (op != IB_OP_RC_SEND_ONLY && op != IB_OP_RC_SEND_FIRST) {
                aqc_rx_recycle(d);
                return AQC_ERR_PROTO;
            }
            if (pay_len < sizeof(aqc_stream_hdr_t)) {
                aqc_rx_recycle(d);
                return AQC_ERR_PROTO;
            }
            memcpy(&hdr, pay, sizeof(hdr));
            if (hdr.magic != AQC_STREAM_MAGIC) {
                aqc_rx_recycle(d);
                return AQC_ERR_PROTO;
            }
            pay += sizeof(hdr);
            pay_len -= sizeof(hdr);
            got = 0;
            overflow = (hdr.total_len > max_len);
            in_stream = 1;
        }

        if (pay_len > 0) {
            if (!overflow && got + pay_len <= max_len) {
                memcpy(dst + got, pay, pay_len);
            }
            got += (uint64_t)pay_len;
        }

        d->rx_psn = (d->rx_psn + 1u) & 0xFFFFFFu;
        int is_end = (op == IB_OP_RC_SEND_ONLY || op == IB_OP_RC_SEND_LAST);
        if (is_end) d->rx_msn = (d->rx_msn + 1u) & 0xFFFFFFu;
        last_progress = now_ns(d);

        aqc_rx_recycle_noreg(d);
        rx_recycled++;
        unacked++;
        if (rx_recycled >= 16u || (is_end && got >= hdr.total_len)) {
            aqc_rx_flush_tail(d);
            rx_recycled = 0;
        }
        if (ack_req || unacked >= 48u || (is_end && got >= hdr.total_len)) {
            aqc_send_ack(d, rpsn, d->rx_msn);
            unacked = 0;
        }

        if (is_end && got >= hdr.total_len) {
            in_stream = 0;
            if (expected_seq == 0 || hdr.seq == expected_seq) {
                if (out_tag) *out_tag = hdr.tag;
                if (overflow) return AQC_ERR_OVERFLOW;
                return (int64_t)hdr.total_len;
            }
            // Unexpected seq: reset and keep waiting for expected_seq
            got = 0;
            overflow = 0;
        }
    }
}
