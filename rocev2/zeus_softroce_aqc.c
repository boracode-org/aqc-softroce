// Poll-Mode Userspace SoftRoCE RC Benchmark Engine directly on AQC113 sidecar hardware rings.
// Maps BAR0 MMIO + 4 MiB DART-pinned DMA slab from AqcDirectRing.kext,
// initializes sidecar TX/RX ring q (default 1) in zero-interrupt poll mode while en0 stays live,
// and drives real hardware RoCEv2 RC RDMA_WRITE / RDMA_READ / pipelined bandwidth against a Linux libibverbs HCA.

#include "roce_wire.h"
#include "../kext/AqcUCIO.h"

#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <arpa/inet.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define AQC_RING_SZ   256u
#define AQC_RING_MASK (AQC_RING_SZ - 1u)
#define AQC_BUF_SZ    4096u

// AQC113 16-byte TX/RX hardware descriptors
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

typedef struct {
    io_connect_t conn;
    struct aqc_info_resp info;
    volatile uint32_t *mmio;
    uint64_t mmio_size;
    uint8_t *dma_va;
    uint64_t dma_size;

    // Slab layout offsets (all inside DMA slab)
    aqc_txd_t *tx_ring;
    uint64_t   tx_ring_iova;
    aqc_rxd_t *rx_ring;
    uint64_t   rx_ring_iova;
    uint8_t   *tx_bufs;
    uint64_t   tx_bufs_iova;
    uint8_t   *rx_bufs;
    uint64_t   rx_bufs_iova;

    uint32_t q;
    int      sidecar;
    uint32_t tx_tail;
    uint32_t rx_head;
    uint32_t rx_tail;
    uint32_t saved_art15_tag;
    uint32_t saved_art15_mask;
    uint32_t saved_art15_act;
} aqc_dev_t;

static inline uint32_t tx_base(const aqc_dev_t *d) { return 0x7C00u + d->q * 0x40u; }
static inline uint32_t rx_base(const aqc_dev_t *d) { return 0x5B00u + d->q * 0x20u; }

static double g_tb_ns = 0.0;
static inline uint64_t now_ns(void) {
    return (uint64_t)((double)mach_absolute_time() * g_tb_ns);
}

static inline void dmb_osh(void) {
    __asm__ volatile("dmb osh" ::: "memory");
}
static inline void dmb_oshst(void) {
    __asm__ volatile("dmb oshst" ::: "memory");
}
static inline void dmb_oshld(void) {
    __asm__ volatile("dmb oshld" ::: "memory");
}

static inline uint32_t aqc_r32(const aqc_dev_t *d, uint32_t off) {
    if (d->mmio) return d->mmio[off >> 2];
    struct aqc_mmio_req req = { .offset = off, .value = 0 }, resp = {0};
    size_t sz = sizeof(resp);
    IOConnectCallStructMethod(d->conn, kAqcMethodRead32, &req, sizeof(req), &resp, &sz);
    return resp.value;
}

static inline void aqc_w32(const aqc_dev_t *d, uint32_t off, uint32_t val) {
    if (d->mmio) {
        d->mmio[off >> 2] = val;
        return;
    }
    struct aqc_mmio_req req = { .offset = off, .value = val };
    IOConnectCallStructMethod(d->conn, kAqcMethodWrite32, &req, sizeof(req), NULL, NULL);
}

static inline void aqc_wbits(const aqc_dev_t *d, uint32_t off, uint32_t mask, uint32_t shift, uint32_t val) {
    uint32_t cur = aqc_r32(d, off);
    cur = (cur & ~mask) | ((val << shift) & mask);
    aqc_w32(d, off, cur);
}

static uint64_t dma_va_to_iova(const aqc_dev_t *d, uint64_t offset) {
    uint64_t acc = 0;
    for (uint32_t i = 0; i < d->info.dma_seg_count; i++) {
        if (offset < acc + d->info.segs[i].len) {
            return d->info.segs[i].iova + (offset - acc);
        }
        acc += d->info.segs[i].len;
    }
    return 0;
}

static int aqc_art_set(const aqc_dev_t *d, uint8_t idx, uint32_t tag, uint32_t mask, uint32_t action) {
    // Acquire AQC113 Action Resolver Table semaphore (read-to-lock, write-1-to-unlock at 0x03AC)
    int acquired = 0;
    for (int i = 0; i < 10000; i++) {
        if (aqc_r32(d, 0x03ACu) == 1u) {
            acquired = 1;
            break;
        }
        usleep(1);
    }
    if (!acquired) {
        aqc_w32(d, 0x03ACu, 1u);
        dmb_osh();
        for (int i = 0; i < 1000; i++) {
            if (aqc_r32(d, 0x03ACu) == 1u) break;
            usleep(1);
        }
    }
    aqc_w32(d, 0x14000u + (uint32_t)idx * 0x10u, tag);
    aqc_w32(d, 0x14004u + (uint32_t)idx * 0x10u, mask);
    aqc_w32(d, 0x14008u + (uint32_t)idx * 0x10u, action);
    dmb_osh();
    aqc_w32(d, 0x03ACu, 1u); // release semaphore
    dmb_osh();
    return 0;
}

static int aqc_open(aqc_dev_t *d, const char *service_name, uint32_t q, int sidecar) {
    memset(d, 0, sizeof(*d));
    d->q = q;
    d->sidecar = sidecar;
    CFMutableDictionaryRef match = IOServiceMatching(service_name);
    io_service_t svc = IOServiceGetMatchingService(kIOMainPortDefault, match);
    if (!svc) {
        fprintf(stderr, "%s not found in IORegistry\n", service_name);
        return -1;
    }
    kern_return_t kr = IOServiceOpen(svc, mach_task_self(), 0, &d->conn);
    IOObjectRelease(svc);
    if (kr != KERN_SUCCESS) {
        fprintf(stderr, "IOServiceOpen failed: 0x%x\n", kr);
        return -1;
    }
    size_t sz = sizeof(d->info);
    kr = IOConnectCallStructMethod(d->conn, kAqcMethodGetInfo, NULL, 0, &d->info, &sz);
    if (kr != KERN_SUCCESS) {
        fprintf(stderr, "GetInfo failed: 0x%x\n", kr);
        return -1;
    }

    mach_vm_address_t bar_va = 0, dma_va = 0;
    mach_vm_size_t bar_sz = 0, dma_sz = 0;
    kr = IOConnectMapMemory64(d->conn, kAqcMemTypeBar0, mach_task_self(), &bar_va, &bar_sz, kIOMapAnywhere);
    if (kr == KERN_SUCCESS && bar_va && bar_sz >= 0x15000u) {
        d->mmio = (volatile uint32_t *)(uintptr_t)bar_va;
        d->mmio_size = bar_sz;
    } else {
        fprintf(stderr, "WARN: BAR0 map failed (kr=0x%x), falling back to ExternalMethod MMIO\n", kr);
    }

    kr = IOConnectMapMemory64(d->conn, kAqcMemTypeDma, mach_task_self(), &dma_va, &dma_sz, kIOMapAnywhere);
    if (kr != KERN_SUCCESS || !dma_va || dma_sz < AQC_DMA_SLAB_BYTES) {
        fprintf(stderr, "DMA slab map failed: kr=0x%x sz=%llu\n", kr, (unsigned long long)dma_sz);
        return -1;
    }
    d->dma_va = (uint8_t *)(uintptr_t)dma_va;
    d->dma_size = dma_sz;
    memset(d->dma_va, 0, AQC_DMA_SLAB_BYTES);

    // Verify contiguous or per-page safe layout:
    // [0x000000..0x001000) TX ring 0 (256 * 16B = 4 KiB)
    // [0x004000..0x005000) RX ring 0 (256 * 16B = 4 KiB)
    // [0x010000..0x110000) TX bufs (256 * 4 KiB = 1 MiB)
    // [0x110000..0x210000) RX bufs (256 * 4 KiB = 1 MiB)
    d->tx_ring      = (aqc_txd_t *)(d->dma_va + 0x000000u);
    d->tx_ring_iova = dma_va_to_iova(d, 0x000000u);
    d->rx_ring      = (aqc_rxd_t *)(d->dma_va + 0x004000u);
    d->rx_ring_iova = dma_va_to_iova(d, 0x004000u);
    d->tx_bufs      = d->dma_va + 0x010000u;
    d->tx_bufs_iova = dma_va_to_iova(d, 0x010000u);
    d->rx_bufs      = d->dma_va + 0x110000u;
    d->rx_bufs_iova = dma_va_to_iova(d, 0x110000u);
    return 0;
}

static int aqc_init_sidecar_ring(aqc_dev_t *d) {
    uint32_t q = d->q;
    uint32_t tb = tx_base(d);
    uint32_t rb = rx_base(d);

    // 1. Disable ONLY our dedicated queue q (leaves Apple's q=0/8/16 and en0 100% untouched!)
    aqc_wbits(d, tb + 0x08u, 0x80000000u, 31u, 0u);
    aqc_wbits(d, rb + 0x08u, 0x80000000u, 31u, 0u);
    aqc_w32(d, 0x7C28u + q * 0x40u, 0u); // TX ITR(q) = 0
    aqc_w32(d, 0x5A40u + q * 4u, 0u);    // RX ITR(q) = 0
    dmb_osh();
    usleep(1000);

    // 2. Program RX ring q (256 descriptors, 4 KiB buffers, pure poll mode).
    //    Reset RX ring if supported, then ALWAYS sync software head/tail to live HW rx_hd
    //    (AQC113 retains rx_hd across disable/enable on sidecar rings).
    aqc_w32(d, rb + 0x00u, (uint32_t)(d->rx_ring_iova & 0xFFFFFFFFu));
    aqc_w32(d, rb + 0x04u, (uint32_t)(d->rx_ring_iova >> 32));
    aqc_w32(d, rb + 0x08u, (1u << 25) | ((AQC_RING_SZ / 8u) << 3)); // pulse RDM_DESCDRESET
    dmb_osh();
    aqc_w32(d, rb + 0x08u, ((AQC_RING_SZ / 8u) << 3)); // len in 8-desc units, en=0
    aqc_w32(d, rb + 0x18u, (AQC_BUF_SZ / 1024u));      // 4 KiB data buffer, hdr_size=0
    aqc_w32(d, rb + 0x1Cu, 0u);
    for (uint32_t i = 0; i < AQC_RING_SZ; i++) {
        d->rx_ring[i].buf_addr = dma_va_to_iova(d, 0x110000u + (uint64_t)i * AQC_BUF_SZ);
        d->rx_ring[i].hdr_addr = 0;
    }
    dmb_oshst();
    uint32_t hw_rx_hd = aqc_r32(d, rb + 0x0Cu) & AQC_RING_MASK;
    d->rx_head = hw_rx_hd;
    d->rx_tail = (hw_rx_hd + AQC_RING_SZ - 1u) & AQC_RING_MASK;
    aqc_w32(d, rb + 0x10u, d->rx_tail);

    // 3. Program TX ring q (256 descriptors, match Apple's 0x7C08 bit 28 + sync to live HW tx_hd)
    aqc_w32(d, tb + 0x00u, (uint32_t)(d->tx_ring_iova & 0xFFFFFFFFu));
    aqc_w32(d, tb + 0x04u, (uint32_t)(d->tx_ring_iova >> 32));
    aqc_w32(d, tb + 0x08u, (1u << 28) | ((AQC_RING_SZ / 8u) << 3));
    aqc_w32(d, tb + 0x14u, 0x0000000du);
    aqc_w32(d, tb + 0x18u, 0x00000000u);
    aqc_w32(d, tb + 0x1Cu, 0x00104000u);
    uint32_t hw_tx_hd = aqc_r32(d, tb + 0x0Cu) & AQC_RING_MASK;
    d->tx_tail = hw_tx_hd;
    aqc_w32(d, tb + 0x10u, d->tx_tail);

    // 4. Enable RX ring q & TX ring q
    aqc_wbits(d, rb + 0x08u, 0x80000000u, 31u, 1u);
    aqc_wbits(d, tb + 0x08u, 0x80000000u, 31u, 1u);

    // 5. Steer ONLY UDP dst port 4791 -> RX Queue q via unused L4 filter #3 + ART row 15!
    //    Apple uses L4 filters 1 & 2 (PTP 319/320, tag=1) and ART rows 16..26.
    d->saved_art15_tag  = aqc_r32(d, 0x140F0u);
    d->saved_art15_mask = aqc_r32(d, 0x140F4u);
    d->saved_art15_act  = aqc_r32(d, 0x140F8u);
    aqc_w32(d, 0x542Cu, ROCE_V2_UDP_PORT);              // L4 destination port filter #3 = 4791
    aqc_w32(d, 0x652Cu, (2u << 4) | 0x3u);              // L4 filter 3: EN | DP_EN | tag=2
    aqc_art_set(d, 15u, 2u << 21, 7u << 21, (1u << 8) | (q << 2) | 1u); // HOST | RX_INDEX_EN | q
    dmb_osh();
    (void)aqc_r32(d, 0x10u);
    fprintf(stderr, "AQC_SIDECAR q=%u enabled: tx_ctl=0x%08x rx_ctl=0x%08x rx_hd=%u tx_hd=%u art15=0x%08x\n",
            q, aqc_r32(d, tb + 0x08u), aqc_r32(d, rb + 0x08u),
            aqc_r32(d, rb + 0x0Cu) & 0x1FFFu, aqc_r32(d, tb + 0x0Cu) & 0x1FFFu,
            aqc_r32(d, 0x140F8u));
    return 0;
}

static void aqc_cleanup_sidecar_ring(aqc_dev_t *d) {
    if (!d->sidecar) return;
    aqc_w32(d, 0x652Cu, 0u);
    aqc_w32(d, 0x542Cu, 0u);
    if (d->saved_art15_mask != 0u || d->saved_art15_act != 0u) {
        aqc_art_set(d, 15u, d->saved_art15_tag, d->saved_art15_mask, d->saved_art15_act);
    } else {
        aqc_art_set(d, 15u, 0xFFFFFFFFu, 0xFFFFFFFFu, 0u);
    }
    aqc_wbits(d, tx_base(d) + 0x08u, 0x80000000u, 31u, 0u);
    aqc_wbits(d, rx_base(d) + 0x08u, 0x80000000u, 31u, 0u);
    dmb_osh();
}

static inline void aqc_tx_submit(aqc_dev_t *d, uint32_t slot, uint32_t frame_len) {
    uint64_t buf_iova = dma_va_to_iova(d, 0x010000u + (uint64_t)slot * AQC_BUF_SZ);
    aqc_txd_t *txd = &d->tx_ring[slot];
    txd->buf_addr = buf_iova;
    txd->ctl  = 1u | ((frame_len & 0xFFFFu) << 4) | (1u << 21) | (1u << 27); // TXD | BLEN | EOP | WB
    txd->ctl2 = (frame_len << 14);
    dmb_oshst();
    d->tx_tail = (slot + 1u) & AQC_RING_MASK;
    aqc_w32(d, tx_base(d) + 0x10u, d->tx_tail); // Single MMIO doorbell write!
}

static inline void aqc_rx_recycle(aqc_dev_t *d, uint32_t consumed_slot) {
    (void)consumed_slot;
    uint32_t t = d->rx_tail;
    d->rx_ring[t].buf_addr = dma_va_to_iova(d, 0x110000u + (uint64_t)t * AQC_BUF_SZ);
    d->rx_ring[t].hdr_addr = 0;
    dmb_oshst();
    d->rx_tail = (t + 1u) & AQC_RING_MASK;
    aqc_w32(d, rx_base(d) + 0x10u, d->rx_tail);
}

// Poll RX ring q for next UDP/4791 IPv6 RoCEv2 packet. Returns pointer inside RX buf (valid until next refill).
static inline const uint8_t *aqc_rx_poll_roce(aqc_dev_t *d, size_t *out_udp_len, uint32_t *out_slot) {
    for (;;) {
        volatile aqc_rxd_wb_t *wb = (volatile aqc_rxd_wb_t *)&d->rx_ring[d->rx_head];
        uint16_t st = wb->status;
        if ((st & 1u) == 0) return NULL;
        dmb_oshld();
        uint16_t plen = wb->pkt_len;
        uint32_t slot = d->rx_head;
        d->rx_head = (d->rx_head + 1u) & AQC_RING_MASK;

        const uint8_t *pkt = d->rx_bufs + (size_t)slot * AQC_BUF_SZ;
        int is_roce = (plen >= 14 + 40 + 8 + 16 &&
                       pkt[12] == 0x86 && pkt[13] == 0xDD &&
                       pkt[14 + 6] == 17 &&
                       pkt[14 + 40 + 2] == 0x12 && pkt[14 + 40 + 3] == 0xB7);
        if (is_roce) {
            *out_udp_len = (size_t)plen - (14 + 40 + 8);
            *out_slot = slot;
            return pkt + 14 + 40 + 8;
        }
        // Non-RoCE frame: recycle immediately
        aqc_rx_recycle(d, slot);
    }
}

static size_t wrap_l2_ipv6_udp(
    uint8_t *frame,
    const uint8_t src_mac[6],
    const uint8_t dst_mac[6],
    const uint8_t src_ip6[16],
    const uint8_t dst_ip6[16],
    uint16_t src_port,
    uint16_t dst_port,
    size_t udp_payload_len
) {
    memcpy(frame, dst_mac, 6);
    memcpy(frame + 6, src_mac, 6);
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
    memcpy(ip6->src, src_ip6, 16);
    memcpy(ip6->dst, dst_ip6, 16);
    roce_udp_hdr_t *udp = (roce_udp_hdr_t *)(frame + 54);
    udp->src_port = htons(src_port);
    udp->dst_port = htons(dst_port);
    udp->len = htons(udp_len);
    udp->check = 0x0000;
    return 62 + udp_payload_len;
}

static int parse_mac(const char *s, uint8_t out[6]) {
    unsigned int v[6];
    if (sscanf(s, "%x:%x:%x:%x:%x:%x", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5]) != 6) return -1;
    for (int i = 0; i < 6; i++) out[i] = (uint8_t)v[i];
    return 0;
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static uint32_t fnv1a(const uint8_t *p, size_t n) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 16777619u; }
    return h;
}

int main(int argc, char **argv) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    mach_timebase_info_data_t tb;
    mach_timebase_info(&tb);
    g_tb_ns = (double)tb.numer / (double)tb.denom;

    const char *src_mac_s = "";
    const char *dst_mac_s = "";
    const char *local_ip6_s = "";
    const char *peer_ip6_s  = "";
    uint32_t local_qpn = 0x12345u, local_psn = 0x2000u;
    uint32_t remote_qpn = 0, rkey = 0;
    uint64_t remote_vaddr = 0;
    uint32_t size = 64;
    int iters = 2000, warmup = 200, bw_pkts = 0, bw_win = 64, probe_only = 0, diag = 0;
    uint64_t keep_l0_ns = 9000ULL; // default 9 us posted-write L0 keepalive avoids PCIe ASPM L1
    int sidecar_q = 1;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--src-mac") == 0 && i + 1 < argc) src_mac_s = argv[++i];
        else if (strcmp(argv[i], "--dst-mac") == 0 && i + 1 < argc) dst_mac_s = argv[++i];
        else if (strcmp(argv[i], "--local-ip6") == 0 && i + 1 < argc) local_ip6_s = argv[++i];
        else if (strcmp(argv[i], "--peer-ip6") == 0 && i + 1 < argc) peer_ip6_s = argv[++i];
        else if (strcmp(argv[i], "--local-qpn") == 0 && i + 1 < argc) local_qpn = (uint32_t)strtoul(argv[++i], NULL, 0);
        else if (strcmp(argv[i], "--local-psn") == 0 && i + 1 < argc) local_psn = (uint32_t)strtoul(argv[++i], NULL, 0);
        else if (strcmp(argv[i], "--remote-qpn") == 0 && i + 1 < argc) remote_qpn = (uint32_t)strtoul(argv[++i], NULL, 0);
        else if (strcmp(argv[i], "--rkey") == 0 && i + 1 < argc) rkey = (uint32_t)strtoul(argv[++i], NULL, 0);
        else if (strcmp(argv[i], "--vaddr") == 0 && i + 1 < argc) remote_vaddr = strtoull(argv[++i], NULL, 0);
        else if (strcmp(argv[i], "--size") == 0 && i + 1 < argc) size = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = atoi(argv[++i]);
        else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) warmup = atoi(argv[++i]);
        else if (strcmp(argv[i], "--bw-pkts") == 0 && i + 1 < argc) bw_pkts = atoi(argv[++i]);
        else if (strcmp(argv[i], "--bw-win") == 0 && i + 1 < argc) bw_win = atoi(argv[++i]);
        else if (strcmp(argv[i], "--sidecar-q") == 0 && i + 1 < argc) sidecar_q = atoi(argv[++i]);
        else if (strcmp(argv[i], "--keep-l0-ns") == 0 && i + 1 < argc) keep_l0_ns = strtoull(argv[++i], NULL, 0);
        else if (strcmp(argv[i], "--probe-only") == 0) probe_only = 1;
        else if (strcmp(argv[i], "--diag") == 0) diag = 1;
    }

    uint8_t src_mac[6], dst_mac[6];
    struct in6_addr local_in6, peer_in6;
    if (parse_mac(src_mac_s, src_mac) != 0 || parse_mac(dst_mac_s, dst_mac) != 0) return 1;
    if (inet_pton(AF_INET6, local_ip6_s, &local_in6) != 1 ||
        inet_pton(AF_INET6, peer_ip6_s, &peer_in6) != 1) return 1;

    aqc_dev_t dev;
    const char *svc_name = "AqcDirectRing";
    uint32_t q = (sidecar_q >= 0) ? (uint32_t)sidecar_q : 1u;
    if (aqc_open(&dev, svc_name, q, 1) != 0) return 1;
    fprintf(stderr, "AQC_POLL_ROCE svc=%s q=%u pci=%04x:%04x bar0_mmio=%s dma_segs=%u hw_crc32=%d\n",
            svc_name, q, dev.info.vendor_id, dev.info.device_id,
            dev.mmio ? "DIRECT" : "EXTMETHOD", dev.info.dma_seg_count, ROCE_HW_CRC32);
    if (aqc_init_sidecar_ring(&dev) != 0) return 2;
    if (probe_only) {
        printf("PROBE_OK q=%u tx_hd=%u rx_hd=%u\n",
               q, aqc_r32(&dev, tx_base(&dev) + 0x0Cu) & 0x1FFFu, aqc_r32(&dev, rx_base(&dev) + 0x0Cu) & 0x1FFFu);
        aqc_cleanup_sidecar_ring(&dev);
        return 0;
    }

    uint8_t payload[4096];
    uint64_t *write_ns = calloc((size_t)iters, sizeof(uint64_t));
    uint64_t *read_ns  = calloc((size_t)iters, sizeof(uint64_t));
    uint32_t psn = local_psn & 0xFFFFFFu;
    int total = warmup + iters;
    uint32_t last_fnv = 0;

    // 1) Timed RC RDMA_WRITE_ONLY -> poll RX ring 0 directly for hardware ACK
    for (int i = 0; i < total; i++) {
        for (uint32_t b = 0; b < size; b++) payload[b] = (uint8_t)((b * 37u + (uint32_t)i * 13u + 7u) & 0xFFu);
        if (i == total - 1) last_fnv = fnv1a(payload, size);

        uint32_t cur_psn = psn;
        psn = (psn + 1u) & 0xFFFFFFu;
        uint32_t slot = dev.tx_tail;
        uint8_t *frame = dev.tx_bufs + (size_t)slot * AQC_BUF_SZ;
        size_t udp_len = roce_build_rc_write_only_v6(
            frame + 62, local_in6.s6_addr, peer_in6.s6_addr,
            ROCE_V2_UDP_PORT, remote_qpn, cur_psn,
            remote_vaddr, rkey, payload, size, 1
        );
        size_t flen = wrap_l2_ipv6_udp(
            frame, src_mac, dst_mac, local_in6.s6_addr, peer_in6.s6_addr,
            ROCE_V2_UDP_PORT, ROCE_V2_UDP_PORT, udp_len
        );

        uint64_t t0 = now_ns();
        uint64_t next_poke = keep_l0_ns ? (t0 + keep_l0_ns) : UINT64_MAX;
        int poked = 0;
        uint64_t t_tx = 0, t_rxhd = 0;
        uint32_t exp_rxhd = dev.rx_head;
        aqc_tx_submit(&dev, slot, (uint32_t)flen);
        for (;;) {
            if (keep_l0_ns && !poked) {
                uint64_t cur = now_ns();
                if (cur >= next_poke) {
                    aqc_w32(&dev, 0x5A40u + dev.q * 4u, 0u); // single posted MWr keeps PCIe in L0 for RX!
                    poked = 1;
                }
            }
            if (diag && i >= warmup && i < warmup + 25) {
                if (!t_tx && (aqc_r32(&dev, tx_base(&dev) + 0x0Cu) & AQC_RING_MASK) != slot) t_tx = now_ns() - t0;
                if (!t_rxhd && (aqc_r32(&dev, rx_base(&dev) + 0x0Cu) & AQC_RING_MASK) != exp_rxhd) t_rxhd = now_ns() - t0;
            }
            size_t rlen = 0;
            uint32_t rslot = 0;
            const uint8_t *rp = aqc_rx_poll_roce(&dev, &rlen, &rslot);
            if (rp) {
                const roce_bth_t *rbth = (const roce_bth_t *)rp;
                uint32_t rpsn = roce_get_be24(rbth->psn);
                uint32_t rqpn = roce_get_be24(rbth->dst_qpn);
                int ok = (rbth->opcode == IB_OP_RC_ACKNOWLEDGE && rqpn == local_qpn && rpsn == cur_psn);
                uint8_t syn = ((const roce_aeth_t *)(rp + 12))->syndrome;
                aqc_rx_recycle(&dev, rslot);
                if (ok) {
                    if ((syn & 0x60u) != 0) {
                        fprintf(stderr, "WRITE NAK syn=0x%02x psn=0x%x\n", syn, rpsn);
                        return 3;
                    }
                    uint64_t dt = now_ns() - t0;
                    if (diag && i >= warmup && i < warmup + 25) {
                        fprintf(stderr, "DIAG i=%d tx_hd=%.2fus rx_hd=%.2fus rx_wb=%.2fus\n",
                                i - warmup, t_tx / 1e3, t_rxhd / 1e3, dt / 1e3);
                    }
                    if (i >= warmup) write_ns[i - warmup] = dt;
                    break;
                }
            } else if (now_ns() - t0 > 500000000ULL) {
                fprintf(stderr, "POLL WRITE ACK timeout i=%d psn=0x%x tx_hd=%u rx_hd=%u\n",
                        i, cur_psn, aqc_r32(&dev, tx_base(&dev) + 0x0Cu) & 0x1FFFu,
                        aqc_r32(&dev, rx_base(&dev) + 0x0Cu) & 0x1FFFu);
                aqc_cleanup_sidecar_ring(&dev);
                return 4;
            }
        }
    }

    // 2) Timed RC RDMA_READ_REQUEST -> poll RX ring 0 directly + byte-verify
    int read_mismatch = 0;
    for (int i = 0; i < total; i++) {
        uint32_t cur_psn = psn;
        psn = (psn + 1u) & 0xFFFFFFu;
        uint32_t slot = dev.tx_tail;
        uint8_t *frame = dev.tx_bufs + (size_t)slot * AQC_BUF_SZ;
        size_t udp_len = roce_build_rc_read_req_v6(
            frame + 62, local_in6.s6_addr, peer_in6.s6_addr,
            ROCE_V2_UDP_PORT, remote_qpn, cur_psn,
            remote_vaddr, rkey, size
        );
        size_t flen = wrap_l2_ipv6_udp(
            frame, src_mac, dst_mac, local_in6.s6_addr, peer_in6.s6_addr,
            ROCE_V2_UDP_PORT, ROCE_V2_UDP_PORT, udp_len
        );

        uint64_t t0 = now_ns();
        uint64_t next_poke = keep_l0_ns ? (t0 + keep_l0_ns) : UINT64_MAX;
        int poked = 0;
        aqc_tx_submit(&dev, slot, (uint32_t)flen);
        for (;;) {
            if (keep_l0_ns && !poked) {
                uint64_t cur = now_ns();
                if (cur >= next_poke) {
                    aqc_w32(&dev, 0x5A40u + dev.q * 4u, 0u);
                    poked = 1;
                }
            }
            size_t rlen = 0;
            uint32_t rslot = 0;
            const uint8_t *rp = aqc_rx_poll_roce(&dev, &rlen, &rslot);
            if (rp) {
                const roce_bth_t *rbth = (const roce_bth_t *)rp;
                uint32_t rpsn = roce_get_be24(rbth->psn);
                uint32_t rqpn = roce_get_be24(rbth->dst_qpn);
                int ok = (rlen >= 16 + size + 4 && rbth->opcode == IB_OP_RC_RDMA_READ_RESP_ONLY &&
                          rqpn == local_qpn && rpsn == cur_psn);
                int bad = ok ? (memcmp(rp + 16, payload, size) != 0) : 0;
                aqc_rx_recycle(&dev, rslot);
                if (ok) {
                    if (bad) read_mismatch++;
                    uint64_t dt = now_ns() - t0;
                    if (i >= warmup) read_ns[i - warmup] = dt;
                    break;
                }
            } else if (now_ns() - t0 > 500000000ULL) {
                fprintf(stderr, "POLL READ RESP timeout i=%d psn=0x%x tx_hd=%u rx_hd=%u\n",
                        i, cur_psn, aqc_r32(&dev, tx_base(&dev) + 0x0Cu) & 0x1FFFu,
                        aqc_r32(&dev, rx_base(&dev) + 0x0Cu) & 0x1FFFu);
                aqc_cleanup_sidecar_ring(&dev);
                return 5;
            }
        }
    }

    qsort(write_ns, (size_t)iters, sizeof(uint64_t), cmp_u64);
    qsort(read_ns,  (size_t)iters, sizeof(uint64_t), cmp_u64);
    uint64_t wsum = 0, rsum = 0;
    for (int i = 0; i < iters; i++) { wsum += write_ns[i]; rsum += read_ns[i]; }

    printf("AQC_POLL_WRITE size=%u iters=%d hw_crc32=%d fnv=0x%08x rtt_us(min=%.2f p50=%.2f avg=%.2f p95=%.2f p99=%.2f max=%.2f) oneway_p50_us=%.2f\n",
           size, iters, ROCE_HW_CRC32, last_fnv,
           write_ns[0] / 1e3, write_ns[iters / 2] / 1e3, (wsum / (double)iters) / 1e3,
           write_ns[(iters * 95) / 100] / 1e3, write_ns[(iters * 99) / 100] / 1e3, write_ns[iters - 1] / 1e3,
           (write_ns[iters / 2] / 1e3) / 2.0);
    printf("AQC_POLL_READ  size=%u iters=%d hw_crc32=%d mismatches=%d rtt_us(min=%.2f p50=%.2f avg=%.2f p95=%.2f p99=%.2f max=%.2f) oneway_p50_us=%.2f\n",
           size, iters, ROCE_HW_CRC32, read_mismatch,
           read_ns[0] / 1e3, read_ns[iters / 2] / 1e3, (rsum / (double)iters) / 1e3,
           read_ns[(iters * 95) / 100] / 1e3, read_ns[(iters * 99) / 100] / 1e3, read_ns[iters - 1] / 1e3,
           (read_ns[iters / 2] / 1e3) / 2.0);

    // 3) True sliding-window pipelined poll-mode WRITE bandwidth (zero stalls between batches!)
    if (bw_pkts > 0) {
        if (bw_win > 192) bw_win = 192;
        if (bw_win < 8) bw_win = 8;
        int ack_stride = bw_win / 4;
        if (ack_stride < 4) ack_stride = 4;
        if (ack_stride > 32) ack_stride = 32;

        int sent = 0;
        int acked = 0;
        int in_flight = 0;
        uint32_t last_ack_psn = (psn - 1u) & 0xFFFFFFu;
        uint64_t t0 = now_ns();
        uint64_t last_progress = t0;

        while (acked < bw_pkts) {
            int can = bw_win - in_flight;
            int rem = bw_pkts - sent;
            if (can > rem) can = rem;
            if (can > 32) can = 32;

            if (can > 0) {
                for (int k = 0; k < can; k++) {
                    uint32_t cur_psn = psn;
                    psn = (psn + 1u) & 0xFFFFFFu;
                    int idx = sent + k + 1;
                    int ack = ((idx % ack_stride) == 0) || (idx == bw_pkts);
                    uint32_t slot = dev.tx_tail;
                    uint8_t *frame = dev.tx_bufs + (size_t)slot * AQC_BUF_SZ;
                    size_t udp_len = roce_build_rc_write_only_v6(
                        frame + 62, local_in6.s6_addr, peer_in6.s6_addr,
                        ROCE_V2_UDP_PORT, remote_qpn, cur_psn,
                        remote_vaddr + (((uint64_t)(sent + k) * size) & 0x7FFFFu),
                        rkey, payload, size, ack
                    );
                    size_t flen = wrap_l2_ipv6_udp(
                        frame, src_mac, dst_mac, local_in6.s6_addr, peer_in6.s6_addr,
                        ROCE_V2_UDP_PORT, ROCE_V2_UDP_PORT, udp_len
                    );
                    aqc_txd_t *txd = &dev.tx_ring[slot];
                    txd->buf_addr = dma_va_to_iova(&dev, 0x010000u + (uint64_t)slot * AQC_BUF_SZ);
                    txd->ctl  = 1u | (((uint32_t)flen & 0xFFFFu) << 4) | (1u << 21) | (ack ? (1u << 27) : 0u);
                    txd->ctl2 = ((uint32_t)flen << 14);
                    dev.tx_tail = (slot + 1u) & AQC_RING_MASK;
                }
                dmb_oshst();
                aqc_w32(&dev, tx_base(&dev) + 0x10u, dev.tx_tail);
                sent += can;
                in_flight += can;
            }

            // Drain all ready ACKs on RX ring q
            for (;;) {
                size_t rlen = 0;
                uint32_t rslot = 0;
                const uint8_t *rp = aqc_rx_poll_roce(&dev, &rlen, &rslot);
                if (!rp) break;
                const roce_bth_t *rbth = (const roce_bth_t *)rp;
                uint32_t rpsn = roce_get_be24(rbth->psn);
                uint32_t rqpn = roce_get_be24(rbth->dst_qpn);
                int is_ack = (rbth->opcode == IB_OP_RC_ACKNOWLEDGE && rqpn == local_qpn);
                uint8_t syn = ((const roce_aeth_t *)(rp + 12))->syndrome;
                aqc_rx_recycle(&dev, rslot);
                if (is_ack) {
                    if ((syn & 0x60u) != 0) {
                        fprintf(stderr, "BW NAK syn=0x%02x psn=0x%x sent=%d acked=%d\n", syn, rpsn, sent, acked);
                        aqc_cleanup_sidecar_ring(&dev);
                        return 6;
                    }
                    uint32_t adv = (rpsn - last_ack_psn) & 0xFFFFFFu;
                    if (adv > 0 && adv <= (uint32_t)in_flight) {
                        acked += (int)adv;
                        in_flight -= (int)adv;
                        last_ack_psn = rpsn;
                        last_progress = now_ns();
                    }
                }
            }
            if (now_ns() - last_progress > 1000000000ULL) {
                fprintf(stderr, "BW ACK timeout sent=%d acked=%d in_flight=%d tx_hd=%u rx_hd=%u\n",
                        sent, acked, in_flight,
                        aqc_r32(&dev, tx_base(&dev) + 0x0Cu) & 0x1FFFu,
                        aqc_r32(&dev, rx_base(&dev) + 0x0Cu) & 0x1FFFu);
                aqc_cleanup_sidecar_ring(&dev);
                return 7;
            }
        }
        uint64_t dt = now_ns() - t0;
        double bytes = (double)bw_pkts * (double)size;
        double wire_bytes = (double)bw_pkts * (double)(size + 14 + 40 + 8 + 28 + 4 + 4);
        printf("AQC_POLL_BW_WRITE size=%u pkts=%d win=%d elapsed_ms=%.2f gbps=%.3f wire_gbps=%.3f MB_s=%.1f kpps=%.1f\n",
               size, bw_pkts, bw_win, dt / 1e6,
               (bytes * 8.0) / (double)dt,
               (wire_bytes * 8.0) / (double)dt,
               (bytes / (1024.0 * 1024.0)) / ((double)dt / 1e9),
               ((double)bw_pkts / ((double)dt / 1e9)) / 1e3);
    }

    aqc_cleanup_sidecar_ring(&dev);
    free(write_ns);
    free(read_ns);
    IOServiceClose(dev.conn);
    return read_mismatch ? 8 : 0;
}
