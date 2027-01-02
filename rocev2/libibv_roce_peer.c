// Linux libibverbs RoCEv2 RC peer shared library for Zeus AQC113 Ring-1 SoftRoCE.
// ABI v2: auto-GID RoCEv2 discovery (mlx5 + bnxt_re), pipelined 8x2MiB bulk streaming
// (`ibv_peer_send_stream`), and stable non-blocking/timeout return codes.
//
// Build on Odin/z840:
//   gcc -O3 -shared -fPIC -Wall -Wextra libibv_roce_peer.c -o libibv_roce_peer.so -libverbs
#include "libibv_roce_peer.h"

#include <arpa/inet.h>
#include <ifaddrs.h>
#include <infiniband/verbs.h>
#include <netinet/in.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct __attribute__((packed)) {
    uint64_t seq;
    uint32_t nbytes;
    uint32_t tag;
} aqc_msg_hdr_t;

#define AQC_STREAM_MAGIC        0x5354524Du // "STRM"
typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint32_t tag;
    uint64_t seq;
    uint64_t total_len;
} aqc_stream_hdr_t;

#define AQC_MSG_INBOX_HDR_OFF   0x000000ULL
#define AQC_MSG_INBOX_DATA_OFF  0x000040ULL
#define AQC_MSG_OUTBOX_OFF      0x800000ULL
#define AQC_STREAM_SLOTS        8u
#define AQC_STREAM_SLOT_BYTES   (2u * 1024u * 1024u)
#define AQC_MSG_MR_BYTES        (AQC_MSG_OUTBOX_OFF + AQC_STREAM_SLOTS * AQC_STREAM_SLOT_BYTES) // 24 MiB

struct ibv_roce_peer {
    struct ibv_context *ctx;
    struct ibv_pd *pd;
    struct ibv_cq *cq;
    struct ibv_qp *qp;
    struct ibv_mr *mr;
    uint8_t *buf;
    int gid_idx;
    enum ibv_mtu mtu;
    uint32_t local_psn;
    uint32_t send_in_flight;
    uint32_t outbox_slot;
    uint32_t max_inline_data;
    char gid_hex[33];
};

static uint64_t now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)ts.tv_nsec / 1000000ULL;
}

static int hex_to_gid(const char *hex, union ibv_gid *gid) {
    if (!hex || strlen(hex) != 32) return -1;
    for (int i = 0; i < 16; i++) {
        unsigned int v;
        if (sscanf(hex + i * 2, "%2x", &v) != 1) return -1;
        gid->raw[i] = (uint8_t)v;
    }
    return 0;
}

uint32_t ibv_peer_abi_version(void) {
    return AQC_ROCE_ABI_VERSION;
}

int ibv_peer_find_rocev2_ll_gid(const char *dev_name) {
    if (!dev_name || !dev_name[0]) return AQC_ERR_PARAM;
    int num = 0;
    struct ibv_device **devs = ibv_get_device_list(&num);
    if (!devs) return AQC_ERR_IO;
    struct ibv_device *chosen = NULL;
    for (int i = 0; i < num; i++) {
        if (strcmp(ibv_get_device_name(devs[i]), dev_name) == 0) {
            chosen = devs[i];
            break;
        }
    }
    if (!chosen) {
        ibv_free_device_list(devs);
        return AQC_ERR_IO;
    }
    struct ibv_context *ctx = ibv_open_device(chosen);
    ibv_free_device_list(devs);
    if (!ctx) return AQC_ERR_IO;

    struct ibv_port_attr pattr;
    if (ibv_query_port(ctx, 1, &pattr) != 0) {
        ibv_close_device(ctx);
        return AQC_ERR_IO;
    }

    int fallback = AQC_ERR_IO;
    int matched_live = AQC_ERR_IO;
    struct ifaddrs *ifas = NULL;
    (void)getifaddrs(&ifas);

    for (int idx = 0; idx < pattr.gid_tbl_len; idx++) {
        union ibv_gid gid;
        if (ibv_query_gid(ctx, 1, idx, &gid) != 0) continue;
        // Require IPv6 link-local (fe80::)
        if (gid.raw[0] != 0xfeu || gid.raw[1] != 0x80u) continue;

        char path[256];
        snprintf(path, sizeof(path), "/sys/class/infiniband/%s/ports/1/gid_attrs/types/%d", dev_name, idx);
        FILE *fp = fopen(path, "r");
        if (!fp) continue;
        char line[64] = {0};
        int is_v2 = (fgets(line, sizeof(line), fp) != NULL && strstr(line, "RoCE v2") != NULL);
        fclose(fp);
        if (!is_v2) continue;

        if (fallback < 0) fallback = idx;

        // Prefer a GID whose IPv6 link-local address is actually assigned to its Linux netdev
        // (avoids stale kernel EUI-64 GIDs when NetworkManager assigns stable-privacy addresses).
        char ndev[64] = {0};
        snprintf(path, sizeof(path), "/sys/class/infiniband/%s/ports/1/gid_attrs/ndevs/%d", dev_name, idx);
        FILE *nfp = fopen(path, "r");
        if (nfp) {
            if (fgets(ndev, sizeof(ndev), nfp) != NULL) {
                size_t l = strlen(ndev);
                while (l > 0 && (ndev[l - 1] == '\n' || ndev[l - 1] == '\r')) ndev[--l] = '\0';
            }
            fclose(nfp);
        }
        if (ifas && ndev[0]) {
            for (struct ifaddrs *ifa = ifas; ifa; ifa = ifa->ifa_next) {
                if (!ifa->ifa_addr || ifa->ifa_addr->sa_family != AF_INET6) continue;
                if (strcmp(ifa->ifa_name, ndev) != 0) continue;
                const struct sockaddr_in6 *s6 = (const struct sockaddr_in6 *)ifa->ifa_addr;
                if (memcmp(&s6->sin6_addr, gid.raw, 16) == 0) {
                    matched_live = idx;
                    break;
                }
            }
        }
        if (matched_live >= 0) break;
    }

    if (ifas) freeifaddrs(ifas);
    ibv_close_device(ctx);
    return (matched_live >= 0) ? matched_live : fallback;
}

ibv_roce_peer_t *ibv_peer_open(const char *dev_name, int gid_idx, int mtu_bytes) {
    if (!dev_name || !dev_name[0]) return NULL;
    if (gid_idx < 0) {
        gid_idx = ibv_peer_find_rocev2_ll_gid(dev_name);
        if (gid_idx < 0) {
            fprintf(stderr, "libibv_roce_peer: failed to auto-find RoCEv2 link-local GID on %s\n", dev_name);
            return NULL;
        }
    }

    ibv_roce_peer_t *p = (ibv_roce_peer_t *)calloc(1, sizeof(*p));
    if (!p) return NULL;
    p->gid_idx = gid_idx;
    p->mtu = (mtu_bytes == 4096) ? IBV_MTU_4096 : (mtu_bytes == 2048 ? IBV_MTU_2048 : IBV_MTU_1024);
    p->local_psn = 0x1000u;

    int num = 0;
    struct ibv_device **devs = ibv_get_device_list(&num);
    struct ibv_device *chosen = NULL;
    for (int i = 0; i < num; i++) {
        if (strcmp(ibv_get_device_name(devs[i]), dev_name) == 0) {
            chosen = devs[i];
            break;
        }
    }
    if (!chosen) {
        fprintf(stderr, "libibv_roce_peer: device %s not found\n", dev_name);
        ibv_free_device_list(devs);
        free(p);
        return NULL;
    }
    p->ctx = ibv_open_device(chosen);
    ibv_free_device_list(devs);
    if (!p->ctx) { free(p); return NULL; }

    p->pd = ibv_alloc_pd(p->ctx);
    p->cq = ibv_create_cq(p->ctx, 256, NULL, NULL, 0);
    if (posix_memalign((void **)&p->buf, 4096, AQC_MSG_MR_BYTES) != 0) {
        ibv_peer_close(p);
        return NULL;
    }
    memset(p->buf, 0, AQC_MSG_MR_BYTES);
    p->mr = ibv_reg_mr(p->pd, p->buf, AQC_MSG_MR_BYTES,
                       IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ);
    if (!p->mr) {
        fprintf(stderr, "libibv_roce_peer: ibv_reg_mr(%llu bytes) failed (check ulimit -l)\n",
                (unsigned long long)AQC_MSG_MR_BYTES);
        ibv_peer_close(p);
        return NULL;
    }

    struct ibv_qp_init_attr init = {
        .send_cq = p->cq,
        .recv_cq = p->cq,
        .qp_type = IBV_QPT_RC,
        .cap = {
            .max_send_wr = 128,
            .max_recv_wr = 64,
            .max_send_sge = 2,
            .max_recv_sge = 1,
            .max_inline_data = 256,
        },
    };
    p->qp = ibv_create_qp(p->pd, &init);
    if (!p->qp) {
        init.cap.max_inline_data = 0;
        p->qp = ibv_create_qp(p->pd, &init);
    }
    if (!p->qp) {
        ibv_peer_close(p);
        return NULL;
    }
    p->max_inline_data = init.cap.max_inline_data;

    struct ibv_qp_attr attr = {
        .qp_state = IBV_QPS_INIT,
        .pkey_index = 0,
        .port_num = 1,
        .qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ,
    };
    if (ibv_modify_qp(p->qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
        fprintf(stderr, "libibv_roce_peer: INIT failed\n");
        ibv_peer_close(p);
        return NULL;
    }

    union ibv_gid gid;
    ibv_query_gid(p->ctx, 1, gid_idx, &gid);
    for (int i = 0; i < 16; i++) sprintf(p->gid_hex + i * 2, "%02x", gid.raw[i]);
    p->gid_hex[32] = '\0';
    return p;
}

uint32_t    ibv_peer_qpn(const ibv_roce_peer_t *p)       { return p->qp->qp_num; }
uint32_t    ibv_peer_psn(const ibv_roce_peer_t *p)       { return p->local_psn; }
uint32_t    ibv_peer_rkey(const ibv_roce_peer_t *p)      { return p->mr->rkey; }
uint64_t    ibv_peer_vaddr(const ibv_roce_peer_t *p)     { return (uint64_t)(uintptr_t)p->buf; }
const char *ibv_peer_gid(const ibv_roce_peer_t *p)       { return p->gid_hex; }
int         ibv_peer_gid_index(const ibv_roce_peer_t *p) { return p->gid_idx; }

int ibv_peer_connect(ibv_roce_peer_t *p, uint32_t rem_qpn, uint32_t rem_psn, const char *rem_gid_hex) {
    if (!p) return AQC_ERR_PARAM;
    union ibv_gid dg;
    if (hex_to_gid(rem_gid_hex, &dg) != 0) return AQC_ERR_PARAM;

    struct ibv_qp_attr rtr = {
        .qp_state = IBV_QPS_RTR,
        .path_mtu = p->mtu,
        .dest_qp_num = rem_qpn,
        .rq_psn = rem_psn & 0xFFFFFFu,
        .max_dest_rd_atomic = 4,
        .min_rnr_timer = 12,
        .ah_attr = {
            .is_global = 1,
            .port_num = 1,
            .grh = { .dgid = dg, .sgid_index = (uint8_t)p->gid_idx, .hop_limit = 64 },
        },
    };
    if (ibv_modify_qp(p->qp, &rtr,
                      IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                      IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) {
        return AQC_ERR_IO;
    }

    struct ibv_qp_attr rts = {
        .qp_state = IBV_QPS_RTS,
        .sq_psn = p->local_psn,
        .timeout = 14,
        .retry_cnt = 7,
        .rnr_retry = 7,
        .max_rd_atomic = 4,
    };
    if (ibv_modify_qp(p->qp, &rts,
                      IBV_QP_STATE | IBV_QP_SQ_PSN | IBV_QP_TIMEOUT |
                      IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
        return AQC_ERR_IO;
    }
    return 0;
}

int ibv_peer_recv_msg(
    ibv_roce_peer_t *p,
    uint64_t expected_seq,
    uint32_t *out_tag,
    void *dst_buf,
    uint32_t max_len,
    uint32_t timeout_ms
) {
    if (!p) return AQC_ERR_PARAM;
    volatile aqc_msg_hdr_t *hdr = (volatile aqc_msg_hdr_t *)(p->buf + AQC_MSG_INBOX_HDR_OFF);
    if (timeout_ms == 0) {
        uint64_t cur_seq = __atomic_load_n(&hdr->seq, __ATOMIC_ACQUIRE);
        if (expected_seq == 0 ? (cur_seq == 0) : (cur_seq != expected_seq)) return AQC_ERR_AGAIN;
    } else {
        uint64_t deadline = now_ms() + timeout_ms;
        for (;;) {
            uint64_t cur_seq = __atomic_load_n(&hdr->seq, __ATOMIC_ACQUIRE);
            if (expected_seq == 0 ? (cur_seq != 0) : (cur_seq == expected_seq)) break;
            if (now_ms() >= deadline) return AQC_ERR_TIMEOUT;
#if defined(__x86_64__)
            __builtin_ia32_pause();
#endif
        }
    }
    uint32_t nbytes = hdr->nbytes;
    uint32_t tag = hdr->tag;
    if (nbytes > max_len) return AQC_ERR_OVERFLOW;
    if (nbytes > 0) memcpy(dst_buf, p->buf + AQC_MSG_INBOX_DATA_OFF, nbytes);
    if (out_tag) *out_tag = tag;
    return (int)nbytes;
}

static int ibv_peer_drain_cq(ibv_roce_peer_t *p, uint32_t target_in_flight, uint64_t timeout_ms) {
    uint64_t deadline = timeout_ms ? (now_ms() + timeout_ms) : 0ULL;
    for (;;) {
        struct ibv_wc wcs[16];
        int n = ibv_poll_cq(p->cq, 16, wcs);
        if (n < 0) return AQC_ERR_IO;
        for (int i = 0; i < n; i++) {
            if (wcs[i].status != IBV_WC_SUCCESS) {
                fprintf(stderr, "libibv_roce_peer: send WC error status=%d (%s)\n",
                        wcs[i].status, ibv_wc_status_str(wcs[i].status));
                return AQC_ERR_PROTO;
            }
            if (p->send_in_flight > 0) p->send_in_flight--;
        }
        if (p->send_in_flight <= target_in_flight) return 0;
        if (timeout_ms == 0) return AQC_ERR_AGAIN;
        if (now_ms() >= deadline) return AQC_ERR_TIMEOUT;
    }
}

int ibv_peer_send_msg(ibv_roce_peer_t *p, uint64_t seq, uint32_t tag, const void *src_buf, uint32_t len) {
    if (!p) return AQC_ERR_PARAM;
    uint32_t total = (uint32_t)sizeof(aqc_msg_hdr_t) + len;
    if (total > (AQC_MSG_MR_BYTES - AQC_MSG_OUTBOX_OFF)) return AQC_ERR_PARAM;

    aqc_msg_hdr_t hdr = { .seq = seq, .nbytes = len, .tag = tag };

    // Oversized message (> 2 MiB slot): drain outbox, send at offset 0, wait for completion.
    if (total > AQC_STREAM_SLOT_BYTES) {
        int drc = ibv_peer_drain_cq(p, 0, 5000ULL);
        if (drc != 0) return drc;
        uint8_t *out = p->buf + AQC_MSG_OUTBOX_OFF;
        memcpy(out, &hdr, sizeof(hdr));
        if (len > 0) memcpy(out + sizeof(hdr), src_buf, len);
        struct ibv_sge sge = {
            .addr = (uint64_t)(uintptr_t)out,
            .length = total,
            .lkey = p->mr->lkey,
        };
        struct ibv_send_wr wr = {
            .wr_id = seq,
            .sg_list = &sge,
            .num_sge = 1,
            .opcode = IBV_WR_SEND,
            .send_flags = IBV_SEND_SIGNALED,
        };
        struct ibv_send_wr *bad = NULL;
        if (ibv_post_send(p->qp, &wr, &bad) != 0) return AQC_ERR_IO;
        p->send_in_flight++;
        return ibv_peer_drain_cq(p, 0, 5000ULL);
    }

    // Normal message (<= 2 MiB): async 8-slot ring + IBV_SEND_INLINE when eligible.
    if (p->send_in_flight >= AQC_STREAM_SLOTS - 1u) {
        int drc = ibv_peer_drain_cq(p, AQC_STREAM_SLOTS - 2u, 5000ULL);
        if (drc != 0) return drc;
    } else {
        (void)ibv_peer_drain_cq(p, AQC_STREAM_SLOTS - 1u, 0ULL);
    }

    uint32_t slot = p->outbox_slot & (AQC_STREAM_SLOTS - 1u);
    uint8_t *out = p->buf + AQC_MSG_OUTBOX_OFF + (uint64_t)slot * AQC_STREAM_SLOT_BYTES;
    memcpy(out, &hdr, sizeof(hdr));
    if (len > 0) memcpy(out + sizeof(hdr), src_buf, len);

    unsigned int flags = IBV_SEND_SIGNALED;
    if (total <= p->max_inline_data) flags |= IBV_SEND_INLINE;

    struct ibv_sge sge = {
        .addr = (uint64_t)(uintptr_t)out,
        .length = total,
        .lkey = p->mr->lkey,
    };
    struct ibv_send_wr wr = {
        .wr_id = seq,
        .sg_list = &sge,
        .num_sge = 1,
        .opcode = IBV_WR_SEND,
        .send_flags = flags,
    };
    struct ibv_send_wr *bad = NULL;
    if (ibv_post_send(p->qp, &wr, &bad) != 0) return AQC_ERR_IO;
    p->send_in_flight++;
    p->outbox_slot = (p->outbox_slot + 1u) & (AQC_STREAM_SLOTS - 1u);
    (void)ibv_peer_drain_cq(p, 0, 0ULL);
    return 0;
}

int ibv_peer_send_stream(
    ibv_roce_peer_t *p,
    uint64_t seq,
    uint32_t tag,
    const void *src_buf,
    uint64_t total_len
) {
    if (!p || (!src_buf && total_len > 0)) return AQC_ERR_PARAM;
    if (p->send_in_flight > 0) {
        int drc = ibv_peer_drain_cq(p, 0, 5000ULL);
        if (drc != 0) return drc;
    }
    const uint8_t *src = (const uint8_t *)src_buf;
    const uint32_t max_in_flight = 4u; // <= AQC_STREAM_SLOTS (8) so slots never alias in flight
    uint64_t sent_bytes = 0;
    uint64_t chunk_idx = 0;
    uint32_t in_flight = 0;
    int first = 1;

    while (first || sent_bytes < total_len) {
        // Reclaim completions whenever pipeline is full
        while (in_flight >= max_in_flight) {
            struct ibv_wc wcs[8];
            uint64_t deadline = now_ms() + 10000ULL;
            int n = 0;
            while ((n = ibv_poll_cq(p->cq, 8, wcs)) == 0) {
                if (now_ms() >= deadline) return AQC_ERR_TIMEOUT;
            }
            if (n < 0) return AQC_ERR_IO;
            for (int i = 0; i < n; i++) {
                if (wcs[i].status != IBV_WC_SUCCESS) {
                    fprintf(stderr, "libibv_roce_peer: stream WC error status=%d (%s) wr=%llu\n",
                            wcs[i].status, ibv_wc_status_str(wcs[i].status),
                            (unsigned long long)wcs[i].wr_id);
                    return AQC_ERR_PROTO;
                }
                if (in_flight > 0) in_flight--;
            }
        }

        uint32_t slot = (uint32_t)(chunk_idx % AQC_STREAM_SLOTS);
        uint8_t *out = p->buf + AQC_MSG_OUTBOX_OFF + (uint64_t)slot * AQC_STREAM_SLOT_BYTES;
        uint32_t wr_len = 0;

        if (first) {
            aqc_stream_hdr_t hdr = {
                .magic = AQC_STREAM_MAGIC,
                .tag = tag,
                .seq = seq,
                .total_len = total_len,
            };
            memcpy(out, &hdr, sizeof(hdr));
            wr_len = (uint32_t)sizeof(hdr);
            uint64_t cap = AQC_STREAM_SLOT_BYTES - (uint64_t)sizeof(hdr);
            uint64_t take = (total_len - sent_bytes > cap) ? cap : (total_len - sent_bytes);
            if (take > 0) {
                memcpy(out + wr_len, src + sent_bytes, (size_t)take);
                wr_len += (uint32_t)take;
                sent_bytes += take;
            }
            first = 0;
        } else {
            uint64_t rem = total_len - sent_bytes;
            uint64_t take = (rem > AQC_STREAM_SLOT_BYTES) ? AQC_STREAM_SLOT_BYTES : rem;
            memcpy(out, src + sent_bytes, (size_t)take);
            wr_len = (uint32_t)take;
            sent_bytes += take;
        }

        struct ibv_sge sge = {
            .addr = (uint64_t)(uintptr_t)out,
            .length = wr_len,
            .lkey = p->mr->lkey,
        };
        struct ibv_send_wr wr = {
            .wr_id = chunk_idx,
            .sg_list = &sge,
            .num_sge = 1,
            .opcode = IBV_WR_SEND,
            .send_flags = IBV_SEND_SIGNALED,
        };
        struct ibv_send_wr *bad = NULL;
        if (ibv_post_send(p->qp, &wr, &bad) != 0) return AQC_ERR_IO;
        in_flight++;
        chunk_idx++;

        // Opportunistic non-blocking drain to keep CQ tidy
        struct ibv_wc wcs[8];
        int n = ibv_poll_cq(p->cq, 8, wcs);
        if (n < 0) return AQC_ERR_IO;
        for (int i = 0; i < n; i++) {
            if (wcs[i].status != IBV_WC_SUCCESS) {
                fprintf(stderr, "libibv_roce_peer: stream WC error status=%d (%s) wr=%llu\n",
                        wcs[i].status, ibv_wc_status_str(wcs[i].status),
                        (unsigned long long)wcs[i].wr_id);
                return AQC_ERR_PROTO;
            }
            if (in_flight > 0) in_flight--;
        }
    }

    // Drain remaining in-flight WRs
    uint64_t deadline = now_ms() + 15000ULL;
    while (in_flight > 0) {
        struct ibv_wc wcs[8];
        int n = ibv_poll_cq(p->cq, 8, wcs);
        if (n < 0) return AQC_ERR_IO;
        if (n == 0) {
            if (now_ms() >= deadline) return AQC_ERR_TIMEOUT;
            continue;
        }
        for (int i = 0; i < n; i++) {
            if (wcs[i].status != IBV_WC_SUCCESS) {
                fprintf(stderr, "libibv_roce_peer: stream drain WC error status=%d (%s)\n",
                        wcs[i].status, ibv_wc_status_str(wcs[i].status));
                return AQC_ERR_PROTO;
            }
            if (in_flight > 0) in_flight--;
        }
    }
    return 0;
}

void ibv_peer_close(ibv_roce_peer_t *p) {
    if (!p) return;
    if (p->cq && p->send_in_flight > 0) (void)ibv_peer_drain_cq(p, 0, 500ULL);
    if (p->qp) ibv_destroy_qp(p->qp);
    if (p->mr) ibv_dereg_mr(p->mr);
    if (p->cq) ibv_destroy_cq(p->cq);
    if (p->pd) ibv_dealloc_pd(p->pd);
    if (p->ctx) ibv_close_device(p->ctx);
    free(p->buf);
    free(p);
}
