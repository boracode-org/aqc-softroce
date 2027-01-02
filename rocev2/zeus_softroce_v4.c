// macOS userspace SoftRoCE RC initiator over IPv4 UDP/4791 (keeps en0 100% live!).
// TX: SOCK_RAW + IP_HDRINCL (deterministic ip_id + DF for hardware mlx5 ICRC) using standard POSIX sendto().
// RX: Standard SOCK_DGRAM bound to local_ip:4791.
//
// Usage:
//   sudo ./zeus_softroce_v4 <ifname> <src_ip4> <dst_ip4> <ctrl_ip> <ctrl_port>
//       <size> <iters> <warmup> <mode: write|read|bw_write> [bw_pkts] [bw_win] [batch] [tos_hex]
#define _DARWIN_C_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <net/if.h>
#include <netinet/in.h>
#include <netinet/ip.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include "roce_wire.h"

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static uint64_t fnv1a(const uint8_t *p, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

// macOS raw IP_HDRINCL expects ip_len and ip_off in HOST byte order!
static inline void fixup_bsd_ip_hdr(uint8_t *pkt) {
    struct ip *ip = (struct ip *)pkt;
    ip->ip_len = ntohs(ip->ip_len);
    ip->ip_off = ntohs(ip->ip_off);
}

static int wait_ack_v4(int rx_fd, uint32_t expected_psn, uint8_t *rx_buf, size_t rx_cap,
                       uint8_t *out_opcode, uint8_t *out_data, size_t *out_dlen, int spin) {
    uint64_t deadline = now_ns() + 500000000ULL;
    while (now_ns() < deadline) {
        ssize_t n = recv(rx_fd, rx_buf, rx_cap, spin ? MSG_DONTWAIT : 0);
        if (n < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) continue;
            return -1;
        }
        if (n < 16) continue;
        const roce_bth_t *bth = (const roce_bth_t *)rx_buf;
        uint32_t psn = roce_get_be24(bth->psn);
        if (bth->opcode == IB_OP_RC_ACKNOWLEDGE && n >= 20) {
            if (psn == (expected_psn & 0xFFFFFFu)) {
                const roce_aeth_t *aeth = (const roce_aeth_t *)(rx_buf + 12);
                *out_opcode = bth->opcode;
                if (out_dlen) *out_dlen = 0;
                return (int)(aeth->syndrome >> 5);
            }
        } else if (bth->opcode == IB_OP_RC_RDMA_READ_RESP_ONLY && n >= 20) {
            if (psn == (expected_psn & 0xFFFFFFu)) {
                const roce_aeth_t *aeth = (const roce_aeth_t *)(rx_buf + 12);
                uint32_t pad = (bth->se_m_pad_tver >> 4) & 3u;
                size_t dlen = (size_t)n - 16u - 4u - pad;
                if (out_data && out_dlen) {
                    size_t cpy = dlen < *out_dlen ? dlen : *out_dlen;
                    memcpy(out_data, rx_buf + 16, cpy);
                    *out_dlen = dlen;
                }
                *out_opcode = bth->opcode;
                return (int)(aeth->syndrome >> 5);
            }
        }
    }
    return -2;
}

int main(int argc, char **argv) {
    if (argc < 12) {
        fprintf(stderr, "usage: %s <ifname> <src_ip4> <dst_ip4> <local_qpn_hex> <local_psn_hex> "
                "<rem_qpn_hex> <rkey_hex> <vaddr_hex> <size> <iters> <warmup> <write|read|bw_write> "
                "[bw_pkts] [bw_win] [batch] [tos_hex] [spin]\n", argv[0]);
        return 1;
    }
    const char *ifname = argv[1];
    const char *src_ip_s = argv[2];
    const char *dst_ip_s = argv[3];
    uint32_t local_qpn = (uint32_t)strtoul(argv[4], NULL, 0);
    uint32_t local_psn = (uint32_t)strtoul(argv[5], NULL, 0);
    uint32_t rem_qpn   = (uint32_t)strtoul(argv[6], NULL, 0);
    uint32_t rem_rkey  = (uint32_t)strtoul(argv[7], NULL, 0);
    unsigned long long rem_vaddr = strtoull(argv[8], NULL, 0);
    uint32_t size = (uint32_t)atoi(argv[9]);
    int iters = atoi(argv[10]);
    int warmup = atoi(argv[11]);
    const char *mode = argv[12];
    int bw_pkts = argc > 13 ? atoi(argv[13]) : 50000;
    int bw_win  = argc > 14 ? atoi(argv[14]) : 64;
    int batch   = argc > 15 ? atoi(argv[15]) : 16;
    uint8_t tos = argc > 16 ? (uint8_t)strtoul(argv[16], NULL, 0) : 0x00u;
    int spin    = argc > 17 ? atoi(argv[17]) : 1;
    (void)local_qpn;

    if (batch < 1) batch = 1;
    if (batch > 64) batch = 64;

    uint8_t src_ip[4], dst_ip[4];
    if (inet_pton(AF_INET, src_ip_s, src_ip) != 1 || inet_pton(AF_INET, dst_ip_s, dst_ip) != 1) {
        fprintf(stderr, "invalid IPv4 addr\n");
        return 1;
    }
    unsigned int ifidx = if_nametoindex(ifname);
    if (!ifidx) { perror("if_nametoindex"); return 1; }

    int rx_fd = socket(AF_INET, SOCK_DGRAM, 0);
    if (rx_fd < 0) { perror("rx socket"); return 1; }
    int one = 1;
    setsockopt(rx_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    setsockopt(rx_fd, SOL_SOCKET, SO_REUSEPORT, &one, sizeof(one));
    int rcvbuf = 4 * 1024 * 1024;
    setsockopt(rx_fd, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof(rcvbuf));
    if (!spin) {
        struct timeval tv = { .tv_sec = 0, .tv_usec = 200000 };
        setsockopt(rx_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    }
    struct sockaddr_in rx_sa = {0};
    rx_sa.sin_family = AF_INET;
    rx_sa.sin_port = htons(ROCE_V2_UDP_PORT);
    memcpy(&rx_sa.sin_addr, src_ip, 4);
    if (bind(rx_fd, (struct sockaddr *)&rx_sa, sizeof(rx_sa)) < 0) { perror("bind rx 4791"); return 1; }

    int tx_fd = socket(AF_INET, SOCK_RAW, IPPROTO_UDP);
    if (tx_fd < 0) { perror("tx raw socket"); return 1; }
    if (setsockopt(tx_fd, IPPROTO_IP, IP_HDRINCL, &one, sizeof(one)) < 0) { perror("IP_HDRINCL"); return 1; }
    setsockopt(tx_fd, IPPROTO_IP, IP_BOUND_IF, &ifidx, sizeof(ifidx));
    int sndbuf = 4 * 1024 * 1024;
    setsockopt(tx_fd, SOL_SOCKET, SO_SNDBUF, &sndbuf, sizeof(sndbuf));
    if (tos != 0) {
        int svc = NET_SERVICE_TYPE_VO;
        setsockopt(tx_fd, SOL_SOCKET, SO_NET_SERVICE_TYPE, &svc, sizeof(svc));
    }

    struct sockaddr_in dst_sa = {0};
    dst_sa.sin_family = AF_INET;
    dst_sa.sin_port = htons(ROCE_V2_UDP_PORT);
    memcpy(&dst_sa.sin_addr, dst_ip, 4);

    uint16_t src_port = 52479;
    printf("Connected IPv4 SoftRoCE (HW_CRC32=%d, tos=0x%02x, batch=%d, spin=%d): %s -> %s rem_qpn=0x%x vaddr=0x%llx rkey=0x%x\n",
           ROCE_HW_CRC32, tos, batch, spin, src_ip_s, dst_ip_s, rem_qpn, rem_vaddr, rem_rkey);

    uint8_t payload[4096];
    for (uint32_t i = 0; i < size; i++) payload[i] = (uint8_t)((i * 37u + 0xA5u) & 0xFFu);
    uint64_t expected_hash = fnv1a(payload, size);

    uint8_t rx_buf[4096];
    uint32_t psn = local_psn;

    if (strcmp(mode, "bw_write") == 0) {
        uint8_t pkt[4200];

        int in_flight = 0;
        int acked = 0;
        int sent = 0;
        int timeouts = 0;
        uint32_t last_ack_psn = (psn - 1u) & 0xFFFFFFu;

        uint64_t t0 = now_ns();
        while (acked < bw_pkts) {
            int can_send = bw_win - in_flight;
            int rem = bw_pkts - sent;
            if (can_send > rem) can_send = rem;
            if (can_send > batch) can_send = batch;

            if (can_send > 0) {
                for (int b = 0; b < can_send; b++) {
                    int ask_ack = ((sent + 1) % (bw_win / 2 > 0 ? bw_win / 2 : 1) == 0) || (sent + 1 == bw_pkts);
                    size_t pkt_len = roce_build_rc_write_only_v4(
                        pkt, src_ip, dst_ip, src_port, rem_qpn, psn,
                        rem_vaddr, rem_rkey, payload, size, ask_ack, tos);
                    fixup_bsd_ip_hdr(pkt);
                    ssize_t sc = sendto(tx_fd, pkt, pkt_len, 0, (struct sockaddr *)&dst_sa, sizeof(dst_sa));
                    if (sc < 0) {
                        if (errno == ENOBUFS || errno == EAGAIN) {
                            break;
                        }
                        perror("sendto");
                        break;
                    }
                    psn = (psn + 1u) & 0xFFFFFFu;
                    sent++;
                    in_flight++;
                }
            }

            // Drain any pending ACKs non-blocking
            int got_any = 0;
            for (;;) {
                ssize_t rn = recv(rx_fd, rx_buf, sizeof(rx_buf), MSG_DONTWAIT);
                if (rn < 0) break;
                if (rn >= 20 && rx_buf[0] == IB_OP_RC_ACKNOWLEDGE) {
                    const roce_bth_t *bth = (const roce_bth_t *)rx_buf;
                    const roce_aeth_t *aeth = (const roce_aeth_t *)(rx_buf + 12);
                    uint32_t apsn = roce_get_be24(bth->psn);
                    int syn = (aeth->syndrome >> 5) & 7;
                    if (syn == 0) {
                        uint32_t adv = (apsn - last_ack_psn) & 0xFFFFFFu;
                        if (adv > 0 && adv <= (uint32_t)in_flight) {
                            acked += (int)adv;
                            in_flight -= (int)adv;
                            last_ack_psn = apsn;
                            got_any = 1;
                        }
                    } else {
                        fprintf(stderr, "NAK syn=%d apsn=%u\n", syn, apsn);
                        timeouts++;
                        goto bw_done;
                    }
                }
            }
            if (!got_any && in_flight >= bw_win) {
                if (now_ns() - t0 > 15000000000ULL) { timeouts++; break; }
            }
        }
    bw_done:;
        uint64_t t1 = now_ns();
        double sec = (double)(t1 - t0) / 1e9;
        double bytes = (double)acked * (double)size;
        double gbps = (bytes * 8.0) / (sec * 1e9);
        double wire_gbps = ((double)acked * (double)(size + 14 + 20 + 8 + 28 + 4 + 4) * 8.0) / (sec * 1e9);
        printf("RESULT mode=bw_write_v4 size=%u pkts=%d/%d win=%d batch=%d tos=0x%02x sec=%.4f "
               "payload_gbps=%.3f wire_gbps=%.3f mbps=%.1f kpps=%.1f timeouts=%d\n",
               size, acked, bw_pkts, bw_win, batch, tos, sec, gbps, wire_gbps, bytes / (sec * 1e6),
               (double)acked / (sec * 1e3), timeouts);
    } else {
        uint64_t *rtts = (uint64_t *)calloc((size_t)iters, sizeof(uint64_t));
        uint8_t pkt[4200];
        uint8_t rdata[4096];
        int total = warmup + iters;
        int errs = 0;

        if (strcmp(mode, "read") == 0) {
            size_t flen = roce_build_rc_write_only_v4(
                pkt, src_ip, dst_ip, src_port, rem_qpn, psn,
                rem_vaddr, rem_rkey, payload, size, 1, tos);
            fixup_bsd_ip_hdr(pkt);
            sendto(tx_fd, pkt, flen, 0, (struct sockaddr *)&dst_sa, sizeof(dst_sa));
            uint8_t op = 0;
            int syn = wait_ack_v4(rx_fd, psn, rx_buf, sizeof(rx_buf), &op, NULL, NULL, spin);
            if (syn != 0) { fprintf(stderr, "seed write failed syn=%d\n", syn); return 2; }
            psn = (psn + 1u) & 0xFFFFFFu;
        }

        for (int i = 0; i < total; i++) {
            size_t flen = 0;
            if (strcmp(mode, "write") == 0) {
                flen = roce_build_rc_write_only_v4(
                    pkt, src_ip, dst_ip, src_port, rem_qpn, psn,
                    rem_vaddr, rem_rkey, payload, size, 1, tos);
            } else {
                flen = roce_build_rc_read_req_v4(
                    pkt, src_ip, dst_ip, src_port, rem_qpn, psn,
                    rem_vaddr, rem_rkey, size, tos);
            }
            fixup_bsd_ip_hdr(pkt);
            uint64_t t0 = now_ns();
            if (sendto(tx_fd, pkt, flen, 0, (struct sockaddr *)&dst_sa, sizeof(dst_sa)) < 0) {
                perror("sendto");
                errs++;
                break;
            }
            uint8_t op = 0;
            size_t dlen = sizeof(rdata);
            int syn = wait_ack_v4(rx_fd, psn, rx_buf, sizeof(rx_buf), &op, rdata, &dlen, spin);
            uint64_t t1 = now_ns();
            if (syn != 0) {
                fprintf(stderr, "iter %d failed syn=%d (psn=%u)\n", i, syn, psn);
                errs++;
                break;
            }
            if (strcmp(mode, "read") == 0) {
                if (dlen != size || memcmp(rdata, payload, size) != 0) {
                    fprintf(stderr, "READ mismatch iter=%d dlen=%zu\n", i, dlen);
                    errs++;
                    break;
                }
            }
            if (i >= warmup) rtts[i - warmup] = t1 - t0;
            psn = (psn + 1u) & 0xFFFFFFu;
        }

        if (errs == 0) {
            qsort(rtts, (size_t)iters, sizeof(uint64_t), cmp_u64);
            double sum = 0;
            for (int i = 0; i < iters; i++) sum += (double)rtts[i];
            printf("RESULT mode=%s_v4 size=%u iters=%d warmup=%d tos=0x%02x spin=%d "
                   "min_us=%.2f p50_us=%.2f p95_us=%.2f p99_us=%.2f max_us=%.2f avg_us=%.2f\n",
                   mode, size, iters, warmup, tos, spin,
                   rtts[0] / 1000.0,
                   rtts[iters / 2] / 1000.0,
                   rtts[(int)(iters * 0.95)] / 1000.0,
                   rtts[(int)(iters * 0.99)] / 1000.0,
                   rtts[iters - 1] / 1000.0,
                   (sum / iters) / 1000.0);
        }
        free(rtts);
        if (errs) return 2;
    }

    printf("EXPECTED_FNV: %016llx\n", (unsigned long long)expected_hash);
    close(tx_fd);
    close(rx_fd);
    return 0;
}
