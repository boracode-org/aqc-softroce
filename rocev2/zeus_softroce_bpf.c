// macOS Raw-L2 BPF SoftRoCE RC Initiator (en0 AQC113 -> S7008F -> z840 hardware mlx5_2).
// Uses /dev/bpf* with BIOCIMMEDIATE=1 + BIOCSHDRCMPLT=1 + BPF filter for UDP/4791,
// bypassing XNU's IPv6/UDP stack (including the IPv6 zero-checksum drop) while keeping
// en0 alive for normal LAN/SSH traffic.
//
// Build: clang -O3 -mcpu=apple-m2 -Wall -Wextra -o zeus_softroce_bpf rocev2/zeus_softroce_bpf.c

#include "roce_wire.h"
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <mach/mach_time.h>
#include <net/bpf.h>
#include <net/ethernet.h>
#include <net/if.h>
#include <netinet/in.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>

static double g_tb_ns = 0.0;
static inline uint64_t now_ns(void) {
    return (uint64_t)((double)mach_absolute_time() * g_tb_ns);
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a;
    uint64_t y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static uint32_t fnv1a(const uint8_t *p, size_t n) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; i++) {
        h ^= p[i];
        h *= 16777619u;
    }
    return h;
}

static int parse_mac(const char *s, uint8_t out[6]) {
    unsigned int v[6];
    if (sscanf(s, "%x:%x:%x:%x:%x:%x", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5]) != 6) return -1;
    for (int i = 0; i < 6; i++) out[i] = (uint8_t)v[i];
    return 0;
}

static int open_bpf(const char *iface, size_t *out_blen, int nonblock) {
    int fd = -1;
    char dev[32];
    for (int i = 0; i < 64; i++) {
        snprintf(dev, sizeof(dev), "/dev/bpf%d", i);
        fd = open(dev, O_RDWR);
        if (fd >= 0) break;
        if (errno != EBUSY) break;
    }
    if (fd < 0) {
        perror("open /dev/bpf*");
        return -1;
    }

    u_int blen = 262144;
    if (ioctl(fd, BIOCSBLEN, &blen) < 0) {
        blen = 65536;
        ioctl(fd, BIOCSBLEN, &blen);
    }

    struct ifreq ifr;
    memset(&ifr, 0, sizeof(ifr));
    strncpy(ifr.ifr_name, iface, sizeof(ifr.ifr_name) - 1);
    if (ioctl(fd, BIOCSETIF, &ifr) < 0) {
        perror("BIOCSETIF");
        close(fd);
        return -1;
    }

    u_int one = 1, zero = 0;
    if (ioctl(fd, BIOCIMMEDIATE, &one) < 0) {
        perror("BIOCIMMEDIATE");
        close(fd);
        return -1;
    }
    if (ioctl(fd, BIOCSHDRCMPLT, &one) < 0) {
        perror("BIOCSHDRCMPLT");
        close(fd);
        return -1;
    }
    ioctl(fd, BIOCSSEESENT, &zero);

    // BPF kernel filter: EtherType == 0x86DD (IPv6) && next_hdr == 17 (UDP) && dst_port == 4791
    struct bpf_insn insns[] = {
        BPF_STMT(BPF_LD + BPF_H + BPF_ABS, 12),                     // ethertype
        BPF_JUMP(BPF_JMP + BPF_JEQ + BPF_K, 0x86DD, 0, 5),          // IPv6?
        BPF_STMT(BPF_LD + BPF_B + BPF_ABS, 14 + 6),                 // ip6.next_hdr
        BPF_JUMP(BPF_JMP + BPF_JEQ + BPF_K, 17, 0, 3),              // UDP?
        BPF_STMT(BPF_LD + BPF_H + BPF_ABS, 14 + 40 + 2),            // udp.dst_port
        BPF_JUMP(BPF_JMP + BPF_JEQ + BPF_K, ROCE_V2_UDP_PORT, 0, 1),// 4791?
        BPF_STMT(BPF_RET + BPF_K, 65535),                           // accept
        BPF_STMT(BPF_RET + BPF_K, 0),                               // drop
    };
    struct bpf_program prog = {
        .bf_len = (u_int)(sizeof(insns) / sizeof(insns[0])),
        .bf_insns = insns,
    };
    if (ioctl(fd, BIOCSETF, &prog) < 0) {
        perror("BIOCSETF");
        close(fd);
        return -1;
    }

    if (ioctl(fd, BIOCGBLEN, &blen) < 0) {
        perror("BIOCGBLEN");
        close(fd);
        return -1;
    }
    if (nonblock) {
        int fl = fcntl(fd, F_GETFL, 0);
        if (fl >= 0) fcntl(fd, F_SETFL, fl | O_NONBLOCK);
    }
    *out_blen = blen;
    return fd;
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
    // 14-byte Ethernet header
    memcpy(frame, dst_mac, 6);
    memcpy(frame + 6, src_mac, 6);
    frame[12] = 0x86;
    frame[13] = 0xDD;

    // 40-byte IPv6 header
    roce_ip6_hdr_t *ip6 = (roce_ip6_hdr_t *)(frame + 14);
    ip6->vtf[0] = 0x60;
    ip6->vtf[1] = 0x00;
    ip6->vtf[2] = 0x00;
    ip6->vtf[3] = 0x00;
    uint16_t udp_len = (uint16_t)(8 + udp_payload_len);
    ip6->payload_len = htons(udp_len);
    ip6->next_hdr = 17;
    ip6->hop_limit = 64;
    memcpy(ip6->src, src_ip6, 16);
    memcpy(ip6->dst, dst_ip6, 16);

    // 8-byte UDP header (checksum 0x0000 allowed by RoCEv2 Annex A17 / mlx5)
    roce_udp_hdr_t *udp = (roce_udp_hdr_t *)(frame + 14 + 40);
    udp->src_port = htons(src_port);
    udp->dst_port = htons(dst_port);
    udp->len = htons(udp_len);
    udp->check = 0x0000;

    return 14 + 40 + 8 + udp_payload_len;
}

typedef struct {
    int fd;
    uint8_t *buf;
    size_t blen;
    ssize_t filled;
    size_t pos;
} bpf_rx_t;

// Returns pointer to UDP payload (BTH start) and sets *out_udp_payload_len, or NULL if no packet ready.
static const uint8_t *bpf_poll_roce(bpf_rx_t *rx, size_t *out_len) {
    for (;;) {
        while (rx->pos < (size_t)rx->filled) {
            const struct bpf_hdr *bh = (const struct bpf_hdr *)(rx->buf + rx->pos);
            const uint8_t *pkt = rx->buf + rx->pos + bh->bh_hdrlen;
            uint32_t caplen = bh->bh_caplen;
            rx->pos += BPF_WORDALIGN(bh->bh_hdrlen + caplen);
            if (caplen >= 14 + 40 + 8 + 16) {
                *out_len = caplen - (14 + 40 + 8);
                return pkt + 14 + 40 + 8;
            }
        }
        rx->pos = 0;
        rx->filled = read(rx->fd, rx->buf, rx->blen);
        if (rx->filled <= 0) {
            rx->filled = 0;
            return NULL;
        }
    }
}

int main(int argc, char **argv) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    mach_timebase_info_data_t tb;
    mach_timebase_info(&tb);
    g_tb_ns = (double)tb.numer / (double)tb.denom;

    const char *iface = "en0";
    const char *src_mac_s = "";
    const char *dst_mac_s = "";
    const char *local_ip6_str = "";
    const char *peer_ip6_str = "";
    uint32_t local_qpn = 0x12345u;
    uint32_t local_psn = 0x2000u;
    uint32_t remote_qpn = 0;
    uint32_t rkey = 0;
    uint64_t remote_vaddr = 0;
    uint32_t size = 64;
    int iters = 2000;
    int warmup = 200;
    int spin = 1;
    int bw_pkts = 0;
    int bw_win = 32;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--iface") == 0 && i + 1 < argc) iface = argv[++i];
        else if (strcmp(argv[i], "--src-mac") == 0 && i + 1 < argc) src_mac_s = argv[++i];
        else if (strcmp(argv[i], "--dst-mac") == 0 && i + 1 < argc) dst_mac_s = argv[++i];
        else if (strcmp(argv[i], "--local-ip6") == 0 && i + 1 < argc) local_ip6_str = argv[++i];
        else if (strcmp(argv[i], "--peer-ip6") == 0 && i + 1 < argc) peer_ip6_str = argv[++i];
        else if (strcmp(argv[i], "--local-qpn") == 0 && i + 1 < argc) local_qpn = (uint32_t)strtoul(argv[++i], NULL, 0);
        else if (strcmp(argv[i], "--local-psn") == 0 && i + 1 < argc) local_psn = (uint32_t)strtoul(argv[++i], NULL, 0);
        else if (strcmp(argv[i], "--remote-qpn") == 0 && i + 1 < argc) remote_qpn = (uint32_t)strtoul(argv[++i], NULL, 0);
        else if (strcmp(argv[i], "--rkey") == 0 && i + 1 < argc) rkey = (uint32_t)strtoul(argv[++i], NULL, 0);
        else if (strcmp(argv[i], "--vaddr") == 0 && i + 1 < argc) remote_vaddr = strtoull(argv[++i], NULL, 0);
        else if (strcmp(argv[i], "--size") == 0 && i + 1 < argc) size = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = atoi(argv[++i]);
        else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) warmup = atoi(argv[++i]);
        else if (strcmp(argv[i], "--blocking") == 0) spin = 0;
        else if (strcmp(argv[i], "--bw-pkts") == 0 && i + 1 < argc) bw_pkts = atoi(argv[++i]);
        else if (strcmp(argv[i], "--bw-win") == 0 && i + 1 < argc) bw_win = atoi(argv[++i]);
    }

    uint8_t src_mac[6], dst_mac[6];
    struct in6_addr local_in6, peer_in6;
    if (parse_mac(src_mac_s, src_mac) != 0 || parse_mac(dst_mac_s, dst_mac) != 0) {
        fprintf(stderr, "invalid MAC\n");
        return 1;
    }
    if (inet_pton(AF_INET6, local_ip6_str, &local_in6) != 1 ||
        inet_pton(AF_INET6, peer_ip6_str, &peer_in6) != 1) {
        fprintf(stderr, "invalid IPv6\n");
        return 1;
    }

    size_t blen = 0;
    int fd = open_bpf(iface, &blen, spin);
    if (fd < 0) return 1;

    bpf_rx_t rx = { .fd = fd, .buf = malloc(blen), .blen = blen, .filled = 0, .pos = 0 };
    uint8_t frame[2048];
    uint8_t payload[1024];
    uint64_t *write_ns = calloc((size_t)iters, sizeof(uint64_t));
    uint64_t *read_ns = calloc((size_t)iters, sizeof(uint64_t));
    uint32_t psn = local_psn & 0xFFFFFFu;

    fprintf(stderr, "BPF_ROCE hw_crc32=%d spin=%d blen=%zu local_qpn=0x%x remote_qpn=0x%x size=%u iters=%d\n",
            ROCE_HW_CRC32, spin, blen, local_qpn, remote_qpn, size, iters);

    // 1) Timed RC RDMA_WRITE_ONLY -> wait for hardware RC ACK from z840 mlx5_2
    int total = warmup + iters;
    uint32_t last_fnv = 0;
    for (int i = 0; i < total; i++) {
        for (uint32_t b = 0; b < size; b++) payload[b] = (uint8_t)((b * 37u + (uint32_t)i * 13u + 7u) & 0xFFu);
        if (i == total - 1) last_fnv = fnv1a(payload, size);

        uint32_t cur_psn = psn;
        psn = (psn + 1u) & 0xFFFFFFu;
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
        ssize_t w = write(fd, frame, flen);
        if (w != (ssize_t)flen) {
            perror("bpf write WRITE");
            return 1;
        }
        for (;;) {
            size_t rlen = 0;
            const uint8_t *rp = bpf_poll_roce(&rx, &rlen);
            if (rp && rlen >= 16) {
                const roce_bth_t *rbth = (const roce_bth_t *)rp;
                uint32_t rpsn = roce_get_be24(rbth->psn);
                uint32_t rqpn = roce_get_be24(rbth->dst_qpn);
                if (rbth->opcode == IB_OP_RC_ACKNOWLEDGE && rqpn == local_qpn && rpsn == cur_psn) {
                    const roce_aeth_t *aeth = (const roce_aeth_t *)(rp + 12);
                    if ((aeth->syndrome & 0x60u) != 0) {
                        fprintf(stderr, "WRITE NAK syndrome=0x%02x psn=0x%x\n", aeth->syndrome, rpsn);
                        return 2;
                    }
                    uint64_t dt = now_ns() - t0;
                    if (i >= warmup) write_ns[i - warmup] = dt;
                    break;
                }
            } else if (now_ns() - t0 > 500000000ULL) {
                fprintf(stderr, "BPF WRITE ACK timeout at i=%d psn=0x%x\n", i, cur_psn);
                return 3;
            }
        }
    }

    // 2) Timed RC RDMA_READ_REQUEST -> hardware RDMA_READ_RESPONSE_ONLY + byte-verify
    int read_mismatch = 0;
    for (int i = 0; i < total; i++) {
        uint32_t cur_psn = psn;
        psn = (psn + 1u) & 0xFFFFFFu;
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
        ssize_t w = write(fd, frame, flen);
        if (w != (ssize_t)flen) {
            perror("bpf write READ");
            return 1;
        }
        for (;;) {
            size_t rlen = 0;
            const uint8_t *rp = bpf_poll_roce(&rx, &rlen);
            if (rp && rlen >= 16 + size + 4) {
                const roce_bth_t *rbth = (const roce_bth_t *)rp;
                uint32_t rpsn = roce_get_be24(rbth->psn);
                uint32_t rqpn = roce_get_be24(rbth->dst_qpn);
                if (rbth->opcode == IB_OP_RC_RDMA_READ_RESP_ONLY && rqpn == local_qpn && rpsn == cur_psn) {
                    uint64_t dt = now_ns() - t0;
                    if (memcmp(rp + 16, payload, size) != 0) read_mismatch++;
                    if (i >= warmup) read_ns[i - warmup] = dt;
                    break;
                }
            } else if (now_ns() - t0 > 500000000ULL) {
                fprintf(stderr, "BPF READ RESP timeout at i=%d psn=0x%x\n", i, cur_psn);
                return 4;
            }
        }
    }

    qsort(write_ns, (size_t)iters, sizeof(uint64_t), cmp_u64);
    qsort(read_ns, (size_t)iters, sizeof(uint64_t), cmp_u64);
    uint64_t wsum = 0, rsum = 0;
    for (int i = 0; i < iters; i++) {
        wsum += write_ns[i];
        rsum += read_ns[i];
    }

    printf("WRITE_RESULT size=%u iters=%d spin=%d hw_crc32=%d fnv=0x%08x rtt_us(min=%.2f p50=%.2f avg=%.2f p95=%.2f p99=%.2f max=%.2f)\n",
           size, iters, spin, ROCE_HW_CRC32, last_fnv,
           write_ns[0] / 1e3, write_ns[iters / 2] / 1e3, (wsum / (double)iters) / 1e3,
           write_ns[(iters * 95) / 100] / 1e3, write_ns[(iters * 99) / 100] / 1e3, write_ns[iters - 1] / 1e3);
    printf("READ_RESULT  size=%u iters=%d spin=%d hw_crc32=%d mismatches=%d rtt_us(min=%.2f p50=%.2f avg=%.2f p95=%.2f p99=%.2f max=%.2f)\n",
           size, iters, spin, ROCE_HW_CRC32, read_mismatch,
           read_ns[0] / 1e3, read_ns[iters / 2] / 1e3, (rsum / (double)iters) / 1e3,
           read_ns[(iters * 95) / 100] / 1e3, read_ns[(iters * 99) / 100] / 1e3, read_ns[iters - 1] / 1e3);

    // 3) Optional pipelined WRITE throughput sweep (ack every bw_win packets)
    if (bw_pkts > 0) {
        int sent = 0;
        uint32_t start_psn = psn;
        uint64_t t0 = now_ns();
        while (sent < bw_pkts) {
            int batch = bw_win;
            if (sent + batch > bw_pkts) batch = bw_pkts - sent;
            uint32_t ack_psn = 0;
            for (int k = 0; k < batch; k++) {
                uint32_t cur_psn = psn;
                psn = (psn + 1u) & 0xFFFFFFu;
                int ack = (k == batch - 1);
                if (ack) ack_psn = cur_psn;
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
                if (write(fd, frame, flen) != (ssize_t)flen) {
                    perror("bpf bw write");
                    return 6;
                }
            }
            uint64_t tw = now_ns();
            for (;;) {
                size_t rlen = 0;
                const uint8_t *rp = bpf_poll_roce(&rx, &rlen);
                if (rp && rlen >= 16) {
                    const roce_bth_t *rbth = (const roce_bth_t *)rp;
                    uint32_t rpsn = roce_get_be24(rbth->psn);
                    uint32_t rqpn = roce_get_be24(rbth->dst_qpn);
                    if (rbth->opcode == IB_OP_RC_ACKNOWLEDGE && rqpn == local_qpn && rpsn == ack_psn) {
                        const roce_aeth_t *aeth = (const roce_aeth_t *)(rp + 12);
                        if ((aeth->syndrome & 0x60u) != 0) {
                            fprintf(stderr, "BW NAK syndrome=0x%02x psn=0x%x (sent=%d)\n", aeth->syndrome, rpsn, sent);
                            return 7;
                        }
                        break;
                    }
                } else if (now_ns() - tw > 500000000ULL) {
                    fprintf(stderr, "BW ACK timeout at sent=%d psn=0x%x (start=0x%x)\n", sent, ack_psn, start_psn);
                    return 8;
                }
            }
            sent += batch;
        }
        uint64_t dt = now_ns() - t0;
        double bytes = (double)bw_pkts * (double)size;
        double gbps = (bytes * 8.0) / (double)dt;
        double mbs = (bytes / (1024.0 * 1024.0)) / ((double)dt / 1e9);
        printf("BW_WRITE_RESULT size=%u pkts=%d win=%d elapsed_ms=%.2f gbps=%.3f MB_s=%.1f\n",
               size, bw_pkts, bw_win, dt / 1e6, gbps, mbs);
    }

    free(rx.buf);
    free(write_ns);
    free(read_ns);
    close(fd);
    return read_mismatch ? 5 : 0;
}
