// macOS Userspace SoftRoCE RC Initiator (UDP/4791 over IPv6) -> Hardware ConnectX-4 Lx.
// Exercises real hardware RDMA_WRITE_ONLY (ACKed in silicon) and RDMA_READ_REQUEST
// (answered in silicon) across the Hyanet S7008F 10G switch.
//
// Build on macOS (Apple Silicon, hardware ARMv8 CRC32):
//   clang -O3 -mcpu=apple-m2 -Wall -Wextra -o zeus_softroce_udp rocev2/zeus_softroce_udp.c

#include "roce_wire.h"
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <mach/mach_time.h>
#include <net/if.h>
#include <netinet/in.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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

int main(int argc, char **argv) {
    mach_timebase_info_data_t tb;
    mach_timebase_info(&tb);
    g_tb_ns = (double)tb.numer / (double)tb.denom;

    const char *local_ip6_str = "";
    const char *peer_ip6_str = "";
    const char *iface = "en0";
    uint32_t local_qpn = 0x12345u;
    uint32_t local_psn = 0x2000u;
    uint32_t remote_qpn = 0;
    uint32_t rkey = 0;
    uint64_t remote_vaddr = 0;
    uint32_t size = 64;
    int iters = 1000;
    int warmup = 100;
    int spin = 1;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--local-ip6") == 0 && i + 1 < argc) local_ip6_str = argv[++i];
        else if (strcmp(argv[i], "--peer-ip6") == 0 && i + 1 < argc) peer_ip6_str = argv[++i];
        else if (strcmp(argv[i], "--iface") == 0 && i + 1 < argc) iface = argv[++i];
        else if (strcmp(argv[i], "--local-qpn") == 0 && i + 1 < argc) local_qpn = (uint32_t)strtoul(argv[++i], NULL, 0);
        else if (strcmp(argv[i], "--local-psn") == 0 && i + 1 < argc) local_psn = (uint32_t)strtoul(argv[++i], NULL, 0);
        else if (strcmp(argv[i], "--remote-qpn") == 0 && i + 1 < argc) remote_qpn = (uint32_t)strtoul(argv[++i], NULL, 0);
        else if (strcmp(argv[i], "--rkey") == 0 && i + 1 < argc) rkey = (uint32_t)strtoul(argv[++i], NULL, 0);
        else if (strcmp(argv[i], "--vaddr") == 0 && i + 1 < argc) remote_vaddr = strtoull(argv[++i], NULL, 0);
        else if (strcmp(argv[i], "--size") == 0 && i + 1 < argc) size = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = atoi(argv[++i]);
        else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) warmup = atoi(argv[++i]);
        else if (strcmp(argv[i], "--no-spin") == 0) spin = 0;
    }

    if (size == 0 || size > 1024) {
        fprintf(stderr, "size must be 1..1024 (single-packet RC path MTU 1024)\n");
        return 1;
    }

    struct in6_addr local_in6, peer_in6;
    if (inet_pton(AF_INET6, local_ip6_str, &local_in6) != 1 ||
        inet_pton(AF_INET6, peer_ip6_str, &peer_in6) != 1) {
        fprintf(stderr, "invalid IPv6 address(es)\n");
        return 1;
    }
    unsigned int scope_id = if_nametoindex(iface);
    if (scope_id == 0) {
        perror("if_nametoindex");
        return 1;
    }

    int fd = socket(AF_INET6, SOCK_DGRAM, 0);
    if (fd < 0) {
        perror("socket");
        return 1;
    }
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    setsockopt(fd, SOL_SOCKET, SO_REUSEPORT, &one, sizeof(one));
    int buf_sz = 4 * 1024 * 1024;
    setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf_sz, sizeof(buf_sz));
    setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf_sz, sizeof(buf_sz));

    struct sockaddr_in6 lsa;
    memset(&lsa, 0, sizeof(lsa));
    lsa.sin6_family = AF_INET6;
    lsa.sin6_port = htons(ROCE_V2_UDP_PORT);
    lsa.sin6_addr = local_in6;
    if (IN6_IS_ADDR_LINKLOCAL(&local_in6)) lsa.sin6_scope_id = scope_id;
    if (bind(fd, (struct sockaddr *)&lsa, sizeof(lsa)) < 0) {
        perror("bind UDP/4791");
        return 1;
    }

    if (spin) {
        int fl = fcntl(fd, F_GETFL, 0);
        if (fl >= 0) fcntl(fd, F_SETFL, fl | O_NONBLOCK);
    }

    struct sockaddr_in6 psa;
    memset(&psa, 0, sizeof(psa));
    psa.sin6_family = AF_INET6;
    psa.sin6_port = htons(ROCE_V2_UDP_PORT);
    psa.sin6_addr = peer_in6;
    if (IN6_IS_ADDR_LINKLOCAL(&peer_in6)) psa.sin6_scope_id = scope_id;

    uint8_t tx_pkt[2048];
    uint8_t rx_pkt[2048];
    uint8_t payload[1024];
    uint64_t *write_ns = calloc((size_t)iters, sizeof(uint64_t));
    uint64_t *read_ns = calloc((size_t)iters, sizeof(uint64_t));
    uint32_t psn = local_psn & 0xFFFFFFu;

    fprintf(stderr, "ROCE_HW_CRC32=%d local_qpn=0x%x remote_qpn=0x%x size=%u iters=%d warmup=%d\n",
            ROCE_HW_CRC32, local_qpn, remote_qpn, size, iters, warmup);

    // 1) Timed RC RDMA_WRITE_ONLY -> wait for hardware RC ACK from z840 mlx5_2
    int total = warmup + iters;
    uint32_t last_fnv = 0;
    for (int i = 0; i < total; i++) {
        for (uint32_t b = 0; b < size; b++) payload[b] = (uint8_t)((b * 37u + (uint32_t)i * 13u + 7u) & 0xFFu);
        if (i == total - 1) last_fnv = fnv1a(payload, size);

        uint32_t cur_psn = psn;
        psn = (psn + 1u) & 0xFFFFFFu;
        size_t pkt_len = roce_build_rc_write_only_v6(
            tx_pkt, local_in6.s6_addr, peer_in6.s6_addr,
            ROCE_V2_UDP_PORT, remote_qpn, cur_psn,
            remote_vaddr, rkey, payload, size, 1
        );

        uint64_t t0 = now_ns();
        for (;;) {
            ssize_t s = sendto(fd, tx_pkt, pkt_len, 0, (struct sockaddr *)&psa, sizeof(psa));
            if (s == (ssize_t)pkt_len) break;
            if (s < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) continue;
            perror("sendto WRITE");
            return 1;
        }

        for (;;) {
            ssize_t n = recvfrom(fd, rx_pkt, sizeof(rx_pkt), 0, NULL, NULL);
            if (n >= 16) {
                const roce_bth_t *rbth = (const roce_bth_t *)rx_pkt;
                uint32_t rpsn = roce_get_be24(rbth->psn);
                uint32_t rqpn = roce_get_be24(rbth->dst_qpn);
                if (rbth->opcode == IB_OP_RC_ACKNOWLEDGE && rqpn == local_qpn && rpsn == cur_psn) {
                    const roce_aeth_t *aeth = (const roce_aeth_t *)(rx_pkt + 12);
                    if ((aeth->syndrome & 0x60u) != 0) {
                        fprintf(stderr, "WRITE NAK! syndrome=0x%02x psn=0x%x\n", aeth->syndrome, rpsn);
                        return 2;
                    }
                    uint64_t dt = now_ns() - t0;
                    if (i >= warmup) write_ns[i - warmup] = dt;
                    break;
                }
            } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
                if (now_ns() - t0 > 500000000ULL) {
                    fprintf(stderr, "WRITE ACK timeout at i=%d psn=0x%x (ICRC or route mismatch?)\n", i, cur_psn);
                    return 3;
                }
                continue;
            } else if (n < 0) {
                perror("recvfrom ACK");
                return 1;
            }
        }
    }

    // 2) Timed RC RDMA_READ_REQUEST -> receive hardware RDMA_READ_RESPONSE_ONLY and byte-verify
    int read_mismatch = 0;
    for (int i = 0; i < total; i++) {
        uint32_t cur_psn = psn;
        psn = (psn + 1u) & 0xFFFFFFu;
        size_t pkt_len = roce_build_rc_read_req_v6(
            tx_pkt, local_in6.s6_addr, peer_in6.s6_addr,
            ROCE_V2_UDP_PORT, remote_qpn, cur_psn,
            remote_vaddr, rkey, size
        );

        uint64_t t0 = now_ns();
        for (;;) {
            ssize_t s = sendto(fd, tx_pkt, pkt_len, 0, (struct sockaddr *)&psa, sizeof(psa));
            if (s == (ssize_t)pkt_len) break;
            if (s < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) continue;
            perror("sendto READ");
            return 1;
        }

        for (;;) {
            ssize_t n = recvfrom(fd, rx_pkt, sizeof(rx_pkt), 0, NULL, NULL);
            if (n >= (ssize_t)(16 + size + 4)) {
                const roce_bth_t *rbth = (const roce_bth_t *)rx_pkt;
                uint32_t rpsn = roce_get_be24(rbth->psn);
                uint32_t rqpn = roce_get_be24(rbth->dst_qpn);
                if (rbth->opcode == IB_OP_RC_RDMA_READ_RESP_ONLY && rqpn == local_qpn && rpsn == cur_psn) {
                    uint64_t dt = now_ns() - t0;
                    if (memcmp(rx_pkt + 16, payload, size) != 0) read_mismatch++;
                    if (i >= warmup) read_ns[i - warmup] = dt;
                    break;
                }
            } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
                if (now_ns() - t0 > 500000000ULL) {
                    fprintf(stderr, "READ RESP timeout at i=%d psn=0x%x\n", i, cur_psn);
                    return 4;
                }
                continue;
            } else if (n < 0) {
                perror("recvfrom READ");
                return 1;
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

    printf("WRITE_RESULT size=%u iters=%d hw_crc32=%d fnv=0x%08x rtt_us(min=%.2f p50=%.2f avg=%.2f p95=%.2f p99=%.2f max=%.2f)\n",
           size, iters, ROCE_HW_CRC32, last_fnv,
           write_ns[0] / 1e3, write_ns[iters / 2] / 1e3, (wsum / (double)iters) / 1e3,
           write_ns[(iters * 95) / 100] / 1e3, write_ns[(iters * 99) / 100] / 1e3, write_ns[iters - 1] / 1e3);
    printf("READ_RESULT  size=%u iters=%d hw_crc32=%d mismatches=%d rtt_us(min=%.2f p50=%.2f avg=%.2f p95=%.2f p99=%.2f max=%.2f)\n",
           size, iters, ROCE_HW_CRC32, read_mismatch,
           read_ns[0] / 1e3, read_ns[iters / 2] / 1e3, (rsum / (double)iters) / 1e3,
           read_ns[(iters * 95) / 100] / 1e3, read_ns[(iters * 99) / 100] / 1e3, read_ns[iters - 1] / 1e3);

    free(write_ns);
    free(read_ns);
    close(fd);
    return read_mismatch ? 5 : 0;
}
