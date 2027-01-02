// Symmetric UDP/4791 latency & throughput baseline for AQC113 <-> S7008F <-> Linux 10G peers.
// Build: cc -O3 -Wall -Wextra -o udp_lat bench/udp_lat.c
// Server (Linux): ./udp_lat server --bind 192.0.2.20 --iface eth0 --port 4791 --spin --busy-poll 50
// Client (macOS): ./udp_lat client --bind 192.0.2.10 --peer 192.0.2.20 --port 4791 --size 64 --iters 2000 --warmup 200 --spin

#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <net/if.h>
#include <netinet/in.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#ifdef __APPLE__
#include <mach/mach_time.h>
static double g_tb_ns = 0.0;
static void timer_init(void) {
    mach_timebase_info_data_t tb;
    mach_timebase_info(&tb);
    g_tb_ns = (double)tb.numer / (double)tb.denom;
}
static inline uint64_t now_ns(void) {
    return (uint64_t)((double)mach_absolute_time() * g_tb_ns);
}
#else
static void timer_init(void) {}
static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}
#endif

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a;
    uint64_t y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static int make_socket(const char *bind_ip, int port, const char *iface, int spin, int busy_poll_us) {
    int fd = socket(AF_INET, SOCK_DGRAM, 0);
    if (fd < 0) {
        perror("socket");
        return -1;
    }
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    int buf = 4 * 1024 * 1024;
    setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf, sizeof(buf));
    setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf, sizeof(buf));

#ifdef __linux__
    if (iface && iface[0]) {
        if (setsockopt(fd, SOL_SOCKET, SO_BINDTODEVICE, iface, (socklen_t)strlen(iface) + 1) < 0) {
            fprintf(stderr, "warn: SO_BINDTODEVICE(%s) failed: %s\n", iface, strerror(errno));
        }
    }
#ifdef SO_BUSY_POLL
    if (busy_poll_us > 0) {
        if (setsockopt(fd, SOL_SOCKET, SO_BUSY_POLL, &busy_poll_us, sizeof(busy_poll_us)) < 0) {
            fprintf(stderr, "warn: SO_BUSY_POLL(%d) failed: %s\n", busy_poll_us, strerror(errno));
        }
    }
#endif
#else
    (void)iface;
    (void)busy_poll_us;
#endif

    if (spin) {
        int fl = fcntl(fd, F_GETFL, 0);
        if (fl >= 0) fcntl(fd, F_SETFL, fl | O_NONBLOCK);
    }

    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_port = htons((uint16_t)port);
    if (bind_ip && bind_ip[0]) {
        if (inet_pton(AF_INET, bind_ip, &sa.sin_addr) != 1) {
            fprintf(stderr, "invalid bind ip: %s\n", bind_ip);
            close(fd);
            return -1;
        }
    } else {
        sa.sin_addr.s_addr = INADDR_ANY;
    }
    if (bind(fd, (struct sockaddr *)&sa, sizeof(sa)) < 0) {
        perror("bind");
        close(fd);
        return -1;
    }
    return fd;
}

static int run_server(int fd, int spin, int max_pkts) {
    uint8_t buf[16384];
    struct sockaddr_in peer;
    socklen_t plen = sizeof(peer);
    int served = 0;

    fprintf(stderr, "server ready (spin=%d, max_pkts=%d)\n", spin, max_pkts);
    fflush(stderr);

    while (max_pkts <= 0 || served < max_pkts) {
        plen = sizeof(peer);
        ssize_t n = recvfrom(fd, buf, sizeof(buf), 0, (struct sockaddr *)&peer, &plen);
        if (n < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) continue;
            perror("recvfrom");
            return 1;
        }
        if (n >= 4 && memcmp(buf, "QUIT", 4) == 0) {
            break;
        }
        for (;;) {
            ssize_t s = sendto(fd, buf, (size_t)n, 0, (struct sockaddr *)&peer, plen);
            if (s == n) break;
            if (s < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) continue;
            perror("sendto");
            return 1;
        }
        served++;
    }
    fprintf(stderr, "server done (served=%d)\n", served);
    return 0;
}

static int run_client(int fd, const char *peer_ip, int peer_port, int size, int iters, int warmup, int spin, int send_quit) {
    if (size < 16) size = 16;
    if (size > 16000) size = 16000;
    uint8_t *tx = calloc(1, (size_t)size);
    uint8_t *rx = calloc(1, (size_t)size);
    uint64_t *rtts = calloc((size_t)iters, sizeof(uint64_t));
    if (!tx || !rx || !rtts) return 1;

    struct sockaddr_in peer;
    memset(&peer, 0, sizeof(peer));
    peer.sin_family = AF_INET;
    peer.sin_port = htons((uint16_t)peer_port);
    if (inet_pton(AF_INET, peer_ip, &peer.sin_addr) != 1) {
        fprintf(stderr, "invalid peer ip: %s\n", peer_ip);
        return 1;
    }

    int total = warmup + iters;
    int timeouts = 0;
    for (int i = 0; i < total; i++) {
        uint32_t seq = (uint32_t)i;
        memcpy(tx, &seq, sizeof(seq));
        uint64_t t0 = now_ns();
        for (;;) {
            ssize_t s = sendto(fd, tx, (size_t)size, 0, (struct sockaddr *)&peer, sizeof(peer));
            if (s == size) break;
            if (s < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) continue;
            perror("sendto");
            return 1;
        }
        for (;;) {
            ssize_t n = recvfrom(fd, rx, (size_t)size, 0, NULL, NULL);
            if (n == size) {
                uint32_t rseq = 0;
                memcpy(&rseq, rx, sizeof(rseq));
                if (rseq == seq) {
                    uint64_t dt = now_ns() - t0;
                    if (i >= warmup) rtts[i - warmup] = dt;
                    break;
                }
            } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
                if (now_ns() - t0 > 500000000ULL) {
                    timeouts++;
                    if (i >= warmup) rtts[i - warmup] = 500000000ULL;
                    break;
                }
                continue;
            } else if (n < 0) {
                perror("recvfrom");
                return 1;
            }
        }
    }

    if (send_quit) {
        const char q[4] = {'Q', 'U', 'I', 'T'};
        sendto(fd, q, 4, 0, (struct sockaddr *)&peer, sizeof(peer));
    }

    qsort(rtts, (size_t)iters, sizeof(uint64_t), cmp_u64);
    uint64_t sum = 0;
    for (int i = 0; i < iters; i++) sum += rtts[i];
    double avg_us = ((double)sum / (double)iters) / 1000.0;
    double min_us = (double)rtts[0] / 1000.0;
    double p50_us = (double)rtts[iters / 2] / 1000.0;
    double p95_us = (double)rtts[(iters * 95) / 100] / 1000.0;
    double p99_us = (double)rtts[(iters * 99) / 100] / 1000.0;
    double max_us = (double)rtts[iters - 1] / 1000.0;

    printf("RESULT size=%d iters=%d warmup=%d spin=%d timeouts=%d rtt_us(min=%.2f p50=%.2f avg=%.2f p95=%.2f p99=%.2f max=%.2f) oneway_p50_us=%.2f\n",
           size, iters, warmup, spin, timeouts, min_us, p50_us, avg_us, p95_us, p99_us, max_us, p50_us / 2.0);
    free(tx);
    free(rx);
    free(rtts);
    return timeouts ? 2 : 0;
}

int main(int argc, char **argv) {
    timer_init();
    if (argc < 2) {
        fprintf(stderr, "usage: %s server|client [--bind IP] [--peer IP] [--iface DEV] [--port N] [--size N] [--iters N] [--warmup N] [--spin] [--busy-poll US] [--max-pkts N] [--quit]\n", argv[0]);
        return 1;
    }
    int is_server = strcmp(argv[1], "server") == 0;
    const char *bind_ip = "";
    const char *peer_ip = "";
    const char *iface = "";
    int port = 4791;
    int size = 64;
    int iters = 2000;
    int warmup = 200;
    int spin = 0;
    int busy_poll_us = 0;
    int max_pkts = 0;
    int send_quit = 0;

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--bind") == 0 && i + 1 < argc) bind_ip = argv[++i];
        else if (strcmp(argv[i], "--peer") == 0 && i + 1 < argc) peer_ip = argv[++i];
        else if (strcmp(argv[i], "--iface") == 0 && i + 1 < argc) iface = argv[++i];
        else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--size") == 0 && i + 1 < argc) size = atoi(argv[++i]);
        else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = atoi(argv[++i]);
        else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) warmup = atoi(argv[++i]);
        else if (strcmp(argv[i], "--spin") == 0) spin = 1;
        else if (strcmp(argv[i], "--busy-poll") == 0 && i + 1 < argc) busy_poll_us = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-pkts") == 0 && i + 1 < argc) max_pkts = atoi(argv[++i]);
        else if (strcmp(argv[i], "--quit") == 0) send_quit = 1;
    }

    int fd = make_socket(bind_ip, port, iface, spin, busy_poll_us);
    if (fd < 0) return 1;
    int rc = is_server ? run_server(fd, spin, max_pkts)
                       : run_client(fd, peer_ip, port, size, iters, warmup, spin, send_quit);
    close(fd);
    return rc;
}
