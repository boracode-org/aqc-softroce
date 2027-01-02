// Hardware RoCEv2 RC Responder for Linux ConnectX-4 Lx (z840 mlx5_2).
// Allocates a registered MR and brings an RC QP to RTS; the ConnectX-4 Lx ASIC
// then answers RDMA_WRITE and RDMA_READ autonomously in silicon with zero CPU overhead.
//
// Build (on Ubuntu 24.04 x86_64 with libibverbs-dev, e.g. odin):
//   gcc -O2 -Wall -Wextra -o z840_rc_responder rocev2/z840_rc_responder.c -libverbs

#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <infiniband/verbs.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int parse_hex_gid(const char *hex, union ibv_gid *gid) {
    if (strlen(hex) != 32) return -1;
    for (int i = 0; i < 16; i++) {
        unsigned int b = 0;
        if (sscanf(hex + i * 2, "%2x", &b) != 1) return -1;
        gid->raw[i] = (uint8_t)b;
    }
    return 0;
}

static void fmt_gid(const union ibv_gid *gid, char out[33]) {
    for (int i = 0; i < 16; i++) snprintf(out + i * 2, 3, "%02x", gid->raw[i]);
    out[32] = '\0';
}

int main(int argc, char **argv) {
    const char *dev_name = "mlx5_2";
    int gid_index = 3; // RoCEv2 IPv6 link-local GID index (inspect with show_gids)
    int mtu_bytes = 1024;
    size_t mr_size = 1024 * 1024;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--dev") == 0 && i + 1 < argc) dev_name = argv[++i];
        else if (strcmp(argv[i], "--gid-idx") == 0 && i + 1 < argc) gid_index = atoi(argv[++i]);
        else if (strcmp(argv[i], "--mtu") == 0 && i + 1 < argc) mtu_bytes = atoi(argv[++i]);
    }

    int num_dev = 0;
    struct ibv_device **devs = ibv_get_device_list(&num_dev);
    if (!devs || num_dev <= 0) {
        fprintf(stderr, "ibv_get_device_list failed\n");
        return 1;
    }
    struct ibv_device *chosen = NULL;
    for (int i = 0; i < num_dev; i++) {
        if (strcmp(ibv_get_device_name(devs[i]), dev_name) == 0) {
            chosen = devs[i];
            break;
        }
    }
    if (!chosen) {
        fprintf(stderr, "device %s not found\n", dev_name);
        return 1;
    }

    struct ibv_context *ctx = ibv_open_device(chosen);
    ibv_free_device_list(devs);
    if (!ctx) {
        perror("ibv_open_device");
        return 1;
    }

    union ibv_gid local_gid;
    if (ibv_query_gid(ctx, 1, gid_index, &local_gid) != 0) {
        perror("ibv_query_gid");
        return 1;
    }

    struct ibv_pd *pd = ibv_alloc_pd(ctx);
    struct ibv_cq *cq = ibv_create_cq(ctx, 256, NULL, NULL, 0);
    uint8_t *buf = NULL;
    if (posix_memalign((void **)&buf, 4096, mr_size) != 0) return 1;
    memset(buf, 0x5A, mr_size);

    struct ibv_mr *mr = ibv_reg_mr(
        pd, buf, mr_size,
        IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ
    );
    if (!pd || !cq || !mr) {
        perror("pd/cq/mr");
        return 1;
    }

    struct ibv_qp_init_attr qia;
    memset(&qia, 0, sizeof(qia));
    qia.send_cq = cq;
    qia.recv_cq = cq;
    qia.qp_type = IBV_QPT_RC;
    qia.cap.max_send_wr = 64;
    qia.cap.max_recv_wr = 64;
    qia.cap.max_send_sge = 1;
    qia.cap.max_recv_sge = 1;

    struct ibv_qp *qp = ibv_create_qp(pd, &qia);
    if (!qp) {
        perror("ibv_create_qp");
        return 1;
    }

    struct ibv_qp_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_INIT;
    attr.pkey_index = 0;
    attr.port_num = 1;
    attr.qp_access_flags = IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_LOCAL_WRITE;
    if (ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS)) {
        perror("modify_qp INIT");
        return 1;
    }

    uint32_t local_psn = 0x1000u;
    char gid_hex[33];
    fmt_gid(&local_gid, gid_hex);
    printf("READY qpn=0x%x psn=0x%x rkey=0x%x vaddr=0x%llx gid=%s\n",
           qp->qp_num, local_psn, mr->rkey, (unsigned long long)(uintptr_t)buf, gid_hex);
    fflush(stdout);

    // Expect: PEER <qpn_hex> <psn_hex> <gid_32hex>
    char line[256];
    if (!fgets(line, sizeof(line), stdin)) return 1;
    unsigned int peer_qpn = 0, peer_psn = 0;
    char peer_gid_hex[64] = {0};
    if (sscanf(line, "PEER %x %x %32s", &peer_qpn, &peer_psn, peer_gid_hex) != 3) {
        fprintf(stderr, "bad PEER line: %s\n", line);
        return 1;
    }
    union ibv_gid peer_gid;
    if (parse_hex_gid(peer_gid_hex, &peer_gid) != 0) {
        fprintf(stderr, "bad peer gid: %s\n", peer_gid_hex);
        return 1;
    }

    enum ibv_mtu mtu = IBV_MTU_1024;
    if (mtu_bytes == 256) mtu = IBV_MTU_256;
    else if (mtu_bytes == 512) mtu = IBV_MTU_512;
    else if (mtu_bytes == 2048) mtu = IBV_MTU_2048;
    else if (mtu_bytes == 4096) mtu = IBV_MTU_4096;

    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTR;
    attr.path_mtu = mtu;
    attr.dest_qp_num = peer_qpn;
    attr.rq_psn = peer_psn & 0xFFFFFFu;
    attr.max_dest_rd_atomic = 4;
    attr.min_rnr_timer = 12;
    attr.ah_attr.is_global = 1;
    attr.ah_attr.port_num = 1;
    attr.ah_attr.grh.dgid = peer_gid;
    attr.ah_attr.grh.sgid_index = (uint8_t)gid_index;
    attr.ah_attr.grh.hop_limit = 64;
    if (ibv_modify_qp(qp, &attr,
                      IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                      IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER)) {
        perror("modify_qp RTR");
        return 1;
    }

    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTS;
    attr.timeout = 14;
    attr.retry_cnt = 7;
    attr.rnr_retry = 7;
    attr.sq_psn = local_psn & 0xFFFFFFu;
    attr.max_rd_atomic = 4;
    if (ibv_modify_qp(qp, &attr,
                      IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                      IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC)) {
        perror("modify_qp RTS");
        return 1;
    }

    printf("ARMED\n");
    fflush(stdout);

    // Command loop: VERIFY <offset> <len> | QUIT
    while (fgets(line, sizeof(line), stdin)) {
        unsigned int off = 0, len = 0;
        if (strncmp(line, "QUIT", 4) == 0) break;
        if (sscanf(line, "VERIFY %u %u", &off, &len) == 2) {
            if (off + len > mr_size) len = 0;
            uint32_t fnv = 2166136261u;
            for (unsigned int i = 0; i < len; i++) {
                fnv ^= buf[off + i];
                fnv *= 16777619u;
            }
            printf("VERIFIED off=%u len=%u fnv=0x%08x head=%02x%02x%02x%02x\n",
                   off, len, fnv,
                   len > 0 ? buf[off] : 0,
                   len > 1 ? buf[off + 1] : 0,
                   len > 2 ? buf[off + 2] : 0,
                   len > 3 ? buf[off + 3] : 0);
            fflush(stdout);
        }
    }

    ibv_destroy_qp(qp);
    ibv_destroy_cq(cq);
    ibv_dereg_mr(mr);
    ibv_dealloc_pd(pd);
    ibv_close_device(ctx);
    free(buf);
    return 0;
}
