// RoCEv2 (IBTA Annex A17) wire-format encoder/decoder + ARMv8 hardware IEEE CRC-32 ICRC.
#ifndef AQC_ROCE_WIRE_H
#define AQC_ROCE_WIRE_H

#include <arpa/inet.h>
#include <stdint.h>
#include <string.h>

#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#define ROCE_HW_CRC32 1
#else
#define ROCE_HW_CRC32 0
#endif

// InfiniBand RC opcodes (IBTA Vol 1 Table 38)
#define IB_OP_RC_SEND_FIRST           0x00
#define IB_OP_RC_SEND_MIDDLE          0x01
#define IB_OP_RC_SEND_LAST            0x02
#define IB_OP_RC_SEND_ONLY            0x04
#define IB_OP_RC_RDMA_WRITE_ONLY      0x0a
#define IB_OP_RC_RDMA_READ_REQUEST    0x0c
#define IB_OP_RC_RDMA_READ_RESP_FIRST 0x0d
#define IB_OP_RC_RDMA_READ_RESP_MID   0x0e
#define IB_OP_RC_RDMA_READ_RESP_LAST  0x0f
#define IB_OP_RC_RDMA_READ_RESP_ONLY  0x10
#define IB_OP_RC_ACKNOWLEDGE          0x11

#define ROCE_V2_UDP_PORT 4791

typedef struct __attribute__((packed)) {
    uint8_t  opcode;
    uint8_t  se_m_pad_tver;
    uint16_t pkey;
    uint8_t  f_b_rsv6;
    uint8_t  dst_qpn[3];
    uint8_t  ack_rsv7;
    uint8_t  psn[3];
} roce_bth_t;

typedef struct __attribute__((packed)) {
    uint64_t vaddr_be;
    uint32_t rkey_be;
    uint32_t dmalen_be;
} roce_reth_t;

typedef struct __attribute__((packed)) {
    uint8_t syndrome;
    uint8_t msn[3];
} roce_aeth_t;

typedef struct __attribute__((packed)) {
    uint8_t  vtf[4];      // version(4) + tc(8) + flow(20)
    uint16_t payload_len; // big-endian (UDP hdr + payload)
    uint8_t  next_hdr;    // 17 (UDP)
    uint8_t  hop_limit;
    uint8_t  src[16];
    uint8_t  dst[16];
} roce_ip6_hdr_t;

typedef struct __attribute__((packed)) {
    uint8_t  ver_ihl;
    uint8_t  tos;
    uint16_t tot_len;
    uint16_t id;
    uint16_t frag_off;
    uint8_t  ttl;
    uint8_t  proto;
    uint16_t check;
    uint8_t  src[4];
    uint8_t  dst[4];
} roce_ip4_hdr_t;

typedef struct __attribute__((packed)) {
    uint16_t src_port;
    uint16_t dst_port;
    uint16_t len;
    uint16_t check;
} roce_udp_hdr_t;

static inline uint32_t crc32_ieee_update(uint32_t crc, const uint8_t *data, size_t len) {
#if ROCE_HW_CRC32
    size_t i = 0;
    while (i + 8 <= len) {
        uint64_t v;
        memcpy(&v, data + i, 8);
        crc = __crc32d(crc, v);
        i += 8;
    }
    while (i + 4 <= len) {
        uint32_t v;
        memcpy(&v, data + i, 4);
        crc = __crc32w(crc, v);
        i += 4;
    }
    while (i < len) {
        crc = __crc32b(crc, data[i++]);
    }
    return crc;
#else
    for (size_t i = 0; i < len; i++) {
        crc ^= data[i];
        for (int b = 0; b < 8; b++) {
            crc = (crc >> 1) ^ (0xEDB88320u & (uint32_t)-(int32_t)(crc & 1u));
        }
    }
    return crc;
#endif
}

static inline uint64_t roce_htonll(uint64_t v) {
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    return __builtin_bswap64(v);
#else
    return v;
#endif
}

static inline void roce_put_be24(uint8_t dst[3], uint32_t v) {
    dst[0] = (uint8_t)((v >> 16) & 0xFFu);
    dst[1] = (uint8_t)((v >> 8) & 0xFFu);
    dst[2] = (uint8_t)(v & 0xFFu);
}

static inline uint32_t roce_get_be24(const uint8_t src[3]) {
    return ((uint32_t)src[0] << 16) | ((uint32_t)src[1] << 8) | (uint32_t)src[2];
}

// Compute RoCEv2 IPv6 ICRC (returned in little-endian wire byte order as uint32_t).
// udp_payload = BTH + ext + data + pad (everything inside UDP BEFORE the 4-byte ICRC).
static inline uint32_t roce_icrc_ipv6(
    const uint8_t src_ip6[16],
    const uint8_t dst_ip6[16],
    uint16_t src_port_host,
    uint16_t dst_port_host,
    const uint8_t *udp_payload,
    size_t udp_payload_len_no_icrc
) {
    uint8_t pshdr[8 + 40 + 8 + 12];
    memset(pshdr, 0xFF, 8); // 8-byte virtual LRH of 0xFF

    roce_ip6_hdr_t *ip6 = (roce_ip6_hdr_t *)(pshdr + 8);
    ip6->vtf[0] = 0x6Fu; // version=6, priority=0xF
    ip6->vtf[1] = 0xFFu;
    ip6->vtf[2] = 0xFFu;
    ip6->vtf[3] = 0xFFu;
    uint16_t udp_tot = (uint16_t)(8 + udp_payload_len_no_icrc + 4);
    ip6->payload_len = htons(udp_tot);
    ip6->next_hdr = 17; // UDP
    ip6->hop_limit = 0xFFu;
    memcpy(ip6->src, src_ip6, 16);
    memcpy(ip6->dst, dst_ip6, 16);

    roce_udp_hdr_t *udp = (roce_udp_hdr_t *)(pshdr + 8 + 40);
    udp->src_port = htons(src_port_host);
    udp->dst_port = htons(dst_port_host);
    udp->len = htons(udp_tot);
    udp->check = 0xFFFFu;

    // Copy BTH (12 bytes) and mask f_b_rsv6 (byte 4) to 0xFF
    memcpy(pshdr + 8 + 40 + 8, udp_payload, 12);
    pshdr[8 + 40 + 8 + 4] = 0xFFu;

    uint32_t crc = 0xFFFFFFFFu;
    crc = crc32_ieee_update(crc, pshdr, sizeof(pshdr));
    if (udp_payload_len_no_icrc > 12) {
        crc = crc32_ieee_update(crc, udp_payload + 12, udp_payload_len_no_icrc - 12);
    }
    return ~crc; // little-endian wire value on little-endian hosts
}

// Compute RoCEv2 IPv4 ICRC (IBTA Annex A17, returned in little-endian wire byte order):
// 8-byte virtual LRH (0xFF) + 20-byte IPv4 (tos=0xFF, ttl=0xFF, check=0xFFFF)
// + 8-byte UDP (check=0xFFFF) + 12-byte BTH (bth[4]=0xFF) + remaining payload.
static inline uint32_t roce_icrc_ipv4(
    const roce_ip4_hdr_t *ip4_wire,
    uint16_t src_port_host,
    uint16_t dst_port_host,
    const uint8_t *udp_payload,
    size_t udp_payload_len_no_icrc
) {
    uint8_t pshdr[8 + 20 + 8 + 12];
    memset(pshdr, 0xFF, 8);

    roce_ip4_hdr_t *ip4 = (roce_ip4_hdr_t *)(pshdr + 8);
    *ip4 = *ip4_wire;
    ip4->tos = 0xFFu;
    ip4->ttl = 0xFFu;
    ip4->check = 0xFFFFu;

    roce_udp_hdr_t *udp = (roce_udp_hdr_t *)(pshdr + 8 + 20);
    uint16_t udp_tot = (uint16_t)(8 + udp_payload_len_no_icrc + 4);
    udp->src_port = htons(src_port_host);
    udp->dst_port = htons(dst_port_host);
    udp->len = htons(udp_tot);
    udp->check = 0xFFFFu;

    memcpy(pshdr + 8 + 20 + 8, udp_payload, 12);
    pshdr[8 + 20 + 8 + 4] = 0xFFu;

    uint32_t crc = 0xFFFFFFFFu;
    crc = crc32_ieee_update(crc, pshdr, sizeof(pshdr));
    if (udp_payload_len_no_icrc > 12) {
        crc = crc32_ieee_update(crc, udp_payload + 12, udp_payload_len_no_icrc - 12);
    }
    return ~crc;
}

static inline uint16_t ip4_hdr_csum(const void *hdr, size_t len) {
    const uint16_t *p = (const uint16_t *)hdr;
    uint32_t sum = 0;
    for (size_t i = 0; i < len / 2; i++) sum += p[i];
    while (sum >> 16) sum = (sum & 0xFFFFu) + (sum >> 16);
    return (uint16_t)(~sum);
}

// Build a full IPv4 + UDP + RoCEv2 RC RDMA_WRITE_ONLY packet (for IP_HDRINCL raw TX).
// Returns total IPv4 packet length.
static inline size_t roce_build_rc_write_only_v4(
    uint8_t *out,
    const uint8_t src_ip4[4],
    const uint8_t dst_ip4[4],
    uint16_t src_port,
    uint32_t dst_qpn,
    uint32_t psn,
    uint64_t remote_vaddr,
    uint32_t rkey,
    const uint8_t *data,
    uint32_t len,
    int ack_req,
    uint8_t tos
) {
    uint32_t pad = (4u - (len & 3u)) & 3u;
    size_t body_len = 28u + len + pad;
    uint16_t udp_len = (uint16_t)(8u + body_len + 4u);
    uint16_t ip_len = (uint16_t)(20u + udp_len);

    roce_ip4_hdr_t *ip4 = (roce_ip4_hdr_t *)out;
    ip4->ver_ihl = 0x45u;
    ip4->tos = tos;
    ip4->tot_len = htons(ip_len); // NOTE: macOS IP_HDRINCL expects host-order ip_len on some BSDs, swapped at send if needed
    ip4->id = htons(0x1337u); // Non-zero so XNU IP_HDRINCL preserves ip_id untouched for ICRC!
    ip4->frag_off = htons(0x4000u); // DF
    ip4->ttl = 64;
    ip4->proto = 17;
    ip4->check = 0;
    memcpy(ip4->src, src_ip4, 4);
    memcpy(ip4->dst, dst_ip4, 4);

    roce_udp_hdr_t *udp = (roce_udp_hdr_t *)(out + 20);
    udp->src_port = htons(src_port);
    udp->dst_port = htons(ROCE_V2_UDP_PORT);
    udp->len = htons(udp_len);
    udp->check = 0;

    uint8_t *roce = out + 28;
    roce_bth_t *bth = (roce_bth_t *)roce;
    bth->opcode = IB_OP_RC_RDMA_WRITE_ONLY;
    bth->se_m_pad_tver = (uint8_t)((pad & 3u) << 4);
    bth->pkey = htons(0xFFFFu);
    bth->f_b_rsv6 = 0;
    roce_put_be24(bth->dst_qpn, dst_qpn);
    bth->ack_rsv7 = ack_req ? 0x80u : 0x00u;
    roce_put_be24(bth->psn, psn & 0xFFFFFFu);

    roce_reth_t *reth = (roce_reth_t *)(roce + 12);
    reth->vaddr_be = roce_htonll(remote_vaddr);
    reth->rkey_be = htonl(rkey);
    reth->dmalen_be = htonl(len);

    if (len > 0) memcpy(roce + 28, data, len);
    if (pad > 0) memset(roce + 28 + len, 0, pad);

    // Compute ICRC with network-byte-order IPv4 header
    uint32_t icrc = roce_icrc_ipv4(ip4, src_port, ROCE_V2_UDP_PORT, roce, body_len);
    memcpy(roce + body_len, &icrc, 4);
    ip4->check = ip4_hdr_csum(ip4, 20);
    return ip_len;
}

static inline size_t roce_build_rc_read_req_v4(
    uint8_t *out,
    const uint8_t src_ip4[4],
    const uint8_t dst_ip4[4],
    uint16_t src_port,
    uint32_t dst_qpn,
    uint32_t psn,
    uint64_t remote_vaddr,
    uint32_t rkey,
    uint32_t len,
    uint8_t tos
) {
    uint16_t udp_len = (uint16_t)(8u + 28u + 4u);
    uint16_t ip_len = (uint16_t)(20u + udp_len);

    roce_ip4_hdr_t *ip4 = (roce_ip4_hdr_t *)out;
    ip4->ver_ihl = 0x45u;
    ip4->tos = tos;
    ip4->tot_len = htons(ip_len);
    ip4->id = htons(0x1337u);
    ip4->frag_off = htons(0x4000u);
    ip4->ttl = 64;
    ip4->proto = 17;
    ip4->check = 0;
    memcpy(ip4->src, src_ip4, 4);
    memcpy(ip4->dst, dst_ip4, 4);

    roce_udp_hdr_t *udp = (roce_udp_hdr_t *)(out + 20);
    udp->src_port = htons(src_port);
    udp->dst_port = htons(ROCE_V2_UDP_PORT);
    udp->len = htons(udp_len);
    udp->check = 0;

    uint8_t *roce = out + 28;
    roce_bth_t *bth = (roce_bth_t *)roce;
    bth->opcode = IB_OP_RC_RDMA_READ_REQUEST;
    bth->se_m_pad_tver = 0;
    bth->pkey = htons(0xFFFFu);
    bth->f_b_rsv6 = 0;
    roce_put_be24(bth->dst_qpn, dst_qpn);
    bth->ack_rsv7 = 0x80u;
    roce_put_be24(bth->psn, psn & 0xFFFFFFu);

    roce_reth_t *reth = (roce_reth_t *)(roce + 12);
    reth->vaddr_be = roce_htonll(remote_vaddr);
    reth->rkey_be = htonl(rkey);
    reth->dmalen_be = htonl(len);

    uint32_t icrc = roce_icrc_ipv4(ip4, src_port, ROCE_V2_UDP_PORT, roce, 28u);
    memcpy(roce + 28u, &icrc, 4);
    ip4->check = ip4_hdr_csum(ip4, 20);
    return ip_len;
}

// Build a single-packet RC RDMA_WRITE_ONLY UDP payload (<= path MTU) over IPv6.
// Returns total UDP payload length (including 4-byte ICRC).
static inline size_t roce_build_rc_write_only_v6(
    uint8_t *out,
    const uint8_t src_ip6[16],
    const uint8_t dst_ip6[16],
    uint16_t src_port,
    uint32_t dst_qpn,
    uint32_t psn,
    uint64_t remote_vaddr,
    uint32_t rkey,
    const uint8_t *data,
    uint32_t len,
    int ack_req
) {
    uint32_t pad = (4u - (len & 3u)) & 3u;
    roce_bth_t *bth = (roce_bth_t *)out;
    bth->opcode = IB_OP_RC_RDMA_WRITE_ONLY;
    bth->se_m_pad_tver = (uint8_t)((pad & 3u) << 4);
    bth->pkey = htons(0xFFFFu);
    bth->f_b_rsv6 = 0;
    roce_put_be24(bth->dst_qpn, dst_qpn);
    bth->ack_rsv7 = ack_req ? 0x80u : 0x00u;
    roce_put_be24(bth->psn, psn & 0xFFFFFFu);

    roce_reth_t *reth = (roce_reth_t *)(out + 12);
    reth->vaddr_be = roce_htonll(remote_vaddr);
    reth->rkey_be = htonl(rkey);
    reth->dmalen_be = htonl(len);

    if (len > 0) memcpy(out + 28, data, len);
    if (pad > 0) memset(out + 28 + len, 0, pad);

    size_t body_len = 28u + len + pad;
    uint32_t icrc = roce_icrc_ipv6(src_ip6, dst_ip6, src_port, ROCE_V2_UDP_PORT, out, body_len);
    memcpy(out + body_len, &icrc, 4);
    return body_len + 4u;
}

// Build an RC RDMA_READ_REQUEST UDP payload over IPv6.
// Returns total UDP payload length (32 bytes: 12 BTH + 16 RETH + 4 ICRC).
static inline size_t roce_build_rc_read_req_v6(
    uint8_t *out,
    const uint8_t src_ip6[16],
    const uint8_t dst_ip6[16],
    uint16_t src_port,
    uint32_t dst_qpn,
    uint32_t psn,
    uint64_t remote_vaddr,
    uint32_t rkey,
    uint32_t len
) {
    roce_bth_t *bth = (roce_bth_t *)out;
    bth->opcode = IB_OP_RC_RDMA_READ_REQUEST;
    bth->se_m_pad_tver = 0;
    bth->pkey = htons(0xFFFFu);
    bth->f_b_rsv6 = 0;
    roce_put_be24(bth->dst_qpn, dst_qpn);
    bth->ack_rsv7 = 0x80u;
    roce_put_be24(bth->psn, psn & 0xFFFFFFu);

    roce_reth_t *reth = (roce_reth_t *)(out + 12);
    reth->vaddr_be = roce_htonll(remote_vaddr);
    reth->rkey_be = htonl(rkey);
    reth->dmalen_be = htonl(len);

    uint32_t icrc = roce_icrc_ipv6(src_ip6, dst_ip6, src_port, ROCE_V2_UDP_PORT, out, 28u);
    memcpy(out + 28u, &icrc, 4);
    return 32u;
}

// Build an RC ACKNOWLEDGE UDP payload over IPv6 (20 bytes: 12 BTH + 4 AETH + 4 ICRC).
static inline size_t roce_build_rc_ack_v6(
    uint8_t *out,
    const uint8_t src_ip6[16],
    const uint8_t dst_ip6[16],
    uint16_t src_port,
    uint32_t dst_qpn,
    uint32_t psn,
    uint32_t msn
) {
    roce_bth_t *bth = (roce_bth_t *)out;
    bth->opcode = IB_OP_RC_ACKNOWLEDGE;
    bth->se_m_pad_tver = 0;
    bth->pkey = htons(0xFFFFu);
    bth->f_b_rsv6 = 0;
    roce_put_be24(bth->dst_qpn, dst_qpn);
    bth->ack_rsv7 = 0;
    roce_put_be24(bth->psn, psn & 0xFFFFFFu);

    roce_aeth_t *aeth = (roce_aeth_t *)(out + 12);
    aeth->syndrome = 0x1Fu; // ACK + unlimited credits (IBTA Table 47)
    roce_put_be24(aeth->msn, msn & 0xFFFFFFu);

    uint32_t icrc = roce_icrc_ipv6(src_ip6, dst_ip6, src_port, ROCE_V2_UDP_PORT, out, 16u);
    memcpy(out + 16u, &icrc, 4);
    return 20u;
}

// Build an RC NAK (PSN Sequence Error, syndrome=0x60) UDP payload over IPv6 (20 bytes).
// `expected_psn` is the next PSN the responder expects the requester to retransmit from.
static inline size_t roce_build_rc_nak_psn_v6(
    uint8_t *out,
    const uint8_t src_ip6[16],
    const uint8_t dst_ip6[16],
    uint16_t src_port,
    uint32_t dst_qpn,
    uint32_t expected_psn,
    uint32_t msn
) {
    roce_bth_t *bth = (roce_bth_t *)out;
    bth->opcode = IB_OP_RC_ACKNOWLEDGE;
    bth->se_m_pad_tver = 0;
    bth->pkey = htons(0xFFFFu);
    bth->f_b_rsv6 = 0;
    roce_put_be24(bth->dst_qpn, dst_qpn);
    bth->ack_rsv7 = 0;
    roce_put_be24(bth->psn, expected_psn & 0xFFFFFFu);

    roce_aeth_t *aeth = (roce_aeth_t *)(out + 12);
    aeth->syndrome = 0x60u; // IBTA Table 47: NAK - PSN Sequence Error
    roce_put_be24(aeth->msn, msn & 0xFFFFFFu);

    uint32_t icrc = roce_icrc_ipv6(src_ip6, dst_ip6, src_port, ROCE_V2_UDP_PORT, out, 16u);
    memcpy(out + 16u, &icrc, 4);
    return 20u;
}

#endif // AQC_ROCE_WIRE_H
