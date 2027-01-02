// Shared IOKit UserClient ABI between AqcDirectRing.kext and userspace clients.
#ifndef AQC_UCIO_H
#define AQC_UCIO_H

#include <stdint.h>

#define AQC_PCI_VENDOR_ID  0x1d6au
#define AQC_PCI_DEVICE_ID  0x04c0u
#define AQC_DMA_SLAB_BYTES (4u * 1024u * 1024u)
#define AQC_MAX_DMA_SEGS   32u

enum {
    kAqcMethodGetInfo = 0,
    kAqcMethodRead32  = 1,
    kAqcMethodWrite32 = 2,
    kAqcMethodCount   = 3,
};

enum {
    kAqcMemTypeBar0 = 0,
    kAqcMemTypeDma  = 1,
};

struct aqc_dma_seg {
    uint64_t iova;
    uint64_t len;
};

struct aqc_info_resp {
    uint32_t vendor_id;
    uint32_t device_id;
    uint32_t bar0_index;
    uint32_t bar0_type;
    uint64_t bar0_size;
    uint32_t bar0_mappable;
    uint32_t dma_seg_count;
    uint64_t dma_total_bytes;
    uint32_t reg_alive_0x10;
    uint32_t fw_ver_0x18;
    struct aqc_dma_seg segs[AQC_MAX_DMA_SEGS];
};

struct aqc_mmio_req {
    uint32_t offset;
    uint32_t value;
};

#endif // AQC_UCIO_H
