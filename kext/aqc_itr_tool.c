// Inspect and tune live AQC113 hardware registers via AqcDirectRing.kext.
// Modes:
//   dump              — dump BAR0 alive/fw, DMA DART segs, active RX/TX rings, ITR timers, L4 filters, ART rows
//   itr-zero          — save current RX/TX ITR timers and zero them (ITR=0, min=0, max=0) on all active queues
//   itr-set <val_hex> — set RX/TX ITR control register value on active queues
//   read <off_hex>    — read single BAR0 32-bit register
//   write <off> <val> — write single BAR0 32-bit register
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "AqcUCIO.h"

static uint32_t aqc_r32(io_connect_t conn, uint32_t off) {
    uint64_t in = off, out = 0;
    uint32_t oc = 1;
    kern_return_t kr = IOConnectCallScalarMethod(conn, kAqcMethodRead32, &in, 1, &out, &oc);
    if (kr != KERN_SUCCESS) return 0xFFFFFFFFu;
    return (uint32_t)out;
}

static void aqc_w32(io_connect_t conn, uint32_t off, uint32_t val) {
    uint64_t in[2] = { off, val };
    IOConnectCallScalarMethod(conn, kAqcMethodWrite32, in, 2, NULL, NULL);
}

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "dump";

    io_service_t svc = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AqcDirectRing"));
    if (!svc) {
        fprintf(stderr, "AqcDirectRing service not found in IORegistry\n");
        return 1;
    }
    io_connect_t conn = IO_OBJECT_NULL;
    kern_return_t kr = IOServiceOpen(svc, mach_task_self(), 0, &conn);
    IOObjectRelease(svc);
    if (kr != KERN_SUCCESS) {
        fprintf(stderr, "IOServiceOpen(AqcDirectRing) failed: 0x%x\n", kr);
        return 2;
    }

    struct aqc_info_resp info;
    size_t info_sz = sizeof(info);
    kr = IOConnectCallStructMethod(conn, kAqcMethodGetInfo, NULL, 0, &info, &info_sz);
    if (kr != KERN_SUCCESS) {
        fprintf(stderr, "GET_INFO failed: 0x%x\n", kr);
        IOServiceClose(conn);
        return 3;
    }

    if (strcmp(mode, "dump") == 0) {
        printf("AQC113 PCI %04x:%04x BAR0 size=%llu mappable=%u alive=0x%08x fw=0x%08x\n",
               info.vendor_id, info.device_id,
               (unsigned long long)info.bar0_size, info.bar0_mappable,
               info.reg_alive_0x10, info.fw_ver_0x18);
        printf("DMA slab: %llu bytes in %u DART segs (seg0 iova=0x%llx len=%llu)\n",
               (unsigned long long)info.dma_total_bytes, info.dma_seg_count,
               info.dma_seg_count ? (unsigned long long)info.segs[0].iova : 0ULL,
               info.dma_seg_count ? (unsigned long long)info.segs[0].len : 0ULL);

        // Verify direct userspace BAR0 + DMA mmap
        mach_vm_address_t bar0_va = 0, dma_va = 0;
        mach_vm_size_t bar0_sz = 0, dma_sz = 0;
        kern_return_t mb = IOConnectMapMemory64(conn, kAqcMemTypeBar0, mach_task_self(), &bar0_va, &bar0_sz, kIOMapAnywhere);
        kern_return_t md = IOConnectMapMemory64(conn, kAqcMemTypeDma, mach_task_self(), &dma_va, &dma_sz, kIOMapAnywhere);
        printf("Userspace mmap: BAR0 kr=0x%x sz=%llu | DMA kr=0x%x sz=%llu\n",
               mb, (unsigned long long)bar0_sz, md, (unsigned long long)dma_sz);
        if (mb == KERN_SUCCESS) {
            volatile uint32_t *mmio = (volatile uint32_t *)(uintptr_t)bar0_va;
            printf("Direct userspace BAR0 read: [0x10]=0x%08x [0x18]=0x%08x [0x5700]=0x%08x [0x7900]=0x%08x\n",
                   mmio[0x10/4], mmio[0x18/4], mmio[0x5700/4], mmio[0x7900/4]);
        }

        printf("\n--- Active RX Rings (RDM 0x5B00 + q*0x20) & RX ITR (0x5A40 + q*4) ---\n");
        for (uint32_t q = 0; q < 32; q++) {
            uint32_t ctl = aqc_r32(conn, 0x5B08u + q * 0x20u);
            uint32_t itr = aqc_r32(conn, 0x5A40u + q * 4u);
            if ((ctl & (1u << 31)) || itr != 0) {
                uint32_t lo = aqc_r32(conn, 0x5B00u + q * 0x20u);
                uint32_t hi = aqc_r32(conn, 0x5B04u + q * 0x20u);
                uint32_t hd = aqc_r32(conn, 0x5B0Cu + q * 0x20u);
                uint32_t tl = aqc_r32(conn, 0x5B10u + q * 0x20u);
                printf("  RX q=%2u: en=%u base=0x%08x%08x ctl=0x%08x hd=%u tl=%u rx_itr=0x%08x (en=%u min=%uus max=%uus)\n",
                       q, (ctl >> 31) & 1u, hi, lo, ctl, hd & 0x1FFFu, tl & 0x1FFFu,
                       itr, (itr >> 1) & 1u, ((itr >> 8) & 0xFFu) * 2u, ((itr >> 16) & 0x1FFu) * 2u);
            }
        }

        printf("\n--- Active TX Rings (TDM 0x7C00 + q*0x40) & TX ITR (0x7C28 + q*0x40) ---\n");
        for (uint32_t q = 0; q < 32; q++) {
            uint32_t ctl = aqc_r32(conn, 0x7C08u + q * 0x40u);
            uint32_t itr = aqc_r32(conn, 0x7C28u + q * 0x40u);
            if ((ctl & (1u << 31)) || itr != 0) {
                uint32_t lo = aqc_r32(conn, 0x7C00u + q * 0x40u);
                uint32_t hi = aqc_r32(conn, 0x7C04u + q * 0x40u);
                uint32_t hd = aqc_r32(conn, 0x7C0Cu + q * 0x40u);
                uint32_t tl = aqc_r32(conn, 0x7C10u + q * 0x40u);
                printf("  TX q=%2u: en=%u base=0x%08x%08x ctl=0x%08x hd=%u tl=%u tx_itr=0x%08x (en=%u min=%uus max=%uus)\n",
                       q, (ctl >> 31) & 1u, hi, lo, ctl, hd & 0x1FFFu, tl & 0x1FFFu,
                       itr, (itr >> 1) & 1u, ((itr >> 8) & 0xFFu) * 2u, ((itr >> 16) & 0x1FFu) * 2u);
            }
        }

        printf("\n--- Global Interrupt Moderation / Throttle ---\n");
        printf("  ITR_MOD_EN (0x2300)=0x%08x  ITR_MSIX_MASK (0x2000)=0x%08x  ITR_MOD_CTRL (0x2080)=0x%08x\n",
               aqc_r32(conn, 0x2300u), aqc_r32(conn, 0x2000u), aqc_r32(conn, 0x2080u));
        printf("  L4_FILTERS (0x6520..0x653c):");
        for (uint32_t f = 0; f < 8; f++) printf(" [%u]=0x%x", f, aqc_r32(conn, 0x6520u + f * 4u));
        printf("\n");
    } else if (strcmp(mode, "itr-zero") == 0) {
        for (uint32_t q = 0; q < 32; q++) {
            uint32_t rx_old = aqc_r32(conn, 0x5A40u + q * 4u);
            if (rx_old != 0) {
                printf("RX q=%u itr 0x%08x -> 0x00000000\n", q, rx_old);
                aqc_w32(conn, 0x5A40u + q * 4u, 0u);
            }
            uint32_t tx_old = aqc_r32(conn, 0x7C28u + q * 0x40u);
            if (tx_old != 0) {
                printf("TX q=%u itr 0x%08x -> 0x00000000\n", q, tx_old);
                aqc_w32(conn, 0x7C28u + q * 0x40u, 0u);
            }
        }
        uint32_t g_old = aqc_r32(conn, 0x2300u);
        printf("Global 0x2300 was 0x%08x -> disabling moderation bit\n", g_old);
        aqc_w32(conn, 0x2300u, 0u);
    } else if (strcmp(mode, "itr-set") == 0 && argc >= 4) {
        uint32_t rxv = (uint32_t)strtoul(argv[2], NULL, 0);
        uint32_t txv = (uint32_t)strtoul(argv[3], NULL, 0);
        for (uint32_t q = 0; q < 32; q++) {
            if (aqc_r32(conn, 0x5B08u + q * 0x20u) & (1u << 31)) aqc_w32(conn, 0x5A40u + q * 4u, rxv);
            if (aqc_r32(conn, 0x7C08u + q * 0x40u) & (1u << 31)) aqc_w32(conn, 0x7C28u + q * 0x40u, txv);
        }
        printf("Set active RX ITR=0x%08x TX ITR=0x%08x\n", rxv, txv);
    } else if (strcmp(mode, "read") == 0 && argc >= 3) {
        uint32_t off = (uint32_t)strtoul(argv[2], NULL, 0);
        printf("[0x%x] = 0x%08x\n", off, aqc_r32(conn, off));
    } else if (strcmp(mode, "write") == 0 && argc >= 4) {
        uint32_t off = (uint32_t)strtoul(argv[2], NULL, 0);
        uint32_t val = (uint32_t)strtoul(argv[3], NULL, 0);
        aqc_w32(conn, off, val);
        // Never read back AQC113 read-to-lock firmware semaphores (0x03A0..0x03BC)!
        if (off >= 0x03A0u && off <= 0x03BCu) {
            printf("[0x%x] <= 0x%08x (semaphore released; no readback)\n", off, val);
        } else {
            printf("[0x%x] <= 0x%08x (readback=0x%08x)\n", off, val, aqc_r32(conn, off));
        }
    }

    IOServiceClose(conn);
    return 0;
}
