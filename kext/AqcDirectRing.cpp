// AqcDirectRing.kext — Minimal Apple Silicon arm64e IOKit sidecar for AQC113 (pci1d6a,4c0).
// Attaches to IOResources without disturbing AppleEthernetAquantiaAqtion113 (en0 stays 100% live).
// Locates lan-10gb@0 (IOPCIDevice 1d6a:04c0), maps BAR0 (512 KiB MMIO) and allocates a
// 4 MiB DART-mapped DMA slab via IOMapper::copyMapperForDevice(pciDev) + IODMACommand,
// exposing both to root userspace via AqcDirectRingUserClient (ABI in kext/AqcUCIO.h).

#include <IOKit/IOLib.h>
#include <IOKit/IOService.h>
#include <IOKit/IOUserClient.h>
#include <IOKit/IOBufferMemoryDescriptor.h>
#include <IOKit/IODMACommand.h>
#include <IOKit/IOMapper.h>
#include <IOKit/IODeviceMemory.h>
#include <IOKit/pci/IOPCIDevice.h>
#include <libkern/OSByteOrder.h>
#include <string.h>

#include "AqcUCIO.h"

#define AQC_KLOG(fmt, ...) IOLog("AqcDirectRing: " fmt "\n", ##__VA_ARGS__)

class AqcDirectRing : public IOService {
    OSDeclareDefaultStructors(AqcDirectRing)

public:
    bool start(IOService *provider) override;
    void stop(IOService *provider) override;
    void free() override;

    uint32_t read32(uint32_t offset);
    void write32(uint32_t offset, uint32_t value);
    void getInfo(struct aqc_info_resp *out);
    IOMemoryDescriptor *getBar0Desc() const { return bar0Desc_; }
    IOMemoryDescriptor *getDmaDesc() const { return dmaBuf_; }

private:
    IOPCIDevice              *pciDev_ = nullptr;
    IODeviceMemory           *bar0Desc_ = nullptr;
    IOMemoryMap              *bar0Map_ = nullptr;
    volatile uint8_t         *bar0Base_ = nullptr;
    uint64_t                  bar0Size_ = 0;

    IOMapper                 *mapper_ = nullptr;
    IOBufferMemoryDescriptor *dmaBuf_ = nullptr;
    IODMACommand             *dmaCmd_ = nullptr;
    uint32_t                  dmaSegCount_ = 0;
    struct aqc_dma_seg        dmaSegs_[AQC_MAX_DMA_SEGS];

    IOPCIDevice *findAqcPciDevice();
};

class AqcDirectRingUserClient : public IOUserClient {
    OSDeclareDefaultStructors(AqcDirectRingUserClient)

public:
    bool initWithTask(task_t owningTask, void *securityToken, UInt32 type, OSDictionary *properties) override;
    bool start(IOService *provider) override;
    IOReturn clientClose() override;
    IOReturn externalMethod(uint32_t selector, IOExternalMethodArguments *args,
                            IOExternalMethodDispatch *dispatch, OSObject *target, void *reference) override;
    IOReturn clientMemoryForType(UInt32 type, IOOptionBits *options, IOMemoryDescriptor **memory) override;

private:
    AqcDirectRing *owner_ = nullptr;
};

OSDefineMetaClassAndStructors(AqcDirectRing, IOService)
OSDefineMetaClassAndStructors(AqcDirectRingUserClient, IOUserClient)

static uint32_t readPropU32(IORegistryEntry *entry, const char *key) {
    OSObject *obj = entry->copyProperty(key);
    if (!obj) return 0;
    uint32_t val = 0;
    if (OSData *d = OSDynamicCast(OSData, obj)) {
        if (d->getLength() >= 4) {
            memcpy(&val, d->getBytesNoCopy(), 4);
        }
    } else if (OSNumber *n = OSDynamicCast(OSNumber, obj)) {
        val = n->unsigned32BitValue();
    }
    obj->release();
    return val;
}

IOPCIDevice *AqcDirectRing::findAqcPciDevice() {
    OSDictionary *matching = IOService::serviceMatching("IOPCIDevice");
    if (!matching) return nullptr;
    OSIterator *iter = IOService::getMatchingServices(matching);
    matching->release();
    if (!iter) return nullptr;

    IOPCIDevice *found = nullptr;
    while (OSObject *obj = iter->getNextObject()) {
        IOPCIDevice *dev = OSDynamicCast(IOPCIDevice, obj);
        if (!dev) continue;
        uint32_t vid = readPropU32(dev, "vendor-id");
        uint32_t did = readPropU32(dev, "device-id");
        if (vid == 0x1d6au && did == 0x04c0u) {
            dev->retain();
            found = dev;
            break;
        }
    }
    iter->release();
    return found;
}

bool AqcDirectRing::start(IOService *provider) {
    if (!IOService::start(provider)) return false;

    memset(dmaSegs_, 0, sizeof(dmaSegs_));

    pciDev_ = findAqcPciDevice();
    if (!pciDev_) {
        AQC_KLOG("AQC113 (1d6a:04c0) IOPCIDevice not found");
        return false;
    }

    // Grab BAR0 (512 KiB MMIO) without opening/evicting AppleEthernetAquantiaAqtion113.
    bar0Desc_ = pciDev_->getDeviceMemoryWithIndex(0);
    if (!bar0Desc_) {
        AQC_KLOG("getDeviceMemoryWithIndex(0) returned null");
        return false;
    }
    bar0Desc_->retain();
    bar0Size_ = bar0Desc_->getLength();
    bar0Map_ = bar0Desc_->map();
    if (bar0Map_) {
        bar0Base_ = (volatile uint8_t *)bar0Map_->getVirtualAddress();
    }
    AQC_KLOG("BAR0 mapped size=%llu reg[0x10]=0x%08x reg[0x18]=0x%08x",
             (unsigned long long)bar0Size_, read32(0x10u), read32(0x18u));

    // Allocate 4 MiB DMA slab and map it through lan-10gb@0's Apple Silicon DART IOMMU.
    dmaBuf_ = IOBufferMemoryDescriptor::inTaskWithPhysicalMask(
        kernel_task,
        kIODirectionInOut | kIOMemoryKernelUserShared,
        AQC_DMA_SLAB_BYTES,
        0);
    if (!dmaBuf_) {
        AQC_KLOG("IOBufferMemoryDescriptor alloc failed");
        return false;
    }
    IOReturn kr = dmaBuf_->prepare(kIODirectionInOut);
    if (kr != kIOReturnSuccess) {
        AQC_KLOG("dmaBuf prepare failed: 0x%x", kr);
        return false;
    }
    memset(dmaBuf_->getBytesNoCopy(), 0, AQC_DMA_SLAB_BYTES);

    mapper_ = IOMapper::copyMapperForDevice(pciDev_);
    AQC_KLOG("DART mapper=%p", mapper_);

    dmaCmd_ = IODMACommand::withSpecification(
        kIODMACommandOutputHost64,
        64,
        0,
        IODMACommand::kMapped,
        0,
        16384,
        mapper_);
    if (!dmaCmd_) {
        AQC_KLOG("IODMACommand::withSpecification failed");
        return false;
    }
    kr = dmaCmd_->setMemoryDescriptor(dmaBuf_, true);
    if (kr != kIOReturnSuccess) {
        AQC_KLOG("dmaCmd->setMemoryDescriptor failed: 0x%x", kr);
        return false;
    }

    UInt64 offset = 0;
    uint32_t segIdx = 0;
    while (offset < AQC_DMA_SLAB_BYTES && segIdx < AQC_MAX_DMA_SEGS) {
        IODMACommand::Segment64 seg = {0, 0};
        UInt32 numSegs = 1;
        kr = dmaCmd_->gen64IOVMSegments(&offset, &seg, &numSegs);
        if (kr != kIOReturnSuccess || numSegs == 0) break;
        dmaSegs_[segIdx].iova = seg.fIOVMAddr;
        dmaSegs_[segIdx].len = seg.fLength;
        segIdx++;
    }
    dmaSegCount_ = segIdx;
    AQC_KLOG("DMA slab ready: %u bytes in %u DART segs (seg0=0x%llx len=%llu)",
             AQC_DMA_SLAB_BYTES, dmaSegCount_,
             dmaSegCount_ ? (unsigned long long)dmaSegs_[0].iova : 0ULL,
             dmaSegCount_ ? (unsigned long long)dmaSegs_[0].len : 0ULL);

    registerService();
    return true;
}

void AqcDirectRing::stop(IOService *provider) {
    if (dmaCmd_) {
        dmaCmd_->complete();
        dmaCmd_->clearMemoryDescriptor();
        dmaCmd_->release();
        dmaCmd_ = nullptr;
    }
    if (dmaBuf_) {
        dmaBuf_->complete(kIODirectionInOut);
        dmaBuf_->release();
        dmaBuf_ = nullptr;
    }
    if (mapper_) {
        mapper_->release();
        mapper_ = nullptr;
    }
    if (bar0Map_) {
        bar0Map_->release();
        bar0Map_ = nullptr;
        bar0Base_ = nullptr;
    }
    if (bar0Desc_) {
        bar0Desc_->release();
        bar0Desc_ = nullptr;
    }
    if (pciDev_) {
        pciDev_->release();
        pciDev_ = nullptr;
    }
    IOService::stop(provider);
}

void AqcDirectRing::free() {
    IOService::free();
}

uint32_t AqcDirectRing::read32(uint32_t offset) {
    if (!bar0Base_ || offset + 4u > bar0Size_ || (offset & 3u)) return 0xFFFFFFFFu;
    uint32_t v = OSReadLittleInt32((volatile void *)bar0Base_, offset);
    OSSynchronizeIO();
    return v;
}

void AqcDirectRing::write32(uint32_t offset, uint32_t value) {
    if (!bar0Base_ || offset + 4u > bar0Size_ || (offset & 3u)) return;
    OSWriteLittleInt32((volatile void *)bar0Base_, offset, value);
    OSSynchronizeIO();
}

void AqcDirectRing::getInfo(struct aqc_info_resp *out) {
    memset(out, 0, sizeof(*out));
    out->vendor_id = 0x1d6au;
    out->device_id = 0x04c0u;
    out->bar0_index = 0;
    out->bar0_type = 0;
    out->bar0_size = bar0Size_;
    out->bar0_mappable = bar0Desc_ ? 1u : 0u;
    out->dma_seg_count = dmaSegCount_;
    out->dma_total_bytes = AQC_DMA_SLAB_BYTES;
    out->reg_alive_0x10 = read32(0x10u);
    out->fw_ver_0x18 = read32(0x18u);
    for (uint32_t i = 0; i < dmaSegCount_ && i < AQC_MAX_DMA_SEGS; i++) {
        out->segs[i] = dmaSegs_[i];
    }
}

bool AqcDirectRingUserClient::initWithTask(task_t owningTask, void *securityToken, UInt32 type, OSDictionary *properties) {
    if (clientHasPrivilege(owningTask, kIOClientPrivilegeAdministrator) != kIOReturnSuccess) {
        AQC_KLOG("UserClient rejected non-root caller");
        return false;
    }
    return IOUserClient::initWithTask(owningTask, securityToken, type, properties);
}

bool AqcDirectRingUserClient::start(IOService *provider) {
    if (!IOUserClient::start(provider)) return false;
    owner_ = OSDynamicCast(AqcDirectRing, provider);
    return owner_ != nullptr;
}

IOReturn AqcDirectRingUserClient::clientClose() {
    terminate();
    return kIOReturnSuccess;
}

IOReturn AqcDirectRingUserClient::externalMethod(
    uint32_t selector, IOExternalMethodArguments *args,
    IOExternalMethodDispatch *dispatch, OSObject *target, void *reference) {
    (void)dispatch; (void)target; (void)reference;
    if (!owner_) return kIOReturnNotReady;

    switch (selector) {
    case kAqcMethodGetInfo: {
        if (!args->structureOutput || args->structureOutputSize < sizeof(struct aqc_info_resp)) {
            return kIOReturnBadArgument;
        }
        owner_->getInfo((struct aqc_info_resp *)args->structureOutput);
        args->structureOutputSize = sizeof(struct aqc_info_resp);
        return kIOReturnSuccess;
    }
    case kAqcMethodRead32: {
        if (args->scalarInputCount < 1 || args->scalarOutputCount < 1) return kIOReturnBadArgument;
        args->scalarOutput[0] = owner_->read32((uint32_t)args->scalarInput[0]);
        args->scalarOutputCount = 1;
        return kIOReturnSuccess;
    }
    case kAqcMethodWrite32: {
        if (args->scalarInputCount < 2) return kIOReturnBadArgument;
        owner_->write32((uint32_t)args->scalarInput[0], (uint32_t)args->scalarInput[1]);
        return kIOReturnSuccess;
    }
    default:
        return kIOReturnUnsupported;
    }
}

IOReturn AqcDirectRingUserClient::clientMemoryForType(
    UInt32 type, IOOptionBits *options, IOMemoryDescriptor **memory) {
    if (!owner_ || !memory) return kIOReturnNotReady;
    IOMemoryDescriptor *desc = nullptr;
    if (type == kAqcMemTypeBar0) {
        desc = owner_->getBar0Desc();
        if (options) *options = kIOMapInhibitCache;
    } else if (type == kAqcMemTypeDma) {
        desc = owner_->getDmaDesc();
        if (options) *options = kIOMapDefaultCache;
    } else {
        return kIOReturnBadArgument;
    }
    if (!desc) return kIOReturnNoMemory;
    desc->retain();
    *memory = desc;
    return kIOReturnSuccess;
}
