// [VTIER] victim store for the hot-expert RAM tier on a second card (see llama-moe-vtier.h)

#include "llama-moe-vtier.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>

#if defined(__linux__)
#include <csignal>
#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>
#define LLAMA_VTIER_LINUX 1
#endif

#if defined(LLAMA_VTIER_LINUX) && defined(__has_include)
#if __has_include(<vulkan/vulkan_core.h>)
#define VK_NO_PROTOTYPES 1
#include <vulkan/vulkan_core.h>
#define LLAMA_VTIER_VULKAN 1
#endif
#endif

static long vt_env_long(const char * name, long def, long lo, long hi) {
    const char * v = getenv(name);
    if (v == nullptr || *v == '\0') {
        return def;
    }
    char * end = nullptr;
    const long x = strtol(v, &end, 10);
    if (end == v || *end != '\0') {
        return def;
    }
    return std::clamp(x, lo, hi);
}

static constexpr size_t vt_mib = 1024ull * 1024ull;

// ---------------------------------------------------------------------------------------------------------------------
// backends: where the bytes live

namespace {

struct vt_ticket {
    int32_t  idx = -1; // staging buffer of the demotion, -1 = done
    uint64_t seq = 0;
};

struct vt_backend {
    virtual ~vt_backend() = default;
    virtual bool init(std::string & what) = 0;             // open the device; what = its name, or why not
    virtual size_t free_bytes() = 0;                        // memory free for the store (SIZE_MAX: unknown)
    virtual size_t used_bytes() { return 0; }               // memory other programs use on the card now (0: unknown)
    virtual bool alloc_chunk(size_t bytes) = 0;             // one more chunk of device memory, index = chunks so far
    virtual bool put_async(uint32_t chunk, size_t off, const void * src, size_t n, vt_ticket & t) = 0; // false: busy
    virtual void wait(const vt_ticket & t) = 0;            // the demotion's bytes are in the store
    virtual bool get_sync(uint32_t chunk, size_t off, void * dst, size_t n) = 0;
    virtual void shutdown() = 0;                            // free the chunks and close the device
};

struct vt_host_backend final : vt_backend {
    std::vector<char *> chunks;
    bool init(std::string & what) override { what = "host RAM (test)"; return true; }
    size_t free_bytes() override { return SIZE_MAX; }
    bool alloc_chunk(size_t bytes) override {
        char * p = (char *) malloc(bytes);
        if (!p) {
            return false;
        }
        chunks.push_back(p);
        return true;
    }
    bool put_async(uint32_t c, size_t off, const void * src, size_t n, vt_ticket & t) override {
        memcpy(chunks[c] + off, src, n);
        t = {};
        return true;
    }
    void wait(const vt_ticket &) override {}
    bool get_sync(uint32_t c, size_t off, void * dst, size_t n) override {
        memcpy(dst, chunks[c] + off, n);
        return true;
    }
    void shutdown() override {
        for (char * p : chunks) {
            free(p);
        }
        chunks.clear();
    }
    ~vt_host_backend() override { shutdown(); }
};

#ifdef LLAMA_VTIER_VULKAN

struct vt_vk_fns {
    PFN_vkGetInstanceProcAddr gipa = nullptr;
#define VT_FN(n) PFN_##n n = nullptr;
    VT_FN(vkCreateInstance) VT_FN(vkDestroyInstance) VT_FN(vkEnumeratePhysicalDevices) VT_FN(vkGetPhysicalDeviceProperties)
    VT_FN(vkGetPhysicalDeviceQueueFamilyProperties) VT_FN(vkGetPhysicalDeviceMemoryProperties)
    VT_FN(vkGetPhysicalDeviceMemoryProperties2) VT_FN(vkGetPhysicalDeviceProperties2) VT_FN(vkEnumerateDeviceExtensionProperties) VT_FN(vkCreateDevice)
    VT_FN(vkGetDeviceProcAddr)
    // device level
    VT_FN(vkDestroyDevice) VT_FN(vkGetDeviceQueue) VT_FN(vkCreateBuffer) VT_FN(vkDestroyBuffer)
    VT_FN(vkGetBufferMemoryRequirements) VT_FN(vkAllocateMemory) VT_FN(vkFreeMemory) VT_FN(vkBindBufferMemory)
    VT_FN(vkMapMemory) VT_FN(vkCreateCommandPool) VT_FN(vkDestroyCommandPool) VT_FN(vkAllocateCommandBuffers)
    VT_FN(vkResetCommandPool) VT_FN(vkBeginCommandBuffer) VT_FN(vkEndCommandBuffer) VT_FN(vkCmdCopyBuffer)
    VT_FN(vkCmdPipelineBarrier) VT_FN(vkQueueSubmit) VT_FN(vkCreateFence) VT_FN(vkDestroyFence) VT_FN(vkWaitForFences)
    VT_FN(vkResetFences) VT_FN(vkGetFenceStatus) VT_FN(vkDeviceWaitIdle)
#undef VT_FN
};

struct vt_vk_backend final : vt_backend {
    std::string device_spec;
    void *           lib = nullptr;
    vt_vk_fns        f;
    VkInstance       inst = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice         dev  = VK_NULL_HANDLE;
    VkQueue          q_put = VK_NULL_HANDLE, q_get = VK_NULL_HANDLE;
    std::mutex       mtx_q_put, mtx_q_get; // queues are externally synchronized (one mutex when they are the same)
    bool             one_queue = false;
    uint32_t         qfam = 0;
    uint32_t         mt_dev = UINT32_MAX, mt_stg = UINT32_MAX, heap_dev = 0;
    bool             has_budget = false;
    std::string      sysfs_used; // the kernel's count of the card's VRAM in use (all programs), from its PCI address
    size_t           margin = 512 * vt_mib;
    size_t           stg_bytes = 0;
    int              n_stg = 8;

    struct chunk { VkBuffer buf = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE; size_t bytes = 0; };
    std::vector<chunk> chunks;

    struct stg {
        VkBuffer        buf  = VK_NULL_HANDLE;
        VkDeviceMemory  mem  = VK_NULL_HANDLE;
        char *          map  = nullptr;
        VkCommandPool   pool = VK_NULL_HANDLE;
        VkCommandBuffer cb   = VK_NULL_HANDLE;
        VkFence         fence = VK_NULL_HANDLE;
        uint64_t        seq  = 0;
        bool            owned = false;   // a thread fills or submits it
        bool            pending = false; // submitted, fence not yet seen signalled
        int             waiters = 0;     // threads waiting on its fence
    };
    std::vector<stg> s_put, s_get;
    std::mutex       mtx_stg;
    std::condition_variable cv_get;
    uint64_t         seq = 0;

    explicit vt_vk_backend(std::string spec, size_t stg_bytes_, int n_stg_, size_t margin_)
        : device_spec(std::move(spec)), margin(margin_), stg_bytes(stg_bytes_), n_stg(n_stg_) {}
    ~vt_vk_backend() override { shutdown(); if (lib) { dlclose(lib); } }

    template <typename T> bool ifn(T & fp, const char * name) {
        fp = (T) f.gipa(inst, name);
        return fp != nullptr;
    }
    template <typename T> bool dfn(T & fp, const char * name) {
        fp = (T) f.vkGetDeviceProcAddr(dev, name);
        return fp != nullptr;
    }

    static std::string lower(std::string s) {
        for (auto & c : s) {
            c = (char) tolower((unsigned char) c);
        }
        return s;
    }

    bool init(std::string & what) override {
        if (!lib) {
            if (const char * icd = getenv("LLAMA_MOE_VTIER_ICD"); icd && *icd) {
                // this process uses Vulkan for nothing else: the loader reads these when the instance is made
                setenv("VK_DRIVER_FILES", icd, 1);
                setenv("VK_ICD_FILENAMES", icd, 1);
            }
            lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
            if (!lib) {
                what = std::string("no Vulkan loader: ") + dlerror();
                return false;
            }
        }
        f.gipa = (PFN_vkGetInstanceProcAddr) dlsym(lib, "vkGetInstanceProcAddr");
        if (!f.gipa || !ifn(f.vkCreateInstance, "vkCreateInstance")) {
            what = "the Vulkan loader has no vkGetInstanceProcAddr";
            return false;
        }
        VkApplicationInfo app = {};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "llama-moe-vtier";
        app.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo ici = {};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        if (f.vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) {
            what = "vkCreateInstance failed";
            return false;
        }
        bool ok = ifn(f.vkDestroyInstance, "vkDestroyInstance") && ifn(f.vkEnumeratePhysicalDevices, "vkEnumeratePhysicalDevices") &&
                  ifn(f.vkGetPhysicalDeviceProperties, "vkGetPhysicalDeviceProperties") &&
                  ifn(f.vkGetPhysicalDeviceQueueFamilyProperties, "vkGetPhysicalDeviceQueueFamilyProperties") &&
                  ifn(f.vkGetPhysicalDeviceMemoryProperties, "vkGetPhysicalDeviceMemoryProperties") &&
                  ifn(f.vkEnumerateDeviceExtensionProperties, "vkEnumerateDeviceExtensionProperties") &&
                  ifn(f.vkCreateDevice, "vkCreateDevice") && ifn(f.vkGetDeviceProcAddr, "vkGetDeviceProcAddr");
        ifn(f.vkGetPhysicalDeviceMemoryProperties2, "vkGetPhysicalDeviceMemoryProperties2");
        ifn(f.vkGetPhysicalDeviceProperties2, "vkGetPhysicalDeviceProperties2");
        if (!ok) {
            what = "missing Vulkan instance functions";
            shutdown();
            return false;
        }
        uint32_t n = 0;
        f.vkEnumeratePhysicalDevices(inst, &n, nullptr);
        std::vector<VkPhysicalDevice> devs(n);
        f.vkEnumeratePhysicalDevices(inst, &n, devs.data());
        std::string names;
        char * endp = nullptr;
        const long idx = strtol(device_spec.c_str(), &endp, 10);
        const bool by_idx = endp != device_spec.c_str() && *endp == '\0';
        for (uint32_t i = 0; i < n; ++i) {
            VkPhysicalDeviceProperties pr;
            f.vkGetPhysicalDeviceProperties(devs[i], &pr);
            names += std::string(names.empty() ? "" : ", ") + std::to_string(i) + ": " + pr.deviceName;
            if (phys == VK_NULL_HANDLE && (by_idx ? (long) i == idx : lower(pr.deviceName).find(lower(device_spec)) != std::string::npos)) {
                phys = devs[i];
                what = pr.deviceName;
            }
        }
        if (phys == VK_NULL_HANDLE) {
            what = "no Vulkan device matches \"" + device_spec + "\" (" + (names.empty() ? std::string("none found") : names) + ")";
            shutdown();
            return false;
        }
        // queue: a family that copies; a compute-only family first (its own hardware queues), two queues if it has them
        f.vkGetPhysicalDeviceQueueFamilyProperties(phys, &n, nullptr);
        std::vector<VkQueueFamilyProperties> qf(n);
        f.vkGetPhysicalDeviceQueueFamilyProperties(phys, &n, qf.data());
        int best = -1;
        for (uint32_t i = 0; i < n; ++i) {
            const VkQueueFlags fl = qf[i].queueFlags;
            if (!(fl & (VK_QUEUE_TRANSFER_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT)) || qf[i].queueCount == 0) {
                continue;
            }
            const int score = ((fl & VK_QUEUE_GRAPHICS_BIT) ? 0 : 2) + (qf[i].queueCount >= 2 ? 1 : 0);
            if (best < 0 || score > (((qf[best].queueFlags & VK_QUEUE_GRAPHICS_BIT) ? 0 : 2) + (qf[best].queueCount >= 2 ? 1 : 0))) {
                best = (int) i;
            }
        }
        if (best < 0) {
            what += ": no queue that copies";
            shutdown();
            return false;
        }
        qfam = (uint32_t) best;
        one_queue = qf[qfam].queueCount < 2;
        // memory types: device-local for the store (host-invisible first), host-visible cached for staging
        VkPhysicalDeviceMemoryProperties mp;
        f.vkGetPhysicalDeviceMemoryProperties(phys, &mp);
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
            const auto fl = mp.memoryTypes[i].propertyFlags;
            if ((fl & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
                    (mt_dev == UINT32_MAX || ((mp.memoryTypes[mt_dev].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
                                              !(fl & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)))) {
                mt_dev = i;
            }
            const auto hv = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            if ((fl & hv) == hv && !(fl & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
                    (mt_stg == UINT32_MAX || (!(mp.memoryTypes[mt_stg].propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) &&
                                              (fl & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)))) {
                mt_stg = i;
            }
        }
        if (mt_dev == UINT32_MAX || mt_stg == UINT32_MAX) {
            what += ": no device-local or host-visible memory type";
            shutdown();
            return false;
        }
        heap_dev = mp.memoryTypes[mt_dev].heapIndex;
        // VK_EXT_memory_budget: how much of the card is free now (other programs may use it)
        f.vkEnumerateDeviceExtensionProperties(phys, nullptr, &n, nullptr);
        std::vector<VkExtensionProperties> ext(n);
        f.vkEnumerateDeviceExtensionProperties(phys, nullptr, &n, ext.data());
        for (const auto & e : ext) {
            has_budget = has_budget || strcmp(e.extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) == 0;
        }
        has_budget = has_budget && f.vkGetPhysicalDeviceMemoryProperties2 != nullptr;
        const float prio[2] = { 1.0f, 1.0f };
        VkDeviceQueueCreateInfo qci = {};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = qfam;
        qci.queueCount = one_queue ? 1 : 2;
        qci.pQueuePriorities = prio;
        const char * exts[1] = { VK_EXT_MEMORY_BUDGET_EXTENSION_NAME };
        VkDeviceCreateInfo dci = {};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = has_budget ? 1 : 0;
        dci.ppEnabledExtensionNames = exts;
        if (f.vkCreateDevice(phys, &dci, nullptr, &dev) != VK_SUCCESS) {
            what += ": vkCreateDevice failed";
            shutdown();
            return false;
        }
        ok = dfn(f.vkDestroyDevice, "vkDestroyDevice") && dfn(f.vkGetDeviceQueue, "vkGetDeviceQueue") &&
             dfn(f.vkCreateBuffer, "vkCreateBuffer") && dfn(f.vkDestroyBuffer, "vkDestroyBuffer") &&
             dfn(f.vkGetBufferMemoryRequirements, "vkGetBufferMemoryRequirements") && dfn(f.vkAllocateMemory, "vkAllocateMemory") &&
             dfn(f.vkFreeMemory, "vkFreeMemory") && dfn(f.vkBindBufferMemory, "vkBindBufferMemory") && dfn(f.vkMapMemory, "vkMapMemory") &&
             dfn(f.vkCreateCommandPool, "vkCreateCommandPool") && dfn(f.vkDestroyCommandPool, "vkDestroyCommandPool") &&
             dfn(f.vkAllocateCommandBuffers, "vkAllocateCommandBuffers") && dfn(f.vkResetCommandPool, "vkResetCommandPool") &&
             dfn(f.vkBeginCommandBuffer, "vkBeginCommandBuffer") && dfn(f.vkEndCommandBuffer, "vkEndCommandBuffer") &&
             dfn(f.vkCmdCopyBuffer, "vkCmdCopyBuffer") && dfn(f.vkCmdPipelineBarrier, "vkCmdPipelineBarrier") &&
             dfn(f.vkQueueSubmit, "vkQueueSubmit") && dfn(f.vkCreateFence, "vkCreateFence") && dfn(f.vkDestroyFence, "vkDestroyFence") &&
             dfn(f.vkWaitForFences, "vkWaitForFences") && dfn(f.vkResetFences, "vkResetFences") &&
             dfn(f.vkGetFenceStatus, "vkGetFenceStatus") && dfn(f.vkDeviceWaitIdle, "vkDeviceWaitIdle");
        if (!ok) {
            what += ": missing Vulkan device functions";
            shutdown();
            return false;
        }
        sysfs_used.clear();
        bool has_pci = false;
        for (const auto & e : ext) {
            has_pci = has_pci || strcmp(e.extensionName, VK_EXT_PCI_BUS_INFO_EXTENSION_NAME) == 0;
        }
        if (has_pci && f.vkGetPhysicalDeviceProperties2) {
            VkPhysicalDevicePCIBusInfoPropertiesEXT pci = {};
            pci.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT;
            VkPhysicalDeviceProperties2 p2 = {};
            p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            p2.pNext = &pci;
            f.vkGetPhysicalDeviceProperties2(phys, &p2);
            char path[128];
            snprintf(path, sizeof(path), "/sys/bus/pci/devices/%04x:%02x:%02x.%x/mem_info_vram_used", pci.pciDomain, pci.pciBus, pci.pciDevice, pci.pciFunction);
            if (access(path, R_OK) == 0) {
                sysfs_used = path;
            }
        }
        f.vkGetDeviceQueue(dev, qfam, 0, &q_put);
        f.vkGetDeviceQueue(dev, qfam, one_queue ? 0 : 1, &q_get);
        s_put.assign((size_t) n_stg, stg{});
        s_get.assign((size_t) n_stg, stg{});
        for (auto * ring : { &s_put, &s_get }) {
            for (auto & s : *ring) {
                if (!make_stg(s)) {
                    what += ": staging buffers failed";
                    shutdown();
                    return false;
                }
            }
        }
        what += std::string(", queue family ") + std::to_string(qfam) + (one_queue ? " (1 queue)" : " (2 queues)") +
                (has_budget ? ", memory budget known" : "");
        return true;
    }

    bool make_buffer(size_t bytes, uint32_t mt, VkBufferUsageFlags usage, VkBuffer & buf, VkDeviceMemory & mem) {
        VkBufferCreateInfo bci = {};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = bytes;
        bci.usage = usage;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (f.vkCreateBuffer(dev, &bci, nullptr, &buf) != VK_SUCCESS) {
            buf = VK_NULL_HANDLE;
            return false;
        }
        VkMemoryRequirements req;
        f.vkGetBufferMemoryRequirements(dev, buf, &req);
        if (!(req.memoryTypeBits & (1u << mt))) {
            f.vkDestroyBuffer(dev, buf, nullptr);
            buf = VK_NULL_HANDLE;
            return false;
        }
        VkMemoryAllocateInfo mai = {};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = mt;
        if (f.vkAllocateMemory(dev, &mai, nullptr, &mem) != VK_SUCCESS) {
            f.vkDestroyBuffer(dev, buf, nullptr);
            buf = VK_NULL_HANDLE;
            mem = VK_NULL_HANDLE;
            return false;
        }
        if (f.vkBindBufferMemory(dev, buf, mem, 0) != VK_SUCCESS) {
            f.vkFreeMemory(dev, mem, nullptr);
            f.vkDestroyBuffer(dev, buf, nullptr);
            buf = VK_NULL_HANDLE;
            mem = VK_NULL_HANDLE;
            return false;
        }
        return true;
    }

    bool make_stg(stg & s) {
        if (!make_buffer(stg_bytes, mt_stg, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, s.buf, s.mem)) {
            return false;
        }
        void * p = nullptr;
        if (f.vkMapMemory(dev, s.mem, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS) {
            return false;
        }
        s.map = (char *) p;
        VkCommandPoolCreateInfo pci = {};
        pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
        pci.queueFamilyIndex = qfam;
        if (f.vkCreateCommandPool(dev, &pci, nullptr, &s.pool) != VK_SUCCESS) {
            return false;
        }
        VkCommandBufferAllocateInfo cai = {};
        cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cai.commandPool = s.pool;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        if (f.vkAllocateCommandBuffers(dev, &cai, &s.cb) != VK_SUCCESS) {
            return false;
        }
        VkFenceCreateInfo fci = {};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        return f.vkCreateFence(dev, &fci, nullptr, &s.fence) == VK_SUCCESS;
    }

    size_t used_bytes() override {
        if (!sysfs_used.empty()) {
            if (FILE * fp = fopen(sysfs_used.c_str(), "r")) {
                unsigned long long v = 0;
                const int ok = fscanf(fp, "%llu", &v);
                fclose(fp);
                if (ok == 1) {
                    return (size_t) v;
                }
            }
        }
        if (!has_budget) {
            return 0;
        }
        VkPhysicalDeviceMemoryBudgetPropertiesEXT bud = {};
        bud.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
        VkPhysicalDeviceMemoryProperties2 mp2 = {};
        mp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
        mp2.pNext = &bud;
        f.vkGetPhysicalDeviceMemoryProperties2(phys, &mp2);
        const size_t sz = (size_t) mp2.memoryProperties.memoryHeaps[heap_dev].size, b = (size_t) bud.heapBudget[heap_dev];
        return sz > b ? sz - b : 0; // the driver's budget leaves out what other programs hold (approximate)
    }

    size_t free_bytes() override {
        if (!has_budget) {
            return SIZE_MAX;
        }
        VkPhysicalDeviceMemoryBudgetPropertiesEXT bud = {};
        bud.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
        VkPhysicalDeviceMemoryProperties2 mp2 = {};
        mp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
        mp2.pNext = &bud;
        f.vkGetPhysicalDeviceMemoryProperties2(phys, &mp2);
        const size_t b = (size_t) bud.heapBudget[heap_dev], u = (size_t) bud.heapUsage[heap_dev];
        return b > u + margin ? b - u - margin : 0;
    }

    bool alloc_chunk(size_t bytes) override {
        chunk c;
        c.bytes = bytes;
        if (!make_buffer(bytes, mt_dev, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, c.buf, c.mem)) {
            return false;
        }
        chunks.push_back(c);
        return true;
    }

    // one copy in s.cb: a barrier first (orders it after the earlier copies of this queue: no write-after-write or
    // write-after-read between demotions reusing a slot), then the copy, then (promotion) make it visible to the host
    bool record_submit(stg & s, VkQueue q, std::mutex & mq, VkBuffer src, size_t soff, VkBuffer dst, size_t doff, size_t n, bool to_host) {
        f.vkResetCommandPool(dev, s.pool, 0);
        VkCommandBufferBeginInfo bi = {};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (f.vkBeginCommandBuffer(s.cb, &bi) != VK_SUCCESS) {
            return false;
        }
        VkMemoryBarrier mb = {};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_HOST_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        f.vkCmdPipelineBarrier(s.cb, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                               1, &mb, 0, nullptr, 0, nullptr);
        VkBufferCopy bc = { soff, doff, n };
        f.vkCmdCopyBuffer(s.cb, src, dst, 1, &bc);
        if (to_host) {
            VkMemoryBarrier hb = {};
            hb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            hb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            hb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            f.vkCmdPipelineBarrier(s.cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hb, 0, nullptr, 0, nullptr);
        }
        if (f.vkEndCommandBuffer(s.cb) != VK_SUCCESS) {
            return false;
        }
        f.vkResetFences(dev, 1, &s.fence);
        VkSubmitInfo si = {};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &s.cb;
        std::lock_guard<std::mutex> lq(one_queue ? mtx_q_put : mq);
        return f.vkQueueSubmit(q, 1, &si, s.fence) == VK_SUCCESS;
    }

    bool put_async(uint32_t c, size_t off, const void * src, size_t n, vt_ticket & t) override {
        if (n > stg_bytes || c >= chunks.size()) {
            return false;
        }
        int idx = -1;
        {
            std::lock_guard<std::mutex> lk(mtx_stg);
            for (size_t i = 0; i < s_put.size() && idx < 0; ++i) {
                stg & s = s_put[i];
                if (s.owned || s.waiters > 0) {
                    continue;
                }
                if (s.pending) {
                    if (f.vkGetFenceStatus(dev, s.fence) != VK_SUCCESS) {
                        continue;
                    }
                    s.pending = false;
                }
                s.owned = true;
                idx = (int) i;
            }
        }
        if (idx < 0) {
            return false; // the card is behind: this expert is not kept
        }
        stg & s = s_put[(size_t) idx];
        memcpy(s.map, src, n);
        const bool ok = record_submit(s, q_put, mtx_q_put, s.buf, 0, chunks[c].buf, off, n, false);
        std::lock_guard<std::mutex> lk(mtx_stg);
        s.owned = false;
        if (!ok) {
            return false;
        }
        s.pending = true;
        s.seq = ++seq;
        t.idx = idx;
        t.seq = s.seq;
        return true;
    }

    void wait(const vt_ticket & t) override {
        if (t.idx < 0) {
            return;
        }
        VkFence fence = VK_NULL_HANDLE;
        {
            std::lock_guard<std::mutex> lk(mtx_stg);
            stg & s = s_put[(size_t) t.idx];
            if (s.seq != t.seq || !s.pending) {
                return; // reused since (its fence was seen signalled first) or already seen done
            }
            s.waiters++;
            fence = s.fence;
        }
        f.vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
        std::lock_guard<std::mutex> lk(mtx_stg);
        stg & s = s_put[(size_t) t.idx];
        s.waiters--;
        if (s.seq == t.seq) {
            s.pending = false;
        }
    }

    bool get_sync(uint32_t c, size_t off, void * dst, size_t n) override {
        if (n > stg_bytes || c >= chunks.size()) {
            return false;
        }
        size_t idx = 0;
        {
            std::unique_lock<std::mutex> lk(mtx_stg);
            for (;;) {
                bool found = false;
                for (size_t i = 0; i < s_get.size() && !found; ++i) {
                    if (!s_get[i].owned) {
                        s_get[i].owned = true;
                        idx = i;
                        found = true;
                    }
                }
                if (found) {
                    break;
                }
                cv_get.wait(lk);
            }
        }
        stg & s = s_get[idx];
        bool ok = record_submit(s, q_get, mtx_q_get, chunks[c].buf, off, s.buf, 0, n, true);
        if (ok) {
            ok = f.vkWaitForFences(dev, 1, &s.fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS;
        }
        if (ok) {
            memcpy(dst, s.map, n);
        }
        {
            std::lock_guard<std::mutex> lk(mtx_stg);
            s.owned = false;
        }
        cv_get.notify_one();
        return ok;
    }

    void shutdown() override {
        if (dev != VK_NULL_HANDLE) {
            f.vkDeviceWaitIdle(dev);
            for (auto * ring : { &s_put, &s_get }) {
                for (auto & s : *ring) {
                    if (s.fence) { f.vkDestroyFence(dev, s.fence, nullptr); }
                    if (s.pool) { f.vkDestroyCommandPool(dev, s.pool, nullptr); }
                    if (s.buf) { f.vkDestroyBuffer(dev, s.buf, nullptr); }
                    if (s.mem) { f.vkFreeMemory(dev, s.mem, nullptr); }
                }
                ring->clear();
            }
            for (auto & c : chunks) {
                f.vkDestroyBuffer(dev, c.buf, nullptr);
                f.vkFreeMemory(dev, c.mem, nullptr);
            }
            chunks.clear();
            f.vkDestroyDevice(dev, nullptr);
            dev = VK_NULL_HANDLE;
        }
        if (inst != VK_NULL_HANDLE) {
            f.vkDestroyInstance(inst, nullptr);
            inst = VK_NULL_HANDLE;
        }
        phys = VK_NULL_HANDLE;
        q_put = q_get = VK_NULL_HANDLE;
        mt_dev = mt_stg = UINT32_MAX;
        has_budget = false;
    }
};

#endif // LLAMA_VTIER_VULKAN

} // namespace

// ---------------------------------------------------------------------------------------------------------------------
// the store: slots of fixed size per class, LRU, exclusive with the RAM tier

struct llama_moe_vtier::impl {
    struct slot {
        uint64_t  key    = UINT64_MAX;
        uint32_t  chunk  = 0;
        size_t    off    = 0;
        size_t    n      = 0;     // bytes held
        int       pins   = 0;     // promotions copying from it; a demotion filling it
        bool      live   = false; // in the map
        bool      zombie = false; // erased while pinned: freed when the last pin goes
        vt_ticket ticket;
        int32_t   prev = -1, next = -1; // LRU (head = most recent)
    };
    struct klass {
        size_t slot_bytes = 0;
        size_t weight     = 0;
        std::vector<slot>    slots;
        std::vector<int32_t> free;
        int32_t head = -1, tail = -1;
    };

    std::unique_ptr<vt_backend> be;
    std::string            device;
    std::string            what;
    size_t                 budget = 0;
    size_t                 chunk_bytes = 512 * vt_mib;
    std::vector<klass>     classes;
    std::unordered_map<uint64_t, std::pair<uint32_t, int32_t>> map; // key -> (class, slot)
    mutable std::mutex     mtx;
    std::condition_variable cv_idle;
    int                    busy = 0; // puts and gets between their two locked parts
    int                    gets = 0; // promotions running
    bool                   yield = false;
    double                 rate_bps = 0, tokens = 0;
    std::chrono::steady_clock::time_point t_last = std::chrono::steady_clock::now();
    bool                   on = false;
    llama_moe_vtier_stats  st;

    // signals
    int         pipe_fd[2] = { -1, -1 };
    std::thread watcher;

    void lru_unlink(klass & k, int32_t s) {
        slot & sl = k.slots[(size_t) s];
        if (sl.prev >= 0) { k.slots[(size_t) sl.prev].next = sl.next; } else if (k.head == s) { k.head = sl.next; }
        if (sl.next >= 0) { k.slots[(size_t) sl.next].prev = sl.prev; } else if (k.tail == s) { k.tail = sl.prev; }
        sl.prev = sl.next = -1;
    }
    void lru_front(klass & k, int32_t s) {
        slot & sl = k.slots[(size_t) s];
        sl.prev = -1;
        sl.next = k.head;
        if (k.head >= 0) { k.slots[(size_t) k.head].prev = s; }
        k.head = s;
        if (k.tail < 0) { k.tail = s; }
    }
    // an entry leaves the map; its slot is free now or when its last pin goes
    void drop_locked(uint32_t c, int32_t s) {
        klass & k = classes[c];
        slot & sl = k.slots[(size_t) s];
        map.erase(sl.key);
        lru_unlink(k, s);
        sl.live = false;
        st.resident -= sl.n;
        st.entries--;
        if (sl.pins > 0) {
            sl.zombie = true;
        } else {
            sl.key = UINT64_MAX;
            k.free.push_back(s);
        }
    }

    // carve the budget into chunks and slots, class by class in proportion to the weights
    void layout_locked() {
        size_t wsum = 0;
        for (auto & k : classes) {
            wsum += k.weight;
        }
        size_t cap = budget;
        const size_t fb = be->free_bytes();
        if (fb != SIZE_MAX && fb < cap) {
            fprintf(stderr, "llama_moe_vtier: [VTIER] the card has %.0f MiB free beyond the margin: store %.0f -> %.0f MiB\n",
                    fb / (double) vt_mib, cap / (double) vt_mib, fb / (double) vt_mib);
            cap = fb;
        }
        uint32_t chunk_id = 0;
        size_t total = 0;
        bool full = false;
        for (auto & k : classes) {
            k.slots.clear();
            k.free.clear();
            k.head = k.tail = -1;
            const size_t want = wsum > 0 ? (size_t) ((double) cap * (double) k.weight / (double) wsum) : 0;
            const size_t per_chunk = std::max<size_t>(1, chunk_bytes / k.slot_bytes);
            size_t got = 0;
            while (!full && got + k.slot_bytes <= want) {
                const size_t ns = std::min(per_chunk, (want - got) / k.slot_bytes);
                if (!be->alloc_chunk(ns * k.slot_bytes)) {
                    full = true; // the card said no: keep what we have
                    break;
                }
                for (size_t i = 0; i < ns; ++i) {
                    slot sl;
                    sl.chunk = chunk_id;
                    sl.off = i * k.slot_bytes;
                    k.slots.push_back(sl);
                }
                chunk_id++;
                got += ns * k.slot_bytes;
            }
            for (int32_t i = (int32_t) k.slots.size() - 1; i >= 0; --i) {
                k.free.push_back(i);
            }
            total += got;
        }
        st.capacity = total;
        st.resident = 0;
        st.entries = 0;
        map.clear();
    }

    bool open_locked() {
        if (!be->init(what)) {
            return false;
        }
        // LLAMA_MOE_VTIER_MAX_USED_MIB: the card must be (nearly) empty, or the store is not taken at all
        if (const long mx = vt_env_long("LLAMA_MOE_VTIER_MAX_USED_MIB", 0, 0, 1 << 24); mx > 0 && be->used_bytes() > (size_t) mx * vt_mib) {
            what += ": the card has " + std::to_string(be->used_bytes() / vt_mib) + " MiB in use (LLAMA_MOE_VTIER_MAX_USED_MIB " + std::to_string(mx) + ")";
            be->shutdown();
            return false;
        }
        layout_locked();
        if (st.capacity == 0) {
            be->shutdown();
            what += ": no memory for the store";
            return false;
        }
        on = true;
        st.active = true;
        return true;
    }

    void close_locked(std::unique_lock<std::mutex> & lk) {
        on = false;
        st.active = false;
        cv_idle.wait(lk, [&] { return busy == 0; });
        map.clear();
        for (auto & k : classes) {
            k.slots.clear();
            k.free.clear();
            k.head = k.tail = -1;
        }
        st.capacity = st.resident = st.entries = 0;
        be->shutdown();
    }
};

llama_moe_vtier::llama_moe_vtier(std::unique_ptr<impl> p) : pimpl(std::move(p)) {}

#ifdef LLAMA_VTIER_LINUX
static std::atomic<int> g_vtier_pipe{ -1 };
static void vtier_on_signal(int sig) {
    const int fd = g_vtier_pipe.load();
    if (fd >= 0) {
        const char c = sig == SIGUSR2 ? 'r' : 'a';
        ssize_t r = write(fd, &c, 1);
        (void) r;
    }
}
#endif

llama_moe_vtier::~llama_moe_vtier() {
#ifdef LLAMA_VTIER_LINUX
    if (pimpl->watcher.joinable()) {
        g_vtier_pipe.store(-1);
        signal(SIGUSR1, SIG_DFL);
        signal(SIGUSR2, SIG_DFL);
        const char c = 'q';
        ssize_t r = write(pimpl->pipe_fd[1], &c, 1);
        (void) r;
        pimpl->watcher.join();
        close(pimpl->pipe_fd[0]);
        close(pimpl->pipe_fd[1]);
    }
#endif
    std::unique_lock<std::mutex> lk(pimpl->mtx);
    if (pimpl->on) {
        pimpl->close_locked(lk);
    }
}

std::unique_ptr<llama_moe_vtier> llama_moe_vtier::create(const char * device, size_t budget_bytes,
        const std::vector<size_t> & class_slot_bytes, const std::vector<size_t> & class_weight, bool signals) {
    if (device == nullptr || *device == '\0' || class_slot_bytes.empty() || class_slot_bytes.size() != class_weight.size()) {
        return nullptr;
    }
    auto p = std::make_unique<impl>();
    p->device = device;
    p->budget = budget_bytes;
    size_t max_slot = 0;
    for (size_t c = 0; c < class_slot_bytes.size(); ++c) {
        impl::klass k;
        k.slot_bytes = std::max<size_t>(class_slot_bytes[c], 1);
        k.weight = class_weight[c];
        p->classes.push_back(std::move(k));
        max_slot = std::max(max_slot, class_slot_bytes[c]);
    }
    p->yield = vt_env_long("LLAMA_MOE_VTIER_YIELD", 0, 0, 1) != 0;
    p->rate_bps = (double) vt_env_long("LLAMA_MOE_VTIER_DEMOTE_MBPS", 0, 0, 1 << 20) * 1e6;
    p->chunk_bytes = std::max<size_t>(max_slot, (size_t) vt_env_long("LLAMA_MOE_VTIER_CHUNK_MIB", 512, 1, 4000) * vt_mib);
    if (strcmp(device, "host") == 0) {
        p->be = std::make_unique<vt_host_backend>();
    } else {
#ifdef LLAMA_VTIER_VULKAN
        const size_t stg = (max_slot + 4095) & ~(size_t) 4095;
        p->be = std::make_unique<vt_vk_backend>(device, stg, (int) vt_env_long("LLAMA_MOE_VTIER_STAGING", 8, 1, 64),
                                                (size_t) vt_env_long("LLAMA_MOE_VTIER_MARGIN_MIB", 512, 0, 1 << 20) * vt_mib);
#else
        fprintf(stderr, "llama_moe_vtier: [VTIER] off: this build has no Vulkan headers (device \"%s\" asked)\n", device);
        return nullptr;
#endif
    }
    const auto t0 = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lk(p->mtx);
        if (!p->open_locked()) {
            fprintf(stderr, "llama_moe_vtier: [VTIER] off: %s\n", p->what.c_str());
            return nullptr;
        }
    }
    fprintf(stderr, "llama_moe_vtier: [VTIER] store on %s: %.0f MiB in %zu size classes (asked %.0f MiB), %.2f s\n",
            p->what.c_str(), p->st.capacity / (double) vt_mib, p->classes.size(), budget_bytes / (double) vt_mib,
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    std::unique_ptr<llama_moe_vtier> v(new llama_moe_vtier(std::move(p)));
#ifdef LLAMA_VTIER_LINUX
    if (signals && g_vtier_pipe.load() < 0 && pipe(v->pimpl->pipe_fd) == 0) {
        fcntl(v->pimpl->pipe_fd[1], F_SETFL, O_NONBLOCK);
        llama_moe_vtier * self = v.get();
        v->pimpl->watcher = std::thread([self] {
            for (;;) {
                char c = 0;
                const ssize_t r = read(self->pimpl->pipe_fd[0], &c, 1);
                if (r < 0 && errno == EINTR) {
                    continue;
                }
                if (r <= 0 || c == 'q') {
                    return;
                }
                if (c == 'r') {
                    self->release();
                } else if (c == 'a') {
                    self->reacquire();
                }
            }
        });
        g_vtier_pipe.store(v->pimpl->pipe_fd[1]);
        struct sigaction sa = {};
        sa.sa_handler = vtier_on_signal;
        sigemptyset(&sa.sa_mask);
        sa.sa_flags = SA_RESTART;
        sigaction(SIGUSR1, &sa, nullptr);
        sigaction(SIGUSR2, &sa, nullptr);
        fprintf(stderr, "llama_moe_vtier: [VTIER] SIGUSR2 drops the store and frees the card, SIGUSR1 takes it again\n");
    }
#else
    (void) signals;
#endif
    return v;
}

std::unique_ptr<llama_moe_vtier> llama_moe_vtier::from_env(const std::vector<size_t> & class_slot_bytes,
                                                           const std::vector<size_t> & class_weight) {
    const char * dev = getenv("LLAMA_MOE_VTIER");
    if (dev == nullptr || *dev == '\0' || strcmp(dev, "off") == 0) {
        return nullptr;
    }
    const size_t mib = (size_t) vt_env_long("LLAMA_MOE_VTIER_MIB", 7168, 1, 1 << 24);
    return create(dev, mib * vt_mib, class_slot_bytes, class_weight, vt_env_long("LLAMA_MOE_VTIER_SIGNALS", 1, 0, 1) != 0);
}

bool llama_moe_vtier::put(uint32_t cls, uint64_t key, const void * src, size_t n) {
    auto & P = *pimpl;
    int32_t s = -1;
    impl::slot * sl = nullptr;
    {
        std::lock_guard<std::mutex> lk(P.mtx);
        if (!P.on || cls >= P.classes.size() || n > P.classes[cls].slot_bytes || P.classes[cls].slots.empty()) {
            P.st.put_skipped++;
            return false;
        }
        impl::klass & k = P.classes[cls];
        if (P.yield && P.gets > 0) {
            P.st.put_yield++; // promotions first: this expert is not kept
            return false;
        }
        if (P.rate_bps > 0) {
            const auto now = std::chrono::steady_clock::now();
            P.tokens = std::min(std::max(P.rate_bps * 0.1, 8.0 * (double) vt_mib), P.tokens + P.rate_bps * std::chrono::duration<double>(now - P.t_last).count());
            P.t_last = now;
            if (P.tokens < (double) n && !P.map.count(key)) {
                P.st.put_rate++;
                return false;
            }
        }
        if (auto it = P.map.find(key); it != P.map.end()) {
            P.lru_unlink(P.classes[it->second.first], it->second.second);
            P.lru_front(P.classes[it->second.first], it->second.second);
            P.st.put_dup++;
            return true;
        }
        if (k.free.empty()) {
            // the least recently used entry that nobody copies from
            for (int32_t v = k.tail; v >= 0; v = k.slots[(size_t) v].prev) {
                if (k.slots[(size_t) v].pins == 0) {
                    P.drop_locked(cls, v);
                    P.st.evicted++;
                    break;
                }
            }
        }
        if (k.free.empty()) {
            P.st.put_skipped++;
            return false;
        }
        s = k.free.back();
        k.free.pop_back();
        sl = &k.slots[(size_t) s];
        sl->pins = 1; // filling: not in the map yet, not a victim
        sl->zombie = false;
        P.busy++;
    }
    vt_ticket t;
    const bool ok = P.be->put_async(sl->chunk, sl->off, src, n, t);
    std::lock_guard<std::mutex> lk(P.mtx);
    P.busy--;
    impl::klass & k = P.classes[cls];
    sl = &k.slots[(size_t) s];
    sl->pins = 0;
    if (!ok || !P.on || P.map.count(key)) {
        if (P.on) {
            k.free.push_back(s);
        }
        P.st.put_skipped += ok ? 0 : 1;
        P.cv_idle.notify_all();
        return ok && P.on;
    }
    sl->key = key;
    sl->n = n;
    sl->live = true;
    sl->ticket = t;
    P.map[key] = { cls, s };
    P.lru_front(k, s);
    P.st.puts++;
    P.st.put_bytes += n;
    if (P.rate_bps > 0) {
        P.tokens -= (double) n;
    }
    P.st.resident += n;
    P.st.entries++;
    P.cv_idle.notify_all();
    return true;
}

bool llama_moe_vtier::get(uint64_t key, size_t off, size_t n, void * dst, bool take) {
    auto & P = *pimpl;
    uint32_t c = 0;
    int32_t s = -1;
    uint32_t chunk = 0;
    size_t soff = 0;
    vt_ticket t;
    {
        std::lock_guard<std::mutex> lk(P.mtx);
        if (!P.on) {
            return false;
        }
        P.st.lookups++;
        auto it = P.map.find(key);
        if (it == P.map.end()) {
            return false;
        }
        c = it->second.first;
        s = it->second.second;
        impl::slot & sl = P.classes[c].slots[(size_t) s];
        if (off + n > sl.n) {
            return false;
        }
        sl.pins++;
        chunk = sl.chunk;
        soff = sl.off + off;
        t = sl.ticket;
        P.busy++;
        P.gets++;
    }
    const auto t0 = std::chrono::steady_clock::now();
    P.be->wait(t);
    const bool ok = P.be->get_sync(chunk, soff, dst, n);
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::lock_guard<std::mutex> lk(P.mtx);
    P.busy--;
    P.gets--;
    impl::klass & k = P.classes[c];
    impl::slot & sl = k.slots[(size_t) s];
    sl.pins--;
    if (sl.zombie && sl.pins == 0) {
        sl.zombie = false;
        sl.key = UINT64_MAX;
        k.free.push_back(s);
    } else if (sl.live && sl.key == key) {
        if (ok && take) {
            P.drop_locked(c, s);
            P.st.taken++;
        } else {
            P.lru_unlink(k, s);
            P.lru_front(k, s);
        }
    }
    P.st.promote_s += dt;
    if (ok) {
        P.st.hits++;
        P.st.hit_bytes += n;
    } else {
        P.st.errors++;
    }
    P.cv_idle.notify_all();
    return ok;
}

bool llama_moe_vtier::contains(uint64_t key) const {
    std::lock_guard<std::mutex> lk(pimpl->mtx);
    return pimpl->on && pimpl->map.count(key) > 0;
}

bool llama_moe_vtier::victim(uint32_t cls, uint64_t & key) const {
    const auto & P = *pimpl;
    std::lock_guard<std::mutex> lk(P.mtx);
    if (!P.on || cls >= P.classes.size()) {
        return false;
    }
    const impl::klass & k = P.classes[cls];
    if (!k.free.empty()) {
        return false;
    }
    for (int32_t v = k.tail; v >= 0; v = k.slots[(size_t) v].prev) {
        if (k.slots[(size_t) v].pins == 0) {
            key = k.slots[(size_t) v].key;
            return true;
        }
    }
    return false;
}

void llama_moe_vtier::erase(uint64_t key) {
    auto & P = *pimpl;
    std::lock_guard<std::mutex> lk(P.mtx);
    auto it = P.map.find(key);
    if (it == P.map.end()) {
        return;
    }
    P.drop_locked(it->second.first, it->second.second);
    P.st.erased++;
}

void llama_moe_vtier::note_filtered() {
    std::lock_guard<std::mutex> lk(pimpl->mtx);
    pimpl->st.put_filtered++;
}

void llama_moe_vtier::clear() {
    auto & P = *pimpl;
    std::lock_guard<std::mutex> lk(P.mtx);
    std::vector<std::pair<uint32_t, int32_t>> all;
    for (const auto & kv : P.map) {
        all.push_back(kv.second);
    }
    for (const auto & [c, s] : all) {
        P.drop_locked(c, s);
    }
}

void llama_moe_vtier::release() {
    auto & P = *pimpl;
    const auto t0 = std::chrono::steady_clock::now();
    std::unique_lock<std::mutex> lk(P.mtx);
    if (!P.on) {
        return;
    }
    const size_t had = P.st.capacity, held = P.st.resident;
    P.close_locked(lk);
    P.st.releases++;
    fprintf(stderr, "llama_moe_vtier: [VTIER] released on demand: %.0f MiB given back (%.0f MiB of experts dropped) in %.3f s\n",
            had / (double) vt_mib, held / (double) vt_mib,
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}

bool llama_moe_vtier::reacquire() {
    auto & P = *pimpl;
    std::lock_guard<std::mutex> lk(P.mtx);
    if (P.on) {
        return true;
    }
    if (!P.open_locked()) {
        fprintf(stderr, "llama_moe_vtier: [VTIER] not taken again: %s\n", P.what.c_str());
        return false;
    }
    fprintf(stderr, "llama_moe_vtier: [VTIER] taken again on %s: %.0f MiB\n", P.what.c_str(), P.st.capacity / (double) vt_mib);
    return true;
}

bool llama_moe_vtier::active() const {
    std::lock_guard<std::mutex> lk(pimpl->mtx);
    return pimpl->on;
}

llama_moe_vtier_stats llama_moe_vtier::stats() const {
    std::lock_guard<std::mutex> lk(pimpl->mtx);
    return pimpl->st;
}

void llama_moe_vtier::print_stats(const char * tag) const {
    const llama_moe_vtier_stats s = stats();
    const double gib = 1024.0 * 1024.0 * 1024.0;
    fprintf(stderr,
            "llama_moe_vtier: [VTIER] %s: %s, %.2f / %.2f GiB in %zu experts | demoted %llu (%.2f GiB, %llu already held, "
            "%llu skipped, %llu filtered, %llu yielded, %llu over the rate, %llu pushed out) | lookups %llu, hits %llu (%.2f GiB, %llu back to RAM) in %.2f s = %.2f GiB/s | "
            "erased %llu errors %llu releases %llu\n",
            tag, s.active ? "on" : "released", s.resident / gib, s.capacity / gib, s.entries,
            (unsigned long long) s.puts, s.put_bytes / gib, (unsigned long long) s.put_dup, (unsigned long long) s.put_skipped,
            (unsigned long long) s.put_filtered, (unsigned long long) s.put_yield, (unsigned long long) s.put_rate,
            (unsigned long long) s.evicted, (unsigned long long) s.lookups, (unsigned long long) s.hits, s.hit_bytes / gib,
            (unsigned long long) s.taken, s.promote_s, s.promote_s > 0 ? s.hit_bytes / gib / s.promote_s : 0.0,
            (unsigned long long) s.erased, (unsigned long long) s.errors, (unsigned long long) s.releases);
}
