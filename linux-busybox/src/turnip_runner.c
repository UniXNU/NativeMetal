// SPDX-License-Identifier: BSD-2-Clause-Patent
/*
 * Isolated upstream Vulkan/Turnip comparison & Milestone 0A/0B runner
 * (/opt/turnip/bin/turnip-runner).
 *
 * Linked strictly against /opt/turnip/lib/{ld-musl-aarch64.so.1,libvulkan.so.1}
 * and launched ONLY as a separate child process via /opt/turnip/run-turnip.sh.
 *
 * Commands:
 *   --self-check                 Offline Vulkan loader & embedded SPIR-V sanity check
 *   --probe                      Live Turnip A740 physical device + float controls + feedback loop caps
 *   --bench-0a [--out PATH]      Milestone 0A: 3-way GMEM vs m2v feedback-loop vs diagnostic TU_DEBUG
 *   --bench-0a-case <case>       Single isolated 0A case worker (invoked by --bench-0a)
 *   --bench-0b [--out PATH]      Milestone 0B: FP32 vs m2v-promoted FP16 vs native v4f16 vs ILP8 FP16
 *   --bench-ab <draws|fill> W H COUNT [--linear] [--iters N] [--gap-us N]
 *                                The nm-harness --rpc-bench scenes through Turnip (NativeMetal A/B)
 */

#define _POSIX_C_SOURCE 200809L

#include <dirent.h>
#include <errno.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#include "turnip_shaders.h"

#define BENCH_WARMUP_ITERS 2
#define BENCH_TIMED_ITERS  9

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static uint64_t fnv1a_64(const uint8_t *data, size_t len) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)data[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

static bool read_small_file(const char *path, char *buf, size_t bufsz) {
    FILE *f = fopen(path, "r");
    if (!f) return false;
    size_t n = fread(buf, 1, bufsz - 1, f);
    fclose(f);
    buf[n] = '\0';
    while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r' || buf[n - 1] == ' ')) {
        buf[--n] = '\0';
    }
    return true;
}

static void write_devfreq_thermal_json(FILE *out) {
    char df_dir[256] = "";
    DIR *d = opendir("/sys/class/devfreq");
    if (d) {
        struct dirent *ent;
        while ((ent = readdir(d)) != NULL) {
            if (strstr(ent->d_name, "3d00000") || strstr(ent->d_name, "gpu")) {
                snprintf(df_dir, sizeof(df_dir), "/sys/class/devfreq/%s", ent->d_name);
                break;
            }
        }
        closedir(d);
    }

    char gov[64] = "", cur[64] = "", mn[64] = "", mx[64] = "", avail[512] = "";
    if (df_dir[0]) {
        char p[320];
        snprintf(p, sizeof(p), "%s/governor", df_dir); read_small_file(p, gov, sizeof(gov));
        snprintf(p, sizeof(p), "%s/cur_freq", df_dir); read_small_file(p, cur, sizeof(cur));
        snprintf(p, sizeof(p), "%s/min_freq", df_dir); read_small_file(p, mn, sizeof(mn));
        snprintf(p, sizeof(p), "%s/max_freq", df_dir); read_small_file(p, mx, sizeof(mx));
        snprintf(p, sizeof(p), "%s/available_frequencies", df_dir); read_small_file(p, avail, sizeof(avail));
    }

    fprintf(out,
            "{\"devfreq_path\":\"%s\",\"governor\":\"%s\",\"cur_freq_hz\":\"%s\","
            "\"min_freq_hz\":\"%s\",\"max_freq_hz\":\"%s\",\"available_frequencies_hz\":\"%s\","
            "\"gpu_thermal_mc\":",
            df_dir, gov, cur, mn, mx, avail);

    long gpu_temp = -1;
    DIR *td = opendir("/sys/class/thermal");
    if (td) {
        struct dirent *ent;
        while ((ent = readdir(td)) != NULL) {
            if (strncmp(ent->d_name, "thermal_zone", 12) != 0) continue;
            char tp[320], tt[64] = "", tv[64] = "";
            snprintf(tp, sizeof(tp), "/sys/class/thermal/%s/type", ent->d_name);
            if (!read_small_file(tp, tt, sizeof(tt))) continue;
            if (strstr(tt, "gpuss") || strstr(tt, "gpu")) {
                snprintf(tp, sizeof(tp), "/sys/class/thermal/%s/temp", ent->d_name);
                if (read_small_file(tp, tv, sizeof(tv))) {
                    gpu_temp = strtol(tv, NULL, 10);
                    break;
                }
            }
        }
        closedir(td);
    }
    if (gpu_temp >= 0) fprintf(out, "%ld}", gpu_temp);
    else fprintf(out, "null}");
}

typedef struct VkCtx {
    VkInstance inst;
    VkPhysicalDevice phys;
    VkDevice dev;
    VkQueue queue;
    uint32_t queue_family;
    VkCommandPool cmd_pool;
    VkQueryPool query_pool;
    float timestamp_period_ns;
    VkPhysicalDeviceMemoryProperties mem_props;
    bool has_feedback_loop;
    bool has_float16;
    bool has_storage_16bit;
    char device_name[256];
    char driver_info[256];
} VkCtx;

static uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties *mp,
                              uint32_t type_bits,
                              VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
        if ((type_bits & (1u << i)) && (mp->memoryTypes[i].propertyFlags & req) == req) {
            return i;
        }
    }
    return UINT32_MAX;
}

static bool vk_init(VkCtx *c, bool want_feedback_loop, bool want_float16) {
    memset(c, 0, sizeof(*c));
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "sheng-turnip-runner",
        .applicationVersion = VK_MAKE_VERSION(1, 0, 0),
        .pEngineName = "NativeMetal-Comparison",
        .engineVersion = VK_MAKE_VERSION(1, 0, 0),
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    if (vkCreateInstance(&ici, NULL, &c->inst) != VK_SUCCESS) return false;

    uint32_t count = 0;
    if (vkEnumeratePhysicalDevices(c->inst, &count, NULL) != VK_SUCCESS || count == 0) {
        vkDestroyInstance(c->inst, NULL);
        return false;
    }
    VkPhysicalDevice *devs = calloc(count, sizeof(VkPhysicalDevice));
    vkEnumeratePhysicalDevices(c->inst, &count, devs);
    c->phys = devs[0];
    free(devs);

    VkPhysicalDeviceDriverProperties drv = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES };
    VkPhysicalDeviceProperties2 p2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &drv };
    vkGetPhysicalDeviceProperties2(c->phys, &p2);
    c->timestamp_period_ns = p2.properties.limits.timestampPeriod;
    snprintf(c->device_name, sizeof(c->device_name), "%s", p2.properties.deviceName);
    snprintf(c->driver_info, sizeof(c->driver_info), "%s", drv.driverInfo);
    vkGetPhysicalDeviceMemoryProperties(c->phys, &c->mem_props);

    uint32_t ext_cnt = 0;
    vkEnumerateDeviceExtensionProperties(c->phys, NULL, &ext_cnt, NULL);
    VkExtensionProperties *exts = calloc(ext_cnt ? ext_cnt : 1, sizeof(VkExtensionProperties));
    if (ext_cnt) vkEnumerateDeviceExtensionProperties(c->phys, NULL, &ext_cnt, exts);
    for (uint32_t i = 0; i < ext_cnt; i++) {
        if (strcmp(exts[i].extensionName, VK_EXT_ATTACHMENT_FEEDBACK_LOOP_LAYOUT_EXTENSION_NAME) == 0) {
            c->has_feedback_loop = true;
        }
    }
    free(exts);

    VkPhysicalDeviceVulkan12Features f12_q = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
    VkPhysicalDeviceVulkan11Features f11_q = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &f12_q };
    VkPhysicalDeviceFeatures2 f2_q = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f11_q };
    vkGetPhysicalDeviceFeatures2(c->phys, &f2_q);
    c->has_float16 = f12_q.shaderFloat16 == VK_TRUE;
    c->has_storage_16bit = f11_q.storageBuffer16BitAccess == VK_TRUE;

    uint32_t qf_cnt = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(c->phys, &qf_cnt, NULL);
    VkQueueFamilyProperties *qfs = calloc(qf_cnt ? qf_cnt : 1, sizeof(VkQueueFamilyProperties));
    vkGetPhysicalDeviceQueueFamilyProperties(c->phys, &qf_cnt, qfs);
    c->queue_family = UINT32_MAX;
    for (uint32_t i = 0; i < qf_cnt; i++) {
        if ((qfs[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
            (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
            c->queue_family = i;
            break;
        }
    }
    free(qfs);
    if (c->queue_family == UINT32_MAX) {
        vkDestroyInstance(c->inst, NULL);
        return false;
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = c->queue_family,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };

    const char *enabled_exts[2];
    uint32_t enabled_ext_cnt = 0;
    VkPhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT fb_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ATTACHMENT_FEEDBACK_LOOP_LAYOUT_FEATURES_EXT,
        .attachmentFeedbackLoopLayout = VK_TRUE,
    };
    VkPhysicalDeviceVulkan12Features f12_en = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .shaderFloat16 = (want_float16 && c->has_float16) ? VK_TRUE : VK_FALSE,
    };
    VkPhysicalDeviceVulkan11Features f11_en = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
        .pNext = &f12_en,
        .storageBuffer16BitAccess = (want_float16 && c->has_storage_16bit) ? VK_TRUE : VK_FALSE,
    };
    void *pnext = &f11_en;
    if (want_feedback_loop) {
        if (!c->has_feedback_loop) {
            vkDestroyInstance(c->inst, NULL);
            return false;
        }
        enabled_exts[enabled_ext_cnt++] = VK_EXT_ATTACHMENT_FEEDBACK_LOOP_LAYOUT_EXTENSION_NAME;
        fb_feat.pNext = pnext;
        pnext = &fb_feat;
    }

    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = pnext,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = enabled_ext_cnt,
        .ppEnabledExtensionNames = enabled_exts,
    };
    if (vkCreateDevice(c->phys, &dci, NULL, &c->dev) != VK_SUCCESS) {
        vkDestroyInstance(c->inst, NULL);
        return false;
    }
    vkGetDeviceQueue(c->dev, c->queue_family, 0, &c->queue);

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = c->queue_family,
    };
    if (vkCreateCommandPool(c->dev, &cpci, NULL, &c->cmd_pool) != VK_SUCCESS) return false;

    VkQueryPoolCreateInfo qpci = {
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType = VK_QUERY_TYPE_TIMESTAMP,
        .queryCount = 2,
    };
    if (vkCreateQueryPool(c->dev, &qpci, NULL, &c->query_pool) != VK_SUCCESS) return false;
    return true;
}

static void vk_destroy(VkCtx *c) {
    if (!c->dev) return;
    vkDeviceWaitIdle(c->dev);
    if (c->query_pool) vkDestroyQueryPool(c->dev, c->query_pool, NULL);
    if (c->cmd_pool) vkDestroyCommandPool(c->dev, c->cmd_pool, NULL);
    vkDestroyDevice(c->dev, NULL);
    vkDestroyInstance(c->inst, NULL);
    memset(c, 0, sizeof(*c));
}

static VkShaderModule make_shader(VkDevice dev, const uint32_t *code, size_t bytes) {
    VkShaderModuleCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = bytes,
        .pCode = code,
    };
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(dev, &ci, NULL, &mod) != VK_SUCCESS) return VK_NULL_HANDLE;
    return mod;
}

static int cmd_self_check(void) {
    uint32_t ver = 0;
    VkResult res = vkEnumerateInstanceVersion(&ver);
    if (res != VK_SUCCESS) {
        fprintf(stderr, "{\"ok\":false,\"error\":\"vkEnumerateInstanceVersion failed\",\"rc\":%d}\n", res);
        return 1;
    }
    const uint32_t *spvs[6] = {
        spv_m0a_fill_vert, spv_m0a_fill_frag,
        spv_m0b_fp32_fma, spv_m0b_fp16_m2v_promoted,
        spv_m0b_fp16_native, spv_m0b_fp16_native_ilp8,
    };
    for (int i = 0; i < 6; i++) {
        if (spvs[i][0] != 0x07230203u) {
            fprintf(stderr, "{\"ok\":false,\"error\":\"corrupt embedded spirv %d\"}\n", i);
            return 1;
        }
    }
    printf("{\"ok\":true,\"binary\":\"turnip-runner\",\"loader_vulkan\":\"%u.%u.%u\",\"embedded_spirv_modules\":6}\n",
           VK_VERSION_MAJOR(ver), VK_VERSION_MINOR(ver), VK_VERSION_PATCH(ver));
    return (ver >= VK_MAKE_VERSION(1, 3, 0)) ? 0 : 1;
}

static int cmd_probe(void) {
    uint32_t loader_ver = 0;
    vkEnumerateInstanceVersion(&loader_ver);

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "sheng-turnip-runner",
        .applicationVersion = VK_MAKE_VERSION(1, 0, 0),
        .pEngineName = "NativeMetal-Comparison",
        .engineVersion = VK_MAKE_VERSION(1, 0, 0),
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app };
    VkInstance inst = VK_NULL_HANDLE;
    VkResult res = vkCreateInstance(&ici, NULL, &inst);
    if (res != VK_SUCCESS) {
        fprintf(stderr, "{\"ok\":false,\"error\":\"vkCreateInstance failed\",\"rc\":%d}\n", res);
        return 1;
    }

    uint32_t count = 0;
    res = vkEnumeratePhysicalDevices(inst, &count, NULL);
    if (res != VK_SUCCESS || count == 0) {
        fprintf(stderr, "{\"ok\":false,\"error\":\"no physical devices\",\"rc\":%d,\"count\":%u}\n", res, count);
        vkDestroyInstance(inst, NULL);
        return 1;
    }

    VkPhysicalDevice *devs = calloc(count, sizeof(VkPhysicalDevice));
    vkEnumeratePhysicalDevices(inst, &count, devs);

    printf("{\"ok\":true,\"loader_vulkan\":\"%u.%u.%u\",\"device_count\":%u,\"devices\":[",
           VK_VERSION_MAJOR(loader_ver), VK_VERSION_MINOR(loader_ver), VK_VERSION_PATCH(loader_ver),
           count);

    for (uint32_t i = 0; i < count; i++) {
        VkPhysicalDeviceFloatControlsProperties fc_props = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES,
        };
        VkPhysicalDeviceSubgroupProperties sub_props = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
            .pNext = &fc_props,
        };
        VkPhysicalDeviceDriverProperties drv_props = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
            .pNext = &sub_props,
        };
        VkPhysicalDeviceProperties2 props2 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            .pNext = &drv_props,
        };
        vkGetPhysicalDeviceProperties2(devs[i], &props2);

        VkPhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT fb_feat = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ATTACHMENT_FEEDBACK_LOOP_LAYOUT_FEATURES_EXT,
        };
        VkPhysicalDeviceVulkan12Features f12 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
            .pNext = &fb_feat,
        };
        VkPhysicalDeviceVulkan11Features f11 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
            .pNext = &f12,
        };
        VkPhysicalDeviceFeatures2 feats2 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
            .pNext = &f11,
        };
        vkGetPhysicalDeviceFeatures2(devs[i], &feats2);

        VkPhysicalDeviceMemoryProperties mem = {0};
        vkGetPhysicalDeviceMemoryProperties(devs[i], &mem);

        const VkPhysicalDeviceProperties *p = &props2.properties;
        if (i > 0) printf(",");
        printf("{\"device_name\":\"%s\",\"vendor_id\":\"0x%04x\",\"device_id\":\"0x%08x\","
               "\"api_version\":\"%u.%u.%u\",\"driver_name\":\"%s\",\"driver_info\":\"%s\","
               "\"timestamp_period_ns\":%.6f,\"subgroup_size\":%u,"
               "\"shader_float16\":%s,\"storage_buffer_16bit\":%s,\"shader_int8\":%s,"
               "\"feedback_loop_layout\":%s,"
               "\"f16_rounding_mode_rte\":%s,\"f16_signed_zero_inf_nan_preserve\":%s,"
               "\"f16_denorm_preserve\":%s,\"f16_denorm_ftz\":%s,"
               "\"memory_heap_count\":%u,\"memory_type_count\":%u,\"tu_debug\":\"%s\"}",
               p->deviceName, p->vendorID, p->deviceID,
               VK_VERSION_MAJOR(p->apiVersion), VK_VERSION_MINOR(p->apiVersion), VK_VERSION_PATCH(p->apiVersion),
               drv_props.driverName, drv_props.driverInfo,
               p->limits.timestampPeriod, sub_props.subgroupSize,
               f12.shaderFloat16 ? "true" : "false",
               f11.storageBuffer16BitAccess ? "true" : "false",
               f12.shaderInt8 ? "true" : "false",
               fb_feat.attachmentFeedbackLoopLayout ? "true" : "false",
               fc_props.shaderRoundingModeRTEFloat16 ? "true" : "false",
               fc_props.shaderSignedZeroInfNanPreserveFloat16 ? "true" : "false",
               fc_props.shaderDenormPreserveFloat16 ? "true" : "false",
               fc_props.shaderDenormFlushToZeroFloat16 ? "true" : "false",
               mem.memoryHeapCount, mem.memoryTypeCount,
               getenv("TU_DEBUG") ? getenv("TU_DEBUG") : "");
    }
    printf("]}\n");

    free(devs);
    vkDestroyInstance(inst, NULL);
    return 0;
}

/* ---------------- Milestone 0A: single isolated render pass benchmark ---------------- */
typedef struct M0aPassResult {
    bool ok;
    double gpu_ms_min;
    double gpu_ms_median;
    double gpix_per_sec;
    double implied_gb_per_sec;
    uint64_t pixel_fnv1a;
    uint32_t first_pixel_bgra;
} M0aPassResult;

static M0aPassResult run_m0a_pass(VkCtx *c,
                                  uint32_t width,
                                  uint32_t height,
                                  uint32_t layers,
                                  bool m2v_feedback_loop,
                                  bool linear_tiling) {
    M0aPassResult r = {0};
    VkImageUsageFlags usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (m2v_feedback_loop) {
        usage |= VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT;
    }
    VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = VK_FORMAT_B8G8R8A8_UNORM,
        .extent = { width, height, 1 },
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = linear_tiling ? VK_IMAGE_TILING_LINEAR : VK_IMAGE_TILING_OPTIMAL,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VkImage img = VK_NULL_HANDLE;
    if (vkCreateImage(c->dev, &ici, NULL, &img) != VK_SUCCESS) return r;

    VkMemoryRequirements mr = {0};
    vkGetImageMemoryRequirements(c->dev, img, &mr);
    uint32_t mt = find_mem_type(&c->mem_props, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == UINT32_MAX) mt = find_mem_type(&c->mem_props, mr.memoryTypeBits, 0);
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex = mt,
    };
    VkDeviceMemory img_mem = VK_NULL_HANDLE;
    if (vkAllocateMemory(c->dev, &mai, NULL, &img_mem) != VK_SUCCESS) return r;
    vkBindImageMemory(c->dev, img, img_mem, 0);

    VkImageViewCreateInfo ivci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = img,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = VK_FORMAT_B8G8R8A8_UNORM,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
    };
    VkImageView view = VK_NULL_HANDLE;
    vkCreateImageView(c->dev, &ivci, NULL, &view);

    VkImageLayout att_layout = m2v_feedback_loop
        ? VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT
        : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

    VkAttachmentDescription att = {
        .format = VK_FORMAT_B8G8R8A8_UNORM,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
        .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
    };
    VkAttachmentReference ref = { .attachment = 0, .layout = att_layout };
    VkSubpassDescription sub = {
        .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
        .colorAttachmentCount = 1,
        .pColorAttachments = &ref,
    };
    VkSubpassDependency dep_out = {
        .srcSubpass = 0,
        .dstSubpass = VK_SUBPASS_EXTERNAL,
        .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT,
        .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
    };
    VkRenderPassCreateInfo rpci = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments = &att,
        .subpassCount = 1,
        .pSubpasses = &sub,
        .dependencyCount = 1,
        .pDependencies = &dep_out,
    };
    VkRenderPass rp = VK_NULL_HANDLE;
    vkCreateRenderPass(c->dev, &rpci, NULL, &rp);

    VkFramebufferCreateInfo fbci = {
        .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
        .renderPass = rp,
        .attachmentCount = 1,
        .pAttachments = &view,
        .width = width,
        .height = height,
        .layers = 1,
    };
    VkFramebuffer fb = VK_NULL_HANDLE;
    vkCreateFramebuffer(c->dev, &fbci, NULL, &fb);

    VkPushConstantRange pcr = {
        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
        .offset = 0,
        .size = 8,
    };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pcr,
    };
    VkPipelineLayout pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(c->dev, &plci, NULL, &pl);

    VkShaderModule vs = make_shader(c->dev, spv_m0a_fill_vert, spv_m0a_fill_vert_size);
    VkShaderModule fs = make_shader(c->dev, spv_m0a_fill_frag, spv_m0a_fill_frag_size);
    VkPipelineShaderStageCreateInfo stages[2] = {
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs, .pName = "main" },
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs, .pName = "main" },
    };
    VkPipelineVertexInputStateCreateInfo vi = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
    VkPipelineInputAssemblyStateCreateInfo ia = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    };
    VkViewport vp = { 0.0f, 0.0f, (float)width, (float)height, 0.0f, 1.0f };
    VkRect2D sc = { {0, 0}, {width, height} };
    VkPipelineViewportStateCreateInfo vps = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1, .pViewports = &vp,
        .scissorCount = 1, .pScissors = &sc,
    };
    VkPipelineRasterizationStateCreateInfo rs = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_NONE,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .lineWidth = 1.0f,
    };
    VkPipelineMultisampleStateCreateInfo ms = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };
    VkPipelineColorBlendAttachmentState cba = {
        .blendEnable = VK_TRUE,
        .srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA,
        .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        .colorBlendOp = VK_BLEND_OP_ADD,
        .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
        .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        .alphaBlendOp = VK_BLEND_OP_ADD,
        .colorWriteMask = 0xF,
    };
    VkPipelineColorBlendStateCreateInfo cb = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments = &cba,
    };

    VkGraphicsPipelineCreateInfo gpci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .flags = m2v_feedback_loop ? VK_PIPELINE_CREATE_COLOR_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT : 0,
        .stageCount = 2,
        .pStages = stages,
        .pVertexInputState = &vi,
        .pInputAssemblyState = &ia,
        .pViewportState = &vps,
        .pRasterizationState = &rs,
        .pMultisampleState = &ms,
        .pColorBlendState = &cb,
        .layout = pl,
        .renderPass = rp,
        .subpass = 0,
    };
    VkPipeline pipe = VK_NULL_HANDLE;
    if (vkCreateGraphicsPipelines(c->dev, VK_NULL_HANDLE, 1, &gpci, NULL, &pipe) != VK_SUCCESS) {
        goto cleanup;
    }

    // Readback staging buffer
    size_t readback_bytes = (size_t)width * (size_t)height * 4;
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = readback_bytes,
        .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkBuffer rb_buf = VK_NULL_HANDLE;
    vkCreateBuffer(c->dev, &bci, NULL, &rb_buf);
    VkMemoryRequirements bmr = {0};
    vkGetBufferMemoryRequirements(c->dev, rb_buf, &bmr);
    uint32_t bmt = find_mem_type(&c->mem_props, bmr.memoryTypeBits,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VkMemoryAllocateInfo bmai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = bmr.size,
        .memoryTypeIndex = bmt,
    };
    VkDeviceMemory rb_mem = VK_NULL_HANDLE;
    vkAllocateMemory(c->dev, &bmai, NULL, &rb_mem);
    vkBindBufferMemory(c->dev, rb_buf, rb_mem, 0);

    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(c->dev, &cbai, &cmd);

    double samples[BENCH_TIMED_ITERS] = {0};
    int n_samples = 0;
    for (int it = 0; it < BENCH_WARMUP_ITERS + BENCH_TIMED_ITERS; it++) {
        bool do_readback = (it == BENCH_WARMUP_ITERS + BENCH_TIMED_ITERS - 1);
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        vkBeginCommandBuffer(cmd, &bi);
        vkCmdResetQueryPool(cmd, c->query_pool, 0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c->query_pool, 0);

        VkClearValue clear = { .color = { .float32 = { 0.05f, 0.1f, 0.15f, 1.0f } } };
        VkRenderPassBeginInfo rpbi = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .renderPass = rp,
            .framebuffer = fb,
            .renderArea = { {0, 0}, {width, height} },
            .clearValueCount = 1,
            .pClearValues = &clear,
        };
        vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        for (uint32_t l = 0; l < layers; l++) {
            uint32_t pc[2] = { l, layers };
            vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), pc);
            vkCmdDraw(cmd, 3, 1, 0, 0);
        }
        vkCmdEndRenderPass(cmd);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, c->query_pool, 1);

        if (do_readback) {
            VkBufferImageCopy region = {
                .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                .imageExtent = { width, height, 1 },
            };
            vkCmdCopyImageToBuffer(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb_buf, 1, &region);
        }
        vkEndCommandBuffer(cmd);

        VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd };
        if (vkQueueSubmit(c->queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS) break;
        if (vkQueueWaitIdle(c->queue) != VK_SUCCESS) break;

        uint64_t ts[2] = {0, 0};
        if (vkGetQueryPoolResults(c->dev, c->query_pool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS) {
            break;
        }
        if (ts[1] < ts[0]) break;
        double ms = ((double)(ts[1] - ts[0]) * (double)c->timestamp_period_ns) / 1e6;
        if (it >= BENCH_WARMUP_ITERS) {
            samples[n_samples++] = ms;
        }
    }

    if (n_samples == BENCH_TIMED_ITERS) {
        void *mapped = NULL;
        if (vkMapMemory(c->dev, rb_mem, 0, readback_bytes, 0, &mapped) == VK_SUCCESS && mapped) {
            r.pixel_fnv1a = fnv1a_64((const uint8_t *)mapped, readback_bytes);
            memcpy(&r.first_pixel_bgra, mapped, sizeof(uint32_t));
            vkUnmapMemory(c->dev, rb_mem);
        }
        qsort(samples, BENCH_TIMED_ITERS, sizeof(double), cmp_double);
        r.gpu_ms_min = samples[0];
        r.gpu_ms_median = samples[BENCH_TIMED_ITERS / 2];
        double total_pixels = (double)width * (double)height * (double)layers;
        r.gpix_per_sec = (r.gpu_ms_median > 0.0) ? ((total_pixels / 1e9) / (r.gpu_ms_median / 1000.0)) : 0.0;
        // Blended overdraw touches 4B read + 4B write per layer = 8B/pixel-layer if SYSMEM vs 4B final store if GMEM
        r.implied_gb_per_sec = r.gpix_per_sec * 8.0;
        r.ok = true;
    }

    vkFreeCommandBuffers(c->dev, c->cmd_pool, 1, &cmd);
    vkDestroyBuffer(c->dev, rb_buf, NULL);
    vkFreeMemory(c->dev, rb_mem, NULL);
cleanup:
    if (pipe) vkDestroyPipeline(c->dev, pipe, NULL);
    if (vs) vkDestroyShaderModule(c->dev, vs, NULL);
    if (fs) vkDestroyShaderModule(c->dev, fs, NULL);
    if (pl) vkDestroyPipelineLayout(c->dev, pl, NULL);
    if (fb) vkDestroyFramebuffer(c->dev, fb, NULL);
    if (rp) vkDestroyRenderPass(c->dev, rp, NULL);
    if (view) vkDestroyImageView(c->dev, view, NULL);
    if (img) vkDestroyImage(c->dev, img, NULL);
    if (img_mem) vkFreeMemory(c->dev, img_mem, NULL);
    return r;
}

static int cmd_bench_0a_case(const char *case_name) {
    bool m2v_fb = (strstr(case_name, "m2v_feedback") != NULL);
    bool linear = (strstr(case_name, "linear") != NULL);
    VkCtx c;
    if (!vk_init(&c, m2v_fb, false)) {
        fprintf(stderr, "{\"ok\":false,\"case\":\"%s\",\"error\":\"vk_init failed\"}\n", case_name);
        return 1;
    }
    M0aPassResult p_mid = run_m0a_pass(&c, 576, 640, 16, m2v_fb, linear);
    M0aPassResult p_3k  = run_m0a_pass(&c, 3048, 2032, 8, m2v_fb, linear);
    printf("{\"ok\":%s,\"case\":\"%s\",\"tu_debug\":\"%s\",\"m2v_feedback_loop\":%s,\"linear\":%s,"
           "\"pass_576x640_16x\":{\"gpu_ms_min\":%.4f,\"gpu_ms_median\":%.4f,\"gpix_s\":%.3f,\"implied_sysmem_gbs\":%.3f,\"pixel_fnv1a\":\"0x%016llx\",\"first_pixel\":\"0x%08x\"},"
           "\"pass_3048x2032_8x\":{\"gpu_ms_min\":%.4f,\"gpu_ms_median\":%.4f,\"gpix_s\":%.3f,\"implied_sysmem_gbs\":%.3f,\"pixel_fnv1a\":\"0x%016llx\",\"first_pixel\":\"0x%08x\"}}\n",
           (p_mid.ok && p_3k.ok) ? "true" : "false",
           case_name,
           getenv("TU_DEBUG") ? getenv("TU_DEBUG") : "",
           m2v_fb ? "true" : "false",
           linear ? "true" : "false",
           p_mid.gpu_ms_min, p_mid.gpu_ms_median, p_mid.gpix_per_sec, p_mid.implied_gb_per_sec,
           (unsigned long long)p_mid.pixel_fnv1a, p_mid.first_pixel_bgra,
           p_3k.gpu_ms_min, p_3k.gpu_ms_median, p_3k.gpix_per_sec, p_3k.implied_gb_per_sec,
           (unsigned long long)p_3k.pixel_fnv1a, p_3k.first_pixel_bgra);
    vk_destroy(&c);
    return (p_mid.ok && p_3k.ok) ? 0 : 1;
}

static bool run_child_0a(const char *self_exe, const char *case_name, const char *tu_debug,
                         char *out_json, size_t out_sz, char *perf_note, size_t perf_sz) {
    char cmd[1024];
    char err_tmp[128];
    snprintf(err_tmp, sizeof(err_tmp), "/tmp/m0a_%s_%d.err", case_name, (int)getpid());
    if (tu_debug && tu_debug[0]) {
        snprintf(cmd, sizeof(cmd), "TU_DEBUG='%s,perf' '%s' --bench-0a-case '%s' 2>'%s'",
                 tu_debug, self_exe, case_name, err_tmp);
    } else {
        snprintf(cmd, sizeof(cmd), "TU_DEBUG='perf' '%s' --bench-0a-case '%s' 2>'%s'",
                 self_exe, case_name, err_tmp);
    }
    FILE *p = popen(cmd, "r");
    if (!p) return false;
    size_t n = fread(out_json, 1, out_sz - 1, p);
    out_json[n] = '\0';
    while (n > 0 && (out_json[n - 1] == '\n' || out_json[n - 1] == '\r')) out_json[--n] = '\0';
    int rc = pclose(p);

    perf_note[0] = '\0';
    FILE *ef = fopen(err_tmp, "r");
    if (ef) {
        char line[256];
        size_t pos = 0;
        while (fgets(line, sizeof(line), ef) && pos + 8 < perf_sz) {
            if (strstr(line, "gmem") || strstr(line, "GMEM") || strstr(line, "sysmem") ||
                strstr(line, "SYSMEM") || strstr(line, "feedback")) {
                for (char *q = line; *q; q++) {
                    if (*q == '"' || *q == '\\' || *q == '\n' || *q == '\r') *q = ' ';
                }
                int w = snprintf(perf_note + pos, perf_sz - pos, "%s%s", pos ? " | " : "", line);
                if (w > 0) {
                    size_t avail = perf_sz - pos - 1;
                    pos += ((size_t)w < avail) ? (size_t)w : avail;
                }
            }
        }
        fclose(ef);
    }
    unlink(err_tmp);
    return (rc == 0 && out_json[0] == '{');
}

static bool extract_two_fnv1a(const char *json, char hash_mid[24], char hash_3k[24]) {
    const char *needle = "\"pixel_fnv1a\":\"";
    const char *p1 = strstr(json, needle);
    if (!p1) return false;
    p1 += strlen(needle);
    const char *e1 = strchr(p1, '"');
    if (!e1 || (size_t)(e1 - p1) >= 24) return false;
    memcpy(hash_mid, p1, (size_t)(e1 - p1));
    hash_mid[e1 - p1] = '\0';

    const char *p2 = strstr(e1, needle);
    if (!p2) return false;
    p2 += strlen(needle);
    const char *e2 = strchr(p2, '"');
    if (!e2 || (size_t)(e2 - p2) >= 24) return false;
    memcpy(hash_3k, p2, (size_t)(e2 - p2));
    hash_3k[e2 - p2] = '\0';
    return true;
}

static int cmd_bench_0a(const char *self_exe, const char *out_path) {
    struct { const char *name; const char *tu_debug; } cases[5] = {
        { "direct_clean_vulkan_auto", "" },
        { "m2v_feedback_loop_auto", "" },
        { "direct_clean_diagnostic_gmem", "gmem" },
        { "direct_clean_diagnostic_sysmem", "sysmem" },
        { "m2v_feedback_loop_diagnostic_gmem", "gmem" },
    };
    char res_json[5][1024];
    char perf_notes[5][512];
    bool ok[5];
    for (int i = 0; i < 5; i++) {
        res_json[i][0] = '\0';
        perf_notes[i][0] = '\0';
        ok[i] = run_child_0a(self_exe, cases[i].name, cases[i].tu_debug,
                             res_json[i], sizeof(res_json[i]),
                             perf_notes[i], sizeof(perf_notes[i]));
        if (!ok[i]) snprintf(res_json[i], sizeof(res_json[i]), "{\"ok\":false,\"case\":\"%s\"}", cases[i].name);
    }

    FILE *out = out_path ? fopen(out_path, "w") : stdout;
    if (!out) {
        fprintf(stderr, "Failed to open %s: %s\n", out_path, strerror(errno));
        return 1;
    }

    bool all_ok = ok[0] && ok[1] && ok[2] && ok[3] && ok[4];
    char ref_mid[24] = "", ref_3k[24] = "";
    bool exact_mid = all_ok && extract_two_fnv1a(res_json[0], ref_mid, ref_3k);
    bool exact_3k = exact_mid;
    for (int i = 1; i < 5 && (exact_mid || exact_3k); i++) {
        char cur_mid[24] = "", cur_3k[24] = "";
        if (!extract_two_fnv1a(res_json[i], cur_mid, cur_3k)) {
            exact_mid = false;
            exact_3k = false;
            break;
        }
        if (strcmp(cur_mid, ref_mid) != 0) exact_mid = false;
        if (strcmp(cur_3k, ref_3k) != 0) exact_3k = false;
    }
    bool all_exact = exact_mid && exact_3k;

    fprintf(out, "{\n");
    fprintf(out, "  \"schema\": \"sheng-m0a-gmem-report/v1\",\n");
    fprintf(out, "  \"milestone\": \"0A\",\n");
    fprintf(out, "  \"live_hw_status\": \"%s\",\n", all_ok ? "pass" : "fault");
    fprintf(out, "  \"devfreq_thermal\": ");
    write_devfreq_thermal_json(out);
    fprintf(out, ",\n");
    fprintf(out, "  \"m2v_state_diff\": {\n");
    fprintf(out, "    \"primary_blocker\": \"VK_PIPELINE_CREATE_COLOR_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT set unconditionally on all m2v render pipelines\",\n");
    fprintf(out, "    \"diagnostic_gmem_policy\": \"TU_DEBUG=gmem is diagnostic-only and must never be default\"\n");
    fprintf(out, "  },\n");
    fprintf(out, "  \"turnip_heuristic_result\": {\n");
    for (int i = 0; i < 5; i++) {
        fprintf(out, "    \"%s\": \"%s\"%s\n", cases[i].name, perf_notes[i], (i < 4) ? "," : "");
    }
    fprintf(out, "  },\n");
    fprintf(out, "  \"gmem_eligibility\": {\n");
    fprintf(out, "    \"direct_clean_vulkan_ran\": %s,\n", ok[0] ? "true" : "false");
    fprintf(out, "    \"m2v_feedback_loop_ran\": %s,\n", ok[1] ? "true" : "false");
    fprintf(out, "    \"m2v_feedback_loop_overrides_tu_debug_gmem\": %s\n",
            strstr(perf_notes[4], "Disabling gmem") ? "true" : "false");
    fprintf(out, "  },\n");
    fprintf(out, "  \"pixel_result\": {\n");
    fprintf(out, "    \"all_controls_pixel_exact\": %s,\n", all_exact ? "true" : "false");
    fprintf(out, "    \"exact_576x640_16x\": %s,\n", exact_mid ? "true" : "false");
    fprintf(out, "    \"exact_3048x2032_8x\": %s,\n", exact_3k ? "true" : "false");
    fprintf(out, "    \"ref_fnv1a_576x640_16x\": \"%s\",\n", ref_mid);
    fprintf(out, "    \"ref_fnv1a_3048x2032_8x\": \"%s\"\n", ref_3k);
    fprintf(out, "  },\n");
    fprintf(out, "  \"bandwidth_result\": {\n");
    fprintf(out, "    \"cases\": [\n");
    for (int i = 0; i < 5; i++) {
        fprintf(out, "      %s%s\n", res_json[i], (i < 4) ? "," : "");
    }
    fprintf(out, "    ]\n");
    fprintf(out, "  }\n");
    fprintf(out, "}\n");

    if (out_path) fclose(out);
    return all_ok ? 0 : 1;
}

/* ---------------- Milestone 0B: FP16 vs FP32 compute microbenchmarks ---------------- */
typedef struct M0bKernelResult {
    bool ok;
    double gpu_ms_min;
    double gpu_ms_median;
    double gflops_median;
    double gflops_peak;
    double work_gflop;
    uint64_t sink_fnv1a;
} M0bKernelResult;

static M0bKernelResult run_m0b_kernel(VkCtx *c,
                                      const uint32_t *spv,
                                      size_t spv_bytes,
                                      uint32_t iters,
                                      size_t elem_bytes) {
    M0bKernelResult r = {0};
    const uint32_t threads = 262144;
    const uint32_t wg_size = 256;
    r.work_gflop = ((double)threads * (double)iters * 8.0 * 4.0 * 2.0) / 1e9;

    size_t buf_bytes = 1024 * elem_bytes;
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = buf_bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkBuffer buf = VK_NULL_HANDLE;
    if (vkCreateBuffer(c->dev, &bci, NULL, &buf) != VK_SUCCESS) return r;
    VkMemoryRequirements mr = {0};
    vkGetBufferMemoryRequirements(c->dev, buf, &mr);
    uint32_t mt = find_mem_type(&c->mem_props, mr.memoryTypeBits,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex = mt,
    };
    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (vkAllocateMemory(c->dev, &mai, NULL, &mem) != VK_SUCCESS) {
        vkDestroyBuffer(c->dev, buf, NULL);
        return r;
    }
    vkBindBufferMemory(c->dev, buf, mem, 0);

    VkDescriptorSetLayoutBinding bind = {
        .binding = 0,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 1,
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
    };
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1,
        .pBindings = &bind,
    };
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(c->dev, &dslci, NULL, &dsl);

    VkDescriptorPoolSize dps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1 };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = 1,
        .pPoolSizes = &dps,
    };
    VkDescriptorPool dp = VK_NULL_HANDLE;
    vkCreateDescriptorPool(c->dev, &dpci, NULL, &dp);

    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = dp,
        .descriptorSetCount = 1,
        .pSetLayouts = &dsl,
    };
    VkDescriptorSet ds = VK_NULL_HANDLE;
    vkAllocateDescriptorSets(c->dev, &dsai, &ds);

    VkDescriptorBufferInfo dbi = { .buffer = buf, .offset = 0, .range = buf_bytes };
    VkWriteDescriptorSet wds = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = ds,
        .dstBinding = 0,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .pBufferInfo = &dbi,
    };
    vkUpdateDescriptorSets(c->dev, 1, &wds, 0, NULL);

    VkPushConstantRange pcr = { .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = 4 };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &dsl,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pcr,
    };
    VkPipelineLayout pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(c->dev, &plci, NULL, &pl);

    VkShaderModule cs = make_shader(c->dev, spv, spv_bytes);
    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = cs,
            .pName = "main",
        },
        .layout = pl,
    };
    VkPipeline pipe = VK_NULL_HANDLE;
    if (vkCreateComputePipelines(c->dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe) != VK_SUCCESS) {
        goto cleanup;
    }

    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(c->dev, &cbai, &cmd);

    double samples[BENCH_TIMED_ITERS] = {0};
    int n_samples = 0;
    for (int it = 0; it < BENCH_WARMUP_ITERS + BENCH_TIMED_ITERS; it++) {
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        vkBeginCommandBuffer(cmd, &bi);
        vkCmdResetQueryPool(cmd, c->query_pool, 0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c->query_pool, 0);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
        vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &iters);
        vkCmdDispatch(cmd, threads / wg_size, 1, 1);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, c->query_pool, 1);
        vkEndCommandBuffer(cmd);

        VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd };
        if (vkQueueSubmit(c->queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS) break;
        if (vkQueueWaitIdle(c->queue) != VK_SUCCESS) break;

        uint64_t ts[2] = {0, 0};
        if (vkGetQueryPoolResults(c->dev, c->query_pool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS) {
            break;
        }
        if (ts[1] < ts[0]) break;
        double ms = ((double)(ts[1] - ts[0]) * (double)c->timestamp_period_ns) / 1e6;
        if (it >= BENCH_WARMUP_ITERS) samples[n_samples++] = ms;
    }

    if (n_samples == BENCH_TIMED_ITERS) {
        void *mapped = NULL;
        if (vkMapMemory(c->dev, mem, 0, buf_bytes, 0, &mapped) == VK_SUCCESS && mapped) {
            r.sink_fnv1a = fnv1a_64((const uint8_t *)mapped, buf_bytes);
            vkUnmapMemory(c->dev, mem);
        }
        qsort(samples, BENCH_TIMED_ITERS, sizeof(double), cmp_double);
        r.gpu_ms_min = samples[0];
        r.gpu_ms_median = samples[BENCH_TIMED_ITERS / 2];
        r.gflops_median = (r.gpu_ms_median > 0.0) ? (r.work_gflop / (r.gpu_ms_median / 1000.0)) : 0.0;
        r.gflops_peak = (r.gpu_ms_min > 0.0) ? (r.work_gflop / (r.gpu_ms_min / 1000.0)) : 0.0;
        r.ok = true;
    }

    vkFreeCommandBuffers(c->dev, c->cmd_pool, 1, &cmd);
cleanup:
    if (pipe) vkDestroyPipeline(c->dev, pipe, NULL);
    if (cs) vkDestroyShaderModule(c->dev, cs, NULL);
    if (pl) vkDestroyPipelineLayout(c->dev, pl, NULL);
    if (dp) vkDestroyDescriptorPool(c->dev, dp, NULL);
    if (dsl) vkDestroyDescriptorSetLayout(c->dev, dsl, NULL);
    vkDestroyBuffer(c->dev, buf, NULL);
    vkFreeMemory(c->dev, mem, NULL);
    return r;
}

static int cmd_bench_0b(const char *out_path) {
    VkCtx c;
    if (!vk_init(&c, false, true)) {
        fprintf(stderr, "{\"ok\":false,\"error\":\"vk_init failed\"}\n");
        return 1;
    }
    if (!c.has_float16 || !c.has_storage_16bit) {
        fprintf(stderr, "{\"ok\":false,\"error\":\"shaderFloat16 or storageBuffer16BitAccess unsupported\"}\n");
        vk_destroy(&c);
        return 1;
    }

    FILE *out = out_path ? fopen(out_path, "w") : stdout;
    if (!out) {
        vk_destroy(&c);
        return 1;
    }

    fprintf(out, "{\n");
    fprintf(out, "  \"schema\": \"sheng-m0b-fp16-report/v1\",\n");
    fprintf(out, "  \"milestone\": \"0B\",\n");
    fprintf(out, "  \"device_name\": \"%s\",\n", c.device_name);
    fprintf(out, "  \"driver_info\": \"%s\",\n", c.driver_info);
    fprintf(out, "  \"devfreq_before\": ");
    write_devfreq_thermal_json(out);
    fprintf(out, ",\n");

    M0bKernelResult r_fp32 = run_m0b_kernel(&c, spv_m0b_fp32_fma, spv_m0b_fp32_fma_size, 128, 16);
    M0bKernelResult r_m2v  = run_m0b_kernel(&c, spv_m0b_fp16_m2v_promoted, spv_m0b_fp16_m2v_promoted_size, 256, 8);
    M0bKernelResult r_f16  = run_m0b_kernel(&c, spv_m0b_fp16_native, spv_m0b_fp16_native_size, 256, 8);
    M0bKernelResult r_ilp8 = run_m0b_kernel(&c, spv_m0b_fp16_native_ilp8, spv_m0b_fp16_native_ilp8_size, 256, 8);

    double ratio_native_vs_fp32 = (r_fp32.gflops_median > 0.0) ? (r_f16.gflops_median / r_fp32.gflops_median) : 0.0;
    double ratio_ilp8_vs_fp32   = (r_fp32.gflops_median > 0.0) ? (r_ilp8.gflops_median / r_fp32.gflops_median) : 0.0;
    double ratio_native_vs_m2v  = (r_m2v.gflops_median > 0.0) ? (r_f16.gflops_median / r_m2v.gflops_median) : 0.0;

    bool all_0b_ok = r_fp32.ok && r_m2v.ok && r_f16.ok && r_ilp8.ok;
    const char *attribution = "fault_incomplete_measurement";
    if (all_0b_ok) {
        if (ratio_native_vs_fp32 >= 1.50 || ratio_ilp8_vs_fp32 >= 1.50) {
            attribution = (ratio_native_vs_m2v >= 1.35)
                ? "compiler_chain_m2v_fp16_promotion_confirmed_live_2x_native_fp16"
                : "native_fp16_exceeds_fp32_check_m2v_control_ratio";
        } else if (ratio_ilp8_vs_fp32 >= 1.25 && ratio_native_vs_fp32 < 1.25) {
            attribution = "raw_dependency_latency_bound_at_ilp4_recovers_at_ilp8";
        } else {
            attribution = "no_2x_fp16_speedup_observed_check_ir3_or_hw_opp_throttling";
        }
    }

    fprintf(out, "  \"devfreq_after\": ");
    write_devfreq_thermal_json(out);
    fprintf(out, ",\n");
    fprintf(out, "  \"live_hw_status\": \"%s\",\n", all_0b_ok ? "pass" : "fault");
    fprintf(out, "  \"kernels\": {\n");
    fprintf(out, "    \"fp32_fma_native\": {\"ok\":%s,\"gpu_ms_min\":%.4f,\"gpu_ms_median\":%.4f,\"work_gflop\":%.6f,\"gflops_median\":%.2f,\"gflops_peak\":%.2f,\"sink_fnv1a\":\"0x%016llx\"},\n",
            r_fp32.ok ? "true" : "false", r_fp32.gpu_ms_min, r_fp32.gpu_ms_median, r_fp32.work_gflop, r_fp32.gflops_median, r_fp32.gflops_peak, (unsigned long long)r_fp32.sink_fnv1a);
    fprintf(out, "    \"fp16_fma_m2v_promoted\": {\"ok\":%s,\"gpu_ms_min\":%.4f,\"gpu_ms_median\":%.4f,\"work_gflop\":%.6f,\"gflops_median\":%.2f,\"gflops_peak\":%.2f,\"sink_fnv1a\":\"0x%016llx\"},\n",
            r_m2v.ok ? "true" : "false", r_m2v.gpu_ms_min, r_m2v.gpu_ms_median, r_m2v.work_gflop, r_m2v.gflops_median, r_m2v.gflops_peak, (unsigned long long)r_m2v.sink_fnv1a);
    fprintf(out, "    \"fp16_fma_native_v4f16\": {\"ok\":%s,\"gpu_ms_min\":%.4f,\"gpu_ms_median\":%.4f,\"work_gflop\":%.6f,\"gflops_median\":%.2f,\"gflops_peak\":%.2f,\"sink_fnv1a\":\"0x%016llx\"},\n",
            r_f16.ok ? "true" : "false", r_f16.gpu_ms_min, r_f16.gpu_ms_median, r_f16.work_gflop, r_f16.gflops_median, r_f16.gflops_peak, (unsigned long long)r_f16.sink_fnv1a);
    fprintf(out, "    \"fp16_fma_native_ilp8\": {\"ok\":%s,\"gpu_ms_min\":%.4f,\"gpu_ms_median\":%.4f,\"work_gflop\":%.6f,\"gflops_median\":%.2f,\"gflops_peak\":%.2f,\"sink_fnv1a\":\"0x%016llx\"}\n",
            r_ilp8.ok ? "true" : "false", r_ilp8.gpu_ms_min, r_ilp8.gpu_ms_median, r_ilp8.work_gflop, r_ilp8.gflops_median, r_ilp8.gflops_peak, (unsigned long long)r_ilp8.sink_fnv1a);
    fprintf(out, "  },\n");
    fprintf(out, "  \"ratios\": {\n");
    fprintf(out, "    \"fp16_native_over_fp32\": %.4f,\n", ratio_native_vs_fp32);
    fprintf(out, "    \"fp16_ilp8_over_fp32\": %.4f,\n", ratio_ilp8_vs_fp32);
    fprintf(out, "    \"fp16_native_over_m2v_promoted\": %.4f\n", ratio_native_vs_m2v);
    fprintf(out, "  },\n");
    fprintf(out, "  \"attribution\": \"%s\"\n", attribution);
    fprintf(out, "}\n");

    if (out_path) fclose(out);
    vk_destroy(&c);
    return all_0b_ok ? 0 : 1;
}

/* ---------------- NativeMetal vs Turnip A/B: the nm-harness --rpc-bench scenes ---------------- */
/*
 * The scenes of rust/harness-host/src/bench.rs, recorded through Vulkan: one render pass on a
 * BGRA8 W x H image cleared to (0, 0, 64/255, 1), then COUNT draws of a fullscreen triangle. Each
 * draw binds its own pipeline (red, green, yellow in turn) and sets a viewport + scissor and 16 B
 * of VS push constants. "draws" walks 64x64 cells row by row, "fill" covers the whole image.
 * Turnip picks GMEM or sysmem itself; TU_DEBUG=gmem / TU_DEBUG=sysmem forces one.
 *
 * Per timed submit: GPU time between a TOP_OF_PIPE timestamp before the pass and a BOTTOM_OF_PIPE
 * one after it (Turnip: CP_REG_TO_MEM of the always-on counter, the second one after a WFI), CPU
 * time to record the command buffer, and vkQueueSubmit + vkWaitForFences wall time.
 */
#define AB_CELL 64u
#define AB_WARMUP_ITERS 3
#define AB_MAX_ITERS 1000

static const uint8_t AB_BGRA_CLEAR[4] = { 64, 0, 0, 255 };
static const uint8_t AB_BGRA_DRAW[3][4] = { { 0, 0, 255, 255 }, { 0, 255, 0, 255 }, { 0, 255, 255, 255 } };

static double ab_now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}

static uint32_t ab_cells(bool fill, uint32_t w, uint32_t h) {
    if (fill) return 1;
    uint32_t cols = w / AB_CELL ? w / AB_CELL : 1;
    uint32_t rows = h / AB_CELL ? h / AB_CELL : 1;
    return cols * rows;
}

static VkRect2D ab_rect(bool fill, uint32_t w, uint32_t h, uint32_t i) {
    VkRect2D r = { { 0, 0 }, { w, h } };
    if (fill) return r;
    uint32_t cols = w / AB_CELL ? w / AB_CELL : 1;
    uint32_t cell = i % ab_cells(fill, w, h);
    r.offset.x = (int32_t)((cell % cols) * AB_CELL);
    r.offset.y = (int32_t)((cell / cols) * AB_CELL);
    r.extent.width = AB_CELL;
    r.extent.height = AB_CELL;
    return r;
}

/* The image the scene must leave behind, tightly packed BGRA8 rows (bench.rs expected_image). */
static uint8_t *ab_expected_image(bool fill, uint32_t w, uint32_t h, uint32_t count) {
    size_t n = (size_t)w * h;
    uint8_t *img = malloc(n * 4);
    if (!img) return NULL;
    for (size_t p = 0; p < n; p++) memcpy(img + p * 4, AB_BGRA_CLEAR, 4);
    uint32_t cells = ab_cells(fill, w, h);
    for (uint32_t i = count > cells ? count - cells : 0; i < count; i++) {
        VkRect2D r = ab_rect(fill, w, h, i);
        uint32_t x0 = (uint32_t)r.offset.x, y0 = (uint32_t)r.offset.y;
        for (uint32_t y = y0; y < y0 + r.extent.height && y < h; y++) {
            for (uint32_t x = x0; x < x0 + r.extent.width && x < w; x++) {
                memcpy(img + ((size_t)y * w + x) * 4, AB_BGRA_DRAW[i % 3], 4);
            }
        }
    }
    return img;
}

static double ab_median(double *v, int n) {
    if (n <= 0) return 0.0;
    qsort(v, (size_t)n, sizeof(double), cmp_double);
    return v[n / 2];
}

static void ab_usage(void) {
    fprintf(stderr, "Usage: turnip-runner --bench-ab <draws|fill> W H COUNT [--linear] [--iters N] [--gap-us N]\n"
                    "  --gap-us N  idle N us before each iteration (drm/msm autosuspends the GPU after 66 ms)\n");
}

static int cmd_bench_ab(int argc, char **argv) {
    if (argc < 5) {
        ab_usage();
        return 2;
    }
    bool fill = strcmp(argv[1], "fill") == 0;
    if (!fill && strcmp(argv[1], "draws") != 0) {
        ab_usage();
        return 2;
    }
    uint32_t w = (uint32_t)strtoul(argv[2], NULL, 10);
    uint32_t h = (uint32_t)strtoul(argv[3], NULL, 10);
    uint32_t count = (uint32_t)strtoul(argv[4], NULL, 10);
    bool linear = false;
    int iters = 15;
    long gap_us = 0;
    for (int a = 5; a < argc; a++) {
        if (strcmp(argv[a], "--linear") == 0) {
            linear = true;
        } else if (strcmp(argv[a], "--iters") == 0 && a + 1 < argc) {
            iters = atoi(argv[++a]);
        } else if (strcmp(argv[a], "--gap-us") == 0 && a + 1 < argc) {
            gap_us = atol(argv[++a]);
        } else {
            ab_usage();
            return 2;
        }
    }
    if (!w || !h || !count || w > 8192 || h > 8192 || iters < 1 || iters > AB_MAX_ITERS ||
        gap_us < 0 || gap_us > 10000000) {
        ab_usage();
        return 2;
    }

    VkCtx c;
    if (!vk_init(&c, false, false)) {
        printf("{\"ok\":false,\"detail\":\"vk_init failed\"}\n");
        return 1;
    }
    const char *detail = NULL;
    VkImage img = VK_NULL_HANDLE;
    VkDeviceMemory img_mem = VK_NULL_HANDLE, rb_mem = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkRenderPass rp = VK_NULL_HANDLE;
    VkFramebuffer fb = VK_NULL_HANDLE;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkShaderModule vs = VK_NULL_HANDLE, fs = VK_NULL_HANDLE;
    VkPipeline pipes[3] = { VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE };
    VkBuffer rb_buf = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    static double gpu_us[AB_MAX_ITERS], rec_us[AB_MAX_ITERS], sw_us[AB_MAX_ITERS];
    int n = 0;
    uint64_t fb_hash = 0;
    bool fb_ok = false;
    const size_t fb_bytes = (size_t)w * h * 4;
    const float imm[4] = { 3.0f, -1.0f, 0.0f, 0.0f };
    VkClearValue clear = { .color = { .float32 = { 0.0f, 0.0f, 64.0f / 255.0f, 1.0f } } };

    VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = VK_FORMAT_B8G8R8A8_UNORM,
        .extent = { w, h, 1 },
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = linear ? VK_IMAGE_TILING_LINEAR : VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    if (vkCreateImage(c.dev, &ici, NULL, &img) != VK_SUCCESS) {
        detail = "vkCreateImage";
        goto done;
    }
    VkMemoryRequirements mr = { 0 };
    vkGetImageMemoryRequirements(c.dev, img, &mr);
    uint32_t mt = find_mem_type(&c.mem_props, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == UINT32_MAX) mt = find_mem_type(&c.mem_props, mr.memoryTypeBits, 0);
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex = mt,
    };
    if (vkAllocateMemory(c.dev, &mai, NULL, &img_mem) != VK_SUCCESS ||
        vkBindImageMemory(c.dev, img, img_mem, 0) != VK_SUCCESS) {
        detail = "image memory";
        goto done;
    }
    VkImageViewCreateInfo ivci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = img,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = VK_FORMAT_B8G8R8A8_UNORM,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
    };
    if (vkCreateImageView(c.dev, &ivci, NULL, &view) != VK_SUCCESS) {
        detail = "vkCreateImageView";
        goto done;
    }

    VkAttachmentDescription att = {
        .format = VK_FORMAT_B8G8R8A8_UNORM,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
        .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
    };
    VkAttachmentReference ref = { .attachment = 0, .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
    VkSubpassDescription sub = {
        .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
        .colorAttachmentCount = 1,
        .pColorAttachments = &ref,
    };
    VkSubpassDependency dep_out = {
        .srcSubpass = 0,
        .dstSubpass = VK_SUBPASS_EXTERNAL,
        .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT,
        .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
    };
    VkRenderPassCreateInfo rpci = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments = &att,
        .subpassCount = 1,
        .pSubpasses = &sub,
        .dependencyCount = 1,
        .pDependencies = &dep_out,
    };
    if (vkCreateRenderPass(c.dev, &rpci, NULL, &rp) != VK_SUCCESS) {
        detail = "vkCreateRenderPass";
        goto done;
    }
    VkFramebufferCreateInfo fbci = {
        .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
        .renderPass = rp,
        .attachmentCount = 1,
        .pAttachments = &view,
        .width = w,
        .height = h,
        .layers = 1,
    };
    if (vkCreateFramebuffer(c.dev, &fbci, NULL, &fb) != VK_SUCCESS) {
        detail = "vkCreateFramebuffer";
        goto done;
    }

    VkPushConstantRange pcr = { .stageFlags = VK_SHADER_STAGE_VERTEX_BIT, .offset = 0, .size = sizeof(imm) };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pcr,
    };
    if (vkCreatePipelineLayout(c.dev, &plci, NULL, &pl) != VK_SUCCESS) {
        detail = "vkCreatePipelineLayout";
        goto done;
    }
    vs = make_shader(c.dev, spv_ab_tri_vert, spv_ab_tri_vert_size);
    fs = make_shader(c.dev, spv_ab_solid_frag, spv_ab_solid_frag_size);
    if (!vs || !fs) {
        detail = "vkCreateShaderModule";
        goto done;
    }
    for (int32_t k = 0; k < 3; k++) {
        VkSpecializationMapEntry me = { .constantID = 0, .offset = 0, .size = sizeof(int32_t) };
        VkSpecializationInfo spec = { .mapEntryCount = 1, .pMapEntries = &me, .dataSize = sizeof(k), .pData = &k };
        VkPipelineShaderStageCreateInfo stages[2] = {
            { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs, .pName = "main" },
            { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs, .pName = "main", .pSpecializationInfo = &spec },
        };
        VkPipelineVertexInputStateCreateInfo vi = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
        VkPipelineInputAssemblyStateCreateInfo ia = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
            .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
        };
        VkPipelineViewportStateCreateInfo vps = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
            .viewportCount = 1,
            .scissorCount = 1,
        };
        VkPipelineRasterizationStateCreateInfo rs = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
            .polygonMode = VK_POLYGON_MODE_FILL,
            .cullMode = VK_CULL_MODE_NONE,
            .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
            .lineWidth = 1.0f,
        };
        VkPipelineMultisampleStateCreateInfo ms = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
            .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
        };
        VkPipelineColorBlendAttachmentState cba = { .blendEnable = VK_FALSE, .colorWriteMask = 0xF };
        VkPipelineColorBlendStateCreateInfo cb = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
            .attachmentCount = 1,
            .pAttachments = &cba,
        };
        const VkDynamicState dyn_states[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
        VkPipelineDynamicStateCreateInfo dyn = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
            .dynamicStateCount = 2,
            .pDynamicStates = dyn_states,
        };
        VkGraphicsPipelineCreateInfo gpci = {
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
            .stageCount = 2,
            .pStages = stages,
            .pVertexInputState = &vi,
            .pInputAssemblyState = &ia,
            .pViewportState = &vps,
            .pRasterizationState = &rs,
            .pMultisampleState = &ms,
            .pColorBlendState = &cb,
            .pDynamicState = &dyn,
            .layout = pl,
            .renderPass = rp,
            .subpass = 0,
        };
        if (vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &gpci, NULL, &pipes[k]) != VK_SUCCESS) {
            detail = "vkCreateGraphicsPipelines";
            goto done;
        }
    }

    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = fb_bytes,
        .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    if (vkCreateBuffer(c.dev, &bci, NULL, &rb_buf) != VK_SUCCESS) {
        detail = "vkCreateBuffer";
        goto done;
    }
    VkMemoryRequirements bmr = { 0 };
    vkGetBufferMemoryRequirements(c.dev, rb_buf, &bmr);
    const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t bmt = find_mem_type(&c.mem_props, bmr.memoryTypeBits, host | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    if (bmt == UINT32_MAX) bmt = find_mem_type(&c.mem_props, bmr.memoryTypeBits, host);
    VkMemoryAllocateInfo bmai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = bmr.size,
        .memoryTypeIndex = bmt,
    };
    if (bmt == UINT32_MAX || vkAllocateMemory(c.dev, &bmai, NULL, &rb_mem) != VK_SUCCESS ||
        vkBindBufferMemory(c.dev, rb_buf, rb_mem, 0) != VK_SUCCESS) {
        detail = "readback memory";
        goto done;
    }

    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c.cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    if (vkAllocateCommandBuffers(c.dev, &cbai, &cmd) != VK_SUCCESS ||
        vkCreateFence(c.dev, &fci, NULL, &fence) != VK_SUCCESS) {
        detail = "command buffer / fence";
        goto done;
    }
    VkCommandBufferBeginInfo cbbi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    VkRenderPassBeginInfo rpbi = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = rp,
        .framebuffer = fb,
        .renderArea = { { 0, 0 }, { w, h } },
        .clearValueCount = 1,
        .pClearValues = &clear,
    };
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd };

    for (int it = 0; it < AB_WARMUP_ITERS + iters; it++) {
        if (gap_us) {
            struct timespec gap = { gap_us / 1000000, (gap_us % 1000000) * 1000 };
            nanosleep(&gap, NULL);
        }
        vkResetCommandBuffer(cmd, 0);
        double t0 = ab_now_us();
        vkBeginCommandBuffer(cmd, &cbbi);
        vkCmdResetQueryPool(cmd, c.query_pool, 0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c.query_pool, 0);
        vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        for (uint32_t i = 0; i < count; i++) {
            VkRect2D r = ab_rect(fill, w, h, i);
            VkViewport vp = { (float)r.offset.x, (float)r.offset.y, (float)r.extent.width,
                              (float)r.extent.height, 0.0f, 1.0f };
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipes[i % 3]);
            vkCmdSetViewport(cmd, 0, 1, &vp);
            vkCmdSetScissor(cmd, 0, 1, &r);
            vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(imm), imm);
            vkCmdDraw(cmd, 3, 1, 0, 0);
        }
        vkCmdEndRenderPass(cmd);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, c.query_pool, 1);
        if (vkEndCommandBuffer(cmd) != VK_SUCCESS) {
            detail = "vkEndCommandBuffer";
            goto done;
        }
        double t1 = ab_now_us();
        if (vkQueueSubmit(c.queue, 1, &si, fence) != VK_SUCCESS ||
            vkWaitForFences(c.dev, 1, &fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
            detail = "vkQueueSubmit / vkWaitForFences";
            goto done;
        }
        double t2 = ab_now_us();
        vkResetFences(c.dev, 1, &fence);
        uint64_t ts[2] = { 0, 0 };
        if (vkGetQueryPoolResults(c.dev, c.query_pool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS ||
            ts[1] <= ts[0]) {
            detail = "timestamps";
            goto done;
        }
        if (it >= AB_WARMUP_ITERS) {
            gpu_us[n] = (double)(ts[1] - ts[0]) * (double)c.timestamp_period_ns / 1e3;
            rec_us[n] = t1 - t0;
            sw_us[n] = t2 - t1;
            n++;
        }
    }

    /* Read the image back in a submit of its own, outside the timed ones. */
    vkResetCommandBuffer(cmd, 0);
    vkBeginCommandBuffer(cmd, &cbbi);
    VkBufferImageCopy region = {
        .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
        .imageExtent = { w, h, 1 },
    };
    vkCmdCopyImageToBuffer(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb_buf, 1, &region);
    VkMemoryBarrier to_host = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
    };
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &to_host,
                         0, NULL, 0, NULL);
    if (vkEndCommandBuffer(cmd) != VK_SUCCESS || vkQueueSubmit(c.queue, 1, &si, fence) != VK_SUCCESS ||
        vkWaitForFences(c.dev, 1, &fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        detail = "readback submit";
        goto done;
    }
    void *mapped = NULL;
    if (vkMapMemory(c.dev, rb_mem, 0, fb_bytes, 0, &mapped) != VK_SUCCESS || !mapped) {
        detail = "vkMapMemory";
        goto done;
    }
    fb_hash = fnv1a_64((const uint8_t *)mapped, fb_bytes);
    uint8_t *want = ab_expected_image(fill, w, h, count);
    fb_ok = want && memcmp(want, mapped, fb_bytes) == 0;
    free(want);
    vkUnmapMemory(c.dev, rb_mem);
    if (!fb_ok) detail = "image differs from the CPU reference";

done:;
    const char *tu_debug = getenv("TU_DEBUG");
    bool ok = !detail && n == iters && fb_ok;
    double gpu_min = n ? gpu_us[0] : 0.0, gpu_max = 0.0;
    for (int i = 0; i < n; i++) {
        if (gpu_us[i] < gpu_min) gpu_min = gpu_us[i];
        if (gpu_us[i] > gpu_max) gpu_max = gpu_us[i];
    }
    printf("{\"ok\":%s,\"kind\":\"%s\",\"width\":%u,\"height\":%u,\"count\":%u,\"tiling\":\"%s\","
           "\"tu_debug\":\"%s\",\"iters\":%d,\"gap_us\":%ld,\"gpu_us_median\":%.1f,\"gpu_us_min\":%.1f,\"gpu_us_max\":%.1f,"
           "\"record_us_median\":%.1f,\"submit_wait_us_median\":%.0f,\"fb_fnv1a\":\"0x%016llx\","
           "\"fb_matches_reference\":%s,\"timestamp_period_ns\":%.4f,\"device\":\"%s\",\"driver\":\"%s\","
           "\"detail\":\"%s\"}\n",
           ok ? "true" : "false", fill ? "fill" : "draws", w, h, count, linear ? "linear" : "optimal",
           tu_debug ? tu_debug : "", n, gap_us, ab_median(gpu_us, n), gpu_min, gpu_max, ab_median(rec_us, n),
           ab_median(sw_us, n), (unsigned long long)fb_hash, fb_ok ? "true" : "false",
           (double)c.timestamp_period_ns, c.device_name, c.driver_info, detail ? detail : "");

    if (c.dev) vkDeviceWaitIdle(c.dev);
    if (fence) vkDestroyFence(c.dev, fence, NULL);
    if (cmd) vkFreeCommandBuffers(c.dev, c.cmd_pool, 1, &cmd);
    if (rb_buf) vkDestroyBuffer(c.dev, rb_buf, NULL);
    if (rb_mem) vkFreeMemory(c.dev, rb_mem, NULL);
    for (int k = 0; k < 3; k++) {
        if (pipes[k]) vkDestroyPipeline(c.dev, pipes[k], NULL);
    }
    if (vs) vkDestroyShaderModule(c.dev, vs, NULL);
    if (fs) vkDestroyShaderModule(c.dev, fs, NULL);
    if (pl) vkDestroyPipelineLayout(c.dev, pl, NULL);
    if (fb) vkDestroyFramebuffer(c.dev, fb, NULL);
    if (rp) vkDestroyRenderPass(c.dev, rp, NULL);
    if (view) vkDestroyImageView(c.dev, view, NULL);
    if (img) vkDestroyImage(c.dev, img, NULL);
    if (img_mem) vkFreeMemory(c.dev, img_mem, NULL);
    vk_destroy(&c);
    return ok ? 0 : 1;
}

int main(int argc, char **argv) {
    if (argc >= 6 && strcmp(argv[1], "--bench-ab") == 0) {
        return cmd_bench_ab(argc - 1, argv + 1);
    }
    if (argc >= 2 && strcmp(argv[1], "--self-check") == 0) {
        return cmd_self_check();
    }
    if (argc >= 2 && strcmp(argv[1], "--probe") == 0) {
        return cmd_probe();
    }
    if (argc >= 3 && strcmp(argv[1], "--bench-0a-case") == 0) {
        return cmd_bench_0a_case(argv[2]);
    }
    if (argc >= 2 && strcmp(argv[1], "--bench-0a") == 0) {
        const char *out_path = (argc >= 4 && strcmp(argv[2], "--out") == 0) ? argv[3] : NULL;
        return cmd_bench_0a(argv[0], out_path);
    }
    if (argc >= 2 && strcmp(argv[1], "--bench-0b") == 0) {
        const char *out_path = (argc >= 4 && strcmp(argv[2], "--out") == 0) ? argv[3] : NULL;
        return cmd_bench_0b(out_path);
    }
    fprintf(stderr, "Usage: %s [--self-check | --probe | --bench-0a [--out FILE] | --bench-0b [--out FILE] |\n"
                    "        --bench-ab <draws|fill> W H COUNT [--linear] [--iters N] [--gap-us N]]\n", argv[0]);
    return 2;
}
