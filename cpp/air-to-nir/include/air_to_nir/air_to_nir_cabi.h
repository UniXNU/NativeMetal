/* SPDX-License-Identifier: BSD-2-Clause-Patent */
/* Zero-m2v Apple AIR -> Mesa NIR -> Adreno 740 IR3 Compiler C ABI.
 * Zero libLLVM, zero metal2vulkan, zero Vulkan/Turnip runtime linkage.
 * Safe for inclusion from C11, C++20, ObjC++, and Rust bindgen/FFI. */
#ifndef NATIVE_METAL_AIR_TO_NIR_CABI_H
#define NATIVE_METAL_AIR_TO_NIR_CABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NM_AIR_CHIP_ADRENO_740      UINT32_C(0x43050a01)
#define NM_AIR_CHIP_ADRENO_750      UINT32_C(0x43051401)
#define NM_AIR_CHIP_ADRENO_830      UINT32_C(0x44050001)
#define NM_AIR_CABI_VERSION         UINT32_C(6) /* v6: runtime UBO integer-divisor specialization + global_addr_buffer_mask + is_constant_buffer */
#define NM_AIR_MAX_SAMPLER_PREFETCH UINT32_C(4)
#define NM_AIR_MAX_UBO_DIV_SPECS    UINT32_C(8)
#define NM_AIR_INVALID_REGID        UINT32_C(0xFC)

/* Zero-dependency compiler-side Adreno hardware profile table (mirrors schema NmGpuProfile).
 * Keeps standalone air-to-nir C11/C++20 builds decoupled from schema include paths while
 * centralizing per-generation IR3/lowering policy across A740, A750, and A830. */
typedef struct NmAirChipProfile {
    uint32_t chip_id;
    uint32_t gpu_gen;                    /* 7 = A7XX, 8 = A8XX */
    uint32_t reg_size_vec4;              /* 96 vec4s per SP */
    uint32_t cs_shared_mem_bytes;        /* 32768 (32 KiB) */
    uint32_t fibers_per_sp;              /* A7xx: 128*2*16 = 4096, A8xx: 64*2*32 = 4096 */
    uint32_t num_sp_cores;               /* 6 on A740 / A750 / A830 */
    uint32_t wave_granularity;           /* 2 */
    uint8_t  air_ir3_supported;          /* 1 = A740/A750/A830 (Phase 1 Mesa 6faf5977) */
    uint8_t  early_preamble_default;     /* 0 = A740, 1 = A750, 1 = A830 */
    uint8_t  preamble_consts_default;    /* 0 = A740, 1 = A750, 1 = A830 */
    uint8_t  native_msaa_default;        /* 0 = A740, 1 = A750, 1 = A830 */
    uint8_t  supports_double_threadsize; /* 1 = A740/A750, 0 = A830 (dual-wave dispatch) */
    uint8_t  has_dual_wave_dispatch;     /* 0 = A740/A750, 1 = A830 */
    uint8_t  pvtmem_double_per_wave;     /* 0 = A740/A750, 1 = A830 (QCTDD10982019) */
    uint8_t  reserved;
} NmAirChipProfile;

static inline const NmAirChipProfile *nm_air_chip_profile_for_chip(uint32_t chip_id) {
    static const NmAirChipProfile kA740 = {
        NM_AIR_CHIP_ADRENO_740,
        UINT32_C(7),
        UINT32_C(96),
        UINT32_C(32768),
        UINT32_C(4096),
        UINT32_C(6),
        UINT32_C(2),
        1u, 0u, 0u, 0u, 1u, 0u, 0u, 0u,
    };
    static const NmAirChipProfile kA750 = {
        NM_AIR_CHIP_ADRENO_750,
        UINT32_C(7),
        UINT32_C(96),
        UINT32_C(32768),
        UINT32_C(4096),
        UINT32_C(6),
        UINT32_C(2),
        1u, 1u, 1u, 1u, 1u, 0u, 0u, 0u,
    };
    static const NmAirChipProfile kA830 = {
        NM_AIR_CHIP_ADRENO_830,
        UINT32_C(8),
        UINT32_C(96),
        UINT32_C(32768),
        UINT32_C(4096),
        UINT32_C(6),
        UINT32_C(2),
        1u, 1u, 1u, 1u, 0u, 1u, 1u, 0u,
    };
    switch (chip_id) {
        case NM_AIR_CHIP_ADRENO_740:
            return &kA740;
        case NM_AIR_CHIP_ADRENO_750:
            return &kA750;
        case NM_AIR_CHIP_ADRENO_830:
            return &kA830;
        default:
            return NULL;
    }
}

/* Compute exact Mesa 6faf5977 per-fiber, per-SP, and total private-memory layout for chip_id
 * (tu_shader.cc:3178-3187 / ir3_gallium.c:623-631), including QCTDD10982019 per-wave doubling
 * on Adreno 830 (a8xx_gen1). Returns 1 on success, 0 on unknown chip or hardware bitfield overflow. */
static inline int nm_air_compute_pvtmem_layout(uint32_t chip_id,
                                               uint32_t raw_pvtmem_bytes,
                                               uint32_t pvtmem_per_wave,
                                               uint32_t *out_per_fiber_bytes,
                                               uint32_t *out_per_sp_bytes,
                                               uint64_t *out_total_bytes) {
    const NmAirChipProfile *prof = nm_air_chip_profile_for_chip(chip_id);
    if (!prof) return 0;
    if (raw_pvtmem_bytes == 0u) {
        if (out_per_fiber_bytes) *out_per_fiber_bytes = 0u;
        if (out_per_sp_bytes) *out_per_sp_bytes = 0u;
        if (out_total_bytes) *out_total_bytes = 0u;
        return 1;
    }
    if (raw_pvtmem_bytes > (UINT32_C(0xFF) << 9u)) return 0;
    const uint32_t aligned = (raw_pvtmem_bytes + UINT32_C(511)) & ~UINT32_C(511);
    uint32_t per_fiber = UINT32_C(512);
    while (per_fiber < aligned && per_fiber < (UINT32_C(0xFF) << 9u)) {
        per_fiber <<= 1u;
    }
    if (per_fiber < aligned || (per_fiber & UINT32_C(511)) != 0u || (per_fiber >> 9u) > UINT32_C(0xFF)) {
        return 0;
    }
    uint64_t per_sp64 = (((uint64_t)per_fiber * (uint64_t)prof->fibers_per_sp) + UINT64_C(4095)) &
                        ~UINT64_C(4095);
    if (pvtmem_per_wave && prof->pvtmem_double_per_wave) {
        per_sp64 <<= 1u;
    }
    if (per_sp64 == 0u || per_sp64 > UINT32_MAX ||
        (per_sp64 >> 12u) > UINT64_C(0x3FFFF) || (per_sp64 >> 11u) > UINT64_C(0x7FFFF)) {
        return 0;
    }
    const uint32_t per_sp = (uint32_t)per_sp64;
    const uint64_t total = (uint64_t)per_sp * (uint64_t)prof->num_sp_cores;
    if (out_per_fiber_bytes) *out_per_fiber_bytes = per_fiber;
    if (out_per_sp_bytes) *out_per_sp_bytes = per_sp;
    if (out_total_bytes) *out_total_bytes = total;
    return 1;
}

typedef struct NmAirCompiler NmAirCompiler;

typedef enum NmAirShaderStage {
    NM_AIR_STAGE_VERTEX   = 0,
    NM_AIR_STAGE_FRAGMENT = 1,
    NM_AIR_STAGE_COMPUTE  = 2,
    NM_AIR_STAGE_VISIBLE  = 4,
    NM_AIR_STAGE_EXTERN   = 5,
    NM_AIR_STAGE_UNKNOWN  = 255,
} NmAirShaderStage;

typedef enum NmAirStatus {
    NM_AIR_OK                           = 0,
    NM_AIR_ERR_INVALID_ARGUMENT         = -1,
    NM_AIR_ERR_UNSUPPORTED_CHIP         = -2,
    NM_AIR_ERR_INVALID_MTLB             = -3,
    NM_AIR_ERR_FUNCTION_NOT_FOUND       = -4,
    NM_AIR_ERR_INVALID_BITCODE          = -5,
    NM_AIR_ERR_UNSUPPORTED_STAGE        = -6,
    NM_AIR_ERR_UNSUPPORTED_OPCODE       = -7,
    NM_AIR_ERR_UNSUPPORTED_INTRINSIC    = -8,
    NM_AIR_ERR_MISSING_LINKED_FUNCTION  = -9,
    NM_AIR_ERR_MISSING_REQUIRED_FC      = -10,
    NM_AIR_ERR_NIR_LOWERING_FAILED      = -11,
    NM_AIR_ERR_NIR_VALIDATION_FAILED    = -12,
    NM_AIR_ERR_IR3_COMPILE_FAILED       = -13,
    NM_AIR_ERR_BACKEND_UNAVAILABLE      = -14,
    NM_AIR_ERR_OUT_OF_MEMORY            = -15,
} NmAirStatus;

enum NmAirCompileFlags {
    NM_AIR_FLAG_ALLOW_FP16      = 1u << 0, /* Preserve native 16-bit half ALU (mad.f16) */
    NM_AIR_FLAG_BINDLESS        = 1u << 1, /* Emit A740 bindless_resource_ir3 descriptors */
    NM_AIR_FLAG_CAPTURE_DISASM  = 1u << 2, /* Capture IR3 disassembly string */
    NM_AIR_FLAG_CAPTURE_NIR     = 1u << 3, /* Capture lowered NIR text */
    NM_AIR_FLAG_VERIFY_MTLB_SHA = 1u << 4, /* Verify MTLB per-module SHA-256 hash */
    NM_AIR_FLAG_FS_DESC_SET_1   = 1u << 5, /* Emit Fragment bindless resources in desc_set=1 (SP_BINDLESS_BASE[1]) for VS/FS isolation */
    NM_AIR_FLAG_RASTER_SAMPLES_2 = 1u << 6, /* Render pipeline rasterSampleCount == 2 (air.get_num_samples) */
    NM_AIR_FLAG_RASTER_SAMPLES_4 = 1u << 7, /* Render pipeline rasterSampleCount == 4 (air.get_num_samples) */
    NM_AIR_FLAG_SINGLE_SAMPLE    = 1u << 8, /* Lower texture2d_ms/MS fb-fetch/sample queries to 1x 2D */
    NM_AIR_FLAG_TIER2_ARGBUF     = 1u << 9, /* Lower air.indirect_buffer pointers as Tier-2 64-bit GlobalAddr / desc_set 2&3 */
    NM_AIR_FLAG_BINNING_PASS     = 1u << 10, /* Compile position-only VSC binning VS variant (ir3 v->binning) */
};

enum NmAirReflectionFlags {
    NM_AIR_REFL_USES_FP16         = 1u << 0,
    NM_AIR_REFL_USES_BINDLESS     = 1u << 1,
    NM_AIR_REFL_DOUBLE_THREADSIZE = 1u << 2,
    NM_AIR_REFL_WRITES_POSITION   = 1u << 3,
    NM_AIR_REFL_USES_DISCARD      = 1u << 4,
    NM_AIR_REFL_EARLY_PREAMBLE    = 1u << 5,
    NM_AIR_REFL_USES_SUBGROUPS    = 1u << 6,
    NM_AIR_REFL_USES_SHARED_MEM   = 1u << 7,
    NM_AIR_REFL_MERGED_REGS       = 1u << 8,  /* SP_*_CNTL_0.MERGEDREGS */
    NM_AIR_REFL_NEED_PIXLOD       = 1u << 9,  /* SP_PS_CNTL_0.PIXLODENABLE */
    NM_AIR_REFL_NEED_FULL_QUAD    = 1u << 10, /* SP_PS_CNTL_0.LODPIXMASK */
    NM_AIR_REFL_NO_EARLYZ         = 1u << 11, /* Prevents early-Z */
    NM_AIR_REFL_HAS_KILL          = 1u << 12, /* Shader executes kill/discard */
    NM_AIR_REFL_SAMPLE_SHADING    = 1u << 13, /* RB_PS_SAMPLEFREQ_CNTL */
    NM_AIR_REFL_DUAL_SRC_BLEND    = 1u << 14, /* SP_PS_OUTPUT_CNTL.DUAL_COLOR_IN_ENABLE */
    NM_AIR_REFL_WRITES_DEPTH      = 1u << 15, /* Writes FRAG_RESULT_DEPTH */
    NM_AIR_REFL_WRITES_SMASK      = 1u << 16, /* Writes FRAG_RESULT_SAMPLE_MASK */
    NM_AIR_REFL_WRITES_PSIZE      = 1u << 17, /* Writes VARYING_SLOT_PSIZ */
    NM_AIR_REFL_PVTMEM_PER_WAVE   = 1u << 18, /* SP_*_PVT_MEM_SIZE.PERWAVEMEMLAYOUT */
    NM_AIR_REFL_FRAG_FACE         = 1u << 19, /* GRAS_CL_INTERP_CNTL / RB_PS_INPUT_CNTL.FACENESS */
    NM_AIR_REFL_CS_FORCE_LINEAR    = 1u << 20, /* SP_CS_WIE_CNTL_1.WORKITEMRASTORDER_LINEAR */
    NM_AIR_REFL_CS_ROUND_ROBIN     = 1u << 21, /* SP_CS_CNTL_0.COMPUTERRMODEEN */
    NM_AIR_REFL_CS_HAS_BARRIER     = 1u << 22, /* v->has_barrier: all WG waves must be concurrent */
    NM_AIR_REFL_FS_NO_SIDE_EFFECTS = 1u << 23, /* FS has no memory/UAV writes (!writes_memory) */
    NM_AIR_REFL_FS_EMPTY           = 1u << 24, /* FS is empty (no outputs/prefetch/side/DS effects) */
    NM_AIR_REFL_CS_WRITES_3D_IMAGE = 1u << 25, /* CS writes 3D/array image (Mesa 38c71656 Z-first opt) */
    NM_AIR_REFL_USES_SIMDGROUP_MATRIX = 1u << 26, /* Uses simdgroup_matrix_8x8 / async_copy (virtual 32-lane simdgroup) */
    NM_AIR_REFL_CS_WGS_IDIV        = 1u << 27, /* Compute divides by workgroup_size */
    NM_AIR_REFL_CS_WGS_LOOP        = 1u << 28, /* Compute loop step/bound depends on workgroup_size */
    NM_AIR_REFL_PVTMEM_DOUBLE_PER_WAVE = 1u << 29, /* QCTDD10982019 (a8xx_gen1): double per-SP pvtmem in per-wave layout */
};

typedef enum NmAirBindingKind {
    NM_AIR_BIND_BUFFER_DEVICE      = 1,
    NM_AIR_BIND_BUFFER_CONSTANT    = 2,
    NM_AIR_BIND_BUFFER_THREADGROUP = 3,
    NM_AIR_BIND_TEXTURE            = 4,
    NM_AIR_BIND_SAMPLER            = 5,
    NM_AIR_BIND_INLINE_SAMPLER     = 6,
    NM_AIR_BIND_FRAMEBUFFER_FETCH  = 7,
    NM_AIR_BIND_ARGUMENT_BUFFER    = 8, /* Metal [[buffer(B)]] argument buffer (POD UBO at slot B; resource fields at 256+B*32+id) */
    NM_AIR_BIND_VISIBLE_FN_TABLE   = 9, /* Metal visible_function_table at [[buffer(N)]] */
    NM_AIR_BIND_ARGBUF_TP_PTR      = 10, /* Promoted read-only Tier-2 argbuf 64-bit buffer ptr -> TP L1 descriptor (slots 200..231); metal_index=B, type_size=field_off */
    NM_AIR_BIND_TEX_MIP_TABLE      = 11, /* Per-mip image-store descriptor table (slots 232..247); metal_index=T, buffer_size=slot_count */
} NmAirBindingKind;

typedef enum NmAirAccessFlags {
    NM_AIR_ACCESS_READ  = 1u << 0,
    NM_AIR_ACCESS_WRITE = 1u << 1,
} NmAirAccessFlags;

typedef enum NmAirFuncConstType {
    NM_AIR_FC_BOOL   = 1,
    NM_AIR_FC_INT8   = 2,
    NM_AIR_FC_UINT8  = 3,
    NM_AIR_FC_INT16  = 4,
    NM_AIR_FC_UINT16 = 5,
    NM_AIR_FC_INT32  = 6,
    NM_AIR_FC_UINT32 = 7,
    NM_AIR_FC_FLOAT  = 8,
    NM_AIR_FC_HALF   = 9,
    NM_AIR_FC_INT64  = 10,
    NM_AIR_FC_UINT64 = 11,
    NM_AIR_FC_BFLOAT = 12,
} NmAirFuncConstType;

/* Encode/decode optional vector width (2..4) in NmAirFuncConstInfo.type / NmAirFuncConstValue.type
 * while preserving exact scalar values (bits 8..15 == 0 means scalar / 1 component). */
#define NM_AIR_FC_MAKE_TYPE(base, comps) \
    (((uint32_t)(base) & 0xFFu) | (((uint32_t)(comps) > 1u) ? (((uint32_t)(comps) & 0xFFu) << 8) : 0u))
#define NM_AIR_FC_TYPE_BASE(t) \
    ((uint32_t)(t) & 0xFFu)
#define NM_AIR_FC_TYPE_COMPONENTS(t) \
    ((((uint32_t)(t) >> 8) & 0xFFu) ? (((uint32_t)(t) >> 8) & 0xFFu) : 1u)

typedef struct NmAirFuncConstValue {
    uint32_t index;
    uint32_t type;    /* NM_AIR_FC_MAKE_TYPE(NmAirFuncConstType, 1..4) */
    uint32_t size;    /* bytes (1, 2, 4, 8, or up to 32 for 64-bit vector) */
    uint8_t  data[32];
} NmAirFuncConstValue;

typedef struct NmAirLinkedFunction {
    /* Symbol referenced by caller (e.g. "custom_blend" or "custom_blend.MTL_VISIBLE_FN_REF"). */
    const char    *symbol_name;
    /* Provide EITHER metallib_bytes (+ entry_name) OR bitcode_bytes directly
     * (or both NULL when a VFT entry references a NmAirStitchGraph by symbol_name). */
    const uint8_t *metallib_bytes;
    size_t         metallib_size;
    const uint8_t *bitcode_bytes;
    size_t         bitcode_size;
    /* Optional function name inside metallib/bitcode (defaults to symbol_name if NULL/empty). */
    const char    *entry_name;
    /* Optional per-linked-function Metal function constants (zero-init safe). */
    const NmAirFuncConstValue *func_constants;
    uint32_t                   func_constant_count;
} NmAirLinkedFunction;

typedef struct NmAirVisibleFunctionTable {
    uint32_t                   location_index; /* Metal visible_function_table [[buffer(N)]] index */
    const NmAirLinkedFunction *entries;        /* Table slots 0..entry_count-1 */
    uint32_t                   entry_count;
} NmAirVisibleFunctionTable;

/* Flat POD representation of Apple Metal MTLFunctionStitchingGraph (in-process lowering). */
typedef struct NmAirStitchArg {
    uint32_t is_input; /* 1 = stitched graph input param `index`; 0 = output of nodes[index] */
    uint32_t index;
} NmAirStitchArg;

typedef struct NmAirStitchNode {
    const char           *callee_name;
    const NmAirStitchArg *args;
    uint32_t              arg_count;
} NmAirStitchNode;

typedef struct NmAirStitchGraph {
    const char                *symbol_name;
    const NmAirStitchNode     *nodes;
    uint32_t                   node_count;
    uint32_t                   output_node_index;
    const NmAirLinkedFunction *functions;
    uint32_t                   function_count;
} NmAirStitchGraph;

typedef struct NmAirCompileRequest {
    /* Provide EITHER metallib_bytes (+ function_name) OR bitcode_bytes directly
     * (or both NULL with stitched_functions for a standalone stitched entry function). */
    const uint8_t *metallib_bytes;
    size_t         metallib_size;
    const uint8_t *bitcode_bytes;
    size_t         bitcode_size;
    const char    *function_name;  /* Optional if bitcode/stitched_functions has a single entry point */
    uint32_t       flags;          /* NmAirCompileFlags */
    uint32_t       local_size_override[3]; /* Optional CS workgroup size if non-zero */

    const NmAirFuncConstValue *func_constants;
    uint32_t                   func_constant_count;

    const char *const *missing_linked_functions;
    uint32_t           missing_linked_function_count;

    /* Optional MTLLinkedFunctions direct visible function bindings (zero-init safe). */
    const NmAirLinkedFunction       *linked_functions;
    uint32_t                         linked_function_count;

    /* Optional MTLVisibleFunctionTable bindings (zero-init safe). */
    const NmAirVisibleFunctionTable *visible_function_tables;
    uint32_t                         visible_function_table_count;

    /* Optional MTLFunctionStitchingGraph stitched functions (zero-init safe).
     * Supports linked stitched callees (direct or VFT) and standalone stitched entry functions. */
    const NmAirStitchGraph          *stitched_functions;
    uint32_t                         stitched_function_count;

    /* Bitmask of compute [[buffer(0..30)]] slots lowered as 64-bit GlobalAddr via VA table (zero-init safe). */
    uint32_t                         global_addr_buffer_mask;

    /* Optional runtime UBO scalar specialization for integer divisor elimination (zero-init safe). */
    uint32_t                         ubo_spec_count;
    uint32_t                         ubo_spec_slots[NM_AIR_MAX_UBO_DIV_SPECS];
    uint32_t                         ubo_spec_offsets[NM_AIR_MAX_UBO_DIV_SPECS];
    uint32_t                         ubo_spec_values[NM_AIR_MAX_UBO_DIV_SPECS];
} NmAirCompileRequest;

/* Deterministic A740 bindless descriptor slot map (desc_set = 0 / 1):
 *   0..31         : direct [[buffer(0..31)]] (device / constant / argument-buffer POD UBO)
 *   32..159       : direct [[texture(0..127)]]
 *   160..175      : direct [[sampler(0..15)]]
 *   176..191      : inline constexpr samplers (!air.sampler_states)
 *   192..199      : framebuffer fetch [[color(0..7)]]
 *   256 + B*32+F  : argument buffer [[buffer(B)]] resource field [[id(F)]]
 *
 * Non-bindless direct hardware ST6_UBO slot map (desc_set = NM_AIR_DIRECT_UBO_DESC_SET):
 *   0..13         : hardware CP_LOAD_STATE6_*(ST6_UBO) dst_off (leaves 14..15 for ir3 consts_ubo) */
#define NM_AIR_DIRECT_UBO_DESC_SET 0xFFu
#define NM_AIR_MAX_DIRECT_UBOS     14u

typedef struct NmAirBinding {
    uint32_t kind;          /* NmAirBindingKind */
    uint32_t metal_index;   /* Metal [[buffer(N)]] / [[texture(N)]] / [[sampler(N)]] */
    uint32_t desc_set;      /* A740 bindless descriptor set (0) */
    uint32_t desc_slot;     /* A740 descriptor slot in set */
    uint32_t access;        /* NmAirAccessFlags */
    uint32_t address_space; /* LLVM addrspace (1=device, 2=constant, 3=threadgroup) */
    uint32_t tex_dim;       /* 1=1D, 2=2D, 3=3D, 4=Cube, 5=Buffer, 6=2DMS */
    uint32_t tex_array;     /* 1 if array texture */
    uint32_t type_size;     /* Element/struct byte size from AIR metadata */
    uint32_t buffer_size;   /* Known buffer byte size (0 if unbounded) */
    char     name[64];
} NmAirBinding;

/* NmAirIoSlot.interp_mode values for Vertex Shader non-sysval inputs (stage == NM_AIR_STAGE_VERTEX):
 *   0 / 1                         : legacy/unspecified (preserve vertex format default)
 *   NM_AIR_VS_INPUT_TYPE_FLOAT (2): floating-point VS attribute (float/half -> VFD USCALED/SSCALED)
 *   NM_AIR_VS_INPUT_TYPE_INT   (3): pure integer VS attribute (int/uint/short/ushort/char/uchar/bool)
 */
#define NM_AIR_VS_INPUT_TYPE_FLOAT UINT32_C(2)
#define NM_AIR_VS_INPUT_TYPE_INT   UINT32_C(3)

typedef struct NmAirIoSlot {
    uint32_t location;           /* Metal attribute/varying/color index */
    uint32_t slot;               /* Mesa gl_vert_attrib / gl_varying_slot / gl_frag_result */
    uint32_t regid;              /* IR3 hardware register ID */
    uint32_t inloc;              /* IR3 VPC input location (FS) */
    uint32_t compmask;           /* Component bitmask (non-zero on all active inputs & outputs) */
    uint32_t half;               /* 1 if 16-bit half register */
    uint32_t sysval;             /* 1 if system value */
    uint32_t interp_mode;        /* FS: 0=smooth, 1=flat, 2=noperspective; VS input: NM_AIR_VS_INPUT_TYPE_* */
    uint32_t bary;               /* FS input: 1 if fetched varying via bary.f */
    uint32_t flat;               /* FS input: 1 if flat varying */
    uint32_t aliased_components; /* FS output: aliased component mask */
    char     name[64];
} NmAirIoSlot;

typedef struct NmAirSamplerPrefetch {
    uint8_t  src;              /* VPC inloc for prefetch coordinates */
    uint8_t  bindless;         /* 1 if bindless descriptor indexing */
    uint8_t  samp_id;          /* Bindful sampler ID or bindless base */
    uint8_t  tex_id;           /* Bindful texture ID or bindless base */
    uint16_t samp_bindless_id; /* SP_PS_INITIAL_TEX_INDEX_CMD.SAMP_ID */
    uint16_t tex_bindless_id;  /* SP_PS_INITIAL_TEX_INDEX_CMD.TEX_ID */
    uint8_t  dst;              /* Destination hardware regid */
    uint8_t  wrmask;           /* Component write mask */
    uint8_t  half_precision;   /* 1 if half-precision destination */
    uint8_t  tex_opc;          /* 0 = TEX_PREFETCH_SAM (OPC_SAM) */
} NmAirSamplerPrefetch;

typedef struct NmAirInlineSamplerInfo {
    uint32_t desc_slot;           /* 176..191 in desc_set 0 */
    uint32_t desc_set;            /* 0 */
    uint32_t address_s;           /* 0=clamp_to_border/zero, 1=clamp_to_edge, 2=repeat, 3=mirrored_repeat */
    uint32_t address_t;
    uint32_t address_r;
    uint32_t mag_filter;          /* 0=nearest, 1=linear */
    uint32_t min_filter;          /* 0=nearest, 1=linear */
    uint32_t mip_filter;          /* 0=none, 1=nearest, 2=linear */
    uint32_t unnormalized_coords; /* 0=normalized, 1=pixel */
    uint32_t compare_func;        /* 8=none, 0=never, 1=less, 2=leq, 3=gt, 4=geq, 5=eq, 6=neq, 7=always */
    uint32_t max_anisotropy;      /* 1..16 */
    uint32_t border_color;        /* 0=transparent_black, 1=opaque_black, 2=opaque_white */
    float    lod_min;
    float    lod_max;
    uint64_t raw_state[2];        /* Raw Apple AIR [2 x i64] sampler_state words */
    char     global_name[64];
} NmAirInlineSamplerInfo;

typedef struct NmAirVsFsLinkage {
    uint32_t stride_in_vpc;      /* VPC_VS_CNTL / PC_VS_CNTL STRIDE_IN_VPC */
    uint32_t num_nonpos_var;     /* VPC_PS_CNTL.NUMNONPOSVAR */
    uint32_t pos_loc;            /* VPC_VS_CNTL.POSITIONLOC (0xFF if none) */
    uint32_t psize_loc;          /* VPC_VS_CNTL.PSIZELOC (0xFF if none) */
    uint32_t layer_loc;          /* VPC_VS_SIV_CNTL.LAYERLOC (0xFF if none) */
    uint32_t viewport_loc;       /* VPC_VS_SIV_CNTL.VIEWLOC (0xFF if none) */
    uint32_t primid_loc;         /* VPC_PS_CNTL.PRIMIDLOC (0xFF if none) */
    uint32_t viewid_loc;         /* VPC_PS_CNTL.VIEWIDLOC (0xFF if none) */
    uint32_t vs_out_count;       /* SP_VS_OUTPUT_CNTL.OUT (1..32) */
    uint32_t sp_out_reg_count;   /* Number of valid entries in vs_out_reg[] (ceil(vs_out_count/2)) */
    uint32_t sp_vpc_dst_count;   /* Number of valid entries in vs_vpc_dst[] (ceil(vs_out_count/4)) */
    uint32_t vs_out_reg[16];     /* Packed A6XX_SP_VS_OUTPUT_REG(0..15) dwords */
    uint32_t vs_vpc_dst[8];      /* Packed A6XX_SP_VS_VPC_DEST_REG(0..7) dwords */
    uint32_t vpc_interp_mode[8]; /* Packed VPC_VARYING_INTERP_MODE(0..7) dwords */
    uint32_t vpc_ps_repl_mode[8];/* Packed VPC_VARYING_PS_REPL_MODE(0..7) dwords */
    uint32_t varmask[4];         /* Active VPC component bitset (invert for LM_TRANSFER_CNTL_DISABLE) */
    uint32_t clip_mask;          /* VPC_VS_CLIP_CULL_CNTL.CLIP_MASK / PC_VS_CNTL.CLIP_MASK (bits 0..7) */
    uint32_t clip_dist_03_loc;   /* VPC_VS_CLIP_CULL_CNTL.CLIP_DIST_03_LOC (0xFF if unused) */
    uint32_t clip_dist_47_loc;   /* VPC_VS_CLIP_CULL_CNTL.CLIP_DIST_47_LOC (0xFF if unused) */
} NmAirVsFsLinkage;

typedef struct NmAirFuncConstInfo {
    uint32_t index;
    uint32_t type;          /* NmAirFuncConstType */
    uint32_t required;      /* 1 if required */
    uint32_t specialized;   /* 1 if value was supplied */
    char     name[64];
} NmAirFuncConstInfo;

typedef struct NmAirUboRange {
    uint32_t binding;
    uint32_t desc_set;
    uint32_t bindless;
    uint32_t start_bytes;
    uint32_t end_bytes;
    uint32_t dst_offset_bytes;
} NmAirUboRange;

typedef struct NmAirReflection {
    uint32_t chip_id;
    uint32_t stage;              /* NmAirShaderStage */
    uint32_t sizedwords;
    uint32_t binary_bytes;
    uint32_t constlen_vec4s;
    uint32_t instrlen_blocks;
    int32_t  max_full_reg;       /* Signed: -1 if no full regs */
    int32_t  max_half_reg;       /* Signed: -1 if mergedregs or no half regs */
    uint32_t full_reg_footprint; /* SP_*_CNTL_0.FULLREGFOOTPRINT = max_full_reg + 1 */
    uint32_t half_reg_footprint; /* SP_*_CNTL_0.HALFREGFOOTPRINT = max_half_reg + 1 */
    uint32_t branchstack;        /* ir3_shader_branchstack_hw(v): 2-aligned, clamped to max_branchstack */
    uint32_t shared_size_bytes;
    uint32_t pvtmem_size_bytes;
    uint32_t subgroup_size;
    uint32_t max_waves;          /* v->info.max_waves (per-SP concurrent wave limit, 0 if unknown) */
    uint32_t local_size[3];
    uint32_t flags;              /* NmAirReflectionFlags */
    uint8_t  binary_sha256[32];

    /* Hardware input/resource summary counts (matches ir3_shader_variant). */
    uint32_t total_in;           /* FS: scalar varying components (VPC_PS_CNTL.NUMNONPOSVAR) */
    uint32_t sysval_in;          /* Scalar sysval components */
    uint32_t varying_in;         /* FS: total varying inputs */
    uint32_t attr_in;            /* VS: generic attribute count (VFD_CNTL_0.FETCH_CNT/DECODE_CNT) */
    uint32_t num_uavs;           /* Total hardware UAVs (SSBOs + images) */
    uint32_t num_samp;           /* Bindful sampler count */
    uint32_t fb_fetch_mask;      /* Bitmask of [[color(0..7)]] framebuffer fetch inputs */

    /* Embedded constant-data UBO appended to IR3 binary (ST6_UBO[consts_ubo_idx]). */
    int32_t  consts_ubo_idx;     /* -1 if unused */
    uint32_t constant_data_offset; /* Byte offset from binary_iova (v->info.constant_data_offset) */
    uint32_t constant_data_size;   /* Byte size of appended constant data (v->constant_data_size) */

    /* Hardware CS system-value register / const offsets (0xFC = unused). */
    uint32_t cs_local_id_regid;        /* SP_CS_WIE_CNTL_0.LOCALIDREGID */
    uint32_t cs_wgid_constid;          /* SP_CS_WIE_CNTL_0.WGIDCONSTID (r48.x = 0xC0 on A740) */
    uint32_t cs_wgsize_constid;        /* Driver-param const offset or 0xFC */
    uint32_t cs_num_workgroups_constid;/* Driver-param const offset or 0xFC */

    /* Hardware VS system-value & fixed-function output regids (0xFC = unused). */
    uint32_t vs_vertex_id_regid;       /* VFD_CNTL_1.REGID4VTX */
    uint32_t vs_instance_id_regid;     /* VFD_CNTL_1.REGID4INST */
    uint32_t vs_pos_regid;             /* VARYING_SLOT_POS output regid */
    uint32_t vs_psize_regid;           /* VARYING_SLOT_PSIZ output regid */
    uint32_t vs_layer_regid;           /* VARYING_SLOT_LAYER output regid */
    uint32_t vs_viewport_regid;        /* VARYING_SLOT_VIEWPORT output regid */

    /* Hardware FS system-value, barycentric, VPC & MRT output regids (0xFC = unused). */
    uint32_t fs_sysval_regs_count;     /* SP_PS_CNTL_1.SYSVAL_REGS_COUNT */
    uint32_t fs_fragcoord_compmask;    /* GRAS_CL_INTERP_CNTL / RB_INTERP_CNTL COORD_MASK */
    uint32_t fs_face_regid;            /* SP_REG_PROG_ID_0.FACEREGID */
    uint32_t fs_sample_id_regid;       /* SP_REG_PROG_ID_0.SAMPLEID */
    uint32_t fs_sample_mask_in_regid;  /* SP_REG_PROG_ID_0.SAMPLEMASK */
    uint32_t fs_coord_xy_regid;        /* SP_REG_PROG_ID_2.XYCOORDREGID */
    uint32_t fs_coord_zw_regid;        /* SP_REG_PROG_ID_2.ZWCOORDREGID */
    uint32_t fs_ij_regid[7];           /* Indexed by ir3_bary: 0=persp_pix,1=persp_samp,2=persp_cent,3=center_rhw,4=lin_pix,5=lin_cent,6=lin_samp */
    uint32_t fs_depth_regid;           /* SP_PS_OUTPUT_CNTL.DEPTH_REGID */
    uint32_t fs_smask_out_regid;       /* SP_PS_OUTPUT_CNTL.SAMPMASK_REGID */
    uint32_t fs_stencilref_regid;      /* SP_PS_OUTPUT_CNTL.STENCILREF_REGID */
    uint32_t fs_mrt_regid[8];          /* SP_PS_OUTPUT_REG(0..7).REGID (0xFC if unwritten; bit 0x100 = HALF_REG_ID) */
    uint32_t fs_mrt_half_mask;         /* Bitmask of MRTs 0..7 using half precision */
    uint32_t fs_mrt_written_mask;      /* Bitmask of MRTs 0..7 written by shader */
    uint32_t fs_varmask[4];            /* Active VPC varying component bitset (invert for LM_TRANSFER_CNTL_DISABLE) */
    uint32_t fs_primid_loc;            /* VPC_PS_CNTL.PRIMIDLOC (0xFF if unused) */
    uint32_t fs_viewid_loc;            /* VPC_PS_CNTL.VIEWIDLOC (0xFF if unused) */

    /* FS initial texture prefetch state (SP_PS_INITIAL_TEX_LOAD_{CNTL,CMD} + INDEX_CMD). */
    uint32_t             num_sampler_prefetch;
    uint32_t             prefetch_bary_type;   /* enum ir3_bary */
    uint32_t             prefetch_end_of_quad; /* SP_PS_INITIAL_TEX_LOAD_CNTL.ENDOFQUAD */
    NmAirSamplerPrefetch sampler_prefetch[NM_AIR_MAX_SAMPLER_PREFETCH];

    /* Reflection tables (owned by NmAirCompiledShader, freed by nm_air_shader_free). */
    NmAirBinding           *bindings;
    uint32_t                binding_count;
    NmAirIoSlot            *inputs;
    uint32_t                input_count;
    NmAirIoSlot            *outputs;
    uint32_t                output_count;
    NmAirFuncConstInfo     *func_constants;
    uint32_t                func_constant_count;
    NmAirUboRange          *ubo_ranges;
    uint32_t                ubo_range_count;
    NmAirInlineSamplerInfo *inline_samplers;
    uint32_t                inline_sampler_count;

    /* Constant immediate words emitted by IR3 (uploaded via CP_LOAD_STATE6_* on A740 a7xx_gen2). */
    uint32_t           *imm_words;
    uint32_t            imm_word_count;
    uint32_t            imm_const_offset_vec4;

    /* Hardware VS driver-param constfile slot & clip-distance outputs (B2-P0.4 / P1). */
    uint32_t            vs_driver_param_offset_vec4; /* IR3_CONST_ALLOC_DRIVER_PARAMS offset in vec4s (0 if unused) */
    uint32_t            vs_driver_param_dwords;      /* cs->num_driver_params (0 if unused or unuploadable) */
    uint32_t            vs_clip_dist0_regid;         /* VARYING_SLOT_CLIP_DIST0 output regid (0xFC if unused) */
    uint32_t            vs_clip_dist1_regid;         /* VARYING_SLOT_CLIP_DIST1 output regid (0xFC if unused) */
    uint32_t            vs_clip_mask;                /* 8-bit clip distance write mask (bits 0..7) */

    /* Reflected constant-offset 32-bit UBO scalar slots used as integer divisors (CS only). */
    uint32_t            idiv_ubo_count;
    uint32_t            idiv_ubo_slots[NM_AIR_MAX_UBO_DIV_SPECS];
    uint32_t            idiv_ubo_offsets[NM_AIR_MAX_UBO_DIV_SPECS];
} NmAirReflection;

typedef struct NmAirCompiledShader {
    uint8_t        *ir3_bytes;
    size_t          ir3_byte_count;
    char           *disasm_utf8;
    size_t          disasm_bytes;
    char           *nir_utf8;
    size_t          nir_bytes;
    char           *error_detail_utf8; /* Populated with exact failing intrinsic/op on error */
    NmAirReflection reflection;
} NmAirCompiledShader;

typedef struct NmAirFunctionDesc {
    const char *name;       /* NUL-terminated UTF-8 name owned by the array (freed by nm_air_metallib_free_functions) */
    uint32_t stage;         /* NmAirShaderStage */
    uint32_t air_major;
    uint32_t air_minor;
    uint32_t lang_major;
    uint32_t lang_minor;
    uint64_t bitcode_size;
    uint8_t  sha256[32];
} NmAirFunctionDesc;

NmAirStatus nm_air_compiler_create(uint32_t chip_id, NmAirCompiler **out_compiler);
void        nm_air_compiler_destroy(NmAirCompiler *compiler);
int         nm_air_compiler_has_mesa_backend(const NmAirCompiler *compiler);
const char *nm_air_compiler_revision(void);

NmAirStatus nm_air_metallib_list_functions(const uint8_t *metallib_bytes,
                                           size_t metallib_size,
                                           int verify_sha256,
                                           NmAirFunctionDesc **out_funcs,
                                           uint32_t *out_count);
void        nm_air_metallib_free_functions(NmAirFunctionDesc *funcs);

/* Fast metadata-only query of a function's !air.function_constants (index, name, encoded scalar/vector
 * type via NM_AIR_FC_MAKE_TYPE, required). Accepts MTLB/FAT-MTLB or raw/wrapped AIR bitcode. */
NmAirStatus nm_air_metallib_list_function_constants(const uint8_t *metallib_bytes,
                                                    size_t metallib_size,
                                                    const char *function_name,
                                                    NmAirFuncConstInfo **out_fcs,
                                                    uint32_t *out_count);
void        nm_air_metallib_free_function_constants(NmAirFuncConstInfo *fcs);

/* On-demand metadata-only reflection inspection for MTLRenderPipelineReflection /
 * MTLComputePipelineReflection / MTLFunction reflection.
 * Sentinel for absent type/member/argument indices: 0xFFFFFFFFu (UINT32_MAX).
 * All enum fields use Apple Metal's exact numeric values:
 *   MTLArgumentType/MTLBindingType: Buffer=0, ThreadgroupMemory=1, Texture=2, Sampler=3, VisibleFunctionTable=24
 *   MTLBindingAccess: ReadOnly=0, ReadWrite=1, WriteOnly=2
 *   MTLTextureType: 1D=0, 1DArray=1, 2D=2, 2DArray=3, 2DMultisample=4, Cube=5, CubeArray=6, 3D=7,
 *                   2DMultisampleArray=8, TextureBuffer=9
 *   MTLDataType: None=0, Struct=1, Array=2, Float=3..Float4x4=15, Half=16..Half4x4=28,
 *                Int=29..UInt4=36, Short=37..UShort4=44, Char=45..UChar4=52, Bool=53..Bool4=56,
 *                Texture=58, Sampler=59, Pointer=60, Long=103..ULong4=110, VisibleFunctionTable=115 */
typedef struct NmAirReflTypeNode {
    uint32_t data_type;          /* MTLDataType */
    uint32_t element_type_idx;   /* Pointer/Array element node index in types[] (UINT32_MAX if none) */
    uint32_t member_start;       /* Struct: first index in members[] */
    uint32_t member_count;       /* Struct: number of members in members[] */
    uint32_t array_length;       /* Array: element count */
    uint32_t array_stride;       /* Array: byte stride */
    uint32_t arg_index_stride;   /* Array of argument-buffer resources: index stride */
    uint32_t alignment;          /* Pointer: element alignment in bytes */
    uint32_t data_size;          /* Pointer/Struct: byte size */
    uint32_t access;             /* Pointer/Texture: MTLBindingAccess (0=RO, 1=RW, 2=WO) */
    uint32_t is_argument_buffer; /* Pointer: 1 if argument buffer */
    uint32_t is_constant_buffer; /* Pointer: 1 if constant address space (addrspace 2) */
    uint32_t texture_type;       /* Texture: MTLTextureType */
    uint32_t texture_data_type;  /* Texture: MTLDataType (Float=3, Half=16, Int=29, UInt=33) */
    uint32_t is_depth_texture;   /* Texture: 1 if depth */
} NmAirReflTypeNode;

typedef struct NmAirReflStructMember {
    char     name[128];
    uint32_t offset;             /* Byte offset within enclosing struct */
    uint32_t data_type;          /* MTLDataType */
    uint32_t type_idx;           /* Node index in types[] for Struct/Array/Pointer/Texture (UINT32_MAX if none) */
    uint32_t argument_index;     /* [[id(N)]] index (UINT32_MAX if none) */
} NmAirReflStructMember;

typedef struct NmAirReflArgument {
    char     name[128];
    uint32_t type;               /* MTLArgumentType / MTLBindingType */
    uint32_t access;             /* MTLBindingAccess (0=RO, 1=RW, 2=WO) */
    uint32_t index;              /* [[buffer(N)]] / [[texture(N)]] / [[sampler(N)]] / [[threadgroup(N)]] */
    uint32_t active;             /* 1 if active (not air.arg_unused & FC pred != false), 0 if inactive */
    uint32_t array_length;       /* Resource array length (0 if non-array) */
    uint32_t buffer_alignment;
    uint32_t buffer_data_size;
    uint32_t buffer_data_type;   /* Pointee MTLDataType */
    uint32_t buffer_type_idx;    /* Pointee node in types[] (Struct/Array/etc., UINT32_MAX if none) */
    uint32_t pointer_type_idx;   /* MTLPointerType node in types[] (UINT32_MAX if none) */
    uint32_t threadgroup_alignment;
    uint32_t threadgroup_data_size;
    uint32_t texture_type;       /* MTLTextureType */
    uint32_t texture_data_type;  /* MTLDataType */
    uint32_t is_depth_texture;
    uint32_t is_multisampled;
} NmAirReflArgument;

typedef struct NmAirInspectedReflection {
    uint32_t                stage;        /* NmAirShaderStage */
    NmAirReflArgument      *arguments;
    uint32_t                argument_count;
    NmAirReflTypeNode      *types;
    uint32_t                type_count;
    NmAirReflStructMember  *members;
    uint32_t                member_count;
} NmAirInspectedReflection;

NmAirStatus nm_air_metallib_inspect_reflection(const uint8_t *metallib_bytes,
                                               size_t metallib_size,
                                               const char *function_name,
                                               const NmAirFuncConstValue *func_constants,
                                               uint32_t func_constant_count,
                                               NmAirInspectedReflection *out_refl);
void        nm_air_free_inspected_reflection(NmAirInspectedReflection *refl);

/* On-demand metadata-only argument-buffer layout inspection for
 * -[MTLFunction newArgumentEncoderWithBufferIndex:] and
 * -[MTLArgumentEncoder newArgumentEncoderForBufferAtIndex:]. */
typedef enum NmAirArgBufFieldKind {
    NM_AIR_ARGBUF_CONSTANT = 0,
    NM_AIR_ARGBUF_BUFFER   = 1,
    NM_AIR_ARGBUF_TEXTURE  = 2,
    NM_AIR_ARGBUF_SAMPLER  = 3,
    NM_AIR_ARGBUF_VFT      = 4,
} NmAirArgBufFieldKind;

typedef struct NmAirArgBufSlot {
    uint32_t argument_index;  /* Flattened Metal [[id(N)]] index */
    uint32_t kind;            /* NmAirArgBufFieldKind */
    uint32_t byte_offset;     /* Byte offset from start of this argument buffer */
    uint32_t byte_size;       /* Byte size (8 for resource handles; exact size for constants) */
    uint32_t nested_layout;   /* Index into layouts[] for nested air.indirect_buffer, or UINT32_MAX */
} NmAirArgBufSlot;

typedef struct NmAirArgBufLayout {
    uint32_t encoded_length;
    uint32_t alignment;
    uint32_t slot_start;
    uint32_t slot_count;
} NmAirArgBufLayout;

typedef struct NmAirInspectedArgBuf {
    NmAirArgBufLayout *layouts; /* layouts[0] is the root argument buffer */
    uint32_t           layout_count;
    NmAirArgBufSlot   *slots;
    uint32_t           slot_count;
} NmAirInspectedArgBuf;

NmAirStatus nm_air_metallib_inspect_argument_buffer(const uint8_t *metallib_bytes,
                                                    size_t metallib_size,
                                                    const char *function_name,
                                                    uint32_t buffer_index,
                                                    const NmAirFuncConstValue *func_constants,
                                                    uint32_t func_constant_count,
                                                    NmAirInspectedArgBuf *out_argbuf);
void        nm_air_free_inspected_argument_buffer(NmAirInspectedArgBuf *argbuf);

/* Thread-safe for concurrent calls sharing a single live NmAirCompiler* (matching Mesa Turnip's
 * immutable ir3_compiler contract: each compile owns independent bitcode/NIR/IR3 state while
 * ir3_compiler->shader_count is atomic and glsl_type singleton tables are mutex-guarded).
 * Callers must keep `compiler` alive until all in-flight nm_air_compile() calls have returned. */
NmAirStatus nm_air_compile(NmAirCompiler *compiler,
                           const NmAirCompileRequest *req,
                           NmAirCompiledShader *out_shader);

/* Deep-copy an NmAirCompiledShader (IR3 binary, optional debug/error text, and reflection tables)
 * so coalesced concurrent callers own independent buffers freed via nm_air_shader_free(). */
NmAirStatus nm_air_shader_clone(const NmAirCompiledShader *src,
                                NmAirCompiledShader *dst);

void        nm_air_shader_free(NmAirCompiledShader *shader);

/* Pure-C A740 VS -> VPC -> FS linkage helper matching Mesa ir3_link_shaders + tu_pipeline.cc. */
NmAirStatus nm_air_link_vs_fs(const NmAirReflection *vs,
                              const NmAirReflection *fs,
                              NmAirVsFsLinkage *out_link);

#ifdef __cplusplus
}
#endif

#endif /* NATIVE_METAL_AIR_TO_NIR_CABI_H */
