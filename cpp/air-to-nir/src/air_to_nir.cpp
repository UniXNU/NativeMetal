// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "air_to_nir_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace nm::air {

#ifdef NM_AIR_HAS_MESA

namespace {

enum class PtrKind : uint8_t {
    Invalid,
    DeviceBuffer,
    ConstantBuffer,
    ThreadgroupBuffer,
    Texture,
    Sampler,
    InlineSampler,
    ArgumentBuffer,
    VisibleFuncTable,
    VisibleFuncPtr,
    FunctionRef,
    LocalAlloca,
    FuncConstGlobal,
    ConstGlobalData,
    Selected,
    PredicatedOff,
    GlobalAddr, // 64-bit GPU virtual address or Tier-2 bindless gpuResourceID loaded from memory
    BufferArray, // Metal array<device T*, N> / array_ref<T> [[buffer(loc)]] spanning loc..loc+N-1
};

static const char *ptr_kind_name(PtrKind k) {
    switch (k) {
        case PtrKind::Invalid: return "Invalid";
        case PtrKind::DeviceBuffer: return "DeviceBuffer";
        case PtrKind::ConstantBuffer: return "ConstantBuffer";
        case PtrKind::ThreadgroupBuffer: return "ThreadgroupBuffer";
        case PtrKind::Texture: return "Texture";
        case PtrKind::Sampler: return "Sampler";
        case PtrKind::InlineSampler: return "InlineSampler";
        case PtrKind::ArgumentBuffer: return "ArgumentBuffer";
        case PtrKind::VisibleFuncTable: return "VisibleFuncTable";
        case PtrKind::VisibleFuncPtr: return "VisibleFuncPtr";
        case PtrKind::FunctionRef: return "FunctionRef";
        case PtrKind::LocalAlloca: return "LocalAlloca";
        case PtrKind::FuncConstGlobal: return "FuncConstGlobal";
        case PtrKind::ConstGlobalData: return "ConstGlobalData";
        case PtrKind::Selected: return "Selected";
        case PtrKind::PredicatedOff: return "PredicatedOff";
        case PtrKind::GlobalAddr: return "GlobalAddr";
        case PtrKind::BufferArray: return "BufferArray";
    }
    return "Unknown";
}

struct PointerRef {
    PtrKind kind = PtrKind::Invalid;
    uint32_t metal_index = 0;
    uint32_t desc_slot = 0;
    uint32_t array_length = 1;
    uint32_t buffer_size = 0;
    uint32_t pointee_tid = 0;
    uint32_t tex_dim = 2;
    bool tex_array = false;
    bool tex_depth = false;
    bool tex_signed = false;
    bool is_resource_array_ptr = false;
    uint32_t access = 1;
    uint32_t address_space = 1; // Metal address space of the buffer (1 = device, 2 = constant)
    uint32_t fc_index = 0;
    uint32_t shared_base = 0;
    nir_def *dyn_shared_base = nullptr;
    nir_variable *local_var = nullptr;
    uint32_t local_elem_tid = 0;
    uint32_t local_elem_stride = 4;
    bool local_is_typed_array = false;
    bool local_is_scalar_or_vec = false;
    bool is_null_tex = false;
    bool is_null_or_dead_const = false;
    nir_def *null_tex_cond = nullptr; // optional i1: true when texture is null
    nir_def *sel_cond = nullptr;      // i1 condition for PtrKind::Selected
    std::shared_ptr<PointerRef> sel_true;
    std::shared_ptr<PointerRef> sel_false;
    std::shared_ptr<std::vector<AirArgBufField>> argbuf_fields;
    std::string argbuf_name;
    uint32_t vft_location = 0;
    nir_def *vft_index = nullptr;
    const AirModule *fn_ref_mod = nullptr;
    const AirFunction *fn_ref = nullptr;
    nir_def *byte_offset = nullptr; // 32-bit byte offset from base
    nir_def *global_va = nullptr;   // 64-bit GPU VA / gpuResourceID for PtrKind::GlobalAddr
    bool is_constant_space = false; // Metal addrspace(2) immutable constant buffer pointer
    bool byte_offset_unsigned = true; // true iff byte_offset is strictly non-negative (safe for u2u64 / ldg.a)
    bool is_promoted_tp_argbuf = false; // Read-only Tier-2 argbuf 64-bit constant ptr promoted to bindless UBO/SSBO slot
    bool is_promoted_tp_u8_buf = false; // True iff packed as 1D FMT6_8_UINT A6XX_TEX_BUFFER (single-insn isam.1d)
    bool is_promoted_lsu_ssbo = false;  // True iff promoted as hardware-bounds-checked LSU SSBO (ldib, bypasses saturated TP)
    bool has_folded_dyn_off = false;    // True iff spvDynamicOffsets byte GEP on this promoted ptr is baked into the UBO VA
    bool is_direct_st6_ubo = false;     // True iff lowered to non-bindless hardware ST6_UBO[desc_slot] (0..13)
    bool from_direct_buf_arg = false;   // True iff PtrKind::GlobalAddr came directly from a [[buffer(N)]] entry arg
};

static uint64_t mask_for_bits(unsigned bs) {
    if (bs >= 64u) return ~uint64_t(0);
    if (bs == 0u) return 0u;
    return (uint64_t(1) << bs) - 1u;
}

static int64_t sext_bits(uint64_t v, unsigned bs) {
    v &= mask_for_bits(bs);
    if (bs == 0u || bs >= 64u) return static_cast<int64_t>(v);
    const uint64_t sign_bit = uint64_t(1) << (bs - 1u);
    if (v & sign_bit) v |= ~mask_for_bits(bs);
    return static_cast<int64_t>(v);
}

static bool eval_const_u64(nir_def *d, uint64_t &out, unsigned chan = 0, int depth = 0) {
    if (!d || depth > 24 || chan >= d->num_components) return false;
    nir_instr *ins = nir_def_instr(d);
    if (!ins) return false;
    const unsigned bs = d->bit_size;
    const uint64_t mask = mask_for_bits(bs);
    if (ins->type == nir_instr_type_load_const) {
        auto *lc = nir_instr_as_load_const(ins);
        out = lc->value[chan].u64 & mask;
        return true;
    }
    if (ins->type == nir_instr_type_alu) {
        auto *alu = nir_instr_as_alu(ins);
        auto eval_src = [&](unsigned si, uint64_t &v) -> bool {
            if (si >= nir_op_infos[alu->op].num_inputs) return false;
            nir_def *sd = alu->src[si].src.ssa;
            if (!sd) return false;
            const unsigned sc = (nir_op_infos[alu->op].input_sizes[si] == 1)
                                    ? alu->src[si].swizzle[0]
                                    : alu->src[si].swizzle[chan];
            return eval_const_u64(sd, v, sc, depth + 1);
        };
        uint64_t a = 0, b = 0;
        switch (alu->op) {
            case nir_op_mov:
                if (!eval_src(0, a)) return false;
                out = a & mask;
                return true;
            case nir_op_vec2:
            case nir_op_vec3:
            case nir_op_vec4:
            case nir_op_vec5:
            case nir_op_vec8:
            case nir_op_vec16:
                if (!eval_src(chan, a)) return false;
                out = a & mask;
                return true;
            case nir_op_i2i1:
                if (!eval_src(0, a)) return false;
                out = (a != 0) ? 1u : 0u;
                return true;
            case nir_op_b2i8:
            case nir_op_b2i16:
            case nir_op_b2i32:
            case nir_op_b2i64:
                if (!eval_src(0, a)) return false;
                out = (a & 1u) ? 1u : 0u;
                return true;
            case nir_op_u2u8:
            case nir_op_u2u16:
            case nir_op_u2u32:
            case nir_op_u2u64:
                if (!eval_src(0, a)) return false;
                out = a & mask;
                return true;
            case nir_op_i2i8:
            case nir_op_i2i16:
            case nir_op_i2i32:
            case nir_op_i2i64: {
                if (!eval_src(0, a)) return false;
                const unsigned sbs = alu->src[0].src.ssa->bit_size;
                out = static_cast<uint64_t>(sext_bits(a, sbs)) & mask;
                return true;
            }
            case nir_op_inot:
                if (!eval_src(0, a)) return false;
                out = (~a) & mask;
                return true;
            case nir_op_ineg:
                if (!eval_src(0, a)) return false;
                out = (uint64_t(0) - a) & mask;
                return true;
            case nir_op_iand: {
                const bool ok0 = eval_src(0, a);
                if (ok0 && (a & mask) == 0) { out = 0; return true; }
                const bool ok1 = eval_src(1, b);
                if (ok1 && (b & mask) == 0) { out = 0; return true; }
                if (ok0 && ok1) { out = (a & b) & mask; return true; }
                return false;
            }
            case nir_op_ior: {
                const bool ok0 = eval_src(0, a);
                if (ok0 && (a & mask) == mask) { out = mask; return true; }
                const bool ok1 = eval_src(1, b);
                if (ok1 && (b & mask) == mask) { out = mask; return true; }
                if (ok0 && ok1) { out = (a | b) & mask; return true; }
                return false;
            }
            case nir_op_ixor:
                if (!eval_src(0, a) || !eval_src(1, b)) return false;
                out = (a ^ b) & mask;
                return true;
            case nir_op_iadd:
                if (!eval_src(0, a) || !eval_src(1, b)) return false;
                out = (a + b) & mask;
                return true;
            case nir_op_isub:
                if (!eval_src(0, a) || !eval_src(1, b)) return false;
                out = (a - b) & mask;
                return true;
            case nir_op_imul:
                if (!eval_src(0, a) || !eval_src(1, b)) return false;
                out = (a * b) & mask;
                return true;
            case nir_op_udiv: {
                if (!eval_src(0, a) || !eval_src(1, b)) return false;
                const uint64_t ua = a & mask, ub = b & mask;
                if (ub == 0) return false;
                out = (ua / ub) & mask;
                return true;
            }
            case nir_op_umod: {
                if (!eval_src(0, a) || !eval_src(1, b)) return false;
                const uint64_t ua = a & mask, ub = b & mask;
                if (ub == 0) return false;
                out = (ua % ub) & mask;
                return true;
            }
            case nir_op_idiv: {
                if (!eval_src(0, a) || !eval_src(1, b)) return false;
                const int64_t sa = sext_bits(a, bs), sb = sext_bits(b, bs);
                if (sb == 0 || (sa == INT64_MIN && sb == -1)) return false;
                out = static_cast<uint64_t>(sa / sb) & mask;
                return true;
            }
            case nir_op_irem: {
                if (!eval_src(0, a) || !eval_src(1, b)) return false;
                const int64_t sa = sext_bits(a, bs), sb = sext_bits(b, bs);
                if (sb == 0 || (sa == INT64_MIN && sb == -1)) return false;
                out = static_cast<uint64_t>(sa % sb) & mask;
                return true;
            }
            case nir_op_umin:
                if (!eval_src(0, a) || !eval_src(1, b)) return false;
                out = std::min(a & mask, b & mask);
                return true;
            case nir_op_umax:
                if (!eval_src(0, a) || !eval_src(1, b)) return false;
                out = std::max(a & mask, b & mask);
                return true;
            case nir_op_imin:
                if (!eval_src(0, a) || !eval_src(1, b)) return false;
                out = static_cast<uint64_t>(std::min(sext_bits(a, bs), sext_bits(b, bs))) & mask;
                return true;
            case nir_op_imax:
                if (!eval_src(0, a) || !eval_src(1, b)) return false;
                out = static_cast<uint64_t>(std::max(sext_bits(a, bs), sext_bits(b, bs))) & mask;
                return true;
            case nir_op_ishl: {
                if (!eval_src(0, a) || !eval_src(1, b)) return false;
                const unsigned sh = static_cast<unsigned>(b) & (bs - 1u);
                out = (sh < 64u) ? ((a << sh) & mask) : 0u;
                return true;
            }
            case nir_op_ushr: {
                if (!eval_src(0, a) || !eval_src(1, b)) return false;
                const unsigned sh = static_cast<unsigned>(b) & (bs - 1u);
                out = (sh < 64u) ? ((a & mask) >> sh) : 0u;
                return true;
            }
            case nir_op_ishr: {
                if (!eval_src(0, a) || !eval_src(1, b)) return false;
                const unsigned sh = static_cast<unsigned>(b) & (bs - 1u);
                const int64_t sa = sext_bits(a, bs);
                out = (sh < 64u) ? (static_cast<uint64_t>(sa >> sh) & mask) : 0u;
                return true;
            }
            case nir_op_ieq:
            case nir_op_ine:
            case nir_op_ult:
            case nir_op_uge:
            case nir_op_ilt:
            case nir_op_ige: {
                if (!eval_src(0, a) || !eval_src(1, b)) return false;
                const unsigned sbs = alu->src[0].src.ssa->bit_size;
                const uint64_t sm = mask_for_bits(sbs);
                const uint64_t ua = a & sm, ub = b & sm;
                bool r = false;
                if (alu->op == nir_op_ieq) r = (ua == ub);
                else if (alu->op == nir_op_ine) r = (ua != ub);
                else if (alu->op == nir_op_ult) r = (ua < ub);
                else if (alu->op == nir_op_uge) r = (ua >= ub);
                else if (alu->op == nir_op_ilt) r = (sext_bits(ua, sbs) < sext_bits(ub, sbs));
                else if (alu->op == nir_op_ige) r = (sext_bits(ua, sbs) >= sext_bits(ub, sbs));
                out = r ? 1u : 0u;
                return true;
            }
            case nir_op_bcsel: {
                uint64_t cond = 0;
                if (!eval_src(0, cond)) return false;
                if (!eval_src((cond & 1u) ? 1u : 2u, a)) return false;
                out = a & mask;
                return true;
            }
            default:
                return false;
        }
    }
    return false;
}

static bool eval_const_bool(nir_def *d, bool &out, int depth = 0) {
    uint64_t v = 0;
    if (!eval_const_u64(d, v, 0, depth)) return false;
    out = (v != 0);
    return true;
}

struct AirVal {
    bool is_ptr = false;
    bool is_agg = false;
    uint32_t type_id = 0;
    nir_def *ssa = nullptr;
    PointerRef ptr;
    std::vector<AirVal> agg;
};

static bool starts_with(const std::string &s, const char *prefix) {
    return s.rfind(prefix, 0) == 0;
}

static bool contains(const std::string &s, const char *sub) {
    return s.find(sub) != std::string::npos;
}

static enum glsl_sampler_dim tex_dim_to_glsl(uint32_t d) {
    switch (d) {
        case 1: return GLSL_SAMPLER_DIM_1D;
        case 2: return GLSL_SAMPLER_DIM_2D;
        case 3: return GLSL_SAMPLER_DIM_3D;
        case 4: return GLSL_SAMPLER_DIM_CUBE;
        case 5: return GLSL_SAMPLER_DIM_BUF;
        case 6: return GLSL_SAMPLER_DIM_MS;
        default: return GLSL_SAMPLER_DIM_2D;
    }
}

static uint32_t tex_coord_comps(uint32_t d, bool is_array) {
    uint32_t base = 2;
    switch (d) {
        case 1: case 5: base = 1; break;
        case 2: case 6: base = 2; break;
        case 3: case 4: base = 3; break;
        default: base = 2; break;
    }
    return base + (is_array ? 1u : 0u);
}

static float fp16_bits_to_float32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            float v = std::ldexp(static_cast<float>(mant), -24);
            if (sign) v = -v;
            return v;
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, 4);
    return out;
}

static bool parse_user_locn_tag(const std::string &tag, uint32_t &out_locn) {
    static constexpr const char kPrefix[] = "user(locn";
    constexpr size_t kPreLen = sizeof(kPrefix) - 1;
    if (tag.size() <= kPreLen + 1 || tag.compare(0, kPreLen, kPrefix) != 0 || tag.back() != ')') {
        return false;
    }
    uint64_t v = 0;
    for (size_t i = kPreLen; i + 1 < tag.size(); ++i) {
        const char ch = tag[i];
        if (ch < '0' || ch > '9') return false;
        v = v * 10u + static_cast<uint64_t>(ch - '0');
        if (v > 1024u) return false;
    }
    out_locn = static_cast<uint32_t>(v);
    return true;
}

static std::string strip_vis_suffix(std::string s) {
    static constexpr char kVis[] = ".MTL_VISIBLE_FN_REF";
    static constexpr size_t kVisLen = sizeof(kVis) - 1u;
    if (s.size() > kVisLen && s.compare(s.size() - kVisLen, kVisLen, kVis) == 0) {
        s.resize(s.size() - kVisLen);
    }
    return s;
}

static bool ptr_same_storage_base(const PointerRef &a, const PointerRef &b) {
    if (a.kind != b.kind || a.kind == PtrKind::Invalid || a.kind == PtrKind::Selected) return false;
    switch (a.kind) {
        case PtrKind::PredicatedOff:
        case PtrKind::GlobalAddr:
            return true;
        case PtrKind::LocalAlloca:
            if (a.local_var == nullptr && b.local_var == nullptr) {
                return a.metal_index != 0u && a.metal_index == b.metal_index;
            }
            return a.local_var != nullptr && a.local_var == b.local_var &&
                   a.local_elem_tid == b.local_elem_tid &&
                   a.local_is_typed_array == b.local_is_typed_array &&
                   a.local_is_scalar_or_vec == b.local_is_scalar_or_vec;
        case PtrKind::ConstGlobalData:
            return a.local_var != nullptr && a.local_var == b.local_var &&
                   a.metal_index == b.metal_index;
        case PtrKind::ThreadgroupBuffer:
            if (a.address_space == 4 && b.address_space == 4) return true;
            return a.shared_base == b.shared_base && a.dyn_shared_base == b.dyn_shared_base &&
                   a.metal_index == b.metal_index;
        case PtrKind::FuncConstGlobal:
            return a.fc_index == b.fc_index;
        case PtrKind::FunctionRef:
            return a.fn_ref == b.fn_ref && a.fn_ref_mod == b.fn_ref_mod;
        case PtrKind::VisibleFuncTable:
        case PtrKind::VisibleFuncPtr:
            return a.vft_location == b.vft_location;
        case PtrKind::BufferArray:
            return a.metal_index == b.metal_index && a.array_length == b.array_length;
        default:
            return a.metal_index == b.metal_index && a.desc_slot == b.desc_slot &&
                   a.is_direct_st6_ubo == b.is_direct_st6_ubo &&
                   a.is_null_tex == b.is_null_tex &&
                   a.is_resource_array_ptr == b.is_resource_array_ptr &&
                   a.array_length == b.array_length;
    }
}

static uint32_t pow2_align_of_u64(uint64_t v, uint32_t max_align) {
    if (v == 0ull) return max_align;
    const uint64_t low = v & (0ull - v);
    return (low >= max_align) ? max_align : static_cast<uint32_t>(std::max<uint64_t>(1ull, low));
}

static uint32_t prove_def_pow2_align(nir_def *d, uint32_t max_align, int depth) {
    if (!d || max_align <= 1u) return 1u;
    nir_instr *ins = nir_def_instr(d);
    if (!ins) return 1u;
    if (ins->type == nir_instr_type_load_const) {
        nir_load_const_instr *lc = nir_instr_as_load_const(ins);
        return pow2_align_of_u64(nir_const_value_as_uint(lc->value[0], lc->def.bit_size), max_align);
    }
    if (depth >= 8) return 1u;
    if (ins->type == nir_instr_type_alu) {
        nir_alu_instr *alu = nir_instr_as_alu(ins);
        switch (alu->op) {
        case nir_op_u2u32:
        case nir_op_i2i32:
        case nir_op_u2u64:
        case nir_op_i2i64:
            return prove_def_pow2_align(alu->src[0].src.ssa, max_align, depth + 1);
        case nir_op_iadd:
        case nir_op_isub:
        case nir_op_ior:
            return std::min(prove_def_pow2_align(alu->src[0].src.ssa, max_align, depth + 1),
                            prove_def_pow2_align(alu->src[1].src.ssa, max_align, depth + 1));
        case nir_op_imul: {
            const uint64_t a = prove_def_pow2_align(alu->src[0].src.ssa, max_align, depth + 1);
            const uint64_t b = prove_def_pow2_align(alu->src[1].src.ssa, max_align, depth + 1);
            return static_cast<uint32_t>(std::min<uint64_t>(max_align, a * b));
        }
        case nir_op_ishl: {
            const uint32_t a = prove_def_pow2_align(alu->src[0].src.ssa, max_align, depth + 1);
            nir_instr *s1 = nir_def_instr(alu->src[1].src.ssa);
            if (s1 && s1->type == nir_instr_type_load_const) {
                nir_load_const_instr *lc = nir_instr_as_load_const(s1);
                const uint64_t k = nir_const_value_as_uint(lc->value[0], lc->def.bit_size);
                return static_cast<uint32_t>(
                    std::min<uint64_t>(max_align, uint64_t(a) << std::min<uint64_t>(k, 16ull)));
            }
            return a;
        }
        case nir_op_iand:
            return std::max(prove_def_pow2_align(alu->src[0].src.ssa, max_align, depth + 1),
                            prove_def_pow2_align(alu->src[1].src.ssa, max_align, depth + 1));
        case nir_op_bcsel:
            return std::min(prove_def_pow2_align(alu->src[1].src.ssa, max_align, depth + 1),
                            prove_def_pow2_align(alu->src[2].src.ssa, max_align, depth + 1));
        default:
            return 1u;
        }
    }
    return 1u;
}

// Clamp threadgroup align_mul above scalar element size unless both the slot base
// and byte offset prove that alignment.
static uint32_t shared_align_mul(const PointerRef &ptr, nir_def *off,
                                 uint32_t requested, uint32_t elem_bytes) {
    const uint32_t req = std::max(1u, requested);
    const uint32_t eb = std::max(1u, elem_bytes);
    if (req <= eb) return req;
    const uint32_t base_align = ptr.dyn_shared_base ? 16u : pow2_align_of_u64(ptr.shared_base, 64u);
    const uint32_t off_align = off ? prove_def_pow2_align(off, 64u, 0) : 64u;
    return std::min(req, std::max(eb, std::min(base_align, off_align)));
}

static bool collect_ptr_active_bases(const PointerRef &p,
                                     std::vector<PointerRef> &out,
                                     size_t max_bases = 64u,
                                     int depth = 0) {
    if (depth > 32) return false;
    if (p.kind == PtrKind::Invalid || p.kind == PtrKind::PredicatedOff) return true;
    if (p.kind == PtrKind::Selected) {
        if (p.sel_true && !collect_ptr_active_bases(*p.sel_true, out, max_bases, depth + 1)) return false;
        if (p.sel_false && !collect_ptr_active_bases(*p.sel_false, out, max_bases, depth + 1)) return false;
        return true;
    }
    if (p.kind == PtrKind::Texture && p.is_null_tex) return true;
    for (const auto &e : out) {
        if (ptr_same_storage_base(e, p)) return true;
    }
    if (out.size() >= max_bases) return false;
    PointerRef leaf = p;
    leaf.byte_offset = nullptr;
    leaf.null_tex_cond = nullptr;
    leaf.sel_cond = nullptr;
    leaf.sel_true.reset();
    leaf.sel_false.reset();
    out.push_back(std::move(leaf));
    return true;
}

class AirToNirLowerer {
public:
    AirToNirLowerer(struct ir3_compiler *compiler,
                    const AirModule &mod,
                    const AirEntryPointMeta &entry,
                    const LoweringOptions &opts)
        : compiler_(compiler), cur_mod_(&mod), entry_(entry), opts_(opts),
          cur_func_constants_(&opts.func_constants) {}

    NirBuildOutput run() {
        NirBuildOutput out;
        if (!opts_.standalone_stitch_symbol.empty()) {
            return run_standalone_stitch();
        }
        const AirFunction *entry_fn = cur_mod_->lookup_function(entry_.func_val_id);
        if (!entry_fn || entry_fn->is_declaration) {
            out.status = NM_AIR_ERR_FUNCTION_NOT_FOUND;
            out.error_detail = "entry function body missing: " + entry_.func_name;
            return out;
        }

        mesa_shader_stage stage = MESA_SHADER_COMPUTE;
        if (entry_.stage == AirStage::Vertex) stage = MESA_SHADER_VERTEX;
        else if (entry_.stage == AirStage::Fragment) stage = MESA_SHADER_FRAGMENT;

        b_ = nir_builder_init_simple_shader(stage, ir3_get_compiler_options(compiler_),
                                            "%s", entry_.func_name.c_str());
        b_.shader->info.internal = false;
        b_.shader->info.use_legacy_math_rules = false;
        b_.shader->info.num_ubos = 0;
        b_.shader->info.num_ssbos = 0;
        b_.shader->info.shared_size = 0;

        if (stage == MESA_SHADER_COMPUTE) {
            const bool has_fixed_ls =
                (opts_.local_size_override[0] || opts_.local_size_override[1] || opts_.local_size_override[2]) ||
                (entry_.reqd_workgroup_size[0] || entry_.reqd_workgroup_size[1] || entry_.reqd_workgroup_size[2]);
            if (has_fixed_ls) {
                for (int i = 0; i < 3; ++i) {
                    uint32_t ls = opts_.local_size_override[i];
                    if (ls == 0) ls = entry_.reqd_workgroup_size[i];
                    if (ls == 0) ls = 1u;
                    b_.shader->info.workgroup_size[i] = static_cast<uint16_t>(ls);
                    meta_.local_size[i] = ls;
                }
                b_.shader->info.workgroup_size_variable = false;
            } else {
                // Metal compute kernels receive threadsPerThreadgroup dynamically at dispatch time
                // via IR3_DP_CS(local_group_size_x..z); do not constant-fold {64,1,1}.
                for (int i = 0; i < 3; ++i) {
                    b_.shader->info.workgroup_size[i] = 0;
                    meta_.local_size[i] = 0;
                }
                b_.shader->info.workgroup_size_variable = true;
            }
        }

        // Record function constant metadata & enforce required function constants (Contract 7).
        for (const auto &fc : cur_mod_->func_constants) {
            NmAirFuncConstInfo info{};
            info.index = fc.index;
            info.type = encode_air_fc_type_str(fc.type_name);
            info.required = fc.required ? 1u : 0u;
            const bool supplied = cur_func_constants_->find(fc.index) != cur_func_constants_->end();
            info.specialized = supplied ? 1u : 0u;
            std::snprintf(info.name, sizeof(info.name), "%s", fc.user_name.c_str());
            meta_.func_constants.push_back(info);
            if (fc.required && !supplied) {
                fail(NM_AIR_ERR_MISSING_REQUIRED_FC,
                     "required Metal function constant missing: index=" +
                         std::to_string(fc.index) + " (" + fc.user_name + ")");
                ralloc_free(b_.shader);
                out.status = status_;
                out.error_detail = err_;
                return out;
            }
        }

        meta_.uses_bindless = opts_.bindless;

        // Check across the callgraph reachable from entry_fn whether any reachable function
        // writes/atomics to device memory (addrspace(1)), so read-only buffer loads in pure-read
        // shaders can safely set ACCESS_CAN_REORDER and use Adreno 750's 32 KiB TP L1 cache (isam.v).
        module_has_device_writes_ = false;
        {
            std::vector<const AirFunction *> cg_worklist;
            std::unordered_set<const AirFunction *> cg_seen;
            cg_worklist.push_back(entry_fn);
            cg_seen.insert(entry_fn);
            for (size_t fi = 0; fi < cg_worklist.size() && !module_has_device_writes_; ++fi) {
                const AirFunction *mfn = cg_worklist[fi];
                if (!mfn || mfn->is_declaration) continue;
                for (const auto &mbb : mfn->blocks) {
                    for (const auto &mi : mbb.insts) {
                        if (mi.kind == InstKind::AtomicRmw || mi.kind == InstKind::CmpXchg) {
                            module_has_device_writes_ = true;
                            break;
                        }
                        if (mi.kind == InstKind::Store && !mi.operands.empty()) {
                            uint32_t ptid = 0u;
                            if (const AirValueRef *vr = cur_mod_->lookup_value(mfn, mi.operands[0])) {
                                ptid = vr->type_id;
                            }
                            if (ptid < cur_mod_->types.size() && cur_mod_->types[ptid].kind == TypeKind::Pointer) {
                                const uint32_t as = cur_mod_->types[ptid].addr_space;
                                if (as == 1u) {
                                    module_has_device_writes_ = true;
                                    break;
                                }
                            } else {
                                module_has_device_writes_ = true;
                                break;
                            }
                        } else if (mi.kind == InstKind::Call) {
                            const AirFunction *cf = cur_mod_->lookup_function(mi.callee_val_id);
                            if (cf) {
                                if (!cf->is_declaration) {
                                    if (cg_seen.insert(cf).second) cg_worklist.push_back(cf);
                                } else if (cf->name.find("atomic") != std::string::npos ||
                                           starts_with(cf->name, "llvm.memcpy") ||
                                           starts_with(cf->name, "llvm.memmove") ||
                                           starts_with(cf->name, "llvm.memset")) {
                                    // Only count memcpy/memset if dst pointer is addrspace(1) (not local alloca!).
                                    bool is_dev_intrinsic = (cf->name.find("atomic") != std::string::npos);
                                    if (!is_dev_intrinsic && !mi.operands.empty()) {
                                        if (const AirValueRef *vr = cur_mod_->lookup_value(mfn, mi.operands[0])) {
                                            if (vr->type_id < cur_mod_->types.size() &&
                                                cur_mod_->types[vr->type_id].kind == TypeKind::Pointer &&
                                                cur_mod_->types[vr->type_id].addr_space == 1u) {
                                                is_dev_intrinsic = true;
                                            }
                                        }
                                    }
                                    if (is_dev_intrinsic) {
                                        module_has_device_writes_ = true;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    if (module_has_device_writes_) break;
                }
            }
        }

        // Execute module air.static_init constructors BEFORE bind_entry_args() so FC-derived
        // attribute indices (_ZL32__metal_implicit_attr_int_expr_*) and predicates
        // (__metal_implicit_fc_pred_*) are populated in const_global_shadow_!
        initialized_mods_.insert(cur_mod_);
        in_static_init_ = true;
        for (const auto &sfn : cur_mod_->functions) {
            const bool is_ctor = (sfn.section == "air.static_init") || starts_with(sfn.name, "_GLOBAL__sub_I_");
            if (!sfn.is_declaration && is_ctor && sfn.arg_value_ids.empty()) {
                std::unordered_map<uint32_t, AirVal> init_vals;
                AirVal init_ret;
                if (!lower_function(sfn, init_vals, false, init_ret)) {
                    ralloc_free(b_.shader);
                    out.status = status_;
                    out.error_detail = err_;
                    return out;
                }
            }
        }
        in_static_init_ = false;

        cs_simd32_ = entry_.stage == AirStage::Compute && cs_simd32_enabled();
        scan_entry_uses_sgm(*entry_fn);
        if (func_uses_sgm_) {
            meta_.uses_subgroups = true;
            meta_.uses_simdgroup_matrix = true;
        }

        // Bind entry function arguments (buffers, textures, samplers, system values, stage_in)
        // using resolved FC predicates & dynamic [[color(expr)]]/[[texture(expr)]]/[[buffer(expr)]] indices!
        std::unordered_map<uint32_t, AirVal> root_vals;
        if (!bind_entry_args(*entry_fn, root_vals)) {
            ralloc_free(b_.shader);
            out.status = status_;
            out.error_detail = err_;
            return out;
        }

        // Lower entry function body (with return emission -> NIR outputs).
        AirVal ret_dummy;
        if (!lower_function(*entry_fn, root_vals, true, ret_dummy) || status_ != NM_AIR_OK) {
            ralloc_free(b_.shader);
            out.status = (status_ != NM_AIR_OK) ? status_ : NM_AIR_ERR_NIR_LOWERING_FAILED;
            out.error_detail = err_;
            return out;
        }

        eliminate_redundant_u8_txf_casts();

        if (!finalize_dynamic_threadgroup_layout()) {
            ralloc_free(b_.shader);
            out.status = (status_ != NM_AIR_OK) ? status_ : NM_AIR_ERR_NIR_LOWERING_FAILED;
            out.error_detail = err_;
            return out;
        }

        if (uses_buffer_va_table_) {
            NmAirBinding vb{};
            vb.kind = NM_AIR_BIND_BUFFER_CONSTANT;
            vb.access = NM_AIR_ACCESS_READ;
            vb.metal_index = 31u;
            vb.desc_set = stage_desc_set();
            vb.desc_slot = 31u;
            vb.address_space = 2u;
            // The imageblock dispatch metadata follows the buffer addresses
            // and dynamic threadgroup offsets. Non-imageblock kernels keep
            // the original 384-byte constant layout.
            vb.buffer_size = imageblock_stride_ ? 400u : 384u;
            vb.type_size = imageblock_stride_;
            std::snprintf(vb.name, sizeof(vb.name), "%s", "__nm_buf_va_table");
            meta_.bindings.push_back(vb);
        }

        if (mip_write_tex_index_ >= 0) {
            NmAirBinding mb{};
            mb.kind = NM_AIR_BIND_TEX_MIP_TABLE;
            mb.access = NM_AIR_ACCESS_WRITE;
            mb.metal_index = static_cast<uint32_t>(mip_write_tex_index_);
            mb.desc_set = stage_desc_set();
            mb.desc_slot = 232u;
            mb.buffer_size = 16u;
            std::snprintf(mb.name, sizeof(mb.name), "%s", "__nm_tex_mip_table");
            meta_.bindings.push_back(mb);
        }

        // threadExecutionWidth is derived from this flag and must match what the kernel computes with.
        if (cs_simd32_ && meta_.uses_subgroups) meta_.uses_simdgroup_matrix = true;

        out.status = NM_AIR_OK;
        out.nir = b_.shader;
        out.meta = std::move(meta_);
        return out;
    }

private:
    struct ir3_compiler *compiler_;
    const AirModule *cur_mod_;
    const AirEntryPointMeta &entry_;
    const LoweringOptions &opts_;
    const std::unordered_map<uint32_t, FuncConstBinding> *cur_func_constants_ = nullptr;
    bool uses_buffer_va_table_ = false;
    uint32_t imageblock_stride_ = 0;
    int32_t mip_write_tex_index_ = -1;
    std::vector<nir_load_const_instr *> dyn_tg_base_lcs_;
    nir_builder b_{};
    LoweredReflectionMeta meta_;
    NmAirStatus status_ = NM_AIR_OK;
    std::string err_;
    uint32_t next_temp_id_ = 0;
    uint32_t inline_depth_ = 0;
    uint32_t dynamic_cf_depth_ = 0;
    bool in_static_init_ = false;
    bool func_uses_sgm_ = false;
    bool cs_simd32_ = false;
    struct LocalPtrSlot {
        nir_variable *base_id_var = nullptr;
        nir_variable *offset_var = nullptr;
        nir_variable *null_var = nullptr;
        bool has_null_state = false;
        std::vector<PointerRef> bases;
    };

    std::map<std::pair<const AirModule *, uint32_t>, PointerRef> const_global_ptrs_;
    std::map<std::pair<uint64_t, uint64_t>, uint32_t> inline_sampler_slot_by_raw_;
    std::unordered_map<const nir_variable *, std::vector<uint32_t>> const_global_shadow_;
    std::unordered_map<const nir_variable *, std::unordered_map<uint64_t, LocalPtrSlot>> local_alloca_ptrs_;
    std::unordered_map<const nir_variable *, std::vector<uint64_t>> local_alloca_ptr_offsets_;
    std::unordered_set<const AirModule *> initialized_mods_;
    std::unordered_set<uint64_t> recorded_bindings_;
    bool module_has_device_writes_ = true;
    uint32_t cfg_ro_direct_dev_mask_ = 0u; // Direct Metal [[buffer(k)]] as=1 params proven CFG-unreachable from any device write
    bool has_pre_an_ = false;
    struct PromotedArgbufDynInfo {
        uint8_t dyn_buf_idx = 0xFFu;
        uint16_t dyn_byte_off = 0u;
        uint32_t max_bytes = 0u;
        uint8_t ssbo_mode = 0u; // 0 = UBO (ldc), 1 = FMT6_16_UINT SSBO (TP isam.v), 2 = FMT6_8_UINT 1D texbuf (TP isam.1d), 3 = FMT6_16_UINT SSBO (LSU ldib)
    };
    uint32_t argbuf_ubo_slot_base_ = 200u;
    uint32_t next_direct_ubo_idx_ = 0u;
    uint32_t promoted_argbuf_bindless_count_ = 0u;
    uint64_t compact_slot_used_[4] = {};
    bool compact_slots_enabled_ = false;
    uint32_t compact_sampler_reserve_mask_lo16_ = 0u;
    uint32_t compact_tex_reserve_mask_lo16_ = 0u;
    uint32_t compact_direct_samp_slot_[16] = {
        160u, 161u, 162u, 163u, 164u, 165u, 166u, 167u,
        168u, 169u, 170u, 171u, 172u, 173u, 174u, 175u
    };
    std::unordered_map<uint32_t, PromotedArgbufDynInfo> promotable_argbuf_tp_loads_;
    std::unordered_map<uint32_t, uint32_t> promoted_load_slot_;
    std::unordered_map<uint32_t, bool> promoted_load_has_dyn_;
    std::unordered_map<uint32_t, uint8_t> promoted_load_ssbo_mode_;
    std::unordered_map<uint32_t, uint32_t> folded_argbuf_dyn_geps_; // gep_vid -> rem_idx_vid (0 = pure dyn offset -> +0)
    std::unordered_map<uint64_t, uint32_t> promoted_argbuf_tp_slots_;
    std::unordered_map<uint32_t, size_t> promoted_argbuf_tp_binding_idx_;
    std::unordered_map<nir_def *, nir_def *> promoted_u8_txf_u32_;

    void eliminate_redundant_u8_txf_casts() {
        if (promoted_u8_txf_u32_.empty() || !b_.shader) return;
        nir_foreach_function_impl (impl, b_.shader) {
            bool progress = false;
            nir_builder ub = nir_builder_create(impl);
            auto find_promoted = [&](const nir_alu_src &asrc) -> nir_def * {
                if (asrc.swizzle[0] != 0u) return nullptr;
                auto it = promoted_u8_txf_u32_.find(asrc.src.ssa);
                return (it != promoted_u8_txf_u32_.end()) ? it->second : nullptr;
            };
            auto can_lift_u8 = [&](const nir_alu_src &asrc, nir_def *prom) -> bool {
                if (prom != nullptr) return true;
                return asrc.swizzle[0] == 0u && asrc.src.ssa->bit_size == 8u && nir_src_is_const(asrc.src);
            };
            auto lift_u8 = [&](nir_instr *before, const nir_alu_src &asrc, nir_def *prom) -> nir_def * {
                if (prom != nullptr) return prom;
                ub.cursor = nir_before_instr(before);
                return nir_imm_int(&ub, static_cast<uint32_t>(nir_src_as_uint(asrc.src) & 0xFFu));
            };
            nir_foreach_block (block, impl) {
                nir_foreach_instr_safe (instr, block) {
                    if (instr->type != nir_instr_type_alu) continue;
                    nir_alu_instr *alu = nir_instr_as_alu(instr);
                    if (alu->def.num_components != 1u) continue;
                    // Propagate known 0..255 u32 representation across 8-bit bitwise ops & bcsel
                    // (e.g. blue-noise `u8_txf ^ u8_txf` in SNL DeferredIlluminationPS), avoiding
                    // cov.u32u8 + 8-bit xor.b + and.b h(255) chains completely.
                    if (alu->def.bit_size == 8u &&
                        (alu->op == nir_op_ixor || alu->op == nir_op_iand || alu->op == nir_op_ior)) {
                        nir_def *p0 = find_promoted(alu->src[0]);
                        nir_def *p1 = find_promoted(alu->src[1]);
                        if ((p0 || p1) && can_lift_u8(alu->src[0], p0) && can_lift_u8(alu->src[1], p1)) {
                            nir_def *v0 = lift_u8(instr, alu->src[0], p0);
                            nir_def *v1 = lift_u8(instr, alu->src[1], p1);
                            ub.cursor = nir_before_instr(instr);
                            nir_def *r32 = (alu->op == nir_op_ixor)
                                               ? nir_ixor(&ub, v0, v1)
                                               : ((alu->op == nir_op_iand) ? nir_iand(&ub, v0, v1)
                                                                           : nir_ior(&ub, v0, v1));
                            promoted_u8_txf_u32_[&alu->def] = r32;
                            progress = true;
                        }
                        continue;
                    }
                    if (alu->def.bit_size == 8u && alu->op == nir_op_bcsel &&
                        alu->src[0].swizzle[0] == 0u) {
                        nir_def *p1 = find_promoted(alu->src[1]);
                        nir_def *p2 = find_promoted(alu->src[2]);
                        if ((p1 || p2) && can_lift_u8(alu->src[1], p1) && can_lift_u8(alu->src[2], p2)) {
                            nir_def *v1 = lift_u8(instr, alu->src[1], p1);
                            nir_def *v2 = lift_u8(instr, alu->src[2], p2);
                            ub.cursor = nir_before_instr(instr);
                            nir_def *r32 = nir_bcsel(&ub, alu->src[0].src.ssa, v1, v2);
                            promoted_u8_txf_u32_[&alu->def] = r32;
                            progress = true;
                        }
                        continue;
                    }
                    if (alu->op == nir_op_ieq || alu->op == nir_op_ine ||
                        alu->op == nir_op_ult || alu->op == nir_op_uge) {
                        if (alu->src[0].src.ssa->bit_size == 8u && alu->src[1].src.ssa->bit_size == 8u) {
                            nir_def *p0 = find_promoted(alu->src[0]);
                            nir_def *p1 = find_promoted(alu->src[1]);
                            if ((p0 || p1) && can_lift_u8(alu->src[0], p0) && can_lift_u8(alu->src[1], p1)) {
                                nir_def *v0 = lift_u8(instr, alu->src[0], p0);
                                nir_def *v1 = lift_u8(instr, alu->src[1], p1);
                                nir_src_rewrite(&alu->src[0].src, v0);
                                nir_src_rewrite(&alu->src[1].src, v1);
                                progress = true;
                            }
                        }
                        continue;
                    }
                    nir_def *u32_v = find_promoted(alu->src[0]);
                    if (!u32_v) continue;
                    if (alu->op == nir_op_u2u32) {
                        nir_def_rewrite_uses(&alu->def, u32_v);
                        nir_instr_remove(instr);
                        progress = true;
                    } else if (alu->op == nir_op_u2u16 || alu->op == nir_op_u2u64 ||
                               alu->op == nir_op_u2f32 || alu->op == nir_op_u2f16) {
                        nir_src_rewrite(&alu->src[0].src, u32_v);
                        progress = true;
                    }
                }
            }
            if (progress) {
                nir_progress(true, impl, nir_metadata_control_flow);
            }
        }
    }

    static bool disable_argbuf_tp_promote() {
        static const bool sOff = []() {
            const char *e1 = std::getenv("NM_AIR_DISABLE_ARGBUF_TP_PROMOTE");
            const char *e2 = std::getenv("NM_AIR_DISABLE_ARGBUF_UBO_PROMOTE");
            return (e1 && e1[0] != '\0' && e1[0] != '0') ||
                   (e2 && e2[0] != '\0' && e2[0] != '0');
        }();
        return sOff;
    }

    static bool disable_argbuf_tex_promote() {
        static const bool sOff = []() {
            const char *e = std::getenv("NM_AIR_DISABLE_ARGBUF_TEX_PROMOTE");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        return sOff;
    }

    static bool disable_as1_ubo_promote() {
        static const bool sOff = []() {
            const char *e = std::getenv("NM_AIR_DISABLE_AS1_UBO_PROMOTE");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        return sOff;
    }

    static bool disable_fs_dyn_as1_ubo() {
        static const bool sOff = []() {
            const char *e = std::getenv("NM_AIR_DISABLE_FS_DYN_AS1_UBO");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        return sOff;
    }

    static bool allow_ssbo_dyn_fold() {
        static const bool sOn = []() {
            const char *e = std::getenv("NM_AIR_ALLOW_SSBO_DYN_FOLD");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        return sOn;
    }

    static bool disable_as1_ssbo_promote() {
        static const bool sOff = []() {
            const char *e = std::getenv("NM_AIR_DISABLE_AS1_SSBO_PROMOTE");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        return sOff;
    }

    static bool disable_as1_u8_texbuf() {
        static const bool sOff = []() {
            const char *en = std::getenv("NM_AIR_ENABLE_AS1_U8_TEXBUF");
            if (en && en[0] != '\0' && en[0] != '0') return false;
            const char *e = std::getenv("NM_AIR_DISABLE_AS1_U8_TEXBUF");
            if (e && e[0] == '0' && e[1] == '\0') return false;
            // v338 default: route read-only u8 as=1 tables (e.g. SNL blue-noise/Sobol LUTs)
            // through FMT6_16_UINT SSBO (`isam.v`) instead of FMT6_8_UINT texbuf (`isam.1d`),
            // eliminating 72 `alias.tex` ops and enabling known-bits + CSE 2x fetch merging.
            return true;
        }();
        return sOff;
    }

    static bool disable_devwr_ro_ssbo() {
        static const bool sOff = []() {
            const char *e = std::getenv("NM_AIR_DISABLE_DEVWR_RO_SSBO");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        return sOff;
    }

    static uint32_t fs_as1_max_tex_ops() {
        static const uint32_t sLim = []() -> uint32_t {
            const char *e = std::getenv("NM_AIR_AS1_FS_MAX_TEX_OPS");
            if (!e || !e[0]) return 0u;
            const long v = std::strtol(e, nullptr, 10);
            return (v < 0) ? 0u : static_cast<uint32_t>(v);
        }();
        return sLim;
    }

    static bool argbuf_ubo_no_sub32() {
        static const bool sNoSub32 = []() {
            const char *e = std::getenv("NM_AIR_UBO_PROMOTE_NO_SUB32");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        return sNoSub32;
    }

    static bool log_argbuf_ubo() {
        static const bool sLog = []() {
            const char *e = std::getenv("NM_LOG_ARGBUF_UBO");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        return sLog;
    }

    static bool log_argbuf_ubo_verbose() {
        static const bool sVerbose = []() {
            const char *e = std::getenv("NM_LOG_ARGBUF_UBO");
            return e && e[0] >= '2';
        }();
        return sVerbose;
    }

    static bool disable_direct_st6_ubo() {
        static const bool sOff = []() {
            const char *e = std::getenv("NM_AIR_DISABLE_DIRECT_UBO");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        return sOff;
    }

    bool can_use_direct_st6_ubo() const {
        if (in_static_init_ || !opts_.bindless || disable_direct_st6_ubo()) {
            return false;
        }
        if (entry_.stage == AirStage::Vertex) {
            return true;
        }
        if (entry_.stage == AirStage::Fragment) {
            return opts_.fs_desc_set_1;
        }
        return false;
    }

    uint32_t alloc_direct_st6_ubo_idx() {
        if (!can_use_direct_st6_ubo() || next_direct_ubo_idx_ >= NM_AIR_MAX_DIRECT_UBOS) {
            return UINT32_MAX;
        }
        const uint32_t idx = next_direct_ubo_idx_++;
        b_.shader->info.num_ubos = std::max(b_.shader->info.num_ubos, static_cast<uint8_t>(idx + 1u));
        return idx;
    }

    static bool disable_compact_slots() {
        static const bool sOff = []() {
            const char *e = std::getenv("NM_AIR_DISABLE_COMPACT_SLOTS");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        return sOff;
    }

    bool can_compact_bindless_slots() const {
        if (in_static_init_ || !opts_.bindless || disable_compact_slots()) {
            return false;
        }
        if (!opts_.tier2_argbuf) {
            for (const auto &a : entry_.inputs) {
                if (a.kind == AirArgKind::ArgumentBuffer) return false;
            }
        }
        return (entry_.stage == AirStage::Compute) || opts_.fs_desc_set_1;
    }

    void reset_compact_slot_allocator(bool enable) {
        compact_slots_enabled_ = enable;
        std::memset(compact_slot_used_, 0, sizeof(compact_slot_used_));
        compact_sampler_reserve_mask_lo16_ = 0u;
        compact_tex_reserve_mask_lo16_ = 0u;
        for (uint32_t s = 0u; s < 16u; ++s) {
            compact_direct_samp_slot_[s] = 160u + s;
        }
        // Always reserve slot 31 (internal buffer VA table) and 192..199 (FB_FETCH range).
        mark_compact_slot_used(31u);
        for (uint32_t s = 192u; s < 200u; ++s) {
            mark_compact_slot_used(s);
        }
    }

    void mark_compact_slot_used(uint32_t slot) {
        if (slot < 256u) {
            compact_slot_used_[slot >> 6u] |= (1ULL << (slot & 63u));
        }
    }

    bool is_compact_slot_used(uint32_t slot) const {
        return (slot < 256u) && ((compact_slot_used_[slot >> 6u] & (1ULL << (slot & 63u))) != 0ULL);
    }

    uint32_t alloc_compact_slot_range(uint32_t lo, uint32_t hi, uint32_t skip_lo16_mask = 0u) {
        for (uint32_t s = lo; s <= hi; ++s) {
            if (s < 16u && (((skip_lo16_mask >> s) & 1u) != 0u)) continue;
            if (!is_compact_slot_used(s)) {
                mark_compact_slot_used(s);
                return s;
            }
        }
        return UINT32_MAX;
    }

    // Priority allocator for Adreno 7xx CAT5_BINDLESS_IMM (tex_idx < 16 && samp_idx < 16 -> zero mova1!).
    // priority: 2 = sampler (highest: shared across many sam ops), 1 = texture, 0 = isam buffer (u8/ssbo).
    uint32_t alloc_compact_cat5_slot(int priority) {
        if (priority >= 2 && compact_sampler_reserve_mask_lo16_ != 0u) {
            const uint32_t bit = static_cast<uint32_t>(__builtin_ctz(compact_sampler_reserve_mask_lo16_));
            compact_sampler_reserve_mask_lo16_ &= ~(1u << bit);
            if (!is_compact_slot_used(bit)) {
                mark_compact_slot_used(bit);
                return bit;
            }
        }
        if (priority == 1 && compact_tex_reserve_mask_lo16_ != 0u) {
            const uint32_t bit = static_cast<uint32_t>(__builtin_ctz(compact_tex_reserve_mask_lo16_));
            compact_tex_reserve_mask_lo16_ &= ~(1u << bit);
            if (!is_compact_slot_used(bit)) {
                mark_compact_slot_used(bit);
                return bit;
            }
        }
        const uint32_t skip = (priority >= 2)
            ? 0u
            : ((priority == 1)
                   ? compact_sampler_reserve_mask_lo16_
                   : (compact_sampler_reserve_mask_lo16_ | compact_tex_reserve_mask_lo16_));
        uint32_t s = alloc_compact_slot_range(0u, 15u, skip);
        if (s != UINT32_MAX) return s;
        s = alloc_compact_slot_range(16u, 30u);
        if (s != UINT32_MAX) return s;
        s = alloc_compact_slot_range(32u, 159u);
        if (s != UINT32_MAX) return s;
        s = alloc_compact_slot_range(160u, 191u);
        if (s != UINT32_MAX) return s;
        return alloc_compact_slot_range(200u, 231u);
    }

    // Non-Cat5 descriptors (UBOs via ldc.imm and LSU ldib support 8-bit imm 0..255 with zero mova1):
    // allocate from 16..30 first so 0..15 stays available for Cat5 samplers/textures/isam!
    uint32_t alloc_compact_non_cat5_slot() {
        uint32_t s = alloc_compact_slot_range(16u, 30u);
        if (s != UINT32_MAX) return s;
        s = alloc_compact_slot_range(32u, 159u);
        if (s != UINT32_MAX) return s;
        s = alloc_compact_slot_range(200u, 231u);
        if (s != UINT32_MAX) return s;
        return alloc_compact_slot_range(0u, 15u,
                                        compact_sampler_reserve_mask_lo16_ | compact_tex_reserve_mask_lo16_);
    }

    bool can_promote_argbuf_tp_in_stage() const {
        // Enable across all stages (VS, Binning VS, FS, CS). Normal VS and Binning VS run the exact
        // same lower_air_to_nir pass over identical AIR, so they assign identical descriptor slots 200..231!
        if (in_static_init_ || !opts_.bindless || !opts_.tier2_argbuf ||
            disable_argbuf_tp_promote()) {
            return false;
        }
        if (entry_.stage == AirStage::Fragment && !opts_.fs_desc_set_1) {
            return false;
        }
        return true;
    }

    uint32_t get_or_alloc_argbuf_tp_slot(uint32_t argbuf_metal_index,
                                         uint32_t field_byte_off,
                                         uint32_t ptr_addr_space,
                                         uint8_t dyn_buf_idx = 0xFFu,
                                         uint16_t dyn_byte_off = 0u,
                                         uint32_t max_bytes = 0u,
                                         uint8_t ssbo_mode = 0u) {
        const bool is_tex_or_smp = (ssbo_mode == 4u || ssbo_mode == 5u);
        if (argbuf_metal_index >= 31u || field_byte_off > 0xFFFFu ||
            (!is_tex_or_smp && ptr_addr_space != 1u && ptr_addr_space != 2u)) return UINT32_MAX;
        const bool has_dyn = (!is_tex_or_smp && dyn_buf_idx < 31u);
        const uint64_t key =
            (static_cast<uint64_t>(argbuf_metal_index) << 48) |
            (static_cast<uint64_t>(field_byte_off & 0xFFFFu) << 32) |
            (static_cast<uint64_t>(ssbo_mode & 7u) << 25) |
            (has_dyn ? ((1ULL << 24) | (static_cast<uint64_t>(dyn_buf_idx) << 16) | dyn_byte_off) : 0ULL);
        if (auto it = promoted_argbuf_tp_slots_.find(key); it != promoted_argbuf_tp_slots_.end()) {
            if (ssbo_mode == 0u) {
                if (auto bi = promoted_argbuf_tp_binding_idx_.find(it->second);
                    bi != promoted_argbuf_tp_binding_idx_.end() && bi->second < meta_.bindings.size()) {
                    uint32_t &cur_max = meta_.bindings[bi->second].tex_dim;
                    if (cur_max == 0u || max_bytes == 0u) cur_max = 0u;
                    else if (max_bytes > cur_max) cur_max = max_bytes;
                }
            }
            return it->second;
        }
        if (ssbo_mode == 0u && can_use_direct_st6_ubo()) {
            const uint32_t ubo_idx = alloc_direct_st6_ubo_idx();
            if (ubo_idx < NM_AIR_MAX_DIRECT_UBOS) {
                const uint32_t encoded_slot = 0x80000000u | ubo_idx;
                promoted_argbuf_tp_slots_[key] = encoded_slot;
                const uint64_t bkey =
                    (static_cast<uint64_t>(NM_AIR_BIND_ARGBUF_TP_PTR) << 32) |
                    (static_cast<uint64_t>(NM_AIR_DIRECT_UBO_DESC_SET) << 24) | ubo_idx;
                if (recorded_bindings_.insert(bkey).second) {
                    NmAirBinding b{};
                    b.kind = NM_AIR_BIND_ARGBUF_TP_PTR;
                    b.metal_index = argbuf_metal_index;
                    b.desc_set = NM_AIR_DIRECT_UBO_DESC_SET;
                    b.desc_slot = ubo_idx;
                    b.access = NM_AIR_ACCESS_READ;
                    b.address_space = 2u;
                    b.tex_dim = max_bytes;
                    b.type_size = field_byte_off;
                    b.buffer_size = has_dyn
                        ? ((1u << 24u) | (static_cast<uint32_t>(dyn_buf_idx) << 16u) | static_cast<uint32_t>(dyn_byte_off))
                        : 0u;
                    if (has_dyn) {
                        std::snprintf(b.name, sizeof(b.name), "__nm_st6_ab_%u_%u_d%u_%u",
                                      argbuf_metal_index, field_byte_off, static_cast<unsigned>(dyn_buf_idx),
                                      static_cast<unsigned>(dyn_byte_off));
                    } else {
                        std::snprintf(b.name, sizeof(b.name), "__nm_st6_ab_%u_%u", argbuf_metal_index, field_byte_off);
                    }
                    promoted_argbuf_tp_binding_idx_[encoded_slot] = meta_.bindings.size();
                    meta_.bindings.push_back(b);
                    if (log_argbuf_ubo()) {
                        std::fprintf(stderr, "[NM-AIR-ST6UBO] fn=%s stg=%u ubo=%u ab=%u+%u dyn=%d(%u+%u) maxB=%u\n",
                                     entry_.func_name.c_str(), static_cast<unsigned>(entry_.stage), ubo_idx,
                                     argbuf_metal_index, field_byte_off, has_dyn ? 1 : 0,
                                     static_cast<unsigned>(dyn_buf_idx), static_cast<unsigned>(dyn_byte_off),
                                     max_bytes);
                    }
                }
                return encoded_slot;
            }
        }
        if (promoted_argbuf_bindless_count_ >= 96u) return UINT32_MAX;
        uint32_t desc_slot = UINT32_MAX;
        if (compact_slots_enabled_) {
            if (ssbo_mode == 5u) {
                desc_slot = alloc_compact_cat5_slot(2);
            } else if (ssbo_mode == 4u) {
                desc_slot = alloc_compact_cat5_slot(1);
            } else if (ssbo_mode == 2u || ssbo_mode == 1u) {
                desc_slot = alloc_compact_cat5_slot(0);
            } else {
                desc_slot = alloc_compact_non_cat5_slot();
            }
            if (desc_slot == UINT32_MAX || desc_slot >= 232u) return UINT32_MAX;
        } else {
            const uint32_t idx = promoted_argbuf_bindless_count_;
            desc_slot = argbuf_ubo_slot_base_ + idx;
            if (argbuf_ubo_slot_base_ < 160u && desc_slot >= 160u) {
                desc_slot = 200u + (desc_slot - 160u);
            }
            if (desc_slot < 32u || (desc_slot >= 160u && desc_slot < 200u) || desc_slot >= 232u) return UINT32_MAX;
        }
        ++promoted_argbuf_bindless_count_;
        promoted_argbuf_tp_slots_[key] = desc_slot;
        const uint64_t bkey =
            (static_cast<uint64_t>(NM_AIR_BIND_ARGBUF_TP_PTR) << 32) |
            (static_cast<uint64_t>(stage_desc_set() & 0xFFu) << 24) | desc_slot;
        if (recorded_bindings_.insert(bkey).second) {
            NmAirBinding b{};
            b.kind = NM_AIR_BIND_ARGBUF_TP_PTR;
            b.metal_index = argbuf_metal_index;
            b.desc_set = stage_desc_set();
            b.desc_slot = desc_slot;
            b.access = NM_AIR_ACCESS_READ;
            b.address_space = (ssbo_mode == 4u) ? 20u
                            : ((ssbo_mode == 5u) ? 21u
                            : ((ssbo_mode == 2u) ? 11u
                            : ((ssbo_mode == 1u || ssbo_mode == 3u) ? 1u : 2u)));
            b.tex_dim = (ssbo_mode != 0u) ? 0u : max_bytes;
            b.type_size = field_byte_off;
            b.buffer_size = has_dyn
                ? ((1u << 24u) | (static_cast<uint32_t>(dyn_buf_idx) << 16u) | static_cast<uint32_t>(dyn_byte_off))
                : 0u;
            const char *pfx = (ssbo_mode == 4u) ? "__nm_ab_tex_"
                            : ((ssbo_mode == 5u) ? "__nm_ab_smp_"
                            : ((ssbo_mode == 2u) ? "__nm_ab_u8_"
                            : ((ssbo_mode == 3u) ? "__nm_ab_lsu_"
                            : ((ssbo_mode == 1u) ? "__nm_ab_ssbo_" : "__nm_ab_ubo_"))));
            if (has_dyn) {
                std::snprintf(b.name, sizeof(b.name), "%s%u_%u_d%u_%u",
                              pfx, argbuf_metal_index, field_byte_off, static_cast<unsigned>(dyn_buf_idx),
                              static_cast<unsigned>(dyn_byte_off));
            } else {
                std::snprintf(b.name, sizeof(b.name), "%s%u_%u", pfx, argbuf_metal_index, field_byte_off);
            }
            promoted_argbuf_tp_binding_idx_[desc_slot] = meta_.bindings.size();
            meta_.bindings.push_back(b);
            if (log_argbuf_ubo()) {
                std::fprintf(stderr, "[NM-AIR-UBO] fn=%s stg=%u slot=%u ab=%u+%u dyn=%d(%u+%u) ssbo=%u maxB=%u\n",
                             entry_.func_name.c_str(), static_cast<unsigned>(entry_.stage), desc_slot,
                             argbuf_metal_index, field_byte_off, has_dyn ? 1 : 0,
                             static_cast<unsigned>(dyn_buf_idx), static_cast<unsigned>(dyn_byte_off),
                             static_cast<unsigned>(ssbo_mode), (ssbo_mode != 0u) ? 0u : max_bytes);
            }
        }
        return desc_slot;
    }

    void analyze_promotable_argbuf_tp_loads(const AirFunction &fn,
                                            const std::unordered_map<uint32_t, AirVal> &vals,
                                            bool is_entry) {
        promotable_argbuf_tp_loads_.clear();
        cfg_ro_direct_dev_mask_ = 0u;
        promoted_load_slot_.clear();
        promoted_load_has_dyn_.clear();
        promoted_load_ssbo_mode_.clear();
        folded_argbuf_dyn_geps_.clear();
        if (is_entry) {
            // Place promoted ArgBuf UBO descriptors in the lowest unused texture slots (32..63 when
            // no direct textures are bound, as in Tier-2 shaders!) so descriptor slices stay <= 2.5 KiB
            // (<= 4 KiB lock-free arena fast path) instead of 12.86 KiB at slots 200..231!
            bool has_direct_tex = false;
            uint32_t max_direct_tex_slot = 31u;
            for (const auto &[vid, av] : vals) {
                (void)vid;
                if (!av.is_ptr || av.ptr.kind != PtrKind::Texture) continue;
                has_direct_tex = true;
                if (av.ptr.is_resource_array_ptr) {
                    max_direct_tex_slot = 159u;
                    break;
                }
                if (av.ptr.desc_slot >= 32u && av.ptr.desc_slot < 160u &&
                    av.ptr.desc_slot > max_direct_tex_slot) {
                    max_direct_tex_slot = av.ptr.desc_slot;
                }
            }
            if (!has_direct_tex) {
                argbuf_ubo_slot_base_ = 32u;
            } else if (max_direct_tex_slot + 1u < 160u) {
                argbuf_ubo_slot_base_ = max_direct_tex_slot + 1u;
            } else {
                argbuf_ubo_slot_base_ = 200u;
            }
        }
        if (!can_promote_argbuf_tp_in_stage() || fn.blocks.empty()) return;

        // Collect read-only stage buffer parameters (constant as=2 AND read-only device as=1,
        // e.g. MoltenVK `device const uint* spvDynamicOffsets [[buffer(19)]]`) so dynamic UBO offsets
        // `gep i8, %ab_ptr, (zext/sext)? (load i32, dyn_buf[k])` can be folded into the commit-time
        // A6XX_UBO_0/1 descriptor base VA (`base_va + dyn_off`)!
        std::unordered_map<uint32_t, uint8_t> ro_const_buf_params;
        for (const auto &[vid, av] : vals) {
            if (!av.is_ptr || av.ptr.metal_index >= 31u) continue;
            if (av.ptr.kind != PtrKind::ConstantBuffer && av.ptr.kind != PtrKind::DeviceBuffer) continue;
            const bool is_as2_buf = (av.ptr.address_space == 2u);
            const bool is_ro_as1_buf =
                (av.ptr.address_space == 1u && !(av.ptr.access & NM_AIR_ACCESS_WRITE) &&
                 (!module_has_device_writes_ || av.ptr.argbuf_name == "spvDynamicOffsets"));
            if (is_as2_buf || is_ro_as1_buf) {
                ro_const_buf_params[vid] = static_cast<uint8_t>(av.ptr.metal_index);
            }
        }

        auto match_pure_dyn_load = [&](uint32_t vid, uint8_t &out_buf, uint16_t &out_off) -> bool {
            uint32_t cur = vid;
            uint64_t extra_lane_off = 0ULL;
            bool have_lane = false;
            for (int depth = 0; depth < 6; ++depth) {
                const AirInst *ci = fn.get_inst(cur);
                if (!ci) return false;
                if (ci->kind == InstKind::Cast && !ci->operands.empty() &&
                    (ci->opcode == 1u || ci->opcode == 2u || ci->opcode == 11u || ci->opcode == 0xFFFFu)) {
                    cur = ci->operands[0];
                    continue;
                }
                if (!have_lane && ci->kind == InstKind::ExtractElement && ci->operands.size() >= 2u) {
                    const AirConstant *lc = cur_mod_->lookup_constant(&fn, ci->operands[1]);
                    uint64_t lane = 0ULL;
                    if (lc && lc->kind == ValueKind::ConstNull) {
                        lane = 0ULL;
                    } else if (lc && lc->kind == ValueKind::ConstInt && lc->int_val >= 0 && lc->int_val < 16) {
                        lane = static_cast<uint64_t>(lc->int_val);
                    } else {
                        return false;
                    }
                    extra_lane_off = lane * 4ULL;
                    have_lane = true;
                    cur = ci->operands[0];
                    continue;
                }
                if (ci->kind == InstKind::Load && !ci->operands.empty() && ci->type_id < cur_mod_->types.size()) {
                    const AirType &t = cur_mod_->types[ci->type_id];
                    if (have_lane) {
                        if (t.kind != TypeKind::Vector || t.elem_type >= cur_mod_->types.size()) return false;
                        const AirType &et = cur_mod_->types[t.elem_type];
                        if (et.kind != TypeKind::Integer || et.bit_width != 32u) return false;
                    } else {
                        if (t.kind != TypeKind::Integer || t.bit_width != 32u) return false;
                    }
                    uint64_t bo = 0;
                    bool is_const = false;
                    uint32_t root = 0;
                    trace_const_ptr_chain(fn, ci->operands[0], 0u, bo, is_const, root);
                    const uint64_t total_bo = bo + extra_lane_off;
                    if (!is_const || total_bo > 0xFFFFu || (total_bo & 3u) != 0u) return false;
                    auto pit = ro_const_buf_params.find(root);
                    if (pit == ro_const_buf_params.end()) return false;
                    out_buf = pit->second;
                    out_off = static_cast<uint16_t>(total_bo);
                    return true;
                }
                return false;
            }
            return false;
        };

        // Match either pure `%dyn` (rem=0) or `add/or(%dyn, %rem)` (including inside zext/sext) on a byte GEP.
        auto match_dyn_gep_index = [&](uint32_t idx_vid, uint8_t &out_buf, uint16_t &out_off,
                                       uint32_t &out_rem_vid) -> bool {
            out_rem_vid = 0u;
            if (match_pure_dyn_load(idx_vid, out_buf, out_off)) {
                return true;
            }
            uint32_t cur = idx_vid;
            const AirInst *ci = fn.get_inst(cur);
            if (ci && ci->kind == InstKind::Cast && !ci->operands.empty() &&
                (ci->opcode == 1u || ci->opcode == 2u || ci->opcode == 0xFFFFu)) {
                cur = ci->operands[0];
                ci = fn.get_inst(cur);
            }
            if (!ci || ci->kind != InstKind::BinOp || ci->operands.size() < 2u || is_fp_type(ci->type_id)) {
                return false;
            }
            if (ci->opcode != 0u && ci->opcode != 11u) return false; // iadd (0) or ior (11)
            for (int side = 0; side < 2; ++side) {
                const uint32_t a = ci->operands[side];
                const uint32_t b = ci->operands[1 - side];
                if (match_pure_dyn_load(a, out_buf, out_off)) {
                    if (ci->opcode == 11u) {
                        // Only fold `ior %dyn, small_const` (Vulkan 256B-aligned dynamic offset + small field offset).
                        const AirConstant *bc = cur_mod_->lookup_constant(&fn, b);
                        if (!bc || bc->kind != ValueKind::ConstInt || bc->int_val < 0 || bc->int_val >= 256) {
                            continue;
                        }
                    }
                    out_rem_vid = b;
                    return true;
                }
            }
            return false;
        };

        std::unordered_map<uint32_t, std::vector<const AirInst *>> uses;
        for (const auto &bb : fn.blocks) {
            for (const auto &inst : bb.insts) {
                for (uint32_t op : inst.operands) {
                    if (op != 0u) uses[op].push_back(&inst);
                }
                for (const auto &inc : inst.phi) {
                    if (inc.val_id != 0u) uses[inc.val_id].push_back(&inst);
                }
            }
        }

        const bool no_sub32 = argbuf_ubo_no_sub32();
        const bool vlog = log_argbuf_ubo_verbose();
        if (vlog && is_entry) {
            std::fprintf(stderr, "[NM-AIR-UBO-FN] fn=%s stg=%u bbs=%zu mod_dev_wr=%d ro_bufs=%zu:",
                         entry_.func_name.c_str(), static_cast<unsigned>(entry_.stage),
                         fn.blocks.size(), module_has_device_writes_ ? 1 : 0,
                         ro_const_buf_params.size());
            for (const auto &[pvid, pmi] : ro_const_buf_params) {
                std::fprintf(stderr, " %u(b%u)", pvid, static_cast<unsigned>(pmi));
            }
            std::fprintf(stderr, "\n");
        }
        // Count static texture ops in Fragment shaders: on Adreno 750, TP-saturated deferred
        // fragment shaders (e.g. DeferredIlluminationPS with 30+ texture ops -> 90M dynamic
        // tex/frame) suffer TP port contention and L1 eviction when dynamic-index as=1 lookup
        // tables (blue-noise/light-lists) are moved off LSU (ldg) onto TP (isam). Keep those
        // on LSU so LSU executes in parallel with TP, while promoting Compute/VS and low-TP FS!
        uint32_t fn_tex_ops = 0u;
        const uint32_t fs_tp_cap = fs_as1_max_tex_ops();
        if (entry_.stage == AirStage::Fragment && fs_tp_cap > 0u) {
            for (const auto &bb : fn.blocks) {
                for (const auto &mi : bb.insts) {
                    if (mi.kind != InstKind::Call) continue;
                    const AirFunction *cf = cur_mod_->lookup_function(mi.callee_val_id);
                    if (!cf || !cf->is_declaration) continue;
                    const std::string &cn = cf->name;
                    if (starts_with(cn, "air.sample_texture_") ||
                        starts_with(cn, "air.sample_depth_") ||
                        starts_with(cn, "air.sample_compare_") ||
                        starts_with(cn, "air.read_texture_") ||
                        starts_with(cn, "air.read_depth_") ||
                        starts_with(cn, "air.gather_")) {
                        ++fn_tex_ops;
                    }
                }
            }
        }
        const bool fs_tp_saturated =
            (entry_.stage == AirStage::Fragment && fs_tp_cap > 0u && fn_tex_ops >= fs_tp_cap);

        // Per-pointer CFG write-reachability analysis for shaders with device writes (e.g. Skin /
        // ComputeTriangleNormals): allows promoting strictly read-only input `as=1` argbuf pointers
        // to bindless TPL1 SSBO (`isam.v`) when NO device write in `fn` can reach ANY load through
        // that pointer (neither earlier in the same block nor via any CFG/loop path) and no write
        // targets the same argbuf field slot.
        struct DevWriteSite {
            uint32_t bb = 0u;
            uint32_t idx = 0u;
            bool has_ab_src = false;
            uint32_t ab_root = 0u;
            uint64_t ab_bo = 0ULL;
        };
        const bool can_check_devwr_ro =
            module_has_device_writes_ && !disable_as1_ssbo_promote() && !disable_devwr_ro_ssbo() &&
            fn.blocks.size() > 0u && fn.blocks.size() <= 64u;
        std::unordered_map<const AirInst *, std::pair<uint32_t, uint32_t>> inst_pos;
        uint64_t cfg_reach_mask[64]{};
        std::vector<DevWriteSite> dev_writes;
        if (can_check_devwr_ro) {
            const uint32_t nbb = static_cast<uint32_t>(fn.blocks.size());
            for (uint32_t bi = 0u; bi < nbb; ++bi) {
                const auto &bb = fn.blocks[bi];
                for (uint32_t ii = 0u; ii < bb.insts.size(); ++ii) {
                    const AirInst &mi = bb.insts[ii];
                    inst_pos[&mi] = {bi, ii};
                    bool is_dw = false;
                    uint32_t ptr_op = 0u;
                    if (mi.kind == InstKind::AtomicRmw || mi.kind == InstKind::CmpXchg) {
                        is_dw = true;
                        if (!mi.operands.empty()) ptr_op = mi.operands[0];
                    } else if (mi.kind == InstKind::Store && !mi.operands.empty()) {
                        ptr_op = mi.operands[0];
                        uint32_t ptid = 0u;
                        if (const AirValueRef *vr = cur_mod_->lookup_value(&fn, ptr_op)) ptid = vr->type_id;
                        if (ptid < cur_mod_->types.size() && cur_mod_->types[ptid].kind == TypeKind::Pointer) {
                            if (cur_mod_->types[ptid].addr_space == 1u) is_dw = true;
                        } else {
                            is_dw = true;
                        }
                    } else if (mi.kind == InstKind::Call) {
                        const AirFunction *cf = cur_mod_->lookup_function(mi.callee_val_id);
                        if (cf) {
                            if (!cf->is_declaration) {
                                is_dw = true;
                            } else if (cf->name.find("atomic") != std::string::npos ||
                                       starts_with(cf->name, "llvm.memcpy") ||
                                       starts_with(cf->name, "llvm.memmove") ||
                                       starts_with(cf->name, "llvm.memset")) {
                                bool is_dev_intr = (cf->name.find("atomic") != std::string::npos);
                                if (!is_dev_intr && !mi.operands.empty()) {
                                    if (const AirValueRef *vr = cur_mod_->lookup_value(&fn, mi.operands[0])) {
                                        if (vr->type_id < cur_mod_->types.size() &&
                                            cur_mod_->types[vr->type_id].kind == TypeKind::Pointer &&
                                            cur_mod_->types[vr->type_id].addr_space == 1u) {
                                            is_dev_intr = true;
                                        }
                                    }
                                }
                                if (is_dev_intr) is_dw = true;
                            }
                        }
                    }
                    if (is_dw) {
                        DevWriteSite ws{};
                        ws.bb = bi;
                        ws.idx = ii;
                        // Trace written pointer back through Gep/Cast to see if it originated from an argbuf slot.
                        uint32_t cur_p = ptr_op;
                        for (int d = 0; d < 16 && cur_p != 0u; ++d) {
                            const AirInst *pi = fn.get_inst(cur_p);
                            if (!pi || pi->operands.empty()) break;
                            if (pi->kind == InstKind::Gep || pi->kind == InstKind::Cast) {
                                cur_p = pi->operands[0];
                                continue;
                            }
                            if (pi->kind == InstKind::Load) {
                                uint64_t wbo = 0ULL;
                                bool wconst = false;
                                uint32_t wroot = 0u;
                                trace_const_ptr_chain(fn, pi->operands[0], 0u, wbo, wconst, wroot);
                                if (wconst) {
                                    ws.has_ab_src = true;
                                    ws.ab_root = wroot;
                                    ws.ab_bo = wbo;
                                }
                            }
                            break;
                        }
                        dev_writes.push_back(ws);
                    }
                }
                if (!bb.insts.empty()) {
                    const auto &term = bb.insts.back();
                    if (term.kind == InstKind::Br) {
                        if (term.br_true_bb < nbb) cfg_reach_mask[bi] |= (1ULL << term.br_true_bb);
                        if (term.br_is_cond && term.br_false_bb < nbb) cfg_reach_mask[bi] |= (1ULL << term.br_false_bb);
                    } else if (term.kind == InstKind::Switch) {
                        if (term.br_false_bb < nbb) cfg_reach_mask[bi] |= (1ULL << term.br_false_bb);
                        for (const auto &sc : term.sw_cases) {
                            if (sc.bb_idx < nbb) cfg_reach_mask[bi] |= (1ULL << sc.bb_idx);
                        }
                    }
                }
            }
            // Floyd-Warshall transitive closure over non-empty CFG paths (bit j set iff bi ->+ j).
            for (uint32_t k = 0u; k < nbb; ++k) {
                const uint64_t kbit = (1ULL << k);
                const uint64_t kmask = cfg_reach_mask[k];
                for (uint32_t bi = 0u; bi < nbb; ++bi) {
                    if (cfg_reach_mask[bi] & kbit) cfg_reach_mask[bi] |= kmask;
                }
            }
            // CFG-safe read-only direct `device` (as=1) Metal [[buffer(k)]] parameters:
            // When a shader has device writes (e.g. SNL culling/skinning compute shaders), any
            // direct `device` buffer parameter whose loads are NEVER reachable from ANY device
            // write/atomic (neither earlier in the same block nor via any CFG/loop path) cannot
            // observe any in-shader write even under aliasing, so its loads can safely set
            // ACCESS_CAN_REORDER and use Adreno 750's 32 KiB/SP TP L1 cache (`isam.v`) instead of
            // uncached LSU `ldib`.
            static const bool s_no_dir_ro = []() {
                const char *e = std::getenv("NM_AIR_NO_DIR_RO");
                return e && e[0] != '\0' && e[0] != '0';
            }();
            if (!s_no_dir_ro)
            for (const auto &[pvid, av] : vals) {
                if (!av.is_ptr || av.ptr.kind != PtrKind::DeviceBuffer ||
                    av.ptr.address_space != 1u || av.ptr.metal_index >= 31u ||
                    av.ptr.is_promoted_tp_argbuf) {
                    continue;
                }
                bool ok_direct_ro = true;
                bool has_direct_load = false;
                std::vector<const AirInst *> direct_loads;
                std::unordered_set<uint32_t> dseen;
                std::vector<uint32_t> dwl;
                dseen.insert(pvid);
                dwl.push_back(pvid);
                for (size_t wi = 0u; wi < dwl.size() && ok_direct_ro; ++wi) {
                    const uint32_t cur_v = dwl[wi];
                    auto uit = uses.find(cur_v);
                    if (uit == uses.end()) continue;
                    for (const AirInst *ui : uit->second) {
                        if (!ui) continue;
                        if (ui->kind == InstKind::Gep || ui->kind == InstKind::Cast) {
                            if (ui->value_id != 0u && dseen.insert(ui->value_id).second) {
                                dwl.push_back(ui->value_id);
                            }
                        } else if (ui->kind == InstKind::Select) {
                            if (ui->operands.size() >= 3u &&
                                (ui->operands[1] == cur_v || ui->operands[2] == cur_v)) {
                                if (ui->value_id != 0u && dseen.insert(ui->value_id).second) {
                                    dwl.push_back(ui->value_id);
                                }
                            } else {
                                ok_direct_ro = false;
                                break;
                            }
                        } else if (ui->kind == InstKind::Phi) {
                            if (ui->value_id != 0u && dseen.insert(ui->value_id).second) {
                                dwl.push_back(ui->value_id);
                            }
                        } else if (ui->kind == InstKind::Load) {
                            if (!ui->operands.empty() && ui->operands[0] == cur_v) {
                                has_direct_load = true;
                                direct_loads.push_back(ui);
                            } else {
                                ok_direct_ro = false;
                                break;
                            }
                        } else if (ui->kind == InstKind::Cmp) {
                            // Pointer null/equality check is read-only.
                            continue;
                        } else {
                            // Store, AtomicRmw, CmpXchg, Call, PtrToInt, etc. -> conservatively reject.
                            ok_direct_ro = false;
                            break;
                        }
                    }
                }
                if (!ok_direct_ro || !has_direct_load) continue;
                for (const AirInst *li : direct_loads) {
                    auto pit = inst_pos.find(li);
                    if (pit == inst_pos.end()) {
                        ok_direct_ro = false;
                        break;
                    }
                    const uint32_t bL = pit->second.first;
                    const uint32_t iL = pit->second.second;
                    for (const auto &ws : dev_writes) {
                        if (ws.bb == bL) {
                            if (ws.idx < iL || ((cfg_reach_mask[ws.bb] >> bL) & 1ULL)) {
                                ok_direct_ro = false;
                                break;
                            }
                        } else if ((cfg_reach_mask[ws.bb] >> bL) & 1ULL) {
                            ok_direct_ro = false;
                            break;
                        }
                    }
                    if (!ok_direct_ro) break;
                }
                if (ok_direct_ro) {
                    cfg_ro_direct_dev_mask_ |= (1u << av.ptr.metal_index);
                }
            }
        }
        for (const auto &bb : fn.blocks) {
            for (const auto &inst : bb.insts) {
                if (inst.kind != InstKind::Load || inst.value_id == 0u || inst.operands.empty()) continue;
                if (inst.type_id >= cur_mod_->types.size()) continue;
                const AirType &lt = cur_mod_->types[inst.type_id];
                if (lt.kind != TypeKind::Pointer) continue;
                // v322: Promote read-only opaque Texture/Sampler handles loaded at constant offset
                // from Tier-2 Argument Buffers directly into static per-stage bindless slots
                // (`base0`/`base1`), eliminating `s2en.uniform.base2`, `alias.tex` pairs, and
                // unlocking preamble TP descriptor prefetch + hardware FS initial texture prefetch!
                if (!lt.is_opaque_ptr && lt.elem_type < cur_mod_->types.size() &&
                    cur_mod_->types[lt.elem_type].kind == TypeKind::Opaque) {
                    if (!disable_argbuf_tex_promote()) {
                        const std::string &oname = cur_mod_->types[lt.elem_type].name;
                        const bool is_tex_type =
                            (oname.find("texture") != std::string::npos || oname.find("depth") != std::string::npos) &&
                            oname.find("visible_function_table") == std::string::npos &&
                            oname.find("intersection_function_table") == std::string::npos;
                        const bool is_smp_type = (!is_tex_type && oname.find("sampler") != std::string::npos);
                        if (is_tex_type || is_smp_type) {
                            auto is_ro_tex_intrinsic = [](const std::string &cn, bool for_tex, size_t arg_idx) -> bool {
                                if (for_tex) {
                                    if (arg_idx != 0u) return false;
                                    return starts_with(cn, "air.sample_texture_") ||
                                           starts_with(cn, "air.sample_depth_") ||
                                           starts_with(cn, "air.sample_compare_") ||
                                           starts_with(cn, "air.read_texture_") ||
                                           starts_with(cn, "air.read_depth_") ||
                                           starts_with(cn, "air.gather_") ||
                                           starts_with(cn, "air.get_width_") ||
                                           starts_with(cn, "air.get_height_") ||
                                           starts_with(cn, "air.get_depth_") ||
                                           starts_with(cn, "air.get_array_size_") ||
                                           starts_with(cn, "air.get_num_mip_levels_") ||
                                           starts_with(cn, "air.get_num_samples_") ||
                                           starts_with(cn, "air.calculate_clamped_lod_") ||
                                           starts_with(cn, "air.calculate_unclamped_lod_");
                                }
                                if (arg_idx != 1u) return false;
                                return starts_with(cn, "air.sample_texture_") ||
                                       starts_with(cn, "air.sample_depth_") ||
                                       starts_with(cn, "air.sample_compare_") ||
                                       starts_with(cn, "air.gather_") ||
                                       starts_with(cn, "air.calculate_clamped_lod_") ||
                                       starts_with(cn, "air.calculate_unclamped_lod_");
                            };
                            std::string rej_reason;
                            auto check_handle_uses = [&](auto &self, const AirFunction &cfn,
                                                         const std::unordered_map<uint32_t, std::vector<const AirInst *>> *use_map,
                                                         uint32_t root_vid, bool for_tex, int depth,
                                                         bool &saw_leaf) -> bool {
                                if (depth > 4) {
                                    if (vlog) rej_reason = "depth>4";
                                    return false;
                                }
                                std::unordered_map<uint32_t, std::vector<const AirInst *>> local_uses;
                                if (!use_map) {
                                    for (const auto &cbb : cfn.blocks) {
                                        for (const auto &ci : cbb.insts) {
                                            for (uint32_t op : ci.operands) {
                                                if (op != 0u) local_uses[op].push_back(&ci);
                                            }
                                            for (const auto &inc : ci.phi) {
                                                if (inc.val_id != 0u) local_uses[inc.val_id].push_back(&ci);
                                            }
                                        }
                                    }
                                    use_map = &local_uses;
                                }
                                std::vector<uint32_t> wl = {root_vid};
                                std::unordered_set<uint32_t> vis = {root_vid};
                                for (size_t wi = 0u; wi < wl.size(); ++wi) {
                                    const uint32_t v = wl[wi];
                                    auto uit = use_map->find(v);
                                    if (uit == use_map->end()) continue;
                                    for (const AirInst *u : uit->second) {
                                        if (!u) continue;
                                        if (u->kind == InstKind::Cast &&
                                            (u->opcode == 11u || u->opcode == 12u || u->opcode == 0xFFFFu) &&
                                            u->type_id < cur_mod_->types.size() &&
                                            cur_mod_->types[u->type_id].kind == TypeKind::Pointer) {
                                            if (u->value_id != 0u && vis.insert(u->value_id).second) {
                                                wl.push_back(u->value_id);
                                            }
                                            continue;
                                        }
                                        if (u->kind == InstKind::Call) {
                                            const AirFunction *callee = cur_mod_->lookup_function(u->callee_val_id);
                                            if (!callee) {
                                                if (vlog) rej_reason = "call_null_callee";
                                                return false;
                                            }
                                            if (callee->is_declaration) {
                                                bool matched_any = false;
                                                for (size_t ai = 0u; ai < u->operands.size(); ++ai) {
                                                    if (u->operands[ai] == v) {
                                                        if (!is_ro_tex_intrinsic(callee->name, for_tex, ai)) {
                                                            if (vlog) rej_reason = "decl:" + callee->name + "@a" + std::to_string(ai);
                                                            return false;
                                                        }
                                                        matched_any = true;
                                                        saw_leaf = true;
                                                    }
                                                }
                                                if (!matched_any) {
                                                    if (vlog) rej_reason = "decl_unmatched:" + callee->name;
                                                    return false;
                                                }
                                                continue;
                                            }
                                            // Internal helper function: recursively verify every parameter slot receiving `v`.
                                            if (callee->blocks.empty()) {
                                                if (vlog) rej_reason = "empty_callee:" + callee->name;
                                                return false;
                                            }
                                            for (size_t ai = 0u; ai < u->operands.size(); ++ai) {
                                                if (u->operands[ai] != v) continue;
                                                if (ai >= callee->arg_value_ids.size()) {
                                                    if (vlog) rej_reason = "arg_oob:" + callee->name;
                                                    return false;
                                                }
                                                if (!self(self, *callee, nullptr, callee->arg_value_ids[ai],
                                                          for_tex, depth + 1, saw_leaf)) {
                                                    return false;
                                                }
                                            }
                                            continue;
                                        }
                                        // Cmp (null check), Store, Select, Phi, PtrToInt, etc. -> keep on dynamic base2/3.
                                        if (vlog) {
                                            rej_reason = "inst_kind=" + std::to_string(static_cast<unsigned>(u->kind)) +
                                                         "_op=" + std::to_string(u->opcode);
                                        }
                                        return false;
                                    }
                                }
                                return true;
                            };
                            bool saw_leaf = false;
                            if (check_handle_uses(check_handle_uses, fn, &uses, inst.value_id,
                                                  is_tex_type, 0, saw_leaf) && saw_leaf) {
                                PromotedArgbufDynInfo pal{};
                                pal.ssbo_mode = is_tex_type ? 4u : 5u;
                                promotable_argbuf_tp_loads_[inst.value_id] = pal;
                            } else if (vlog) {
                                std::fprintf(stderr, "[NM-AIR-TEX-REJ] fn=%s v=%u type=%s saw_leaf=%d reason=%s\n",
                                             entry_.func_name.c_str(), inst.value_id, oname.c_str(),
                                             saw_leaf ? 1 : 0,
                                             rej_reason.empty() ? "no_leaf" : rej_reason.c_str());
                            }
                        }
                    }
                    continue;
                }
                // Promote read-only constant-space (addrspace 2 = Vulkan UNIFORM_BUFFER /
                // UNIFORM_BUFFER_DYNAMIC) pointers AND strictly read-only device-space (addrspace 1)
                // argbuf pointers to bindless UBO / SSBO / 1D R8_UINT descriptors.
                const bool is_as2 = (lt.addr_space == 2u);
                const bool is_ro_as1 =
                    (lt.addr_space == 1u && !module_has_device_writes_ &&
                     (!disable_as1_ubo_promote() || !disable_as1_ssbo_promote()));
                const bool is_devwr_ro_as1 =
                    (lt.addr_space == 1u && can_check_devwr_ro);
                if (!is_as2 && !is_ro_as1 && !is_devwr_ro_as1) {
                    if (vlog && (lt.addr_space == 1u || lt.addr_space == 2u)) {
                        std::fprintf(stderr, "[NM-AIR-UBO-REJ] fn=%s v=%u reason=as%u_devwr%d\n",
                                     entry_.func_name.c_str(), inst.value_id, lt.addr_space,
                                     module_has_device_writes_ ? 1 : 0);
                    }
                    continue;
                }

                // Step 1: Check whether all immediate non-Cast uses of `inst.value_id` are byte GEPs
                // adding the exact same `spvDynamicOffsets[k]` load (Pattern B).
                bool have_dyn = false;
                bool all_roots_dyn = true;
                bool saw_any_root_use = false;
                uint8_t dyn_buf = 0xFFu;
                uint16_t dyn_off = 0u;
                std::vector<std::pair<uint32_t, uint32_t>> cand_folded_geps;
                {
                    std::vector<uint32_t> rwork = {inst.value_id};
                    std::unordered_set<uint32_t> rvis = {inst.value_id};
                    for (size_t ri = 0; ri < rwork.size(); ++ri) {
                        auto uit = uses.find(rwork[ri]);
                        if (uit == uses.end()) continue;
                        for (const AirInst *u : uit->second) {
                            if (u->kind == InstKind::Cast &&
                                (u->opcode == 11u || u->opcode == 12u || u->opcode == 0xFFFFu) &&
                                u->type_id < cur_mod_->types.size() &&
                                cur_mod_->types[u->type_id].kind == TypeKind::Pointer) {
                                if (u->value_id != 0u && rvis.insert(u->value_id).second) {
                                    rwork.push_back(u->value_id);
                                }
                                continue;
                            }
                            saw_any_root_use = true;
                            uint8_t db = 0xFFu;
                            uint16_t doff = 0u;
                            uint32_t rem = 0u;
                            bool matched_this = false;
                            if (u->kind == InstKind::Gep &&
                                (u->operands.size() == 2u || u->operands.size() == 3u) &&
                                u->operands[0] == rwork[ri] && u->value_id != 0u) {
                                uint32_t ct_id = u->aux_type_id;
                                if (ct_id == 0u) {
                                    if (const AirValueRef *op0 = cur_mod_->lookup_value(&fn, u->operands[0]);
                                        op0 && op0->type_id < cur_mod_->types.size() &&
                                        cur_mod_->types[op0->type_id].kind == TypeKind::Pointer) {
                                        ct_id = cur_mod_->types[op0->type_id].elem_type;
                                    }
                                }
                                uint32_t dyn_idx_vid = 0u;
                                if (u->operands.size() == 2u && ct_id != 0u &&
                                    cur_mod_->type_size_bytes(ct_id) == 1u) {
                                    dyn_idx_vid = u->operands[1];
                                } else if (u->operands.size() == 3u && ct_id < cur_mod_->types.size() &&
                                           cur_mod_->types[ct_id].kind == TypeKind::Array &&
                                           cur_mod_->type_size_bytes(cur_mod_->types[ct_id].elem_type) == 1u) {
                                    const AirConstant *c1 = cur_mod_->lookup_constant(&fn, u->operands[1]);
                                    if (c1 && (c1->kind == ValueKind::ConstNull ||
                                               (c1->kind == ValueKind::ConstInt && c1->int_val == 0))) {
                                        dyn_idx_vid = u->operands[2];
                                    }
                                }
                                if (dyn_idx_vid != 0u &&
                                    match_dyn_gep_index(dyn_idx_vid, db, doff, rem)) {
                                    if (!have_dyn) {
                                        have_dyn = true;
                                        dyn_buf = db;
                                        dyn_off = doff;
                                        matched_this = true;
                                    } else if (dyn_buf == db && dyn_off == doff) {
                                        matched_this = true;
                                    }
                                }
                            }
                            if (matched_this) {
                                cand_folded_geps.push_back({u->value_id, rem});
                            } else {
                                all_roots_dyn = false;
                            }
                        }
                    }
                }
                // If some root GEPs added spvDynamicOffsets and others did not (or disagreed),
                // refuse promotion so we never partially fold or clip a dynamic ring buffer!
                if (have_dyn && !all_roots_dyn) {
                    if (vlog) {
                        std::fprintf(stderr, "[NM-AIR-UBO-REJ] fn=%s v=%u as=%u reason=mixed_dyn(b%u+%u)\n",
                                     entry_.func_name.c_str(), inst.value_id, lt.addr_space,
                                     static_cast<unsigned>(dyn_buf), static_cast<unsigned>(dyn_off));
                    }
                    continue;
                }
                const bool fold_dyn = have_dyn && all_roots_dyn && saw_any_root_use;

                // Step 2: Walk ALL transitive uses to guarantee strictly read-only Gep/Cast/Load usage
                // and compute exact max_const_end when all load offsets are compile-time constants
                // (used by runtime to minimally stage 4B/8B-aligned Metal constant sub-allocations).
                bool ok = true;
                bool has_load = false;
                bool all_loads_const = true;
                bool all_loads_u8_scalar = true;
                bool all_loads_ge32 = true;
                uint64_t max_const_end = 0ULL;
                std::vector<const AirInst *> reached_loads;
                const char *rej_reason = "no_load";
                uint32_t rej_kind = 0u, rej_opc = 0u, rej_opsz = 0u;
                std::unordered_map<uint32_t, uint32_t> cand_folded_map;
                if (fold_dyn) {
                    for (const auto &[gvid, rvid] : cand_folded_geps) {
                        cand_folded_map[gvid] = rvid;
                    }
                }
                std::unordered_map<uint32_t, std::pair<bool, uint64_t>> off_map;
                off_map[inst.value_id] = {true, 0ULL};
                std::vector<uint32_t> worklist;
                std::unordered_set<uint32_t> visited;
                worklist.push_back(inst.value_id);
                visited.insert(inst.value_id);
                for (size_t wi = 0; wi < worklist.size() && ok; ++wi) {
                    const uint32_t vid = worklist[wi];
                    const auto cur_off = off_map[vid];
                    auto uit = uses.find(vid);
                    if (uit == uses.end()) continue;
                    for (const AirInst *u : uit->second) {
                        if (u->kind == InstKind::Gep) {
                            if (u->operands.empty() || u->operands[0] != vid) {
                                ok = false;
                                break;
                            }
                            if (u->value_id != 0u && visited.insert(u->value_id).second) {
                                std::pair<bool, uint64_t> next_off = {false, 0ULL};
                                auto fit = cand_folded_map.find(u->value_id);
                                if (fit != cand_folded_map.end()) {
                                    if (fit->second == 0u) {
                                        next_off = {true, 0ULL};
                                    } else if (const AirConstant *rc = cur_mod_->lookup_constant(&fn, fit->second);
                                               rc && rc->kind == ValueKind::ConstInt && rc->int_val >= 0) {
                                        next_off = {true, static_cast<uint64_t>(rc->int_val)};
                                    }
                                } else if (cur_off.first && u->operands.size() >= 2u) {
                                    uint32_t ct_id = u->aux_type_id;
                                    if (ct_id == 0u) {
                                        if (const AirValueRef *op0 = cur_mod_->lookup_value(&fn, u->operands[0]);
                                            op0 && op0->type_id < cur_mod_->types.size() &&
                                            cur_mod_->types[op0->type_id].kind == TypeKind::Pointer) {
                                            ct_id = cur_mod_->types[op0->type_id].elem_type;
                                        }
                                    }
                                    bool step_const = (ct_id != 0u);
                                    uint64_t step_bo = 0ULL;
                                    for (size_t gi = 1u; gi < u->operands.size() && step_const; ++gi) {
                                        const AirConstant *ic = cur_mod_->lookup_constant(&fn, u->operands[gi]);
                                        uint64_t iv = 0ULL;
                                        if (ic && ic->kind == ValueKind::ConstNull) {
                                            iv = 0ULL;
                                        } else if (ic && ic->kind == ValueKind::ConstInt && ic->int_val >= 0) {
                                            iv = static_cast<uint64_t>(ic->int_val);
                                        } else {
                                            step_const = false;
                                            break;
                                        }
                                        if (gi == 1u) {
                                            step_bo += iv * static_cast<uint64_t>(cur_mod_->type_size_bytes(ct_id));
                                        } else if (ct_id < cur_mod_->types.size()) {
                                            const AirType &ct = cur_mod_->types[ct_id];
                                            if (ct.kind == TypeKind::Struct) {
                                                step_bo += cur_mod_->struct_field_offset(ct_id, static_cast<uint32_t>(iv));
                                                if (iv < ct.fields.size()) ct_id = ct.fields[static_cast<size_t>(iv)];
                                                else step_const = false;
                                            } else if (ct.kind == TypeKind::Array) {
                                                const uint32_t esz = cur_mod_->type_size_bytes(ct.elem_type);
                                                const uint32_t eal = cur_mod_->type_align_bytes(ct.elem_type);
                                                const uint64_t str = (eal > 1u) ? ((esz + eal - 1u) & ~(eal - 1u)) : esz;
                                                step_bo += iv * str;
                                                ct_id = ct.elem_type;
                                            } else if (ct.kind == TypeKind::Vector) {
                                                step_bo += iv * static_cast<uint64_t>(cur_mod_->type_size_bytes(ct.elem_type));
                                                ct_id = ct.elem_type;
                                            } else {
                                                step_const = false;
                                            }
                                        } else {
                                            step_const = false;
                                        }
                                    }
                                    if (step_const) {
                                        next_off = {true, cur_off.second + step_bo};
                                    }
                                }
                                off_map[u->value_id] = next_off;
                                worklist.push_back(u->value_id);
                            }
                        } else if (u->kind == InstKind::Cast) {
                            if ((u->opcode != 11u && u->opcode != 12u && u->opcode != 0xFFFFu) ||
                                u->type_id >= cur_mod_->types.size() ||
                                cur_mod_->types[u->type_id].kind != TypeKind::Pointer) {
                                ok = false;
                                rej_reason = "bad_cast";
                                rej_kind = static_cast<uint32_t>(u->kind);
                                rej_opc = u->opcode;
                                rej_opsz = static_cast<uint32_t>(u->operands.size());
                                break;
                            }
                            if (u->value_id != 0u && visited.insert(u->value_id).second) {
                                off_map[u->value_id] = cur_off;
                                worklist.push_back(u->value_id);
                            }
                        } else if (u->kind == InstKind::Load) {
                            if (u->operands.empty() || u->operands[0] != vid || type_uses_bfloat(u->type_id)) {
                                ok = false;
                                rej_reason = "bad_load";
                                break;
                            }
                            if (u->type_id < cur_mod_->types.size()) {
                                uint32_t lnc = 1, lbs = 32;
                                bool lfp = false;
                                const bool is_ptr_ld = (cur_mod_->types[u->type_id].kind == TypeKind::Pointer);
                                const bool got_vi = !is_ptr_ld && get_vec_info(u->type_id, lnc, lbs, lfp);
                                if (no_sub32 && got_vi && lbs < 32u) {
                                    ok = false;
                                    rej_reason = "sub32";
                                    break;
                                }
                                if (!got_vi || lfp || lnc != 1u || lbs != 8u) {
                                    all_loads_u8_scalar = false;
                                }
                                if (is_ptr_ld || !got_vi || lbs < 32u) {
                                    all_loads_ge32 = false;
                                }
                            } else {
                                all_loads_u8_scalar = false;
                                all_loads_ge32 = false;
                            }
                            if (cur_off.first) {
                                uint64_t lsz = cur_mod_->type_size_bytes(u->type_id);
                                if (lsz == 0ULL) lsz = 16ULL;
                                if (cur_off.second + lsz > max_const_end) {
                                    max_const_end = cur_off.second + lsz;
                                }
                            } else {
                                all_loads_const = false;
                            }
                            if (is_devwr_ro_as1) reached_loads.push_back(u);
                            has_load = true;
                        } else {
                            ok = false;
                            rej_reason = "bad_use";
                            rej_kind = static_cast<uint32_t>(u->kind);
                            rej_opc = u->opcode;
                            rej_opsz = static_cast<uint32_t>(u->operands.size());
                            break;
                        }
                    }
                }
                if (ok && has_load) {
                    uint8_t promote_ssbo_mode = 0u;
                    if (is_devwr_ro_as1) {
                        // Verify NO device write in `fn` can reach any reached load (same block
                        // earlier or via any CFG/loop path) and no write targets the same argbuf field.
                        uint64_t cbo = 0ULL;
                        bool cconst = false;
                        uint32_t croot = 0u;
                        trace_const_ptr_chain(fn, inst.operands[0], 0u, cbo, cconst, croot);
                        bool safe_ro = true;
                        const char *dw_why = "write_reaches_load";
                        for (const AirInst *ld : reached_loads) {
                            auto pit = inst_pos.find(ld);
                            if (pit == inst_pos.end()) { safe_ro = false; break; }
                            const uint32_t bL = pit->second.first;
                            const uint32_t iL = pit->second.second;
                            for (const auto &ws : dev_writes) {
                                if (cconst && ws.has_ab_src && ws.ab_root == croot && ws.ab_bo == cbo) {
                                    safe_ro = false;
                                    dw_why = "same_ab_slot";
                                    break;
                                }
                                if (ws.bb == bL) {
                                    if (ws.idx <= iL || ((cfg_reach_mask[ws.bb] >> bL) & 1ULL)) {
                                        safe_ro = false;
                                        break;
                                    }
                                } else if ((cfg_reach_mask[ws.bb] >> bL) & 1ULL) {
                                    safe_ro = false;
                                    break;
                                }
                            }
                            if (!safe_ro) break;
                        }
                        if (!safe_ro) {
                            if (vlog) {
                                std::fprintf(stderr, "[NM-AIR-UBO-REJ] fn=%s v=%u as=1 reason=devwr_%s\n",
                                             entry_.func_name.c_str(), inst.value_id, dw_why);
                            }
                            continue;
                        }
                        const bool fs_dyn_ubo_ok =
                            (!disable_as1_ubo_promote() && !disable_fs_dyn_as1_ubo() &&
                             entry_.stage == AirStage::Fragment && !all_loads_const &&
                             all_loads_ge32 && !fold_dyn);
                        const bool ubo_ok = (!disable_as1_ubo_promote() && all_loads_const &&
                                             max_const_end > 0ULL && max_const_end <= 65536ULL) ||
                                            fs_dyn_ubo_ok;
                        if (!ubo_ok) {
                            promote_ssbo_mode = fs_tp_saturated
                                                    ? 3u
                                                    : ((all_loads_u8_scalar && !disable_as1_u8_texbuf()) ? 2u : 1u);
                        }
                    } else if (is_ro_as1) {
                        const bool fs_dyn_ubo_ok =
                            (!disable_as1_ubo_promote() && !disable_fs_dyn_as1_ubo() &&
                             entry_.stage == AirStage::Fragment && !all_loads_const &&
                             all_loads_ge32 && !fold_dyn);
                        const bool ubo_ok = (!disable_as1_ubo_promote() && all_loads_const &&
                                             max_const_end > 0ULL && max_const_end <= 65536ULL) ||
                                            fs_dyn_ubo_ok;
                        if (!ubo_ok) {
                            if (!disable_as1_ssbo_promote()) {
                                // Strictly read-only dynamic-index device storage buffer:
                                // mode 3 = TP-saturated Fragment shader (>= 16 static tex ops, e.g.
                                //          DeferredIlluminationPS): hardware-bounds-checked FMT6_16_UINT
                                //          SSBO routed via LSU (`ldib.b.untyped.1d.*`) instead of TP
                                //          (`isam.v`) AND instead of raw unguarded 64-bit `ldg.a`!
                                // mode 2 = pure-i8 1D FMT6_8_UINT buffer texture (single-insn isam.1d),
                                // mode 1 = general 1D FMT6_16_UINT SSBO (isam.v through 32 KiB/SP TP L1).
                                promote_ssbo_mode = fs_tp_saturated
                                                        ? 3u
                                                        : ((all_loads_u8_scalar && !disable_as1_u8_texbuf()) ? 2u : 1u);
                            } else {
                                if (vlog) {
                                    std::fprintf(stderr, "[NM-AIR-UBO-REJ] fn=%s v=%u as=1 dyn=%d reason=as1_nonconst(tex=%u,allc=%d,max=%llu)\n",
                                                 entry_.func_name.c_str(), inst.value_id, fold_dyn ? 1 : 0,
                                                 fn_tex_ops, all_loads_const ? 1 : 0,
                                                 static_cast<unsigned long long>(max_const_end));
                                }
                                continue;
                            }
                        }
                    }
                    PromotedArgbufDynInfo dinfo{};
                    dinfo.ssbo_mode = promote_ssbo_mode;
                    // For bindless SSBOs (ssbo_mode != 0) when Direct ST6 UBOs are active, avoid folding
                    // spvDynamicOffsets into the bindless descriptor VA so per-batch dynamic-offset
                    // updates stay purely in Direct ST6 UBO c[] without flushing SP_GFX_BINDLESS_BASE[0]!
                    const bool keep_fold_dyn =
                        fold_dyn && (promote_ssbo_mode == 0u || !can_use_direct_st6_ubo() || allow_ssbo_dyn_fold());
                    if (keep_fold_dyn) {
                        dinfo.dyn_buf_idx = dyn_buf;
                        dinfo.dyn_byte_off = dyn_off;
                        for (const auto &[gvid, rvid] : cand_folded_geps) {
                            folded_argbuf_dyn_geps_[gvid] = rvid;
                        }
                    }
                    if (promote_ssbo_mode == 0u && all_loads_const && max_const_end > 0ULL && max_const_end <= 65536ULL) {
                        dinfo.max_bytes = static_cast<uint32_t>((max_const_end + 15ULL) & ~15ULL);
                    }
                    promotable_argbuf_tp_loads_[inst.value_id] = dinfo;
                } else if (vlog) {
                    std::fprintf(stderr, "[NM-AIR-UBO-REJ] fn=%s v=%u as=%u dyn=%d reason=%s(k=%u,op=%u,n=%u) has_ld=%d\n",
                                 entry_.func_name.c_str(), inst.value_id, lt.addr_space, fold_dyn ? 1 : 0,
                                 rej_reason, rej_kind, rej_opc, rej_opsz, has_load ? 1 : 0);
                }
            }
        }
        // When compact <16 bindless slot packing is enabled, reserve exact free <16 slots for
        // promoted ArgBuf samplers FIRST and promoted ArgBuf textures SECOND (deduplicated by
        // (argbuf_root, field_off)), so u8/ssbo loads visited earlier in IR order cannot evict
        // samplers/textures out of Adreno 7xx CAT5_BINDLESS_IMM (<16, zero mova1!).
        if (is_entry && compact_slots_enabled_ && !promotable_argbuf_tp_loads_.empty()) {
            std::unordered_set<uint64_t> uniq_smp;
            std::unordered_set<uint64_t> uniq_tex;
            for (const auto &bb : fn.blocks) {
                for (const auto &inst : bb.insts) {
                    if (inst.kind != InstKind::Load || inst.operands.empty()) continue;
                    auto pit = promotable_argbuf_tp_loads_.find(inst.value_id);
                    if (pit == promotable_argbuf_tp_loads_.end()) continue;
                    const uint8_t m = pit->second.ssbo_mode;
                    if (m != 4u && m != 5u) continue;
                    uint64_t bo = 0ULL;
                    bool is_c = false;
                    uint32_t rvid = 0u;
                    trace_const_ptr_chain(fn, inst.operands[0], 0u, bo, is_c, rvid);
                    const uint64_t k = is_c
                        ? ((static_cast<uint64_t>(rvid) << 32) | (bo & 0xFFFFFFFFULL))
                        : (0x8000000000000000ULL | inst.value_id);
                    if (m == 5u) uniq_smp.insert(k);
                    else uniq_tex.insert(k);
                }
            }
            compact_sampler_reserve_mask_lo16_ = 0u;
            compact_tex_reserve_mask_lo16_ = 0u;
            uint32_t need_smp = static_cast<uint32_t>(uniq_smp.size());
            uint32_t need_tex = static_cast<uint32_t>(uniq_tex.size());
            for (uint32_t s = 0u; s < 16u && (need_smp > 0u || need_tex > 0u); ++s) {
                if (is_compact_slot_used(s)) continue;
                if (need_smp > 0u) {
                    compact_sampler_reserve_mask_lo16_ |= (1u << s);
                    --need_smp;
                } else if (need_tex > 0u) {
                    compact_tex_reserve_mask_lo16_ |= (1u << s);
                    --need_tex;
                }
            }
        }
    }

    bool ptr_base_matches_result_ptr_type(const PointerRef &base, uint32_t res_ptr_tid) const {
        if (!cur_mod_ || res_ptr_tid >= cur_mod_->types.size()) return true;
        const AirType &rt = cur_mod_->types[res_ptr_tid];
        if (rt.kind != TypeKind::Pointer || rt.is_opaque_ptr) return true;
        if (base.kind == PtrKind::Invalid || base.kind == PtrKind::PredicatedOff) return true;
        const uint32_t etid = rt.elem_type;
        if (etid >= cur_mod_->types.size()) return true;
        const AirType &et = cur_mod_->types[etid];
        if (et.kind == TypeKind::Opaque) {
            if (et.name.find("texture") != std::string::npos || et.name.find("depth") != std::string::npos) {
                return base.kind == PtrKind::Texture;
            }
            if (et.name.find("sampler") != std::string::npos) {
                return base.kind == PtrKind::Sampler || base.kind == PtrKind::InlineSampler;
            }
            if (et.name.find("visible_function_table") != std::string::npos) {
                return base.kind == PtrKind::VisibleFuncTable;
            }
            return true;
        }
        if (base.kind == PtrKind::Texture || base.kind == PtrKind::Sampler ||
            base.kind == PtrKind::InlineSampler || base.kind == PtrKind::VisibleFuncTable) {
            return base.is_resource_array_ptr;
        }
        if (base.kind == PtrKind::VisibleFuncPtr || base.kind == PtrKind::FunctionRef) {
            return et.kind == TypeKind::Function;
        }
        return true;
    }

    static bool can_scalar_load_from_ptr(const PointerRef &p, bool allow_resource_array = false, int depth = 0) {
        if (depth > 16) return false;
        switch (p.kind) {
            case PtrKind::DeviceBuffer:
            case PtrKind::ConstantBuffer:
            case PtrKind::ThreadgroupBuffer:
            case PtrKind::ArgumentBuffer:
            case PtrKind::LocalAlloca:
            case PtrKind::ConstGlobalData:
            case PtrKind::FuncConstGlobal:
            case PtrKind::GlobalAddr:
            case PtrKind::PredicatedOff:
                return allow_resource_array || !p.is_resource_array_ptr;
            case PtrKind::Selected:
                return (p.sel_true && can_scalar_load_from_ptr(*p.sel_true, allow_resource_array, depth + 1)) ||
                       (p.sel_false && can_scalar_load_from_ptr(*p.sel_false, allow_resource_array, depth + 1));
            default:
                return false;
        }
    }
    bool unwrap_resource_array_type(uint32_t tid,
                                    uint32_t &out_count,
                                    uint32_t &out_elem_tid,
                                    bool &out_wrapped_struct) const {
        out_count = 0;
        out_elem_tid = 0;
        out_wrapped_struct = false;
        if (!cur_mod_ || tid >= cur_mod_->types.size()) return false;
        const AirType &t = cur_mod_->types[tid];
        if (t.kind == TypeKind::Array && t.count > 0 && t.count <= 64u &&
            t.elem_type < cur_mod_->types.size() && cur_mod_->types[t.elem_type].kind == TypeKind::Pointer) {
            out_count = static_cast<uint32_t>(t.count);
            out_elem_tid = t.elem_type;
            return true;
        }
        if (t.kind == TypeKind::Struct && t.fields.size() == 1u) {
            const uint32_t ftid = t.fields[0];
            if (ftid < cur_mod_->types.size()) {
                const AirType &ft = cur_mod_->types[ftid];
                if (ft.kind == TypeKind::Array && ft.count > 0 && ft.count <= 64u &&
                    ft.elem_type < cur_mod_->types.size() && cur_mod_->types[ft.elem_type].kind == TypeKind::Pointer) {
                    out_count = static_cast<uint32_t>(ft.count);
                    out_elem_tid = ft.elem_type;
                    out_wrapped_struct = true;
                    return true;
                }
            }
        }
        return false;
    }

    PointerRef make_resource_array_elem(const PointerRef &arr_ptr,
                                        uint32_t elem_idx,
                                        uint32_t pointee_tid,
                                        bool emit_zero_off = true) {
        PointerRef ep = arr_ptr;
        ep.is_resource_array_ptr = false;
        ep.array_length = 1u;
        ep.metal_index = arr_ptr.metal_index + elem_idx;
        ep.desc_slot = arr_ptr.desc_slot + elem_idx;
        if (pointee_tid) ep.pointee_tid = pointee_tid;
        ep.byte_offset = emit_zero_off ? nir_imm_int(&b_, 0) : nullptr;
        return ep;
    }

    PointerRef resolve_resource_array_ptr_load(const PointerRef &arr_ptr, nir_def *off, uint32_t pointee_tid) {
        const uint32_t count = std::min<uint32_t>(std::max(1u, arr_ptr.array_length), 64u);
        uint64_t bo = 0;
        if (eval_const_u64(off, bo)) {
            const uint32_t ei = static_cast<uint32_t>(bo / 8u);
            if (ei < count) {
                return make_resource_array_elem(arr_ptr, ei, pointee_tid);
            }
            PointerRef inv{};
            inv.kind = (arr_ptr.kind == PtrKind::Texture) ? PtrKind::Texture : PtrKind::Invalid;
            inv.is_null_tex = (arr_ptr.kind == PtrKind::Texture);
            if (arr_ptr.kind == PtrKind::Texture) inv.null_tex_cond = nir_imm_true(&b_);
            inv.pointee_tid = pointee_tid;
            inv.byte_offset = nir_imm_int(&b_, 0);
            return inv;
        }
        auto build_tree = [&](auto &self, uint32_t lo, uint32_t hi) -> PointerRef {
            if (lo + 1u >= hi) {
                return make_resource_array_elem(arr_ptr, lo, pointee_tid);
            }
            const uint32_t mid = lo + (hi - lo) / 2u;
            nir_def *cond = (lo + 1u == mid)
                                ? nir_ieq(&b_, off, nir_imm_intN_t(&b_, static_cast<uint64_t>(lo) * 8u, off->bit_size))
                                : nir_ult(&b_, off, nir_imm_intN_t(&b_, static_cast<uint64_t>(mid) * 8u, off->bit_size));
            return combine_selected_ptrs(cond, self(self, lo, mid), self(self, mid, hi), pointee_tid);
        };
        return build_tree(build_tree, 0u, count);
    }

    void collect_type_ptr_offsets(uint32_t tid,
                                  uint64_t base_off,
                                  std::vector<uint64_t> &out,
                                  uint32_t depth = 0) const {
        if (!cur_mod_ || tid >= cur_mod_->types.size() || depth > 12u || out.size() >= 256u) return;
        const AirType &t = cur_mod_->types[tid];
        if (t.kind == TypeKind::Pointer && !is_simdgroup_event_ptr_type(tid)) {
            out.push_back(base_off);
            return;
        }
        if (t.kind == TypeKind::Struct) {
            for (uint32_t fi = 0; fi < t.fields.size() && out.size() < 256u; ++fi) {
                collect_type_ptr_offsets(t.fields[fi], base_off + cur_mod_->struct_field_offset(tid, fi), out, depth + 1u);
            }
            return;
        }
        if (t.kind == TypeKind::Array && t.count > 0 && t.count <= 64u) {
            const uint32_t esz = cur_mod_->type_size_bytes(t.elem_type);
            const uint32_t eal = cur_mod_->type_align_bytes(t.elem_type);
            const uint32_t stride = (eal > 1u) ? ((esz + eal - 1u) & ~(eal - 1u)) : esz;
            for (uint64_t ei = 0; ei < t.count && out.size() < 64u; ++ei) {
                collect_type_ptr_offsets(t.elem_type, base_off + ei * stride, out, depth + 1u);
            }
        }
    }

    PointerRef combine_selected_ptrs(nir_def *cond,
                                     const PointerRef &t,
                                     const PointerRef &f,
                                     uint32_t ptid) {
        const bool t_inv = (t.kind == PtrKind::Invalid);
        const bool f_inv = (f.kind == PtrKind::Invalid);
        if (t_inv && f_inv) {
            PointerRef r{};
            r.kind = PtrKind::Invalid;
            r.is_null_or_dead_const = (t.is_null_or_dead_const && f.is_null_or_dead_const);
            r.pointee_tid = ptid;
            r.byte_offset = nir_imm_int(&b_, 0);
            if (t.null_tex_cond || f.null_tex_cond) {
                r.null_tex_cond = nir_imm_true(&b_);
            }
            return r;
        }
        if (t_inv || (t.kind == PtrKind::Texture && t.is_null_tex && !t.null_tex_cond &&
                      f.kind == PtrKind::Texture && !f.is_null_tex)) {
            PointerRef r = f;
            if (ptid) r.pointee_tid = ptid;
            nir_def *fn = f.null_tex_cond ? f.null_tex_cond : nir_imm_bool(&b_, f.is_null_tex);
            r.null_tex_cond = nir_bcsel(&b_, cond, nir_imm_true(&b_), fn);
            return r;
        }
        if (f_inv || (f.kind == PtrKind::Texture && f.is_null_tex && !f.null_tex_cond &&
                      t.kind == PtrKind::Texture && !t.is_null_tex)) {
            PointerRef r = t;
            if (ptid) r.pointee_tid = ptid;
            nir_def *tn = t.null_tex_cond ? t.null_tex_cond : nir_imm_bool(&b_, t.is_null_tex);
            r.null_tex_cond = nir_bcsel(&b_, cond, tn, nir_imm_true(&b_));
            return r;
        }
        if (ptr_same_storage_base(t, f)) {
            PointerRef r = t;
            if (ptid) r.pointee_tid = ptid;
            if (t.kind == PtrKind::GlobalAddr) {
                r.global_va = nir_bcsel(&b_, cond, effective_global_va(t), effective_global_va(f));
                r.byte_offset = nir_imm_int(&b_, 0);
                r.from_direct_buf_arg = (t.from_direct_buf_arg && f.from_direct_buf_arg);
            } else {
                nir_def *to = t.byte_offset ? t.byte_offset : nir_imm_int(&b_, 0);
                nir_def *fo = f.byte_offset ? f.byte_offset : nir_imm_int(&b_, 0);
                r.byte_offset = nir_bcsel(&b_, cond, to, fo);
                if (t.kind == PtrKind::VisibleFuncPtr && (t.vft_index || f.vft_index)) {
                    nir_def *ti = t.vft_index ? t.vft_index : nir_imm_int(&b_, 0);
                    nir_def *fi = f.vft_index ? f.vft_index : nir_imm_int(&b_, 0);
                    r.vft_index = nir_bcsel(&b_, cond, ti, fi);
                }
            }
            if (t.null_tex_cond || f.null_tex_cond || t.is_null_tex || f.is_null_tex) {
                nir_def *tn = t.null_tex_cond ? t.null_tex_cond : nir_imm_bool(&b_, t.is_null_tex);
                nir_def *fn = f.null_tex_cond ? f.null_tex_cond : nir_imm_bool(&b_, f.is_null_tex);
                r.null_tex_cond = nir_bcsel(&b_, cond, tn, fn);
            }
            return r;
        }
        PointerRef sel{};
        sel.kind = PtrKind::Selected;
        sel.pointee_tid = ptid ? ptid : t.pointee_tid;
        sel.sel_cond = cond;
        auto tp = std::make_shared<PointerRef>(t);
        auto fp = std::make_shared<PointerRef>(f);
        nir_def *to = tp->byte_offset ? tp->byte_offset : nir_imm_int(&b_, 0);
        nir_def *fo = fp->byte_offset ? fp->byte_offset : nir_imm_int(&b_, 0);
        tp->byte_offset = nullptr;
        fp->byte_offset = nullptr;
        if (tp->null_tex_cond || fp->null_tex_cond || tp->is_null_tex || fp->is_null_tex) {
            nir_def *tn = tp->null_tex_cond ? tp->null_tex_cond : nir_imm_bool(&b_, tp->is_null_tex);
            nir_def *fn = fp->null_tex_cond ? fp->null_tex_cond : nir_imm_bool(&b_, fp->is_null_tex);
            sel.null_tex_cond = nir_bcsel(&b_, cond, tn, fn);
            tp->null_tex_cond = nullptr;
            fp->null_tex_cond = nullptr;
        }
        sel.sel_true = std::move(tp);
        sel.sel_false = std::move(fp);
        sel.byte_offset = nir_bcsel(&b_, cond, to, fo);
        return sel;
    }

    PointerRef load_local_ptr_slot(const LocalPtrSlot &lps, uint32_t ptid) {
        PointerRef p{};
        p.pointee_tid = ptid;
        if (lps.bases.empty()) {
            p.kind = PtrKind::Invalid;
            p.byte_offset = nir_imm_int(&b_, 0);
            if (lps.has_null_state) {
                p.is_null_or_dead_const = true;
                if (lps.null_var) {
                    p.null_tex_cond = nir_load_var(&b_, lps.null_var);
                }
            }
            return p;
        }
        nir_def *loaded_bo = lps.offset_var ? nir_load_var(&b_, lps.offset_var) : nir_imm_int(&b_, 0);
        if (lps.bases.size() == 1u) {
            p = lps.bases[0];
            p.byte_offset = loaded_bo;
            p.pointee_tid = ptid;
        } else {
            nir_def *bid = nir_load_var(&b_, lps.base_id_var);
            p = build_selected_ptr_tree_rec(lps.bases, 0u, lps.bases.size(), bid, loaded_bo, ptid);
        }
        if (lps.has_null_state && lps.null_var) {
            p.null_tex_cond = nir_load_var(&b_, lps.null_var);
        }
        return p;
    }

    bool store_local_ptr_slot(LocalPtrSlot &lps, const PointerRef &p, nir_def *cond) {
        if (!lps.base_id_var) {
            lps.base_id_var = create_temp_var(glsl_uint_type(), "lptr_bid");
            lps.offset_var = create_temp_var(glsl_uint_type(), "lptr_off");
            lps.null_var = create_temp_var(glsl_bool_type(), "lptr_null");
        }
        if (!collect_ptr_active_bases(p, lps.bases)) {
            return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "local pointer slot exceeded max distinct storage bases");
        }
        if (p.null_tex_cond || p.is_null_tex || p.kind == PtrKind::Invalid) {
            lps.has_null_state = true;
        }
        nir_def *bid = nir_imm_int(&b_, 0);
        if (!lps.bases.empty()) {
            if (!resolve_ptr_base_id_rec(p, lps.bases, bid)) return false;
        }
        nir_def *poff = p.byte_offset ? p.byte_offset : nir_imm_int(&b_, 0);
        nir_def *pnull = eval_ptr_null_flag_rec(p);
        if (cond) {
            nir_def *old_bid = nir_load_var(&b_, lps.base_id_var);
            nir_def *old_off = nir_load_var(&b_, lps.offset_var);
            nir_def *old_null = nir_load_var(&b_, lps.null_var);
            nir_store_var(&b_, lps.base_id_var, nir_bcsel(&b_, cond, bid, old_bid), 1);
            nir_store_var(&b_, lps.offset_var, nir_bcsel(&b_, cond, poff, old_off), 1);
            nir_store_var(&b_, lps.null_var, nir_bcsel(&b_, cond, pnull, old_null), 1);
        } else {
            nir_store_var(&b_, lps.base_id_var, bid, 1);
            nir_store_var(&b_, lps.offset_var, poff, 1);
            nir_store_var(&b_, lps.null_var, pnull, 1);
        }
        return true;
    }

    nir_def *eval_ptr_null_flag_rec(const PointerRef &p) {
        if (p.null_tex_cond) return p.null_tex_cond;
        if (p.kind == PtrKind::Selected && p.sel_cond && p.sel_true && p.sel_false) {
            return nir_bcsel(&b_, p.sel_cond, eval_ptr_null_flag_rec(*p.sel_true), eval_ptr_null_flag_rec(*p.sel_false));
        }
        return nir_imm_bool(&b_, p.is_null_tex || p.kind == PtrKind::Invalid);
    }

    bool resolve_ptr_base_id_rec(const PointerRef &p,
                                 const std::vector<PointerRef> &bases,
                                 nir_def *&out_id) {
        if (p.kind == PtrKind::Invalid || (p.kind == PtrKind::Texture && p.is_null_tex)) {
            out_id = nir_imm_int(&b_, 0);
            return true;
        }
        if (p.kind == PtrKind::Selected && p.sel_cond && p.sel_true && p.sel_false) {
            nir_def *tid_v = nullptr, *fid_v = nullptr;
            if (!resolve_ptr_base_id_rec(*p.sel_true, bases, tid_v) ||
                !resolve_ptr_base_id_rec(*p.sel_false, bases, fid_v)) {
                return false;
            }
            out_id = nir_bcsel(&b_, p.sel_cond, tid_v, fid_v);
            return true;
        }
        for (size_t k = 0; k < bases.size(); ++k) {
            if (ptr_same_storage_base(p, bases[k])) {
                out_id = nir_imm_int(&b_, static_cast<int>(k));
                return true;
            }
        }
        return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "multi-base pointer PHI/spill received untracked storage base");
    }

    PointerRef build_selected_ptr_tree_rec(const std::vector<PointerRef> &bases,
                                           size_t lo, size_t hi,
                                           nir_def *bid,
                                           nir_def *bo,
                                           uint32_t pointee_tid) {
        if (lo + 1 >= hi) {
            PointerRef leaf = bases[lo];
            leaf.byte_offset = bo;
            if (pointee_tid) leaf.pointee_tid = pointee_tid;
            return leaf;
        }
        const size_t mid = lo + (hi - lo) / 2u;
        PointerRef sel{};
        sel.kind = PtrKind::Selected;
        sel.pointee_tid = pointee_tid ? pointee_tid : bases[lo].pointee_tid;
        sel.byte_offset = bo;
        sel.sel_cond = (lo + 1 == mid) ? nir_ieq_imm(&b_, bid, static_cast<int>(lo))
                                       : nir_ult_imm(&b_, bid, static_cast<int>(mid));
        sel.sel_true = std::make_shared<PointerRef>(build_selected_ptr_tree_rec(bases, lo, mid, bid, nullptr, pointee_tid));
        sel.sel_false = std::make_shared<PointerRef>(build_selected_ptr_tree_rec(bases, mid, hi, bid, nullptr, pointee_tid));
        return sel;
    }

    bool eval_static_global_u32(uint32_t gvid, uint32_t &out_val) const {
        if (!cur_mod_ || gvid == UINT32_MAX) return false;
        const AirGlobalVar *gv = cur_mod_->lookup_global(gvid);
        if (!gv) return false;
        uint32_t mask = 0xFFFFFFFFu;
        uint32_t nbytes = 4u;
        if (gv->value_type_id < cur_mod_->types.size()) {
            const AirType &vt = cur_mod_->types[gv->value_type_id];
            if (vt.kind == TypeKind::Integer) {
                if (vt.bit_width <= 1u) { mask = 0x1u; nbytes = 1u; }
                else if (vt.bit_width <= 8u) { mask = 0xFFu; nbytes = 1u; }
                else if (vt.bit_width <= 16u) { mask = 0xFFFFu; nbytes = 2u; }
                else { mask = 0xFFFFFFFFu; nbytes = 4u; }
            }
        }
        // 1. Direct function constant global (including runtime copy mapped in global_to_fc_index)
        if (auto fcit = cur_mod_->global_to_fc_index.find(gvid); fcit != cur_mod_->global_to_fc_index.end()) {
            auto it = cur_func_constants_->find(fcit->second);
            if (it == cur_func_constants_->end()) {
                out_val = 0u;
                return true;
            }
            const FuncConstBinding &fb = it->second;
            const size_t valid = (fb.size > 0 && fb.size <= sizeof(fb.data)) ? static_cast<size_t>(fb.size) : sizeof(fb.data);
            uint32_t raw = 0u;
            const size_t cp = std::min<size_t>(nbytes, valid);
            if (cp > 0) std::memcpy(&raw, fb.data, cp);
            if (mask == 0x1u) out_val = (raw & 0xFFu) ? 1u : 0u;
            else out_val = raw & mask;
            return true;
        }
        // 2. Derived static_init global tracked in const_global_shadow_
        const std::pair<const AirModule *, uint32_t> gkey{cur_mod_, gvid};
        if (auto pit = const_global_ptrs_.find(gkey); pit != const_global_ptrs_.end() && pit->second.local_var) {
            auto sit = const_global_shadow_.find(pit->second.local_var);
            if (sit != const_global_shadow_.end() && !sit->second.empty()) {
                const uint32_t raw = sit->second[0];
                out_val = (mask == 0x1u) ? ((raw & 0xFFu) ? 1u : 0u) : (raw & mask);
                return true;
            }
            return false;
        }
        // 3. Untouched global with static constant initializer
        if (gv->init_val_id > 0) {
            const AirConstant *ic = cur_mod_->lookup_constant(nullptr, gv->init_val_id - 1u);
            if (ic) {
                if (ic->kind == ValueKind::ConstNull) { out_val = 0u; return true; }
                if (ic->kind == ValueKind::ConstInt) {
                    const uint32_t raw = static_cast<uint32_t>(ic->int_val);
                    out_val = (mask == 0x1u) ? ((raw & 0xFFu) ? 1u : 0u) : (raw & mask);
                    return true;
                }
            }
        }
        return false;
    }

    bool fail(NmAirStatus st, const std::string &msg) {
        if (status_ == NM_AIR_OK) {
            status_ = st;
            err_ = msg;
        }
        return false;
    }

    nir_def *threadgroup_offset(const PointerRef &ptr, nir_def *off) {
        if (ptr.dyn_shared_base) {
            return nir_iadd(&b_, off, ptr.dyn_shared_base);
        }
        return (ptr.shared_base != 0u)
                   ? nir_iadd_imm(&b_, off, static_cast<int>(ptr.shared_base))
                   : off;
    }

    bool finalize_dynamic_threadgroup_layout() {
        if (dyn_tg_base_lcs_.empty()) return true;
        const uint64_t raw_shared = static_cast<uint64_t>(b_.shader->info.shared_size);
        const uint64_t static_shared = (raw_shared + 15ULL) & ~15ULL;
        const uint64_t dyn_count = static_cast<uint64_t>(dyn_tg_base_lcs_.size());
        if (dyn_count >= 2ULL && opts_.bindless && entry_.stage == AirStage::Compute) {
            if (static_shared > 32768ULL || dyn_count > 32ULL) {
                return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE,
                            "dynamic [[threadgroup(N)]] shared memory layout exceeds 32 KiB / 32-slot Adreno limit");
            }
            uses_buffer_va_table_ = true;
            meta_.uses_bindless = true;
            for (size_t k = 0; k < dyn_tg_base_lcs_.size(); ++k) {
                nir_load_const_instr *lc = dyn_tg_base_lcs_[k];
                if (k == 0u) {
                    lc->value[0].u32 = static_cast<uint32_t>(static_shared);
                    continue;
                }
                b_.cursor = nir_before_instr(&lc->instr);
                nir_def *tbl = make_bindless_handle(stage_desc_set(), 31u);
                nir_def *off = nir_imm_int(&b_, static_cast<int>(256u + k * 4u));
                struct _nir_load_ubo_indices idx{};
                idx.align_mul = 4u;
                idx.align_offset = 0u;
                idx.range_base = 0u;
                idx.range = 384u;
                nir_def *dyn_base = _nir_build_load_ubo(&b_, 1, 32, tbl, off, idx);
                nir_def_rewrite_uses(&lc->def, dyn_base);
                nir_instr_remove(&lc->instr);
            }
            b_.shader->info.shared_size = static_cast<uint32_t>(static_shared);
            return true;
        }
        const uint64_t extra_bytes = (dyn_count - 1ULL) * 4096ULL;
        if (static_shared > 32768ULL || extra_bytes > 32768ULL || static_shared + extra_bytes > 32768ULL) {
            return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE,
                        "dynamic [[threadgroup(N)]] shared memory layout exceeds 32 KiB Adreno limit");
        }
        for (size_t k = 0; k < dyn_tg_base_lcs_.size(); ++k) {
            dyn_tg_base_lcs_[k]->value[0].u32 =
                static_cast<uint32_t>(static_shared + static_cast<uint64_t>(k) * 4096ULL);
        }
        // Do not add a fake 4096 B placeholder for the sole/last dynamic [[threadgroup(N)]]
        // parameter: runtime adds its setThreadgroupMemoryLength:atIndex: directly to
        // shared_size_bytes (avoiding 4096 + 32768 double-counting while still placing any
        // earlier dynamic slots at 4096 B stride and failing closed on >4096 multi-slot).
        b_.shader->info.shared_size = static_cast<uint32_t>(static_shared + extra_bytes);
        return true;
    }

    bool type_uses_bfloat_rec(uint32_t tid, std::unordered_set<uint32_t> &vis, int depth) const {
        if (!cur_mod_ || tid >= cur_mod_->types.size()) return false;
        if (depth > 16) return true; // Fail closed on pathological type nesting
        if (!vis.insert(tid).second) return false;
        const AirType &t = cur_mod_->types[tid];
        if (t.kind == TypeKind::BFloat16) return true;
        if (t.kind == TypeKind::Vector || t.kind == TypeKind::Array) {
            return type_uses_bfloat_rec(t.elem_type, vis, depth + 1);
        }
        if (t.kind == TypeKind::Struct) {
            for (uint32_t f : t.fields) {
                if (type_uses_bfloat_rec(f, vis, depth + 1)) return true;
            }
        }
        return false;
    }

    bool type_uses_bfloat(uint32_t tid) const {
        std::unordered_set<uint32_t> vis;
        return type_uses_bfloat_rec(tid, vis, 0);
    }

    static bool bf16_lowering_enabled() {
        const char *e = std::getenv("NM_AIR_ENABLE_BF16");
        return !e || !e[0] || e[0] != '0';
    }

    bool is_bf16_type(uint32_t tid) const {
        if (!cur_mod_ || tid >= cur_mod_->types.size()) return false;
        const AirType &t = cur_mod_->types[tid];
        if (t.kind == TypeKind::Vector) return is_bf16_type(t.elem_type);
        return t.kind == TypeKind::BFloat16;
    }

    nir_def *bf16_to_f32(nir_def *v16) {
        nir_def *u = (v16->bit_size == 32) ? v16 : nir_u2u32(&b_, v16);
        return nir_ishl_imm(&b_, u, 16);
    }

    nir_def *f32_to_bf16(nir_def *f32) {
        nir_def *v = (f32->bit_size == 32) ? f32 : nir_f2f32(&b_, f32);
        nir_def *lsb = nir_iand_imm(&b_, nir_ushr_imm(&b_, v, 16), 1);
        nir_def *rnd = nir_iadd_imm(&b_, nir_iadd(&b_, v, lsb), 0x7FFF);
        nir_def *res16 = nir_ushr_imm(&b_, rnd, 16);
        nir_def *is_nan = nir_fneu(&b_, v, v);
        nir_def *nan16 = nir_ior_imm(&b_, nir_ushr_imm(&b_, v, 16), 0x0040);
        return nir_u2u16(&b_, nir_bcsel(&b_, is_nan, nan16, res16));
    }

    uint32_t nir_bit_size_for_scalar(const AirType &t) const {
        switch (t.kind) {
            case TypeKind::BFloat16: return 16u;
            case TypeKind::Half:   return opts_.allow_fp16 ? 16u : 32u;
            case TypeKind::Float:  return 32u;
            case TypeKind::Double: return 64u;
            case TypeKind::Integer:
                if (t.bit_width == 1) return 1u;
                if (t.bit_width <= 8) return 8u;
                if (t.bit_width <= 16) return 16u;
                if (t.bit_width <= 32) return 32u;
                return 64u;
            default: return 32u;
        }
    }

    bool is_fp_type(uint32_t tid) const {
        if (tid >= cur_mod_->types.size()) return false;
        const AirType &t = cur_mod_->types[tid];
        if (t.kind == TypeKind::Vector) return is_fp_type(t.elem_type);
        return t.kind == TypeKind::Half || t.kind == TypeKind::Float || t.kind == TypeKind::Double;
    }

    bool is_simdgroup_matrix_type(uint32_t tid) const {
        if (!cur_mod_ || tid >= cur_mod_->types.size()) return false;
        const AirType &t = cur_mod_->types[tid];
        if (t.kind != TypeKind::Vector || t.count != 64u || t.elem_type >= cur_mod_->types.size()) return false;
        const AirType &et = cur_mod_->types[t.elem_type];
        return et.kind == TypeKind::Half || et.kind == TypeKind::Float || et.kind == TypeKind::BFloat16;
    }

    bool is_simdgroup_event_ptr_type(uint32_t tid) const {
        if (!cur_mod_ || tid >= cur_mod_->types.size()) return false;
        const AirType &t = cur_mod_->types[tid];
        if (t.kind != TypeKind::Pointer || t.is_opaque_ptr || t.elem_type >= cur_mod_->types.size()) return false;
        const AirType &et = cur_mod_->types[t.elem_type];
        return et.kind == TypeKind::Opaque && contains(et.name, "simdgroup_event");
    }

    // Apple GPUs always run 32-wide compute SIMD-groups, and MPS / MPSGraph kernels hardcode that
    // (e.g. one partial result per 32 threads in threadgroup memory). Adreno waves are 64 or 128
    // wide, so every compute kernel sees each wave as 2 or 4 virtual 32-lane SIMD-groups. Compute
    // subgroup kernels dispatch linearly, so lanes [32k, 32k + 32) are consecutive thread indices.
    bool simd32() const { return func_uses_sgm_ || cs_simd32_; }

    // Maximum virtual 32-lane SIMD-groups active in one hardware wave. On Adreno, a hardware wave
    // never packs multiple workgroups together, so when workgroup_size is statically known
    // (reqd_workgroup_size / local_size_override), lanes >= wgs are guaranteed inactive.
    uint32_t simd32_max_groups() const {
        const uint32_t hw_groups = compiler_->info->props.supports_double_threadsize ? 4u : 2u;
        if (!b_.shader->info.workgroup_size_variable) {
            const uint64_t wgs = static_cast<uint64_t>(b_.shader->info.workgroup_size[0]) *
                                 static_cast<uint64_t>(b_.shader->info.workgroup_size[1]) *
                                 static_cast<uint64_t>(b_.shader->info.workgroup_size[2]);
            if (wgs > 0u) {
                const uint32_t wg_groups = static_cast<uint32_t>((wgs + 31u) / 32u);
                return std::min(hw_groups, wg_groups);
            }
        }
        return hw_groups;
    }

    // True when virtual 32-lane mode is active and at most 32 lanes can ever be active in a wave.
    bool simd32_single_group() const { return simd32() && simd32_max_groups() == 1u; }
    bool simd32_multi_group() const { return simd32() && simd32_max_groups() > 1u; }

    static bool cs_simd32_enabled() {
        static const bool s = []() {
            const char *e = std::getenv("NM_AIR_CS_SIMD32");
            return !e || e[0] != '0';
        }();
        return s && !legacy_v34_mode();
    }

    // Runs a full-wave reduce/scan once per virtual SIMD-group, with the other lanes holding the
    // identity, and keeps the result of the caller's own group.
    nir_def *simd32_masked(nir_op rop, nir_def *c, const std::function<nir_def *(nir_def *)> &wave_op) {
        const uint32_t groups = simd32_max_groups();
        if (groups == 1u) return wave_op(c);
        const nir_const_value id = nir_alu_binop_identity(rop, c->bit_size);
        nir_def *identity = nir_build_imm(&b_, 1, c->bit_size, &id);
        nir_def *group = nir_ushr_imm(&b_, nir_load_subgroup_invocation(&b_), 5);
        nir_def *res = nullptr;
        for (uint32_t g = 0; g < groups; ++g) {
            nir_def *mine = nir_ieq_imm(&b_, group, g);
            nir_def *r = wave_op(nir_bcsel(&b_, mine, c, identity));
            res = res ? nir_bcsel(&b_, mine, r, res) : r;
        }
        return res;
    }

    // 32-bit ballot of the caller's virtual SIMD-group.
    nir_def *simd32_ballot(nir_def *cond) {
        if (simd32_single_group()) return _nir_build_ballot(&b_, 1, 32, cond);
        nir_def *wave = _nir_build_ballot(&b_, 4, 32, cond);
        return nir_vector_extract(&b_, wave, nir_ushr_imm(&b_, nir_load_subgroup_invocation(&b_), 5));
    }

    nir_def *simd32_first_lane() {
        return nir_find_lsb(&b_, simd32_ballot(nir_imm_true(&b_)));
    }

    nir_def *simd32_vote_all(nir_def *cond) {
        return simd32_multi_group() ? nir_ieq_imm(&b_, simd32_ballot(nir_inot(&b_, cond)), 0)
                                    : _nir_build_vote_all(&b_, 1, cond);
    }

    void scan_entry_uses_sgm(const AirFunction &entry_fn) {
        if (!cur_mod_) return;
        std::vector<const AirFunction *> work{&entry_fn};
        std::unordered_set<const AirFunction *> vis{&entry_fn};
        while (!work.empty()) {
            const AirFunction *fn = work.back();
            work.pop_back();
            for (const auto &bb : fn->blocks) {
                for (const auto &ins : bb.insts) {
                    if (ins.kind != InstKind::Call) continue;
                    const AirFunction *callee = cur_mod_->lookup_function(ins.callee_val_id);
                    if (!callee) continue;
                    if (starts_with(callee->name, "air.simdgroup_matrix_") ||
                        starts_with(callee->name, "air.simdgroup_async_copy_")) {
                        func_uses_sgm_ = true;
                        return;
                    }
                    if (!callee->is_declaration && vis.insert(callee).second) {
                        work.push_back(callee);
                    }
                }
            }
        }
    }

    uint32_t find_int_tid(uint32_t bits) const {
        if (!cur_mod_) return 0u;
        for (uint32_t i = 0; i < cur_mod_->types.size(); ++i) {
            if (cur_mod_->types[i].kind == TypeKind::Integer && cur_mod_->types[i].bit_width == bits) return i;
        }
        return 0u;
    }

    PointerRef offset_ptr_bytes(PointerRef p, nir_def *delta_bytes) {
        if (!delta_bytes) return p;
        if (p.kind == PtrKind::GlobalAddr) {
            nir_def *d64 = (delta_bytes->bit_size == 64) ? delta_bytes : nir_u2u64(&b_, delta_bytes);
            p.global_va = nir_iadd(&b_, effective_global_va(p), d64);
            p.byte_offset = nir_imm_int(&b_, 0);
        } else {
            nir_def *d32 = (delta_bytes->bit_size == 32) ? delta_bytes : nir_u2u32(&b_, delta_bytes);
            p.byte_offset = p.byte_offset ? nir_iadd(&b_, p.byte_offset, d32) : d32;
        }
        return p;
    }

    // Apple AGX / M1-verified 8x8 simdgroup_matrix lane mapping inside a 32-lane virtual simdgroup:
    // sg_lane = subgroup_invocation & 31 (bits b4 b3 b2 b1 b0)
    // row = b4 b2 b1 = ((sg_lane >> 4) << 2) | ((sg_lane >> 1) & 3)
    // col_pair q = b3 b0 = (((sg_lane >> 3) & 1) << 1) | (sg_lane & 1), cols c0=2*q, c1=2*q+1.
    void sgm_coords(nir_def *&sg_lane, nir_def *&r, nir_def *&c0, nir_def *&c1) {
        sg_lane = nir_iand_imm(&b_, nir_load_subgroup_invocation(&b_), 31);
        r = nir_ior(&b_, nir_ishl_imm(&b_, nir_ushr_imm(&b_, sg_lane, 4), 2),
                         nir_iand_imm(&b_, nir_ushr_imm(&b_, sg_lane, 1), 3));
        nir_def *q = nir_ior(&b_, nir_ishl_imm(&b_, nir_iand_imm(&b_, nir_ushr_imm(&b_, sg_lane, 3), 1), 1),
                                  nir_iand_imm(&b_, sg_lane, 1));
        c0 = nir_ishl_imm(&b_, q, 1);
        c1 = nir_ior_imm(&b_, c0, 1);
    }

    bool get_vec_info(uint32_t tid, uint32_t &ncomp, uint32_t &bit_size, bool &is_fp) const {
        if (tid >= cur_mod_->types.size()) return false;
        if (is_simdgroup_matrix_type(tid)) {
            const AirType &t = cur_mod_->types[tid];
            const AirType &et = cur_mod_->types[t.elem_type];
            ncomp = 2u;
            bit_size = nir_bit_size_for_scalar(et);
            is_fp = is_fp_type(t.elem_type);
            return true;
        }
        if (is_simdgroup_event_ptr_type(tid)) {
            ncomp = 1u;
            bit_size = 64u;
            is_fp = false;
            return true;
        }
        const AirType &t = cur_mod_->types[tid];
        if (t.kind == TypeKind::Vector) {
            const bool valid_w = (t.count == 1 || t.count == 2 || t.count == 3 ||
                                  t.count == 4 || t.count == 8 || t.count == 16);
            if (t.elem_type >= cur_mod_->types.size() || !valid_w) return false;
            const AirType &et = cur_mod_->types[t.elem_type];
            if (et.kind != TypeKind::Half && et.kind != TypeKind::Float &&
                et.kind != TypeKind::Double && et.kind != TypeKind::Integer &&
                !(bf16_lowering_enabled() && et.kind == TypeKind::BFloat16)) {
                return false;
            }
            ncomp = static_cast<uint32_t>(t.count);
            bit_size = nir_bit_size_for_scalar(et);
            is_fp = is_fp_type(t.elem_type);
            return true;
        }
        if (t.kind == TypeKind::Half || t.kind == TypeKind::Float ||
            t.kind == TypeKind::Double || t.kind == TypeKind::Integer ||
            (bf16_lowering_enabled() && t.kind == TypeKind::BFloat16)) {
            ncomp = 1;
            bit_size = nir_bit_size_for_scalar(t);
            is_fp = (t.kind != TypeKind::Integer && t.kind != TypeKind::BFloat16);
            return true;
        }
        return false;
    }

    bool is_non_nir_vector_type(uint32_t tid) const {
        if (tid >= cur_mod_->types.size()) return false;
        if (is_simdgroup_matrix_type(tid)) return false;
        const AirType &t = cur_mod_->types[tid];
        if (t.kind != TypeKind::Vector || t.count == 0 || t.count > 256) return false;
        const bool valid_w = (t.count == 1 || t.count == 2 || t.count == 3 ||
                              t.count == 4 || t.count == 8 || t.count == 16);
        if (valid_w) return false;
        uint32_t enc = 1, ebs = 32;
        bool efp = false;
        return get_vec_info(t.elem_type, enc, ebs, efp);
    }

    const struct glsl_type *glsl_type_for(uint32_t tid) const {
        uint32_t nc = 1, bs = 32;
        bool fp = false;
        if (!get_vec_info(tid, nc, bs, fp)) return glsl_uint_type();
        enum glsl_base_type base = GLSL_TYPE_UINT;
        if (fp) {
            base = (bs == 16) ? GLSL_TYPE_FLOAT16 : (bs == 64 ? GLSL_TYPE_DOUBLE : GLSL_TYPE_FLOAT);
        } else {
            if (bs == 1) base = GLSL_TYPE_BOOL;
            else if (bs == 8) base = GLSL_TYPE_UINT8;
            else if (bs == 16) base = GLSL_TYPE_UINT16;
            else if (bs == 64) base = GLSL_TYPE_UINT64;
            else base = GLSL_TYPE_UINT;
        }
        return glsl_vector_type(base, nc);
    }

    nir_alu_type nir_alu_type_for(uint32_t tid) const {
        uint32_t nc = 1, bs = 32;
        bool fp = false;
        if (!get_vec_info(tid, nc, bs, fp)) return nir_type_uint32;
        if (fp) return static_cast<nir_alu_type>(nir_type_float | bs);
        return static_cast<nir_alu_type>(nir_type_uint | bs);
    }

    nir_variable *create_temp_var(const struct glsl_type *gt, const char *prefix) {
        char name[64];
        std::snprintf(name, sizeof(name), "%s_%u", prefix, next_temp_id_++);
        return nir_local_variable_create(b_.impl, gt, name);
    }

    uint32_t stage_desc_set() const {
        return (entry_.stage == AirStage::Fragment && opts_.fs_desc_set_1) ? 1u : 0u;
    }

    nir_def *make_bindless_handle(uint32_t desc_set, uint32_t desc_slot) {
        struct _nir_bindless_resource_ir3_indices idx{};
        idx.desc_set = desc_set;
        return _nir_build_bindless_resource_ir3(&b_, 32, nir_imm_int(&b_, static_cast<int>(desc_slot)), idx);
    }

    nir_def *make_bindless_handle_dynamic(uint32_t desc_set, nir_def *desc_slot) {
        struct _nir_bindless_resource_ir3_indices idx{};
        idx.desc_set = desc_set;
        return _nir_build_bindless_resource_ir3(&b_, 32, as_u32(desc_slot), idx);
    }

    static bool legacy_v34_mode() {
        static const bool sLegacy = []() {
            const char *e = std::getenv("NM_AIR_LEGACY_V34");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        return sLegacy;
    }

    static bool is_nonneg_gep_index(nir_def *d, int depth = 0) {
        if (!d || d->num_components != 1 || depth > 5) return false;
        uint64_t cv = 0;
        if (eval_const_u64(d, cv)) {
            return sext_bits(cv, d->bit_size) >= 0;
        }
        nir_instr *ins = nir_def_instr(d);
        if (!ins) return false;
        if (ins->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(ins);
            if (alu->op == nir_op_u2u64 || alu->op == nir_op_u2u32 ||
                alu->op == nir_op_b2i32 || alu->op == nir_op_b2i64) {
                return true;
            }
            if (alu->op == nir_op_ushr && nir_src_is_const(alu->src[1].src)) {
                const uint32_t sh = nir_src_as_uint(alu->src[1].src);
                return sh >= 1u && sh < d->bit_size;
            }
            if (alu->op == nir_op_iand) {
                const uint64_t sign_bit = (d->bit_size >= 64u) ? (uint64_t(1) << 63u)
                                                               : (uint64_t(1) << (d->bit_size - 1u));
                for (int s = 0; s < 2; ++s) {
                    if (nir_src_is_const(alu->src[s].src) &&
                        (nir_src_as_uint(alu->src[s].src) & sign_bit) == 0u) {
                        return true;
                    }
                }
            }
            if (alu->op == nir_op_ior) {
                return is_nonneg_gep_index(alu->src[0].src.ssa, depth + 1) &&
                       is_nonneg_gep_index(alu->src[1].src.ssa, depth + 1);
            }
            if (alu->op == nir_op_bcsel) {
                return is_nonneg_gep_index(alu->src[1].src.ssa, depth + 1) &&
                       is_nonneg_gep_index(alu->src[2].src.ssa, depth + 1);
            }
            if (alu->op == nir_op_umin) {
                return is_nonneg_gep_index(alu->src[0].src.ssa, depth + 1) ||
                       is_nonneg_gep_index(alu->src[1].src.ssa, depth + 1);
            }
            if (d->bit_size == 64u) {
                // 64-bit unsigned index arithmetic over u2u64 (cannot wrap signed 64-bit)
                if (alu->op == nir_op_iadd) {
                    return is_nonneg_gep_index(alu->src[0].src.ssa, depth + 1) &&
                           is_nonneg_gep_index(alu->src[1].src.ssa, depth + 1);
                }
                if (alu->op == nir_op_ishl && nir_src_is_const(alu->src[1].src)) {
                    const uint32_t sh = nir_src_as_uint(alu->src[1].src);
                    return sh <= 20u && is_nonneg_gep_index(alu->src[0].src.ssa, depth + 1);
                }
                if (alu->op == nir_op_imul) {
                    for (int s = 0; s < 2; ++s) {
                        if (nir_src_is_const(alu->src[s].src)) {
                            const uint64_t k = nir_src_as_uint(alu->src[s].src);
                            if (k <= 65536u && is_nonneg_gep_index(alu->src[1 - s].src.ssa, depth + 1)) {
                                return true;
                            }
                        }
                    }
                }
            }
        } else if (ins->type == nir_instr_type_intrinsic) {
            const nir_intrinsic_op op = nir_instr_as_intrinsic(ins)->intrinsic;
            switch (op) {
                case nir_intrinsic_load_local_invocation_id:
                case nir_intrinsic_load_local_invocation_index:
                case nir_intrinsic_load_workgroup_id:
                case nir_intrinsic_load_global_invocation_id:
                case nir_intrinsic_load_global_invocation_index:
                case nir_intrinsic_load_subgroup_invocation:
                case nir_intrinsic_load_subgroup_id:
                case nir_intrinsic_load_vertex_id:
                case nir_intrinsic_load_instance_id:
                    return true;
                default:
                    break;
            }
        }
        return false;
    }

    nir_def *effective_global_va(const PointerRef &p) {
        nir_def *base = p.global_va ? p.global_va : nir_imm_int64(&b_, 0);
        if (base->bit_size != 64) base = nir_u2u64(&b_, base);
        if (p.byte_offset) {
            uint64_t bo_c = 0;
            if (!eval_const_u64(p.byte_offset, bo_c) || bo_c != 0) {
                const bool use_u2u64 = !legacy_v34_mode() && p.byte_offset_unsigned;
                nir_def *off64 = (p.byte_offset->bit_size == 64)
                                     ? p.byte_offset
                                     : (use_u2u64 ? nir_u2u64(&b_, p.byte_offset)
                                                  : nir_i2i64(&b_, p.byte_offset));
                base = nir_iadd(&b_, base, off64);
            }
        }
        return base;
    }

    bool can_materialize_buffer_va(const PointerRef &p) const {
        if (p.kind == PtrKind::GlobalAddr) return true;
        if ((p.kind == PtrKind::DeviceBuffer || p.kind == PtrKind::ConstantBuffer ||
             p.kind == PtrKind::ArgumentBuffer) &&
            p.metal_index < 31u) {
            return true;
        }
        return false;
    }

    nir_def *materialize_buffer_va(const PointerRef &p) {
        if (p.kind == PtrKind::GlobalAddr) {
            return effective_global_va(p);
        }
        if ((p.kind == PtrKind::DeviceBuffer || p.kind == PtrKind::ConstantBuffer ||
             p.kind == PtrKind::ArgumentBuffer) &&
            p.metal_index < 31u) {
            if (!opts_.bindless) return nullptr;
            uses_buffer_va_table_ = true;
            meta_.uses_bindless = true;
            nir_def *tbl = make_bindless_handle(stage_desc_set(), 31u);
            nir_def *off = nir_imm_int(&b_, static_cast<int>(p.metal_index * 8u));
            struct _nir_load_ubo_indices idx{};
            idx.align_mul = 8u;
            idx.align_offset = 0u;
            idx.range_base = 0u;
            idx.range = 256u;
            nir_def *pair = _nir_build_load_ubo(&b_, 2, 32, tbl, off, idx);
            nir_def *va = nir_pack_64_2x32(&b_, pair);
            if (p.byte_offset) {
                uint64_t bo_c = 0;
                if (!eval_const_u64(p.byte_offset, bo_c) || bo_c != 0) {
                    const bool use_u2u64 = !legacy_v34_mode() && p.byte_offset_unsigned;
                    nir_def *off64 = (p.byte_offset->bit_size == 64)
                                         ? p.byte_offset
                                         : (use_u2u64 ? nir_u2u64(&b_, p.byte_offset)
                                                      : nir_i2i64(&b_, p.byte_offset));
                    va = nir_iadd(&b_, va, off64);
                }
            }
            return va;
        }
        return nullptr;
    }

    static constexpr uint32_t kTier2MaxTexSlots = 65536u;
    static constexpr uint32_t kTier2MaxSmpSlots = 4096u;

    nir_def *make_clamped_tier2_slot(const PointerRef &p, uint32_t limit) {
        nir_def *raw = effective_global_va(p);
        if (!raw) {
            return nir_imm_int(&b_, 0);
        }
        // Adreno 740 TPL1 wedges GX AHB if a dynamic Tier-2 bindless index walks past
        // SP_{GFX,CS}_BINDLESS_BASE[2] (65,536 x 64B) or [3] (4,096 x 64B). Validate the
        // full 64-bit handle in 32-bit halves so uninitialized values or 48-bit VAs fold
        // cleanly to reserved safe null descriptor slot 0.
        if (raw->bit_size == 64) {
            nir_def *lo = nir_unpack_64_2x32_split_x(&b_, raw);
            nir_def *hi = nir_unpack_64_2x32_split_y(&b_, raw);
            nir_def *in_range = nir_iand(&b_, nir_ieq_imm(&b_, hi, 0), nir_ult_imm(&b_, lo, limit));
            return nir_bcsel(&b_, in_range, lo, nir_imm_int(&b_, 0));
        }
        nir_def *slot32 = as_u32(raw);
        return nir_bcsel(&b_, nir_ult_imm(&b_, slot32, limit), slot32, nir_imm_int(&b_, 0));
    }

    nir_def *make_tex_bindless_handle(const PointerRef &p) {
        if (p.kind == PtrKind::GlobalAddr) {
            return make_bindless_handle_dynamic(2u, make_clamped_tier2_slot(p, kTier2MaxTexSlots));
        }
        return make_bindless_handle(stage_desc_set(), p.desc_slot);
    }

    // The width of the texture a slot holds, compared with 0. `name` is the intrinsic, for textures whose type the pointer does not carry.
    nir_def *tex_slot_is_empty(const std::string &name, const PointerRef &p) {
        uint32_t tex_dim = p.tex_dim;
        bool is_array = p.tex_array;
        if (p.kind == PtrKind::GlobalAddr || p.is_promoted_tp_argbuf) parse_tex_dim_from_intrinsic(name, tex_dim, is_array);
        return nir_ieq_imm(&b_, nir_channel(&b_, tex_base_size(p, tex_dim_to_glsl(tex_dim), is_array), 0), 0);
    }

    // The size of the texture's first level (and its layers), as integers.
    nir_def *tex_base_size(const PointerRef &p, enum glsl_sampler_dim dim, bool is_array) {
        nir_tex_instr *tex = nir_tex_instr_create(b_.shader, opts_.bindless ? 2u : 1u);
        tex->op = nir_texop_txs;
        tex->sampler_dim = (opts_.single_sample && dim == GLSL_SAMPLER_DIM_MS) ? GLSL_SAMPLER_DIM_2D : dim;
        tex->is_array = is_array;
        tex->dest_type = nir_type_uint32;
        unsigned si = 0;
        if (opts_.bindless) {
            tex->src[si++] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, make_tex_bindless_handle(p));
        } else {
            tex->texture_index = p.metal_index;
        }
        tex->src[si++] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(&b_, 0));
        nir_def_init(&tex->instr, &tex->def, nir_tex_instr_dest_size(tex), 32);
        nir_builder_instr_insert(&b_, &tex->instr);
        return &tex->def;
    }

    // Apple GPUs round a gather's coordinate to the nearest 1/256 of a texel before they take the four texels: on an M1 Pro the
    // footprint of a coordinate at a texel's centre changes 1/512 of a texel below it. Shaders rely on that (NRFV4 gathers 5x5 windows
    // at the centre of the pixel), while an interpolated coordinate can lie an ulp below the centre, which would take the texels one
    // row or column before. So half of that step is added.
    nir_def *round_gather_coord(nir_def *coord, const PointerRef &tex, const PointerRef &smp, enum glsl_sampler_dim dim, bool is_array,
                                uint32_t spatial) {
        bool pixels = false;
        if (smp.kind == PtrKind::InlineSampler) {
            for (const auto &si : meta_.inline_samplers) pixels = pixels || (si.desc_slot == smp.desc_slot && si.unnormalized_coords);
        }
        nir_def *size = pixels ? nullptr : tex_base_size(tex, dim, is_array);
        nir_def *lanes[4];
        for (uint32_t i = 0; i < coord->num_components && i < 4u; ++i) {
            lanes[i] = nir_channel(&b_, coord, i);
            if (i >= spatial) continue;
            nir_def *step = nir_imm_float(&b_, 1.0f / 512.0f);
            if (size) step = nir_fdiv(&b_, step, nir_u2f32(&b_, nir_umax_imm(&b_, nir_channel(&b_, size, i), 1)));
            lanes[i] = nir_fadd(&b_, lanes[i], step);
        }
        return nir_vec(&b_, lanes, coord->num_components);
    }

    // Adreno A6xx/A7xx `stib.b.typed` ignores NIR `image_store` src[4] (`lod`) and always writes
    // the descriptor's base mip level. For non-zero/dynamic lod writes on a direct bindless
    // texture, index into the runtime-populated per-mip descriptor table at slots 232..247.
    nir_def *make_tex_mip_write_bindless_handle(const PointerRef &p, nir_def *lod) {
        uint64_t lod_const = 0;
        if (!lod || (eval_const_u64(lod, lod_const) && lod_const == 0u)) {
            return make_tex_bindless_handle(p);
        }
        if (opts_.bindless && p.kind == PtrKind::Texture && p.metal_index < 128u) {
            if (mip_write_tex_index_ < 0) {
                mip_write_tex_index_ = static_cast<int32_t>(p.metal_index);
            } else if (mip_write_tex_index_ != static_cast<int32_t>(p.metal_index)) {
                fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                     "multiple distinct textures with non-zero/dynamic lod image writes in one shader");
                return nullptr;
            }
            meta_.uses_bindless = true;
            nir_def *clamped_lod = nir_umin(&b_, as_u32(lod), nir_imm_int(&b_, 15));
            return make_bindless_handle_dynamic(stage_desc_set(), nir_iadd_imm(&b_, clamped_lod, 232));
        }
        return make_tex_bindless_handle(p);
    }

    nir_def *make_sampler_bindless_handle(const PointerRef &p) {
        if (p.kind == PtrKind::GlobalAddr) {
            return make_bindless_handle_dynamic(3u, make_clamped_tier2_slot(p, kTier2MaxSmpSlots));
        }
        return make_bindless_handle(stage_desc_set(), p.desc_slot);
    }

    static void parse_tex_dim_from_intrinsic(const std::string &name, uint32_t &dim, bool &is_array) {
        is_array = (name.find("_array") != std::string::npos);
        if (name.find("2d_ms") != std::string::npos) {
            dim = 6u; // MS
        } else if (name.find("cube") != std::string::npos) {
            dim = 4u; // Cube
        } else if (name.find("buffer") != std::string::npos) {
            dim = 5u; // Buf
            is_array = false;
        } else if (name.find("3d") != std::string::npos) {
            dim = 3u;
            is_array = false;
        } else if (name.find("1d") != std::string::npos) {
            dim = 1u;
        } else {
            dim = 2u;
        }
    }

    static void parse_tex_type_from_opaque_name(const std::string &name, uint32_t &dim,
                                                bool &is_array, bool &is_depth) {
        parse_tex_dim_from_intrinsic(name, dim, is_array);
        is_depth = (name.find("depth") != std::string::npos);
    }

    nir_def *as_u32(nir_def *v) {
        if (!v) return nir_imm_int(&b_, 0);
        if (v->bit_size == 32) return v;
        if (v->bit_size == 1) return nir_b2i32(&b_, v);
        return nir_u2u32(&b_, v);
    }

    nir_def *as_i32_sext(nir_def *v) {
        if (!v) return nir_imm_int(&b_, 0);
        if (v->bit_size == 32) return v;
        if (v->bit_size == 1) return nir_bcsel(&b_, v, nir_imm_int(&b_, -1), nir_imm_int(&b_, 0));
        if (v->bit_size < 32) return nir_i2i32(&b_, v);
        return nir_u2u32(&b_, v);
    }

    nir_def *resize_vec(nir_def *v, uint32_t target_comps) {
        if (!v || v->num_components == target_comps) return v;
        nir_def *lanes[16];
        for (uint32_t i = 0; i < target_comps; ++i) {
            if (i < v->num_components) lanes[i] = nir_channel(&b_, v, i);
            else lanes[i] = nir_imm_zero(&b_, 1, v->bit_size);
        }
        return nir_vec(&b_, lanes, target_comps);
    }

    nir_def *cast_sysval_to_type(nir_def *v, uint32_t dst_tid) {
        uint32_t nc = 1, bs = 32;
        bool fp = false;
        if (!get_vec_info(dst_tid, nc, bs, fp)) return v;
        nir_def *r = resize_vec(v, nc);
        if (!fp && r->bit_size != bs) {
            if (bs == 1) r = nir_i2b(&b_, r);
            else if (r->bit_size == 1) r = nir_b2iN(&b_, r, bs);
            else if (bs == 16) r = nir_u2u16(&b_, r);
            else if (bs == 8) r = nir_u2u8(&b_, r);
            else if (bs == 64) r = nir_u2u64(&b_, r);
            else r = nir_u2u32(&b_, r);
        } else if (fp && r->bit_size != bs) {
            r = (bs == 16) ? nir_f2f16(&b_, r) : nir_f2f32(&b_, r);
        }
        return r;
    }

    void record_binding(uint32_t kind, const AirArgMeta &arg, uint32_t desc_slot,
                        uint32_t desc_set_override = UINT32_MAX) {
        const uint32_t ds = (desc_set_override == UINT32_MAX) ? stage_desc_set() : desc_set_override;
        const uint64_t key =
            (static_cast<uint64_t>(kind) << 32) |
            (static_cast<uint64_t>(ds & 0xFFu) << 24) | desc_slot;
        if (!recorded_bindings_.insert(key).second) return;
        NmAirBinding b{};
        b.kind = kind;
        b.metal_index = arg.location_index;
        b.desc_set = ds;
        b.desc_slot = desc_slot;
        b.access = arg.access ? arg.access : static_cast<uint32_t>(NM_AIR_ACCESS_READ);
        b.address_space = arg.address_space;
        b.tex_dim = arg.tex_dim;
        b.tex_array = arg.tex_array ? 1u : 0u;
        b.type_size = arg.type_size;
        b.buffer_size = arg.buffer_size;
        std::snprintf(b.name, sizeof(b.name), "%s", arg.arg_name.c_str());
        meta_.bindings.push_back(b);
    }

    bool bind_single_entry_arg(const AirArgMeta &arg,
                               uint32_t tid,
                               std::unordered_set<uint32_t> &explicit_frag_vars,
                               uint32_t &next_frag_var,
                               uint32_t &next_vert_attr,
                               AirVal &av,
                               bool allow_compact_slot = false) {
        auto alloc_frag_input_base = [&](uint32_t &out_base) -> bool {
            while (explicit_frag_vars.count(next_frag_var)) ++next_frag_var;
            if (next_frag_var >= 32u) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                            "fragment shader exceeds 32 varying input slots");
            }
            out_base = next_frag_var++;
            b_.shader->num_inputs = std::max(b_.shader->num_inputs, out_base + 1u);
            return true;
        };

        av = AirVal{};
        av.type_id = tid;

        if (arg.unused) {
            if (arg.kind == AirArgKind::Buffer || arg.kind == AirArgKind::Texture ||
                arg.kind == AirArgKind::Sampler || arg.kind == AirArgKind::ArgumentBuffer ||
                arg.kind == AirArgKind::VisibleFunctionTable) {
                uint32_t arr_cnt = 0, elem_tid = 0;
                bool wrapped = false;
                if (unwrap_resource_array_type(tid, arr_cnt, elem_tid, wrapped)) {
                    AirVal arr_v;
                    arr_v.type_id = wrapped ? cur_mod_->types[tid].fields[0] : tid;
                    arr_v.is_agg = true;
                    arr_v.agg.reserve(arr_cnt);
                    for (uint32_t ei = 0; ei < arr_cnt; ++ei) {
                        AirVal ev;
                        ev.type_id = elem_tid;
                        ev.is_ptr = true;
                        ev.ptr.kind = PtrKind::PredicatedOff;
                        ev.ptr.is_null_tex = true;
                        if (arg.kind == AirArgKind::Texture) ev.ptr.null_tex_cond = nir_imm_true(&b_);
                        ev.ptr.pointee_tid = cur_mod_->types[elem_tid].elem_type;
                        ev.ptr.byte_offset = nir_imm_int(&b_, 0);
                        arr_v.agg.push_back(std::move(ev));
                    }
                    if (wrapped) {
                        av.is_agg = true;
                        av.agg.push_back(std::move(arr_v));
                    } else {
                        av = std::move(arr_v);
                    }
                    return true;
                }
                av.is_ptr = true;
                av.ptr.kind = PtrKind::PredicatedOff;
                av.ptr.is_null_tex = true;
                if (arg.kind == AirArgKind::Texture) {
                    av.ptr.null_tex_cond = nir_imm_true(&b_);
                }
                av.ptr.pointee_tid = (tid < cur_mod_->types.size() && cur_mod_->types[tid].kind == TypeKind::Pointer &&
                                      !cur_mod_->types[tid].is_opaque_ptr)
                                         ? cur_mod_->types[tid].elem_type
                                         : 0;
                av.ptr.byte_offset = nir_imm_int(&b_, 0);
            } else {
                av = make_zero_val(tid);
            }
            return true;
        }

        auto bind_resource_array_if_applicable = [&](bool &handled) -> bool {
            handled = false;
            if (arg.kind != AirArgKind::Texture && arg.kind != AirArgKind::Sampler && arg.kind != AirArgKind::Buffer) {
                return true;
            }
            // Case 1: By-value array<texture2d/sampler/buffer, N> ([N x ptr] or { [N x ptr] }).
            uint32_t arr_cnt = 0, elem_tid = 0;
            bool wrapped = false;
            if (unwrap_resource_array_type(tid, arr_cnt, elem_tid, wrapped)) {
                handled = true;
                AirVal arr_v;
                arr_v.type_id = wrapped ? cur_mod_->types[tid].fields[0] : tid;
                arr_v.is_agg = true;
                arr_v.agg.reserve(arr_cnt);
                for (uint32_t ei = 0; ei < arr_cnt; ++ei) {
                    AirArgMeta elem_arg = arg;
                    elem_arg.location_index = arg.location_index + ei;
                    elem_arg.array_length = 1u;
                    AirVal ev;
                    if (!bind_single_entry_arg(elem_arg, elem_tid, explicit_frag_vars, next_frag_var, next_vert_attr, ev)) {
                        return false;
                    }
                    arr_v.agg.push_back(std::move(ev));
                }
                if (wrapped) {
                    av.is_agg = true;
                    av.agg.push_back(std::move(arr_v));
                } else {
                    av = std::move(arr_v);
                }
                return true;
            }
            // Case 2: Pointer to texture/sampler array (e.g. [N x tex*]*, { [N x tex*] }*, or tex**).
            // (Buffer pointer-to-array is handled by local PtrKind::BufferArray below.)
            if ((arg.kind == AirArgKind::Texture || arg.kind == AirArgKind::Sampler) &&
                tid < cur_mod_->types.size() && cur_mod_->types[tid].kind == TypeKind::Pointer) {
                const bool is_opaque = cur_mod_->types[tid].is_opaque_ptr;
                const uint32_t ptid = is_opaque ? 0u : cur_mod_->types[tid].elem_type;
                uint32_t p_arr_cnt = 0, p_elem_tid = 0;
                bool p_wrapped = false;
                const bool pt_is_res_arr = !is_opaque && ptid != tid &&
                                           unwrap_resource_array_type(ptid, p_arr_cnt, p_elem_tid, p_wrapped);
                const bool pt_is_ptr = !is_opaque && ptid != tid && ptid < cur_mod_->types.size() &&
                                       cur_mod_->types[ptid].kind == TypeKind::Pointer;
                if (arg.array_length > 1u || pt_is_res_arr || pt_is_ptr) {
                    handled = true;
                    const uint32_t count = std::min<uint32_t>(
                        std::max(1u, arg.array_length > 1u ? arg.array_length : (p_arr_cnt > 0u ? p_arr_cnt : 1u)),
                        64u);
                    AirArgMeta base_arg = arg;
                    base_arg.array_length = 1u;
                    const uint32_t leaf_tid = pt_is_res_arr ? p_elem_tid : (pt_is_ptr ? ptid : tid);
                    if (!bind_single_entry_arg(base_arg, leaf_tid, explicit_frag_vars, next_frag_var, next_vert_attr, av)) {
                        return false;
                    }
                    av.type_id = tid;
                    av.ptr.is_resource_array_ptr = true;
                    av.ptr.array_length = count;
                    av.ptr.pointee_tid = ptid;
                    av.ptr.byte_offset = nir_imm_int(&b_, 0);
                    for (uint32_t ei = 1u; ei < count; ++ei) {
                        AirArgMeta elem_arg = arg;
                        elem_arg.location_index = arg.location_index + ei;
                        elem_arg.array_length = 1u;
                        AirVal dummy_ev;
                        if (!bind_single_entry_arg(elem_arg, leaf_tid, explicit_frag_vars, next_frag_var, next_vert_attr, dummy_ev)) {
                            return false;
                        }
                    }
                }
            }
            return true;
        };
        {
            bool arr_handled = false;
            if (!bind_resource_array_if_applicable(arr_handled)) return false;
            if (arr_handled) return true;
        }

        switch (arg.kind) {
            case AirArgKind::Imageblock: {
                if (entry_.stage != AirStage::Compute || !opts_.bindless || imageblock_stride_ ||
                    !arg.type_size || arg.type_size>32768 || arg.address_space>4 ||
                    arg.type_name.find("layout_explicit") == std::string::npos) {
                    return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "unsupported imageblock layout or stage");
                }
                // Apple Silicon Metal imageblock_layout_explicit aligns per-pixel tile storage
                // up to an 8-byte granule (N=1..8 -> 8B, 9..16 -> 16B, 17..24 -> 24B, etc.),
                // allowing shaders like RegDenseV4/NRFV4 to reinterpret a 2-byte half imageblock
                // as half2/half4 in subsequent passes within the same threadgroup.
                imageblock_stride_ = (arg.type_size + 7u) & ~7u;
                uses_buffer_va_table_ = true;
                meta_.uses_bindless = true;
                // air.imageblock_data addresses this implicit block. It
                // is not a texture argument or a host buffer binding.
                // When the LLVM entry parameter is wrapped in `struct.metal::_imageblock_base`
                // ({ ptr addrspace(4) }), preserve the 1-field aggregate so `extractvalue %0, 0`
                // works when passing the imageblock handle to helper functions.
                AirVal ptr_val;
                ptr_val.is_ptr = true;
                ptr_val.ptr.kind = PtrKind::ThreadgroupBuffer;
                ptr_val.ptr.address_space = 4;
                ptr_val.ptr.byte_offset = nir_imm_int(&b_, 0);
                if (tid < cur_mod_->types.size() && cur_mod_->types[tid].kind == TypeKind::Struct &&
                    cur_mod_->types[tid].fields.size() == 1u) {
                    ptr_val.type_id = cur_mod_->types[tid].fields[0];
                    av.is_agg = true;
                    av.agg.push_back(std::move(ptr_val));
                } else {
                    av.is_ptr = true;
                    av.ptr = ptr_val.ptr;
                }
                break;
            }
            case AirArgKind::Buffer: {
                av.is_ptr = true;
                av.ptr.metal_index = arg.location_index;
                av.ptr.desc_slot = arg.location_index;
                av.ptr.buffer_size = arg.buffer_size;
                av.ptr.access = arg.access ? arg.access : static_cast<uint32_t>(NM_AIR_ACCESS_READ);
                av.ptr.address_space = arg.address_space;
                const bool is_opaque_buf_ptr = (tid < cur_mod_->types.size() && cur_mod_->types[tid].is_opaque_ptr);
                av.ptr.pointee_tid = (tid < cur_mod_->types.size() && cur_mod_->types[tid].kind == TypeKind::Pointer &&
                                      !is_opaque_buf_ptr)
                                         ? cur_mod_->types[tid].elem_type
                                         : 0;
                av.ptr.byte_offset = nir_imm_int(&b_, 0);
                const bool is_ptr_to_ptr =
                    !is_opaque_buf_ptr &&
                    (av.ptr.pointee_tid < cur_mod_->types.size() &&
                     cur_mod_->types[av.ptr.pointee_tid].kind == TypeKind::Pointer);
                const bool is_buf_array =
                    (arg.address_space != 3) && is_ptr_to_ptr &&
                    (arg.type_name.rfind("array_ref<", 0) == 0 ||
                     arg.array_length > 1u ||
                     arg.array_length_global_val_id != UINT32_MAX);
                if (is_buf_array) {
                    if (arg.location_index >= 31u) {
                        return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE,
                                    "buffer array base slot collides with internal VA table slot 31");
                    }
                    uint32_t max_end = 31u;
                    for (const auto &other : entry_.inputs) {
                        if (other.kind != AirArgKind::Buffer || other.address_space == 3 ||
                            other.arg_index == arg.arg_index) {
                            continue;
                        }
                        if (other.fc_pred_global_val_id != UINT32_MAX) {
                            uint32_t pv = 1u;
                            if (eval_static_global_u32(other.fc_pred_global_val_id, pv) && pv == 0u) continue;
                        }
                        uint32_t o_loc = other.location_index;
                        if (other.location_index_global_val_id != UINT32_MAX) {
                            (void)eval_static_global_u32(other.location_index_global_val_id, o_loc);
                        }
                        if (o_loc > arg.location_index) {
                            max_end = std::min(max_end, o_loc);
                        }
                    }
                    const uint32_t max_len = (arg.location_index < max_end) ? (max_end - arg.location_index) : 1u;
                    uint32_t eff_len = arg.array_length;
                    if (eff_len == 0u) {
                        eff_len = std::min(max_len, 16u);
                    } else if (eff_len == 1u && arg.type_name.rfind("array_ref<", 0) == 0 &&
                               arg.array_length_global_val_id == UINT32_MAX) {
                        eff_len = std::min(max_len, 16u);
                    }
                    eff_len = std::max(1u, std::min(eff_len, max_len));
                    av.ptr.kind = PtrKind::BufferArray;
                    av.ptr.array_length = eff_len;
                    av.ptr.access = arg.access ? arg.access
                                               : static_cast<uint32_t>(NM_AIR_ACCESS_READ | NM_AIR_ACCESS_WRITE);
                    for (uint32_t k = 0; k < eff_len; ++k) {
                        AirArgMeta sub_arg = arg;
                        sub_arg.location_index = arg.location_index + k;
                        sub_arg.array_length = 1u;
                        if (!opts_.bindless) {
                            b_.shader->info.num_ssbos = std::max(
                                b_.shader->info.num_ssbos,
                                static_cast<uint8_t>(sub_arg.location_index + 1));
                        }
                        mark_compact_slot_used(sub_arg.location_index);
                        record_binding(NM_AIR_BIND_BUFFER_DEVICE, sub_arg, sub_arg.location_index);
                    }
                } else if (arg.address_space == 3) {
                    av.ptr.kind = PtrKind::ThreadgroupBuffer;
                    if (arg.buffer_size > 0u) {
                        av.ptr.shared_base = b_.shader->info.shared_size;
                        b_.shader->info.shared_size = (b_.shader->info.shared_size + arg.buffer_size + 15u) & ~15u;
                    } else {
                        av.ptr.shared_base = 0u;
                        nir_load_const_instr *base_lc = nir_load_const_instr_create(b_.shader, 1, 32);
                        base_lc->value[0].u32 = 0u;
                        nir_builder_instr_insert(&b_, &base_lc->instr);
                        av.ptr.dyn_shared_base = &base_lc->def;
                        dyn_tg_base_lcs_.push_back(base_lc);
                    }
                    meta_.uses_shared_mem = true;
                    record_binding(NM_AIR_BIND_BUFFER_THREADGROUP, arg, arg.location_index);
                } else if (((arg.address_space == 2 && !(arg.access & NM_AIR_ACCESS_WRITE) &&
                             arg.buffer_size > 0u && arg.buffer_size <= 65536u) ||
                            (arg.arg_name == "spvDynamicOffsets" && !(arg.access & NM_AIR_ACCESS_WRITE) &&
                             arg.buffer_size <= 65536u && can_use_direct_st6_ubo()))) {
                    av.ptr.kind = PtrKind::ConstantBuffer;
                    av.ptr.argbuf_name = arg.arg_name;
                    const uint32_t direct_ubo_idx = alloc_direct_st6_ubo_idx();
                    if (direct_ubo_idx < NM_AIR_MAX_DIRECT_UBOS) {
                        av.ptr.is_direct_st6_ubo = true;
                        av.ptr.desc_slot = direct_ubo_idx;
                        record_binding(NM_AIR_BIND_BUFFER_CONSTANT, arg, direct_ubo_idx,
                                       NM_AIR_DIRECT_UBO_DESC_SET);
                    } else {
                        if (!opts_.bindless) {
                            b_.shader->info.num_ubos = std::max(b_.shader->info.num_ubos,
                                                                static_cast<uint8_t>(arg.location_index + 1));
                        }
                        mark_compact_slot_used(arg.location_index);
                        record_binding(NM_AIR_BIND_BUFFER_CONSTANT, arg, arg.location_index);
                    }
                } else {
                    av.ptr.argbuf_name = arg.arg_name;
                    if (entry_.stage == AirStage::Compute && opts_.bindless &&
                        arg.location_index < 31u &&
                        ((opts_.global_addr_buffer_mask & (1u << arg.location_index)) != 0u)) {
                        PointerRef tmp{};
                        tmp.kind = PtrKind::DeviceBuffer;
                        tmp.metal_index = arg.location_index;
                        tmp.desc_slot = arg.location_index;
                        nir_def *va = materialize_buffer_va(tmp);
                        if (!va) return false;
                        av.ptr.kind = PtrKind::GlobalAddr;
                        av.ptr.metal_index = arg.location_index;
                        av.ptr.desc_slot = arg.location_index;
                        av.ptr.global_va = va;
                        av.ptr.byte_offset = nir_imm_int(&b_, 0);
                        av.ptr.from_direct_buf_arg = true;
                    } else {
                        av.ptr.kind = PtrKind::DeviceBuffer;
                        if (!opts_.bindless) {
                            b_.shader->info.num_ssbos = std::max(b_.shader->info.num_ssbos,
                                                                 static_cast<uint8_t>(arg.location_index + 1));
                        }
                    }
                    mark_compact_slot_used(arg.location_index);
                    record_binding(NM_AIR_BIND_BUFFER_DEVICE, arg, arg.location_index);
                }
                if (tid < cur_mod_->types.size() && cur_mod_->types[tid].kind != TypeKind::Pointer) {
                    PointerRef cb_ptr = av.ptr;
                    av = AirVal{};
                    av.type_id = tid;
                    const uint32_t eff_align = arg.type_align ? arg.type_align : 4u;
                    if (!lower_load(cb_ptr, tid, eff_align, av)) return false;
                }
                break;
            }
            case AirArgKind::Texture: {
                av.is_ptr = true;
                av.ptr.kind = PtrKind::Texture;
                av.ptr.metal_index = arg.location_index;
                uint32_t tex_slot = 32u + arg.location_index;
                if (allow_compact_slot && compact_slots_enabled_ && arg.location_index < 128u) {
                    const uint32_t cs = alloc_compact_cat5_slot(1);
                    if (cs != UINT32_MAX) tex_slot = cs;
                }
                mark_compact_slot_used(tex_slot);
                av.ptr.desc_slot = tex_slot;
                av.ptr.tex_dim = arg.tex_dim;
                av.ptr.tex_array = arg.tex_array;
                av.ptr.tex_depth = arg.tex_depth;
                av.ptr.tex_signed = (arg.type_name.find("<int") != std::string::npos ||
                                     arg.type_name.find("<short") != std::string::npos ||
                                     arg.type_name.find("<char") != std::string::npos);
                av.ptr.access = arg.access ? arg.access : static_cast<uint32_t>(NM_AIR_ACCESS_READ);
                record_binding(NM_AIR_BIND_TEXTURE, arg, av.ptr.desc_slot);
                break;
            }
            case AirArgKind::Sampler: {
                av.is_ptr = true;
                av.ptr.kind = PtrKind::Sampler;
                av.ptr.metal_index = arg.location_index;
                uint32_t smp_slot = 160u + arg.location_index;
                if (allow_compact_slot && compact_slots_enabled_ && arg.location_index < 16u) {
                    const uint32_t cs = alloc_compact_cat5_slot(2);
                    if (cs != UINT32_MAX) smp_slot = cs;
                }
                mark_compact_slot_used(smp_slot);
                if (arg.location_index < 16u) {
                    compact_direct_samp_slot_[arg.location_index] = smp_slot;
                }
                av.ptr.desc_slot = smp_slot;
                record_binding(NM_AIR_BIND_SAMPLER, arg, av.ptr.desc_slot);
                break;
            }
            case AirArgKind::ArgumentBuffer: {
                av.is_ptr = true;
                av.ptr.kind = PtrKind::ArgumentBuffer;
                av.ptr.metal_index = arg.location_index;
                av.ptr.desc_slot = arg.location_index;
                av.ptr.buffer_size = arg.buffer_size;
                av.ptr.access = arg.access ? arg.access : static_cast<uint32_t>(NM_AIR_ACCESS_READ);
                av.ptr.address_space = arg.address_space;
                av.ptr.pointee_tid = (tid < cur_mod_->types.size() && cur_mod_->types[tid].kind == TypeKind::Pointer)
                                         ? cur_mod_->types[tid].elem_type
                                         : 0;
                av.ptr.argbuf_fields = std::make_shared<std::vector<AirArgBufField>>(arg.argbuf_fields);
                av.ptr.argbuf_name = arg.arg_name;
                av.ptr.byte_offset = nir_imm_int(&b_, 0);
                const uint32_t direct_ubo_idx =
                    (opts_.tier2_argbuf && arg.buffer_size <= 524272u) ? alloc_direct_st6_ubo_idx() : UINT32_MAX;
                if (direct_ubo_idx < NM_AIR_MAX_DIRECT_UBOS) {
                    av.ptr.is_direct_st6_ubo = true;
                    av.ptr.desc_slot = direct_ubo_idx;
                    record_binding(NM_AIR_BIND_ARGUMENT_BUFFER, arg, direct_ubo_idx,
                                   NM_AIR_DIRECT_UBO_DESC_SET);
                } else {
                    if (!opts_.bindless) {
                        b_.shader->info.num_ubos = std::max(b_.shader->info.num_ubos,
                                                            static_cast<uint8_t>(arg.location_index + 1));
                    }
                    mark_compact_slot_used(arg.location_index);
                    record_binding(NM_AIR_BIND_ARGUMENT_BUFFER, arg, arg.location_index);
                }
                break;
            }
            case AirArgKind::VisibleFunctionTable: {
                av.is_ptr = true;
                av.ptr.kind = PtrKind::VisibleFuncTable;
                av.ptr.metal_index = arg.location_index;
                av.ptr.vft_location = arg.location_index;
                av.ptr.desc_slot = arg.location_index;
                av.ptr.byte_offset = nir_imm_int(&b_, 0);
                mark_compact_slot_used(arg.location_index);
                record_binding(NM_AIR_BIND_VISIBLE_FN_TABLE, arg, arg.location_index);
                break;
            }
            case AirArgKind::VertexId:
                av.ssa = cast_sysval_to_type(nir_load_vertex_id(&b_), tid);
                break;
            case AirArgKind::InstanceId:
                av.ssa = cast_sysval_to_type(nir_load_instance_id(&b_), tid);
                break;
            case AirArgKind::BaseVertex:
                av.ssa = cast_sysval_to_type(nir_load_base_vertex(&b_), tid);
                break;
            case AirArgKind::BaseInstance:
                av.ssa = cast_sysval_to_type(nir_load_base_instance(&b_), tid);
                break;
            case AirArgKind::AmplificationId:
                if (entry_.stage == AirStage::Compute) {
                    return fail(NM_AIR_ERR_UNSUPPORTED_STAGE,
                                "air.amplification_id is not valid in compute shaders");
                }
                // NativeAdrenoMetalV2 exposes maxVertexAmplificationCount = 1 (single view).
                av.ssa = cast_sysval_to_type(nir_imm_int(&b_, 0), tid);
                break;
            case AirArgKind::AmplificationCount:
                if (entry_.stage == AirStage::Compute) {
                    return fail(NM_AIR_ERR_UNSUPPORTED_STAGE,
                                "air.amplification_count is not valid in compute shaders");
                }
                // NativeAdrenoMetalV2 exposes maxVertexAmplificationCount = 1 (single view).
                av.ssa = cast_sysval_to_type(nir_imm_int(&b_, 1), tid);
                break;
            case AirArgKind::Position:
                av.ssa = cast_sysval_to_type(nir_load_frag_coord(&b_), tid);
                break;
            case AirArgKind::FrontFacing:
                av.ssa = cast_sysval_to_type(nir_load_front_face(&b_, 1), tid);
                break;
            case AirArgKind::SampleId:
                av.ssa = cast_sysval_to_type(
                    opts_.single_sample ? nir_imm_int(&b_, 0) : nir_load_sample_id(&b_), tid);
                break;
            case AirArgKind::SampleMask:
                av.ssa = cast_sysval_to_type(
                    opts_.single_sample ? nir_imm_int(&b_, 1) : nir_load_sample_mask_in(&b_), tid);
                break;
            case AirArgKind::PointCoord: {
                uint32_t pbase = 0;
                if (!alloc_frag_input_base(pbase)) return false;
                struct _nir_load_barycentric_pixel_indices bidx{};
                bidx.interp_mode = INTERP_MODE_SMOOTH;
                nir_def *bary = _nir_build_load_barycentric_pixel(&b_, 32, bidx);
                struct _nir_load_interpolated_input_indices idx{};
                idx.base = static_cast<int>(pbase);
                idx.component = 0;
                idx.dest_type = nir_type_float32;
                idx.io_semantics.location = VARYING_SLOT_PNTC;
                idx.io_semantics.num_slots = 1;
                nir_def *pc = _nir_build_load_interpolated_input(&b_, 2, 32, bary, nir_imm_int(&b_, 0), idx);
                av.ssa = cast_sysval_to_type(pc, tid);
                break;
            }
            case AirArgKind::LayerId: {
                uint32_t lbase = 0;
                if (!alloc_frag_input_base(lbase)) return false;
                struct _nir_load_input_indices idx{};
                idx.base = static_cast<int>(lbase);
                idx.range = 1;
                idx.dest_type = nir_type_uint32;
                idx.io_semantics.location = VARYING_SLOT_LAYER;
                idx.io_semantics.num_slots = 1;
                av.ssa = cast_sysval_to_type(_nir_build_load_input(&b_, 1, 32, nir_imm_int(&b_, 0), idx), tid);
                break;
            }
            case AirArgKind::ViewportIndex: {
                uint32_t vbase = 0;
                if (!alloc_frag_input_base(vbase)) return false;
                struct _nir_load_input_indices idx{};
                idx.base = static_cast<int>(vbase);
                idx.range = 1;
                idx.dest_type = nir_type_uint32;
                idx.io_semantics.location = VARYING_SLOT_VIEWPORT;
                idx.io_semantics.num_slots = 1;
                av.ssa = cast_sysval_to_type(_nir_build_load_input(&b_, 1, 32, nir_imm_int(&b_, 0), idx), tid);
                break;
            }
            case AirArgKind::PrimitiveId: {
                if (entry_.stage == AirStage::Fragment) {
                    // Freedreno ir3 expects Fragment PrimitiveId as a flat VPC varying input
                    // (VARYING_SLOT_PRIMITIVE_ID, Mesa tu_shader.cc:248-251 / ir3_compiler_nir.c:5129)
                    // so ir3 sets reads_primid, allocates a real VPC inloc (flat.b), and exposes
                    // fs_primid_loc to pm4-a740 (VPC_PS_CNTL.primidloc + PC_PS_CNTL.primitiveiden).
                    uint32_t pbase = 0;
                    if (!alloc_frag_input_base(pbase)) return false;
                    struct _nir_load_input_indices idx{};
                    idx.base = static_cast<int>(pbase);
                    idx.range = 1;
                    idx.dest_type = nir_type_uint32;
                    idx.io_semantics.location = VARYING_SLOT_PRIMITIVE_ID;
                    idx.io_semantics.num_slots = 1;
                    av.ssa = cast_sysval_to_type(_nir_build_load_input(&b_, 1, 32, nir_imm_int(&b_, 0), idx), tid);
                } else {
                    av.ssa = cast_sysval_to_type(nir_load_primitive_id(&b_), tid);
                }
                break;
            }
            case AirArgKind::RenderTargetInput: {
                uint32_t nc = 4, bs = 32;
                bool fp = true;
                get_vec_info(tid, nc, bs, fp);
                const uint32_t rt_idx = arg.location_index & 7u;
                const uint32_t fb_slot = 192u + arg.location_index;
                meta_.fb_fetch_mask |= (1u << rt_idx);
                record_binding(NM_AIR_BIND_FRAMEBUFFER_FETCH, arg, fb_slot);
                nir_def *fc = nir_load_frag_coord(&b_);
                nir_def *px = nir_f2i32(&b_, nir_channels(&b_, fc, 0x3));
                const bool is_ms_fb = !opts_.single_sample &&
                                      (arg.tex_dim == 6u || arg.sample_interp ||
                                       (entry_.stage == AirStage::Fragment &&
                                        (opts_.raster_sample_count > 1u || opts_.local_size_override[0] > 1u)));
                // OPT-NM1 (Mesa Turnip tu_shader.cc:536): When bindless is active (all normal textures
                // use bindless handles), lower [[color(i)]] framebuffer fetch to non-bindless
                // SB6_FS_TEX slot i (0..7) so pm4-a740 can bind TILE6_2 @ GMEM_BASE in GMEM passes
                // (or Sysmem descriptors in Sysmem passes) via CP_LOAD_STATE6_FRAG +
                // SP_PS_TEXMEMOBJ_BASE without forcing SYSMEM or mutating bindless tables.
                nir_tex_instr *tex = nir_tex_instr_create(b_.shader, 2u);
                tex->op = is_ms_fb ? nir_texop_txf_ms : nir_texop_txf;
                tex->sampler_dim = is_ms_fb ? GLSL_SAMPLER_DIM_MS : GLSL_SAMPLER_DIM_2D;
                tex->coord_components = 2;
                tex->dest_type = fp ? static_cast<nir_alu_type>(nir_type_float | bs)
                                    : static_cast<nir_alu_type>(nir_type_uint | bs);
                if (opts_.bindless) {
                    tex->texture_index = rt_idx;
                    tex->sampler_index = 0u;
                    BITSET_SET(b_.shader->info.textures_used, rt_idx);
                    BITSET_SET(b_.shader->info.textures_used_by_txf, rt_idx);
                    if (b_.shader->info.num_textures < rt_idx + 1u) {
                        b_.shader->info.num_textures = rt_idx + 1u;
                    }
                } else {
                    tex->texture_index = fb_slot;
                    tex->sampler_index = 0u;
                }
                unsigned si = 0;
                tex->src[si++] = nir_tex_src_for_ssa(nir_tex_src_coord, px);
                if (is_ms_fb) {
                    tex->src[si++] = nir_tex_src_for_ssa(nir_tex_src_ms_index, nir_load_sample_id(&b_));
                } else {
                    tex->src[si++] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(&b_, 0));
                }
                nir_def_init(&tex->instr, &tex->def, 4, bs);
                nir_builder_instr_insert(&b_, &tex->instr);
                av.ssa = (nc < 4u) ? nir_channels(&b_, &tex->def, (1u << nc) - 1u) : &tex->def;
                break;
            }
            case AirArgKind::ThreadPosInGrid: {
                nir_def *gid = nir_iadd(&b_,
                                        nir_imul(&b_, nir_load_workgroup_id(&b_), nir_load_workgroup_size(&b_)),
                                        nir_load_local_invocation_id(&b_));
                av.ssa = cast_sysval_to_type(gid, tid);
                break;
            }
            case AirArgKind::ThreadPosInThreadgroup:
                av.ssa = cast_sysval_to_type(nir_load_local_invocation_id(&b_), tid);
                break;
            case AirArgKind::ThreadgroupPosInGrid:
                av.ssa = cast_sysval_to_type(nir_load_workgroup_id(&b_), tid);
                break;
            case AirArgKind::ThreadsPerThreadgroup:
                av.ssa = cast_sysval_to_type(nir_load_workgroup_size(&b_), tid);
                break;
            case AirArgKind::ThreadgroupsPerGrid:
                av.ssa = cast_sysval_to_type(nir_load_num_workgroups(&b_), tid);
                break;
            case AirArgKind::ThreadIndexInThreadgroup:
                av.ssa = cast_sysval_to_type(nir_load_local_invocation_index(&b_), tid);
                break;
            case AirArgKind::ThreadIndexInSimdgroup:
                meta_.uses_subgroups = true;
                av.ssa = cast_sysval_to_type(
                    simd32_multi_group() ? nir_iand_imm(&b_, nir_load_subgroup_invocation(&b_), 31)
                                         : nir_load_subgroup_invocation(&b_),
                    tid);
                break;
            case AirArgKind::SimdgroupIndexInThreadgroup:
                meta_.uses_subgroups = true;
                av.ssa = cast_sysval_to_type(
                    simd32_single_group()
                        ? nir_imm_int(&b_, 0)
                        : (simd32() ? nir_ushr_imm(&b_, nir_load_local_invocation_index(&b_), 5)
                                    : nir_load_subgroup_id(&b_)),
                    tid);
                break;
            case AirArgKind::ThreadsPerSimdgroup:
                meta_.uses_subgroups = true;
                av.ssa = cast_sysval_to_type(
                    simd32() ? nir_imm_int(&b_, 32)
                                   : nir_load_subgroup_size(&b_),
                    tid);
                break;
            case AirArgKind::SimdgroupsPerThreadgroup:
                meta_.uses_subgroups = true;
                if (simd32_single_group()) {
                    av.ssa = cast_sysval_to_type(nir_imm_int(&b_, 1), tid);
                } else if (simd32()) {
                    nir_def *wgs = nir_load_workgroup_size(&b_);
                    nir_def *tot = nir_imul(&b_, nir_channel(&b_, wgs, 0),
                                            nir_imul(&b_, nir_channel(&b_, wgs, 1), nir_channel(&b_, wgs, 2)));
                    av.ssa = cast_sysval_to_type(nir_ushr_imm(&b_, nir_iadd_imm(&b_, tot, 31), 5), tid);
                } else {
                    av.ssa = cast_sysval_to_type(nir_load_num_subgroups(&b_), tid);
                }
                break;
            case AirArgKind::ThreadIndexInQuadgroup:
                meta_.uses_subgroups = true;
                av.ssa = cast_sysval_to_type(nir_iand_imm(&b_, nir_load_subgroup_invocation(&b_), 3), tid);
                break;
            case AirArgKind::QuadgroupIndexInThreadgroup:
                if (entry_.stage != AirStage::Compute) {
                    return fail(NM_AIR_ERR_UNSUPPORTED_STAGE,
                                "air.quadgroup_index_in_threadgroup is only valid in compute shaders");
                }
                meta_.uses_subgroups = true;
                av.ssa = cast_sysval_to_type(nir_ushr_imm(&b_, nir_load_local_invocation_index(&b_), 2), tid);
                break;
            case AirArgKind::ThreadsPerQuadgroup:
                meta_.uses_subgroups = true;
                av.ssa = cast_sysval_to_type(nir_imm_int(&b_, 4), tid);
                break;
            case AirArgKind::QuadgroupsPerThreadgroup: {
                if (entry_.stage != AirStage::Compute) {
                    return fail(NM_AIR_ERR_UNSUPPORTED_STAGE,
                                "air.quadgroups_per_threadgroup is only valid in compute shaders");
                }
                meta_.uses_subgroups = true;
                nir_def *wgs = nir_load_workgroup_size(&b_);
                nir_def *n = nir_imul(&b_, nir_imul(&b_, nir_channel(&b_, wgs, 0), nir_channel(&b_, wgs, 1)),
                                      nir_channel(&b_, wgs, 2));
                av.ssa = cast_sysval_to_type(nir_ushr_imm(&b_, nir_iadd_imm(&b_, n, 3), 2), tid);
                break;
            }
            case AirArgKind::GridSize: {
                nir_def *bg = nir_load_base_workgroup_id(&b_, 32);
                nir_def *nwg = nir_load_num_workgroups(&b_);
                nir_def *wgs = nir_load_workgroup_size(&b_);
                nir_def *uniform_grid = nir_imul(&b_, nwg, wgs);
                nir_def *grid_sz = nir_bcsel(&b_, nir_ine_imm(&b_, bg, 0), bg, uniform_grid);
                av.ssa = cast_sysval_to_type(grid_sz, tid);
                break;
            }
            case AirArgKind::VertexInput: {
                uint32_t nc = 1, bs = 32;
                bool fp = false;
                get_vec_info(tid, nc, bs, fp);
                const uint32_t loc = arg.has_location_index ? arg.location_index : next_vert_attr;
                next_vert_attr = std::max(next_vert_attr, loc + 1);
                meta_.vertex_float_input_by_slot[VERT_ATTRIB_GENERIC0 + loc] = fp ? 1u : 0u;
                // On Adreno A6XX/A7XX, VFD_DEST_CNTL_INSTR has no HALF_PRECISION bit — VFD always
                // unpacks vertex attributes into 32-bit full registers (rN.c). Always load 32-bit
                // in NIR and narrow to the target AIR type afterwards (v8 / #403).
                const uint32_t load_bs = (bs < 32u) ? 32u : bs;
                const bool is_signed_int = !fp && (starts_with(arg.type_name, "char") ||
                                                   starts_with(arg.type_name, "short") ||
                                                   starts_with(arg.type_name, "int"));
                struct _nir_load_input_indices idx{};
                idx.base = static_cast<int>(loc);
                idx.range = 1;
                idx.component = 0;
                idx.dest_type = fp ? static_cast<nir_alu_type>(nir_type_float | load_bs)
                                   : static_cast<nir_alu_type>((is_signed_int ? nir_type_int : nir_type_uint) | load_bs);
                idx.io_semantics.location = VERT_ATTRIB_GENERIC0 + loc;
                idx.io_semantics.num_slots = 1;
                nir_def *raw = _nir_build_load_input(&b_, nc, load_bs, nir_imm_int(&b_, 0), idx);
                if (bs < 32u) {
                    if (fp) {
                        av.ssa = nir_f2f16(&b_, raw);
                    } else if (bs == 1u) {
                        av.ssa = nir_ine_imm(&b_, raw, 0);
                    } else {
                        av.ssa = is_signed_int ? nir_i2iN(&b_, raw, bs) : nir_u2uN(&b_, raw, bs);
                    }
                } else {
                    av.ssa = raw;
                }
                b_.shader->num_inputs = std::max(b_.shader->num_inputs, loc + 1);
                if (!arg.arg_name.empty()) {
                    meta_.input_name_by_slot[VERT_ATTRIB_GENERIC0 + loc] = arg.arg_name;
                }
                break;
            }
            case AirArgKind::FragmentInput: {
                uint32_t loc = 0;
                uint32_t parsed_locn = 0;
                if (parse_user_locn_tag(arg.stage_io_tag, parsed_locn)) {
                    if (parsed_locn >= 32u) {
                        return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                                    "fragment input varying location out of range: " + arg.stage_io_tag);
                    }
                    loc = parsed_locn;
                } else if (arg.has_location_index) {
                    if (arg.location_index >= 32u) {
                        return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                                    "fragment input varying location out of range: " +
                                        std::to_string(arg.location_index));
                    }
                    loc = arg.location_index;
                } else {
                    if (!alloc_frag_input_base(loc)) return false;
                }
                uint32_t nc = 1, bs = 32;
                bool fp = false;
                get_vec_info(tid, nc, bs, fp);
                const unsigned imode = (arg.interp == AirInterpMode::Flat)
                                           ? INTERP_MODE_FLAT
                                           : (arg.interp == AirInterpMode::NoPerspective
                                                  ? INTERP_MODE_NOPERSPECTIVE
                                                  : INTERP_MODE_SMOOTH);
                const uint32_t vslot = VARYING_SLOT_VAR0 + loc;
                meta_.input_interp_by_slot[vslot] =
                    (imode == INTERP_MODE_FLAT) ? 1u : ((imode == INTERP_MODE_NOPERSPECTIVE) ? 2u : 0u);
                if (starts_with(arg.stage_io_tag, "user(") || starts_with(arg.stage_io_tag, "generated(")) {
                    meta_.input_name_by_slot[vslot] = arg.stage_io_tag;
                }
                if (imode == INTERP_MODE_FLAT) {
                    // On Adreno A6XX/A7XX, VPC always carries 32-bit values and flat.b cannot
                    // downconvert f32->f16 (Mesa ir3_nir.c:1012-1018). Load flat <32-bit varyings
                    // as 32-bit and narrow in NIR (v8 / #403).
                    const uint32_t load_bs = (bs < 32u) ? 32u : bs;
                    const bool is_signed_int = !fp && (starts_with(arg.type_name, "char") ||
                                                       starts_with(arg.type_name, "short") ||
                                                       starts_with(arg.type_name, "int"));
                    struct _nir_load_input_indices idx{};
                    idx.base = static_cast<int>(loc);
                    idx.range = 1;
                    idx.component = 0;
                    idx.dest_type = fp ? static_cast<nir_alu_type>(nir_type_float | load_bs)
                                       : static_cast<nir_alu_type>((is_signed_int ? nir_type_int : nir_type_uint) | load_bs);
                    idx.io_semantics.location = vslot;
                    idx.io_semantics.num_slots = 1;
                    nir_def *raw = _nir_build_load_input(&b_, nc, load_bs, nir_imm_int(&b_, 0), idx);
                    if (bs < 32u) {
                        if (fp) {
                            av.ssa = nir_f2f16(&b_, raw);
                        } else if (bs == 1u) {
                            av.ssa = nir_ine_imm(&b_, raw, 0);
                        } else {
                            av.ssa = is_signed_int ? nir_i2iN(&b_, raw, bs) : nir_u2uN(&b_, raw, bs);
                        }
                    } else {
                        av.ssa = raw;
                    }
                } else {
                    nir_def *bary = nullptr;
                    if (arg.sample_interp) {
                        struct _nir_load_barycentric_sample_indices bi{};
                        bi.interp_mode = imode;
                        bary = _nir_build_load_barycentric_sample(&b_, 32, bi);
                    } else if (arg.centroid_interp) {
                        struct _nir_load_barycentric_centroid_indices bi{};
                        bi.interp_mode = imode;
                        bary = _nir_build_load_barycentric_centroid(&b_, 32, bi);
                    } else {
                        struct _nir_load_barycentric_pixel_indices bi{};
                        bi.interp_mode = imode;
                        bary = _nir_build_load_barycentric_pixel(&b_, 32, bi);
                    }
                    struct _nir_load_interpolated_input_indices idx{};
                    idx.base = static_cast<int>(loc);
                    idx.component = 0;
                    idx.dest_type = nir_alu_type_for(tid);
                    idx.io_semantics.location = vslot;
                    idx.io_semantics.num_slots = 1;
                    av.ssa = _nir_build_load_interpolated_input(&b_, nc, bs, bary, nir_imm_int(&b_, 0), idx);
                }
                b_.shader->num_inputs = std::max(b_.shader->num_inputs, loc + 1);
                break;
            }
            default:
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                            "unsupported AIR entry argument metadata for arg " +
                                std::to_string(arg.arg_index) + " (" + arg.arg_name + ")" +
                                " phase=AIR-entry kind=" + std::to_string(static_cast<unsigned>(arg.kind)) +
                                " type=" + arg.type_name + " addrspace=" + std::to_string(arg.address_space) +
                                " size=" + std::to_string(arg.type_size) + " access=" + std::to_string(arg.access));
        }
        return true;
    }

    // Pre-scan an unbounded addrspace(2) read-only buffer argument (e.g. MoltenVK/DXVK
    // buffer(19) spvDynamicOffsets with buffer_size == 0): if every derived pointer in `fn`
    // is a constant non-negative byte-offset GEP/BitCast/AddrSpaceCast feeding only Loads
    // within 64 KiB (never stored, escaped, or dynamically indexed), infer its tight 16B-aligned
    // byte size so it lowers to UBO `ldc.u` (shared regs, zero GPRs -> unlocks EARLYPREAMBLE
    // and ldg.k base rematerialization!) instead of `isam.v` SSBO loads.
    bool infer_const_addrspace2_buffer_size(const AirFunction &fn,
                                            uint32_t arg_vid,
                                            uint32_t &out_size) const {
        static const bool sDisableUboPromote = []() {
            const char *e = std::getenv("NM_AIR_DISABLE_UBO_PROMOTE");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        if (sDisableUboPromote || arg_vid == 0u) return false;

        std::unordered_map<uint32_t, uint64_t> ptr_off;
        ptr_off.emplace(arg_vid, 0ULL);

        auto try_const_gep_off = [&](const AirInst &inst, uint64_t base_off, uint64_t &res_off) -> bool {
            uint64_t off = base_off;
            uint32_t cur_tid = inst.aux_type_id;
            for (size_t i = 1; i < inst.operands.size(); ++i) {
                const AirConstant *ic = cur_mod_->lookup_constant(&fn, inst.operands[i]);
                int64_t idx_val = 0;
                if (ic && ic->kind == ValueKind::ConstNull) {
                    idx_val = 0;
                } else if (ic && ic->kind == ValueKind::ConstInt) {
                    const uint32_t ibw = (ic->type_id < cur_mod_->types.size() &&
                                          cur_mod_->types[ic->type_id].kind == TypeKind::Integer)
                                             ? cur_mod_->types[ic->type_id].bit_width
                                             : 64u;
                    idx_val = sext_bits(ic->int_val, ibw);
                } else {
                    return false;
                }
                if (idx_val < 0) return false;
                if (i == 1) {
                    const uint32_t stride = cur_mod_->type_size_bytes(cur_tid);
                    if (stride == 0u && idx_val != 0) return false;
                    const uint64_t delta = static_cast<uint64_t>(idx_val) * static_cast<uint64_t>(stride);
                    if (delta > 65536ULL || off > 65536ULL - delta) return false;
                    off += delta;
                } else {
                    if (cur_tid >= cur_mod_->types.size()) return false;
                    const AirType &ct = cur_mod_->types[cur_tid];
                    if (ct.kind == TypeKind::Array) {
                        const uint32_t esz = cur_mod_->type_size_bytes(ct.elem_type);
                        const uint32_t eal = cur_mod_->type_align_bytes(ct.elem_type);
                        const uint32_t stride = (eal > 1u) ? ((esz + eal - 1u) & ~(eal - 1u)) : esz;
                        const uint64_t delta = static_cast<uint64_t>(idx_val) * static_cast<uint64_t>(stride);
                        if (delta > 65536ULL || off > 65536ULL - delta) return false;
                        off += delta;
                        cur_tid = ct.elem_type;
                    } else if (ct.kind == TypeKind::Vector) {
                        const uint32_t stride = cur_mod_->type_size_bytes(ct.elem_type);
                        const uint64_t delta = static_cast<uint64_t>(idx_val) * static_cast<uint64_t>(stride);
                        if (delta > 65536ULL || off > 65536ULL - delta) return false;
                        off += delta;
                        cur_tid = ct.elem_type;
                    } else if (ct.kind == TypeKind::Struct) {
                        const uint32_t fi = static_cast<uint32_t>(idx_val);
                        if (fi >= ct.fields.size()) return false;
                        const uint32_t foff = cur_mod_->struct_field_offset(cur_tid, fi);
                        if (foff > 65536ULL || off > 65536ULL - foff) return false;
                        off += foff;
                        cur_tid = ct.fields[fi];
                    } else {
                        return false;
                    }
                }
            }
            res_off = off;
            return true;
        };

        bool changed = true;
        for (int iter = 0; iter < 8 && changed; ++iter) {
            changed = false;
            for (const auto &bb : fn.blocks) {
                for (const auto &inst : bb.insts) {
                    if (inst.value_id == 0u || inst.operands.empty()) continue;
                    auto it = ptr_off.find(inst.operands[0]);
                    if (it == ptr_off.end()) continue;
                    if (inst.kind == InstKind::Cast && (inst.opcode == 11u || inst.opcode == 12u) &&
                        inst.type_id < cur_mod_->types.size() &&
                        cur_mod_->types[inst.type_id].kind == TypeKind::Pointer) {
                        if (ptr_off.emplace(inst.value_id, it->second).second) changed = true;
                    } else if (inst.kind == InstKind::Gep) {
                        uint64_t goff = 0;
                        if (!try_const_gep_off(inst, it->second, goff)) return false;
                        if (ptr_off.emplace(inst.value_id, goff).second) changed = true;
                    }
                }
            }
        }

        uint64_t max_end = 0;
        bool saw_load = false;
        for (const auto &bb : fn.blocks) {
            for (const auto &inst : bb.insts) {
                bool touches = false;
                if (inst.br_is_cond && ptr_off.count(inst.br_cond_val)) touches = true;
                if (inst.callee_val_id != 0u && ptr_off.count(inst.callee_val_id)) touches = true;
                for (uint32_t op : inst.operands) {
                    if (ptr_off.count(op)) {
                        touches = true;
                        break;
                    }
                }
                if (!touches) {
                    for (const auto &p : inst.phi) {
                        if (ptr_off.count(p.val_id)) {
                            touches = true;
                            break;
                        }
                    }
                }
                if (!touches) continue;

                if (inst.kind == InstKind::Load && inst.operands.size() >= 1u &&
                    ptr_off.count(inst.operands[0])) {
                    const uint32_t sz = cur_mod_->type_size_bytes(inst.type_id);
                    const uint64_t base_off = ptr_off[inst.operands[0]];
                    if (sz == 0u || sz > 65536u || base_off > 65536ULL - sz) return false;
                    max_end = std::max(max_end, base_off + sz);
                    saw_load = true;
                } else if (inst.kind == InstKind::Gep && inst.operands.size() >= 1u &&
                           ptr_off.count(inst.operands[0]) && ptr_off.count(inst.value_id)) {
                    // Verify no index operand is itself a tracked pointer.
                    for (size_t i = 1; i < inst.operands.size(); ++i) {
                        if (ptr_off.count(inst.operands[i])) return false;
                    }
                } else if (inst.kind == InstKind::Cast && inst.operands.size() == 1u &&
                           ptr_off.count(inst.operands[0]) && ptr_off.count(inst.value_id)) {
                    // Tracked BitCast / AddrSpaceCast.
                } else {
                    return false;
                }
            }
        }

        if (!saw_load || max_end == 0ULL || max_end > 65536ULL) return false;
        const uint64_t aligned = (max_end + 15ULL) & ~15ULL;
        if (aligned > 65536ULL) return false;
        out_size = static_cast<uint32_t>(aligned);
        return true;
    }

    bool bind_entry_args(const AirFunction &fn, std::unordered_map<uint32_t, AirVal> &vals) {
        uint32_t next_frag_var = 0;
        uint32_t next_vert_attr = 0;
        std::unordered_set<uint32_t> explicit_frag_vars;
        for (const auto &raw_a : entry_.inputs) {
            if (raw_a.kind != AirArgKind::FragmentInput || raw_a.unused) continue;
            if (raw_a.fc_pred_global_val_id != UINT32_MAX) {
                uint32_t pv = 1;
                if (eval_static_global_u32(raw_a.fc_pred_global_val_id, pv) && pv == 0u) continue;
            }
            uint32_t locn = 0;
            if (parse_user_locn_tag(raw_a.stage_io_tag, locn)) {
                explicit_frag_vars.insert(locn);
            } else if (raw_a.has_location_index) {
                uint32_t lv = raw_a.location_index;
                if (raw_a.location_index_global_val_id != UINT32_MAX) {
                    (void)eval_static_global_u32(raw_a.location_index_global_val_id, lv);
                }
                explicit_frag_vars.insert(lv);
            }
        }

        reset_compact_slot_allocator(can_compact_bindless_slots());

        struct ResolvedEntryArg {
            AirArgMeta arg;
            uint32_t vid = 0u;
            uint32_t tid = 0u;
            uint8_t pass = 0u; // 0 = non-tex/smp + arrays, 1 = scalar Sampler, 2 = scalar Texture
        };
        std::vector<ResolvedEntryArg> resolved_args;
        resolved_args.reserve(entry_.inputs.size());
        for (const auto &raw_arg : entry_.inputs) {
            if (raw_arg.arg_index >= fn.arg_value_ids.size()) continue;
            AirArgMeta arg = raw_arg;
            if (arg.fc_pred_global_val_id != UINT32_MAX) {
                uint32_t pv = 1;
                if (eval_static_global_u32(arg.fc_pred_global_val_id, pv) && pv == 0u) {
                    arg.unused = true;
                }
            }
            if (arg.location_index_global_val_id != UINT32_MAX) {
                uint32_t lv = 0;
                if (eval_static_global_u32(arg.location_index_global_val_id, lv)) {
                    arg.location_index = lv;
                    arg.has_location_index = true;
                }
            }
            if (arg.array_length_global_val_id != UINT32_MAX) {
                uint32_t al = 1;
                if (eval_static_global_u32(arg.array_length_global_val_id, al)) {
                    arg.array_length = std::max(1u, al);
                } else {
                    arg.array_length = 0u;
                }
            }

            const uint32_t vid = fn.arg_value_ids[arg.arg_index];
            const uint32_t tid = fn.arg_type_ids[arg.arg_index];
            if (!arg.unused && arg.kind == AirArgKind::Buffer &&
                arg.address_space == 2 && !(arg.access & NM_AIR_ACCESS_WRITE) &&
                arg.buffer_size == 0u) {
                uint32_t inferred_sz = 0u;
                if (infer_const_addrspace2_buffer_size(fn, vid, inferred_sz)) {
                    arg.buffer_size = inferred_sz;
                }
            }
            uint8_t pass = 0u;
            if (compact_slots_enabled_ && !arg.unused &&
                (arg.kind == AirArgKind::Sampler || arg.kind == AirArgKind::Texture)) {
                uint32_t ac = 0u, et = 0u;
                bool wr = false;
                bool is_arr = (arg.array_length > 1u) || unwrap_resource_array_type(tid, ac, et, wr);
                if (!is_arr && tid < cur_mod_->types.size() && cur_mod_->types[tid].kind == TypeKind::Pointer &&
                    !cur_mod_->types[tid].is_opaque_ptr) {
                    const uint32_t ptid = cur_mod_->types[tid].elem_type;
                    uint32_t pac = 0u, pet = 0u;
                    bool pwr = false;
                    if (ptid != tid && ptid < cur_mod_->types.size() &&
                        (unwrap_resource_array_type(ptid, pac, pet, pwr) ||
                         cur_mod_->types[ptid].kind == TypeKind::Pointer)) {
                        is_arr = true;
                    }
                }
                if (!is_arr) {
                    pass = (arg.kind == AirArgKind::Sampler) ? 1u : 2u;
                }
            }
            resolved_args.push_back(ResolvedEntryArg{std::move(arg), vid, tid, pass});
        }
        // Pass 0: buffers/argbufs/VFTs/stage I/O/resource arrays (preserves exact varying/attr indices
        // and reserves all fixed bindless buffer/array slots before compacting scalar samplers/textures).
        // Pass 1: scalar samplers (highest priority for <16 CAT5_BINDLESS_IMM).
        // Pass 2: scalar textures (second priority for <16 CAT5_BINDLESS_IMM).
        for (uint8_t cur_pass = 0u; cur_pass <= 2u; ++cur_pass) {
            for (const auto &ra : resolved_args) {
                if (ra.pass != cur_pass) continue;
                AirVal av;
                const bool allow_compact = (cur_pass > 0u);
                if (!bind_single_entry_arg(ra.arg, ra.tid, explicit_frag_vars, next_frag_var, next_vert_attr,
                                           av, allow_compact)) {
                    return false;
                }
                vals[ra.vid] = std::move(av);
            }
        }
        return true;
    }

    AirVal make_zero_val(uint32_t tid) {
        if (!bf16_lowering_enabled() && type_uses_bfloat(tid)) {
            fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "unsupported LLVM bfloat type (BF16 lowering not implemented)");
            return AirVal{};
        }
        AirVal av;
        av.type_id = tid;
        if (tid >= cur_mod_->types.size()) {
            av.ssa = nir_imm_int(&b_, 0);
            return av;
        }
        const AirType &t = cur_mod_->types[tid];
        if (t.kind == TypeKind::Struct) {
            av.is_agg = true;
            av.agg.reserve(t.fields.size());
            for (uint32_t f : t.fields) av.agg.push_back(make_zero_val(f));
            return av;
        }
        if (t.kind == TypeKind::Array || is_non_nir_vector_type(tid)) {
            av.is_agg = true;
            const size_t n = std::min<size_t>(static_cast<size_t>(t.count), 256);
            av.agg.reserve(n);
            for (size_t i = 0; i < n; ++i) av.agg.push_back(make_zero_val(t.elem_type));
            return av;
        }
        if (is_simdgroup_event_ptr_type(tid)) {
            av.ssa = nir_imm_int64(&b_, 0);
            return av;
        }
        if (t.kind == TypeKind::Pointer) {
            av.is_ptr = true;
            av.ptr.kind = PtrKind::Invalid;
            av.ptr.is_null_or_dead_const = true;
            av.ptr.pointee_tid = t.elem_type;
            av.ptr.byte_offset = nir_imm_int(&b_, 0);
            return av;
        }
        uint32_t nc = 1, bs = 32;
        bool fp = false;
        get_vec_info(tid, nc, bs, fp);
        av.ssa = nir_imm_zero(&b_, nc, bs);
        return av;
    }

    // How many places of a vector type a lane holds. A simdgroup_matrix has 64 in LLVM, and each lane its own two,
    // places 0 and 1 (get_vec_info): "matrix.thread_elements() * scalar" repeats the scalar over all 64.
    uint32_t held_places(uint32_t tid) const {
        return is_simdgroup_matrix_type(tid) ? 2u : static_cast<uint32_t>(cur_mod_->types[tid].count);
    }

    // NIR has vectors of 1 to 5, 8 and 16 components. A release build of Mesa does not check the number, and
    // nir_vec() with any other one returns an arbitrary operation.
    nir_def *vec_or_fail(nir_def **lanes, uint32_t n) {
        if (n == 1u) return lanes[0];
        if (n <= 16u && nir_num_components_valid(n)) return nir_vec(&b_, lanes, n);
        (void)fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "vector of " + std::to_string(n) + " elements");
        return nullptr;
    }

    nir_def *make_scalar_const_float(uint32_t tid, uint64_t raw_bits) {
        const AirType &t = cur_mod_->types[tid];
        if (t.kind == TypeKind::BFloat16) {
            if (!bf16_lowering_enabled()) {
                fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "unsupported LLVM bfloat type (BF16 lowering not implemented)");
                return nullptr;
            }
            return nir_imm_intN_t(&b_, raw_bits & 0xFFFFu, 16);
        }
        if (t.kind == TypeKind::Half) {
            const uint16_t h = static_cast<uint16_t>(raw_bits & 0xFFFFu);
            if (opts_.allow_fp16) return nir_imm_intN_t(&b_, h, 16);
            float f = fp16_bits_to_float32(h);
            return nir_imm_float(&b_, f);
        }
        if (t.kind == TypeKind::Double) {
            double d = 0.0;
            std::memcpy(&d, &raw_bits, 8);
            return nir_imm_double(&b_, d);
        }
        const uint32_t u = static_cast<uint32_t>(raw_bits & 0xFFFFFFFFu);
        return nir_imm_int(&b_, static_cast<int>(u));
    }

    AirVal materialize_constant(const AirFunction &fn, const AirConstant &c) {
        AirVal av;
        av.type_id = c.type_id;
        if (c.kind == ValueKind::ConstNull) {
            AirVal zv = make_zero_val(c.type_id);
            if (zv.is_ptr) zv.ptr.is_null_or_dead_const = true;
            return zv;
        }
        if (c.kind == ValueKind::ConstUndef || c.kind == ValueKind::ConstPoison) {
            const AirType &t = cur_mod_->types[c.type_id];
            if (is_non_nir_vector_type(c.type_id)) {
                av.is_agg = true;
                av.agg.reserve(static_cast<size_t>(t.count));
                uint32_t enc = 1, ebs = 32;
                bool efp = false;
                get_vec_info(t.elem_type, enc, ebs, efp);
                for (size_t i = 0; i < t.count; ++i) {
                    AirVal ev;
                    ev.type_id = t.elem_type;
                    ev.ssa = nir_undef(&b_, enc, ebs);
                    av.agg.push_back(std::move(ev));
                }
                return av;
            }
            if (t.kind == TypeKind::Struct || t.kind == TypeKind::Array ||
                (t.kind == TypeKind::Pointer && !is_simdgroup_event_ptr_type(c.type_id))) {
                AirVal zv = make_zero_val(c.type_id);
                if (zv.is_ptr) zv.ptr.is_null_or_dead_const = true;
                return zv;
            }
            uint32_t nc = 1, bs = 32;
            bool fp = false;
            get_vec_info(c.type_id, nc, bs, fp);
            av.ssa = nir_undef(&b_, nc, bs);
            return av;
        }
        if (c.kind == ValueKind::ConstInt) {
            auto make_int_scalar = [&](uint32_t scalar_tid) -> nir_def * {
                const uint32_t bs = nir_bit_size_for_scalar(cur_mod_->types[scalar_tid]);
                return (bs == 1) ? nir_imm_bool(&b_, (c.int_val & 1u) != 0)
                                 : nir_imm_intN_t(&b_, c.int_val, bs);
            };
            const AirType &t = cur_mod_->types[c.type_id];
            if (t.kind == TypeKind::Vector && t.count > 0) {
                if (is_non_nir_vector_type(c.type_id)) {
                    av.is_agg = true;
                    av.agg.reserve(static_cast<size_t>(t.count));
                    for (size_t i = 0; i < static_cast<size_t>(t.count); ++i) {
                        AirVal ev;
                        ev.type_id = t.elem_type;
                        ev.ssa = make_int_scalar(t.elem_type);
                        av.agg.push_back(std::move(ev));
                    }
                    return av;
                }
                av.ssa = nir_replicate(&b_, make_int_scalar(t.elem_type), held_places(c.type_id));
                return av;
            }
            av.ssa = make_int_scalar(c.type_id);
            return av;
        }
        if (c.kind == ValueKind::ConstFloat) {
            const AirType &t = cur_mod_->types[c.type_id];
            if (t.kind == TypeKind::Vector && t.count > 0) {
                if (is_non_nir_vector_type(c.type_id)) {
                    av.is_agg = true;
                    av.agg.reserve(static_cast<size_t>(t.count));
                    for (size_t i = 0; i < static_cast<size_t>(t.count); ++i) {
                        AirVal ev;
                        ev.type_id = t.elem_type;
                        ev.ssa = make_scalar_const_float(t.elem_type, c.int_val);
                        av.agg.push_back(std::move(ev));
                    }
                    return av;
                }
                av.ssa = nir_replicate(&b_, make_scalar_const_float(t.elem_type, c.int_val),
                                       held_places(c.type_id));
                return av;
            }
            av.ssa = make_scalar_const_float(c.type_id, c.int_val);
            return av;
        }
        if (!bf16_lowering_enabled() && type_uses_bfloat(c.type_id)) {
            (void)fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "unsupported LLVM bfloat constant (BF16 lowering not implemented)");
            return av;
        }
        if (c.kind == ValueKind::ConstDataSeq) {
            const AirType &t = cur_mod_->types[c.type_id];
            const uint32_t held = (t.kind == TypeKind::Vector && !is_non_nir_vector_type(c.type_id))
                                      ? held_places(c.type_id) : 0u;
            if (held > 0u && held <= 16u) {
                const AirType &et = cur_mod_->types[t.elem_type];
                nir_def *lanes[16];
                for (size_t i = 0; i < held; ++i) {
                    const uint64_t dv = i < c.data.size() ? c.data[i] : 0;
                    if (is_fp_type(t.elem_type)) {
                        lanes[i] = make_scalar_const_float(t.elem_type, dv);
                    } else {
                        const uint32_t bs = nir_bit_size_for_scalar(et);
                        lanes[i] = (bs == 1) ? nir_imm_bool(&b_, (dv & 1u) != 0)
                                             : nir_imm_intN_t(&b_, dv, bs);
                    }
                }
                av.ssa = vec_or_fail(lanes, held);
                return av;
            }
            if (t.kind == TypeKind::Array || is_non_nir_vector_type(c.type_id)) {
                av.is_agg = true;
                const size_t n = (t.kind == TypeKind::Vector) ? static_cast<size_t>(t.count) : c.data.size();
                for (size_t i = 0; i < n; ++i) {
                    const uint64_t dv = i < c.data.size() ? c.data[i] : 0;
                    AirVal ev;
                    ev.type_id = t.elem_type;
                    if (is_fp_type(t.elem_type)) ev.ssa = make_scalar_const_float(t.elem_type, dv);
                    else {
                        const uint32_t bs = nir_bit_size_for_scalar(cur_mod_->types[t.elem_type]);
                        ev.ssa = (bs == 1) ? nir_imm_bool(&b_, (dv & 1u) != 0)
                                           : nir_imm_intN_t(&b_, dv, bs);
                    }
                    av.agg.push_back(std::move(ev));
                }
                return av;
            }
        }
        if (c.kind == ValueKind::ConstAggregate) {
            const AirType &t = cur_mod_->types[c.type_id];
            const uint32_t held = (t.kind == TypeKind::Vector && !is_non_nir_vector_type(c.type_id))
                                      ? held_places(c.type_id) : 0u;
            if (held > 0u && held <= 16u) {
                nir_def *lanes[16];
                for (size_t i = 0; i < held; ++i) {
                    AirVal ev = get_val(fn, empty_map_, i < c.elems.size() ? c.elems[i] : 0);
                    lanes[i] = ev.ssa ? nir_channel(&b_, ev.ssa, 0)
                                      : nir_imm_zero(&b_, 1, nir_bit_size_for_scalar(cur_mod_->types[t.elem_type]));
                }
                av.ssa = vec_or_fail(lanes, held);
                return av;
            }
            av.is_agg = true;
            for (uint32_t eid : c.elems) {
                av.agg.push_back(get_val(fn, empty_map_, eid));
            }
            return av;
        }
        if (c.kind == ValueKind::ConstExprCast && !c.elems.empty()) {
            // Apple AIR folds GEP off a null constant/device pointer in dead/FC-guarded branches
            // (e.g. VideoToolbox VTMTSComputeFunction) into `inttoptr (i64 offset to ptr addrspace(2))`.
            if (c.opcode == 10u && c.type_id < cur_mod_->types.size() &&
                cur_mod_->types[c.type_id].kind == TypeKind::Pointer) {
                AirVal zv = make_zero_val(c.type_id);
                zv.ptr.is_null_or_dead_const = true;
                return zv;
            }
            AirVal src = get_val(fn, empty_map_, c.elems[0]);
            if (src.is_ptr) {
                src.type_id = c.type_id;
                if (c.type_id < cur_mod_->types.size() && cur_mod_->types[c.type_id].kind == TypeKind::Pointer) {
                    src.ptr.pointee_tid = cur_mod_->types[c.type_id].elem_type;
                }
                return src;
            }
            AirVal dst;
            if (lower_cast_val(src, c.type_id, c.opcode, dst)) return dst;
        }
        if (c.kind == ValueKind::ConstExprGep && !c.elems.empty()) {
            AirVal base = get_val(fn, empty_map_, c.elems[0]);
            if (base.is_ptr) {
                uint32_t src_t = c.gep_src_type ? c.gep_src_type : base.ptr.pointee_tid;
                std::vector<uint32_t> idx_ids(c.elems.begin() + 1, c.elems.end());
                AirVal out_v;
                if (compute_gep(fn, empty_map_, base.ptr, src_t, idx_ids, c.type_id, out_v)) {
                    return out_v;
                }
            }
        }
        return make_zero_val(c.type_id);
    }

    PointerRef materialize_global_ptr(uint32_t val_id, const AirGlobalVar &gv) {
        auto fc_it = cur_mod_->global_to_fc_index.find(val_id);
        if (fc_it != cur_mod_->global_to_fc_index.end()) {
            PointerRef pr;
            pr.kind = PtrKind::FuncConstGlobal;
            pr.fc_index = fc_it->second;
            pr.pointee_tid = gv.value_type_id;
            pr.byte_offset = nir_imm_int(&b_, 0);
            return pr;
        }
        const std::pair<const AirModule *, uint32_t> gkey{cur_mod_, val_id};
        if (auto it = const_global_ptrs_.find(gkey); it != const_global_ptrs_.end()) {
            PointerRef pr = it->second;
            pr.byte_offset = nir_imm_int(&b_, 0);
            return pr;
        }
        // Inline constexpr sampler global (@__air_sampler_state* from !air.sampler_states)
        auto sit = cur_mod_->inline_sampler_global_idx.find(val_id);
        const bool is_inline_smp = (sit != cur_mod_->inline_sampler_global_idx.end()) ||
                                   starts_with(gv.name, "__air_sampler_state");
        if (is_inline_smp) {
            // Decode Apple AIR [2 x i64] constexpr sampler bitfield first, then deduplicate and
            // allocate dense stage-wide bindless slots [176..191] across main + linked/stitched modules
            // so separate AIR modules never collide on slot 176 or wrap modulo 16!
            uint64_t raw0 = 0x007bff0000080049ull, raw1 = 0;
            if (gv.init_val_id > 0) {
                const AirConstant *ic = cur_mod_->lookup_constant(nullptr, gv.init_val_id - 1u);
                if (ic) {
                    std::vector<uint32_t> words(4, 0);
                    flatten_const_to_words(*ic, words, 0);
                    raw0 = static_cast<uint64_t>(words[0]) | (static_cast<uint64_t>(words[1]) << 32);
                    raw1 = static_cast<uint64_t>(words[2]) | (static_cast<uint64_t>(words[3]) << 32);
                }
            }
            const std::pair<uint64_t, uint64_t> raw_key{raw0, raw1};
            uint32_t slot = 0;
            uint32_t stage_idx = 0;
            if (auto rkit = inline_sampler_slot_by_raw_.find(raw_key); rkit != inline_sampler_slot_by_raw_.end()) {
                slot = rkit->second;
            } else {
                stage_idx = static_cast<uint32_t>(meta_.inline_samplers.size());
                if (stage_idx >= 16u) {
                    fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                         "shader exceeds 16 distinct inline constexpr sampler slots (176..191)");
                    return PointerRef{};
                }
                slot = 176u + stage_idx;
                if (compact_slots_enabled_) {
                    const uint32_t cs = alloc_compact_cat5_slot(2);
                    if (cs != UINT32_MAX) slot = cs;
                }
                mark_compact_slot_used(slot);
                inline_sampler_slot_by_raw_[raw_key] = slot;

                NmAirInlineSamplerInfo si{};
                si.desc_slot = slot;
                si.desc_set = stage_desc_set();
                si.address_s = static_cast<uint32_t>(raw0 & 0x7u);
                si.address_t = static_cast<uint32_t>((raw0 >> 3) & 0x7u);
                si.address_r = static_cast<uint32_t>((raw0 >> 6) & 0x7u);
                si.mag_filter = static_cast<uint32_t>((raw0 >> 9) & 0x3u);
                si.min_filter = static_cast<uint32_t>((raw0 >> 11) & 0x3u);
                si.mip_filter = static_cast<uint32_t>((raw0 >> 13) & 0x3u);
                si.unnormalized_coords = static_cast<uint32_t>((raw0 >> 15) & 0x1u);
                si.compare_func = static_cast<uint32_t>((raw0 >> 16) & 0xFu);
                si.max_anisotropy = static_cast<uint32_t>(((raw0 >> 20) & 0xFu) + 1u);
                si.lod_min = fp16_bits_to_float32(static_cast<uint16_t>((raw0 >> 24) & 0xFFFFu));
                si.lod_max = fp16_bits_to_float32(static_cast<uint16_t>((raw0 >> 40) & 0xFFFFu));
                si.border_color = static_cast<uint32_t>((raw0 >> 56) & 0x3u);
                si.raw_state[0] = raw0;
                si.raw_state[1] = raw1;
                std::snprintf(si.global_name, sizeof(si.global_name), "%s", gv.name.c_str());
                meta_.inline_samplers.push_back(si);

                AirArgMeta fake_arg{};
                fake_arg.location_index = stage_idx;
                fake_arg.address_space = 2;
                fake_arg.arg_name = gv.name;
                record_binding(NM_AIR_BIND_INLINE_SAMPLER, fake_arg, slot);
            }

            PointerRef pr;
            pr.kind = PtrKind::InlineSampler;
            pr.metal_index = stage_idx;
            pr.desc_slot = slot;
            pr.pointee_tid = gv.value_type_id;
            pr.byte_offset = nir_imm_int(&b_, 0);

            const_global_ptrs_[gkey] = pr;
            return pr;
        }
        if (gv.addr_space == 3) {
            PointerRef pr;
            pr.kind = PtrKind::ThreadgroupBuffer;
            pr.shared_base = b_.shader->info.shared_size;
            const uint32_t sz = std::max(4u, cur_mod_->type_size_bytes(gv.value_type_id));
            b_.shader->info.shared_size = (b_.shader->info.shared_size + sz + 15u) & ~15u;
            meta_.uses_shared_mem = true;
            pr.pointee_tid = gv.value_type_id;
            pr.byte_offset = nir_imm_int(&b_, 0);
            const_global_ptrs_[gkey] = pr;
            return pr;
        }
        // Materialize constant global initializer into local temp array so nir_opt_large_constants lifts it!
        PointerRef pr;
        pr.kind = PtrKind::ConstGlobalData;
        pr.pointee_tid = gv.value_type_id;
        pr.byte_offset = nir_imm_int(&b_, 0);
        const uint32_t total_bytes = std::max(4u, cur_mod_->type_size_bytes(gv.value_type_id));
        const uint32_t nwords = (total_bytes + 3u) / 4u;
        nir_variable *var = create_temp_var(glsl_array_type(glsl_uint_type(), nwords, 0), "cglob");
        pr.local_var = var;
        pr.local_elem_stride = 4;
        std::vector<uint32_t> words(nwords, 0);
        if (gv.init_val_id > 0) {
            const AirConstant *ic = cur_mod_->lookup_constant(nullptr, gv.init_val_id - 1u);
            if (ic) {
                flatten_const_to_words(*ic, words, 0);
                nir_cursor saved = b_.cursor;
                b_.cursor = nir_before_impl(b_.impl);
                for (uint32_t wi = 0; wi < nwords; ++wi) {
                    nir_deref_instr *d = nir_build_deref_array_imm(&b_, nir_build_deref_var(&b_, var), wi);
                    nir_store_deref(&b_, d, nir_imm_int(&b_, static_cast<int>(words[wi])), 1);
                }
                b_.cursor = saved;
            }
        }
        const_global_shadow_[var] = std::move(words);
        const_global_ptrs_[gkey] = pr;
        return pr;
    }

    void flatten_const_to_words(const AirConstant &c, std::vector<uint32_t> &words, uint32_t byte_off) const {
        if (c.kind == ValueKind::ConstNull || c.kind == ValueKind::ConstUndef || c.kind == ValueKind::ConstPoison) {
            return;
        }
        auto write_bytes = [&](uint32_t off, const void *src, size_t n) {
            for (size_t i = 0; i < n; ++i) {
                const uint32_t bidx = off + static_cast<uint32_t>(i);
                const uint32_t wi = bidx / 4u;
                const uint32_t sh = (bidx % 4u) * 8u;
                if (wi < words.size()) {
                    const uint8_t byte = static_cast<const uint8_t *>(src)[i];
                    words[wi] = (words[wi] & ~(0xFFu << sh)) | (static_cast<uint32_t>(byte) << sh);
                }
            }
        };
        const AirType &t = cur_mod_->types[c.type_id];
        if (c.kind == ValueKind::ConstInt || c.kind == ValueKind::ConstFloat) {
            const uint32_t sz = cur_mod_->type_size_bytes(c.type_id);
            write_bytes(byte_off, &c.int_val, std::min<size_t>(sz, 8));
        } else if (c.kind == ValueKind::ConstDataSeq) {
            const uint32_t esz = cur_mod_->type_size_bytes(t.elem_type);
            for (size_t i = 0; i < c.data.size(); ++i) {
                write_bytes(byte_off + static_cast<uint32_t>(i) * esz, &c.data[i], std::min<size_t>(esz, 8));
            }
        } else if (c.kind == ValueKind::ConstAggregate) {
            if (t.kind == TypeKind::Struct) {
                for (size_t i = 0; i < c.elems.size() && i < t.fields.size(); ++i) {
                    const AirConstant *ec = cur_mod_->lookup_constant(nullptr, c.elems[i]);
                    if (ec) flatten_const_to_words(*ec, words, byte_off + cur_mod_->struct_field_offset(c.type_id, static_cast<uint32_t>(i)));
                }
            } else {
                const uint32_t esz = cur_mod_->type_size_bytes(t.elem_type);
                for (size_t i = 0; i < c.elems.size(); ++i) {
                    const AirConstant *ec = cur_mod_->lookup_constant(nullptr, c.elems[i]);
                    if (ec) flatten_const_to_words(*ec, words, byte_off + static_cast<uint32_t>(i) * esz);
                }
            }
        }
    }

    std::unordered_map<uint32_t, AirVal> empty_map_;

    AirVal get_val(const AirFunction &fn,
                   const std::unordered_map<uint32_t, AirVal> &vals,
                   uint32_t val_id) {
        if (auto it = vals.find(val_id); it != vals.end()) {
            return it->second;
        }
        if (const AirConstant *c = cur_mod_->lookup_constant(&fn, val_id)) {
            return materialize_constant(fn, *c);
        }
        if (const AirGlobalVar *gv = cur_mod_->lookup_global(val_id)) {
            AirVal av;
            av.is_ptr = true;
            av.type_id = gv->ptr_type_id;
            av.ptr = materialize_global_ptr(val_id, *gv);
            return av;
        }
        if (const AirFunction *f = cur_mod_->lookup_function(val_id)) {
            AirVal av;
            av.is_ptr = true;
            av.type_id = f->ptr_type_id;
            av.ptr.kind = PtrKind::FunctionRef;
            av.ptr.fn_ref_mod = cur_mod_;
            av.ptr.fn_ref = f;
            av.ptr.byte_offset = nir_imm_int(&b_, 0);
            return av;
        }
        return AirVal{};
    }

    nir_def *load_func_constant(uint32_t fc_index, uint32_t dst_tid, nir_def *byte_offset) {
        auto it = cur_func_constants_->find(fc_index);
        uint32_t nc = 1, bs = 32;
        bool fp = false;
        get_vec_info(dst_tid, nc, bs, fp);
        const uint32_t cnt = std::min<uint32_t>(nc, 4u);
        if (it == cur_func_constants_->end()) {
            return nir_imm_zero(&b_, cnt, bs);
        }
        const FuncConstBinding &fb = it->second;
        const uint32_t elem_tid =
            (dst_tid < cur_mod_->types.size() && cur_mod_->types[dst_tid].kind == TypeKind::Vector)
                ? cur_mod_->types[dst_tid].elem_type
                : dst_tid;
        const bool is_half_elem =
            (elem_tid < cur_mod_->types.size() && cur_mod_->types[elem_tid].kind == TypeKind::Half);
        const uint32_t src_elem_sz = (bs == 1u) ? 1u : (is_half_elem ? 2u : std::max<uint32_t>(1u, bs / 8u));
        const size_t valid_bytes =
            (fb.size > 0 && fb.size <= sizeof(fb.data)) ? static_cast<size_t>(fb.size) : sizeof(fb.data);

        auto load_lane_at = [&](size_t off) -> nir_def * {
            if (bs == 1u) {
                const bool bv = (off < valid_bytes) && (fb.data[off] != 0);
                return nir_imm_bool(&b_, bv);
            }
            uint64_t raw = 0;
            if (off + src_elem_sz <= valid_bytes) {
                std::memcpy(&raw, fb.data + off, std::min<size_t>(src_elem_sz, 8u));
            }
            if (fp && is_half_elem) {
                return make_scalar_const_float(elem_tid, raw);
            }
            return nir_imm_intN_t(&b_, raw, bs);
        };

        if (!byte_offset || nir_src_is_const(nir_src_for_ssa(byte_offset))) {
            const size_t base_off =
                byte_offset ? static_cast<size_t>(nir_src_as_uint(nir_src_for_ssa(byte_offset))) : 0u;
            nir_def *lanes[4];
            for (uint32_t i = 0; i < cnt; ++i) {
                lanes[i] = load_lane_at(base_off + static_cast<size_t>(i) * src_elem_sz);
            }
            return (cnt == 1u) ? lanes[0] : nir_vec(&b_, lanes, cnt);
        }

        nir_def *off32 = as_u32(byte_offset);
        auto load_dyn_lane = [&](nir_def *lane_off) -> nir_def * {
            nir_def *acc = load_lane_at(0u);
            for (size_t off = src_elem_sz; off + src_elem_sz <= valid_bytes; off += src_elem_sz) {
                nir_def *eq = nir_ieq_imm(&b_, lane_off, static_cast<int>(off));
                acc = nir_bcsel(&b_, eq, load_lane_at(off), acc);
            }
            return acc;
        };
        nir_def *lanes[4];
        for (uint32_t i = 0; i < cnt; ++i) {
            nir_def *lo = (i == 0u) ? off32 : nir_iadd_imm(&b_, off32, static_cast<int>(i * src_elem_sz));
            lanes[i] = load_dyn_lane(lo);
        }
        return (cnt == 1u) ? lanes[0] : nir_vec(&b_, lanes, cnt);
    }

    bool compute_gep(const AirFunction &fn,
                     const std::unordered_map<uint32_t, AirVal> &vals,
                     const PointerRef &base,
                     uint32_t src_elem_tid,
                     const std::vector<uint32_t> &idx_val_ids,
                     uint32_t result_ptr_tid,
                     AirVal &out) {
        PointerRef pr = base;
        nir_def *off = pr.byte_offset ? pr.byte_offset : nir_imm_int(&b_, 0);
        uint64_t init_bo = 0;
        if (!pr.byte_offset || (eval_const_u64(pr.byte_offset, init_bo) && init_bo == 0)) {
            pr.byte_offset_unsigned = true;
        }
        uint32_t cur_tid = src_elem_tid;

        for (size_t i = 0; i < idx_val_ids.size(); ++i) {
            AirVal iv = get_val(fn, vals, idx_val_ids[i]);
            nir_def *idx32 = as_i32_sext(iv.ssa);
            if (i == 0) {
                const uint32_t stride = cur_mod_->type_size_bytes(cur_tid);
                if (stride > 0) {
                    const AirConstant *ic = cur_mod_->lookup_constant(&fn, idx_val_ids[i]);
                    if (ic && (ic->kind == ValueKind::ConstNull || (ic->kind == ValueKind::ConstInt && ic->int_val == 0))) {
                        // offset += 0
                    } else if (ic && ic->kind == ValueKind::ConstInt) {
                        if (ic->int_val < 0) pr.byte_offset_unsigned = false;
                        off = nir_iadd_imm(&b_, off, static_cast<int>(ic->int_val * stride));
                    } else {
                        if (!is_nonneg_gep_index(iv.ssa)) pr.byte_offset_unsigned = false;
                        off = nir_iadd(&b_, off, nir_imul_imm(&b_, idx32, static_cast<int>(stride)));
                    }
                }
            } else {
                if (cur_tid >= cur_mod_->types.size()) break;
                const AirType &ct = cur_mod_->types[cur_tid];
                if (ct.kind == TypeKind::Array) {
                    const uint32_t esz = cur_mod_->type_size_bytes(ct.elem_type);
                    const uint32_t eal = cur_mod_->type_align_bytes(ct.elem_type);
                    const uint32_t stride = (eal > 1) ? ((esz + eal - 1u) & ~(eal - 1u)) : esz;
                    if (!is_nonneg_gep_index(iv.ssa)) pr.byte_offset_unsigned = false;
                    off = nir_iadd(&b_, off, nir_imul_imm(&b_, idx32, static_cast<int>(stride)));
                    cur_tid = ct.elem_type;
                } else if (ct.kind == TypeKind::Vector) {
                    const uint32_t stride = cur_mod_->type_size_bytes(ct.elem_type);
                    if (!is_nonneg_gep_index(iv.ssa)) pr.byte_offset_unsigned = false;
                    off = nir_iadd(&b_, off, nir_imul_imm(&b_, idx32, static_cast<int>(stride)));
                    cur_tid = ct.elem_type;
                } else if (ct.kind == TypeKind::Struct) {
                    const AirConstant *ic = cur_mod_->lookup_constant(&fn, idx_val_ids[i]);
                    const uint32_t fi = (ic && ic->kind == ValueKind::ConstInt)
                                            ? static_cast<uint32_t>(ic->int_val)
                                            : 0;
                    const uint32_t foff = cur_mod_->struct_field_offset(cur_tid, fi);
                    if (foff > 0) off = nir_iadd_imm(&b_, off, static_cast<int>(foff));
                    if (fi < ct.fields.size()) cur_tid = ct.fields[fi];
                }
            }
        }

        pr.byte_offset = off;
        pr.pointee_tid = cur_tid;
        out.is_ptr = true;
        out.type_id = result_ptr_tid;
        out.ptr = std::move(pr);
        return true;
    }

    nir_def *load_from_word_array(nir_variable *var, nir_def *byte_off, uint32_t dst_tid) {
        uint32_t nc = 1, bs = 32;
        bool fp = false;
        get_vec_info(dst_tid, nc, bs, fp);
        const uint32_t mem_bs = (cur_mod_->types[dst_tid].kind == TypeKind::Half ||
                                 (cur_mod_->types[dst_tid].kind == TypeKind::Vector &&
                                  cur_mod_->types[cur_mod_->types[dst_tid].elem_type].kind == TypeKind::Half))
                                    ? 16u
                                    : bs;
        const uint32_t elem_bytes = std::max(1u, mem_bs / 8u);
        nir_def *lanes[16];
        for (uint32_t i = 0; i < nc; ++i) {
            nir_def *bo = (i == 0) ? byte_off : nir_iadd_imm(&b_, byte_off, static_cast<int>(i * elem_bytes));
            nir_def *widx = nir_ushr_imm(&b_, bo, 2);
            nir_deref_instr *d = nir_build_deref_array(&b_, nir_build_deref_var(&b_, var), widx);
            nir_def *w = nir_load_deref(&b_, d);
            if (elem_bytes == 4) {
                lanes[i] = w;
            } else if (elem_bytes == 2) {
                nir_def *sh = nir_ishl_imm(&b_, nir_iand_imm(&b_, bo, 2), 3);
                nir_def *v16 = nir_u2u16(&b_, nir_ushr(&b_, w, sh));
                lanes[i] = (fp && bs == 32) ? nir_f2f32(&b_, v16) : v16;
            } else if (elem_bytes == 1) {
                nir_def *sh = nir_ishl_imm(&b_, nir_iand_imm(&b_, bo, 3), 3);
                nir_def *v8 = nir_u2u8(&b_, nir_ushr(&b_, w, sh));
                lanes[i] = (bs == 1) ? nir_i2b(&b_, v8) : v8;
            } else {
                nir_deref_instr *d1 = nir_build_deref_array(&b_, nir_build_deref_var(&b_, var), nir_iadd_imm(&b_, widx, 1));
                nir_def *w1 = nir_load_deref(&b_, d1);
                lanes[i] = nir_pack_64_2x32_split(&b_, w, w1);
            }
        }
        return (nc == 1) ? lanes[0] : nir_vec(&b_, lanes, nc);
    }

    void store_to_word_array(nir_variable *var, nir_def *byte_off, nir_def *val, uint32_t val_tid) {
        uint32_t nc = 1, bs = 32;
        bool fp = false;
        get_vec_info(val_tid, nc, bs, fp);
        const bool is_half = (cur_mod_->types[val_tid].kind == TypeKind::Half ||
                              (cur_mod_->types[val_tid].kind == TypeKind::Vector &&
                               cur_mod_->types[cur_mod_->types[val_tid].elem_type].kind == TypeKind::Half));
        const uint32_t mem_bs = is_half ? 16u : bs;
        const uint32_t elem_bytes = std::max(1u, mem_bs / 8u);
        for (uint32_t i = 0; i < nc; ++i) {
            nir_def *lane = nir_channel(&b_, val, i);
            nir_def *bo = (i == 0) ? byte_off : nir_iadd_imm(&b_, byte_off, static_cast<int>(i * elem_bytes));
            nir_def *widx = nir_ushr_imm(&b_, bo, 2);
            nir_deref_instr *d = nir_build_deref_array(&b_, nir_build_deref_var(&b_, var), widx);
            if (elem_bytes == 4) {
                nir_store_deref(&b_, d, lane, 1);
            } else if (elem_bytes == 2) {
                nir_def *v16 = (is_half && bs == 32) ? nir_f2f16(&b_, lane) : lane;
                nir_def *cur = nir_load_deref(&b_, d);
                nir_def *sh = nir_ishl_imm(&b_, nir_iand_imm(&b_, bo, 2), 3);
                nir_def *mask = nir_inot(&b_, nir_ishl(&b_, nir_imm_int(&b_, 0xFFFF), sh));
                nir_def *upd = nir_ior(&b_, nir_iand(&b_, cur, mask), nir_ishl(&b_, nir_u2u32(&b_, v16), sh));
                nir_store_deref(&b_, d, upd, 1);
            } else if (elem_bytes == 1) {
                nir_def *v32 = (bs == 1) ? nir_b2i32(&b_, lane) : nir_iand_imm(&b_, nir_u2u32(&b_, lane), 0xFF);
                nir_def *cur = nir_load_deref(&b_, d);
                nir_def *sh = nir_ishl_imm(&b_, nir_iand_imm(&b_, bo, 3), 3);
                nir_def *mask = nir_inot(&b_, nir_ishl(&b_, nir_imm_int(&b_, 0xFF), sh));
                nir_def *upd = nir_ior(&b_, nir_iand(&b_, cur, mask), nir_ishl(&b_, v32, sh));
                nir_store_deref(&b_, d, upd, 1);
            } else {
                nir_store_deref(&b_, d, nir_unpack_64_2x32_split_x(&b_, lane), 1);
                nir_deref_instr *d1 = nir_build_deref_array(&b_, nir_build_deref_var(&b_, var), nir_iadd_imm(&b_, widx, 1));
                nir_store_deref(&b_, d1, nir_unpack_64_2x32_split_y(&b_, lane), 1);
            }
        }
    }

    bool resolve_argbuf_ptr_field(const PointerRef &ab_ptr,
                                  uint32_t byte_off,
                                  uint32_t res_ptr_tid,
                                  PointerRef &out_ptr,
                                  bool record_meta) {
        if (!ab_ptr.argbuf_fields) return false;
        const AirArgBufField *hit = nullptr;
        uint32_t array_elem = 0;
        for (const auto &f : *ab_ptr.argbuf_fields) {
            const uint32_t min_span = std::max(1u, f.array_length) * 8u;
            const uint32_t span = std::max(min_span, f.byte_size);
            if (byte_off >= f.byte_offset && byte_off < f.byte_offset + span) {
                hit = &f;
                array_elem = (byte_off - f.byte_offset) / 8u;
                break;
            }
        }
        if (!hit) return false;
        const uint32_t field_id = hit->location_index + array_elem;
        // Adreno 740 bindless argument buffer table layout (descriptors_a740.h):
        //   slot = 256 + metal_index * 32 + field_id  (max 32 argbufs x 32 fields = 1024 slots, total 1280).
        // Reject out-of-range indices honestly instead of colliding with metal_index + 1!
        if (ab_ptr.metal_index >= 32u || field_id >= 32u) {
            if (record_meta) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                            "argument buffer '" + ab_ptr.argbuf_name + "' slot out of A740 32-slot-per-argbuf range: buffer(" +
                                std::to_string(ab_ptr.metal_index) + ") id(" + std::to_string(field_id) + ")");
            }
            return false;
        }
        const uint32_t slot = 256u + ab_ptr.metal_index * 32u + field_id;
        out_ptr = PointerRef{};
        out_ptr.metal_index = field_id;
        out_ptr.desc_slot = slot;
        out_ptr.access = hit->access ? hit->access : static_cast<uint32_t>(NM_AIR_ACCESS_READ);
        out_ptr.address_space = hit->address_space;
        out_ptr.buffer_size = hit->buffer_size;
        out_ptr.pointee_tid = (res_ptr_tid < cur_mod_->types.size() && cur_mod_->types[res_ptr_tid].kind == TypeKind::Pointer)
                                  ? cur_mod_->types[res_ptr_tid].elem_type
                                  : 0;
        out_ptr.byte_offset = nir_imm_int(&b_, 0);

        AirArgMeta rec_arg{};
        rec_arg.location_index = field_id;
        rec_arg.address_space = hit->address_space;
        rec_arg.access = out_ptr.access;
        rec_arg.type_size = hit->type_size;
        rec_arg.buffer_size = hit->buffer_size;
        rec_arg.tex_dim = hit->tex_dim;
        rec_arg.tex_array = hit->tex_array;
        rec_arg.tex_depth = hit->tex_depth;
        rec_arg.arg_name = ab_ptr.argbuf_name.empty() ? hit->field_name : (ab_ptr.argbuf_name + "." + hit->field_name);

        if (hit->kind == AirArgKind::Buffer) {
            if (hit->address_space == 2 && !(out_ptr.access & NM_AIR_ACCESS_WRITE) &&
                hit->buffer_size > 0u && hit->buffer_size <= 65536u) {
                out_ptr.kind = PtrKind::ConstantBuffer;
                if (record_meta) record_binding(NM_AIR_BIND_BUFFER_CONSTANT, rec_arg, slot);
            } else {
                out_ptr.kind = PtrKind::DeviceBuffer;
                if (record_meta) record_binding(NM_AIR_BIND_BUFFER_DEVICE, rec_arg, slot);
            }
            return true;
        }
        if (hit->kind == AirArgKind::Texture) {
            out_ptr.kind = PtrKind::Texture;
            out_ptr.tex_dim = hit->tex_dim;
            out_ptr.tex_array = hit->tex_array;
            out_ptr.tex_depth = hit->tex_depth;
            if (record_meta) record_binding(NM_AIR_BIND_TEXTURE, rec_arg, slot);
            return true;
        }
        if (hit->kind == AirArgKind::Sampler) {
            out_ptr.kind = PtrKind::Sampler;
            if (record_meta) record_binding(NM_AIR_BIND_SAMPLER, rec_arg, slot);
            return true;
        }
        if (hit->kind == AirArgKind::VisibleFunctionTable) {
            out_ptr.kind = PtrKind::VisibleFuncTable;
            out_ptr.vft_location = field_id;
            if (record_meta) record_binding(NM_AIR_BIND_VISIBLE_FN_TABLE, rec_arg, slot);
            return true;
        }
        return false;
    }

    nir_def *try_fold_const_global_load(nir_variable *var, nir_def *byte_off, uint32_t res_tid) {
        auto it = const_global_shadow_.find(var);
        if (it == const_global_shadow_.end()) return nullptr;
        uint64_t bo = 0;
        if (!eval_const_u64(byte_off, bo)) return nullptr;
        uint32_t nc = 1, bs = 32;
        bool fp = false;
        if (!get_vec_info(res_tid, nc, bs, fp) || nc > 16) return nullptr;
        const bool is_half = (cur_mod_->types[res_tid].kind == TypeKind::Half ||
                              (cur_mod_->types[res_tid].kind == TypeKind::Vector &&
                               cur_mod_->types[cur_mod_->types[res_tid].elem_type].kind == TypeKind::Half));
        const uint32_t mem_bs = is_half ? 16u : bs;
        const uint32_t elem_bytes = std::max(1u, mem_bs / 8u);
        const auto &words = it->second;
        const uint64_t total_bytes = static_cast<uint64_t>(words.size()) * 4u;
        if (bo + static_cast<uint64_t>(nc) * elem_bytes > total_bytes) return nullptr;

        auto read_byte = [&](uint64_t pos) -> uint8_t {
            const uint32_t wi = static_cast<uint32_t>(pos / 4u);
            const uint32_t sh = static_cast<uint32_t>((pos % 4u) * 8u);
            return static_cast<uint8_t>((words[wi] >> sh) & 0xFFu);
        };
        nir_def *lanes[16];
        for (uint32_t ci = 0; ci < nc; ++ci) {
            uint64_t raw = 0;
            for (uint32_t bi = 0; bi < elem_bytes; ++bi) {
                raw |= static_cast<uint64_t>(read_byte(bo + ci * elem_bytes + bi)) << (bi * 8u);
            }
            if (bs == 1) {
                lanes[ci] = nir_imm_bool(&b_, (raw & 1u) != 0);
            } else if (is_half && bs == 32) {
                lanes[ci] = nir_imm_float(&b_, fp16_bits_to_float32(static_cast<uint16_t>(raw & 0xFFFFu)));
            } else {
                lanes[ci] = nir_imm_intN_t(&b_, raw, bs);
            }
        }
        return (nc == 1) ? lanes[0] : nir_vec(&b_, lanes, nc);
    }

    bool lower_load(const PointerRef &ptr, uint32_t res_tid, uint32_t align, AirVal &out, uint32_t load_val_id = 0u) {
        if (!bf16_lowering_enabled() && type_uses_bfloat(res_tid)) {
            return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "unsupported LLVM bfloat type (BF16 lowering not implemented)");
        }
        out.type_id = res_tid;
        if (ptr.kind == PtrKind::PredicatedOff ||
            (ptr.kind == PtrKind::Invalid && ptr.is_null_or_dead_const)) {
            out = make_zero_val(res_tid);
            return true;
        }
        if (ptr.kind == PtrKind::FuncConstGlobal) {
            out.ssa = load_func_constant(ptr.fc_index, res_tid, ptr.byte_offset);
            return true;
        }
        if (ptr.kind == PtrKind::LocalAlloca && ptr.local_var &&
            res_tid < cur_mod_->types.size() && cur_mod_->types[res_tid].kind == TypeKind::Pointer &&
            !is_simdgroup_event_ptr_type(res_tid)) {
            nir_def *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
            const uint32_t ptid = cur_mod_->types[res_tid].elem_type;
            auto vit = local_alloca_ptrs_.find(ptr.local_var);
            uint64_t bo = 0;
            if (eval_const_u64(off, bo)) {
                if (vit != local_alloca_ptrs_.end()) {
                    auto oit = vit->second.find(bo);
                    if (oit != vit->second.end()) {
                        const LocalPtrSlot &lps = oit->second;
                        if (lps.bases.empty()) {
                            out = make_zero_val(res_tid);
                            if (out.is_ptr) out.ptr.is_null_or_dead_const = true;
                            return true;
                        }
                        out.is_ptr = true;
                        out.ptr = load_local_ptr_slot(lps, ptid);
                        return true;
                    }
                }
            } else if (vit != local_alloca_ptrs_.end() && !vit->second.empty()) {
                std::vector<std::pair<uint64_t, const LocalPtrSlot *>> all_slots;
                std::vector<std::pair<uint64_t, const LocalPtrSlot *>> matched_slots;
                all_slots.reserve(vit->second.size());
                matched_slots.reserve(vit->second.size());
                bool any_non_empty = false;
                bool any_matched_non_empty = false;
                for (const auto &[slot_off, lps] : vit->second) {
                    if (!lps.bases.empty()) any_non_empty = true;
                    all_slots.push_back({slot_off, &lps});
                    bool slot_compat = lps.bases.empty();
                    for (const auto &b : lps.bases) {
                        if (ptr_base_matches_result_ptr_type(b, res_tid)) {
                            slot_compat = true;
                            any_matched_non_empty = true;
                            break;
                        }
                    }
                    if (slot_compat) matched_slots.push_back({slot_off, &lps});
                }
                auto &slots = any_matched_non_empty ? matched_slots : all_slots;
                if (any_non_empty && !slots.empty()) {
                    std::sort(slots.begin(), slots.end(),
                              [](const auto &a, const auto &b) { return a.first < b.first; });
                    auto build_dyn_slot_tree = [&](auto &self, size_t lo, size_t hi) -> PointerRef {
                        if (lo + 1u >= hi) {
                            return load_local_ptr_slot(*slots[lo].second, ptid);
                        }
                        const size_t mid = lo + (hi - lo) / 2u;
                        nir_def *cond = (lo + 1u == mid)
                                            ? nir_ieq(&b_, off, nir_imm_intN_t(&b_, slots[lo].first, off->bit_size))
                                            : nir_ult(&b_, off, nir_imm_intN_t(&b_, slots[mid].first, off->bit_size));
                        PointerRef lhs = self(self, lo, mid);
                        PointerRef rhs = self(self, mid, hi);
                        return combine_selected_ptrs(cond, lhs, rhs, ptid);
                    };
                    out.is_ptr = true;
                    out.ptr = build_dyn_slot_tree(build_dyn_slot_tree, 0u, slots.size());
                    return true;
                }
            }
            if (opts_.tier2_argbuf && ptr.local_var && !ptr.local_is_scalar_or_vec) {
                nir_def *widx = nir_ushr_imm(&b_, off, 2);
                nir_def *w0 = nir_load_deref(&b_, nir_build_deref_array(&b_, nir_build_deref_var(&b_, ptr.local_var), widx));
                nir_def *w1 = nir_load_deref(&b_, nir_build_deref_array(&b_, nir_build_deref_var(&b_, ptr.local_var), nir_iadd_imm(&b_, widx, 1)));
                out.is_ptr = true;
                out.ptr = PointerRef{};
                out.ptr.kind = PtrKind::GlobalAddr;
                out.ptr.global_va = nir_pack_64_2x32_split(&b_, w0, w1);
                out.ptr.pointee_tid = ptid;
                out.ptr.byte_offset = nir_imm_int(&b_, 0);
                out.ptr.is_constant_space = (cur_mod_->types[res_tid].addr_space == 2u);
                return true;
            }
            out = make_zero_val(res_tid);
            return true;
        }
        // Handle struct & small array load by decomposing into element loads, propagating
        // exact power-of-2 sub-alignment from the parent load so naturally aligned fields
        // keep 32-bit/128-bit memory ops while explicitly unaligned/packed loads stay align 1.
        auto agg_elem_align = [&](uint32_t agg_tid, uint32_t byte_off) -> uint32_t {
            const uint32_t raw_base = align ? align : cur_mod_->type_align_bytes(agg_tid);
            const uint32_t base_pow2 = raw_base ? (raw_base & (~raw_base + 1u)) : 1u;
            if (byte_off == 0u) return base_pow2;
            const uint32_t off_pow2 = byte_off & (~byte_off + 1u);
            return std::min(base_pow2, off_pow2);
        };
        if (res_tid < cur_mod_->types.size() && cur_mod_->types[res_tid].kind == TypeKind::Struct) {
            out.is_agg = true;
            const AirType &st = cur_mod_->types[res_tid];
            for (uint32_t fi = 0; fi < st.fields.size(); ++fi) {
                PointerRef fp = ptr;
                const uint32_t foff = cur_mod_->struct_field_offset(res_tid, fi);
                if (foff > 0) {
                    fp.byte_offset = fp.byte_offset ? nir_iadd_imm(&b_, fp.byte_offset, static_cast<int>(foff))
                                                    : nir_imm_int(&b_, static_cast<int>(foff));
                }
                AirVal fv;
                const uint32_t falign = agg_elem_align(res_tid, foff);
                if (!lower_load(fp, st.fields[fi], falign, fv)) return false;
                out.agg.push_back(std::move(fv));
            }
            return true;
        }
        if (res_tid < cur_mod_->types.size() &&
            (cur_mod_->types[res_tid].kind == TypeKind::Array || is_non_nir_vector_type(res_tid)) &&
            cur_mod_->types[res_tid].count <= 64u) {
            out.is_agg = true;
            const AirType &at = cur_mod_->types[res_tid];
            const uint32_t esz = cur_mod_->type_size_bytes(at.elem_type);
            const uint32_t eal = (at.kind == TypeKind::Vector) ? 1u : cur_mod_->type_align_bytes(at.elem_type);
            const uint32_t stride = (eal > 1) ? ((esz + eal - 1u) & ~(eal - 1u)) : esz;
            for (uint32_t ei = 0; ei < static_cast<uint32_t>(at.count); ++ei) {
                PointerRef ep = ptr;
                const uint32_t eoff = ei * stride;
                if (eoff > 0) {
                    ep.byte_offset = ep.byte_offset ? nir_iadd_imm(&b_, ep.byte_offset, static_cast<int>(eoff))
                                                    : nir_imm_int(&b_, static_cast<int>(eoff));
                }
                AirVal ev;
                const uint32_t ealign = agg_elem_align(res_tid, eoff);
                if (!lower_load(ep, at.elem_type, ealign, ev)) return false;
                out.agg.push_back(std::move(ev));
            }
            return true;
        }
        // Handle loading a resource handle from a pointer-to-resource-array entry arg (e.g. array<texture2d, N>).
        if (ptr.is_resource_array_ptr &&
            (ptr.kind == PtrKind::Texture || ptr.kind == PtrKind::Sampler ||
             ptr.kind == PtrKind::DeviceBuffer || ptr.kind == PtrKind::ConstantBuffer) &&
            res_tid < cur_mod_->types.size()) {
            const AirType &rt = cur_mod_->types[res_tid];
            if (rt.kind == TypeKind::Pointer) {
                nir_def *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
                out.is_ptr = true;
                out.ptr = resolve_resource_array_ptr_load(ptr, off, rt.elem_type);
                return true;
            }
            if (rt.kind == TypeKind::Integer && rt.bit_width == 64u) {
                // LLVM SROA / InstCombine scalarized 8-byte opaque handle copy (bitcast + load i64).
                nir_def *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
                out.is_ptr = true;
                out.ptr = resolve_resource_array_ptr_load(ptr, off, 0u);
                out.ssa = nir_imm_int64(&b_, 1);
                return true;
            }
        }
        // Handle loading a resource pointer (device/constant buffer, texture, sampler, VFT) from an Argument Buffer!
        if (ptr.kind == PtrKind::Selected && ptr.sel_cond && ptr.sel_true && ptr.sel_false &&
            res_tid < cur_mod_->types.size() && cur_mod_->types[res_tid].kind == TypeKind::Pointer) {
            nir_def *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
            bool bv = false;
            if (eval_const_bool(ptr.sel_cond, bv)) {
                PointerRef chosen = bv ? *ptr.sel_true : *ptr.sel_false;
                chosen.byte_offset = off;
                return lower_load(chosen, res_tid, align, out);
            }
            PointerRef tp = *ptr.sel_true;
            PointerRef fp_p = *ptr.sel_false;
            tp.byte_offset = off;
            fp_p.byte_offset = off;
            AirVal tv, fv;
            if (!lower_load(tp, res_tid, align, tv) || !lower_load(fp_p, res_tid, align, fv)) return false;
            if (!tv.is_ptr || !fv.is_ptr) return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "Selected pointer load yielded non-pointer");
            const uint32_t ptid = cur_mod_->types[res_tid].elem_type;
            out.is_ptr = true;
            out.ptr = combine_selected_ptrs(ptr.sel_cond, tv.ptr, fv.ptr, ptid);
            return true;
        }
        if (res_tid < cur_mod_->types.size() && cur_mod_->types[res_tid].kind == TypeKind::Pointer &&
            !is_simdgroup_event_ptr_type(res_tid)) {
            if (ptr.kind == PtrKind::BufferArray) {
                nir_def *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
                const uint32_t ptid = cur_mod_->types[res_tid].elem_type;
                uint64_t bo = 0;
                if (eval_const_u64(off, bo)) {
                    const uint32_t elem_idx = static_cast<uint32_t>(bo / 8u);
                    const uint32_t slot = ptr.metal_index + elem_idx;
                    if (elem_idx < ptr.array_length && slot < 31u) {
                        out.is_ptr = true;
                        out.ptr = PointerRef{};
                        out.ptr.kind = PtrKind::DeviceBuffer;
                        out.ptr.metal_index = slot;
                        out.ptr.desc_slot = slot;
                        out.ptr.access = ptr.access ? ptr.access
                                                    : static_cast<uint32_t>(NM_AIR_ACCESS_READ | NM_AIR_ACCESS_WRITE);
                        out.ptr.pointee_tid = ptid;
                        out.ptr.byte_offset = nir_imm_int(&b_, 0);
                        return true;
                    }
                    out = make_zero_val(res_tid);
                    return true;
                }
                const uint32_t n = std::min<uint32_t>(ptr.array_length, 31u - std::min<uint32_t>(ptr.metal_index, 31u));
                if (n == 0u) {
                    out = make_zero_val(res_tid);
                    return true;
                }
                std::vector<PointerRef> elems;
                elems.reserve(n);
                for (uint32_t k = 0; k < n; ++k) {
                    PointerRef ep{};
                    ep.kind = PtrKind::DeviceBuffer;
                    ep.metal_index = ptr.metal_index + k;
                    ep.desc_slot = ptr.metal_index + k;
                    ep.access = ptr.access ? ptr.access
                                           : static_cast<uint32_t>(NM_AIR_ACCESS_READ | NM_AIR_ACCESS_WRITE);
                    ep.pointee_tid = ptid;
                    elems.push_back(std::move(ep));
                }
                nir_def *elem_idx = nir_ushr_imm(&b_, off, 3);
                out.is_ptr = true;
                out.ptr = build_selected_ptr_tree_rec(elems, 0u, elems.size(), elem_idx, nir_imm_int(&b_, 0), ptid);
                return true;
            }
            if (!opts_.tier2_argbuf && ptr.kind == PtrKind::ArgumentBuffer && ptr.argbuf_fields && !ptr.argbuf_fields->empty()) {
                nir_def *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
                uint64_t bo = 0;
                if (eval_const_u64(off, bo)) {
                    PointerRef resolved;
                    if (resolve_argbuf_ptr_field(ptr, static_cast<uint32_t>(bo), res_tid, resolved, true)) {
                        out.is_ptr = true;
                        out.ptr = std::move(resolved);
                        return true;
                    }
                    if (status_ != NM_AIR_OK) return false;
                } else {
                    const uint32_t ptid = cur_mod_->types[res_tid].elem_type;
                    std::vector<std::pair<uint64_t, PointerRef>> cands;
                    for (const auto &f : *ptr.argbuf_fields) {
                        if (f.kind == AirArgKind::Unknown) continue;
                        const uint32_t min_span = std::max(1u, f.array_length) * 8u;
                        const uint32_t span = std::max(min_span, f.byte_size);
                        for (uint32_t foff = f.byte_offset; foff + 8u <= f.byte_offset + span; foff += 8u) {
                            PointerRef resolved;
                            if (resolve_argbuf_ptr_field(ptr, foff, res_tid, resolved, false) &&
                                ptr_base_matches_result_ptr_type(resolved, res_tid)) {
                                if (!resolve_argbuf_ptr_field(ptr, foff, res_tid, resolved, true)) {
                                    if (status_ != NM_AIR_OK) return false;
                                    continue;
                                }
                                cands.push_back({foff, std::move(resolved)});
                            }
                        }
                    }
                    if (!cands.empty()) {
                        std::sort(cands.begin(), cands.end(),
                                  [](const auto &a, const auto &b) { return a.first < b.first; });
                        auto build_ab_tree = [&](auto &self, size_t lo, size_t hi) -> PointerRef {
                            if (lo + 1u >= hi) return cands[lo].second;
                            const size_t mid = lo + (hi - lo) / 2u;
                            nir_def *cond = (lo + 1u == mid)
                                                ? nir_ieq(&b_, off, nir_imm_intN_t(&b_, cands[lo].first, off->bit_size))
                                                : nir_ult(&b_, off, nir_imm_intN_t(&b_, cands[mid].first, off->bit_size));
                            return combine_selected_ptrs(cond, self(self, lo, mid), self(self, mid, hi), ptid);
                        };
                        out.is_ptr = true;
                        out.ptr = build_ab_tree(build_ab_tree, 0u, cands.size());
                        return true;
                    }
                }
            }
            // Tier 2 Argument Buffer / device pointer / descriptor-table load -> 64-bit GlobalAddr
            nir_def *va64 = nullptr;
            if (ptr.kind == PtrKind::GlobalAddr) {
                if (!ptr.from_direct_buf_arg) meta_.cs_reads_untracked_ptr = true;
                nir_def *addr = effective_global_va(ptr);
                struct _nir_load_global_indices gidx{};
                if (ptr.is_constant_space) {
                    gidx.access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
                }
                gidx.align_mul = std::max(8u, align);
                gidx.align_offset = 0;
                nir_def *pair = _nir_build_load_global(&b_, 2, 32, addr, gidx);
                va64 = nir_pack_64_2x32(&b_, pair);
            } else if (ptr.kind == PtrKind::ArgumentBuffer || ptr.kind == PtrKind::ConstantBuffer) {
                nir_def *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
                // Tier-2 ArgBuf Constant Pointer -> Bindless UBO (ldc.k / ldc.4) promotion:
                // When this 64-bit constant-space (as=2) pointer is strictly read-only, bind a
                // dedicated A6XX_UBO_0/1 descriptor in slots 200..231 at commit time (folding
                // spvDynamicOffsets into base_va + dyn_off when present!) so constant offsets
                // lower to hardware ldc.k in the preamble and dynamic offsets use Adreno 750's
                // dedicated Constant Cache (ldc.4) with zero TP contention or SP Memory Read!
                if (load_val_id != 0u && !ptr.is_promoted_tp_argbuf && ptr.metal_index < 31u &&
                    can_promote_argbuf_tp_in_stage()) {
                    uint32_t tp_slot = UINT32_MAX;
                    bool has_folded_dyn = false;
                    uint8_t promoted_ssbo_mode = 0u;
                    if (has_pre_an_) {
                        if (auto pit = promoted_load_slot_.find(load_val_id); pit != promoted_load_slot_.end()) {
                            tp_slot = pit->second;
                            auto dit = promoted_load_has_dyn_.find(load_val_id);
                            has_folded_dyn = (dit != promoted_load_has_dyn_.end() && dit->second);
                            auto sit = promoted_load_ssbo_mode_.find(load_val_id);
                            promoted_ssbo_mode = (sit != promoted_load_ssbo_mode_.end()) ? sit->second : 0u;
                        }
                    } else if (auto ait = promotable_argbuf_tp_loads_.find(load_val_id);
                               ait != promotable_argbuf_tp_loads_.end()) {
                        uint64_t bo = 0;
                        if (eval_const_u64(off, bo) && bo <= 0xFFFFu) {
                            promoted_ssbo_mode = ait->second.ssbo_mode;
                            tp_slot = get_or_alloc_argbuf_tp_slot(
                                ptr.metal_index, static_cast<uint32_t>(bo),
                                cur_mod_->types[res_tid].addr_space,
                                ait->second.dyn_buf_idx, ait->second.dyn_byte_off,
                                ait->second.max_bytes, promoted_ssbo_mode);
                            has_folded_dyn = (ait->second.dyn_buf_idx < 31u);
                        }
                    }
                    const bool is_valid_tp = (tp_slot != UINT32_MAX);
                    const bool is_direct_ubo = (is_valid_tp && (tp_slot & 0x80000000u) != 0u);
                    if (is_direct_ubo || (is_valid_tp && tp_slot < 232u)) {
                        out.is_ptr = true;
                        out.ptr = PointerRef{};
                        if (!is_direct_ubo && (promoted_ssbo_mode == 4u || promoted_ssbo_mode == 5u)) {
                            out.ptr.kind = (promoted_ssbo_mode == 4u) ? PtrKind::Texture : PtrKind::Sampler;
                            out.ptr.metal_index = ptr.metal_index;
                            out.ptr.desc_slot = tp_slot;
                            out.ptr.access = NM_AIR_ACCESS_READ;
                            out.ptr.is_promoted_tp_argbuf = true;
                            out.ptr.pointee_tid = cur_mod_->types[res_tid].elem_type;
                            if (promoted_ssbo_mode == 4u &&
                                out.ptr.pointee_tid < cur_mod_->types.size() &&
                                cur_mod_->types[out.ptr.pointee_tid].kind == TypeKind::Opaque) {
                                parse_tex_type_from_opaque_name(
                                    cur_mod_->types[out.ptr.pointee_tid].name,
                                    out.ptr.tex_dim, out.ptr.tex_array, out.ptr.tex_depth);
                            }
                            return true;
                        }
                        const bool is_promoted_ssbo = (!is_direct_ubo && promoted_ssbo_mode != 0u);
                        out.ptr.kind = is_promoted_ssbo ? PtrKind::DeviceBuffer : PtrKind::ConstantBuffer;
                        out.ptr.metal_index = ptr.metal_index;
                        out.ptr.desc_slot = is_direct_ubo ? (tp_slot & 0xFFu) : tp_slot;
                        out.ptr.is_direct_st6_ubo = is_direct_ubo;
                        out.ptr.address_space = is_promoted_ssbo ? 1u : 2u;
                        out.ptr.access = NM_AIR_ACCESS_READ;
                        out.ptr.is_constant_space = !is_promoted_ssbo;
                        out.ptr.is_promoted_tp_argbuf = true;
                        out.ptr.is_promoted_tp_u8_buf = (!is_direct_ubo && promoted_ssbo_mode == 2u);
                        out.ptr.is_promoted_lsu_ssbo = (!is_direct_ubo && promoted_ssbo_mode == 3u);
                        out.ptr.has_folded_dyn_off = has_folded_dyn;
                        out.ptr.pointee_tid = cur_mod_->types[res_tid].elem_type;
                        out.ptr.byte_offset = nir_imm_int(&b_, 0);
                        return true;
                    }
                }
                nir_def *buf = (opts_.bindless && !ptr.is_direct_st6_ubo)
                                   ? make_bindless_handle(stage_desc_set(), ptr.desc_slot)
                                   : nir_imm_int(&b_, static_cast<int>(ptr.is_direct_st6_ubo ? ptr.desc_slot : ptr.metal_index));
                struct _nir_load_ubo_indices idx{};
                idx.align_mul = std::max(4u, align);
                idx.align_offset = 0;
                idx.range_base = 0;
                idx.range = ptr.buffer_size ? ptr.buffer_size : 65536u;
                nir_def *pair = _nir_build_load_ubo(&b_, 2, 32, buf, off, idx);
                va64 = nir_pack_64_2x32(&b_, pair);
            } else if (ptr.kind == PtrKind::DeviceBuffer) {
                nir_def *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
                nir_def *buf = opts_.bindless
                                   ? make_bindless_handle(stage_desc_set(), ptr.desc_slot)
                                   : nir_imm_int(&b_, static_cast<int>(ptr.metal_index));
                struct _nir_load_ssbo_indices idx{};
                const bool is_cfg_ro_direct =
                    !ptr.is_promoted_tp_argbuf && ptr.metal_index < 31u &&
                    ((cfg_ro_direct_dev_mask_ & (1u << ptr.metal_index)) != 0u);
                if (ptr.is_promoted_lsu_ssbo) {
                    idx.access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE | ACCESS_COHERENT);
                } else if (ptr.is_promoted_tp_argbuf || ptr.address_space == 2u ||
                           !module_has_device_writes_ || is_cfg_ro_direct) {
                    idx.access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
                }
                idx.align_mul = std::max(4u, align);
                idx.align_offset = 0;
                nir_def *pair = _nir_build_load_ssbo(&b_, 2, 32, buf, off, idx);
                va64 = nir_pack_64_2x32(&b_, pair);
            } else if (ptr.kind == PtrKind::ThreadgroupBuffer) {
                nir_def *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
                nir_def *sh_off = threadgroup_offset(ptr, off);
                struct _nir_load_shared_indices idx{};
                idx.base = 0;
                idx.align_mul = shared_align_mul(ptr, off, std::max(4u, align), 4u);
                idx.align_offset = 0;
                nir_def *pair = _nir_build_load_shared(&b_, 2, 32, sh_off, idx);
                va64 = nir_pack_64_2x32(&b_, pair);
            }
            if (va64) {
                out.is_ptr = true;
                out.ptr = PointerRef{};
                out.ptr.kind = PtrKind::GlobalAddr;
                out.ptr.global_va = va64;
                out.ptr.pointee_tid = cur_mod_->types[res_tid].elem_type;
                out.ptr.byte_offset = nir_imm_int(&b_, 0);
                out.ptr.is_constant_space = (cur_mod_->types[res_tid].addr_space == 2u);
                return true;
            }
            if (ptr.kind == PtrKind::ArgumentBuffer) {
                return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE,
                            "argument buffer '" + ptr.argbuf_name + "' pointer load failed");
            }
        }

        uint32_t nc = 1, bs = 32;
        bool fp = false;
        if (!get_vec_info(res_tid, nc, bs, fp)) {
            return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "unsupported load result type");
        }
        const bool is_half_mem = (cur_mod_->types[res_tid].kind == TypeKind::Half ||
                                  (cur_mod_->types[res_tid].kind == TypeKind::Vector &&
                                   cur_mod_->types[cur_mod_->types[res_tid].elem_type].kind == TypeKind::Half));
        const uint32_t load_bs = (is_half_mem && !opts_.allow_fp16) ? 16u : (bs == 1 ? 8u : bs);
        const uint32_t eff_align = std::max(1u, align ? align : (load_bs / 8u));
        nir_def *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);

        if (ptr.kind == PtrKind::LocalAlloca) {
            if (ptr.local_is_scalar_or_vec && ptr.local_elem_tid == res_tid) {
                out.ssa = nir_load_var(&b_, ptr.local_var);
                return true;
            }
            if (ptr.local_is_typed_array && ptr.local_elem_tid == res_tid && ptr.local_elem_stride > 0) {
                nir_def *idx = nir_udiv_imm(&b_, off, ptr.local_elem_stride);
                nir_deref_instr *d = nir_build_deref_array(&b_, nir_build_deref_var(&b_, ptr.local_var), idx);
                out.ssa = nir_load_deref(&b_, d);
                return true;
            }
            if (!ptr.local_var || !glsl_type_is_array(ptr.local_var->type)) {
                return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "mismatched raw load from typed alloca");
            }
            out.ssa = load_from_word_array(ptr.local_var, off, res_tid);
            // Preserve pointer provenance across SROA/InstCombine i64 handle copies through LocalAlloca.
            if (res_tid < cur_mod_->types.size() && cur_mod_->types[res_tid].kind == TypeKind::Integer &&
                cur_mod_->types[res_tid].bit_width == 64u) {
                uint64_t bo = 0;
                if (eval_const_u64(off, bo)) {
                    if (auto vit = local_alloca_ptrs_.find(ptr.local_var); vit != local_alloca_ptrs_.end()) {
                        if (auto oit = vit->second.find(bo); oit != vit->second.end() && !oit->second.bases.empty()) {
                            out.is_ptr = true;
                            out.ptr = load_local_ptr_slot(oit->second, 0u);
                        }
                    }
                }
            }
            return true;
        }
        if (ptr.kind == PtrKind::ConstGlobalData) {
            if (nir_def *folded = try_fold_const_global_load(ptr.local_var, off, res_tid)) {
                out.ssa = folded;
                return true;
            }
            out.ssa = load_from_word_array(ptr.local_var, off, res_tid);
            return true;
        }
        if (ptr.kind == PtrKind::ConstantBuffer || ptr.kind == PtrKind::ArgumentBuffer) {
            nir_def *buf = (opts_.bindless && !ptr.is_direct_st6_ubo)
                               ? make_bindless_handle(stage_desc_set(), ptr.desc_slot)
                               : nir_imm_int(&b_, static_cast<int>(ptr.is_direct_st6_ubo ? ptr.desc_slot : ptr.metal_index));
            const uint32_t elem_bytes = std::max(1u, load_bs / 8u);
            uint64_t const_off_u64 = 0u;
            const bool off_is_const = eval_const_u64(off, const_off_u64);
            auto emit_ubo_chunk = [&](uint32_t chunk_nc, nir_def *chunk_off) -> nir_def * {
                struct _nir_load_ubo_indices idx{};
                idx.align_mul = eff_align;
                idx.align_offset = 0;
                idx.range_base = 0;
                if (ptr.is_promoted_tp_argbuf) {
                    idx.range = off_is_const ? (chunk_nc * elem_bytes) : ~0u;
                } else {
                    idx.range = ptr.buffer_size ? ptr.buffer_size : 65536u;
                }
                return _nir_build_load_ubo(&b_, chunk_nc, load_bs, buf, chunk_off, idx);
            };
            nir_def *v = nullptr;
            if (nc <= 4u) {
                v = emit_ubo_chunk(nc, off);
            } else {
                nir_def *lanes[16];
                for (uint32_t ci = 0; ci < nc; ) {
                    const uint32_t chunk = std::min(4u, nc - ci);
                    nir_def *coff = (ci == 0) ? off : nir_iadd_imm(&b_, off, static_cast<int>(ci * elem_bytes));
                    nir_def *cv = emit_ubo_chunk(chunk, coff);
                    for (uint32_t k = 0; k < chunk; ++k) {
                        lanes[ci + k] = (chunk == 1) ? cv : nir_channel(&b_, cv, k);
                    }
                    ci += chunk;
                }
                v = nir_vec(&b_, lanes, nc);
            }
            if (is_half_mem && !opts_.allow_fp16) v = nir_f2f32(&b_, v);
            else if (bs == 1) v = nir_i2b(&b_, v);
            out.ssa = v;
            return true;
        }
        if (ptr.kind == PtrKind::GlobalAddr) {
            if (!ptr.from_direct_buf_arg) meta_.cs_reads_untracked_ptr = true;
            nir_def *addr = effective_global_va(ptr);
            const uint32_t elem_bytes = std::max(1u, load_bs / 8u);
            const bool is_ro_direct_ga =
                !ptr.is_promoted_tp_argbuf && ptr.metal_index < 31u &&
                ((opts_.global_addr_buffer_mask & (1u << ptr.metal_index)) != 0u) &&
                (!(ptr.access & NM_AIR_ACCESS_WRITE)) &&
                (!module_has_device_writes_ ||
                 ((cfg_ro_direct_dev_mask_ & (1u << ptr.metal_index)) != 0u));
            const enum gl_access_qualifier gacc = (ptr.is_constant_space || is_ro_direct_ga)
                ? static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER)
                : (!(ptr.access & NM_AIR_ACCESS_WRITE)
                       ? static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE)
                       : static_cast<enum gl_access_qualifier>(0));
            nir_def *v = nullptr;
            if (nc <= 4u) {
                struct _nir_load_global_indices gidx{};
                gidx.access = gacc;
                gidx.align_mul = eff_align;
                gidx.align_offset = 0;
                v = _nir_build_load_global(&b_, nc, load_bs, addr, gidx);
            } else {
                nir_def *lanes[16];
                for (uint32_t ci = 0; ci < nc; ) {
                    const uint32_t chunk = std::min(4u, nc - ci);
                    nir_def *caddr = (ci == 0) ? addr : nir_iadd_imm(&b_, addr, static_cast<int64_t>(ci * elem_bytes));
                    struct _nir_load_global_indices gidx{};
                    gidx.access = gacc;
                    gidx.align_mul = eff_align;
                    gidx.align_offset = 0;
                    nir_def *cv = _nir_build_load_global(&b_, chunk, load_bs, caddr, gidx);
                    for (uint32_t k = 0; k < chunk; ++k) {
                        lanes[ci + k] = (chunk == 1) ? cv : nir_channel(&b_, cv, k);
                    }
                    ci += chunk;
                }
                v = nir_vec(&b_, lanes, nc);
            }
            if (is_half_mem && !opts_.allow_fp16) v = nir_f2f32(&b_, v);
            else if (bs == 1) v = nir_i2b(&b_, v);
            out.ssa = v;
            return true;
        }
        if (ptr.kind == PtrKind::DeviceBuffer) {
            static const bool sEnable8BitGlobalStore = []() {
                const char *e = std::getenv("NM_AIR_8BIT_GLOBAL_STORE");
                return !e || !e[0] || e[0] != '0';
            }();
            if (sEnable8BitGlobalStore &&
                entry_.stage == AirStage::Compute &&
                opts_.bindless &&
                !ptr.is_promoted_tp_argbuf &&
                !ptr.is_promoted_lsu_ssbo &&
                (ptr.access & NM_AIR_ACCESS_WRITE) &&
                (load_bs < 16u || eff_align < 2u) &&
                can_materialize_buffer_va(ptr)) {
                if (nir_def *addr = materialize_buffer_va(ptr)) {
                    const uint32_t elem_bytes = std::max(1u, load_bs / 8u);
                    nir_def *v = nullptr;
                    if (nc <= 4u) {
                        struct _nir_load_global_indices gidx{};
                        gidx.access = static_cast<enum gl_access_qualifier>(0);
                        gidx.align_mul = eff_align;
                        gidx.align_offset = 0;
                        v = _nir_build_load_global(&b_, nc, load_bs, addr, gidx);
                    } else {
                        nir_def *lanes[16];
                        for (uint32_t ci = 0; ci < nc; ) {
                            const uint32_t chunk = std::min(4u, nc - ci);
                            nir_def *caddr = (ci == 0) ? addr : nir_iadd_imm(&b_, addr, static_cast<int64_t>(ci * elem_bytes));
                            struct _nir_load_global_indices gidx{};
                            gidx.access = static_cast<enum gl_access_qualifier>(0);
                            gidx.align_mul = eff_align;
                            gidx.align_offset = 0;
                            nir_def *cv = _nir_build_load_global(&b_, chunk, load_bs, caddr, gidx);
                            for (uint32_t k = 0; k < chunk; ++k) {
                                lanes[ci + k] = (chunk == 1) ? cv : nir_channel(&b_, cv, k);
                            }
                            ci += chunk;
                        }
                        v = nir_vec(&b_, lanes, nc);
                    }
                    if (is_half_mem && !opts_.allow_fp16) v = nir_f2f32(&b_, v);
                    else if (bs == 1) v = nir_i2b(&b_, v);
                    out.ssa = v;
                    return true;
                }
            }
            nir_def *buf = opts_.bindless
                               ? make_bindless_handle(stage_desc_set(), ptr.desc_slot)
                               : nir_imm_int(&b_, static_cast<int>(ptr.metal_index));
            if (ptr.is_promoted_tp_u8_buf && opts_.bindless && load_bs == 8u && nc == 1u) {
                // Pure-i8 promoted Tier-2 ArgBuf buffer packed as 1D FMT6_8_UINT A6XX_TEX_BUFFER:
                // emit single-instruction nir_texop_txf (GLSL_SAMPLER_DIM_BUF) -> hardware
                // `isam.base1.1d (u32)(x)` through 32 KiB/SP TP L1 cache (zero shift/mask/cov)!
                nir_tex_instr *tex = nir_tex_instr_create(b_.shader, 2u);
                tex->op = nir_texop_txf;
                tex->sampler_dim = GLSL_SAMPLER_DIM_BUF;
                tex->is_array = false;
                tex->is_shadow = false;
                tex->coord_components = 1;
                tex->dest_type = nir_type_uint32;
                tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, buf);
                tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord, as_u32(off));
                nir_def_init(&tex->instr, &tex->def, 4, 32);
                nir_builder_instr_insert(&b_, &tex->instr);
                nir_def *u32_v = nir_channel(&b_, &tex->def, 0);
                nir_def *v = nir_u2u8(&b_, u32_v);
                promoted_u8_txf_u32_[v] = u32_v;
                if (bs == 1) v = nir_i2b(&b_, v);
                out.ssa = v;
                return true;
            }
            struct _nir_load_ssbo_indices idx{};
            const bool is_cfg_ro_direct =
                !ptr.is_promoted_tp_argbuf && ptr.metal_index < 31u &&
                ((cfg_ro_direct_dev_mask_ & (1u << ptr.metal_index)) != 0u);
            const bool can_reorder_tp =
                !ptr.is_promoted_lsu_ssbo &&
                ((ptr.address_space == 2u) || ptr.is_promoted_tp_argbuf ||
                 !module_has_device_writes_ || is_cfg_ro_direct);
            if (ptr.is_promoted_lsu_ssbo) {
                // TP-saturated Fragment shader promoted SSBO: omit ACCESS_CAN_REORDER and tag
                // ACCESS_COHERENT so Mesa ir3 routes through LSU `ldib.b.untyped.1d.*` (hardware
                // bounds-checked via t# SSBO descriptor, executing in parallel with saturated TP).
                idx.access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE | ACCESS_COHERENT);
            } else if (can_reorder_tp) {
                // Read-only buffer memory cannot change during the draw/dispatch, so the load may be
                // reordered (ir3 lowers to isam.v through the 32 KiB/SP TP L1 cache and hoists uniform loads).
                idx.access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
            } else if (!(ptr.access & NM_AIR_ACCESS_WRITE)) {
                idx.access = ACCESS_NON_WRITEABLE;
            }
            idx.align_mul = eff_align;
            idx.align_offset = 0;
            nir_def *v = nullptr;
            if (ptr.is_promoted_tp_argbuf && (load_bs == 8u || load_bs == 64u || eff_align < (load_bs / 8u))) {
                auto load_tp_u8 = [&](nir_def *boff) -> nir_def * {
                    nir_def *a2 = nir_iand_imm(&b_, boff, ~1u);
                    struct _nir_load_ssbo_indices bidx{};
                    bidx.access = idx.access;
                    bidx.align_mul = 2u;
                    bidx.align_offset = 0u;
                    nir_def *w16 = _nir_build_load_ssbo(&b_, 1, 16, buf, a2, bidx);
                    nir_def *sh = nir_ishl_imm(&b_, nir_iand_imm(&b_, boff, 1u), 3u);
                    return nir_u2u8(&b_, nir_ushr(&b_, nir_u2u32(&b_, w16), sh));
                };
                auto load_tp_u16 = [&](nir_def *boff, uint32_t al) -> nir_def * {
                    if (al >= 2u) {
                        struct _nir_load_ssbo_indices hidx{};
                        hidx.access = idx.access;
                        hidx.align_mul = al;
                        hidx.align_offset = 0u;
                        return _nir_build_load_ssbo(&b_, 1, 16, buf, boff, hidx);
                    }
                    nir_def *b0 = nir_u2u16(&b_, load_tp_u8(boff));
                    nir_def *b1 = nir_u2u16(&b_, load_tp_u8(nir_iadd_imm(&b_, boff, 1)));
                    return nir_ior(&b_, b0, nir_ishl_imm(&b_, b1, 8));
                };
                auto load_tp_u32 = [&](nir_def *boff, uint32_t al) -> nir_def * {
                    if (al >= 4u) {
                        struct _nir_load_ssbo_indices widx{};
                        widx.access = idx.access;
                        widx.align_mul = al;
                        widx.align_offset = 0u;
                        return _nir_build_load_ssbo(&b_, 1, 32, buf, boff, widx);
                    }
                    nir_def *h0 = nir_u2u32(&b_, load_tp_u16(boff, al));
                    nir_def *h1 = nir_u2u32(&b_, load_tp_u16(nir_iadd_imm(&b_, boff, 2), al));
                    return nir_ior(&b_, h0, nir_ishl_imm(&b_, h1, 16));
                };
                if (load_bs == 8u && nc == 2u && eff_align >= 2u) {
                    nir_def *w16 = load_tp_u16(off, eff_align);
                    nir_def *lanes[2] = {
                        nir_u2u8(&b_, w16),
                        nir_u2u8(&b_, nir_ushr_imm(&b_, nir_u2u32(&b_, w16), 8)),
                    };
                    v = nir_vec(&b_, lanes, 2);
                } else if (load_bs == 8u && nc == 4u && eff_align >= 4u) {
                    nir_def *w32 = load_tp_u32(off, eff_align);
                    nir_def *lanes[4] = {
                        nir_u2u8(&b_, w32),
                        nir_u2u8(&b_, nir_ushr_imm(&b_, w32, 8)),
                        nir_u2u8(&b_, nir_ushr_imm(&b_, w32, 16)),
                        nir_u2u8(&b_, nir_ushr_imm(&b_, w32, 24)),
                    };
                    v = nir_vec(&b_, lanes, 4);
                } else if (load_bs == 8u) {
                    nir_def *lanes[16]{};
                    for (uint32_t ci = 0; ci < nc; ++ci) {
                        lanes[ci] = load_tp_u8(ci == 0u ? off : nir_iadd_imm(&b_, off, static_cast<int>(ci)));
                    }
                    v = (nc == 1u) ? lanes[0] : nir_vec(&b_, lanes, nc);
                } else if (load_bs == 16u) {
                    nir_def *lanes[16]{};
                    for (uint32_t ci = 0; ci < nc; ++ci) {
                        lanes[ci] = load_tp_u16(ci == 0u ? off : nir_iadd_imm(&b_, off, static_cast<int>(ci * 2u)), eff_align);
                    }
                    v = (nc == 1u) ? lanes[0] : nir_vec(&b_, lanes, nc);
                } else if (load_bs == 32u) {
                    nir_def *lanes[16]{};
                    for (uint32_t ci = 0; ci < nc; ++ci) {
                        lanes[ci] = load_tp_u32(ci == 0u ? off : nir_iadd_imm(&b_, off, static_cast<int>(ci * 4u)), eff_align);
                    }
                    v = (nc == 1u) ? lanes[0] : nir_vec(&b_, lanes, nc);
                } else if (load_bs == 64u) {
                    nir_def *lanes[16]{};
                    for (uint32_t ci = 0; ci < nc; ++ci) {
                        nir_def *bo = (ci == 0u) ? off : nir_iadd_imm(&b_, off, static_cast<int>(ci * 8u));
                        nir_def *lo = load_tp_u32(bo, eff_align);
                        nir_def *hi = load_tp_u32(nir_iadd_imm(&b_, bo, 4), eff_align);
                        lanes[ci] = nir_pack_64_2x32_split(&b_, lo, hi);
                    }
                    v = (nc == 1u) ? lanes[0] : nir_vec(&b_, lanes, nc);
                }
            }
            if (!v) {
                v = _nir_build_load_ssbo(&b_, nc, load_bs, buf, off, idx);
            }
            if (is_half_mem && !opts_.allow_fp16) v = nir_f2f32(&b_, v);
            else if (bs == 1) v = nir_i2b(&b_, v);
            out.ssa = v;
            return true;
        }
        if (ptr.kind == PtrKind::ThreadgroupBuffer) {
            nir_def *sh_off = threadgroup_offset(ptr, off);
            struct _nir_load_shared_indices idx{};
            idx.base = 0;
            idx.align_mul = shared_align_mul(ptr, off, eff_align, std::max(1u, load_bs / 8u));
            idx.align_offset = 0;
            nir_def *v = nullptr;
            if (ptr.address_space == 4 && ptr.null_tex_cond) {
                bool const_oob = false;
                if (eval_const_bool(ptr.null_tex_cond, const_oob)) {
                    v = const_oob ? nir_imm_zero(&b_, nc, load_bs)
                                  : _nir_build_load_shared(&b_, nc, load_bs, sh_off, idx);
                } else {
                    v = _nir_build_load_shared(&b_, nc, load_bs, sh_off, idx);
                    v = nir_bcsel(&b_, ptr.null_tex_cond, nir_imm_zero(&b_, nc, load_bs), v);
                }
            } else {
                v = _nir_build_load_shared(&b_, nc, load_bs, sh_off, idx);
            }
            if (is_half_mem && !opts_.allow_fp16) v = nir_f2f32(&b_, v);
            else if (bs == 1) v = nir_i2b(&b_, v);
            out.ssa = v;
            return true;
        }
        if (ptr.kind == PtrKind::Selected && ptr.sel_cond && ptr.sel_true && ptr.sel_false) {
            bool bv = false;
            if (eval_const_bool(ptr.sel_cond, bv)) {
                PointerRef chosen = bv ? *ptr.sel_true : *ptr.sel_false;
                chosen.byte_offset = off;
                if (ptr.null_tex_cond && !chosen.null_tex_cond &&
                    chosen.kind == PtrKind::ThreadgroupBuffer && chosen.address_space == 4) {
                    chosen.null_tex_cond = ptr.null_tex_cond;
                }
                return lower_load(chosen, res_tid, align, out);
            }
            const bool t_dead = ptr_tree_is_dead_or_null(*ptr.sel_true);
            const bool f_dead = ptr_tree_is_dead_or_null(*ptr.sel_false);
            PointerRef tp = *ptr.sel_true;
            PointerRef fp_p = *ptr.sel_false;
            if (ptr.null_tex_cond) {
                if (!tp.null_tex_cond && tp.kind == PtrKind::ThreadgroupBuffer && tp.address_space == 4) {
                    tp.null_tex_cond = ptr.null_tex_cond;
                }
                if (!fp_p.null_tex_cond && fp_p.kind == PtrKind::ThreadgroupBuffer && fp_p.address_space == 4) {
                    fp_p.null_tex_cond = ptr.null_tex_cond;
                }
            }
            const bool res_is_i64_or_ptr =
                res_tid < cur_mod_->types.size() &&
                (cur_mod_->types[res_tid].kind == TypeKind::Pointer ||
                 (cur_mod_->types[res_tid].kind == TypeKind::Integer && cur_mod_->types[res_tid].bit_width == 64u));
            const bool t_ok = !t_dead && can_scalar_load_from_ptr(tp, res_is_i64_or_ptr);
            const bool f_ok = !f_dead && can_scalar_load_from_ptr(fp_p, res_is_i64_or_ptr);
            if (!t_ok && !f_ok) {
                // Fall through to honest failure below
            } else if (t_ok && !f_ok && !f_dead) {
                tp.byte_offset = off;
                return lower_load(tp, res_tid, align, out);
            } else if (f_ok && !t_ok && !t_dead) {
                fp_p.byte_offset = off;
                return lower_load(fp_p, res_tid, align, out);
            } else {
                nir_variable *tmp = create_temp_var(glsl_type_for(res_tid), "sel_ld");
                tp.byte_offset = off;
                fp_p.byte_offset = off;
                nir_if *nif = nir_push_if(&b_, ptr.sel_cond);
                AirVal tv = t_ok ? AirVal{} : make_zero_val(res_tid);
                if (t_ok && !lower_load(tp, res_tid, align, tv)) return false;
                if (tv.ssa) nir_store_var(&b_, tmp, tv.ssa, (1u << tv.ssa->num_components) - 1u);
                nir_push_else(&b_, nif);
                AirVal fv = f_ok ? AirVal{} : make_zero_val(res_tid);
                if (f_ok && !lower_load(fp_p, res_tid, align, fv)) return false;
                if (fv.ssa) nir_store_var(&b_, tmp, fv.ssa, (1u << fv.ssa->num_components) - 1u);
                nir_pop_if(&b_, nif);
                out.ssa = nir_load_var(&b_, tmp);
                return true;
            }
        }
        const int res_kind = (res_tid < cur_mod_->types.size()) ? static_cast<int>(cur_mod_->types[res_tid].kind) : -1;
        const uint32_t res_bw = (res_tid < cur_mod_->types.size()) ? cur_mod_->types[res_tid].bit_width : 0u;
        const bool res_is_i64_or_ptr_diag =
            res_tid < cur_mod_->types.size() &&
            (cur_mod_->types[res_tid].kind == TypeKind::Pointer ||
             (cur_mod_->types[res_tid].kind == TypeKind::Integer && cur_mod_->types[res_tid].bit_width == 64u));
        std::string sel_info;
        if (ptr.kind == PtrKind::Selected) {
            sel_info = ", sel_cond=" + std::to_string(ptr.sel_cond ? 1 : 0) +
                       ", sel_t=" + (ptr.sel_true ? std::string(ptr_kind_name(ptr.sel_true->kind)) : std::string("null")) +
                       ", sel_f=" + (ptr.sel_false ? std::string(ptr_kind_name(ptr.sel_false->kind)) : std::string("null")) +
                       ", t_dead=" + std::to_string(ptr.sel_true && ptr_tree_is_dead_or_null(*ptr.sel_true) ? 1 : 0) +
                       ", f_dead=" + std::to_string(ptr.sel_false && ptr_tree_is_dead_or_null(*ptr.sel_false) ? 1 : 0) +
                       ", t_ok=" + std::to_string(ptr.sel_true && can_scalar_load_from_ptr(*ptr.sel_true, res_is_i64_or_ptr_diag) ? 1 : 0) +
                       ", f_ok=" + std::to_string(ptr.sel_false && can_scalar_load_from_ptr(*ptr.sel_false, res_is_i64_or_ptr_diag) ? 1 : 0) +
                       ", t_arr=" + std::to_string(ptr.sel_true && ptr.sel_true->is_resource_array_ptr ? 1 : 0) +
                       ", f_arr=" + std::to_string(ptr.sel_false && ptr.sel_false->is_resource_array_ptr ? 1 : 0);
        }
        return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE,
                    "load from invalid/untracked pointer origin (fn=" +
                        (cur_fn_ ? cur_fn_->name : std::string("<none>")) +
                        ", ptr_kind=" + ptr_kind_name(ptr.kind) +
                        ", res_tid=" + std::to_string(res_tid) +
                        ", res_kind=" + std::to_string(res_kind) +
                        ", res_bw=" + std::to_string(res_bw) +
                        ", mloc=" + std::to_string(ptr.metal_index) +
                        ", alen=" + std::to_string(ptr.array_length) + sel_info + ")");
    }

    static bool ptr_tree_is_dead_or_null(const PointerRef &p, int depth = 0) {
        if (depth > 32) return false;
        switch (p.kind) {
            case PtrKind::PredicatedOff:
                return true;
            case PtrKind::Invalid:
                return p.is_null_or_dead_const;
            case PtrKind::Texture:
                return p.is_null_tex;
            case PtrKind::Selected:
                return p.sel_true && p.sel_false &&
                       ptr_tree_is_dead_or_null(*p.sel_true, depth + 1) &&
                       ptr_tree_is_dead_or_null(*p.sel_false, depth + 1);
            default:
                return false;
        }
    }

    static bool ptr_tree_has_scalar_readable_leaf(const PointerRef &p, int depth = 0) {
        if (depth > 32) return false;
        switch (p.kind) {
            case PtrKind::LocalAlloca:
            case PtrKind::ConstGlobalData:
            case PtrKind::FuncConstGlobal:
            case PtrKind::ConstantBuffer:
            case PtrKind::ArgumentBuffer:
            case PtrKind::GlobalAddr:
            case PtrKind::DeviceBuffer:
            case PtrKind::ThreadgroupBuffer:
            case PtrKind::PredicatedOff:
                return !p.is_resource_array_ptr;
            case PtrKind::Invalid:
                return p.is_null_or_dead_const;
            case PtrKind::Selected:
                return (p.sel_true && ptr_tree_has_scalar_readable_leaf(*p.sel_true, depth + 1)) ||
                       (p.sel_false && ptr_tree_has_scalar_readable_leaf(*p.sel_false, depth + 1));
            default:
                return false;
        }
    }

    static bool ptr_tree_has_writable_leaf(const PointerRef &p, int depth = 0) {
        if (depth > 32) return false;
        switch (p.kind) {
            case PtrKind::LocalAlloca:
            case PtrKind::GlobalAddr:
            case PtrKind::DeviceBuffer:
            case PtrKind::ThreadgroupBuffer:
                return true;
            case PtrKind::Selected:
                return (p.sel_true && ptr_tree_has_writable_leaf(*p.sel_true, depth + 1)) ||
                       (p.sel_false && ptr_tree_has_writable_leaf(*p.sel_false, depth + 1));
            default:
                return false;
        }
    }

    bool lower_store(const PointerRef &ptr, const AirVal &val, uint32_t align) {
        if (!bf16_lowering_enabled() && type_uses_bfloat(val.type_id)) {
            return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "unsupported LLVM bfloat type (BF16 lowering not implemented)");
        }
        if (ptr.kind == PtrKind::PredicatedOff ||
            (ptr.kind == PtrKind::Invalid && ptr.is_null_or_dead_const)) {
            return true;
        }
        if (ptr.kind == PtrKind::ThreadgroupBuffer && ptr.address_space == 4 && ptr.null_tex_cond) {
            bool const_oob = false;
            if (eval_const_bool(ptr.null_tex_cond, const_oob)) {
                if (const_oob) return true;
                PointerRef p2 = ptr;
                p2.null_tex_cond = nullptr;
                return lower_store(p2, val, align);
            }
            PointerRef p2 = ptr;
            p2.null_tex_cond = nullptr;
            ++dynamic_cf_depth_;
            nir_if *nif = nir_push_if(&b_, nir_inot(&b_, ptr.null_tex_cond));
            const bool ok = lower_store(p2, val, align);
            nir_pop_if(&b_, nif);
            --dynamic_cf_depth_;
            return ok;
        }
        auto agg_store_align = [&](uint32_t agg_tid, uint32_t byte_off) -> uint32_t {
            const uint32_t raw_base = align ? align : cur_mod_->type_align_bytes(agg_tid);
            const uint32_t base_pow2 = raw_base ? (raw_base & (~raw_base + 1u)) : 1u;
            if (byte_off == 0u) return base_pow2;
            const uint32_t off_pow2 = byte_off & (~byte_off + 1u);
            return std::min(base_pow2, off_pow2);
        };
        if (val.is_agg && val.type_id < cur_mod_->types.size() && cur_mod_->types[val.type_id].kind == TypeKind::Struct) {
            const AirType &st = cur_mod_->types[val.type_id];
            for (uint32_t fi = 0; fi < st.fields.size() && fi < val.agg.size(); ++fi) {
                PointerRef fp = ptr;
                const uint32_t foff = cur_mod_->struct_field_offset(val.type_id, fi);
                if (foff > 0) {
                    fp.byte_offset = fp.byte_offset ? nir_iadd_imm(&b_, fp.byte_offset, static_cast<int>(foff))
                                                    : nir_imm_int(&b_, static_cast<int>(foff));
                }
                const uint32_t falign = agg_store_align(val.type_id, foff);
                if (!lower_store(fp, val.agg[fi], falign)) return false;
            }
            return true;
        }
        if (val.is_agg && val.type_id < cur_mod_->types.size() &&
            (cur_mod_->types[val.type_id].kind == TypeKind::Array || is_non_nir_vector_type(val.type_id))) {
            const AirType &at = cur_mod_->types[val.type_id];
            const uint32_t esz = cur_mod_->type_size_bytes(at.elem_type);
            const uint32_t eal = (at.kind == TypeKind::Vector) ? 1u : cur_mod_->type_align_bytes(at.elem_type);
            const uint32_t stride = (eal > 1) ? ((esz + eal - 1u) & ~(eal - 1u)) : esz;
            for (uint32_t ei = 0; ei < static_cast<uint32_t>(at.count) && ei < val.agg.size(); ++ei) {
                PointerRef ep = ptr;
                const uint32_t eoff = ei * stride;
                if (eoff > 0) {
                    ep.byte_offset = ep.byte_offset ? nir_iadd_imm(&b_, ep.byte_offset, static_cast<int>(eoff))
                                                    : nir_imm_int(&b_, static_cast<int>(eoff));
                }
                const uint32_t ealign = agg_store_align(val.type_id, eoff);
                if (!lower_store(ep, val.agg[ei], ealign)) return false;
            }
            return true;
        }
        if (val.is_ptr && ptr.kind == PtrKind::Selected && ptr.sel_cond && ptr.sel_true && ptr.sel_false) {
            nir_def *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
            bool bv = false;
            if (eval_const_bool(ptr.sel_cond, bv)) {
                PointerRef chosen = bv ? *ptr.sel_true : *ptr.sel_false;
                chosen.byte_offset = off;
                return lower_store(chosen, val, align);
            }
            PointerRef tp = *ptr.sel_true;
            PointerRef fp_p = *ptr.sel_false;
            tp.byte_offset = off;
            fp_p.byte_offset = off;
            ++dynamic_cf_depth_;
            nir_if *nif = nir_push_if(&b_, ptr.sel_cond);
            bool ok = lower_store(tp, val, align);
            nir_push_else(&b_, nif);
            if (ok) ok = lower_store(fp_p, val, align);
            nir_pop_if(&b_, nif);
            --dynamic_cf_depth_;
            return ok;
        }
        if (val.is_ptr && ptr.kind == PtrKind::LocalAlloca && ptr.local_var) {
            nir_def *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
            uint64_t bo = 0;
            if (eval_const_u64(off, bo)) {
                return store_local_ptr_slot(local_alloca_ptrs_[ptr.local_var][bo], val.ptr, nullptr);
            }
            // Dynamic-offset pointer store into a LocalAlloca (e.g. stack pointer array written in a loop):
            // update every candidate pointer slot matching `off == slot_off`.
            std::vector<uint64_t> target_offs;
            if (auto oit = local_alloca_ptr_offsets_.find(ptr.local_var);
                oit != local_alloca_ptr_offsets_.end() && !oit->second.empty()) {
                target_offs = oit->second;
            }
            auto &slot_map = local_alloca_ptrs_[ptr.local_var];
            for (const auto &[so, _] : slot_map) {
                if (std::find(target_offs.begin(), target_offs.end(), so) == target_offs.end()) {
                    target_offs.push_back(so);
                }
            }
            if (target_offs.empty() && glsl_type_is_array(ptr.local_var->type)) {
                const uint32_t total_bytes = glsl_get_length(ptr.local_var->type) * 4u;
                const uint32_t ptr_stride = 8u;
                if (total_bytes >= ptr_stride && total_bytes / ptr_stride <= 64u) {
                    for (uint32_t so = 0; so + ptr_stride <= total_bytes; so += ptr_stride) {
                        target_offs.push_back(so);
                    }
                }
            }
            if (!target_offs.empty()) {
                std::sort(target_offs.begin(), target_offs.end());
                for (uint64_t slot_off : target_offs) {
                    nir_def *match = nir_ieq(&b_, off, nir_imm_intN_t(&b_, slot_off, off->bit_size));
                    if (!store_local_ptr_slot(slot_map[slot_off], val.ptr, match)) return false;
                }
                return true;
            }
        }
        if (val.is_ptr && val.ptr.kind == PtrKind::GlobalAddr) {
            nir_def *pair = nir_unpack_64_2x32(&b_, effective_global_va(val.ptr));
            if (ptr.kind == PtrKind::GlobalAddr) {
                if (!ptr.from_direct_buf_arg) meta_.cs_writes_untracked_ptr = true;
                nir_def *addr = effective_global_va(ptr);
                struct _nir_store_global_indices gidx{};
                gidx.write_mask = 0x3u;
                gidx.align_mul = std::max(4u, align);
                gidx.align_offset = 0;
                _nir_build_store_global(&b_, pair, addr, gidx);
                return true;
            }
            if (ptr.kind == PtrKind::DeviceBuffer) {
                nir_def *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
                nir_def *buf = opts_.bindless
                                   ? make_bindless_handle(stage_desc_set(), ptr.desc_slot)
                                   : nir_imm_int(&b_, static_cast<int>(ptr.metal_index));
                struct _nir_store_ssbo_indices idx{};
                idx.write_mask = 0x3u;
                idx.align_mul = std::max(4u, align);
                idx.align_offset = 0;
                _nir_build_store_ssbo(&b_, pair, buf, off, idx);
                return true;
            }
            if (ptr.kind == PtrKind::ThreadgroupBuffer) {
                nir_def *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
                nir_def *sh_off = threadgroup_offset(ptr, off);
                struct _nir_store_shared_indices idx{};
                idx.base = 0;
                idx.write_mask = 0x3u;
                idx.align_mul = shared_align_mul(ptr, off, std::max(4u, align), 4u);
                idx.align_offset = 0;
                _nir_build_store_shared(&b_, pair, sh_off, idx);
                return true;
            }
            if (opts_.tier2_argbuf && ptr.kind == PtrKind::LocalAlloca && ptr.local_var && !ptr.local_is_scalar_or_vec) {
                nir_def *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
                nir_def *widx = nir_ushr_imm(&b_, off, 2);
                nir_store_deref(&b_, nir_build_deref_array(&b_, nir_build_deref_var(&b_, ptr.local_var), widx),
                                nir_channel(&b_, pair, 0), 0x1u);
                nir_store_deref(&b_, nir_build_deref_array(&b_, nir_build_deref_var(&b_, ptr.local_var), nir_iadd_imm(&b_, widx, 1)),
                                nir_channel(&b_, pair, 1), 0x1u);
                return true;
            }
        }
        if (!val.ssa) return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "store of non-SSA value (ptr=" + std::string(ptr_kind_name(ptr.kind)) + ", val_is_ptr=" + std::to_string(val.is_ptr) + ", val_ptr=" + std::string(ptr_kind_name(val.ptr.kind)) + ", val_is_agg=" + std::to_string(val.is_agg) + ", val_tid=" + std::to_string(val.type_id) + ")");
        uint32_t nc = val.ssa->num_components;
        uint32_t bs = val.ssa->bit_size;
        const bool is_half_mem = (val.type_id < cur_mod_->types.size()) &&
                                 (cur_mod_->types[val.type_id].kind == TypeKind::Half ||
                                  (cur_mod_->types[val.type_id].kind == TypeKind::Vector &&
                                   cur_mod_->types[cur_mod_->types[val.type_id].elem_type].kind == TypeKind::Half));
        nir_def *sv = val.ssa;
        if (is_half_mem && !opts_.allow_fp16 && bs == 32) {
            sv = nir_f2f16(&b_, sv);
            bs = 16;
        } else if (bs == 1) {
            sv = nir_b2i8(&b_, sv);
            bs = 8;
        }
        const uint32_t eff_align = std::max(1u, align ? align : (bs / 8u));
        nir_def *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
        const uint32_t wrmask = (1u << nc) - 1u;

        if (in_static_init_) {
            if (ptr.kind == PtrKind::FuncConstGlobal) {
                return true; // Direct FC globals already resolve via load_func_constant()
            }
            if (ptr.kind == PtrKind::ConstGlobalData && ptr.local_var && glsl_type_is_array(ptr.local_var->type)) {
                store_to_word_array(ptr.local_var, off, val.ssa, val.type_id);
                // Keep compile-time constant shadow buffer in sync for FC-derived static_init globals,
                // but immediately invalidate if this store executes inside a non-folded dynamic branch/loop!
                auto sit = const_global_shadow_.find(ptr.local_var);
                if (sit != const_global_shadow_.end()) {
                    if (dynamic_cf_depth_ > 0) {
                        const_global_shadow_.erase(sit);
                        return true;
                    }
                    uint64_t bo = 0;
                    bool ok = eval_const_u64(off, bo);
                    const uint32_t mem_bs = is_half_mem ? 16u : (val.ssa->bit_size == 1 ? 8u : val.ssa->bit_size);
                    const uint32_t eb = std::max(1u, mem_bs / 8u);
                    if (ok && !(is_half_mem && val.ssa->bit_size == 32)) {
                        for (uint32_t ci = 0; ci < nc && ok; ++ci) {
                            uint64_t lane_v = 0;
                            if (!eval_const_u64(val.ssa, lane_v, ci)) { ok = false; break; }
                            for (uint32_t bi = 0; bi < eb; ++bi) {
                                const uint64_t pos = bo + ci * eb + bi;
                                const uint32_t wi = static_cast<uint32_t>(pos / 4u);
                                const uint32_t sh = static_cast<uint32_t>((pos % 4u) * 8u);
                                if (wi < sit->second.size()) {
                                    const uint32_t byte = static_cast<uint32_t>((lane_v >> (bi * 8u)) & 0xFFu);
                                    sit->second[wi] = (sit->second[wi] & ~(0xFFu << sh)) | (byte << sh);
                                }
                            }
                        }
                    } else {
                        ok = false;
                    }
                    if (!ok) const_global_shadow_.erase(sit);
                }
                return true;
            }
        }
        if (ptr.kind == PtrKind::LocalAlloca) {
            if (ptr.local_is_scalar_or_vec && ptr.local_elem_tid == val.type_id) {
                nir_store_var(&b_, ptr.local_var, val.ssa, wrmask);
                return true;
            }
            if (ptr.local_is_typed_array && ptr.local_elem_tid == val.type_id && ptr.local_elem_stride > 0) {
                nir_def *idx = nir_udiv_imm(&b_, off, ptr.local_elem_stride);
                nir_deref_instr *d = nir_build_deref_array(&b_, nir_build_deref_var(&b_, ptr.local_var), idx);
                nir_store_deref(&b_, d, val.ssa, wrmask);
                return true;
            }
            if (!ptr.local_var || !glsl_type_is_array(ptr.local_var->type)) {
                return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "mismatched raw store to typed alloca");
            }
            store_to_word_array(ptr.local_var, off, val.ssa, val.type_id);
            return true;
        }
        if (ptr.kind == PtrKind::GlobalAddr) {
            if (!ptr.from_direct_buf_arg) meta_.cs_writes_untracked_ptr = true;
            nir_def *addr = effective_global_va(ptr);
            const uint32_t elem_bytes = std::max(1u, bs / 8u);
            if (nc <= 4u) {
                struct _nir_store_global_indices gidx{};
                gidx.write_mask = wrmask;
                gidx.align_mul = eff_align;
                gidx.align_offset = 0;
                _nir_build_store_global(&b_, sv, addr, gidx);
            } else {
                for (uint32_t ci = 0; ci < nc; ) {
                    const uint32_t chunk = std::min(4u, nc - ci);
                    nir_def *caddr = (ci == 0) ? addr : nir_iadd_imm(&b_, addr, static_cast<int64_t>(ci * elem_bytes));
                    nir_def *clanes[4];
                    for (uint32_t k = 0; k < chunk; ++k) clanes[k] = nir_channel(&b_, sv, ci + k);
                    nir_def *cv = (chunk == 1) ? clanes[0] : nir_vec(&b_, clanes, chunk);
                    struct _nir_store_global_indices gidx{};
                    gidx.write_mask = (1u << chunk) - 1u;
                    gidx.align_mul = eff_align;
                    gidx.align_offset = 0;
                    _nir_build_store_global(&b_, cv, caddr, gidx);
                    ci += chunk;
                }
            }
            return true;
        }
        if (ptr.kind == PtrKind::DeviceBuffer) {
            static const bool sEnablePackUchar4Store = []() {
                const char *e = std::getenv("NM_AIR_PACK_UCHAR4_STORE");
                return e && e[0] == '1';
            }();
            if (sEnablePackUchar4Store &&
                entry_.stage == AirStage::Compute &&
                bs == 8u && nc == 4u && wrmask == 0xFu && eff_align >= 4u) {
                nir_def *c0 = nir_u2u32(&b_, nir_channel(&b_, sv, 0));
                nir_def *c1 = nir_ishl_imm(&b_, nir_u2u32(&b_, nir_channel(&b_, sv, 1)), 8);
                nir_def *c2 = nir_ishl_imm(&b_, nir_u2u32(&b_, nir_channel(&b_, sv, 2)), 16);
                nir_def *c3 = nir_ishl_imm(&b_, nir_u2u32(&b_, nir_channel(&b_, sv, 3)), 24);
                nir_def *packed = nir_ior(&b_, nir_ior(&b_, c0, c1), nir_ior(&b_, c2, c3));
                nir_def *buf = opts_.bindless
                                   ? make_bindless_handle(stage_desc_set(), ptr.desc_slot)
                                   : nir_imm_int(&b_, static_cast<int>(ptr.metal_index));
                struct _nir_store_ssbo_indices idx{};
                idx.write_mask = 1u;
                idx.align_mul = eff_align;
                idx.align_offset = 0;
                _nir_build_store_ssbo(&b_, packed, buf, off, idx);
                return true;
            }
            static const bool sEnable8BitGlobalStore = []() {
                const char *e = std::getenv("NM_AIR_8BIT_GLOBAL_STORE");
                return !e || !e[0] || e[0] != '0';
            }();
            if (sEnable8BitGlobalStore &&
                entry_.stage == AirStage::Compute &&
                opts_.bindless &&
                !ptr.is_promoted_tp_argbuf &&
                !ptr.is_promoted_lsu_ssbo &&
                (bs < 16u || eff_align < 2u) &&
                can_materialize_buffer_va(ptr)) {
                if (nir_def *addr = materialize_buffer_va(ptr)) {
                    const uint32_t elem_bytes = std::max(1u, bs / 8u);
                    if (nc <= 4u) {
                        struct _nir_store_global_indices gidx{};
                        gidx.write_mask = wrmask;
                        gidx.align_mul = eff_align;
                        gidx.align_offset = 0;
                        _nir_build_store_global(&b_, sv, addr, gidx);
                    } else {
                        for (uint32_t ci = 0; ci < nc; ) {
                            const uint32_t chunk = std::min(4u, nc - ci);
                            nir_def *caddr = (ci == 0) ? addr : nir_iadd_imm(&b_, addr, static_cast<int64_t>(ci * elem_bytes));
                            nir_def *clanes[4];
                            for (uint32_t k = 0; k < chunk; ++k) clanes[k] = nir_channel(&b_, sv, ci + k);
                            nir_def *cv = (chunk == 1) ? clanes[0] : nir_vec(&b_, clanes, chunk);
                            struct _nir_store_global_indices gidx{};
                            gidx.write_mask = (1u << chunk) - 1u;
                            gidx.align_mul = eff_align;
                            gidx.align_offset = 0;
                            _nir_build_store_global(&b_, cv, caddr, gidx);
                            ci += chunk;
                        }
                    }
                    return true;
                }
            }
            nir_def *buf = opts_.bindless
                               ? make_bindless_handle(stage_desc_set(), ptr.desc_slot)
                               : nir_imm_int(&b_, static_cast<int>(ptr.metal_index));
            struct _nir_store_ssbo_indices idx{};
            idx.write_mask = wrmask;
            idx.align_mul = eff_align;
            idx.align_offset = 0;
            _nir_build_store_ssbo(&b_, sv, buf, off, idx);
            return true;
        }
        if (ptr.kind == PtrKind::ThreadgroupBuffer) {
            nir_def *sh_off = threadgroup_offset(ptr, off);
            struct _nir_store_shared_indices idx{};
            idx.base = 0;
            idx.write_mask = wrmask;
            idx.align_mul = shared_align_mul(ptr, off, eff_align, std::max(1u, bs / 8u));
            idx.align_offset = 0;
            _nir_build_store_shared(&b_, sv, sh_off, idx);
            return true;
        }
        if (ptr.kind == PtrKind::Selected && ptr.sel_cond && ptr.sel_true && ptr.sel_false) {
            bool bv = false;
            if (eval_const_bool(ptr.sel_cond, bv)) {
                PointerRef chosen = bv ? *ptr.sel_true : *ptr.sel_false;
                chosen.byte_offset = off;
                if (ptr.null_tex_cond && !chosen.null_tex_cond &&
                    chosen.kind == PtrKind::ThreadgroupBuffer && chosen.address_space == 4) {
                    chosen.null_tex_cond = ptr.null_tex_cond;
                }
                return lower_store(chosen, val, align);
            }
            const bool t_writable = ptr_tree_has_writable_leaf(*ptr.sel_true);
            const bool f_writable = ptr_tree_has_writable_leaf(*ptr.sel_false);
            if (!t_writable && !f_writable) {
                return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE,
                            "store to read-only or untracked Selected pointer (fn=" +
                                (cur_fn_ ? cur_fn_->name : std::string("<none>")) +
                                ", sel_t=" + ptr_kind_name(ptr.sel_true->kind) +
                                ", sel_f=" + ptr_kind_name(ptr.sel_false->kind) + ")");
            }
            PointerRef tp = *ptr.sel_true;
            PointerRef fp_p = *ptr.sel_false;
            tp.byte_offset = off;
            fp_p.byte_offset = off;
            if (ptr.null_tex_cond) {
                if (!tp.null_tex_cond && tp.kind == PtrKind::ThreadgroupBuffer && tp.address_space == 4) {
                    tp.null_tex_cond = ptr.null_tex_cond;
                }
                if (!fp_p.null_tex_cond && fp_p.kind == PtrKind::ThreadgroupBuffer && fp_p.address_space == 4) {
                    fp_p.null_tex_cond = ptr.null_tex_cond;
                }
            }
            ++dynamic_cf_depth_;
            nir_if *nif = nir_push_if(&b_, ptr.sel_cond);
            bool ok = true;
            if (t_writable) ok = lower_store(tp, val, align);
            if (f_writable) {
                nir_push_else(&b_, nif);
                if (ok) ok = lower_store(fp_p, val, align);
            }
            nir_pop_if(&b_, nif);
            --dynamic_cf_depth_;
            return ok;
        }
        return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE,
                    "store to read-only or untracked pointer origin (fn=" +
                        (cur_fn_ ? cur_fn_->name : std::string("<none>")) +
                        ", ptr_kind=" + ptr_kind_name(ptr.kind) +
                        ", is_null=" + std::to_string(ptr.is_null_or_dead_const ? 1 : 0) + ")");
    }

    bool lower_cast_val(const AirVal &src, uint32_t dst_tid, uint32_t opcode, AirVal &out) {
        out.type_id = dst_tid;
        if (opcode == 0xFFFFu) { // Freeze / identity
            out = src;
            return true;
        }
        if (src.is_ptr && (opcode == 11 || opcode == 12)) { // BitCast / AddrSpaceCast on pointer
            out = src;
            out.type_id = dst_tid;
            if (dst_tid < cur_mod_->types.size() && cur_mod_->types[dst_tid].kind == TypeKind::Pointer) {
                out.ptr.pointee_tid = cur_mod_->types[dst_tid].elem_type;
                if (opcode == 12) {
                    out.ptr.is_constant_space = (cur_mod_->types[dst_tid].addr_space == 2u);
                } else if (cur_mod_->types[dst_tid].addr_space == 2u) {
                    out.ptr.is_constant_space = true;
                }
            }
            return true;
        }
        if (src.is_ptr && opcode == 9) { // PtrToInt
            uint32_t dnc = 1, dbs = 64;
            bool dfp = false;
            if (!get_vec_info(dst_tid, dnc, dbs, dfp)) return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "PtrToInt unsupported dst type");
            nir_def *va = (src.ptr.kind == PtrKind::GlobalAddr)
                              ? effective_global_va(src.ptr)
                              : (src.ptr.byte_offset ? nir_u2u64(&b_, src.ptr.byte_offset) : nir_imm_int64(&b_, 0));
            out.ssa = (dbs == 64) ? va : nir_u2uN(&b_, va, dbs);
            return true;
        }
        if (opcode == 10 && src.ssa &&
            dst_tid < cur_mod_->types.size() && cur_mod_->types[dst_tid].kind == TypeKind::Pointer) { // IntToPtr
            out.is_ptr = true;
            out.ptr = PointerRef{};
            out.ptr.kind = PtrKind::GlobalAddr;
            out.ptr.global_va = (src.ssa->bit_size == 64) ? src.ssa : nir_u2u64(&b_, src.ssa);
            out.ptr.pointee_tid = cur_mod_->types[dst_tid].elem_type;
            out.ptr.byte_offset = nir_imm_int(&b_, 0);
            out.ptr.is_constant_space = (cur_mod_->types[dst_tid].addr_space == 2u);
            return true;
        }
        if (!src.ssa) {
            return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "cast on non-SSA value (opcode=" + std::to_string(opcode) + ")");
        }
        uint32_t dnc = 1, dbs = 32;
        bool dfp = false;
        if (!get_vec_info(dst_tid, dnc, dbs, dfp)) {
            return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "cast to unsupported destination type");
        }
        nir_def *s = src.ssa;
        const uint32_t sbs = s->bit_size;
        const bool src_is_bf16 = bf16_lowering_enabled() && is_bf16_type(src.type_id);
        const bool dst_is_bf16 = bf16_lowering_enabled() && is_bf16_type(dst_tid);
        switch (opcode) {
            case 0: // Trunc
                if (dbs == 1) out.ssa = (sbs == 1) ? s : nir_i2b(&b_, nir_iand_imm(&b_, s, 1));
                else if (sbs == 1) out.ssa = nir_b2iN(&b_, s, dbs);
                else out.ssa = nir_u2uN(&b_, s, dbs);
                return true;
            case 1: // ZExt
                if (sbs == 1) out.ssa = nir_b2iN(&b_, s, dbs);
                else out.ssa = nir_u2uN(&b_, s, dbs);
                return true;
            case 2: // SExt
                if (sbs == 1) out.ssa = nir_bcsel(&b_, s, nir_imm_intN_t(&b_, ~uint64_t(0), dbs), nir_imm_intN_t(&b_, 0, dbs));
                else out.ssa = nir_i2iN(&b_, s, dbs);
                return true;
            case 3: // FPToUI
                out.ssa = nir_f2uN(&b_, src_is_bf16 ? bf16_to_f32(s) : s, dbs);
                return true;
            case 4: // FPToSI
                out.ssa = nir_f2iN(&b_, src_is_bf16 ? bf16_to_f32(s) : s, dbs);
                return true;
            case 5: { // UIToFP
                nir_def *fpv = (sbs == 1) ? nir_b2fN(&b_, s, dst_is_bf16 ? 32u : dbs)
                                          : nir_u2fN(&b_, s, dst_is_bf16 ? 32u : dbs);
                out.ssa = dst_is_bf16 ? f32_to_bf16(fpv) : fpv;
                return true;
            }
            case 6: { // SIToFP
                nir_def *fpv = (sbs == 1) ? nir_fneg(&b_, nir_b2fN(&b_, s, dst_is_bf16 ? 32u : dbs))
                                          : nir_i2fN(&b_, s, dst_is_bf16 ? 32u : dbs);
                out.ssa = dst_is_bf16 ? f32_to_bf16(fpv) : fpv;
                return true;
            }
            case 7: { // FPTrunc
                if (dst_is_bf16) out.ssa = src_is_bf16 ? s : f32_to_bf16(s);
                else if (src_is_bf16) { nir_def *f32 = bf16_to_f32(s); out.ssa = (dbs == 32u) ? f32 : nir_f2fN(&b_, f32, dbs); }
                else out.ssa = nir_f2fN(&b_, s, dbs);
                return true;
            }
            case 8: { // FPExt
                if (src_is_bf16) { nir_def *f32 = bf16_to_f32(s); out.ssa = dst_is_bf16 ? s : ((dbs == 32u) ? f32 : nir_f2fN(&b_, f32, dbs)); }
                else if (dst_is_bf16) out.ssa = f32_to_bf16(s);
                else out.ssa = nir_f2fN(&b_, s, dbs);
                return true;
            }
            case 11: // BitCast
                if (s->num_components == dnc && sbs == dbs) {
                    out.ssa = s;
                    return true;
                }
                if (s->num_components * sbs == dnc * dbs) {
                    out.ssa = nir_bitcast_vector(&b_, s, dbs);
                    return true;
                }
                // Handle promoted half bitcast (e.g. half <-> i16 when allow_fp16=false)
                if (!opts_.allow_fp16 && s->num_components == dnc) {
                    if (sbs == 32 && dbs == 16) { out.ssa = nir_f2f16(&b_, s); return true; }
                    if (sbs == 16 && dbs == 32) { out.ssa = nir_f2f32(&b_, s); return true; }
                }
                return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "mismatched bitcast width");
            default:
                return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "unsupported LLVM cast opcode " + std::to_string(opcode));
        }
    }

    nir_def *lower_air_convert(const std::string &name, nir_def *src) {
        // Pattern: air.convert.<dst_cls>.<dst_ty>.<src_cls>.<src_ty>[.sat][_rte|_rtz|_rtp|_rtn]
        // Example: air.convert.f.f32.u.i32, air.convert.u.i32.f.f32, air.convert.f.v2f32.u.v2i16
        std::vector<std::string> parts;
        size_t pos = 0;
        while (pos < name.size()) {
            size_t dot = name.find('.', pos);
            if (dot == std::string::npos) dot = name.size();
            parts.push_back(name.substr(pos, dot - pos));
            pos = dot + 1;
        }
        if (parts.size() < 6) return nullptr;
        const std::string &dcls = parts[2];
        const std::string &dty = parts[3];
        const std::string &scls = parts[4];
        bool sat = false;
        enum class RoundMode { None, Rte, Rtp, Rtn, Rtz } rmode = RoundMode::None;
        for (size_t i = 6; i < parts.size(); ++i) {
            if (parts[i] == "sat") sat = true;
            else if (parts[i] == "rte" || parts[i] == "_rte") rmode = RoundMode::Rte;
            else if (parts[i] == "rtp" || parts[i] == "_rtp") rmode = RoundMode::Rtp;
            else if (parts[i] == "rtn" || parts[i] == "_rtn") rmode = RoundMode::Rtn;
            else if (parts[i] == "rtz" || parts[i] == "_rtz") rmode = RoundMode::Rtz;
        }
        if (rmode == RoundMode::None) {
            if (contains(name, "_rte")) rmode = RoundMode::Rte;
            else if (contains(name, "_rtp")) rmode = RoundMode::Rtp;
            else if (contains(name, "_rtn")) rmode = RoundMode::Rtn;
            else if (contains(name, "_rtz")) rmode = RoundMode::Rtz;
        }
        auto apply_fp_round = [&](nir_def *v) -> nir_def * {
            if (rmode == RoundMode::Rte) return nir_fround_even(&b_, v);
            if (rmode == RoundMode::Rtp) return nir_fceil(&b_, v);
            if (rmode == RoundMode::Rtn) return nir_ffloor(&b_, v);
            return v;
        };
        auto parse_bits = [&](const std::string &ty) -> uint32_t {
            size_t p = ty.find_first_of("fi", 0);
            if (ty[0] == 'v') p = ty.find_first_of("fi", 2);
            if (p == std::string::npos) return 32;
            uint32_t bw = static_cast<uint32_t>(std::strtoul(ty.c_str() + p + 1, nullptr, 10));
            if (ty[p] == 'f' && bw == 16 && !opts_.allow_fp16) return 32;
            return bw;
        };
        const uint32_t dbs = parse_bits(dty);
        nir_def *x = src;

        if (dcls == "f") {
            if (scls == "f") {
                return (x->bit_size == dbs) ? x : nir_f2fN(&b_, x, dbs);
            }
            if (scls == "u") {
                return (x->bit_size == 1) ? nir_b2fN(&b_, x, dbs) : nir_u2fN(&b_, x, dbs);
            }
            if (scls == "s") {
                return (x->bit_size == 1) ? nir_fneg(&b_, nir_b2fN(&b_, x, dbs)) : nir_i2fN(&b_, x, dbs);
            }
        } else if (dcls == "u") {
            if (dbs == 1) {
                if (x->bit_size == 1) return x;
                return (scls == "f") ? nir_fneu(&b_, x, nir_imm_floatN_t(&b_, 0.0, x->bit_size))
                                     : nir_ine_imm(&b_, x, 0);
            }
            if (scls == "f") {
                x = apply_fp_round(x);
                if (sat) {
                    // Use exact max representable IEEE-754 float strictly within destination integer range
                    // so f32(UINT32_MAX) never rounds up to 2^32 (4294967296.0f) and overflows f2u32!
                    double maxv = 0.0;
                    if (x->bit_size == 16 && dbs >= 16) {
                        maxv = 65504.0;
                    } else if (dbs >= 64) {
                        maxv = (x->bit_size == 32) ? 18446742974197923840.0 : 18446744073709549568.0;
                    } else if (dbs == 32 && x->bit_size == 32) {
                        maxv = 4294967040.0; // 0x1.fffffep+31
                    } else {
                        maxv = static_cast<double>((1ull << dbs) - 1ull);
                    }
                    x = nir_fclamp(&b_, x, nir_imm_floatN_t(&b_, 0.0, x->bit_size),
                                   nir_imm_floatN_t(&b_, maxv, x->bit_size));
                }
                return nir_f2uN(&b_, x, dbs);
            }
            if (x->bit_size == 1) {
                return nir_b2iN(&b_, x, dbs);
            }
            if (scls == "s") {
                if (sat) {
                    x = nir_imax(&b_, x, nir_imm_intN_t(&b_, 0, x->bit_size));
                    if (dbs < x->bit_size) {
                        x = nir_imin(&b_, x, nir_imm_intN_t(&b_, (1ull << dbs) - 1ull, x->bit_size));
                    }
                    return nir_u2uN(&b_, x, dbs);
                }
                // Non-saturating signed-to-unsigned conversion sign-extends narrow signed inputs (s8(-1) -> u32(0xFFFFFFFF)).
                return nir_i2iN(&b_, x, dbs);
            }
            if (scls == "u") {
                if (sat && dbs < x->bit_size) {
                    x = nir_umin(&b_, x, nir_imm_intN_t(&b_, (1ull << dbs) - 1ull, x->bit_size));
                }
                return nir_u2uN(&b_, x, dbs);
            }
        } else if (dcls == "s") {
            if (dbs == 1) {
                if (x->bit_size == 1) return x;
                return (scls == "f") ? nir_fneu(&b_, x, nir_imm_floatN_t(&b_, 0.0, x->bit_size))
                                     : nir_ine_imm(&b_, x, 0);
            }
            if (scls == "f") {
                x = apply_fp_round(x);
                if (sat) {
                    double minv = -static_cast<double>(1ull << (dbs - 1));
                    double maxv = 0.0;
                    if (x->bit_size == 16 && dbs >= 17) {
                        minv = -65504.0;
                        maxv = 65504.0;
                    } else if (dbs == 16 && x->bit_size == 16) {
                        minv = -32768.0;
                        maxv = 32752.0; // max f16 < 32768
                    } else if (dbs >= 64) {
                        minv = -9223372036854775808.0;
                        maxv = (x->bit_size == 32) ? 9223371487098961920.0 : 9223372036854774784.0;
                    } else if (dbs == 32 && x->bit_size == 32) {
                        maxv = 2147483520.0; // 0x1.fffffep+30
                    } else {
                        maxv = static_cast<double>((1ull << (dbs - 1)) - 1ull);
                    }
                    x = nir_fclamp(&b_, x, nir_imm_floatN_t(&b_, minv, x->bit_size),
                                   nir_imm_floatN_t(&b_, maxv, x->bit_size));
                }
                return nir_f2iN(&b_, x, dbs);
            }
            if (x->bit_size == 1) {
                if (scls == "s") {
                    return nir_bcsel(&b_, x, nir_imm_intN_t(&b_, ~uint64_t(0), dbs),
                                     nir_imm_intN_t(&b_, 0, dbs));
                }
                return nir_b2iN(&b_, x, dbs);
            }
            if (scls == "u") {
                if (sat && dbs <= x->bit_size) {
                    x = nir_umin(&b_, x, nir_imm_intN_t(&b_, (1ull << (dbs - 1)) - 1ull, x->bit_size));
                }
                return nir_u2uN(&b_, x, dbs);
            }
            if (scls == "s") {
                if (sat && dbs < x->bit_size) {
                    const int64_t mn = -(int64_t(1) << (dbs - 1));
                    const int64_t mx = (int64_t(1) << (dbs - 1)) - 1;
                    x = nir_imax(&b_, x, nir_imm_intN_t(&b_, static_cast<uint64_t>(mn), x->bit_size));
                    x = nir_imin(&b_, x, nir_imm_intN_t(&b_, static_cast<uint64_t>(mx), x->bit_size));
                }
                return nir_i2iN(&b_, x, dbs);
            }
        }
        return nullptr;
    }

    nir_atomic_op map_atomic_op(const std::string &op_str, bool is_signed, bool is_fp) {
        if (op_str == "add") return is_fp ? nir_atomic_op_fadd : nir_atomic_op_iadd;
        if (op_str == "xchg" || op_str == "exchange") return nir_atomic_op_xchg;
        if (op_str == "and") return nir_atomic_op_iand;
        if (op_str == "or")  return nir_atomic_op_ior;
        if (op_str == "xor") return nir_atomic_op_ixor;
        if (op_str == "min") return is_fp ? nir_atomic_op_fmin : (is_signed ? nir_atomic_op_imin : nir_atomic_op_umin);
        if (op_str == "max") return is_fp ? nir_atomic_op_fmax : (is_signed ? nir_atomic_op_imax : nir_atomic_op_umax);
        return nir_atomic_op_iadd;
    }

    // A select between a pointer and null can fold into a single leaf with
    // null_tex_cond. Guard the side effect itself, not just the returned value.
    template <typename Emit>
    bool lower_nullable_atomic(const PointerRef &ptr, nir_def *value, nir_def *&out_def, Emit emit) {
        PointerRef live = ptr;
        live.null_tex_cond = nullptr;
        nir_def *old = nullptr;
        ++dynamic_cf_depth_;
        nir_if *nif = nir_push_if(&b_, nir_inot(&b_, ptr.null_tex_cond));
        const bool ok = emit(live, old);
        nir_push_else(&b_, nif);
        nir_def *zero = nir_imm_zero(&b_, value->num_components, value->bit_size);
        nir_pop_if(&b_, nif);
        --dynamic_cf_depth_;
        if (!ok || !old) return false;
        out_def = nir_if_phi(&b_, old, zero);
        return true;
    }

    // Private allocas are invocation-local. Resolve the scalar type even
    // when an AIR bitcast has left a different pointee type on the pointer.
    bool private_atomic_type(uint32_t &tid, uint32_t bits, bool fp) {
        auto matches = [&](uint32_t t) {
            if (t >= cur_mod_->types.size()) return false;
            const auto kind = cur_mod_->types[t].kind;
            if (kind != TypeKind::Integer && kind != TypeKind::Half &&
                kind != TypeKind::Float && kind != TypeKind::Double) return false;
            uint32_t nc = 0, bs = 0;
            bool is_fp = false;
            return get_vec_info(t, nc, bs, is_fp) && nc == 1 && bs == bits && is_fp == fp;
        };
        if (matches(tid)) return true;
        for (uint32_t t = 0; t < cur_mod_->types.size(); ++t) {
            if (matches(t)) {
                tid = t;
                return true;
            }
        }
        return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "missing scalar type for private atomic");
    }

    bool lower_atomic_rmw(const PointerRef &ptr,
                          nir_atomic_op aop,
                          nir_def *val,
                          bool force_local,
                          nir_def *&out_def) {
        nir_def *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
        if (ptr.kind == PtrKind::PredicatedOff ||
            (ptr.kind == PtrKind::Invalid && ptr.is_null_or_dead_const)) {
            out_def = nir_imm_zero(&b_, val ? val->num_components : 1u, val ? val->bit_size : 32u);
            return true;
        }
        if (ptr.null_tex_cond) {
            return lower_nullable_atomic(ptr, val, out_def, [&](const PointerRef &live, nir_def *&old) {
                return lower_atomic_rmw(live, aop, val, force_local, old);
            });
        }
        if (ptr.kind == PtrKind::Selected && ptr.sel_cond && ptr.sel_true && ptr.sel_false) {
            bool bv = false;
            if (eval_const_bool(ptr.sel_cond, bv)) {
                PointerRef chosen = bv ? *ptr.sel_true : *ptr.sel_false;
                chosen.byte_offset = off;
                return lower_atomic_rmw(chosen, aop, val, force_local, out_def);
            }
            const struct glsl_type *vt = (val->bit_size == 64) ? glsl_uint64_t_type()
                                       : ((val->bit_size == 16) ? glsl_uint16_t_type() : glsl_uint_type());
            nir_variable *tmp = create_temp_var(vt, "sel_atom");
            PointerRef tp = *ptr.sel_true;
            PointerRef fp_p = *ptr.sel_false;
            tp.byte_offset = off;
            fp_p.byte_offset = off;
            ++dynamic_cf_depth_;
            nir_if *nif = nir_push_if(&b_, ptr.sel_cond);
            nir_def *tv = nullptr;
            bool ok = lower_atomic_rmw(tp, aop, val, force_local, tv);
            if (ok && tv) nir_store_var(&b_, tmp, tv, 1);
            nir_push_else(&b_, nif);
            nir_def *fv = nullptr;
            if (ok) ok = lower_atomic_rmw(fp_p, aop, val, force_local, fv);
            if (ok && fv) nir_store_var(&b_, tmp, fv, 1);
            nir_pop_if(&b_, nif);
            --dynamic_cf_depth_;
            if (!ok) return false;
            out_def = nir_load_var(&b_, tmp);
            return true;
        }
        if (ptr.kind == PtrKind::LocalAlloca && !force_local) {
            const uint32_t bs = val ? val->bit_size : 32u;
            const bool is_fp_op = (aop == nir_atomic_op_fadd || aop == nir_atomic_op_fmin || aop == nir_atomic_op_fmax);
            uint32_t val_tid = ptr.pointee_tid;
            if (!private_atomic_type(val_tid, bs, is_fp_op)) return false;
            const uint32_t align = std::max(1u, bs / 8u);
            AirVal old_v;
            if (!lower_load(ptr, val_tid, align, old_v) || !old_v.ssa) return false;
            nir_def *old = old_v.ssa;
            nir_def *nv = val;
            switch (aop) {
                case nir_atomic_op_iadd: nv = nir_iadd(&b_, old, val); break;
                case nir_atomic_op_imin: nv = nir_imin(&b_, old, val); break;
                case nir_atomic_op_umin: nv = nir_umin(&b_, old, val); break;
                case nir_atomic_op_imax: nv = nir_imax(&b_, old, val); break;
                case nir_atomic_op_umax: nv = nir_umax(&b_, old, val); break;
                case nir_atomic_op_iand: nv = nir_iand(&b_, old, val); break;
                case nir_atomic_op_ior:  nv = nir_ior(&b_, old, val); break;
                case nir_atomic_op_ixor: nv = nir_ixor(&b_, old, val); break;
                case nir_atomic_op_xchg: nv = val; break;
                case nir_atomic_op_fadd: nv = nir_fadd(&b_, old, val); break;
                case nir_atomic_op_fmin: nv = nir_fmin(&b_, old, val); break;
                case nir_atomic_op_fmax: nv = nir_fmax(&b_, old, val); break;
                default: return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "unsupported LocalAlloca atomic RMW op");
            }
            AirVal store_v;
            store_v.type_id = val_tid;
            store_v.ssa = nv;
            if (!lower_store(ptr, store_v, align)) return false;
            out_def = old;
            return true;
        }
        if (force_local || ptr.kind == PtrKind::ThreadgroupBuffer) {
            // B1-P0.2: Mesa ir3 emit_intrinsic_atomic_shared() ignores nir_intrinsic_base(intr)
            // and only reads src[0] -> fold shared_base + off into src[0] and set idx.base = 0!
            nir_def *sh_off = threadgroup_offset(ptr, off);
            struct _nir_shared_atomic_indices idx{};
            idx.base = 0;
            idx.atomic_op = aop;
            out_def = _nir_build_shared_atomic(&b_, val->bit_size, sh_off, val, idx);
            return true;
        }
        if (ptr.kind == PtrKind::GlobalAddr) {
            if (!ptr.from_direct_buf_arg) {
                meta_.cs_reads_untracked_ptr = true;
                meta_.cs_writes_untracked_ptr = true;
            }
            nir_def *addr = effective_global_va(ptr);
            struct _nir_global_atomic_indices gidx{};
            gidx.atomic_op = aop;
            out_def = _nir_build_global_atomic(&b_, val->bit_size, addr, val, gidx);
            return true;
        }
        if (ptr.kind != PtrKind::DeviceBuffer) {
            return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE,
                        "atomic RMW on non-device/non-threadgroup pointer (ptr_kind=" +
                            std::string(ptr_kind_name(ptr.kind)) +
                            ", is_null=" + std::to_string(ptr.is_null_or_dead_const ? 1 : 0) + ")");
        }
        for (auto &b : meta_.bindings) {
            if (b.kind == NM_AIR_BIND_BUFFER_DEVICE && b.desc_slot == ptr.desc_slot) {
                b.access |= NM_AIR_ACCESS_WRITE;
            }
        }
        nir_def *buf = opts_.bindless ? make_bindless_handle(stage_desc_set(), ptr.desc_slot)
                                      : nir_imm_int(&b_, static_cast<int>(ptr.metal_index));
        struct _nir_ssbo_atomic_indices idx{};
        idx.atomic_op = aop;
        out_def = _nir_build_ssbo_atomic(&b_, val->bit_size, buf, off, val, idx);
        return true;
    }

    bool lower_atomic_cmpxchg(const PointerRef &ptr,
                              nir_def *cmp,
                              nir_def *nw,
                              bool force_local,
                              nir_def *&out_def) {
        nir_def *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
        if (ptr.kind == PtrKind::PredicatedOff ||
            (ptr.kind == PtrKind::Invalid && ptr.is_null_or_dead_const)) {
            out_def = nir_imm_zero(&b_, cmp ? cmp->num_components : 1u, cmp ? cmp->bit_size : 32u);
            return true;
        }
        if (ptr.null_tex_cond) {
            return lower_nullable_atomic(ptr, cmp, out_def, [&](const PointerRef &live, nir_def *&old) {
                return lower_atomic_cmpxchg(live, cmp, nw, force_local, old);
            });
        }
        if (ptr.kind == PtrKind::Selected && ptr.sel_cond && ptr.sel_true && ptr.sel_false) {
            bool bv = false;
            if (eval_const_bool(ptr.sel_cond, bv)) {
                PointerRef chosen = bv ? *ptr.sel_true : *ptr.sel_false;
                chosen.byte_offset = off;
                return lower_atomic_cmpxchg(chosen, cmp, nw, force_local, out_def);
            }
            const struct glsl_type *vt = (cmp->bit_size == 64) ? glsl_uint64_t_type()
                                       : ((cmp->bit_size == 16) ? glsl_uint16_t_type() : glsl_uint_type());
            nir_variable *tmp = create_temp_var(vt, "sel_cas");
            PointerRef tp = *ptr.sel_true;
            PointerRef fp_p = *ptr.sel_false;
            tp.byte_offset = off;
            fp_p.byte_offset = off;
            ++dynamic_cf_depth_;
            nir_if *nif = nir_push_if(&b_, ptr.sel_cond);
            nir_def *tv = nullptr;
            bool ok = lower_atomic_cmpxchg(tp, cmp, nw, force_local, tv);
            if (ok && tv) nir_store_var(&b_, tmp, tv, 1);
            nir_push_else(&b_, nif);
            nir_def *fv = nullptr;
            if (ok) ok = lower_atomic_cmpxchg(fp_p, cmp, nw, force_local, fv);
            if (ok && fv) nir_store_var(&b_, tmp, fv, 1);
            nir_pop_if(&b_, nif);
            --dynamic_cf_depth_;
            if (!ok) return false;
            out_def = nir_load_var(&b_, tmp);
            return true;
        }
        if (ptr.kind == PtrKind::LocalAlloca && !force_local) {
            const uint32_t bs = cmp ? cmp->bit_size : 32u;
            uint32_t val_tid = ptr.pointee_tid;
            if (!private_atomic_type(val_tid, bs, false)) return false;
            const uint32_t align = std::max(1u, bs / 8u);
            AirVal old_v;
            if (!lower_load(ptr, val_tid, align, old_v) || !old_v.ssa) return false;
            nir_def *old = old_v.ssa;
            nir_def *res_val = nir_bcsel(&b_, nir_ieq(&b_, old, cmp), nw, old);
            AirVal store_v;
            store_v.type_id = val_tid;
            store_v.ssa = res_val;
            if (!lower_store(ptr, store_v, align)) return false;
            out_def = old;
            return true;
        }
        if (force_local || ptr.kind == PtrKind::ThreadgroupBuffer) {
            // B1-P0.2: fold shared_base + off into src[0] and set idx.base = 0!
            nir_def *sh_off = threadgroup_offset(ptr, off);
            struct _nir_shared_atomic_swap_indices idx{};
            idx.base = 0;
            idx.atomic_op = nir_atomic_op_cmpxchg;
            out_def = _nir_build_shared_atomic_swap(&b_, cmp->bit_size, sh_off, cmp, nw, idx);
            return true;
        }
        if (ptr.kind == PtrKind::GlobalAddr) {
            if (!ptr.from_direct_buf_arg) {
                meta_.cs_reads_untracked_ptr = true;
                meta_.cs_writes_untracked_ptr = true;
            }
            nir_def *addr = effective_global_va(ptr);
            struct _nir_global_atomic_swap_indices gidx{};
            gidx.atomic_op = nir_atomic_op_cmpxchg;
            out_def = _nir_build_global_atomic_swap(&b_, cmp->bit_size, addr, cmp, nw, gidx);
            return true;
        }
        if (ptr.kind != PtrKind::DeviceBuffer) {
            return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE,
                        "atomic cmpxchg on non-device/non-threadgroup pointer (ptr_kind=" +
                            std::string(ptr_kind_name(ptr.kind)) +
                            ", is_null=" + std::to_string(ptr.is_null_or_dead_const ? 1 : 0) + ")");
        }
        for (auto &b : meta_.bindings) {
            if (b.kind == NM_AIR_BIND_BUFFER_DEVICE && b.desc_slot == ptr.desc_slot) {
                b.access |= NM_AIR_ACCESS_WRITE;
            }
        }
        nir_def *buf = opts_.bindless ? make_bindless_handle(stage_desc_set(), ptr.desc_slot)
                                      : nir_imm_int(&b_, static_cast<int>(ptr.metal_index));
        struct _nir_ssbo_atomic_swap_indices idx{};
        idx.atomic_op = nir_atomic_op_cmpxchg;
        out_def = _nir_build_ssbo_atomic_swap(&b_, cmp->bit_size, buf, off, cmp, nw, idx);
        return true;
    }

    bool lower_texture_call(const std::string &name,
                            const AirInst &inst,
                            const std::vector<AirVal> &args,
                            AirVal &out) {
        if (args.empty() || !args[0].is_ptr) {
            return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " missing texture handle operand");
        }

        // Recursively handle dynamic PtrKind::Selected texture/sampler pointers (from Select or
        // multi-base pointer PHI) instead of silently collapsing to sel_true!
        if (args[0].ptr.kind == PtrKind::PredicatedOff) {
            out = make_zero_val(inst.type_id);
            return true;
        }
        auto is_valid_tex_or_smp = [](const PointerRef &p) -> bool {
            if (p.kind == PtrKind::Invalid || p.kind == PtrKind::PredicatedOff) return false;
            if (p.kind == PtrKind::Texture && p.is_null_tex) return false;
            return true;
        };
        auto dispatch_selected_arg = [&](size_t arg_idx, bool &handled) -> bool {
            handled = false;
            if (arg_idx >= args.size() || !args[arg_idx].is_ptr) return true;
            const PointerRef &sp = args[arg_idx].ptr;
            if (sp.kind != PtrKind::Selected || !sp.sel_true || !sp.sel_false) return true;
            handled = true;
            bool bv = false;
            if (sp.sel_cond && eval_const_bool(sp.sel_cond, bv)) {
                std::vector<AirVal> next_args = args;
                next_args[arg_idx].ptr = bv ? *sp.sel_true : *sp.sel_false;
                return lower_texture_call(name, inst, next_args, out);
            }
            const bool t_valid = is_valid_tex_or_smp(*sp.sel_true);
            const bool f_valid = is_valid_tex_or_smp(*sp.sel_false);
            const bool t_null_or_off = (sp.sel_true->kind == PtrKind::PredicatedOff) ||
                                       (sp.sel_true->kind == PtrKind::Texture && sp.sel_true->is_null_tex);
            const bool f_null_or_off = (sp.sel_false->kind == PtrKind::PredicatedOff) ||
                                       (sp.sel_false->kind == PtrKind::Texture && sp.sel_false->is_null_tex);
            if (t_valid && !f_valid && !(arg_idx == 0 && sp.sel_cond && f_null_or_off)) {
                std::vector<AirVal> next_args = args;
                next_args[arg_idx].ptr = *sp.sel_true;
                return lower_texture_call(name, inst, next_args, out);
            }
            if (!t_valid && f_valid && !(arg_idx == 0 && sp.sel_cond && t_null_or_off)) {
                std::vector<AirVal> next_args = args;
                next_args[arg_idx].ptr = *sp.sel_false;
                return lower_texture_call(name, inst, next_args, out);
            }
            if (!sp.sel_cond) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                            name + " selected texture/sampler missing dynamic condition");
            }
            const bool is_void_op = starts_with(name, "air.write_texture_") ||
                                    starts_with(name, "air.block_read_texture_");
            const bool is_sparse = (!is_void_op && inst.type_id < cur_mod_->types.size() &&
                                    cur_mod_->types[inst.type_id].kind == TypeKind::Struct &&
                                    cur_mod_->types[inst.type_id].fields.size() >= 2);
            nir_variable *res_var0 = nullptr;
            nir_variable *res_var1 = nullptr;
            if (!is_void_op) {
                if (is_sparse) {
                    res_var0 = create_temp_var(glsl_type_for(cur_mod_->types[inst.type_id].fields[0]), "sel_tex0");
                    res_var1 = create_temp_var(glsl_type_for(cur_mod_->types[inst.type_id].fields[1]), "sel_tex1");
                } else {
                    res_var0 = create_temp_var(glsl_type_for(inst.type_id), "sel_tex");
                }
            }
            std::vector<AirVal> args_t = args;
            std::vector<AirVal> args_f = args;
            args_t[arg_idx].ptr = *sp.sel_true;
            args_f[arg_idx].ptr = *sp.sel_false;

            ++dynamic_cf_depth_;
            nir_if *nif = nir_push_if(&b_, sp.sel_cond);
            AirVal tv;
            bool ok = lower_texture_call(name, inst, args_t, tv);
            if (ok && !is_void_op) {
                if (is_sparse && tv.is_agg && tv.agg.size() >= 2) {
                    if (tv.agg[0].ssa) nir_store_var(&b_, res_var0, tv.agg[0].ssa, (1u << tv.agg[0].ssa->num_components) - 1u);
                    if (tv.agg[1].ssa) nir_store_var(&b_, res_var1, tv.agg[1].ssa, (1u << tv.agg[1].ssa->num_components) - 1u);
                } else if (res_var0 && tv.ssa) {
                    nir_store_var(&b_, res_var0, tv.ssa, (1u << tv.ssa->num_components) - 1u);
                }
            }
            nir_push_else(&b_, nif);
            AirVal fv;
            if (ok) ok = lower_texture_call(name, inst, args_f, fv);
            if (ok && !is_void_op) {
                if (is_sparse && fv.is_agg && fv.agg.size() >= 2) {
                    if (fv.agg[0].ssa) nir_store_var(&b_, res_var0, fv.agg[0].ssa, (1u << fv.agg[0].ssa->num_components) - 1u);
                    if (fv.agg[1].ssa) nir_store_var(&b_, res_var1, fv.agg[1].ssa, (1u << fv.agg[1].ssa->num_components) - 1u);
                } else if (res_var0 && fv.ssa) {
                    nir_store_var(&b_, res_var0, fv.ssa, (1u << fv.ssa->num_components) - 1u);
                }
            }
            nir_pop_if(&b_, nif);
            --dynamic_cf_depth_;
            if (!ok) return false;
            out.type_id = inst.type_id;
            if (!is_void_op) {
                if (is_sparse) {
                    out.is_agg = true;
                    AirVal cval; cval.type_id = cur_mod_->types[inst.type_id].fields[0]; cval.ssa = nir_load_var(&b_, res_var0);
                    AirVal rval; rval.type_id = cur_mod_->types[inst.type_id].fields[1]; rval.ssa = nir_load_var(&b_, res_var1);
                    out.agg = {cval, rval};
                } else {
                    out.ssa = nir_load_var(&b_, res_var0);
                }
            }
            return true;
        };

        // B1-P0.4: If texture pointer carries a dynamic null condition (e.g. 3-way PHI (T0, T1, null)),
        // guard the entire texture operation BEFORE dispatching into Selected leaves so null never samples T0!
        if (args[0].ptr.null_tex_cond) {
            nir_def *ncond = args[0].ptr.null_tex_cond;
            bool const_null = false;
            const bool is_void_op = starts_with(name, "air.write_texture_") ||
                                    starts_with(name, "air.block_read_texture_");
            const bool is_sparse = (!is_void_op && inst.type_id < cur_mod_->types.size() &&
                                    cur_mod_->types[inst.type_id].kind == TypeKind::Struct &&
                                    cur_mod_->types[inst.type_id].fields.size() >= 2);
            if (eval_const_bool(ncond, const_null)) {
                if (const_null) {
                    out = make_zero_val(inst.type_id);
                    return true;
                }
                std::vector<AirVal> next_args = args;
                next_args[0].ptr.null_tex_cond = nullptr;
                next_args[0].ptr.is_null_tex = false;
                return lower_texture_call(name, inst, next_args, out);
            }
            nir_variable *res_var0 = nullptr;
            nir_variable *res_var1 = nullptr;
            if (!is_void_op) {
                if (is_sparse) {
                    const uint32_t f0 = cur_mod_->types[inst.type_id].fields[0];
                    const uint32_t f1 = cur_mod_->types[inst.type_id].fields[1];
                    res_var0 = create_temp_var(glsl_type_for(f0), "ntex0");
                    res_var1 = create_temp_var(glsl_type_for(f1), "ntex1");
                    AirVal z0 = make_zero_val(f0);
                    AirVal z1 = make_zero_val(f1);
                    if (z0.ssa) nir_store_var(&b_, res_var0, z0.ssa, (1u << z0.ssa->num_components) - 1u);
                    if (z1.ssa) nir_store_var(&b_, res_var1, z1.ssa, (1u << z1.ssa->num_components) - 1u);
                } else {
                    res_var0 = create_temp_var(glsl_type_for(inst.type_id), "ntex");
                    AirVal z0 = make_zero_val(inst.type_id);
                    if (z0.ssa) nir_store_var(&b_, res_var0, z0.ssa, (1u << z0.ssa->num_components) - 1u);
                }
            }
            std::vector<AirVal> next_args = args;
            next_args[0].ptr.null_tex_cond = nullptr;
            next_args[0].ptr.is_null_tex = false;
            ++dynamic_cf_depth_;
            nir_if *nif = nir_push_if(&b_, nir_inot(&b_, ncond));
            AirVal nv;
            const bool ok = lower_texture_call(name, inst, next_args, nv);
            if (ok && !is_void_op) {
                if (is_sparse && nv.is_agg && nv.agg.size() >= 2) {
                    if (nv.agg[0].ssa) nir_store_var(&b_, res_var0, nv.agg[0].ssa, (1u << nv.agg[0].ssa->num_components) - 1u);
                    if (nv.agg[1].ssa) nir_store_var(&b_, res_var1, nv.agg[1].ssa, (1u << nv.agg[1].ssa->num_components) - 1u);
                } else if (res_var0 && nv.ssa) {
                    nir_store_var(&b_, res_var0, nv.ssa, (1u << nv.ssa->num_components) - 1u);
                }
            }
            nir_pop_if(&b_, nif);
            --dynamic_cf_depth_;
            if (!ok) return false;
            out.type_id = inst.type_id;
            if (!is_void_op) {
                if (is_sparse) {
                    out.is_agg = true;
                    AirVal cval; cval.type_id = cur_mod_->types[inst.type_id].fields[0]; cval.ssa = nir_load_var(&b_, res_var0);
                    AirVal rval; rval.type_id = cur_mod_->types[inst.type_id].fields[1]; rval.ssa = nir_load_var(&b_, res_var1);
                    out.agg = {cval, rval};
                } else {
                    out.ssa = nir_load_var(&b_, res_var0);
                }
            }
            return true;
        }

        bool handled_sel = false;
        if (!dispatch_selected_arg(0u, handled_sel)) return false;
        if (handled_sel) return true;
        const bool uses_sampler_arg = starts_with(name, "air.sample_texture_") ||
                                      starts_with(name, "air.sample_depth_") ||
                                      starts_with(name, "air.sample_compare_") ||
                                      starts_with(name, "air.gather_") ||
                                      starts_with(name, "air.calculate_clamped_lod_") ||
                                      starts_with(name, "air.calculate_unclamped_lod_");
        if (uses_sampler_arg) {
            if (!dispatch_selected_arg(1u, handled_sel)) return false;
            if (handled_sel) return true;
        }

        const PointerRef &tex_ptr = args[0].ptr;
        uint32_t eff_tex_dim = tex_ptr.tex_dim;
        bool is_array = tex_ptr.tex_array;
        if (tex_ptr.kind == PtrKind::GlobalAddr || tex_ptr.is_promoted_tp_argbuf) {
            parse_tex_dim_from_intrinsic(name, eff_tex_dim, is_array);
        }
        const enum glsl_sampler_dim dim = tex_dim_to_glsl(eff_tex_dim);
        const bool is_depth = tex_ptr.tex_depth || contains(name, "depth_");
        const uint32_t ccomps = tex_coord_comps(eff_tex_dim, is_array);

        // Determine destination type from inst.type_id (note sample/read return { <4 x T>, i8 } or <4 x T>)
        uint32_t color_tid = inst.type_id;
        bool returns_sparse_struct = false;
        if (inst.type_id < cur_mod_->types.size() && cur_mod_->types[inst.type_id].kind == TypeKind::Struct &&
            !cur_mod_->types[inst.type_id].fields.empty()) {
            returns_sparse_struct = true;
            color_tid = cur_mod_->types[inst.type_id].fields[0];
        }
        uint32_t dnc = 4, dbs = 32;
        bool dfp = true;
        get_vec_info(color_tid, dnc, dbs, dfp);
        const nir_alu_type dest_alu = dfp ? static_cast<nir_alu_type>(nir_type_float | dbs)
                                          : (contains(name, ".s.") ? static_cast<nir_alu_type>(nir_type_int | dbs)
                                                                   : static_cast<nir_alu_type>(nir_type_uint | dbs));

        // 1. Write texture -> image_store / bindless_image_store
        if (starts_with(name, "air.write_texture_")) {
            auto coerce_write_ssa = [&](const AirVal &av) -> nir_def * {
                if (av.ssa) return av.ssa;
                if (av.is_agg && !av.agg.empty()) {
                    nir_def *lanes[4] = {};
                    uint32_t cnt = 0;
                    for (const auto &el : av.agg) {
                        if (!el.ssa) continue;
                        for (uint32_t c = 0; c < el.ssa->num_components && cnt < 4u; ++c) {
                            lanes[cnt++] = (el.ssa->num_components == 1u) ? el.ssa : nir_channel(&b_, el.ssa, c);
                        }
                    }
                    if (cnt == 1u) return lanes[0];
                    if (cnt > 1u) return nir_vec(&b_, lanes, cnt);
                }
                return nullptr;
            };
            nir_def *arg1_ssa = args.size() >= 2 ? coerce_write_ssa(args[1]) : nullptr;
            nir_def *arg2_ssa = args.size() >= 3 ? coerce_write_ssa(args[2]) : nullptr;
            if (args.size() < 3 || !arg1_ssa || !arg2_ssa) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " malformed write args");
            }
            // Metal write_texture args:
            //   non-MS    : (tex, coord[, array_idx], color[, lod])
            //   cube      : (tex, coord_2d, face, color[, lod])
            //   cube_array: (tex, coord_2d, face, array_idx, color[, lod])
            //   2d_ms     : (tex, coord[, array_idx], color, sample_idx)
            const bool is_ms_write = (dim == GLSL_SAMPLER_DIM_MS) || contains(name, "2d_ms");
            const bool is_cube_write = (dim == GLSL_SAMPLER_DIM_CUBE);
            nir_def *coord = arg1_ssa;
            nir_def *color = nullptr;
            nir_def *lod = nir_imm_int(&b_, 0);
            nir_def *sample_idx = nir_imm_int(&b_, 0);
            size_t color_arg_idx = 2u;
            if (is_cube_write && is_array && args.size() >= 5 &&
                arg2_ssa && args[3].ssa && args[4].ssa && arg2_ssa->num_components == 1) {
                nir_def *cx = as_u32(nir_channel(&b_, coord, 0));
                nir_def *cy = as_u32(coord->num_components > 1 ? nir_channel(&b_, coord, 1) : nir_imm_int(&b_, 0));
                nir_def *face = as_u32(arg2_ssa);
                nir_def *slice = as_u32(args[3].ssa);
                nir_def *layer = nir_iadd(&b_, face, nir_imul_imm(&b_, slice, 6));
                nir_def *lanes[4] = {cx, cy, layer, nir_imm_int(&b_, 0)};
                coord = nir_vec(&b_, lanes, 4);
                color_arg_idx = 4u;
                color = args[4].ssa;
                if (args.size() >= 6 && args[5].ssa) lod = as_u32(args[5].ssa);
            } else if (is_cube_write && !is_array && args.size() >= 4 &&
                       arg2_ssa && args[3].ssa && arg2_ssa->num_components == 1) {
                nir_def *cx = as_u32(nir_channel(&b_, coord, 0));
                nir_def *cy = as_u32(coord->num_components > 1 ? nir_channel(&b_, coord, 1) : nir_imm_int(&b_, 0));
                nir_def *face = as_u32(arg2_ssa);
                nir_def *lanes[4] = {cx, cy, face, nir_imm_int(&b_, 0)};
                coord = nir_vec(&b_, lanes, 4);
                color_arg_idx = 3u;
                color = args[3].ssa;
                if (args.size() >= 5 && args[4].ssa) lod = as_u32(args[4].ssa);
            } else if (is_array && args.size() >= 4 && arg2_ssa && args[3].ssa) {
                nir_def *lanes[4];
                for (uint32_t i = 0; i < ccomps - 1; ++i) {
                    lanes[i] = as_u32(nir_channel(&b_, coord, std::min<uint32_t>(i, coord->num_components - 1u)));
                }
                lanes[ccomps - 1] = as_u32(arg2_ssa);
                coord = nir_vec(&b_, lanes, ccomps);
                color_arg_idx = 3u;
                color = args[3].ssa;
                if (args.size() >= 5 && args[4].ssa) {
                    if (is_ms_write) sample_idx = as_u32(args[4].ssa);
                    else lod = as_u32(args[4].ssa);
                }
            } else {
                coord = resize_vec(as_u32(coord), 4);
                color_arg_idx = 2u;
                color = arg2_ssa;
                if (args.size() >= 4 && args[3].ssa) {
                    if (is_ms_write) sample_idx = as_u32(args[3].ssa);
                    else lod = as_u32(args[3].ssa);
                }
            }
            if (coord->num_components < 4) coord = resize_vec(coord, 4);
            if (color->num_components < 4) color = resize_vec(color, 4);
            if (lod->num_components != 1) lod = nir_channel(&b_, lod, 0);
            if (sample_idx->num_components != 1) sample_idx = nir_channel(&b_, sample_idx, 0);

            nir_alu_type store_src_type = nir_alu_type_for(args[color_arg_idx].type_id);
            if (!is_fp_type(args[color_arg_idx].type_id) && contains(name, ".s.")) {
                store_src_type = static_cast<nir_alu_type>(nir_type_int | color->bit_size);
            }
            const enum glsl_sampler_dim store_dim =
                (opts_.single_sample && (is_ms_write || dim == GLSL_SAMPLER_DIM_MS))
                    ? GLSL_SAMPLER_DIM_2D
                    : dim;
            nir_def *eff_sample_idx =
                (opts_.single_sample && (is_ms_write || dim == GLSL_SAMPLER_DIM_MS))
                    ? nir_imm_int(&b_, 0)
                    : sample_idx;
            if (opts_.bindless) {
                nir_def *h = make_tex_mip_write_bindless_handle(tex_ptr, lod);
                if (!h) return false;
                struct _nir_bindless_image_store_indices idx{};
                idx.image_dim = store_dim;
                idx.image_array = is_array;
                idx.format = PIPE_FORMAT_NONE;
                idx.src_type = store_src_type;
                _nir_build_bindless_image_store(&b_, h, coord, eff_sample_idx, color, nir_imm_int(&b_, 0), idx);
            } else {
                struct _nir_image_store_indices idx{};
                idx.image_dim = store_dim;
                idx.image_array = is_array;
                idx.format = PIPE_FORMAT_NONE;
                idx.src_type = store_src_type;
                _nir_build_image_store(&b_, nir_imm_int(&b_, static_cast<int>(tex_ptr.metal_index)),
                                       coord, eff_sample_idx, color, lod, idx);
            }
            return true;
        }

        // 1b. Texture atomics: air.atomic_fetch_<op>_explicit_texture_* / air.atomic_exchange_explicit_texture_*
        if (starts_with(name, "air.atomic_fetch_") || starts_with(name, "air.atomic_exchange_explicit_texture_") ||
            starts_with(name, "air.atomic_compare_exchange_weak_explicit_texture_")) {
            if (args.size() < 3 || !args[1].ssa) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " malformed texture atomic args");
            }
            const bool is_cmpxchg = starts_with(name, "air.atomic_compare_exchange_weak_explicit_texture_");
            const bool is_signed = contains(name, ".s.");
            nir_atomic_op aop = nir_atomic_op_iadd;
            if (starts_with(name, "air.atomic_exchange_")) aop = nir_atomic_op_xchg;
            else if (contains(name, "_add_")) aop = nir_atomic_op_iadd;
            else if (contains(name, "_sub_")) aop = nir_atomic_op_iadd;
            else if (contains(name, "_min_")) aop = is_signed ? nir_atomic_op_imin : nir_atomic_op_umin;
            else if (contains(name, "_max_")) aop = is_signed ? nir_atomic_op_imax : nir_atomic_op_umax;
            else if (contains(name, "_and_")) aop = nir_atomic_op_iand;
            else if (contains(name, "_or_")) aop = nir_atomic_op_ior;
            else if (contains(name, "_xor_")) aop = nir_atomic_op_ixor;

            nir_def *coord = args[1].ssa;
            const uint32_t spatial_c = is_array ? (ccomps - 1u) : ccomps;
            if (ccomps == 0u || ccomps > 4u || spatial_c == 0u || spatial_c > 3u ||
                coord->num_components < spatial_c || coord->num_components > 4u) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " invalid texture atomic coord dims");
            }
            size_t data_idx = 2u;
            if (is_array && args.size() >= 4 && args[2].ssa && args[2].ssa->num_components == 1) {
                nir_def *lanes[4]{};
                for (uint32_t i = 0; i < spatial_c; ++i) {
                    lanes[i] = as_u32(nir_channel(&b_, coord, i));
                }
                lanes[spatial_c] = as_u32(args[2].ssa);
                coord = nir_vec(&b_, lanes, ccomps);
                data_idx = 3u;
            } else {
                coord = as_u32(coord);
            }
            // AIR 2.x texture atomics (e.g. air.atomic_fetch_max_explicit_texture_2d.i16.u.v4i32)
            // pass an optional spatial texel-offset vector (matching coord's spatial component count,
            // often 16-bit) before the <4 x i32>/<4 x i64> data vector.
            if (data_idx + 1u < args.size() && args[data_idx].ssa && args[data_idx + 1u].ssa &&
                args[data_idx].ssa->num_components == spatial_c &&
                args[data_idx + 1u].ssa->num_components == 4 &&
                args[data_idx + 1u].ssa->bit_size >= 32) {
                nir_def *off_i32 = as_i32_sext(args[data_idx].ssa);
                const uint32_t ncomp = std::min<uint32_t>(coord->num_components, 4u);
                nir_def *lanes[4]{};
                for (uint32_t i = 0; i < ncomp; ++i) {
                    nir_def *c_i = nir_channel(&b_, coord, i);
                    if (i < spatial_c) {
                        nir_def *o_i = nir_channel(&b_, off_i32, i);
                        lanes[i] = nir_iadd(&b_, c_i, o_i);
                    } else {
                        lanes[i] = c_i;
                    }
                }
                coord = nir_vec(&b_, lanes, ncomp);
                ++data_idx;
            }
            if (coord->num_components < 4) coord = resize_vec(coord, 4);
            nir_def *sample0 = nir_imm_int(&b_, 0);
            nir_def *h = opts_.bindless ? make_tex_bindless_handle(tex_ptr)
                                        : nir_imm_int(&b_, static_cast<int>(tex_ptr.metal_index));
            auto atomic_pipe_format = [&](uint32_t bits) -> enum pipe_format {
                if (bits == 32u) return is_signed ? PIPE_FORMAT_R32_SINT : PIPE_FORMAT_R32_UINT;
                if (bits == 64u) return is_signed ? PIPE_FORMAT_R64_SINT : PIPE_FORMAT_R64_UINT;
                return PIPE_FORMAT_NONE;
            };
            nir_def *old_scalar = nullptr;
            if (is_cmpxchg) {
                if (data_idx + 1u >= args.size() || !args[data_idx].ssa || !args[data_idx + 1u].ssa) {
                    return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " missing cmpxchg operands");
                }
                nir_def *cmp_s = nir_channel(&b_, args[data_idx].ssa, 0);
                nir_def *val_s = nir_channel(&b_, args[data_idx + 1u].ssa, 0);
                const enum pipe_format afmt = atomic_pipe_format(cmp_s->bit_size);
                if (afmt == PIPE_FORMAT_NONE || cmp_s->bit_size != val_s->bit_size) {
                    return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " unsupported texture atomic bit size");
                }
                if (opts_.bindless) {
                    struct _nir_bindless_image_atomic_swap_indices aidx{};
                    aidx.image_dim = dim;
                    aidx.image_array = is_array;
                    aidx.format = afmt;
                    aidx.atomic_op = nir_atomic_op_cmpxchg;
                    old_scalar = _nir_build_bindless_image_atomic_swap(&b_, cmp_s->bit_size, h, coord, sample0, cmp_s, val_s, aidx);
                } else {
                    struct _nir_image_atomic_swap_indices aidx{};
                    aidx.image_dim = dim;
                    aidx.image_array = is_array;
                    aidx.format = afmt;
                    aidx.atomic_op = nir_atomic_op_cmpxchg;
                    old_scalar = _nir_build_image_atomic_swap(&b_, cmp_s->bit_size, h, coord, sample0, cmp_s, val_s, aidx);
                }
            } else {
                if (data_idx >= args.size() || !args[data_idx].ssa) {
                    return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " missing data operand");
                }
                nir_def *val_s = nir_channel(&b_, args[data_idx].ssa, 0);
                const enum pipe_format afmt = atomic_pipe_format(val_s->bit_size);
                if (afmt == PIPE_FORMAT_NONE) {
                    return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " unsupported texture atomic bit size");
                }
                if (contains(name, "_sub_")) val_s = nir_ineg(&b_, val_s);
                if (opts_.bindless) {
                    struct _nir_bindless_image_atomic_indices aidx{};
                    aidx.image_dim = dim;
                    aidx.image_array = is_array;
                    aidx.format = afmt;
                    aidx.atomic_op = aop;
                    old_scalar = _nir_build_bindless_image_atomic(&b_, val_s->bit_size, h, coord, sample0, val_s, aidx);
                } else {
                    struct _nir_image_atomic_indices aidx{};
                    aidx.image_dim = dim;
                    aidx.image_array = is_array;
                    aidx.format = afmt;
                    aidx.atomic_op = aop;
                    old_scalar = _nir_build_image_atomic(&b_, val_s->bit_size, h, coord, sample0, val_s, aidx);
                }
            }
            out.type_id = inst.type_id;
            if (dnc > 1u) {
                nir_def *z = nir_imm_intN_t(&b_, 0, old_scalar->bit_size);
                nir_def *lanes[4] = {old_scalar, z, z, z};
                out.ssa = nir_vec(&b_, lanes, std::min(dnc, 4u));
            } else {
                out.ssa = old_scalar;
            }
            return true;
        }

        // 2. Texture & depth dimension / query intrinsics
        if (starts_with(name, "air.get_width_texture_") || starts_with(name, "air.get_width_depth_") ||
            starts_with(name, "air.get_height_texture_") || starts_with(name, "air.get_height_depth_") ||
            starts_with(name, "air.get_depth_texture_") ||
            starts_with(name, "air.get_array_size_texture_") || starts_with(name, "air.get_array_size_depth_") ||
            starts_with(name, "air.get_num_mip_levels_texture_") || starts_with(name, "air.get_num_mip_levels_depth_") ||
            starts_with(name, "air.get_num_samples_texture_") || starts_with(name, "air.get_num_samples_depth_")) {
            if (opts_.single_sample && starts_with(name, "air.get_num_samples_")) {
                out.type_id = inst.type_id;
                out.ssa = cast_sysval_to_type(nir_imm_int(&b_, 1), inst.type_id);
                return true;
            }
            nir_texop op = nir_texop_txs;
            if (starts_with(name, "air.get_num_mip_levels_")) {
                op = nir_texop_query_levels;
            } else if (starts_with(name, "air.get_num_samples_")) {
                op = nir_texop_texture_samples;
            }
            const bool has_lod = (op == nir_texop_txs);
            const unsigned nsrcs = (opts_.bindless ? 1u : 0u) + (has_lod ? 1u : 0u);
            nir_tex_instr *tex = nir_tex_instr_create(b_.shader, nsrcs);
            tex->op = op;
            tex->sampler_dim = (opts_.single_sample && dim == GLSL_SAMPLER_DIM_MS)
                                   ? GLSL_SAMPLER_DIM_2D
                                   : dim;
            tex->is_array = is_array;
            tex->dest_type = nir_type_uint32;
            const uint32_t res_comps = nir_tex_instr_dest_size(tex);
            uint32_t comp = 0;
            if (starts_with(name, "air.get_height_")) {
                comp = 1;
            } else if (starts_with(name, "air.get_depth_")) {
                comp = 2;
            } else if (starts_with(name, "air.get_array_size_")) {
                comp = (res_comps > 0) ? (res_comps - 1u) : 0u;
            }
            unsigned si = 0;
            if (opts_.bindless) {
                tex->src[si++] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, make_tex_bindless_handle(tex_ptr));
            } else {
                tex->texture_index = tex_ptr.metal_index;
            }
            if (has_lod) {
                const bool takes_lod_arg = (dim != GLSL_SAMPLER_DIM_MS && dim != GLSL_SAMPLER_DIM_BUF);
                nir_def *lod = (takes_lod_arg && args.size() >= 2 && args[1].ssa)
                                   ? as_u32(args[1].ssa)
                                   : nir_imm_int(&b_, 0);
                tex->src[si++] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
            }
            nir_def_init(&tex->instr, &tex->def, res_comps, 32);
            nir_builder_instr_insert(&b_, &tex->instr);
            nir_def *val = (res_comps > 1) ? nir_channel(&b_, &tex->def, std::min(comp, res_comps - 1)) : &tex->def;
            out.type_id = inst.type_id;
            out.ssa = cast_sysval_to_type(val, inst.type_id);
            return true;
        }

        auto is_const_zero_vec = [](nir_def *d) -> bool {
            if (!d) return true;
            nir_instr *ins = nir_def_instr(d);
            if (!ins || ins->type != nir_instr_type_load_const) return false;
            auto *lc = nir_instr_as_load_const(ins);
            for (unsigned ci = 0; ci < d->num_components; ++ci) {
                if (lc->value[ci].u64 != 0) return false;
            }
            return true;
        };

        // 3. Read texture / depth -> txf / txf_ms
        if (starts_with(name, "air.read_texture_") || starts_with(name, "air.read_depth_")) {
            // Apple AIR 2.x passes:
            //   read_texture_*: (tex, read_sampler_ptr, coord[, array_idx][, offset], lod_or_sample[, clamp_mode])
            //   read_depth_*  : (tex, read_sampler_ptr, i32 mode_flag, coord[, array_idx][, offset], lod_or_sample[, clamp_mode])
            const PointerRef &rtex_ptr = tex_ptr;
            size_t ai = (args.size() >= 2 && args[1].is_ptr) ? 2u : 1u;
            if (starts_with(name, "air.read_depth_") && ai < args.size() && args[ai].ssa &&
                !is_fp_type(args[ai].type_id) && args[ai].ssa->num_components == 1) {
                ++ai; // skip i32 depth read mode flag
            }
            if (ai >= args.size() || !args[ai].ssa) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " missing coord");
            }
            const bool is_ms = (dim == GLSL_SAMPLER_DIM_MS) || contains(name, "2d_ms");
            nir_def *coord = as_u32(args[ai++].ssa);
            const uint32_t spatial_c = is_array ? (ccomps - 1u) : ccomps;
            nir_def *arr_idx = nullptr;
            if (is_array && ai < args.size() && args[ai].ssa && args[ai].ssa->num_components == 1) {
                arr_idx = as_u32(args[ai++].ssa);
            }
            // Wire optional vector texel offset (e.g. <2 x i32> / <2 x i16>) directly onto spatial coord!
            if (!is_ms && ai < args.size() && args[ai].ssa && args[ai].ssa->num_components > 1) {
                nir_def *off_v = as_i32_sext(args[ai++].ssa);
                if (!is_const_zero_vec(off_v)) {
                    coord = nir_iadd(&b_, resize_vec(coord, spatial_c), resize_vec(off_v, spatial_c));
                }
            }
            if (is_array && arr_idx) {
                nir_def *lanes[4];
                for (uint32_t i = 0; i < spatial_c; ++i) {
                    lanes[i] = nir_channel(&b_, coord, std::min<uint32_t>(i, static_cast<uint32_t>(coord->num_components - 1)));
                }
                lanes[spatial_c] = arr_idx;
                coord = nir_vec(&b_, lanes, ccomps);
            }
            nir_def *extra = (ai < args.size() && args[ai].ssa) ? as_u32(args[ai].ssa) : nir_imm_int(&b_, 0);

            std::vector<nir_tex_src> srcs;
            if (opts_.bindless) {
                srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_texture_handle, make_tex_bindless_handle(rtex_ptr)));
            }
            srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_coord, resize_vec(coord, ccomps)));
            const bool lower_ms_to_1x = (is_ms && opts_.single_sample);
            if (lower_ms_to_1x) {
                srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(&b_, 0)));
            } else if (is_ms) {
                srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_ms_index, extra));
            } else if (dim != GLSL_SAMPLER_DIM_BUF) {
                srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_lod, extra));
            }

            nir_tex_instr *tex = nir_tex_instr_create(b_.shader, static_cast<unsigned>(srcs.size()));
            tex->op = (is_ms && !lower_ms_to_1x) ? nir_texop_txf_ms : nir_texop_txf;
            tex->sampler_dim = lower_ms_to_1x ? GLSL_SAMPLER_DIM_2D : dim;
            tex->is_array = is_array;
            tex->is_shadow = false;
            tex->coord_components = static_cast<uint8_t>(ccomps);
            tex->dest_type = dest_alu;
            if (!opts_.bindless) tex->texture_index = rtex_ptr.metal_index;
            for (size_t i = 0; i < srcs.size(); ++i) tex->src[i] = srcs[i];
            const uint32_t tex_comps = nir_tex_instr_dest_size(tex);
            nir_def_init(&tex->instr, &tex->def, tex_comps, dbs);
            nir_builder_instr_insert(&b_, &tex->instr);

            nir_def *color_res = (tex_comps == dnc) ? &tex->def : resize_vec(&tex->def, dnc);
            out.type_id = inst.type_id;
            if (returns_sparse_struct) {
                out.is_agg = true;
                AirVal cval; cval.type_id = color_tid; cval.ssa = color_res;
                AirVal rval; rval.type_id = cur_mod_->types[inst.type_id].fields[1]; rval.ssa = nir_imm_intN_t(&b_, 1, 8);
                out.agg = {cval, rval};
            } else {
                out.ssa = color_res;
            }
            return true;
        }

        // 3b. Block read texture: air.block_read_texture_{1d,1d_array,2d,2d_array,3d}.*
        // Signature (2d): (tex, smp, coord, offset, lod, access, out_colors_ptr, out_nack_ptr, dims)
        // Signature (2d_array): (tex, smp, coord, slice, offset, lod, access, out_colors_ptr, out_nack_ptr, dims)
        if (starts_with(name, "air.block_read_texture_")) {
            if (args.size() < 9u || !args[2].ssa) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " malformed block_read args");
            }
            const bool is_br_2d_array = contains(name, "2d_array");
            const size_t min_args = is_br_2d_array ? 10u : 9u;
            if (args.size() < min_args) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " malformed block_read args");
            }
            const PointerRef &rtex_ptr = tex_ptr;
            size_t ai = 2u;
            nir_def *coord = as_i32_sext(args[ai++].ssa);
            nir_def *arr_idx = is_br_2d_array ? as_u32(args[ai++].ssa) : nullptr;
            nir_def *off_v = (ai < args.size() && args[ai].ssa) ? as_i32_sext(args[ai++].ssa) : nullptr;
            nir_def *lod = (ai < args.size() && args[ai].ssa) ? as_u32(args[ai++].ssa) : nir_imm_int(&b_, 0);
            ++ai; // access mode
            if (ai + 2u >= args.size() || !args[ai].is_ptr || !args[ai + 2u].ssa) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " missing block_read output ptr or dims");
            }
            const PointerRef &dst_colors = args[ai].ptr;
            const AirVal &dst_nack_arg = args[ai + 1u];
            nir_def *dims_def = args[ai + 2u].ssa;
            auto eval_const_vec2_u32 = [&](uint32_t op_val_id, nir_def *d, uint32_t &out0, uint32_t &out1) -> bool {
                if (const AirConstant *c = cur_mod_->lookup_constant(cur_fn_, op_val_id)) {
                    if (c->kind == ValueKind::ConstDataSeq && c->data.size() >= 2u) {
                        out0 = static_cast<uint32_t>(c->data[0]);
                        out1 = static_cast<uint32_t>(c->data[1]);
                        return true;
                    }
                    if (c->kind == ValueKind::ConstAggregate && c->elems.size() >= 2u) {
                        const AirConstant *e0 = cur_mod_->lookup_constant(cur_fn_, c->elems[0]);
                        const AirConstant *e1 = cur_mod_->lookup_constant(cur_fn_, c->elems[1]);
                        if (e0 && e1 &&
                            (e0->kind == ValueKind::ConstInt || e0->kind == ValueKind::ConstNull) &&
                            (e1->kind == ValueKind::ConstInt || e1->kind == ValueKind::ConstNull)) {
                            out0 = (e0->kind == ValueKind::ConstInt) ? static_cast<uint32_t>(e0->int_val) : 0u;
                            out1 = (e1->kind == ValueKind::ConstInt) ? static_cast<uint32_t>(e1->int_val) : 0u;
                            return true;
                        }
                    }
                }
                if (!d || d->num_components < 2u) return false;
                nir_instr *ins = nir_def_instr(d);
                if (ins && ins->type == nir_instr_type_load_const) {
                    const auto *lc = nir_instr_as_load_const(ins);
                    out0 = lc->value[0].u32;
                    out1 = lc->value[1].u32;
                    return true;
                }
                if (ins && ins->type == nir_instr_type_alu) {
                    const auto *alu = nir_instr_as_alu(ins);
                    if (alu->op == nir_op_vec2 || alu->op == nir_op_vec3 || alu->op == nir_op_vec4) {
                        uint64_t v0 = 0, v1 = 0;
                        if (eval_const_u64(alu->src[0].src.ssa, v0) && eval_const_u64(alu->src[1].src.ssa, v1)) {
                            out0 = static_cast<uint32_t>(v0);
                            out1 = static_cast<uint32_t>(v1);
                            return true;
                        }
                    }
                }
                return false;
            };
            uint32_t bw = 0u, bh = 0u;
            const uint32_t dims_op_id = (ai + 2u < inst.operands.size()) ? inst.operands[ai + 2u] : 0u;
            if (!eval_const_vec2_u32(dims_op_id, dims_def, bw, bh)) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " non-constant block_read dimensions");
            }
            if (bw == 0u || bh == 0u || bw > 4u || bh > 4u || bw * bh > 16u) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " invalid block_read dimensions");
            }

            // Parse color element type from suffix (e.g. .v4f16, .v4f32, .v4i32, .v4i16, .v4i8).
            const size_t last_dot = name.rfind('.');
            const std::string dt = (last_dot != std::string::npos) ? name.substr(last_dot + 1) : std::string();
            bool br_fp = true;
            bool br_signed = contains(name, ".s.") || rtex_ptr.tex_signed;
            uint32_t br_bs = 32u;
            if (dt == "v4f16" || dt == "f16") { br_fp = true; br_bs = 16u; }
            else if (dt == "v4f32" || dt == "f32") { br_fp = true; br_bs = 32u; }
            else if (dt == "v4i32" || dt == "v4s32" || dt == "v4u32") {
                br_fp = false; br_bs = 32u;
                if (dt == "v4s32") br_signed = true;
                else if (dt == "v4u32") br_signed = false;
            } else if (dt == "v4i16" || dt == "v4s16" || dt == "v4u16") {
                br_fp = false; br_bs = 16u;
                if (dt == "v4s16") br_signed = true;
                else if (dt == "v4u16") br_signed = false;
            } else if (dt == "v4i8" || dt == "v4s8" || dt == "v4u8") {
                br_fp = false; br_bs = 8u;
                if (dt == "v4s8") br_signed = true;
                else if (dt == "v4u8") br_signed = false;
            } else {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " unsupported block_read type");
            }
            const nir_alu_type br_dest_alu = br_fp ? static_cast<nir_alu_type>(nir_type_float | br_bs)
                                                   : (br_signed ? static_cast<nir_alu_type>(nir_type_int | br_bs)
                                                                : static_cast<nir_alu_type>(nir_type_uint | br_bs));

            // Find matching <4 x elem> LLVM type_id for lower_store.
            auto matches_v4_type = [&](uint32_t tid) -> bool {
                uint32_t nc = 0, bs = 0; bool fp = false;
                return get_vec_info(tid, nc, bs, fp) && nc == 4u && bs == br_bs && fp == br_fp;
            };
            uint32_t color_vec_tid = UINT32_MAX;
            if (matches_v4_type(dst_colors.pointee_tid)) {
                color_vec_tid = dst_colors.pointee_tid;
            } else if (dst_colors.pointee_tid < cur_mod_->types.size() &&
                       cur_mod_->types[dst_colors.pointee_tid].kind == TypeKind::Array &&
                       matches_v4_type(cur_mod_->types[dst_colors.pointee_tid].elem_type)) {
                color_vec_tid = cur_mod_->types[dst_colors.pointee_tid].elem_type;
            } else {
                for (uint32_t t = 0; t < cur_mod_->types.size(); ++t) {
                    if (matches_v4_type(t)) { color_vec_tid = t; break; }
                }
            }
            if (color_vec_tid == UINT32_MAX) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " missing <4 x T> type in module");
            }
            uint32_t i8_tid = 0u;
            for (uint32_t t = 0; t < cur_mod_->types.size(); ++t) {
                if (cur_mod_->types[t].kind == TypeKind::Integer && cur_mod_->types[t].bit_width == 8u) {
                    i8_tid = t;
                    break;
                }
            }

            const uint32_t spatial_c = is_array ? (ccomps - 1u) : ccomps;
            nir_def *base_spatial = resize_vec(coord, spatial_c);
            if (off_v && !is_const_zero_vec(off_v)) {
                base_spatial = nir_iadd(&b_, base_spatial, resize_vec(off_v, spatial_c));
            }
            const uint32_t elem_stride = 4u * (br_bs / 8u);
            const bool write_nack = dst_nack_arg.is_ptr &&
                                    dst_nack_arg.ptr.kind != PtrKind::Invalid &&
                                    dst_nack_arg.ptr.kind != PtrKind::PredicatedOff &&
                                    !dst_nack_arg.ptr.is_null_or_dead_const;

            for (uint32_t dy = 0u; dy < bh; ++dy) {
                for (uint32_t dx = 0u; dx < bw; ++dx) {
                    const uint32_t elem_idx = dy * bw + dx;
                    nir_def *pcoord = base_spatial;
                    if (dx != 0u || dy != 0u) {
                        nir_def *dl[4] = {nir_imm_int(&b_, static_cast<int>(dx)),
                                          nir_imm_int(&b_, static_cast<int>(dy)),
                                          nir_imm_int(&b_, 0), nir_imm_int(&b_, 0)};
                        pcoord = nir_iadd(&b_, base_spatial, nir_vec(&b_, dl, spatial_c));
                    }
                    nir_def *full_coord = pcoord;
                    if (is_array && arr_idx) {
                        nir_def *lanes[4];
                        for (uint32_t ci = 0; ci < spatial_c; ++ci) {
                            lanes[ci] = nir_channel(&b_, pcoord, ci);
                        }
                        lanes[spatial_c] = arr_idx;
                        full_coord = nir_vec(&b_, lanes, ccomps);
                    }
                    std::vector<nir_tex_src> srcs;
                    if (opts_.bindless) {
                        srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_texture_handle,
                                                           make_tex_bindless_handle(rtex_ptr)));
                    }
                    srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_coord, resize_vec(full_coord, ccomps)));
                    if (dim != GLSL_SAMPLER_DIM_BUF) {
                        srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_lod, lod));
                    }
                    nir_tex_instr *tex = nir_tex_instr_create(b_.shader, static_cast<unsigned>(srcs.size()));
                    tex->op = nir_texop_txf;
                    tex->sampler_dim = dim;
                    tex->is_array = is_array;
                    tex->is_shadow = false;
                    tex->coord_components = static_cast<uint8_t>(ccomps);
                    tex->dest_type = br_dest_alu;
                    if (!opts_.bindless) tex->texture_index = rtex_ptr.metal_index;
                    for (size_t i = 0; i < srcs.size(); ++i) tex->src[i] = srcs[i];
                    const uint32_t tex_comps = nir_tex_instr_dest_size(tex);
                    nir_def_init(&tex->instr, &tex->def, tex_comps, br_bs);
                    nir_builder_instr_insert(&b_, &tex->instr);

                    AirVal cval;
                    cval.type_id = color_vec_tid;
                    cval.ssa = (tex_comps == 4u) ? &tex->def : resize_vec(&tex->def, 4u);
                    PointerRef dp = dst_colors;
                    const uint32_t bo_add = elem_idx * elem_stride;
                    if (bo_add > 0u) {
                        dp.byte_offset = dp.byte_offset
                                             ? nir_iadd_imm(&b_, dp.byte_offset, static_cast<int>(bo_add))
                                             : nir_imm_int(&b_, static_cast<int>(bo_add));
                    }
                    if (!lower_store(dp, cval, elem_stride)) return false;

                    if (write_nack) {
                        AirVal nval;
                        nval.type_id = i8_tid;
                        nval.ssa = nir_imm_intN_t(&b_, 0, 8);
                        PointerRef np = dst_nack_arg.ptr;
                        if (elem_idx > 0u) {
                            np.byte_offset = np.byte_offset
                                                 ? nir_iadd_imm(&b_, np.byte_offset, static_cast<int>(elem_idx))
                                                 : nir_imm_int(&b_, static_cast<int>(elem_idx));
                        }
                        if (!lower_store(np, nval, 1u)) return false;
                    }
                }
            }
            return true;
        }

        // 3b. Calculate LOD: air.calculate_clamped_lod_* / air.calculate_unclamped_lod_* -> nir_texop_lod
        //     NIR nir_texop_lod (Adreno OPC_GETLOD) returns vec2(clamped_lod, unclamped_lod) using
        //     spatial coordinates only (no array slice coordinate even for array textures).
        if (starts_with(name, "air.calculate_clamped_lod_") ||
            starts_with(name, "air.calculate_unclamped_lod_")) {
            if (args.size() < 3 || !args[1].is_ptr) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " missing sampler");
            }
            const PointerRef &stex_ptr = tex_ptr;
            const PointerRef &smp_ptr = args[1].ptr;
            const bool is_unclamped = starts_with(name, "air.calculate_unclamped_lod_");
            size_t ai = 2;
            if (is_depth && ai < args.size() && args[ai].ssa &&
                !is_fp_type(args[ai].type_id) && args[ai].ssa->num_components == 1) {
                ++ai; // skip optional i32 depth mode flag
            }
            if (ai >= args.size() || !args[ai].ssa) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " missing coord");
            }
            if (entry_.stage != AirStage::Fragment || !dfp || dnc != 1 || (dbs != 16 && dbs != 32)) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " requires a scalar fragment LOD");
            }
            nir_def *coord = args[ai].ssa;
            const uint32_t spatial_c = is_array ? (ccomps - 1u) : ccomps;
            if (spatial_c == 0 || spatial_c > 3 || coord->num_components < spatial_c ||
                (coord->bit_size != 16 && coord->bit_size != 32)) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " invalid LOD coordinates");
            }
            if (coord->bit_size == 16) coord = nir_f2f32(&b_, coord);
            std::vector<nir_tex_src> srcs;
            if (opts_.bindless) {
                srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_texture_handle, make_tex_bindless_handle(stex_ptr)));
                srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_sampler_handle, make_sampler_bindless_handle(smp_ptr)));
            }
            srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_coord, resize_vec(coord, spatial_c)));

            nir_tex_instr *tex = nir_tex_instr_create(b_.shader, static_cast<unsigned>(srcs.size()));
            tex->op = nir_texop_lod;
            tex->sampler_dim = dim;
            tex->is_array = is_array;
            tex->is_shadow = false;
            tex->coord_components = static_cast<uint8_t>(spatial_c);
            tex->dest_type = nir_type_float32;
            if (!opts_.bindless) {
                tex->texture_index = stex_ptr.metal_index;
                tex->sampler_index = smp_ptr.metal_index;
            }
            for (size_t i = 0; i < srcs.size(); ++i) tex->src[i] = srcs[i];
            const uint32_t tex_comps = nir_tex_instr_dest_size(tex);
            nir_def_init(&tex->instr, &tex->def, tex_comps, 32);
            nir_builder_instr_insert(&b_, &tex->instr);

            nir_def *lod_res = nir_channel(&b_, &tex->def, is_unclamped ? 1u : 0u);
            if (dbs == 16) lod_res = nir_f2f16(&b_, lod_res);
            out.ssa = lod_res;
            return true;
        }

        // 4. Sample / Sample-Depth / Sample-Compare / Gather / Gather-Compare -> tex / txb / txl / txd / tg4
        if (starts_with(name, "air.sample_texture_") || starts_with(name, "air.sample_depth_") ||
            starts_with(name, "air.sample_compare_") || starts_with(name, "air.gather_")) {
            if (args.size() < 3 || !args[1].is_ptr) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " missing sampler");
            }
            const PointerRef &stex_ptr = tex_ptr;
            const PointerRef &smp_ptr = args[1].ptr;
            const bool is_gather = starts_with(name, "air.gather_");
            const bool is_grad = contains(name, "_grad");
            const bool is_compare = starts_with(name, "air.sample_compare_") || contains(name, "compare_");

            // Apple AIR signatures (verified against xcrun metal 32023.883):
            //   sample_texture_2d      : (tex, smp, coord[, arr], i1 is_off_const, <2xi32> offset, i1 is_bias, f32 bias_or_lod, f32 min_lod, i32 lod_mode)
            //   sample_depth_2d[_array]: (tex, smp, i32 depth_flag, coord[, arr], i1 is_off_const, <2xi32> offset, i1 is_bias, f32 bias_or_lod, f32 min_lod, i32 lod_mode)
            //   sample_depth_cube_array: (tex, smp, i32 depth_flag, <3xf32> dir, i32 arr, i1 is_bias, f32 bias_or_lod, f32 min_lod, i32 lod_mode)
            //   sample_compare_depth_* : (tex, smp, i32 cmp_flag, coord[, arr], f32 cmp_ref, [i1, offset,] i1 is_bias, f32 bias_or_lod, f32 min_lod, i32 lod_mode)
            //   gather_texture_2d      : (tex, smp, coord[, arr], i1 is_off_const, <2xi32> offset, i32 component, i32 clamp_mode)
            //   gather_compare_depth_2d: (tex, smp, i32 cmp_flag, coord[, arr], f32 cmp_ref, i1 is_off_const, <2xi32> offset, i32 clamp_mode)
            size_t ai = 2;
            if ((is_compare || is_depth) && ai < args.size() && args[ai].ssa &&
                !is_fp_type(args[ai].type_id) && args[ai].ssa->num_components == 1) {
                ++ai; // skip i32 depth/compare mode flag
            }
            if (ai >= args.size() || !args[ai].ssa) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " missing coord");
            }
            nir_def *coord = args[ai++].ssa;
            if (coord->bit_size == 16) coord = nir_f2f32(&b_, coord);
            const uint32_t spatial_c = is_array ? (ccomps - 1u) : ccomps;
            if (is_array && ai < args.size() && args[ai].ssa) {
                nir_def *arr = nir_u2f32(&b_, as_u32(args[ai++].ssa));
                nir_def *lanes[4];
                for (uint32_t i = 0; i < spatial_c; ++i) {
                    lanes[i] = nir_channel(&b_, coord, std::min<uint32_t>(i, static_cast<uint32_t>(coord->num_components - 1)));
                }
                lanes[spatial_c] = arr;
                coord = nir_vec(&b_, lanes, ccomps);
            }
            if (is_gather && dim != GLSL_SAMPLER_DIM_CUBE) {
                coord = round_gather_coord(coord, stex_ptr, smp_ptr, dim, is_array, spatial_c);
            }
            nir_def *cmp_val = nullptr;
            if (is_compare && ai < args.size() && args[ai].ssa && is_fp_type(args[ai].type_id)) {
                cmp_val = args[ai++].ssa;
                if (cmp_val->bit_size == 16) cmp_val = nir_f2f32(&b_, cmp_val);
            }

            nir_texop op = is_gather ? nir_texop_tg4 : nir_texop_tex;
            nir_def *lod_val = nullptr;
            nir_def *bias_val = nullptr;
            nir_def *ddx_val = nullptr;
            nir_def *ddy_val = nullptr;
            nir_def *offset_val = nullptr;
            nir_def *min_lod_val = nullptr;
            uint32_t gather_comp = 0;

            nir_def *dyn_is_lod = nullptr;
            nir_def *dyn_lod_or_bias = nullptr;

            if (is_grad && ai + 1 < args.size() && args[ai].ssa && args[ai + 1].ssa) {
                op = nir_texop_txd;
                ddx_val = args[ai++].ssa;
                ddy_val = args[ai++].ssa;
                if (ddx_val->bit_size == 16) ddx_val = nir_f2f32(&b_, ddx_val);
                if (ddy_val->bit_size == 16) ddy_val = nir_f2f32(&b_, ddy_val);
                // Optional f32 min_lod_clamp right after ddy
                if (ai < args.size() && args[ai].ssa && is_fp_type(args[ai].type_id)) {
                    nir_def *ml = args[ai++].ssa;
                    if (ml->bit_size == 16) ml = nir_f2f32(&b_, ml);
                    if (!is_const_zero_vec(ml)) min_lod_val = ml;
                }
                // Optional i1 is_offset_const + <N x i32> offset
                if (dim != GLSL_SAMPLER_DIM_CUBE && ai + 1 < args.size() &&
                    args[ai].ssa && args[ai].ssa->bit_size == 1 && args[ai + 1].ssa &&
                    !is_fp_type(args[ai + 1].type_id)) {
                    ++ai;
                    nir_def *ov = as_i32_sext(args[ai++].ssa);
                    if (!is_const_zero_vec(ov)) offset_val = resize_vec(ov, spatial_c);
                }
            } else if (is_gather) {
                // (..., i1 is_offset_const, <N x i32> offset, i32 component, i32 clamp_mode)
                if (dim != GLSL_SAMPLER_DIM_CUBE && ai + 1 < args.size() &&
                    args[ai].ssa && args[ai].ssa->bit_size == 1 && args[ai + 1].ssa &&
                    !is_fp_type(args[ai + 1].type_id)) {
                    ++ai;
                    nir_def *ov = as_i32_sext(args[ai++].ssa);
                    if (!is_const_zero_vec(ov)) offset_val = resize_vec(ov, spatial_c);
                }
                if (ai < args.size() && !is_compare) {
                    const AirConstant *cc = cur_mod_->lookup_constant(cur_fn_, inst.operands[ai]);
                    if (cc && cc->kind == ValueKind::ConstInt) {
                        gather_comp = static_cast<uint32_t>(cc->int_val) & 3u;
                    }
                }
            } else {
                // Apple AIR 2.x non-grad/non-gather optional offset + trailing operands:
                //   Optional offset (non-cube): i1 is_offset_const, <N x i32> offset
                //   AIR 2.2+ trailing (4 args): i1 is_lod, f32 lod_or_bias, f32 min_lod_clamp, i32 clamp_mode
                //   AIR 2.0  trailing (3 args): i1 is_lod, f32 lod_or_bias, i32 clamp_mode (no min_lod_clamp)
                if (dim != GLSL_SAMPLER_DIM_CUBE && ai + 3 < args.size() &&
                    args[ai].ssa && args[ai].ssa->bit_size == 1 && args[ai + 1].ssa &&
                    !is_fp_type(args[ai + 1].type_id)) {
                    ++ai;
                    nir_def *ov = as_i32_sext(args[ai++].ssa);
                    if (!is_const_zero_vec(ov)) offset_val = resize_vec(ov, spatial_c);
                }
                if (ai + 2 < args.size() && args[ai].ssa && args[ai].ssa->bit_size == 1 &&
                    args[ai + 1].ssa && is_fp_type(args[ai + 1].type_id)) {
                    const size_t is_lod_idx = ai;
                    const size_t val_idx = ai + 1;
                    const bool has_min_lod =
                        (ai + 3 < args.size() && args[ai + 2].ssa && is_fp_type(args[ai + 2].type_id));
                    bool has_const_is_lod = false;
                    bool is_lod_const = false;
                    if (nir_def_instr(args[is_lod_idx].ssa) &&
                        nir_def_instr(args[is_lod_idx].ssa)->type == nir_instr_type_load_const) {
                        nir_load_const_instr *lc = nir_instr_as_load_const(nir_def_instr(args[is_lod_idx].ssa));
                        has_const_is_lod = true;
                        is_lod_const = (lc->value[0].u64 != 0);
                    } else if (const AirConstant *lc = cur_mod_->lookup_constant(cur_fn_, inst.operands[is_lod_idx])) {
                        if (lc->kind == ValueKind::ConstInt) {
                            has_const_is_lod = true;
                            is_lod_const = (lc->int_val != 0);
                        } else if (lc->kind == ValueKind::ConstNull) {
                            has_const_is_lod = true;
                            is_lod_const = false;
                        }
                    }

                    nir_def *val = args[val_idx].ssa;
                    if (val && val->bit_size == 16) val = nir_f2f32(&b_, val);
                    nir_def *ml = has_min_lod ? args[ai + 2].ssa : nullptr;
                    if (ml && ml->bit_size == 16) ml = nir_f2f32(&b_, ml);
                    if (ml && is_const_zero_vec(ml)) ml = nullptr;

                    if (has_const_is_lod) {
                        if (is_lod_const) {
                            op = nir_texop_txl;
                            lod_val = val ? val : nir_imm_float(&b_, 0.0f);
                        } else {
                            if (val && !is_const_zero_vec(val)) {
                                op = nir_texop_txb;
                                bias_val = val;
                            }
                            if (ml) min_lod_val = ml;
                        }
                    } else {
                        dyn_is_lod = args[is_lod_idx].ssa;
                        dyn_lod_or_bias = val ? val : nir_imm_float(&b_, 0.0f);
                        if (ml) min_lod_val = ml;
                    }
                }
            }

            auto emit_sample_tex = [&](nir_texop emit_op, nir_def *emit_lod, nir_def *emit_bias,
                                       nir_def *emit_min_lod) -> nir_def * {
                if ((emit_op == nir_texop_tex || emit_op == nir_texop_txb) &&
                    entry_.stage != AirStage::Fragment) {
                    emit_op = nir_texop_txl;
                    emit_lod = emit_min_lod ? emit_min_lod : nir_imm_float(&b_, 0.0f);
                    emit_bias = nullptr;
                    emit_min_lod = nullptr;
                }
                std::vector<nir_tex_src> srcs;
                if (opts_.bindless) {
                    srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_texture_handle, make_tex_bindless_handle(stex_ptr)));
                    srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_sampler_handle, make_sampler_bindless_handle(smp_ptr)));
                }
                srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_coord, resize_vec(coord, ccomps)));
                if (cmp_val) srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_comparator, cmp_val));
                if (offset_val) srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_offset, offset_val));
                if (emit_lod) srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_lod, emit_lod));
                if (emit_bias) srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_bias, emit_bias));
                if (emit_min_lod) srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_min_lod, emit_min_lod));
                if (ddx_val && ddy_val) {
                    srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_ddx, ddx_val));
                    srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_ddy, ddy_val));
                }

                nir_tex_instr *tex = nir_tex_instr_create(b_.shader, static_cast<unsigned>(srcs.size()));
                tex->op = emit_op;
                tex->sampler_dim = dim;
                tex->is_array = is_array;
                tex->is_shadow = (cmp_val != nullptr);
                tex->component = gather_comp;
                tex->coord_components = static_cast<uint8_t>(ccomps);
                tex->dest_type = dest_alu;
                if (!opts_.bindless) {
                    tex->texture_index = stex_ptr.metal_index;
                    tex->sampler_index = smp_ptr.metal_index;
                }
                for (size_t i = 0; i < srcs.size(); ++i) tex->src[i] = srcs[i];
                const uint32_t tex_comps = nir_tex_instr_dest_size(tex);
                nir_def_init(&tex->instr, &tex->def, tex_comps, dbs);
                nir_builder_instr_insert(&b_, &tex->instr);
                return (tex_comps == dnc) ? &tex->def : resize_vec(&tex->def, dnc);
            };

            nir_def *color_res = nullptr;
            if (dyn_is_lod) {
                nir_if *nif = nir_push_if(&b_, dyn_is_lod);
                nir_def *then_res = emit_sample_tex(nir_texop_txl, dyn_lod_or_bias, nullptr, nullptr);
                nir_push_else(&b_, nif);
                nir_def *else_res = (!is_const_zero_vec(dyn_lod_or_bias))
                                        ? emit_sample_tex(nir_texop_txb, nullptr, dyn_lod_or_bias, min_lod_val)
                                        : emit_sample_tex(nir_texop_tex, nullptr, nullptr, min_lod_val);
                nir_pop_if(&b_, nif);
                color_res = nir_if_phi(&b_, then_res, else_res);
            } else {
                color_res = emit_sample_tex(op, lod_val, bias_val, min_lod_val);
            }
            out.type_id = inst.type_id;
            if (returns_sparse_struct) {
                out.is_agg = true;
                AirVal cval; cval.type_id = color_tid; cval.ssa = color_res;
                AirVal rval; rval.type_id = cur_mod_->types[inst.type_id].fields[1]; rval.ssa = nir_imm_intN_t(&b_, 1, 8);
                out.agg = {cval, rval};
            } else {
                out.ssa = color_res;
            }
            return true;
        }

        return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "unsupported texture intrinsic: " + name);
    }

    const AirFunction *cur_fn_ = nullptr;
    // CFG shape of the function being lowered (diagnostics only)
    bool cur_fn_is_dag_ = true;
    uint32_t cur_fn_live_bbs_ = 0;
    uint32_t cur_fn_total_bbs_ = 0;

#include "air_imageblock.inc"

    bool lower_intrinsic_call(const std::string &name,
                              const AirInst &inst,
                              const std::vector<AirVal> &args,
                              AirVal &out) {
        out.type_id = inst.type_id;

        if (bf16_lowering_enabled()) {
            bool any_bf16 = is_bf16_type(inst.type_id);
            for (size_t i = 0; !any_bf16 && i < args.size(); ++i) {
                any_bf16 = is_bf16_type(args[i].type_id);
            }
            if (any_bf16) {
                const bool bf16_aware =
                    starts_with(name, "llvm.lifetime.") || starts_with(name, "llvm.dbg.") ||
                    starts_with(name, "llvm.assume") || starts_with(name, "llvm.experimental.noalias") ||
                    starts_with(name, "air.alias") ||
                    starts_with(name, "llvm.memcpy.") || starts_with(name, "llvm.memmove.") ||
                    starts_with(name, "llvm.memset.") ||
                    starts_with(name, "air.simdgroup_matrix_8x8_") ||
                    starts_with(name, "air.simdgroup_async_copy_");
                if (!bf16_aware) {
                    return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "unsupported BF16 intrinsic: " + name);
                }
            }
        }

        if (starts_with(name,"air.imageblock_") || starts_with(name,"air.get_imageblock_") ||
            starts_with(name,"air.write_imageblock_") || starts_with(name,"air.read_imageblock_"))
            return lower_imageblock_call(name,inst,args,out);

        // No-op LLVM metadata/lifetime/hint intrinsics
        if (starts_with(name, "llvm.lifetime.") || starts_with(name, "llvm.dbg.") ||
            starts_with(name, "llvm.assume") || starts_with(name, "llvm.experimental.noalias") ||
            starts_with(name, "air.alias") || name == "llvm.agx3.yield") {
            return true;
        }

        // Function constant predicates
        if (name == "air.is_function_constant_defined") {
            if (args.empty() || !args[0].is_ptr || args[0].ptr.kind != PtrKind::FuncConstGlobal) {
                out.ssa = nir_imm_false(&b_);
                return true;
            }
            const bool defined = cur_func_constants_->find(args[0].ptr.fc_index) != cur_func_constants_->end();
            out.ssa = nir_imm_bool(&b_, defined);
            return true;
        }
        if (starts_with(name, "air.normalize_function_constant_predicate")) {
            if (!args.empty() && args[0].ssa) {
                nir_def *nz = (args[0].ssa->bit_size == 1u)
                                  ? args[0].ssa
                                  : nir_ine_imm(&b_, args[0].ssa, 0);
                uint32_t nc = 1, bs = args[0].ssa->bit_size;
                bool fp = false;
                get_vec_info(inst.type_id, nc, bs, fp);
                out.ssa = (bs == 1u) ? nz : nir_b2iN(&b_, nz, bs);
                return true;
            }
        }
        if (name == "air.get_read_sampler") {
            out.is_ptr = true;
            out.ptr.kind = PtrKind::Sampler;
            out.ptr.metal_index = 0;
            out.ptr.desc_slot = compact_direct_samp_slot_[0];
            return true;
        }

        // Memory intrinsics: llvm.memcpy / llvm.memmove / llvm.memset (constant size)
        if ((starts_with(name, "llvm.memcpy.") || starts_with(name, "llvm.memmove.")) &&
            args.size() >= 3 && args[0].is_ptr && args[1].is_ptr) {
            const AirConstant *len_c = cur_mod_->lookup_constant(cur_fn_, inst.operands[2]);
            if (!len_c || len_c->kind != ValueKind::ConstInt || len_c->int_val > 4096) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " with non-constant or >4KB length");
            }
            uint32_t i32_tid = 0;
            for (uint32_t t = 0; t < cur_mod_->types.size(); ++t) {
                if (cur_mod_->types[t].kind == TypeKind::Integer && cur_mod_->types[t].bit_width == 32) { i32_tid = t; break; }
            }
            uint32_t i8_tid = 0;
            for (uint32_t t = 0; t < cur_mod_->types.size(); ++t) {
                if (cur_mod_->types[t].kind == TypeKind::Integer && cur_mod_->types[t].bit_width == 8) { i8_tid = t; break; }
            }
            auto add_off = [&](nir_def *base, uint32_t o) -> nir_def * {
                if (!base) return nir_imm_int(&b_, static_cast<int>(o));
                return (o > 0) ? nir_iadd_imm(&b_, base, static_cast<int>(o)) : base;
            };
            const uint32_t nbytes = static_cast<uint32_t>(len_c->int_val);
            const PointerRef &dst_p = args[0].ptr;
            const PointerRef &src_p = args[1].ptr;

            // Handle copying opaque resource handles (array<texture2d/sampler/buffer, N>, Texture, Sampler)
            // into LocalAlloca without erroneously attempting scalar i32 loads from PtrKind::Texture!
            if (dst_p.kind == PtrKind::LocalAlloca && dst_p.local_var &&
                (src_p.kind == PtrKind::Texture || src_p.kind == PtrKind::Sampler || src_p.is_resource_array_ptr)) {
                for (uint32_t off = 0; off + 8u <= nbytes; off += 8u) {
                    AirVal ev{};
                    ev.is_ptr = true;
                    if (src_p.is_resource_array_ptr) {
                        nir_def *soff = add_off(src_p.byte_offset, off);
                        ev.ptr = resolve_resource_array_ptr_load(src_p, soff, 0u);
                    } else {
                        ev.ptr = src_p;
                        ev.ptr.byte_offset = nir_imm_int(&b_, 0);
                    }
                    PointerRef dp = dst_p;
                    dp.byte_offset = add_off(dp.byte_offset, off);
                    if (!lower_store(dp, ev, 8)) return false;
                }
                return true;
            }

            // Preserve tracked pointer slots when copying from LocalAlloca or ArgumentBuffer into LocalAlloca.
            if (dst_p.kind == PtrKind::LocalAlloca && dst_p.local_var &&
                src_p.kind == PtrKind::LocalAlloca && src_p.local_var) {
                nir_def *soff = src_p.byte_offset ? src_p.byte_offset : nir_imm_int(&b_, 0);
                uint64_t sbo = 0;
                if (eval_const_u64(soff, sbo)) {
                    if (auto vit = local_alloca_ptrs_.find(src_p.local_var); vit != local_alloca_ptrs_.end()) {
                        std::vector<std::pair<uint64_t, LocalPtrSlot>> to_copy;
                        for (const auto &[slot_off, lps] : vit->second) {
                            if (slot_off >= sbo && slot_off < sbo + nbytes && !lps.bases.empty()) {
                                to_copy.push_back({slot_off - sbo, lps});
                            }
                        }
                        for (const auto &[rel_off, lps] : to_copy) {
                            AirVal ev{};
                            ev.is_ptr = true;
                            ev.ptr = load_local_ptr_slot(lps, 0u);
                            PointerRef dp = dst_p;
                            dp.byte_offset = add_off(dp.byte_offset, static_cast<uint32_t>(rel_off));
                            if (!lower_store(dp, ev, 8)) return false;
                        }
                    }
                }
            } else if (!opts_.tier2_argbuf && dst_p.kind == PtrKind::LocalAlloca && dst_p.local_var &&
                       src_p.kind == PtrKind::ArgumentBuffer && src_p.argbuf_fields) {
                nir_def *soff = src_p.byte_offset ? src_p.byte_offset : nir_imm_int(&b_, 0);
                uint64_t sbo = 0;
                if (eval_const_u64(soff, sbo)) {
                    for (const auto &f : *src_p.argbuf_fields) {
                        if (f.kind == AirArgKind::Unknown) continue;
                        const uint32_t min_span = std::max(1u, f.array_length) * 8u;
                        const uint32_t span = std::max(min_span, f.byte_size);
                        for (uint32_t foff = f.byte_offset; foff + 8u <= f.byte_offset + span; foff += 8u) {
                            if (foff >= sbo && foff < sbo + nbytes) {
                                PointerRef resolved;
                                if (resolve_argbuf_ptr_field(src_p, foff, 0u, resolved, true)) {
                                    AirVal ev{};
                                    ev.is_ptr = true;
                                    ev.ptr = std::move(resolved);
                                    PointerRef dp = dst_p;
                                    dp.byte_offset = add_off(dp.byte_offset, static_cast<uint32_t>(foff - sbo));
                                    if (!lower_store(dp, ev, 8)) return false;
                                }
                            }
                        }
                    }
                }
            }

            uint32_t off = 0;
            while (off + 4 <= nbytes) {
                PointerRef dp = args[0].ptr; dp.byte_offset = add_off(dp.byte_offset, off);
                PointerRef sp = args[1].ptr; sp.byte_offset = add_off(sp.byte_offset, off);
                AirVal tmp;
                if (!lower_load(sp, i32_tid, 4, tmp) || !lower_store(dp, tmp, 4)) return false;
                off += 4;
            }
            while (off < nbytes) {
                PointerRef dp = args[0].ptr; dp.byte_offset = add_off(dp.byte_offset, off);
                PointerRef sp = args[1].ptr; sp.byte_offset = add_off(sp.byte_offset, off);
                AirVal tmp;
                if (!lower_load(sp, i8_tid, 1, tmp) || !lower_store(dp, tmp, 1)) return false;
                off += 1;
            }
            return true;
        }
        if (starts_with(name, "llvm.memset.") && args.size() >= 3 && args[0].is_ptr && args[1].ssa) {
            const AirConstant *len_c = cur_mod_->lookup_constant(cur_fn_, inst.operands[2]);
            if (!len_c || len_c->kind != ValueKind::ConstInt || len_c->int_val > 4096) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " with non-constant or >4KB length");
            }
            const uint32_t nbytes = static_cast<uint32_t>(len_c->int_val);
            if (nbytes == 0u) return true;
            uint32_t i8_tid = 0u, i32_tid = 0u;
            bool has_i32 = false;
            for (uint32_t t = 0; t < cur_mod_->types.size(); ++t) {
                if (cur_mod_->types[t].kind == TypeKind::Integer) {
                    if (cur_mod_->types[t].bit_width == 8) i8_tid = t;
                    else if (cur_mod_->types[t].bit_width == 32 && !has_i32) { i32_tid = t; has_i32 = true; }
                }
            }
            auto add_off = [&](nir_def *base, uint32_t o) -> nir_def * {
                if (!base) return nir_imm_int(&b_, static_cast<int>(o));
                return (o > 0u) ? nir_iadd_imm(&b_, base, static_cast<int>(o)) : base;
            };
            auto is_def_align4 = [&](auto &self, nir_def *d, int depth) -> bool {
                if (!d) return true;
                uint64_t cv = 0;
                if (eval_const_u64(d, cv)) return (cv & 3ull) == 0ull;
                if (depth >= 8) return false;
                nir_instr *ins = nir_def_instr(d);
                if (!ins || ins->type != nir_instr_type_alu) return false;
                nir_alu_instr *alu = nir_instr_as_alu(ins);
                switch (alu->op) {
                case nir_op_u2u32:
                case nir_op_i2i32:
                case nir_op_u2u64:
                case nir_op_i2i64:
                    return self(self, alu->src[0].src.ssa, depth + 1);
                case nir_op_iadd:
                case nir_op_isub:
                case nir_op_ior:
                    return self(self, alu->src[0].src.ssa, depth + 1) &&
                           self(self, alu->src[1].src.ssa, depth + 1);
                case nir_op_ishl: {
                    uint64_t k = 0;
                    if (eval_const_u64(alu->src[1].src.ssa, k) && k >= 2ull) return true;
                    return self(self, alu->src[0].src.ssa, depth + 1);
                }
                case nir_op_imul:
                    return self(self, alu->src[0].src.ssa, depth + 1) ||
                           self(self, alu->src[1].src.ssa, depth + 1);
                case nir_op_iand:
                    return self(self, alu->src[0].src.ssa, depth + 1) ||
                           self(self, alu->src[1].src.ssa, depth + 1);
                default:
                    return false;
                }
            };
            const PointerRef &dst_p = args[0].ptr;
            const bool off_align4 = is_def_align4(is_def_align4, dst_p.byte_offset, 0);
            bool word_store_ok = false;
            if (has_i32 && nbytes >= 4u && off_align4) {
                if (dst_p.kind == PtrKind::DeviceBuffer || dst_p.kind == PtrKind::GlobalAddr) {
                    word_store_ok = true;
                } else if (dst_p.kind == PtrKind::ThreadgroupBuffer) {
                    word_store_ok = (dst_p.dyn_shared_base != nullptr) || ((dst_p.shared_base & 3u) == 0u);
                } else if (dst_p.kind == PtrKind::LocalAlloca && !dst_p.local_is_scalar_or_vec) {
                    if (dst_p.local_is_typed_array) {
                        const glsl_type *et = dst_p.local_var ? glsl_get_array_element(dst_p.local_var->type) : nullptr;
                        word_store_ok = (dst_p.local_elem_stride == 4u && et &&
                                         glsl_get_bit_size(et) == 32 && glsl_get_vector_elements(et) == 1);
                    } else {
                        word_store_ok = true;
                    }
                }
            }
            uint32_t off = 0u;
            if (word_store_ok) {
                nir_def *w32 = nullptr;
                uint64_t fill_c = 0;
                if (eval_const_u64(args[1].ssa, fill_c)) {
                    const uint32_t rep = static_cast<uint32_t>(fill_c & 0xFFu) * 0x01010101u;
                    w32 = nir_imm_int(&b_, static_cast<int>(rep));
                } else {
                    nir_def *b32 = (args[1].ssa->bit_size == 32u) ? args[1].ssa : nir_u2u32(&b_, args[1].ssa);
                    w32 = nir_imul_imm(&b_, nir_iand_imm(&b_, b32, 0xFF), 0x01010101);
                }
                AirVal wv;
                wv.type_id = i32_tid;
                wv.ssa = w32;
                while (off + 4u <= nbytes) {
                    PointerRef dp = dst_p;
                    dp.byte_offset = add_off(dp.byte_offset, off);
                    if (!lower_store(dp, wv, 4)) return false;
                    off += 4u;
                }
            }
            AirVal bv; bv.type_id = i8_tid; bv.ssa = args[1].ssa;
            while (off < nbytes) {
                PointerRef dp = dst_p;
                dp.byte_offset = add_off(dp.byte_offset, off);
                if (!lower_store(dp, bv, 1)) return false;
                off += 1u;
            }
            return true;
        }

        // Discard / derivatives (fragment)
        if (name == "air.discard_fragment") {
            meta_.uses_discard = true;
            nir_demote(&b_);
            return true;
        }
        // Mesa ir3 hardcodes cat5.type = TYPE_F32 for DSX/DSY/DSXPP/DSYPP instructions;
        // widen FP16 inputs to FP32 before taking derivatives and narrow back.
        // Metal Shading Language §6.14 dfdx/dfdy/fwidth are 2x2 quad derivatives (identical to
        // Vulkan OpDPdx/OpDPdy -> single-pass Adreno `dsx`/`dsy`). Using ddx_fine/ddy_fine forces
        // two-pass `dsxpp.1` + `dsxpp.1.p` per axis (4x cat5 TP ops per fwidth!), saturating TPL1
        // on macOS 27.3 Liquid Glass rounded-rect SDF shaders (8x fwidth = 32 TP ops -> 5.39 ms/f).
        const bool derivative_x = starts_with(name, "air.dfdx.") || starts_with(name, "air.fast_dfdx.");
        const bool derivative_y = starts_with(name, "air.dfdy.") || starts_with(name, "air.fast_dfdy.");
        if ((derivative_x || derivative_y || starts_with(name, "air.fwidth.")) &&
            !args.empty() && args[0].ssa) {
            static const bool s_force_fine_deriv = []() {
                const char *e = std::getenv("NM_AIR_FORCE_FINE_DERIV");
                return e && e[0] != '\0' && e[0] != '0';
            }();
            nir_def *value = args[0].ssa;
            const bool widen_f16 = (value->bit_size == 16);
            nir_def *src = widen_f16 ? nir_f2f32(&b_, value) : value;
            const bool fine = s_force_fine_deriv && (entry_.stage == AirStage::Fragment);
            nir_def *deriv = nullptr;
            if (derivative_x) {
                deriv = fine ? nir_ddx_fine(&b_, src) : nir_ddx(&b_, src);
            } else if (derivative_y) {
                deriv = fine ? nir_ddy_fine(&b_, src) : nir_ddy(&b_, src);
            } else {
                nir_def *dx = fine ? nir_ddx_fine(&b_, src) : nir_ddx(&b_, src);
                nir_def *dy = fine ? nir_ddy_fine(&b_, src) : nir_ddy(&b_, src);
                deriv = nir_fadd(&b_, nir_fabs(&b_, dx), nir_fabs(&b_, dy));
            }
            out.ssa = widen_f16 ? nir_f2f16(&b_, deriv) : deriv;
            return true;
        }

        // Workgroup / SIMD barriers:
        // Apple AIR (verified on macOS 27.3):
        //   air.wg.barrier(i32 %mem_flags, i32 %mem_order, i32 %scope)  [or legacy 2-arg (mem_flags, scope)]
        //   air.simdgroup.barrier(i32 %mem_flags, i32 %mem_order, i32 %scope)
        //   mem_flags: 0=none, 1=device, 2=threadgroup, 4=texture, 8=imageblock, 16=object_data
        //   mem_order: 0=relaxed, 2=acquire, 3=release, 4=acq_rel, 5=seq_cst
        //   scope:     0=thread, 1=threadgroup, 2=device, 3=system, 4=simdgroup
        auto decode_air_barrier_args = [&](mesa_scope default_scope,
                                           nir_variable_mode &out_modes,
                                           nir_memory_semantics &out_sem,
                                           mesa_scope &out_scope) {
            // mem_flags (arg 0)
            uint64_t mf = 0;
            if (!args.empty() && args[0].ssa && eval_const_u64(args[0].ssa, mf)) {
                unsigned m = 0u;
                if (mf & 1u)  m |= nir_var_mem_ssbo | nir_var_mem_global; // mem_device
                if (mf & 2u)  m |= nir_var_mem_shared;                    // mem_threadgroup
                if (mf & 4u)  m |= nir_var_image;                         // mem_texture
                if (mf & 8u)  m |= nir_var_mem_shared;                    // mem_threadgroup_imageblock
                if (mf & 16u) m |= nir_var_mem_shared | nir_var_mem_ssbo; // mem_object_data
                out_modes = static_cast<nir_variable_mode>(m);
            } else {
                out_modes = static_cast<nir_variable_mode>(
                    nir_var_mem_shared | nir_var_mem_ssbo | nir_var_mem_global | nir_var_image);
            }

            // mem_order & scope (3-arg: (flags, order, scope); legacy 2-arg: (flags, scope))
            uint64_t order_val = 5u; // default seq_cst
            uint64_t scope_val = 0xFFFFu;
            bool has_scope = false;
            if (args.size() >= 3) {
                if (args[1].ssa) {
                    uint64_t ov = 5u;
                    if (eval_const_u64(args[1].ssa, ov)) order_val = ov;
                }
                if (args[2].ssa) {
                    has_scope = eval_const_u64(args[2].ssa, scope_val);
                }
            } else if (args.size() == 2) {
                if (args[1].ssa) {
                    has_scope = eval_const_u64(args[1].ssa, scope_val);
                }
            }

            switch (order_val) {
                case 0u: out_sem = static_cast<nir_memory_semantics>(0); break;
                case 2u: out_sem = NIR_MEMORY_ACQUIRE; break;
                case 3u: out_sem = NIR_MEMORY_RELEASE; break;
                case 4u:
                case 5u:
                default: out_sem = NIR_MEMORY_ACQ_REL; break;
            }

            if (has_scope) {
                switch (scope_val) {
                    case 0u: out_scope = SCOPE_INVOCATION; break;
                    case 4u: out_scope = SCOPE_SUBGROUP; break;
                    case 1u: out_scope = SCOPE_WORKGROUP; break;
                    case 2u:
                    case 3u: out_scope = SCOPE_DEVICE; break;
                    default: out_scope = default_scope; break;
                }
            } else {
                out_scope = (out_modes & (nir_var_mem_ssbo | nir_var_mem_global | nir_var_image))
                                ? SCOPE_DEVICE
                                : default_scope;
            }
        };

        if (name == "air.wg.barrier" || name == "air.simdgroup.barrier") {
            struct _nir_barrier_indices idx{};
            const bool is_simd = (name == "air.simdgroup.barrier");
            if (is_simd) meta_.uses_subgroups = true;
            if (legacy_v34_mode()) {
                idx.execution_scope = is_simd ? SCOPE_SUBGROUP : SCOPE_WORKGROUP;
                idx.memory_scope = is_simd ? SCOPE_SUBGROUP : SCOPE_WORKGROUP;
                idx.memory_semantics = static_cast<nir_memory_semantics>(NIR_MEMORY_ACQ_REL);
                idx.memory_modes = static_cast<nir_variable_mode>(nir_var_mem_shared | nir_var_mem_ssbo | nir_var_image);
                _nir_build_barrier(&b_, idx);
                return true;
            }
            nir_variable_mode modes = static_cast<nir_variable_mode>(0);
            nir_memory_semantics sem = static_cast<nir_memory_semantics>(0);
            mesa_scope mscope = is_simd ? SCOPE_SUBGROUP : SCOPE_WORKGROUP;
            decode_air_barrier_args(is_simd ? SCOPE_SUBGROUP : SCOPE_WORKGROUP, modes, sem, mscope);
            idx.execution_scope = is_simd ? SCOPE_SUBGROUP : SCOPE_WORKGROUP;
            if (modes != 0 && sem != 0 && mscope > SCOPE_INVOCATION) {
                idx.memory_scope = (is_simd && simd32() && mscope < SCOPE_WORKGROUP)
                                       ? SCOPE_WORKGROUP
                                       : mscope;
                idx.memory_semantics = sem;
                idx.memory_modes = modes;
            } else {
                idx.memory_scope = SCOPE_NONE;
                idx.memory_semantics = static_cast<nir_memory_semantics>(0);
                idx.memory_modes = static_cast<nir_variable_mode>(0);
            }
            _nir_build_barrier(&b_, idx);
            return true;
        }

        // Visible function table lookup: ptr @air.get_function_pointer_visible_function_table(ptr %vft, i32 %idx)
        if (name == "air.get_function_pointer_visible_function_table") {
            if (args.size() >= 1 && args[0].is_ptr && args[0].ptr.kind == PtrKind::PredicatedOff) {
                out.is_ptr = true;
                out.ptr.kind = PtrKind::PredicatedOff;
                out.ptr.byte_offset = nir_imm_int(&b_, 0);
                return true;
            }
            if (args.size() < 2 || !args[0].is_ptr || args[0].ptr.kind != PtrKind::VisibleFuncTable || !args[1].ssa) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " invalid operands");
            }
            nir_def *vidx = as_u32(args[1].ssa);
            out.is_ptr = true;
            out.ptr.kind = PtrKind::VisibleFuncPtr;
            out.ptr.vft_location = args[0].ptr.vft_location;
            out.ptr.vft_index = vidx;
            out.ptr.byte_offset = vidx;
            return true;
        }

        // Null texture helpers: air.get_null_texture_* / air.is_null_texture_*
        if (starts_with(name, "air.get_null_texture_")) {
            out.is_ptr = true;
            out.ptr.kind = PtrKind::Texture;
            out.ptr.is_null_tex = true;
            out.ptr.null_tex_cond = nir_imm_true(&b_);
            out.ptr.byte_offset = nir_imm_int(&b_, 0);
            return true;
        }
        if (starts_with(name, "air.is_null_texture_")) {
            // B1-P0.4: Check null_tex_cond BEFORE recursing into Selected leaves so 3-way texture
            // PHIs (T0, T1, null) properly report true when null!
            // A texture argument the encoder left unbound is null too, which only its descriptor tells: an empty
            // slot has width 0 (Turnip's null image descriptor is all zeroes, tu_descriptor_set.cc write_image_descriptor).
            auto eval_tex_is_null = [&](auto &self, const PointerRef &tp) -> nir_def * {
                nir_def *known = tp.null_tex_cond;
                nir_def *slot = nullptr;
                if (tp.kind == PtrKind::Selected && tp.sel_cond && tp.sel_true && tp.sel_false) {
                    slot = nir_bcsel(&b_, tp.sel_cond, self(self, *tp.sel_true), self(self, *tp.sel_false));
                } else if (!tp.is_null_tex && (tp.kind == PtrKind::Texture || tp.kind == PtrKind::GlobalAddr)) {
                    slot = tex_slot_is_empty(name, tp);
                } else if (!known) {
                    known = nir_imm_bool(&b_, tp.is_null_tex || tp.kind == PtrKind::Invalid || tp.kind == PtrKind::PredicatedOff);
                }
                if (!known || !slot) return known ? known : slot;
                return nir_ior(&b_, known, slot);
            };
            if (!args.empty() && args[0].is_ptr) {
                out.ssa = eval_tex_is_null(eval_tex_is_null, args[0].ptr);
            } else {
                out.ssa = nir_imm_true(&b_);
            }
            return true;
        }

        // Render-target raster sample count query (MSL get_num_samples() -> air.get_num_samples{.i32,.i16})
        if (name == "air.get_num_samples.i32" || name == "air.get_num_samples.i16" ||
            name == "air.get_num_samples") {
            const uint32_t raw_ns = opts_.single_sample
                ? 1u
                : ((opts_.raster_sample_count > 1u)
                       ? opts_.raster_sample_count
                       : ((entry_.stage == AirStage::Fragment && opts_.local_size_override[0] > 1u)
                              ? opts_.local_size_override[0]
                              : 1u));
            const uint32_t ns = (raw_ns == 2u || raw_ns == 4u) ? raw_ns : 1u;
            out.ssa = (name == "air.get_num_samples.i16")
                ? nir_imm_intN_t(&b_, ns, 16)
                : nir_imm_int(&b_, static_cast<int>(ns));
            return true;
        }

        // Texture, depth-texture & image operations
        if (starts_with(name, "air.fence_texture_")) {
            struct _nir_barrier_indices idx{};
            idx.execution_scope = SCOPE_NONE;
            idx.memory_scope = SCOPE_DEVICE;
            idx.memory_semantics = static_cast<nir_memory_semantics>(NIR_MEMORY_ACQ_REL);
            idx.memory_modes = static_cast<nir_variable_mode>(nir_var_image | nir_var_mem_ssbo);
            _nir_build_barrier(&b_, idx);
            return true;
        }
        if (starts_with(name, "air.sample_texture_") || starts_with(name, "air.sample_depth_") ||
            starts_with(name, "air.sample_compare_") ||
            starts_with(name, "air.read_texture_") || starts_with(name, "air.read_depth_") ||
            starts_with(name, "air.block_read_texture_") ||
            starts_with(name, "air.write_texture_") ||
            starts_with(name, "air.atomic_fetch_") ||
            starts_with(name, "air.atomic_exchange_explicit_texture_") ||
            starts_with(name, "air.atomic_compare_exchange_weak_explicit_texture_") ||
            starts_with(name, "air.gather_") ||
            starts_with(name, "air.get_width_texture_") || starts_with(name, "air.get_width_depth_") ||
            starts_with(name, "air.get_height_texture_") || starts_with(name, "air.get_height_depth_") ||
            starts_with(name, "air.get_depth_texture_") ||
            starts_with(name, "air.get_array_size_texture_") || starts_with(name, "air.get_array_size_depth_") ||
            starts_with(name, "air.get_num_mip_levels_texture_") || starts_with(name, "air.get_num_mip_levels_depth_") ||
            starts_with(name, "air.get_num_samples_texture_") || starts_with(name, "air.get_num_samples_depth_") ||
            starts_with(name, "air.calculate_clamped_lod_") || starts_with(name, "air.calculate_unclamped_lod_")) {
            return lower_texture_call(name, inst, args, out);
        }

        // Conversions
        if (starts_with(name, "air.convert.") && !args.empty() && args[0].ssa) {
            nir_def *r = lower_air_convert(name, args[0].ssa);
            if (!r) return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "unsupported air.convert variant: " + name);
            out.ssa = r;
            return true;
        }

        // Pack / Unpack helpers (both air.unpack.unorm4x8.* and air.unpack.unorm.4x8.* spellings)
        if ((starts_with(name, "air.unpack.unorm.rgb10a2.") || starts_with(name, "air.unpack.unorm10a2.")) &&
            !args.empty() && args[0].ssa) {
            nir_def *u = as_u32(args[0].ssa);
            const uint32_t bs = (contains(name, "f16") && opts_.allow_fp16) ? 16u : 32u;
            nir_def *c0 = nir_fmul_imm(&b_, nir_u2f32(&b_, nir_iand_imm(&b_, u, 0x3FF)), 1.0 / 1023.0);
            nir_def *c1 = nir_fmul_imm(&b_, nir_u2f32(&b_, nir_iand_imm(&b_, nir_ushr_imm(&b_, u, 10), 0x3FF)), 1.0 / 1023.0);
            nir_def *c2 = nir_fmul_imm(&b_, nir_u2f32(&b_, nir_iand_imm(&b_, nir_ushr_imm(&b_, u, 20), 0x3FF)), 1.0 / 1023.0);
            nir_def *c3 = nir_fmul_imm(&b_, nir_u2f32(&b_, nir_ushr_imm(&b_, u, 30)), 1.0 / 3.0);
            nir_def *v = nir_vec4(&b_, c0, c1, c2, c3);
            out.ssa = (bs == 16) ? nir_f2f16(&b_, v) : v;
            return true;
        }
        if ((starts_with(name, "air.pack.unorm.rgb10a2.") || starts_with(name, "air.pack.unorm10a2.")) &&
            !args.empty() && args[0].ssa) {
            nir_def *v = args[0].ssa;
            if (v->bit_size == 16) v = nir_f2f32(&b_, v);
            nir_def *r = nir_f2u32(&b_, nir_fround_even(&b_, nir_fmul_imm(&b_, nir_fsat(&b_, nir_channel(&b_, v, 0)), 1023.0)));
            nir_def *g = nir_f2u32(&b_, nir_fround_even(&b_, nir_fmul_imm(&b_, nir_fsat(&b_, nir_channel(&b_, v, 1)), 1023.0)));
            nir_def *bl = nir_f2u32(&b_, nir_fround_even(&b_, nir_fmul_imm(&b_, nir_fsat(&b_, nir_channel(&b_, v, 2)), 1023.0)));
            nir_def *a = nir_f2u32(&b_, nir_fround_even(&b_, nir_fmul_imm(&b_, nir_fsat(&b_, nir_channel(&b_, v, 3)), 3.0)));
            out.ssa = nir_ior(&b_, nir_ior(&b_, r, nir_ishl_imm(&b_, g, 10)),
                              nir_ior(&b_, nir_ishl_imm(&b_, bl, 20), nir_ishl_imm(&b_, a, 30)));
            return true;
        }
        if ((starts_with(name, "air.unpack.unorm.4x8.") || starts_with(name, "air.unpack.unorm4x8.")) &&
            !args.empty() && args[0].ssa) {
            nir_def *v = nir_unpack_unorm_4x8(&b_, as_u32(args[0].ssa));
            out.ssa = (contains(name, "f16") && opts_.allow_fp16) ? nir_f2f16(&b_, v) : v;
            return true;
        }
        if ((starts_with(name, "air.pack.unorm.4x8.") || starts_with(name, "air.pack.unorm4x8.")) &&
            !args.empty() && args[0].ssa) {
            nir_def *v = args[0].ssa;
            if (v->bit_size == 16) v = nir_f2f32(&b_, v);
            out.ssa = nir_pack_unorm_4x8(&b_, v);
            return true;
        }
        if ((starts_with(name, "air.unpack.snorm.4x8.") || starts_with(name, "air.unpack.snorm4x8.")) &&
            !args.empty() && args[0].ssa) {
            nir_def *v = nir_unpack_snorm_4x8(&b_, as_u32(args[0].ssa));
            out.ssa = (contains(name, "f16") && opts_.allow_fp16) ? nir_f2f16(&b_, v) : v;
            return true;
        }
        if ((starts_with(name, "air.pack.snorm.4x8.") || starts_with(name, "air.pack.snorm4x8.")) &&
            !args.empty() && args[0].ssa) {
            nir_def *v = args[0].ssa;
            if (v->bit_size == 16) v = nir_f2f32(&b_, v);
            out.ssa = nir_pack_snorm_4x8(&b_, v);
            return true;
        }
        if ((starts_with(name, "air.unpack.unorm.2x16.") || starts_with(name, "air.unpack.unorm2x16.")) &&
            !args.empty() && args[0].ssa) {
            nir_def *v = nir_unpack_unorm_2x16(&b_, as_u32(args[0].ssa));
            out.ssa = (contains(name, "f16") && opts_.allow_fp16) ? nir_f2f16(&b_, v) : v;
            return true;
        }
        if ((starts_with(name, "air.pack.unorm.2x16.") || starts_with(name, "air.pack.unorm2x16.")) &&
            !args.empty() && args[0].ssa) {
            nir_def *v = args[0].ssa;
            if (v->bit_size == 16) v = nir_f2f32(&b_, v);
            out.ssa = nir_pack_unorm_2x16(&b_, v);
            return true;
        }
        if ((starts_with(name, "air.unpack.snorm.2x16.") || starts_with(name, "air.unpack.snorm2x16.")) &&
            !args.empty() && args[0].ssa) {
            nir_def *v = nir_unpack_snorm_2x16(&b_, as_u32(args[0].ssa));
            out.ssa = (contains(name, "f16") && opts_.allow_fp16) ? nir_f2f16(&b_, v) : v;
            return true;
        }
        if ((starts_with(name, "air.pack.snorm.2x16.") || starts_with(name, "air.pack.snorm2x16.")) &&
            !args.empty() && args[0].ssa) {
            nir_def *v = args[0].ssa;
            if (v->bit_size == 16) v = nir_f2f32(&b_, v);
            out.ssa = nir_pack_snorm_2x16(&b_, v);
            return true;
        }
        if ((starts_with(name, "air.pack.unorm.rgb565.") || starts_with(name, "air.pack.unorm565.")) &&
            !args.empty() && args[0].ssa) {
            nir_def *v = args[0].ssa;
            if (v->bit_size == 16) v = nir_f2f32(&b_, v);
            nir_def *r = nir_f2u32(&b_, nir_fround_even(&b_, nir_fmul_imm(&b_, nir_fsat(&b_, nir_channel(&b_, v, 0)), 31.0)));
            nir_def *g = nir_f2u32(&b_, nir_fround_even(&b_, nir_fmul_imm(&b_, nir_fsat(&b_, nir_channel(&b_, v, 1)), 63.0)));
            nir_def *bl = nir_f2u32(&b_, nir_fround_even(&b_, nir_fmul_imm(&b_, nir_fsat(&b_, nir_channel(&b_, v, 2)), 31.0)));
            nir_def *packed = nir_ior(&b_, r, nir_ior(&b_, nir_ishl_imm(&b_, g, 5), nir_ishl_imm(&b_, bl, 11)));
            uint32_t dnc = 1, dbs = 16; bool dfp = false;
            get_vec_info(inst.type_id, dnc, dbs, dfp);
            out.ssa = (dbs == 16) ? nir_u2u16(&b_, packed) : packed;
            return true;
        }
        if ((starts_with(name, "air.unpack.unorm.rgb565.") || starts_with(name, "air.unpack.unorm565.")) &&
            !args.empty() && args[0].ssa) {
            nir_def *u = as_u32(args[0].ssa);
            nir_def *r = nir_fmul_imm(&b_, nir_u2f32(&b_, nir_iand_imm(&b_, u, 0x1F)), 1.0 / 31.0);
            nir_def *g = nir_fmul_imm(&b_, nir_u2f32(&b_, nir_iand_imm(&b_, nir_ushr_imm(&b_, u, 5), 0x3F)), 1.0 / 63.0);
            nir_def *bl = nir_fmul_imm(&b_, nir_u2f32(&b_, nir_iand_imm(&b_, nir_ushr_imm(&b_, u, 11), 0x1F)), 1.0 / 31.0);
            nir_def *v = nir_vec3(&b_, r, g, bl);
            out.ssa = (contains(name, "f16") && opts_.allow_fp16) ? nir_f2f16(&b_, v) : v;
            return true;
        }

        // Memory fence & device-coherent load/store
        if (name == "air.atomic.fence") {
            if (legacy_v34_mode()) {
                struct _nir_barrier_indices idx{};
                idx.execution_scope = SCOPE_NONE;
                idx.memory_scope = SCOPE_DEVICE;
                idx.memory_semantics = static_cast<nir_memory_semantics>(NIR_MEMORY_ACQ_REL);
                idx.memory_modes = static_cast<nir_variable_mode>(nir_var_mem_ssbo | nir_var_mem_shared | nir_var_image);
                _nir_build_barrier(&b_, idx);
                return true;
            }
            nir_variable_mode modes = static_cast<nir_variable_mode>(0);
            nir_memory_semantics sem = static_cast<nir_memory_semantics>(0);
            mesa_scope mscope = SCOPE_DEVICE;
            decode_air_barrier_args(SCOPE_DEVICE, modes, sem, mscope);
            if (modes == 0 || sem == 0 || mscope <= SCOPE_INVOCATION) {
                return true; // mem_none / memory_order_relaxed / thread scope -> no-op
            }
            struct _nir_barrier_indices idx{};
            idx.execution_scope = SCOPE_NONE;
            idx.memory_scope = mscope;
            idx.memory_semantics = sem;
            idx.memory_modes = modes;
            _nir_build_barrier(&b_, idx);
            return true;
        }
        if (starts_with(name, "air.store.device_coherent.") && args.size() >= 2) {
            if (args[0].is_ptr) return lower_store(args[0].ptr, args[1], 4);
            if (args[1].is_ptr) return lower_store(args[1].ptr, args[0], 4);
            return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " missing pointer");
        }
        if (starts_with(name, "air.load.device_coherent.") && !args.empty() && args[0].is_ptr) {
            return lower_load(args[0].ptr, inst.type_id, 4, out);
        }
        if ((starts_with(name, "llvm.fshl.") || starts_with(name, "llvm.fshr.")) &&
            args.size() >= 3 && args[0].ssa && args[1].ssa && args[2].ssa) {
            const bool is_left = starts_with(name, "llvm.fshl.");
            nir_def *a = args[0].ssa;
            nir_def *bv = args[1].ssa;
            const uint32_t w = a->bit_size;
            nir_def *s = nir_iand_imm(&b_, args[2].ssa, static_cast<int64_t>(w - 1u));
            nir_def *inv_s = nir_isub(&b_, nir_imm_intN_t(&b_, w, s->bit_size), s);
            nir_def *s32 = as_u32(s);
            nir_def *inv32 = as_u32(inv_s);
            nir_def *shifted = is_left
                                   ? nir_ior(&b_, nir_ishl(&b_, a, s32), nir_ushr(&b_, bv, inv32))
                                   : nir_ior(&b_, nir_ishl(&b_, a, inv32), nir_ushr(&b_, bv, s32));
            out.ssa = nir_bcsel(&b_, nir_ieq_imm(&b_, s, 0), is_left ? a : bv, shifted);
            return true;
        }

        // Atomics: air.atomic.global.<op>.* / air.atomic.local.<op>.*
        if (starts_with(name, "air.atomic.global.") || starts_with(name, "air.atomic.local.")) {
            const bool is_local = starts_with(name, "air.atomic.local.");
            if (args.empty() || !args[0].is_ptr) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " missing pointer");
            }
            const PointerRef &ptr = args[0].ptr;
            if (contains(name, ".load.")) {
                return lower_load(ptr, inst.type_id, 4, out);
            }
            if (contains(name, ".store.") && args.size() >= 2) {
                return lower_store(ptr, args[1], 4);
            }
            if (contains(name, ".cmpxchg.") && args.size() >= 3 && args[2].ssa) {
                if (args[1].ssa) {
                    nir_def *old = nullptr;
                    if (!lower_atomic_cmpxchg(ptr, args[1].ssa, args[2].ssa, is_local, old)) return false;
                    out.ssa = old;
                    return true;
                }
                if (args[1].is_ptr) {
                    // Apple AIR atomic_compare_exchange_weak_explicit:
                    //   iN @air.atomic.{global,local}.cmpxchg.weak.iN(
                    //       ptr atomic_obj, ptr expected_ptr, iN desired, ...)
                    // Loads *expected_ptr, runs atomic cmpxchg(obj, expected, desired) -> old,
                    // writes old back to *expected_ptr (no-op on success since old == expected;
                    // updates *expected_ptr on failure), and returns old (or i1 ok if i1).
                    const uint32_t val_tid = args[2].type_id;
                    const uint32_t align = (args[2].ssa->bit_size == 64u) ? 8u : 4u;
                    AirVal exp_val;
                    if (!lower_load(args[1].ptr, val_tid, align, exp_val) || !exp_val.ssa) {
                        return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                                    name + " failed to load expected pointer");
                    }
                    nir_def *old = nullptr;
                    if (!lower_atomic_cmpxchg(ptr, exp_val.ssa, args[2].ssa, is_local, old)) return false;
                    AirVal old_val;
                    old_val.type_id = val_tid;
                    old_val.ssa = old;
                    if (!lower_store(args[1].ptr, old_val, align)) return false;
                    const bool ret_i1 = (inst.type_id < cur_mod_->types.size() &&
                                         cur_mod_->types[inst.type_id].kind == TypeKind::Integer &&
                                         cur_mod_->types[inst.type_id].bit_width == 1u);
                    out.ssa = ret_i1 ? nir_ieq(&b_, old, exp_val.ssa) : old;
                    return true;
                }
            }
            if (args.size() >= 2 && args[1].ssa) {
                const bool is_fp = contains(name, ".f32") || contains(name, ".f16");
                const bool is_s = contains(name, ".s.");
                nir_def *val = args[1].ssa;
                std::string op_str;
                if (contains(name, ".add.")) op_str = "add";
                else if (contains(name, ".sub.")) { op_str = "add"; val = is_fp ? nir_fneg(&b_, val) : nir_ineg(&b_, val); }
                else if (contains(name, ".xchg.") || contains(name, ".exchange.")) op_str = "xchg";
                else if (contains(name, ".and.")) op_str = "and";
                else if (contains(name, ".or."))  op_str = "or";
                else if (contains(name, ".xor.")) op_str = "xor";
                else if (contains(name, ".min.")) op_str = "min";
                else if (contains(name, ".max.")) op_str = "max";
                else return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "unsupported atomic intrinsic: " + name);
                const nir_atomic_op aop = map_atomic_op(op_str, is_s, is_fp);
                nir_def *old = nullptr;
                if (!lower_atomic_rmw(ptr, aop, val, is_local, old)) return false;
                out.ssa = old;
                return true;
            }
        }

        // Normalize air.fast_<op> -> air.<op> for math intrinsics without heap copies on the common path,
        // and allow NIR fast-math algebraic transforms for explicit fast:: calls.
        std::string normalized;
        const bool is_fast_op = starts_with(name, "air.fast_");
        struct FpMathCtrlScope {
            nir_builder &b;
            uint32_t saved;
            ~FpMathCtrlScope() { b.fp_math_ctrl = saved; }
        } fp_ctrl_scope{b_, b_.fp_math_ctrl};
        if (is_fast_op) {
            normalized.reserve(name.size() - 5);
            normalized.assign("air.").append(name, 9, std::string::npos);
            b_.fp_math_ctrl = nir_fp_fast_math;
        }
        const std::string &op = normalized.empty() ? name : normalized;

        // Math & ALU intrinsics (preserves native FP16 bit_size=16 directly!)
        auto a0 = [&]() -> nir_def * { return (!args.empty() && args[0].ssa) ? args[0].ssa : nullptr; };
        auto a1 = [&]() -> nir_def * { return (args.size() >= 2 && args[1].ssa) ? args[1].ssa : nullptr; };
        auto a2 = [&]() -> nir_def * { return (args.size() >= 3 && args[2].ssa) ? args[2].ssa : nullptr; };
        auto a3 = [&]() -> nir_def * { return (args.size() >= 4 && args[3].ssa) ? args[3].ssa : nullptr; };

        if ((starts_with(name, "air.fast_fma.") || starts_with(name, "llvm.fmuladd.") ||
             starts_with(name, "air.mad.") || starts_with(name, "air.fast_mad.")) && a0() && a1() && a2()) {
            // Fast/contractable MAD -> native A740 hardware mad.f16 / mad.f32!
            out.ssa = nir_fmad(&b_, a0(), a1(), a2());
            return true;
        }
        if ((starts_with(name, "air.fma.") || starts_with(name, "llvm.fma.")) && a0() && a1() && a2()) {
            // Match Mesa SPIR-V GLSLstd450Fma (vtn_glsl450.c:172): emit nir_ffma_weak so backends with
            // hardware ffma emit fused FMA, while Adreno 740 (has_fmad, !has_ffma) lowers cleanly to
            // hardware mad.f16 / mad.f32 without hitting unsupported nir_op_ffma!
            out.ssa = nir_ffma_weak(&b_, a0(), a1(), a2());
            return true;
        }
        if (starts_with(op, "air.saturate.") && a0()) {
            out.ssa = nir_fsat(&b_, a0());
            return true;
        }
        if ((starts_with(op, "air.fabs.") || starts_with(op, "llvm.fabs.")) && a0()) {
            out.ssa = nir_fabs(&b_, a0());
            return true;
        }
        if ((starts_with(op, "air.copysign.") || starts_with(op, "llvm.copysign.")) && a0() && a1()) {
            nir_def *x = a0(), *y = a1();
            const uint32_t bs = x->bit_size;
            nir_def *sign_mask = (bs == 16u) ? nir_imm_intN_t(&b_, 0x8000u, 16)
                               : (bs == 64u) ? nir_imm_int64(&b_, static_cast<int64_t>(0x8000000000000000ULL))
                                             : nir_imm_int(&b_, static_cast<int>(0x80000000u));
            out.ssa = nir_ior(&b_, nir_iand(&b_, x, nir_inot(&b_, sign_mask)), nir_iand(&b_, y, sign_mask));
            return true;
        }
        if (starts_with(op, "air.fdim.") && a0() && a1()) {
            nir_def *x = a0(), *y = a1();
            const uint32_t bs = x->bit_size;
            nir_def *zero = nir_imm_floatN_t(&b_, 0.0, bs);
            nir_def *either_nan = nir_ior(&b_, nir_fneu(&b_, x, x), nir_fneu(&b_, y, y));
            nir_def *nan_v = nir_imm_floatN_t(&b_, std::numeric_limits<double>::quiet_NaN(), bs);
            out.ssa = nir_bcsel(&b_, either_nan, nan_v,
                                nir_bcsel(&b_, nir_flt(&b_, y, x), nir_fsub(&b_, x, y), zero));
            return true;
        }
        if ((starts_with(op, "air.fmax.") || starts_with(op, "llvm.maxnum.")) && a0() && a1()) {
            out.ssa = nir_fmax(&b_, a0(), a1());
            return true;
        }
        if ((starts_with(op, "air.fmin.") || starts_with(op, "llvm.minnum.")) && a0() && a1()) {
            out.ssa = nir_fmin(&b_, a0(), a1());
            return true;
        }
        if (starts_with(op, "llvm.maximum.") && a0() && a1()) {
            nir_def *x = a0(), *y = a1();
            nir_def *x_nan = nir_fneu(&b_, x, x);
            nir_def *y_nan = nir_fneu(&b_, y, y);
            out.ssa = nir_bcsel(&b_, x_nan, x, nir_bcsel(&b_, y_nan, y, nir_fmax(&b_, x, y)));
            return true;
        }
        if (starts_with(op, "llvm.minimum.") && a0() && a1()) {
            nir_def *x = a0(), *y = a1();
            nir_def *x_nan = nir_fneu(&b_, x, x);
            nir_def *y_nan = nir_fneu(&b_, y, y);
            out.ssa = nir_bcsel(&b_, x_nan, x, nir_bcsel(&b_, y_nan, y, nir_fmin(&b_, x, y)));
            return true;
        }
        if (starts_with(op, "air.fmax3.") && a0() && a1() && a2()) {
            out.ssa = nir_fmax(&b_, nir_fmax(&b_, a0(), a1()), a2());
            return true;
        }
        if (starts_with(op, "air.fmin3.") && a0() && a1() && a2()) {
            out.ssa = nir_fmin(&b_, nir_fmin(&b_, a0(), a1()), a2());
            return true;
        }
        if (starts_with(op, "air.fmedian3.") && a0() && a1() && a2()) {
            nir_def *a = a0(), *b = a1(), *c = a2();
            out.ssa = nir_fmax(&b_, nir_fmin(&b_, a, b), nir_fmin(&b_, nir_fmax(&b_, a, b), c));
            return true;
        }
        if (starts_with(op, "air.median3.") && a0() && a1() && a2()) {
            nir_def *a = a0(), *b = a1(), *c = a2();
            if (contains(op, ".s.")) {
                out.ssa = nir_imax(&b_, nir_imin(&b_, a, b), nir_imin(&b_, nir_imax(&b_, a, b), c));
                return true;
            }
            if (contains(op, ".u.")) {
                out.ssa = nir_umax(&b_, nir_umin(&b_, a, b), nir_umin(&b_, nir_umax(&b_, a, b), c));
                return true;
            }
        }
        if (starts_with(op, "air.min3.") && a0() && a1() && a2()) {
            if (contains(op, ".s.")) {
                out.ssa = nir_imin(&b_, nir_imin(&b_, a0(), a1()), a2());
                return true;
            }
            if (contains(op, ".u.")) {
                out.ssa = nir_umin(&b_, nir_umin(&b_, a0(), a1()), a2());
                return true;
            }
        }
        if (starts_with(op, "air.max3.") && a0() && a1() && a2()) {
            if (contains(op, ".s.")) {
                out.ssa = nir_imax(&b_, nir_imax(&b_, a0(), a1()), a2());
                return true;
            }
            if (contains(op, ".u.")) {
                out.ssa = nir_umax(&b_, nir_umax(&b_, a0(), a1()), a2());
                return true;
            }
        }
        if (starts_with(op, "air.clamp.") && a0() && a1() && a2()) {
            if (contains(op, ".s.")) out.ssa = nir_imin(&b_, nir_imax(&b_, a0(), a1()), a2());
            else if (contains(op, ".u.")) out.ssa = nir_umin(&b_, nir_umax(&b_, a0(), a1()), a2());
            else out.ssa = nir_fclamp(&b_, a0(), a1(), a2());
            return true;
        }
        if (starts_with(op, "air.mix.") && a0() && a1() && a2()) {
            out.ssa = nir_flrp(&b_, a0(), a1(), a2());
            return true;
        }
        if (starts_with(op, "air.dot.") && a0() && a1()) {
            out.ssa = nir_fdot(&b_, a0(), a1());
            return true;
        }
        if (starts_with(op, "air.cross.") && a0() && a1()) {
            nir_def *x = a0(), *y = a1();
            nir_def *c0 = nir_fsub(&b_, nir_fmul(&b_, nir_channel(&b_, x, 1), nir_channel(&b_, y, 2)),
                                        nir_fmul(&b_, nir_channel(&b_, x, 2), nir_channel(&b_, y, 1)));
            nir_def *c1 = nir_fsub(&b_, nir_fmul(&b_, nir_channel(&b_, x, 2), nir_channel(&b_, y, 0)),
                                        nir_fmul(&b_, nir_channel(&b_, x, 0), nir_channel(&b_, y, 2)));
            nir_def *c2 = nir_fsub(&b_, nir_fmul(&b_, nir_channel(&b_, x, 0), nir_channel(&b_, y, 1)),
                                        nir_fmul(&b_, nir_channel(&b_, x, 1), nir_channel(&b_, y, 0)));
            out.ssa = nir_vec3(&b_, c0, c1, c2);
            return true;
        }
        if (starts_with(op, "air.length.") && a0()) {
            out.ssa = (a0()->num_components == 1) ? nir_fabs(&b_, a0()) : nir_fsqrt(&b_, nir_fdot(&b_, a0(), a0()));
            return true;
        }
        if (starts_with(op, "air.distance.") && a0() && a1()) {
            nir_def *d = nir_fsub(&b_, a0(), a1());
            out.ssa = (d->num_components == 1) ? nir_fabs(&b_, d) : nir_fsqrt(&b_, nir_fdot(&b_, d, d));
            return true;
        }
        if (starts_with(op, "air.normalize.") && a0()) {
            nir_def *inv_len = nir_frsq(&b_, nir_fdot(&b_, a0(), a0()));
            out.ssa = nir_fmul(&b_, a0(), inv_len);
            return true;
        }
        if (starts_with(op, "air.sign.") && a0()) {
            out.ssa = nir_fsign(&b_, a0());
            return true;
        }
        if ((starts_with(op, "air.sqrt.") || starts_with(op, "llvm.sqrt.")) && a0()) {
            out.ssa = nir_fsqrt(&b_, a0());
            return true;
        }
        if (starts_with(op, "air.rsqrt.") && a0()) {
            out.ssa = nir_frsq(&b_, a0());
            return true;
        }
        if (starts_with(op, "air.rcp.") && a0()) {
            out.ssa = nir_frcp(&b_, a0());
            return true;
        }
        if ((starts_with(op, "air.floor.") || starts_with(op, "llvm.floor.")) && a0()) {
            out.ssa = nir_ffloor(&b_, a0());
            return true;
        }
        if ((starts_with(op, "air.ceil.") || starts_with(op, "llvm.ceil.")) && a0()) {
            out.ssa = nir_fceil(&b_, a0());
            return true;
        }
        if ((starts_with(op, "air.trunc.") || starts_with(op, "llvm.trunc.")) && a0()) {
            out.ssa = nir_ftrunc(&b_, a0());
            return true;
        }
        if ((starts_with(op, "air.rint.") || starts_with(op, "air.round.") ||
             starts_with(op, "llvm.rint.") || starts_with(op, "llvm.roundeven.")) && a0()) {
            out.ssa = nir_fround_even(&b_, a0());
            return true;
        }
        if (starts_with(op, "air.fract.") && a0()) {
            // MSL fract(x) = min(x - floor(x), nextafter(1.0, 0.0)), preserving NaN and -0.0.
            nir_def *x = a0();
            const uint32_t bs = x->bit_size;
            nir_def *f = nir_ffract(&b_, x);
            const double cap_v = (bs == 16u) ? 0.99951171875
                               : (bs == 64u) ? 0.99999999999999989
                                             : 0.99999994039535522;
            nir_def *cap = nir_imm_floatN_t(&b_, cap_v, bs);
            out.ssa = nir_bcsel(&b_, nir_flt(&b_, cap, f), cap, f);
            return true;
        }
        if ((starts_with(op, "air.sin.") || starts_with(op, "llvm.sin.")) && a0()) {
            out.ssa = nir_fsin(&b_, a0());
            return true;
        }
        if ((starts_with(op, "air.cos.") || starts_with(op, "llvm.cos.")) && a0()) {
            out.ssa = nir_fcos(&b_, a0());
            return true;
        }
        if (starts_with(op, "air.tan.") && a0()) {
            out.ssa = nir_fdiv(&b_, nir_fsin(&b_, a0()), nir_fcos(&b_, a0()));
            return true;
        }
        // Helper for pi-scaled trigonometry: reduce x mod 2 into [-1, 1] in FP32 so half inputs
        // never lose precision or overflow when multiplying by pi.
        auto scaled_pi_rad32 = [&](nir_def *x) -> nir_def * {
            nir_def *x32 = (x->bit_size == 16) ? nir_f2f32(&b_, x) : x;
            nir_def *x_red = nir_fsub(&b_, x32,
                                      nir_fmul_imm(&b_, nir_fround_even(&b_, nir_fmul_imm(&b_, x32, 0.5)), 2.0));
            return nir_fmul_imm(&b_, x_red, 3.14159265358979323846);
        };
        if (starts_with(op, "air.sinpi.") && a0()) {
            nir_def *x = a0();
            nir_def *s32 = nir_fsin(&b_, scaled_pi_rad32(x));
            out.ssa = (x->bit_size == 16) ? nir_f2f16(&b_, s32) : s32;
            return true;
        }
        if (starts_with(op, "air.cospi.") && a0()) {
            nir_def *x = a0();
            nir_def *c32 = nir_fcos(&b_, scaled_pi_rad32(x));
            out.ssa = (x->bit_size == 16) ? nir_f2f16(&b_, c32) : c32;
            return true;
        }
        if (starts_with(op, "air.tanpi.") && a0()) {
            nir_def *x = a0();
            nir_def *x32 = (x->bit_size == 16) ? nir_f2f32(&b_, x) : x;
            const uint32_t wbs = x32->bit_size;
            // tanpi(x) has period 1: reduce into [-0.5, 0.5] via round-to-nearest-even so integer
            // inputs give exact 0.0 and half-integers n+0.5 map to exact signed +-Inf poles.
            nir_def *x_red = nir_fsub(&b_, x32, nir_fround_even(&b_, x32));
            nir_def *rad = nir_fmul_imm(&b_, x_red, 3.14159265358979323846);
            nir_def *s32 = nir_fsin(&b_, rad);
            nir_def *at_pole = nir_feq(&b_, nir_fabs(&b_, x_red), nir_imm_floatN_t(&b_, 0.5, wbs));
            nir_def *c32 = nir_bcsel(&b_, at_pole, nir_imm_floatN_t(&b_, 0.0, wbs), nir_fcos(&b_, rad));
            nir_def *t32 = nir_fdiv(&b_, s32, c32);
            out.ssa = (x->bit_size == 16) ? nir_f2f16(&b_, t32) : t32;
            return true;
        }
        if ((starts_with(op, "air.sincos.") || starts_with(op, "air.sincospi.")) && a0()) {
            nir_def *x = a0();
            const bool is_pi = starts_with(op, "air.sincospi.");
            nir_def *sv = nullptr;
            nir_def *cv = nullptr;
            if (is_pi) {
                nir_def *rad = scaled_pi_rad32(x);
                nir_def *s32 = nir_fsin(&b_, rad);
                nir_def *c32 = nir_fcos(&b_, rad);
                sv = (x->bit_size == 16) ? nir_f2f16(&b_, s32) : s32;
                cv = (x->bit_size == 16) ? nir_f2f16(&b_, c32) : c32;
            } else {
                sv = nir_fsin(&b_, x);
                cv = nir_fcos(&b_, x);
            }
            if (args.size() >= 2 && args[1].is_ptr) {
                AirVal cos_val;
                cos_val.type_id = args[0].type_id;
                cos_val.ssa = cv;
                const uint32_t align = std::max(1u, (x->bit_size / 8u) * x->num_components);
                if (!lower_store(args[1].ptr, cos_val, align)) return false;
                out.ssa = sv;
                return true;
            }
            if (inst.type_id < cur_mod_->types.size() &&
                cur_mod_->types[inst.type_id].kind == TypeKind::Struct &&
                cur_mod_->types[inst.type_id].fields.size() >= 2) {
                out.is_agg = true;
                AirVal f0, f1;
                f0.type_id = cur_mod_->types[inst.type_id].fields[0]; f0.ssa = sv;
                f1.type_id = cur_mod_->types[inst.type_id].fields[1]; f1.ssa = cv;
                out.agg = {f0, f1};
                return true;
            }
            out.ssa = sv;
            return true;
        }
        if (starts_with(op, "air.modf.") && a0()) {
            nir_def *x = a0();
            const uint32_t bs = x->bit_size;
            nir_def *intpart = nir_ftrunc(&b_, x);
            nir_def *inf_bits = (bs == 16) ? nir_imm_intN_t(&b_, 0x7C00u, 16)
                                           : nir_imm_int(&b_, 0x7F800000);
            nir_def *sign_mask = (bs == 16) ? nir_imm_intN_t(&b_, 0x8000u, 16)
                                            : nir_imm_int(&b_, static_cast<int>(0x80000000u));
            nir_def *signed_zero = nir_iand(&b_, x, sign_mask);
            nir_def *is_inf = nir_feq(&b_, nir_fabs(&b_, x), inf_bits);
            nir_def *fracpart = nir_bcsel(&b_, is_inf, signed_zero, nir_fsub(&b_, x, intpart));
            if (args.size() >= 2 && args[1].is_ptr) {
                AirVal iv;
                iv.type_id = args[0].type_id;
                iv.ssa = intpart;
                const uint32_t align = std::max(1u, (bs / 8u) * x->num_components);
                if (!lower_store(args[1].ptr, iv, align)) return false;
                out.ssa = fracpart;
                return true;
            }
            if (inst.type_id < cur_mod_->types.size() &&
                cur_mod_->types[inst.type_id].kind == TypeKind::Struct &&
                cur_mod_->types[inst.type_id].fields.size() >= 2) {
                out.is_agg = true;
                AirVal f0, f1;
                f0.type_id = cur_mod_->types[inst.type_id].fields[0]; f0.ssa = fracpart;
                f1.type_id = cur_mod_->types[inst.type_id].fields[1]; f1.ssa = intpart;
                out.agg = {f0, f1};
                return true;
            }
            out.ssa = fracpart;
            return true;
        }
        if ((starts_with(op, "air.exp2.") || starts_with(op, "llvm.exp2.")) && a0()) {
            out.ssa = nir_fexp2(&b_, a0());
            return true;
        }
        if ((starts_with(op, "air.exp.") || starts_with(op, "llvm.exp.")) && a0()) {
            out.ssa = nir_fexp2(&b_, nir_fmul_imm(&b_, a0(), 1.4426950408889634));
            return true;
        }
        if (starts_with(op, "air.exp10.") && a0()) {
            out.ssa = nir_fexp2(&b_, nir_fmul_imm(&b_, a0(), 3.3219280948873623));
            return true;
        }
        if ((starts_with(op, "air.log2.") || starts_with(op, "llvm.log2.")) && a0()) {
            out.ssa = nir_flog2(&b_, a0());
            return true;
        }
        if ((starts_with(op, "air.log.") || starts_with(op, "llvm.log.")) && a0()) {
            out.ssa = nir_fmul_imm(&b_, nir_flog2(&b_, a0()), 0.6931471805599453);
            return true;
        }
        if (starts_with(op, "air.log10.") && a0()) {
            out.ssa = nir_fmul_imm(&b_, nir_flog2(&b_, a0()), 0.3010299956639812);
            return true;
        }
        if ((starts_with(op, "air.powr.") || starts_with(op, "air.native_powr.")) && a0() && a1()) {
            out.ssa = nir_fexp2(&b_, nir_fmul(&b_, a1(), nir_flog2(&b_, a0())));
            return true;
        }
        if ((starts_with(op, "air.pow.") || starts_with(op, "llvm.pow.")) && a0() && a1()) {
            nir_def *x = a0(), *y = a1();
            const uint32_t bs = x->bit_size;
            // Exact direct multiplication for small constant integer exponents (2,3,4,5,6,8):
            // preserves exact IEEE sign for negative bases without fabs/flt/bcsel guards or EFU.
            if ((bs == 16 || bs == 32) && y->bit_size == bs &&
                nir_def_instr(y)->type == nir_instr_type_load_const) {
                nir_load_const_instr *lc = nir_instr_as_load_const(nir_def_instr(y));
                const double yv = nir_const_value_as_float(lc->value[0], bs);
                bool all_same = true;
                for (unsigned c = 1; c < y->num_components; ++c) {
                    if (nir_const_value_as_float(lc->value[c], bs) != yv) {
                        all_same = false;
                        break;
                    }
                }
                if (all_same) {
                    if (yv == 2.0) {
                        out.ssa = nir_fmul(&b_, x, x);
                        return true;
                    }
                    if (yv == 3.0) {
                        out.ssa = nir_fmul(&b_, nir_fmul(&b_, x, x), x);
                        return true;
                    }
                    if (yv == 4.0) {
                        nir_def *x2 = nir_fmul(&b_, x, x);
                        out.ssa = nir_fmul(&b_, x2, x2);
                        return true;
                    }
                    if (yv == 5.0) {
                        nir_def *x2 = nir_fmul(&b_, x, x);
                        nir_def *x4 = nir_fmul(&b_, x2, x2);
                        out.ssa = nir_fmul(&b_, x4, x);
                        return true;
                    }
                    if (yv == 6.0) {
                        nir_def *x2 = nir_fmul(&b_, x, x);
                        out.ssa = nir_fmul(&b_, nir_fmul(&b_, x2, x2), x2);
                        return true;
                    }
                    if (yv == 8.0) {
                        nir_def *x2 = nir_fmul(&b_, x, x);
                        nir_def *x4 = nir_fmul(&b_, x2, x2);
                        out.ssa = nir_fmul(&b_, x4, x4);
                        return true;
                    }
                }
            }
            if (is_fast_op) {
                // MSL fast::pow(x, y) is defined as powr(x, y) (undefined for x < 0),
                // avoiding the 10-op IEEE negative-base/odd-integer/y==0 guard chain.
                out.ssa = nir_fexp2(&b_, nir_fmul(&b_, y, nir_flog2(&b_, x)));
                return true;
            }
            nir_def *mag = nir_fexp2(&b_, nir_fmul(&b_, y, nir_flog2(&b_, nir_fabs(&b_, x))));
            nir_def *is_neg = nir_flt(&b_, x, nir_imm_floatN_t(&b_, 0.0, bs));
            nir_def *is_int = nir_feq(&b_, y, nir_ftrunc(&b_, y));
            nir_def *half_y = nir_fmul(&b_, y, nir_imm_floatN_t(&b_, 0.5, bs));
            nir_def *is_odd = nir_fneu(&b_, half_y, nir_ftrunc(&b_, half_y));
            nir_def *nan_v = nir_imm_floatN_t(&b_, std::numeric_limits<double>::quiet_NaN(), bs);
            nir_def *neg_res = nir_bcsel(&b_, is_int, nir_bcsel(&b_, is_odd, nir_fneg(&b_, mag), mag), nan_v);
            out.ssa = nir_bcsel(&b_, is_neg, neg_res, mag);
            return true;
        }
        if (starts_with(op, "air.fmod.") && a0() && a1()) {
            out.ssa = nir_frem(&b_, a0(), a1());
            return true;
        }
        if (starts_with(op, "air.step.") && a0() && a1()) {
            const uint32_t bs = a0()->bit_size;
            out.ssa = nir_bcsel(&b_, nir_flt(&b_, a1(), a0()),
                                nir_imm_floatN_t(&b_, 0.0, bs), nir_imm_floatN_t(&b_, 1.0, bs));
            return true;
        }
        if (starts_with(op, "air.smoothstep.") && a0() && a1() && a2()) {
            const uint32_t bs = a0()->bit_size;
            nir_def *t = nir_fsat(&b_, nir_fdiv(&b_, nir_fsub(&b_, a2(), a0()), nir_fsub(&b_, a1(), a0())));
            nir_def *t2 = nir_fmul(&b_, t, t);
            nir_def *f = nir_fsub(&b_, nir_imm_floatN_t(&b_, 3.0, bs),
                                  nir_fmul(&b_, nir_imm_floatN_t(&b_, 2.0, bs), t));
            out.ssa = nir_fmul(&b_, t2, f);
            return true;
        }
        if (starts_with(op, "air.isnan.") && a0()) {
            out.ssa = nir_fneu(&b_, a0(), a0());
            return true;
        }
        if (starts_with(op, "air.isinf.") && a0()) {
            const uint32_t bs = a0()->bit_size;
            nir_def *inf = (bs == 16) ? nir_imm_intN_t(&b_, 0x7C00u, 16)
                                      : nir_imm_int(&b_, 0x7F800000);
            out.ssa = nir_feq(&b_, nir_fabs(&b_, a0()), inf);
            return true;
        }
        if (starts_with(op, "air.isfinite.") && a0()) {
            const uint32_t bs = a0()->bit_size;
            nir_def *inf = (bs == 16) ? nir_imm_intN_t(&b_, 0x7C00u, 16)
                                      : nir_imm_int(&b_, 0x7F800000);
            out.ssa = nir_flt(&b_, nir_fabs(&b_, a0()), inf);
            return true;
        }
        // Integer min/max/abs/bitops
        if ((starts_with(op, "air.max.s.") || starts_with(op, "llvm.smax.")) && a0() && a1()) {
            out.ssa = nir_imax(&b_, a0(), a1()); return true;
        }
        if ((starts_with(op, "air.max.u.") || starts_with(op, "llvm.umax.")) && a0() && a1()) {
            out.ssa = nir_umax(&b_, a0(), a1()); return true;
        }
        if ((starts_with(op, "air.min.s.") || starts_with(op, "llvm.smin.")) && a0() && a1()) {
            out.ssa = nir_imin(&b_, a0(), a1()); return true;
        }
        if ((starts_with(op, "air.min.u.") || starts_with(op, "llvm.umin.")) && a0() && a1()) {
            out.ssa = nir_umin(&b_, a0(), a1()); return true;
        }
        if ((starts_with(op, "air.abs.s.") || starts_with(op, "llvm.abs.")) && a0()) {
            out.ssa = nir_iabs(&b_, a0()); return true;
        }
        if (starts_with(op, "air.abs.u.") && a0()) {
            out.ssa = a0(); return true;
        }
        if (starts_with(op, "air.abs_diff.s.") && a0() && a1()) {
            // Two's-complement modulo-2^N (imax(a,b) - imin(a,b)) yields exact unsigned |a - b| in [0, 2^N - 1].
            out.ssa = nir_isub(&b_, nir_imax(&b_, a0(), a1()), nir_imin(&b_, a0(), a1()));
            return true;
        }
        if (starts_with(op, "air.abs_diff.u.") && a0() && a1()) {
            out.ssa = nir_isub(&b_, nir_umax(&b_, a0(), a1()), nir_umin(&b_, a0(), a1()));
            return true;
        }
        // Halving add / rounding halving add (overflow-free exact 2's-complement identities)
        if ((starts_with(op, "air.hadd.u.") || starts_with(op, "air.hadd.s.")) && a0() && a1()) {
            nir_def *a = a0(), *bv = a1();
            nir_def *xr = nir_ixor(&b_, a, bv);
            nir_def *half_xr = starts_with(op, "air.hadd.s.") ? nir_ishr_imm(&b_, xr, 1) : nir_ushr_imm(&b_, xr, 1);
            out.ssa = nir_iadd(&b_, nir_iand(&b_, a, bv), half_xr);
            return true;
        }
        if ((starts_with(op, "air.rhadd.u.") || starts_with(op, "air.rhadd.s.")) && a0() && a1()) {
            nir_def *a = a0(), *bv = a1();
            nir_def *xr = nir_ixor(&b_, a, bv);
            nir_def *half_xr = starts_with(op, "air.rhadd.s.") ? nir_ishr_imm(&b_, xr, 1) : nir_ushr_imm(&b_, xr, 1);
            out.ssa = nir_isub(&b_, nir_ior(&b_, a, bv), half_xr);
            return true;
        }
        // Saturating integer add / sub (LLVM + AIR)
        if ((starts_with(op, "llvm.usub.sat.") || starts_with(op, "air.subsat.u.")) && a0() && a1()) {
            out.ssa = nir_isub(&b_, nir_umax(&b_, a0(), a1()), a1());
            return true;
        }
        if ((starts_with(op, "llvm.uadd.sat.") || starts_with(op, "air.addsat.u.")) && a0() && a1()) {
            nir_def *a = a0(), *bv = a1();
            nir_def *sum = nir_iadd(&b_, a, bv);
            nir_def *all_ones = nir_imm_intN_t(&b_, ~uint64_t(0), a->bit_size);
            out.ssa = nir_bcsel(&b_, nir_ult(&b_, sum, a), all_ones, sum);
            return true;
        }
        if ((starts_with(op, "llvm.sadd.sat.") || starts_with(op, "air.addsat.s.")) && a0() && a1()) {
            nir_def *a = a0(), *bv = a1();
            const unsigned bs = a->bit_size;
            nir_def *sum = nir_iadd(&b_, a, bv);
            nir_def *smin = nir_imm_intN_t(&b_, uint64_t(1) << (bs - 1u), bs);
            nir_def *smax = nir_imm_intN_t(&b_, (uint64_t(1) << (bs - 1u)) - 1u, bs);
            nir_def *same_sign = nir_ige_imm(&b_, nir_ixor(&b_, a, bv), 0);
            nir_def *diff_sum = nir_ilt_imm(&b_, nir_ixor(&b_, a, sum), 0);
            nir_def *ovf = nir_iand(&b_, same_sign, diff_sum);
            nir_def *sat = nir_bcsel(&b_, nir_ilt_imm(&b_, a, 0), smin, smax);
            out.ssa = nir_bcsel(&b_, ovf, sat, sum);
            return true;
        }
        if ((starts_with(op, "llvm.ssub.sat.") || starts_with(op, "air.subsat.s.")) && a0() && a1()) {
            nir_def *a = a0(), *bv = a1();
            const unsigned bs = a->bit_size;
            nir_def *diff = nir_isub(&b_, a, bv);
            nir_def *smin = nir_imm_intN_t(&b_, uint64_t(1) << (bs - 1u), bs);
            nir_def *smax = nir_imm_intN_t(&b_, (uint64_t(1) << (bs - 1u)) - 1u, bs);
            nir_def *diff_sign = nir_ilt_imm(&b_, nir_ixor(&b_, a, bv), 0);
            nir_def *diff_res = nir_ilt_imm(&b_, nir_ixor(&b_, a, diff), 0);
            nir_def *ovf = nir_iand(&b_, diff_sign, diff_res);
            nir_def *sat = nir_bcsel(&b_, nir_ilt_imm(&b_, a, 0), smin, smax);
            out.ssa = nir_bcsel(&b_, ovf, sat, diff);
            return true;
        }
        if ((starts_with(op, "air.clz.") || starts_with(op, "llvm.ctlz.")) && a0()) {
            nir_def *v = a0();
            const uint32_t bs = v->bit_size;
            if (bs == 64) {
                nir_def *lo = nir_unpack_64_2x32_split_x(&b_, v);
                nir_def *hi = nir_unpack_64_2x32_split_y(&b_, v);
                nir_def *clz_hi = nir_isub(&b_, nir_imm_int(&b_, 31), nir_ufind_msb(&b_, hi));
                nir_def *clz_lo = nir_iadd_imm(&b_, nir_isub(&b_, nir_imm_int(&b_, 31), nir_ufind_msb(&b_, lo)), 32);
                out.ssa = nir_u2u64(&b_, nir_bcsel(&b_, nir_ieq_imm(&b_, hi, 0), clz_lo, clz_hi));
            } else {
                nir_def *v32 = (bs == 32) ? v : (bs == 1 ? nir_b2i32(&b_, v) : nir_u2u32(&b_, v));
                nir_def *r32 = nir_isub(&b_, nir_imm_int(&b_, static_cast<int>(bs) - 1), nir_ufind_msb(&b_, v32));
                out.ssa = (bs == 32) ? r32 : (bs == 1 ? nir_ine_imm(&b_, r32, 0) : nir_u2uN(&b_, r32, bs));
            }
            return true;
        }
        if ((starts_with(op, "air.ctz.") || starts_with(op, "llvm.cttz.")) && a0()) {
            nir_def *v = a0();
            const uint32_t bs = v->bit_size;
            if (bs == 64) {
                nir_def *lo = nir_unpack_64_2x32_split_x(&b_, v);
                nir_def *hi = nir_unpack_64_2x32_split_y(&b_, v);
                nir_def *lsb_lo = nir_find_lsb(&b_, lo);
                nir_def *lsb_hi = nir_bcsel(&b_, nir_ieq_imm(&b_, hi, 0),
                                            nir_imm_int(&b_, 64), nir_iadd_imm(&b_, nir_find_lsb(&b_, hi), 32));
                out.ssa = nir_u2u64(&b_, nir_bcsel(&b_, nir_ieq_imm(&b_, lo, 0), lsb_hi, lsb_lo));
            } else {
                nir_def *v32 = (bs == 32) ? v : (bs == 1 ? nir_b2i32(&b_, v) : nir_u2u32(&b_, v));
                nir_def *r32 = nir_bcsel(&b_, nir_ieq_imm(&b_, v32, 0),
                                         nir_imm_int(&b_, static_cast<int>(bs)), nir_find_lsb(&b_, v32));
                out.ssa = (bs == 32) ? r32 : (bs == 1 ? nir_ine_imm(&b_, r32, 0) : nir_u2uN(&b_, r32, bs));
            }
            return true;
        }
        if ((starts_with(op, "air.popcount.") || starts_with(op, "llvm.ctpop.")) && a0()) {
            nir_def *v = a0();
            const uint32_t bs = v->bit_size;
            if (bs == 64) {
                nir_def *lo = nir_unpack_64_2x32_split_x(&b_, v);
                nir_def *hi = nir_unpack_64_2x32_split_y(&b_, v);
                out.ssa = nir_u2u64(&b_, nir_iadd(&b_, nir_bit_count(&b_, lo), nir_bit_count(&b_, hi)));
            } else {
                nir_def *v32 = (bs == 32) ? v : (bs == 1 ? nir_b2i32(&b_, v) : nir_u2u32(&b_, v));
                nir_def *r32 = nir_bit_count(&b_, v32);
                out.ssa = (bs == 32) ? r32 : (bs == 1 ? nir_ine_imm(&b_, r32, 0) : nir_u2uN(&b_, r32, bs));
            }
            return true;
        }
        if ((starts_with(op, "air.reverse_bits.") || starts_with(op, "llvm.bitreverse.")) && a0()) {
            nir_def *v = a0();
            const uint32_t bs = v->bit_size;
            if (bs == 64) {
                nir_def *lo = nir_unpack_64_2x32_split_x(&b_, v);
                nir_def *hi = nir_unpack_64_2x32_split_y(&b_, v);
                out.ssa = nir_pack_64_2x32_split(&b_, nir_bitfield_reverse(&b_, hi), nir_bitfield_reverse(&b_, lo));
            } else {
                nir_def *v32 = (bs == 32) ? v : (bs == 1 ? nir_b2i32(&b_, v) : nir_u2u32(&b_, v));
                nir_def *r32 = nir_bitfield_reverse(&b_, v32);
                if (bs < 32) r32 = nir_ushr_imm(&b_, r32, static_cast<int>(32 - bs));
                out.ssa = (bs == 32) ? r32 : (bs == 1 ? nir_ine_imm(&b_, r32, 0) : nir_u2uN(&b_, r32, bs));
            }
            return true;
        }
        if (starts_with(op, "llvm.bswap.") && a0()) {
            nir_def *x = a0();
            if (x->bit_size == 32) {
                nir_def *b0 = nir_ishl_imm(&b_, nir_iand_imm(&b_, x, 0x000000FF), 24);
                nir_def *b1 = nir_ishl_imm(&b_, nir_iand_imm(&b_, x, 0x0000FF00), 8);
                nir_def *b2 = nir_ushr_imm(&b_, nir_iand_imm(&b_, x, 0x00FF0000), 8);
                nir_def *b3 = nir_ushr_imm(&b_, x, 24);
                out.ssa = nir_ior(&b_, nir_ior(&b_, b0, b1), nir_ior(&b_, b2, b3));
                return true;
            }
            if (x->bit_size == 16) {
                out.ssa = nir_ior(&b_, nir_ishl_imm(&b_, x, 8), nir_ushr_imm(&b_, x, 8));
                return true;
            }
        }
        if (starts_with(op, "air.mul24.") && a0() && a1()) {
            out.ssa = contains(op, ".s.") ? nir_imul24(&b_, a0(), a1()) : nir_umul24(&b_, a0(), a1());
            return true;
        }
        if (starts_with(op, "air.mad24.") && a0() && a1() && a2()) {
            nir_def *p = contains(op, ".s.") ? nir_imul24(&b_, a0(), a1()) : nir_umul24(&b_, a0(), a1());
            out.ssa = nir_iadd(&b_, p, a2());
            return true;
        }
        // Boolean vector horizontal reductions: air.all.* / air.any.*
        if ((starts_with(op, "air.all.") || starts_with(op, "air.any.")) && a0()) {
            nir_def *v = a0();
            const bool is_all = starts_with(op, "air.all.");
            nir_def *acc = nir_channel(&b_, v, 0);
            if (acc->bit_size != 1) acc = nir_ine_imm(&b_, acc, 0);
            for (unsigned ci = 1; ci < v->num_components; ++ci) {
                nir_def *ch = nir_channel(&b_, v, ci);
                if (ch->bit_size != 1) ch = nir_ine_imm(&b_, ch, 0);
                acc = is_all ? nir_iand(&b_, acc, ch) : nir_ior(&b_, acc, ch);
            }
            out.ssa = acc;
            return true;
        }
        // Bit rotation: air.rotate.* (left rotate by s mod bit_size)
        if (starts_with(op, "air.rotate.") && a0() && a1()) {
            nir_def *v = a0();
            const uint32_t w = v->bit_size;
            nir_def *s = nir_iand_imm(&b_, as_u32(a1()), static_cast<int>(w - 1));
            nir_def *inv_s = nir_iand_imm(&b_, nir_isub(&b_, nir_imm_int(&b_, static_cast<int>(w)), s), static_cast<int>(w - 1));
            out.ssa = nir_ior(&b_, nir_ishl(&b_, v, s), nir_ushr(&b_, v, inv_s));
            return true;
        }
        // Scaling by power of 2: air.ldexp.* / air.fast_ldexp.*
        // Split exponent into 3 strictly normal/finite factors so exp2(e) never prematurely
        // overflows (e >= 128 for FP32 / e >= 16 for FP16) or produces NaN on 0*Inf / Inf*0!
        if (starts_with(op, "air.ldexp.") && a0() && a1()) {
            nir_def *x = a0();
            nir_def *ei = a1();
            nir_def *e32 = (ei->bit_size == 1) ? nir_b2i32(&b_, ei) : nir_i2i32(&b_, ei);
            const uint32_t bs = x->bit_size;
            const int step_min = (bs == 16u) ? -14 : -126;
            const int step_max = (bs == 16u) ?  15 :  127;
            const int total_lim = (bs == 16u) ? 42 : 278;
            nir_def *ec = nir_imin(&b_, nir_imax(&b_, e32, nir_imm_int(&b_, -total_lim)), nir_imm_int(&b_, total_lim));
            nir_def *e1 = nir_imin(&b_, nir_imax(&b_, ec, nir_imm_int(&b_, step_min)), nir_imm_int(&b_, step_max));
            nir_def *r1 = nir_isub(&b_, ec, e1);
            nir_def *e2 = nir_imin(&b_, nir_imax(&b_, r1, nir_imm_int(&b_, step_min)), nir_imm_int(&b_, step_max));
            nir_def *e3 = nir_isub(&b_, r1, e2);
            nir_def *s1 = nir_fexp2(&b_, nir_i2fN(&b_, e1, bs));
            nir_def *s2 = nir_fexp2(&b_, nir_i2fN(&b_, e2, bs));
            nir_def *s3 = nir_fexp2(&b_, nir_i2fN(&b_, e3, bs));
            out.ssa = nir_fmul(&b_, nir_fmul(&b_, nir_fmul(&b_, x, s1), s2), s3);
            return true;
        }
        // Hyperbolic math: air.tanh.* / air.sinh.* / air.cosh.* (covers air.fast_* variants)
        if (starts_with(op, "air.tanh.") && a0()) {
            nir_def *x = a0();
            const uint32_t bs = x->bit_size;
            nir_def *ax = nir_fabs(&b_, x);
            // Overflow-free identity for both FP16 and FP32: tanh(x) = sign(x) * (1 - exp(-2|x|)) / (1 + exp(-2|x|))
            nir_def *e = nir_fexp2(&b_, nir_fmul(&b_, ax, nir_imm_floatN_t(&b_, -2.8853900817779268, bs)));
            nir_def *one = nir_imm_floatN_t(&b_, 1.0, bs);
            nir_def *r = nir_fdiv(&b_, nir_fsub(&b_, one, e), nir_fadd(&b_, one, e));
            out.ssa = nir_bcsel(&b_, nir_flt(&b_, x, nir_imm_floatN_t(&b_, 0.0, bs)), nir_fneg(&b_, r), r);
            return true;
        }
        if ((starts_with(op, "air.sinh.") || starts_with(op, "air.cosh.")) && a0()) {
            nir_def *x = a0();
            const uint32_t bs = x->bit_size;
            nir_def *kx = nir_fmul(&b_, x, nir_imm_floatN_t(&b_, 1.4426950408889634, bs));
            nir_def *m1 = nir_imm_floatN_t(&b_, -1.0, bs);
            // 0.5 * exp(x) = exp2(log2(e)*x - 1) avoids premature overflow by 1 extra exponent bit
            nir_def *ep = nir_fexp2(&b_, nir_fadd(&b_, kx, m1));
            nir_def *em = nir_fexp2(&b_, nir_fadd(&b_, nir_fneg(&b_, kx), m1));
            out.ssa = starts_with(op, "air.sinh.") ? nir_fsub(&b_, ep, em) : nir_fadd(&b_, ep, em);
            return true;
        }
        // Inverse hyperbolic math: air.asinh.* / air.acosh.* / air.atanh.* (covers air.fast_* variants)
        if (starts_with(op, "air.asinh.") && a0()) {
            nir_def *xin = a0();
            const uint32_t orig_bs = xin->bit_size;
            const uint32_t wbs = (orig_bs == 16u) ? 32u : orig_bs;
            nir_def *x = (orig_bs == 16u) ? nir_f2f32(&b_, xin) : xin;
            nir_def *ax = nir_fabs(&b_, x);
            nir_def *one = nir_imm_floatN_t(&b_, 1.0, wbs);
            nir_def *ln2 = nir_imm_floatN_t(&b_, 0.6931471805599453, wbs);
            nir_def *x2 = nir_fmul(&b_, x, x);
            nir_def *ap = nir_fmad(&b_, x2, nir_imm_floatN_t(&b_, 3.0 / 40.0, wbs),
                                   nir_imm_floatN_t(&b_, -1.0 / 6.0, wbs));
            nir_def *t_small = nir_fmad(&b_, nir_fmul(&b_, x, x2), ap, x);
            nir_def *x2p1 = nir_fadd(&b_, nir_fmul(&b_, ax, ax), one);
            nir_def *mid = nir_fmul(&b_, nir_flog2(&b_, nir_fadd(&b_, ax, nir_fsqrt(&b_, x2p1))), ln2);
            nir_def *large = nir_fmul(&b_, nir_flog2(&b_, nir_fmul(&b_, ax, nir_imm_floatN_t(&b_, 2.0, wbs))), ln2);
            nir_def *thresh = nir_imm_floatN_t(&b_, 4096.0, wbs);
            nir_def *mag = nir_bcsel(&b_, nir_flt(&b_, thresh, ax), large, mid);
            nir_def *t_big = nir_bcsel(&b_, nir_flt(&b_, x, nir_imm_floatN_t(&b_, 0.0, wbs)), nir_fneg(&b_, mag), mag);
            nir_def *res = nir_bcsel(&b_, nir_flt(&b_, ax, nir_imm_floatN_t(&b_, 0.125, wbs)), t_small, t_big);
            out.ssa = (orig_bs == 16u) ? nir_f2f16(&b_, res) : res;
            return true;
        }
        if (starts_with(op, "air.acosh.") && a0()) {
            nir_def *x = a0();
            const uint32_t bs = x->bit_size;
            nir_def *one = nir_imm_floatN_t(&b_, 1.0, bs);
            nir_def *ln2 = nir_imm_floatN_t(&b_, 0.6931471805599453, bs);
            nir_def *x2m1 = nir_fsub(&b_, nir_fmul(&b_, x, x), one);
            nir_def *small = nir_fmul(&b_, nir_flog2(&b_, nir_fadd(&b_, x, nir_fsqrt(&b_, x2m1))), ln2);
            nir_def *large = nir_fmul(&b_, nir_fadd(&b_, nir_flog2(&b_, x), one), ln2);
            nir_def *thresh = nir_imm_floatN_t(&b_, (bs == 16u) ? 64.0 : 4096.0, bs);
            nir_def *mag = nir_bcsel(&b_, nir_flt(&b_, thresh, x), large, small);
            out.ssa = nir_bcsel(&b_, nir_flt(&b_, x, one),
                                nir_imm_floatN_t(&b_, std::numeric_limits<double>::quiet_NaN(), bs),
                                mag);
            return true;
        }
        if (starts_with(op, "air.atanh.") && a0()) {
            nir_def *xin = a0();
            const uint32_t orig_bs = xin->bit_size;
            const uint32_t wbs = (orig_bs == 16u) ? 32u : orig_bs;
            nir_def *x = (orig_bs == 16u) ? nir_f2f32(&b_, xin) : xin;
            nir_def *ax = nir_fabs(&b_, x);
            nir_def *one = nir_imm_floatN_t(&b_, 1.0, wbs);
            nir_def *half_ln2 = nir_imm_floatN_t(&b_, 0.34657359027997264, wbs);
            nir_def *x2 = nir_fmul(&b_, x, x);
            nir_def *ap = nir_fmad(&b_, x2, nir_imm_floatN_t(&b_, 1.0 / 7.0, wbs),
                                   nir_imm_floatN_t(&b_, 1.0 / 5.0, wbs));
            ap = nir_fmad(&b_, x2, ap, nir_imm_floatN_t(&b_, 1.0 / 3.0, wbs));
            nir_def *t_small = nir_fmad(&b_, nir_fmul(&b_, x, x2), ap, x);
            nir_def *ratio = nir_fdiv(&b_, nir_fadd(&b_, one, x), nir_fsub(&b_, one, x));
            nir_def *t_big = nir_fmul(&b_, nir_flog2(&b_, ratio), half_ln2);
            nir_def *res = nir_bcsel(&b_, nir_flt(&b_, ax, nir_imm_floatN_t(&b_, 0.125, wbs)), t_small, t_big);
            out.ssa = (orig_bs == 16u) ? nir_f2f16(&b_, res) : res;
            return true;
        }
        // High-half integer multiply: air.mul_hi.{u,s}.*
        if (starts_with(op, "air.mul_hi.") && a0() && a1()) {
            const bool is_s = contains(op, ".s.");
            const uint32_t bs = a0()->bit_size;
            if (bs < 32u) {
                nir_def *x = is_s ? nir_i2i32(&b_, a0()) : nir_u2u32(&b_, a0());
                nir_def *y = is_s ? nir_i2i32(&b_, a1()) : nir_u2u32(&b_, a1());
                nir_def *p = nir_imul(&b_, x, y);
                nir_def *hi = is_s ? nir_ishr_imm(&b_, p, bs) : nir_ushr_imm(&b_, p, bs);
                out.ssa = is_s ? nir_i2iN(&b_, hi, bs) : nir_u2uN(&b_, hi, bs);
            } else {
                out.ssa = is_s ? nir_imul_high(&b_, a0(), a1()) : nir_umul_high(&b_, a0(), a1());
            }
            return true;
        }
        // Bitfield extract & insert: air.extract_bits.{u,s}.* / air.insert_bits.*
        if ((starts_with(op, "air.extract_bits.u.") || starts_with(op, "air.extract_bits.s.")) &&
            a0() && a1() && a2() && a0()->bit_size <= 32) {
            const bool is_signed = starts_with(op, "air.extract_bits.s.");
            nir_def *v = a0();
            const uint32_t orig_bs = v->bit_size;
            nir_def *v32 = (orig_bs == 32) ? v
                         : (orig_bs == 1)  ? nir_b2i32(&b_, v)
                         : (is_signed ? nir_i2i32(&b_, v) : nir_u2u32(&b_, v));
            nir_def *off = as_u32(a1());
            nir_def *bits = as_u32(a2());
            // Shift-based extraction works cleanly on Adreno 740 without needing has_bfe/nir_op_ubfe:
            nir_def *shl_amt = nir_isub(&b_, nir_imm_int(&b_, 32), nir_iadd(&b_, off, bits));
            nir_def *shr_amt = nir_isub(&b_, nir_imm_int(&b_, 32), bits);
            nir_def *shifted = nir_ishl(&b_, v32, shl_amt);
            nir_def *ext_nz = is_signed ? nir_ishr(&b_, shifted, shr_amt) : nir_ushr(&b_, shifted, shr_amt);
            nir_def *ext = nir_bcsel(&b_, nir_ieq_imm(&b_, bits, 0), nir_imm_int(&b_, 0), ext_nz);
            out.ssa = (orig_bs == 32) ? ext
                    : (orig_bs == 1)  ? nir_ine_imm(&b_, ext, 0)
                    : (is_signed ? nir_i2iN(&b_, ext, orig_bs) : nir_u2uN(&b_, ext, orig_bs));
            return true;
        }
        if (starts_with(op, "air.insert_bits.") && args.size() >= 4 &&
            a0() && a1() && a2() && args[3].ssa && a0()->bit_size >= 8 && a0()->bit_size <= 32) {
            out.ssa = nir_bitfield_insert(&b_, a0(), a1(), as_u32(a2()), as_u32(args[3].ssa));
            return true;
        }
        // Inverse trig: air.atan.* / air.atan2.* / air.asin.* / air.acos.* (covers fast_* variants)
        auto build_atan_unit = [&](nir_def *t) -> nir_def * {
            const uint32_t bs = t->bit_size;
            nir_def *t2 = nir_fmul(&b_, t, t);
            // Abramowitz-Stegun minimax polynomial for atan(t) on [0, 1]
            nir_def *p = nir_fmad(&b_, t2, nir_imm_floatN_t(&b_, -0.013480470, bs), nir_imm_floatN_t(&b_, 0.057477314, bs));
            p = nir_fmad(&b_, p, t2, nir_imm_floatN_t(&b_, -0.121239071, bs));
            p = nir_fmad(&b_, p, t2, nir_imm_floatN_t(&b_, 0.195635925, bs));
            p = nir_fmad(&b_, p, t2, nir_imm_floatN_t(&b_, -0.332994597, bs));
            p = nir_fmad(&b_, p, t2, nir_imm_floatN_t(&b_, 0.999995630, bs));
            return nir_fmul(&b_, t, p);
        };
        auto build_atan = [&](nir_def *x) -> nir_def * {
            const uint32_t bs = x->bit_size;
            nir_def *ax = nir_fabs(&b_, x);
            nir_def *gt1 = nir_flt(&b_, nir_imm_floatN_t(&b_, 1.0, bs), ax);
            nir_def *t = nir_bcsel(&b_, gt1, nir_frcp(&b_, ax), ax);
            nir_def *r = build_atan_unit(t);
            r = nir_bcsel(&b_, gt1, nir_fsub(&b_, nir_imm_floatN_t(&b_, 1.5707963267948966, bs), r), r);
            return nir_bcsel(&b_, nir_flt(&b_, x, nir_imm_floatN_t(&b_, 0.0, bs)), nir_fneg(&b_, r), r);
        };
        if (starts_with(op, "air.atan.") && a0()) {
            out.ssa = build_atan(a0());
            return true;
        }
        if (starts_with(op, "air.atan2.") && a0() && a1()) {
            nir_def *y = a0();
            nir_def *x = a1();
            const uint32_t bs = y->bit_size;
            nir_def *zero = nir_imm_floatN_t(&b_, 0.0, bs);
            nir_def *pi = nir_imm_floatN_t(&b_, 3.1415926535897932, bs);
            nir_def *hpi = nir_imm_floatN_t(&b_, 1.5707963267948966, bs);
            nir_def *ax = nir_fabs(&b_, x);
            nir_def *ay = nir_fabs(&b_, y);
            nir_def *mn = nir_fmin(&b_, ax, ay);
            nir_def *mx = nir_fmax(&b_, ax, ay);
            nir_def *mx_zero = nir_feq(&b_, mx, zero);
            nir_def *safe_mx = nir_bcsel(&b_, mx_zero, nir_imm_floatN_t(&b_, 1.0, bs), mx);
            nir_def *ratio = nir_bcsel(&b_, mx_zero, zero, nir_fdiv(&b_, mn, safe_mx));
            // ratio = min(|x|, |y|) / max(|x|, |y|) is already in [0, 1], so skip the
            // redundant reciprocal/sign range reduction in build_atan().
            nir_def *r = build_atan_unit(ratio);
            r = nir_bcsel(&b_, nir_flt(&b_, ax, ay), nir_fsub(&b_, hpi, r), r);
            r = nir_bcsel(&b_, nir_flt(&b_, x, zero), nir_fsub(&b_, pi, r), r);
            out.ssa = nir_bcsel(&b_, nir_flt(&b_, y, zero), nir_fneg(&b_, r), r);
            return true;
        }
        if (starts_with(op, "air.asin.") && a0()) {
            nir_def *x = a0();
            const uint32_t bs = x->bit_size;
            nir_def *denom = nir_fsqrt(&b_, nir_fmax(&b_, nir_fsub(&b_, nir_imm_floatN_t(&b_, 1.0, bs), nir_fmul(&b_, x, x)),
                                                     nir_imm_floatN_t(&b_, 1e-20, bs)));
            out.ssa = build_atan(nir_fdiv(&b_, x, denom));
            return true;
        }
        if (starts_with(op, "air.acos.") && a0()) {
            nir_def *x = a0();
            const uint32_t bs = x->bit_size;
            nir_def *denom = nir_fsqrt(&b_, nir_fmax(&b_, nir_fsub(&b_, nir_imm_floatN_t(&b_, 1.0, bs), nir_fmul(&b_, x, x)),
                                                     nir_imm_floatN_t(&b_, 1e-20, bs)));
            out.ssa = nir_fsub(&b_, nir_imm_floatN_t(&b_, 1.5707963267948966, bs), build_atan(nir_fdiv(&b_, x, denom)));
            return true;
        }
        // Complete WebGL / WebGPU (ANGLE-Metal & Dawn-Metal) SIMD / Subgroup & Quad operations:
        auto apply_per_comp = [&](nir_def *v, const std::function<nir_def *(nir_def *)> &fn_c) -> nir_def * {
            nir_def *lanes[16];
            const unsigned nc = std::min<unsigned>(v->num_components, 16u);
            for (unsigned ci = 0; ci < nc; ++ci) {
                lanes[ci] = fn_c(nir_channel(&b_, v, ci));
            }
            return (nc == 1) ? lanes[0] : nir_vec(&b_, lanes, nc);
        };
        // 1. Subgroup reductions: simd_{sum,product,min,max,and,or,xor} & quad_{sum,product,min,max,and,or,xor}
        if ((starts_with(op, "air.simd_sum.") || starts_with(op, "air.simd_product.") ||
             starts_with(op, "air.simd_min.") || starts_with(op, "air.simd_max.") ||
             starts_with(op, "air.simd_and.") || starts_with(op, "air.simd_or.") ||
             starts_with(op, "air.simd_xor.") ||
             starts_with(op, "air.quad_sum.") || starts_with(op, "air.quad_product.") ||
             starts_with(op, "air.quad_min.") || starts_with(op, "air.quad_max.") ||
             starts_with(op, "air.quad_and.") || starts_with(op, "air.quad_or.") ||
             starts_with(op, "air.quad_xor.")) && a0()) {
            meta_.uses_subgroups = true;
            nir_def *v = a0();
            const bool is_quad = starts_with(op, "air.quad_");
            const bool is_fp = contains(op, "f32") || contains(op, "f16");
            const bool is_s = contains(op, ".s.");
            nir_op rop = nir_op_iadd;
            if (contains(op, "_sum."))          rop = is_fp ? nir_op_fadd : nir_op_iadd;
            else if (contains(op, "_product.")) rop = is_fp ? nir_op_fmul : nir_op_imul;
            else if (contains(op, "_min."))     rop = is_fp ? nir_op_fmin : (is_s ? nir_op_imin : nir_op_umin);
            else if (contains(op, "_max."))     rop = is_fp ? nir_op_fmax : (is_s ? nir_op_imax : nir_op_umax);
            else if (contains(op, "_and."))     rop = nir_op_iand;
            else if (contains(op, "_or."))      rop = nir_op_ior;
            else if (contains(op, "_xor."))     rop = nir_op_ixor;
            struct _nir_reduce_indices ridx{};
            ridx.reduction_op = static_cast<unsigned>(rop);
            const bool use_cluster32 =
                !is_quad && simd32_multi_group() && compiler_->info->props.has_getfiberid;
            out.ssa = apply_per_comp(v, [&](nir_def *c) {
                if (is_quad) {
                    ridx.cluster_size = 4u;
                    return _nir_build_reduce(&b_, c, ridx);
                }
                if (!simd32_multi_group()) {
                    ridx.cluster_size = 0u;
                    return _nir_build_reduce(&b_, c, ridx);
                }
                // Use ir3's native clustered reduction (single 3-step brcst.active +
                // foreach_cluster(32, reduce_clusters)) instead of 4x full-wave masked reduces.
                if (use_cluster32 && c->bit_size < 64u) {
                    ridx.cluster_size = 32u;
                    return _nir_build_reduce(&b_, c, ridx);
                }
                ridx.cluster_size = 0u;
                return simd32_masked(rop, c, [&](nir_def *x) { return _nir_build_reduce(&b_, x, ridx); });
            });
            return true;
        }
        // 2. Subgroup prefix scans: simd_prefix_{inclusive,exclusive}_{sum,product}
        if ((starts_with(op, "air.simd_prefix_inclusive_sum.") ||
             starts_with(op, "air.simd_prefix_exclusive_sum.") ||
             starts_with(op, "air.simd_prefix_inclusive_product.") ||
             starts_with(op, "air.simd_prefix_exclusive_product.")) && a0()) {
            meta_.uses_subgroups = true;
            nir_def *v = a0();
            const bool is_inc = contains(op, "_inclusive_");
            const bool is_prod = contains(op, "_product.");
            const bool is_fp = contains(op, "f32") || contains(op, "f16");
            const nir_op rop = is_prod ? (is_fp ? nir_op_fmul : nir_op_imul)
                                       : (is_fp ? nir_op_fadd : nir_op_iadd);
            if (is_inc) {
                struct _nir_inclusive_scan_indices sidx{};
                sidx.reduction_op = static_cast<unsigned>(rop);
                auto scan = [&](nir_def *c) { return _nir_build_inclusive_scan(&b_, c, sidx); };
                out.ssa = apply_per_comp(v, [&](nir_def *c) { return simd32_multi_group() ? simd32_masked(rop, c, scan) : scan(c); });
            } else {
                struct _nir_exclusive_scan_indices sidx{};
                sidx.reduction_op = static_cast<unsigned>(rop);
                auto scan = [&](nir_def *c) { return _nir_build_exclusive_scan(&b_, c, sidx); };
                out.ssa = apply_per_comp(v, [&](nir_def *c) { return simd32_multi_group() ? simd32_masked(rop, c, scan) : scan(c); });
            }
            return true;
        }
        // 3. Subgroup shuffles & broadcasts
        auto sgm_mask_lane = [&](nir_def *idx) -> nir_def * {
            nir_def *hw = nir_load_subgroup_invocation(&b_);
            return nir_ior(&b_, nir_iand_imm(&b_, hw, ~31), nir_iand_imm(&b_, idx, 31));
        };
        if (starts_with(op, "air.simd_shuffle.") && a0() && a1()) {
            meta_.uses_subgroups = true;
            nir_def *lane = as_u32(a1());
            if (simd32_multi_group()) lane = sgm_mask_lane(lane);
            else if (simd32()) lane = nir_iand_imm(&b_, lane, 31);
            out.ssa = apply_per_comp(a0(), [&](nir_def *c) { return _nir_build_shuffle(&b_, c, lane); });
            return true;
        }
        if (starts_with(op, "air.simd_shuffle_down.") && a0() && a1()) {
            meta_.uses_subgroups = true;
            nir_def *delta = as_u32(a1());
            // MSL §6.15.14: result is undefined when lane + delta >= simdgroup_size (32).
            // For every in-bounds lane (sg + delta < 32), hw + delta stays inside the caller's
            // 32-lane group, letting ir3 emit a single hardware shfl.rdown instead of a getone loop.
            out.ssa = apply_per_comp(a0(), [&](nir_def *c) { return _nir_build_shuffle_down(&b_, c, delta); });
            return true;
        }
        if (starts_with(op, "air.simd_shuffle_up.") && a0() && a1()) {
            meta_.uses_subgroups = true;
            nir_def *delta = as_u32(a1());
            // MSL §6.15.14: result is undefined when lane < delta.
            // For every in-bounds lane (sg >= delta), hw - delta stays inside the caller's
            // 32-lane group, letting ir3 emit a single hardware shfl.rup instead of a getone loop.
            out.ssa = apply_per_comp(a0(), [&](nir_def *c) { return _nir_build_shuffle_up(&b_, c, delta); });
            return true;
        }
        if (starts_with(op, "air.simd_shuffle_xor.") && a0() && a1()) {
            meta_.uses_subgroups = true;
            nir_def *mask = as_u32(a1());
            if (simd32()) mask = nir_iand_imm(&b_, mask, 31);
            out.ssa = apply_per_comp(a0(), [&](nir_def *c) { return _nir_build_shuffle_xor(&b_, c, mask); });
            return true;
        }
        auto emit_shuffle_and_fill = [&](bool is_down, bool is_quad) -> bool {
            meta_.uses_subgroups = true;
            nir_def *data_v = a0();
            nir_def *fill_v = a1();
            nir_def *delta = as_u32(a2());
            nir_def *max_mod = is_quad
                                   ? nir_imm_int(&b_, 4)
                                   : (simd32() ? nir_imm_int(&b_, 32) : nir_load_subgroup_size(&b_));
            nir_def *modulo = a3() ? nir_umin(&b_, as_u32(a3()), max_mod) : max_mod;

            uint64_t kd = 0, km = 0;
            const bool has_kd = eval_const_u64(delta, kd);
            const bool has_km = eval_const_u64(modulo, km);
            if (has_kd && kd == 0u) {
                out.ssa = data_v;
                return true;
            }
            if (has_kd && has_km && km > 0u && kd == km) {
                out.ssa = fill_v;
                return true;
            }

            // MSL §6.15.14: modulo is a power of two (1 <= modulo <= simdgroup_size, or <= 4 for quad),
            // dividing the subgroup into independent modulo-wide sub-partitions.
            //   local = subgroup_invocation & (modulo - 1)
            //   down: local + delta < modulo ? data[inv + delta] : fill[inv - (modulo - delta)]
            //   up:   local < delta          ? fill[inv + (modulo - delta)] : data[inv - delta]
            // Using relative shuffle_down/shuffle_up lets Mesa ir3_nir_lower_shuffle emit direct
            // hardware shfl.rdown/shfl.rup with zero divergence loops when delta/modulo are uniform,
            // and automatically handles virtual 32-lane sgm and 4-lane quad boundaries.
            nir_def *inv = nir_load_subgroup_invocation(&b_);
            nir_def *mask = nir_iadd_imm(&b_, modulo, -1);
            nir_def *local = nir_iand(&b_, inv, mask);
            nir_def *fill_delta = nir_isub(&b_, modulo, delta);
            nir_def *use_fill = is_down ? nir_uge(&b_, nir_iadd(&b_, local, delta), modulo)
                                        : nir_ult(&b_, local, delta);

            auto shfl_rel = [&](nir_def *c, nir_def *d, bool down_dir) -> nir_def * {
                auto do_shfl = [&](nir_def *s) -> nir_def * {
                    return down_dir ? _nir_build_shuffle_down(&b_, s, d)
                                    : _nir_build_shuffle_up(&b_, s, d);
                };
                if (c->bit_size == 1u) {
                    return nir_ine_imm(&b_, do_shfl(nir_b2i16(&b_, c)), 0);
                }
                if (c->bit_size == 8u) {
                    return nir_u2u8(&b_, do_shfl(nir_u2u16(&b_, c)));
                }
                if (c->bit_size == 64u) {
                    nir_def *lo = do_shfl(nir_unpack_64_2x32_split_x(&b_, c));
                    nir_def *hi = do_shfl(nir_unpack_64_2x32_split_y(&b_, c));
                    return nir_pack_64_2x32_split(&b_, lo, hi);
                }
                return do_shfl(c);
            };

            const unsigned nc = std::min<unsigned>(
                std::min<unsigned>(data_v->num_components, fill_v->num_components), 16u);
            nir_def *lanes[16];
            for (unsigned ci = 0; ci < nc; ++ci) {
                nir_def *cd = nir_channel(&b_, data_v, ci);
                nir_def *cf = nir_channel(&b_, fill_v, ci);
                if (cf->bit_size != cd->bit_size) {
                    cf = nir_type_convert(&b_, cf, nir_type_uint,
                                          static_cast<nir_alu_type>(nir_type_uint | cd->bit_size),
                                          nir_rounding_mode_undef);
                }
                nir_def *s_data = shfl_rel(cd, delta, is_down);
                nir_def *s_fill = shfl_rel(cf, fill_delta, !is_down);
                lanes[ci] = nir_bcsel(&b_, use_fill, s_fill, s_data);
            }
            out.ssa = (nc == 1u) ? lanes[0] : nir_vec(&b_, lanes, nc);
            return true;
        };
        if ((starts_with(op, "air.simd_shuffle_and_fill_down.") ||
             starts_with(op, "air.simd_shuffle_and_fill_up.")) &&
            a0() && a1() && a2()) {
            return emit_shuffle_and_fill(starts_with(op, "air.simd_shuffle_and_fill_down."), false);
        }
        if ((starts_with(op, "air.quad_shuffle_and_fill_down.") ||
             starts_with(op, "air.quad_shuffle_and_fill_up.")) &&
            a0() && a1() && a2()) {
            return emit_shuffle_and_fill(starts_with(op, "air.quad_shuffle_and_fill_down."), true);
        }
        if ((starts_with(op, "air.simd_shuffle_rotate_down.") || starts_with(op, "air.simd_shuffle_rotate_up.")) &&
            a0() && a1()) {
            meta_.uses_subgroups = true;
            const bool is_down = starts_with(op, "air.simd_shuffle_rotate_down.");
            nir_def *inv = nir_load_subgroup_invocation(&b_);
            nir_def *d = as_u32(a1());
            nir_def *target = nullptr;
            if (simd32()) {
                nir_def *sg = nir_iand_imm(&b_, inv, 31);
                target = sgm_mask_lane(is_down ? nir_iadd(&b_, sg, d) : nir_isub(&b_, sg, d));
            } else {
                nir_def *sz_m1 = nir_iadd_imm(&b_, nir_load_subgroup_size(&b_), -1);
                target = nir_iand(&b_, is_down ? nir_iadd(&b_, inv, d) : nir_isub(&b_, inv, d), sz_m1);
            }
            out.ssa = apply_per_comp(a0(), [&](nir_def *c) { return _nir_build_shuffle(&b_, c, target); });
            return true;
        }
        if (starts_with(op, "air.simd_broadcast.") && a0() && a1()) {
            meta_.uses_subgroups = true;
            nir_def *lane = as_u32(a1());
            if (simd32_multi_group()) {
                nir_def *tgt = sgm_mask_lane(lane);
                out.ssa = apply_per_comp(a0(), [&](nir_def *c) { return _nir_build_shuffle(&b_, c, tgt); });
            } else {
                if (simd32()) lane = nir_iand_imm(&b_, lane, 31);
                out.ssa = apply_per_comp(a0(), [&](nir_def *c) { return _nir_build_read_invocation(&b_, c, lane); });
            }
            return true;
        }
        if (starts_with(op, "air.simd_broadcast_first.") && a0()) {
            meta_.uses_subgroups = true;
            if (simd32_multi_group()) {
                nir_def *first = sgm_mask_lane(simd32_first_lane());
                out.ssa = apply_per_comp(a0(), [&](nir_def *c) { return _nir_build_shuffle(&b_, c, first); });
            } else {
                out.ssa = apply_per_comp(a0(), [&](nir_def *c) { return _nir_build_read_first_invocation(&b_, c); });
            }
            return true;
        }
        // 4. Subgroup votes, ballot, active_threads_mask, elect
        if (op == "air.simd_all" && a0()) {
            meta_.uses_subgroups = true;
            nir_def *cond = (a0()->bit_size == 1) ? a0() : nir_ine_imm(&b_, a0(), 0);
            out.ssa = simd32_vote_all(cond);
            return true;
        }
        if (op == "air.simd_any" && a0()) {
            meta_.uses_subgroups = true;
            nir_def *cond = (a0()->bit_size == 1) ? a0() : nir_ine_imm(&b_, a0(), 0);
            out.ssa = simd32_multi_group() ? nir_ine_imm(&b_, simd32_ballot(cond), 0) : _nir_build_vote_any(&b_, 1, cond);
            return true;
        }
        if (starts_with(op, "air.simd_ballot") && a0()) {
            meta_.uses_subgroups = true;
            uint32_t dnc = 1, dbs = 64; bool dfp = false;
            get_vec_info(inst.type_id, dnc, dbs, dfp);
            nir_def *cond = (a0()->bit_size == 1) ? a0() : nir_ine_imm(&b_, a0(), 0);
            out.ssa = simd32() ? nir_u2uN(&b_, simd32_ballot(cond), dbs) : _nir_build_ballot(&b_, 1, dbs, cond);
            return true;
        }
        if (starts_with(op, "air.simd_active_threads_mask")) {
            meta_.uses_subgroups = true;
            uint32_t dnc = 1, dbs = 64; bool dfp = false;
            get_vec_info(inst.type_id, dnc, dbs, dfp);
            out.ssa = simd32() ? nir_u2uN(&b_, simd32_ballot(nir_imm_true(&b_)), dbs)
                               : _nir_build_ballot(&b_, 1, dbs, nir_imm_true(&b_));
            return true;
        }
        if (op == "air.simd_is_first") {
            meta_.uses_subgroups = true;
            out.ssa = simd32_multi_group()
                          ? nir_ieq(&b_, nir_iand_imm(&b_, nir_load_subgroup_invocation(&b_), 31), simd32_first_lane())
                          : _nir_build_elect(&b_, 1);
            return true;
        }
        if (op == "air.simd_is_helper_thread") {
            nir_def *h = (entry_.stage == AirStage::Fragment)
                             ? nir_is_helper_invocation(&b_, 1)
                             : nir_imm_false(&b_);
            uint32_t dnc = 1, dbs = 1; bool dfp = false;
            get_vec_info(inst.type_id, dnc, dbs, dfp);
            out.ssa = (dbs == 1) ? h : nir_b2iN(&b_, h, dbs);
            return true;
        }
        if (starts_with(op, "air.is_uniform.") && a0()) {
            meta_.uses_subgroups = true;
            nir_def *first_lane = simd32_multi_group() ? sgm_mask_lane(simd32_first_lane()) : nullptr;
            nir_def *v = a0();
            const unsigned nc = std::min<unsigned>(v->num_components, 16u);
            nir_def *all_eq = nullptr;
            for (unsigned ci = 0; ci < nc; ++ci) {
                nir_def *c = nir_channel(&b_, v, ci);
                if (c->bit_size == 1) c = nir_b2i32(&b_, c);
                nir_def *first = first_lane ? _nir_build_shuffle(&b_, c, first_lane)
                                            : _nir_build_read_first_invocation(&b_, c);
                nir_def *eq = nir_ieq(&b_, c, first);
                all_eq = all_eq ? nir_iand(&b_, all_eq, eq) : eq;
            }
            nir_def *voted = simd32_vote_all(all_eq ? all_eq : nir_imm_true(&b_));
            uint32_t dnc = 1, dbs = 1; bool dfp = false;
            get_vec_info(inst.type_id, dnc, dbs, dfp);
            out.ssa = (dbs == 1) ? voted : nir_b2iN(&b_, voted, dbs);
            return true;
        }
        if (starts_with(op, "air.get_simdgroup_size")) {
            meta_.uses_subgroups = true;
            out.ssa = cast_sysval_to_type(
                simd32() ? nir_imm_int(&b_, 32) : nir_load_subgroup_size(&b_),
                inst.type_id);
            return true;
        }
        if (starts_with(op, "air.get_thread_index_in_simdgroup")) {
            meta_.uses_subgroups = true;
            out.ssa = cast_sysval_to_type(
                simd32_multi_group() ? nir_iand_imm(&b_, nir_load_subgroup_invocation(&b_), 31)
                                     : nir_load_subgroup_invocation(&b_),
                inst.type_id);
            return true;
        }
        if (starts_with(op, "air.get_simdgroup_index_in_threadgroup")) {
            meta_.uses_subgroups = true;
            out.ssa = cast_sysval_to_type(
                simd32_single_group()
                    ? nir_imm_int(&b_, 0)
                    : (simd32() ? nir_ushr_imm(&b_, nir_load_local_invocation_index(&b_), 5)
                                : nir_load_subgroup_id(&b_)),
                inst.type_id);
            return true;
        }
        if (starts_with(op, "air.get_simdgroups_per_threadgroup")) {
            meta_.uses_subgroups = true;
            if (simd32_single_group()) {
                out.ssa = cast_sysval_to_type(nir_imm_int(&b_, 1), inst.type_id);
            } else if (simd32()) {
                nir_def *wgs = nir_load_workgroup_size(&b_);
                nir_def *tot = nir_imul(&b_, nir_channel(&b_, wgs, 0),
                                        nir_imul(&b_, nir_channel(&b_, wgs, 1), nir_channel(&b_, wgs, 2)));
                out.ssa = cast_sysval_to_type(nir_ushr_imm(&b_, nir_iadd_imm(&b_, tot, 31), 5), inst.type_id);
            } else {
                out.ssa = cast_sysval_to_type(nir_load_num_subgroups(&b_), inst.type_id);
            }
            return true;
        }
        if (starts_with(op, "air.get_quadgroup_size")) {
            meta_.uses_subgroups = true;
            out.ssa = cast_sysval_to_type(nir_imm_int(&b_, 4), inst.type_id);
            return true;
        }
        if (starts_with(op, "air.get_thread_index_in_quadgroup")) {
            meta_.uses_subgroups = true;
            out.ssa = cast_sysval_to_type(nir_iand_imm(&b_, nir_load_subgroup_invocation(&b_), 3), inst.type_id);
            return true;
        }
        if (starts_with(op, "air.get_quadgroup_index_in_threadgroup")) {
            meta_.uses_subgroups = true;
            out.ssa = cast_sysval_to_type(nir_ushr_imm(&b_, nir_load_local_invocation_index(&b_), 2), inst.type_id);
            return true;
        }
        if (starts_with(op, "air.get_quadgroups_per_threadgroup")) {
            meta_.uses_subgroups = true;
            nir_def *wgs = nir_load_workgroup_size(&b_);
            nir_def *n = nir_imul(&b_, nir_imul(&b_, nir_channel(&b_, wgs, 0), nir_channel(&b_, wgs, 1)),
                                  nir_channel(&b_, wgs, 2));
            out.ssa = cast_sysval_to_type(nir_ushr_imm(&b_, nir_iadd_imm(&b_, n, 3), 2), inst.type_id);
            return true;
        }
        // 5. Quad broadcast & shuffles (WebGPU quadSwap* / Dawn-Metal)
        if (starts_with(op, "air.quad_broadcast.") && a0() && a1()) {
            meta_.uses_subgroups = true;
            nir_def *qlane = as_u32(a1());
            out.ssa = apply_per_comp(a0(), [&](nir_def *c) { return _nir_build_quad_broadcast(&b_, c, qlane); });
            return true;
        }
        if (starts_with(op, "air.quad_shuffle.") && a0() && a1()) {
            meta_.uses_subgroups = true;
            nir_def *qlane = nir_iand_imm(&b_, as_u32(a1()), 3);
            uint64_t kl = 0;
            if (eval_const_u64(a1(), kl)) {
                out.ssa = apply_per_comp(a0(), [&](nir_def *c) { return _nir_build_quad_broadcast(&b_, c, qlane); });
            } else {
                nir_def *inv = nir_load_subgroup_invocation(&b_);
                nir_def *sg_lane = nir_ior(&b_, nir_iand_imm(&b_, inv, ~3), qlane);
                out.ssa = apply_per_comp(a0(), [&](nir_def *c) { return _nir_build_shuffle(&b_, c, sg_lane); });
            }
            return true;
        }
        if (starts_with(op, "air.quad_shuffle_xor.") && a0() && a1()) {
            meta_.uses_subgroups = true;
            uint64_t km = 0;
            if (eval_const_u64(a1(), km)) {
                if ((km & 3u) == 0u) {
                    out.ssa = a0();
                    return true;
                }
                if ((km & 3u) == 1u) {
                    out.ssa = apply_per_comp(a0(), [&](nir_def *c) { return _nir_build_quad_swap_horizontal(&b_, c); });
                    return true;
                }
                if ((km & 3u) == 2u) {
                    out.ssa = apply_per_comp(a0(), [&](nir_def *c) { return _nir_build_quad_swap_vertical(&b_, c); });
                    return true;
                }
                if ((km & 3u) == 3u) {
                    out.ssa = apply_per_comp(a0(), [&](nir_def *c) { return _nir_build_quad_swap_diagonal(&b_, c); });
                    return true;
                }
            }
            nir_def *inv = nir_load_subgroup_invocation(&b_);
            nir_def *sg_lane = nir_ixor(&b_, inv, nir_iand_imm(&b_, as_u32(a1()), 3));
            out.ssa = apply_per_comp(a0(), [&](nir_def *c) { return _nir_build_shuffle(&b_, c, sg_lane); });
            return true;
        }
        if ((starts_with(op, "air.quad_shuffle_down.") || starts_with(op, "air.quad_shuffle_up.") ||
             starts_with(op, "air.quad_shuffle_rotate_down.") || starts_with(op, "air.quad_shuffle_rotate_up.")) &&
            a0() && a1()) {
            meta_.uses_subgroups = true;
            const bool is_down = starts_with(op, "air.quad_shuffle_down.") ||
                                 starts_with(op, "air.quad_shuffle_rotate_down.");
            nir_def *inv = nir_load_subgroup_invocation(&b_);
            nir_def *ql = nir_iand_imm(&b_, inv, 3);
            nir_def *d = as_u32(a1());
            nir_def *target = nir_iand_imm(&b_, is_down ? nir_iadd(&b_, ql, d) : nir_isub(&b_, ql, d), 3);
            nir_def *sg_lane = nir_ior(&b_, nir_iand_imm(&b_, inv, ~3), target);
            out.ssa = apply_per_comp(a0(), [&](nir_def *c) { return _nir_build_shuffle(&b_, c, sg_lane); });
            return true;
        }

        // OpenCL work-item intrinsics (air.get_global_id.i32, air.get_local_id.i32, etc.)
        if (starts_with(op, "air.get_global_id.") || starts_with(op, "air.get_local_id.") ||
            starts_with(op, "air.get_group_id.") || starts_with(op, "air.get_local_size.") ||
            starts_with(op, "air.get_enqueued_local_size.") || starts_with(op, "air.get_num_groups.") ||
            starts_with(op, "air.get_global_size.") || starts_with(op, "air.get_global_offset.") ||
            starts_with(op, "air.get_work_dim") || starts_with(op, "air.get_local_linear_id") ||
            starts_with(op, "air.get_global_linear_id")) {
            auto pick_dim = [&](nir_def *vec3, uint32_t oob_val) -> nir_def * {
                nir_def *d = as_u32(a0());
                nir_def *c0 = nir_channel(&b_, vec3, 0);
                nir_def *c1 = nir_channel(&b_, vec3, 1);
                nir_def *c2 = nir_channel(&b_, vec3, 2);
                nir_def *r = nir_imm_int(&b_, static_cast<int>(oob_val));
                r = nir_bcsel(&b_, nir_ieq_imm(&b_, d, 2), c2, r);
                r = nir_bcsel(&b_, nir_ieq_imm(&b_, d, 1), c1, r);
                r = nir_bcsel(&b_, nir_ieq_imm(&b_, d, 0), c0, r);
                return r;
            };
            nir_def *res32 = nullptr;
            if (starts_with(op, "air.get_global_id.")) {
                if (!a0()) return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, op + " missing dimension operand");
                nir_def *wgid = nir_load_workgroup_id(&b_);
                nir_def *wgs = nir_load_workgroup_size(&b_);
                nir_def *gid = nir_iadd(&b_, nir_imul(&b_, wgid, wgs), nir_load_local_invocation_id(&b_));
                res32 = pick_dim(gid, 0u);
            } else if (starts_with(op, "air.get_local_id.")) {
                if (!a0()) return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, op + " missing dimension operand");
                res32 = pick_dim(nir_load_local_invocation_id(&b_), 0u);
            } else if (starts_with(op, "air.get_group_id.")) {
                if (!a0()) return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, op + " missing dimension operand");
                res32 = pick_dim(nir_load_workgroup_id(&b_), 0u);
            } else if (starts_with(op, "air.get_local_size.") || starts_with(op, "air.get_enqueued_local_size.")) {
                if (!a0()) return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, op + " missing dimension operand");
                res32 = pick_dim(nir_load_workgroup_size(&b_), 1u);
            } else if (starts_with(op, "air.get_num_groups.")) {
                if (!a0()) return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, op + " missing dimension operand");
                res32 = pick_dim(nir_load_num_workgroups(&b_), 1u);
            } else if (starts_with(op, "air.get_global_size.")) {
                if (!a0()) return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, op + " missing dimension operand");
                nir_def *nwg = nir_load_num_workgroups(&b_);
                nir_def *wgs = nir_load_workgroup_size(&b_);
                nir_def *gs = nir_imul(&b_, nwg, wgs);
                res32 = pick_dim(gs, 1u);
            } else if (starts_with(op, "air.get_global_offset.")) {
                res32 = nir_imm_int(&b_, 0);
            } else if (starts_with(op, "air.get_work_dim")) {
                res32 = nir_imm_int(&b_, 3);
            } else if (starts_with(op, "air.get_local_linear_id")) {
                res32 = nir_load_local_invocation_index(&b_);
            } else {
                nir_def *wgs = nir_load_workgroup_size(&b_);
                nir_def *gid = nir_iadd(&b_, nir_imul(&b_, nir_load_workgroup_id(&b_), wgs),
                                        nir_load_local_invocation_id(&b_));
                nir_def *gs = nir_imul(&b_, nir_load_num_workgroups(&b_), wgs);
                nir_def *gx = nir_channel(&b_, gid, 0);
                nir_def *gy = nir_channel(&b_, gid, 1);
                nir_def *gz = nir_channel(&b_, gid, 2);
                nir_def *sx = nir_channel(&b_, gs, 0);
                nir_def *sy = nir_channel(&b_, gs, 1);
                res32 = nir_iadd(&b_, gx, nir_imul(&b_, sx, nir_iadd(&b_, gy, nir_imul(&b_, sy, gz))));
            }
            out.ssa = cast_sysval_to_type(res32, inst.type_id);
            return true;
        }

        // 6. simdgroup_matrix_8x8 & simdgroup_async_copy_2d intrinsics (Apple7/MPS paths)
        if (op == "air.get_null_simdgroup_event" || starts_with(op, "air.get_null_simdgroup_event.")) {
            out.ssa = nir_imm_int64(&b_, 0);
            return true;
        }
        if ((op == "air.is_null_simdgroup_event" || starts_with(op, "air.is_null_simdgroup_event.")) && a0()) {
            out.ssa = nir_ieq_imm(&b_, a0(), 0);
            return true;
        }
        if (op == "air.wait_simdgroup_events" || starts_with(op, "air.wait_simdgroup_events.")) {
            // async_copy already executes synchronously per-simdgroup; fence shared/device/global visibility across WG.
            meta_.uses_subgroups = true;
            meta_.uses_simdgroup_matrix = true;
            struct _nir_barrier_indices bidx{};
            bidx.execution_scope = SCOPE_SUBGROUP;
            bidx.memory_scope = SCOPE_WORKGROUP;
            bidx.memory_semantics = static_cast<nir_memory_semantics>(NIR_MEMORY_ACQ_REL);
            bidx.memory_modes = static_cast<nir_variable_mode>(
                nir_var_mem_shared | nir_var_mem_ssbo | nir_var_mem_global);
            _nir_build_barrier(&b_, bidx);
            return true;
        }
        if (starts_with(op, "air.simdgroup_async_copy_2d.") && args.size() >= 12 &&
            args[2].is_ptr && args[6].is_ptr && a0() && args[3].ssa && args[4].ssa && args[5].ssa && args[7].ssa && args[8].ssa && args[9].ssa && args[10].ssa) {
            func_uses_sgm_ = true;
            meta_.uses_subgroups = true;
            meta_.uses_simdgroup_matrix = true;
            uint64_t eb = 4u;
            (void)eval_const_u64(a0(), eb);
            const uint32_t elem_bytes = static_cast<uint32_t>(std::max<uint64_t>(1u, eb));
            uint32_t chunk_tid = 0u;
            uint32_t chunk_bytes = 1u;
            if ((elem_bytes % 4u) == 0u) {
                chunk_tid = find_int_tid(32u);
                if (chunk_tid != 0u) chunk_bytes = 4u;
            }
            if (chunk_tid == 0u && (elem_bytes % 2u) == 0u) {
                chunk_tid = find_int_tid(16u);
                if (chunk_tid != 0u) chunk_bytes = 2u;
            }
            if (chunk_tid == 0u) {
                chunk_tid = find_int_tid(8u);
                chunk_bytes = 1u;
            }
            if (chunk_tid == 0u) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, op + ": missing scalar integer type for async copy");
            }
            const uint32_t nchunks = elem_bytes / chunk_bytes;
            const uint32_t copy_bits = chunk_bytes * 8u;

            nir_def *sg_lane = nir_iand_imm(&b_, nir_load_subgroup_invocation(&b_), 31);
            nir_def *dst_row_s = as_u32(args[3].ssa);
            nir_def *dst_elm_s = as_u32(args[4].ssa);
            nir_def *dst_w = as_u32(nir_channel(&b_, args[5].ssa, 0));
            nir_def *dst_h = as_u32(nir_channel(&b_, args[5].ssa, 1));
            nir_def *src_row_s = as_u32(args[7].ssa);
            nir_def *src_elm_s = as_u32(args[8].ssa);
            nir_def *src_w = as_u32(nir_channel(&b_, args[9].ssa, 0));
            nir_def *src_h = as_u32(nir_channel(&b_, args[9].ssa, 1));
            nir_def *orig_x = as_u32(nir_channel(&b_, args[10].ssa, 0));
            nir_def *orig_y = as_u32(nir_channel(&b_, args[10].ssa, 1));
            nir_def *total_elems = nir_imul(&b_, dst_w, dst_h);

            nir_variable *idx_var = create_temp_var(glsl_uint_type(), "sg_ac_idx");
            nir_store_var(&b_, idx_var, sg_lane, 1u);
            std::vector<nir_variable *> tmp_vars(nchunks, nullptr);
            for (uint32_t c = 0; c < nchunks; ++c) {
                tmp_vars[c] = create_temp_var(glsl_type_for(chunk_tid), "sg_ac_tmp");
            }

            nir_loop *loop = nir_push_loop(&b_);
            nir_def *idx = nir_load_var(&b_, idx_var);
            nir_if *brk = nir_push_if(&b_, nir_uge(&b_, idx, total_elems));
            nir_jump(&b_, nir_jump_break);
            nir_pop_if(&b_, brk);

            nir_def *y = nir_udiv(&b_, idx, dst_w);
            nir_def *x = nir_umod(&b_, idx, dst_w);
            nir_def *sx = nir_iadd(&b_, orig_x, x);
            nir_def *sy = nir_iadd(&b_, orig_y, y);
            nir_def *in_bounds = nir_iand(&b_, nir_ult(&b_, sx, src_w), nir_ult(&b_, sy, src_h));

            nir_def *src_eidx = nir_iadd(&b_, nir_imul(&b_, sy, src_row_s), nir_imul(&b_, sx, src_elm_s));
            nir_def *dst_eidx = nir_iadd(&b_, nir_imul(&b_, y, dst_row_s), nir_imul(&b_, x, dst_elm_s));
            nir_def *src_boff = nir_imul_imm(&b_, nir_u2u64(&b_, src_eidx), static_cast<int64_t>(elem_bytes));
            nir_def *dst_boff = nir_imul_imm(&b_, nir_u2u64(&b_, dst_eidx), static_cast<int64_t>(elem_bytes));

            for (uint32_t c = 0; c < nchunks; ++c) {
                nir_store_var(&b_, tmp_vars[c], nir_imm_intN_t(&b_, 0, copy_bits), 1u);
            }
            nir_if *ib = nir_push_if(&b_, in_bounds);
            for (uint32_t c = 0; c < nchunks; ++c) {
                nir_def *off = c ? nir_iadd_imm(&b_, src_boff, static_cast<int64_t>(c * chunk_bytes)) : src_boff;
                AirVal lv;
                if (!lower_load(offset_ptr_bytes(args[6].ptr, off), chunk_tid, chunk_bytes, lv)) return false;
                nir_store_var(&b_, tmp_vars[c], lv.ssa, 1u);
            }
            nir_pop_if(&b_, ib);

            for (uint32_t c = 0; c < nchunks; ++c) {
                nir_def *off = c ? nir_iadd_imm(&b_, dst_boff, static_cast<int64_t>(c * chunk_bytes)) : dst_boff;
                AirVal sv;
                sv.type_id = chunk_tid;
                sv.ssa = nir_load_var(&b_, tmp_vars[c]);
                if (!lower_store(offset_ptr_bytes(args[2].ptr, off), sv, chunk_bytes)) return false;
            }

            nir_store_var(&b_, idx_var, nir_iadd_imm(&b_, idx, 32), 1u);
            nir_pop_loop(&b_, loop);

            out.ssa = nir_imm_int64(&b_, 1);
            return true;
        }
        if (starts_with(op, "air.simdgroup_matrix_8x8_init_filled.") && a0()) {
            func_uses_sgm_ = true;
            meta_.uses_subgroups = true;
            meta_.uses_simdgroup_matrix = true;
            out.ssa = nir_vec2(&b_, a0(), a0());
            return true;
        }
        if (starts_with(op, "air.simdgroup_matrix_8x8_init_diag.") && a0()) {
            func_uses_sgm_ = true;
            meta_.uses_subgroups = true;
            meta_.uses_simdgroup_matrix = true;
            nir_def *sg_lane = nullptr, *r = nullptr, *c0 = nullptr, *c1 = nullptr;
            sgm_coords(sg_lane, r, c0, c1);
            nir_def *v = a0();
            nir_def *zero = nir_imm_intN_t(&b_, 0, v->bit_size);
            nir_def *x = nir_bcsel(&b_, nir_ieq(&b_, r, c0), v, zero);
            nir_def *y = nir_bcsel(&b_, nir_ieq(&b_, r, c1), v, zero);
            out.ssa = nir_vec2(&b_, x, y);
            return true;
        }
        if (starts_with(op, "air.simdgroup_matrix_8x8_load.") && args.size() >= 4 &&
            args[0].is_ptr && a2() && args[3].ssa) {
            func_uses_sgm_ = true;
            meta_.uses_subgroups = true;
            meta_.uses_simdgroup_matrix = true;
            const uint32_t elem_tid = cur_mod_->types[inst.type_id].elem_type;
            const uint32_t elem_bytes = (is_bf16_type(elem_tid) || cur_mod_->types[elem_tid].kind == TypeKind::Half) ? 2u : 4u;
            nir_def *sg_lane = nullptr, *r = nullptr, *c0 = nullptr, *c1 = nullptr;
            sgm_coords(sg_lane, r, c0, c1);
            nir_def *col_s = nir_channel(&b_, a2(), 0);
            nir_def *row_s = nir_channel(&b_, a2(), 1);
            nir_def *orig_c = nir_channel(&b_, args[3].ssa, 0);
            nir_def *orig_r = nir_channel(&b_, args[3].ssa, 1);
            nir_def *gr = nir_iadd(&b_, orig_r, nir_u2u64(&b_, r));
            nir_def *gc0 = nir_iadd(&b_, orig_c, nir_u2u64(&b_, c0));
            nir_def *gc1 = nir_iadd(&b_, orig_c, nir_u2u64(&b_, c1));
            nir_def *r_term = nir_imul(&b_, gr, row_s);
            nir_def *d0 = nir_imul_imm(&b_, nir_iadd(&b_, nir_imul(&b_, gc0, col_s), r_term), static_cast<int64_t>(elem_bytes));
            nir_def *d1 = nir_imul_imm(&b_, nir_iadd(&b_, nir_imul(&b_, gc1, col_s), r_term), static_cast<int64_t>(elem_bytes));
            AirVal e0, e1;
            if (!lower_load(offset_ptr_bytes(args[0].ptr, d0), elem_tid, elem_bytes, e0) ||
                !lower_load(offset_ptr_bytes(args[0].ptr, d1), elem_tid, elem_bytes, e1)) {
                return false;
            }
            out.ssa = nir_vec2(&b_, e0.ssa, e1.ssa);
            return true;
        }
        if (starts_with(op, "air.simdgroup_matrix_8x8_store.") && args.size() >= 5 &&
            a0() && args[1].is_ptr && args[3].ssa && args[4].ssa) {
            func_uses_sgm_ = true;
            meta_.uses_subgroups = true;
            meta_.uses_simdgroup_matrix = true;
            const uint32_t elem_tid = cur_mod_->types[args[0].type_id].elem_type;
            const uint32_t elem_bytes = (is_bf16_type(elem_tid) || cur_mod_->types[elem_tid].kind == TypeKind::Half) ? 2u : 4u;
            nir_def *sg_lane = nullptr, *r = nullptr, *c0 = nullptr, *c1 = nullptr;
            sgm_coords(sg_lane, r, c0, c1);
            nir_def *col_s = nir_channel(&b_, args[3].ssa, 0);
            nir_def *row_s = nir_channel(&b_, args[3].ssa, 1);
            nir_def *orig_c = nir_channel(&b_, args[4].ssa, 0);
            nir_def *orig_r = nir_channel(&b_, args[4].ssa, 1);
            nir_def *gr = nir_iadd(&b_, orig_r, nir_u2u64(&b_, r));
            nir_def *gc0 = nir_iadd(&b_, orig_c, nir_u2u64(&b_, c0));
            nir_def *gc1 = nir_iadd(&b_, orig_c, nir_u2u64(&b_, c1));
            nir_def *r_term = nir_imul(&b_, gr, row_s);
            nir_def *d0 = nir_imul_imm(&b_, nir_iadd(&b_, nir_imul(&b_, gc0, col_s), r_term), static_cast<int64_t>(elem_bytes));
            nir_def *d1 = nir_imul_imm(&b_, nir_iadd(&b_, nir_imul(&b_, gc1, col_s), r_term), static_cast<int64_t>(elem_bytes));
            AirVal v0, v1;
            v0.type_id = elem_tid; v0.ssa = nir_channel(&b_, a0(), 0);
            v1.type_id = elem_tid; v1.ssa = nir_channel(&b_, a0(), 1);
            return lower_store(offset_ptr_bytes(args[1].ptr, d0), v0, elem_bytes) &&
                   lower_store(offset_ptr_bytes(args[1].ptr, d1), v1, elem_bytes);
        }
        if (starts_with(op, "air.simdgroup_matrix_8x8_multiply_accumulate.") && args.size() >= 3 &&
            a0() && a1() && a2()) {
            func_uses_sgm_ = true;
            meta_.uses_subgroups = true;
            meta_.uses_simdgroup_matrix = true;
            nir_def *sg_lane = nullptr, *r = nullptr, *c0 = nullptr, *c1 = nullptr;
            sgm_coords(sg_lane, r, c0, c1);
            nir_def *b0 = nir_i2b(&b_, nir_iand_imm(&b_, sg_lane, 1));
            nir_def *b1 = nir_i2b(&b_, nir_iand_imm(&b_, sg_lane, 2));
            nir_def *b2 = nir_i2b(&b_, nir_iand_imm(&b_, sg_lane, 4));
            nir_def *b3 = nir_i2b(&b_, nir_iand_imm(&b_, sg_lane, 8));
            nir_def *b4 = nir_i2b(&b_, nir_iand_imm(&b_, sg_lane, 16));

            auto shfl_x = [&](nir_def *v, uint32_t mask) -> nir_def * {
                return _nir_build_shuffle_xor(&b_, v, nir_imm_int(&b_, static_cast<int>(mask)));
            };

            const bool a_bf16 = bf16_lowering_enabled() && is_bf16_type(args[0].type_id);
            const bool b_bf16 = bf16_lowering_enabled() && is_bf16_type(args[1].type_id);
            const bool c_bf16 = bf16_lowering_enabled() && is_bf16_type(args[2].type_id);
            const bool d_bf16 = bf16_lowering_enabled() && is_bf16_type(inst.type_id);
            const bool d_is_f32 = (cur_mod_->types[cur_mod_->types[inst.type_id].elem_type].kind == TypeKind::Float);
            const bool acc_f32 = d_is_f32 || d_bf16 || c_bf16 || a_bf16 || b_bf16 ||
                                 (a0()->bit_size == 32) || (a1()->bit_size == 32) || (a2()->bit_size == 32) ||
                                 !opts_.allow_fp16;

            // Gather A[my_r, 0..7] using 3 constant-mask shuffle_xor ops per 32b slot.
            nir_def *a_vals[8]{};
            if (a0()->bit_size == 16) {
                nir_def *ap = nir_pack_32_2x16(&b_, a0());
                nir_def *ap_x8 = shfl_x(ap, 8u);
                nir_def *alo = nir_bcsel(&b_, b3, ap_x8, ap);
                nir_def *ahi = nir_bcsel(&b_, b3, ap, ap_x8);
                nir_def *alo_x1 = shfl_x(alo, 1u);
                nir_def *ahi_x1 = shfl_x(ahi, 1u);
                nir_def *pairs[4] = {
                    nir_bcsel(&b_, b0, alo_x1, alo),
                    nir_bcsel(&b_, b0, alo, alo_x1),
                    nir_bcsel(&b_, b0, ahi_x1, ahi),
                    nir_bcsel(&b_, b0, ahi, ahi_x1),
                };
                for (int q = 0; q < 4; ++q) {
                    a_vals[2 * q + 0] = nir_unpack_32_2x16_split_x(&b_, pairs[q]);
                    a_vals[2 * q + 1] = nir_unpack_32_2x16_split_y(&b_, pairs[q]);
                }
            } else {
                for (int comp = 0; comp < 2; ++comp) {
                    nir_def *ac = nir_channel(&b_, a0(), comp);
                    nir_def *ac_x8 = shfl_x(ac, 8u);
                    nir_def *alo = nir_bcsel(&b_, b3, ac_x8, ac);
                    nir_def *ahi = nir_bcsel(&b_, b3, ac, ac_x8);
                    nir_def *alo_x1 = shfl_x(alo, 1u);
                    nir_def *ahi_x1 = shfl_x(ahi, 1u);
                    a_vals[0 + comp] = nir_bcsel(&b_, b0, alo_x1, alo);
                    a_vals[2 + comp] = nir_bcsel(&b_, b0, alo, alo_x1);
                    a_vals[4 + comp] = nir_bcsel(&b_, b0, ahi_x1, ahi);
                    a_vals[6 + comp] = nir_bcsel(&b_, b0, ahi, ahi_x1);
                }
            }

            // Gather B[0..7, my_c0..c1] using 7 constant-mask shuffle_xor ops per 32b slot.
            nir_def *b_x[8]{}, *b_y[8]{};
            if (a1()->bit_size == 16) {
                nir_def *bp = nir_pack_32_2x16(&b_, a1());
                nir_def *bp_x2 = shfl_x(bp, 2u);
                nir_def *bx0 = nir_bcsel(&b_, b1, bp_x2, bp);
                nir_def *bx1 = nir_bcsel(&b_, b1, bp, bp_x2);
                nir_def *bx0_x4 = shfl_x(bx0, 4u);
                nir_def *bx1_x4 = shfl_x(bx1, 4u);
                nir_def *lo4[4] = {
                    nir_bcsel(&b_, b2, bx0_x4, bx0),
                    nir_bcsel(&b_, b2, bx1_x4, bx1),
                    nir_bcsel(&b_, b2, bx0, bx0_x4),
                    nir_bcsel(&b_, b2, bx1, bx1_x4),
                };
                for (int k = 0; k < 4; ++k) {
                    nir_def *px = shfl_x(lo4[k], 16u);
                    nir_def *row_lo = nir_bcsel(&b_, b4, px, lo4[k]);
                    nir_def *row_hi = nir_bcsel(&b_, b4, lo4[k], px);
                    b_x[0 + k] = nir_unpack_32_2x16_split_x(&b_, row_lo);
                    b_y[0 + k] = nir_unpack_32_2x16_split_y(&b_, row_lo);
                    b_x[4 + k] = nir_unpack_32_2x16_split_x(&b_, row_hi);
                    b_y[4 + k] = nir_unpack_32_2x16_split_y(&b_, row_hi);
                }
            } else {
                for (int comp = 0; comp < 2; ++comp) {
                    nir_def *bc = nir_channel(&b_, a1(), comp);
                    nir_def *bc_x2 = shfl_x(bc, 2u);
                    nir_def *bx0 = nir_bcsel(&b_, b1, bc_x2, bc);
                    nir_def *bx1 = nir_bcsel(&b_, b1, bc, bc_x2);
                    nir_def *bx0_x4 = shfl_x(bx0, 4u);
                    nir_def *bx1_x4 = shfl_x(bx1, 4u);
                    nir_def *lo4[4] = {
                        nir_bcsel(&b_, b2, bx0_x4, bx0),
                        nir_bcsel(&b_, b2, bx1_x4, bx1),
                        nir_bcsel(&b_, b2, bx0, bx0_x4),
                        nir_bcsel(&b_, b2, bx1, bx1_x4),
                    };
                    nir_def **dst = (comp == 0) ? b_x : b_y;
                    for (int k = 0; k < 4; ++k) {
                        nir_def *px = shfl_x(lo4[k], 16u);
                        dst[0 + k] = nir_bcsel(&b_, b4, px, lo4[k]);
                        dst[4 + k] = nir_bcsel(&b_, b4, lo4[k], px);
                    }
                }
            }

            auto to_acc = [&](nir_def *v, bool is_bf16) -> nir_def * {
                if (is_bf16) return bf16_to_f32(v);
                if (acc_f32 && v->bit_size == 16) return nir_f2f32(&b_, v);
                if (!acc_f32 && v->bit_size == 32) return nir_f2f16(&b_, v);
                return v;
            };
            nir_def *acc_x = to_acc(nir_channel(&b_, a2(), 0), c_bf16);
            nir_def *acc_y = to_acc(nir_channel(&b_, a2(), 1), c_bf16);
            for (int m = 0; m < 8; ++m) {
                nir_def *am = to_acc(a_vals[m], a_bf16);
                nir_def *bx = to_acc(b_x[m], b_bf16);
                nir_def *by = to_acc(b_y[m], b_bf16);
                acc_x = nir_fmad(&b_, am, bx, acc_x);
                acc_y = nir_fmad(&b_, am, by, acc_y);
            }
            if (d_bf16) {
                acc_x = f32_to_bf16(acc_x);
                acc_y = f32_to_bf16(acc_y);
            } else if (!d_is_f32 && opts_.allow_fp16 && acc_x->bit_size == 32) {
                acc_x = nir_f2f16(&b_, acc_x);
                acc_y = nir_f2f16(&b_, acc_y);
            }
            out.ssa = nir_vec2(&b_, acc_x, acc_y);
            return true;
        }

        // Contract 7 strict honesty: never silently drop an unsupported intrinsic!
        return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "unsupported AIR/LLVM intrinsic: " + name);
    }

    bool emit_stage_outputs(const AirVal &ret_val) {
        return emit_stage_outputs_list(entry_.outputs, ret_val);
    }

    bool emit_stage_outputs_list(const std::vector<AirOutputMeta> &outputs_list, const AirVal &ret_val) {
        if (entry_.stage == AirStage::Compute) return true;
        uint32_t next_vvar = 0;
        uint32_t next_fout = 0;
        std::unordered_set<uint32_t> explicit_vvars;
        bool has_vpos_out = false;
        if (entry_.stage == AirStage::Vertex) {
            for (const auto &om : outputs_list) {
                if (om.fc_pred_global_val_id != UINT32_MAX) {
                    uint32_t pv = 1;
                    if (eval_static_global_u32(om.fc_pred_global_val_id, pv) && pv == 0u) continue;
                }
                if (om.kind == AirOutputKind::Position) {
                    has_vpos_out = true;
                    continue;
                }
                if (om.kind != AirOutputKind::VertexOutput) continue;
                uint32_t locn = 0;
                if (parse_user_locn_tag(om.stage_io_tag, locn)) {
                    explicit_vvars.insert(locn);
                }
            }
        }
        // Reserve driver_location base=0 for VARYING_SLOT_POS (enum 0) so Mesa's
        // ir3 `lower_binning` stripping non-position outputs never leaves a zeroed
        // `so->outputs[0] = {slot=0 (VARYING_SLOT_POS), regid=0xFC}` hole!
        uint32_t next_vout = has_vpos_out ? 1u : 0u;
        std::vector<nir_def *> clip_dists;
        std::vector<nir_def *> psize_vals;
        uint32_t psize_tid = 0;

        auto emit_one = [&](const AirOutputMeta &raw_om, const AirVal &val) -> bool {
            AirOutputMeta om = raw_om;
            if (om.fc_pred_global_val_id != UINT32_MAX) {
                uint32_t pv = 1;
                if (eval_static_global_u32(om.fc_pred_global_val_id, pv) && pv == 0u) {
                    return true; // Output predicated off by Metal function constant
                }
            }
            if (om.rt_index_global_val_id != UINT32_MAX) {
                uint32_t rv = 0;
                if (!eval_static_global_u32(om.rt_index_global_val_id, rv)) {
                    return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                                "unable to evaluate dynamic [[color(expr)]] output index");
                }
                om.rt_index = rv;
            }
            if (om.rt_color_idx_global_val_id != UINT32_MAX) {
                uint32_t cv = 0;
                if (!eval_static_global_u32(om.rt_color_idx_global_val_id, cv)) {
                    return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                                "unable to evaluate dynamic [[index(expr)]] output index");
                }
                om.rt_color_idx = cv;
            }
            if (entry_.stage == AirStage::Vertex && om.kind == AirOutputKind::PointSize) {
                if (val.ssa) {
                    nir_def *ps = (val.ssa->bit_size == 16) ? nir_f2f32(&b_, val.ssa) : val.ssa;
                    if (ps->num_components > 1) ps = nir_channel(&b_, ps, 0);
                    psize_vals.push_back(ps);
                    psize_tid = val.type_id;
                }
                return true;
            }
            if (entry_.stage == AirStage::Vertex && om.kind == AirOutputKind::ClipDistance) {
                auto append_clip = [&](nir_def *cd) {
                    if (!cd) return;
                    if (cd->bit_size == 16) cd = nir_f2f32(&b_, cd);
                    for (unsigned ci = 0; ci < cd->num_components && clip_dists.size() < 8u; ++ci) {
                        clip_dists.push_back((cd->num_components > 1) ? nir_channel(&b_, cd, ci) : cd);
                    }
                };
                if (val.is_agg) {
                    for (const auto &el : val.agg) append_clip(el.ssa);
                } else {
                    append_clip(val.ssa);
                }
                return true;
            }
            if (!val.ssa) return true;
            nir_def *v = val.ssa;
            const uint32_t nc = v->num_components;
            const uint32_t wrmask = (1u << nc) - 1u;
            struct _nir_store_output_indices idx{};
            idx.range = 1;
            idx.write_mask = wrmask;
            idx.component = 0;
            idx.src_type = nir_alu_type_for(val.type_id);

            if (entry_.stage == AirStage::Vertex) {
                // On Adreno A6XX/A7XX, SP_VS_OUTPUT_REG has no HALF_PRECISION bit and VPC
                // interpolators are always 32-bit full registers (rN.c). Always widen <32-bit
                // VS outputs to 32-bit before store_output (v8 / #403).
                if (v->bit_size < 32u) {
                    if (is_fp_type(val.type_id)) {
                        v = nir_f2f32(&b_, v);
                        idx.src_type = nir_type_float32;
                    } else if (v->bit_size == 1u) {
                        v = nir_b2i32(&b_, v);
                        idx.src_type = nir_type_uint32;
                    } else {
                        const bool is_signed_int =
                            starts_with(om.type_name, "char") || starts_with(om.type_name, "short");
                        v = is_signed_int ? nir_i2i32(&b_, v) : nir_u2u32(&b_, v);
                        idx.src_type = is_signed_int ? nir_type_int32 : nir_type_uint32;
                    }
                }
                if (om.kind == AirOutputKind::Position) {
                    idx.base = 0;
                    idx.io_semantics.location = VARYING_SLOT_POS;
                } else {
                    idx.base = static_cast<int>(next_vout++);
                    if (om.kind == AirOutputKind::PointSize) {
                        idx.io_semantics.location = VARYING_SLOT_PSIZ;
                    } else if (om.kind == AirOutputKind::Layer) {
                        idx.io_semantics.location = VARYING_SLOT_LAYER;
                    } else if (om.kind == AirOutputKind::ViewportIndex) {
                        idx.io_semantics.location = VARYING_SLOT_VIEWPORT;
                    } else {
                        uint32_t vloc = 0;
                        uint32_t parsed_locn = 0;
                        if (parse_user_locn_tag(om.stage_io_tag, parsed_locn)) {
                            if (parsed_locn >= 32u) {
                                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                                            "vertex output varying location out of range: " + om.stage_io_tag);
                            }
                            vloc = parsed_locn;
                        } else {
                            while (explicit_vvars.count(next_vvar)) ++next_vvar;
                            if (next_vvar >= 32u) {
                                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                                            "vertex shader exceeds 32 varying output slots");
                            }
                            vloc = next_vvar++;
                        }
                        idx.io_semantics.location = VARYING_SLOT_VAR0 + vloc;
                        if (starts_with(om.stage_io_tag, "user(") || starts_with(om.stage_io_tag, "generated(")) {
                            meta_.output_name_by_slot[idx.io_semantics.location] = om.stage_io_tag;
                        }
                    }
                }
                idx.io_semantics.num_slots = 1;
                meta_.output_compmask_by_slot[idx.io_semantics.location] = wrmask;
                _nir_build_store_output(&b_, v, nir_imm_int(&b_, 0), idx);
                b_.shader->num_outputs = std::max(b_.shader->num_outputs, static_cast<unsigned>(idx.base + 1));
                return true;
            }
            if (entry_.stage == AirStage::Fragment) {
                // Dense idx.base (0, 1, 2, ...) prevents zero-initialized slot holes whose slot==0
                // collides with FRAG_RESULT_DEPTH (0) inside ir3_find_output_regid()!
                if (om.kind == AirOutputKind::RenderTarget) {
                    idx.base = static_cast<int>(next_fout++);
                    idx.io_semantics.location = FRAG_RESULT_DATA0 + om.rt_index;
                    idx.io_semantics.dual_source_blend_index = om.rt_color_idx;
                } else if (om.kind == AirOutputKind::Depth) {
                    idx.base = static_cast<int>(next_fout++);
                    idx.io_semantics.location = FRAG_RESULT_DEPTH;
                } else if (om.kind == AirOutputKind::SampleMask) {
                    idx.base = static_cast<int>(next_fout++);
                    idx.io_semantics.location = FRAG_RESULT_SAMPLE_MASK;
                } else if (om.kind == AirOutputKind::Stencil) {
                    idx.base = static_cast<int>(next_fout++);
                    idx.io_semantics.location = FRAG_RESULT_STENCIL;
                } else {
                    return true;
                }
                idx.io_semantics.num_slots = 1;
                meta_.output_compmask_by_slot[idx.io_semantics.location] = wrmask;
                _nir_build_store_output(&b_, v, nir_imm_int(&b_, 0), idx);
                b_.shader->num_outputs = std::max(b_.shader->num_outputs, static_cast<unsigned>(idx.base + 1));
                return true;
            }
            return true;
        };

        if (ret_val.is_agg) {
            for (const auto &om : outputs_list) {
                if (om.struct_elem_index < ret_val.agg.size()) {
                    if (!emit_one(om, ret_val.agg[om.struct_elem_index])) return false;
                }
            }
        } else if (!outputs_list.empty()) {
            if (!emit_one(outputs_list[0], ret_val)) return false;
        }

        if (entry_.stage == AirStage::Vertex && !psize_vals.empty()) {
            // Coalesce multiple [[point_size]] struct fields (e.g., QuartzCore point_size_per +
            // point_size_lin) into a single VARYING_SLOT_PSIZ output!
            nir_def *ps = psize_vals[0];
            for (size_t pi = 1; pi < psize_vals.size(); ++pi) {
                nir_def *cand = psize_vals[pi];
                ps = nir_bcsel(&b_, nir_flt(&b_, nir_imm_float(&b_, 0.0f), ps), ps, cand);
            }
            struct _nir_store_output_indices idx{};
            idx.base = static_cast<int>(next_vout++);
            idx.range = 1;
            idx.write_mask = 0x1u;
            idx.component = 0;
            idx.src_type = psize_tid ? nir_alu_type_for(psize_tid) : nir_type_float32;
            idx.io_semantics.location = VARYING_SLOT_PSIZ;
            idx.io_semantics.num_slots = 1;
            meta_.output_compmask_by_slot[VARYING_SLOT_PSIZ] = 0x1u;
            _nir_build_store_output(&b_, ps, nir_imm_int(&b_, 0), idx);
            b_.shader->num_outputs = std::max(b_.shader->num_outputs, static_cast<unsigned>(idx.base + 1));
        }

        if (entry_.stage == AirStage::Vertex && !clip_dists.empty()) {
            const uint32_t total_clips = static_cast<uint32_t>(std::min<size_t>(clip_dists.size(), 8u));
            b_.shader->info.clip_distance_array_size = static_cast<uint8_t>(total_clips);
            for (uint32_t grp = 0; grp * 4u < total_clips; ++grp) {
                const uint32_t cnt = std::min<uint32_t>(4u, total_clips - grp * 4u);
                nir_def *vec = (cnt == 1u) ? clip_dists[grp * 4u] : nir_vec(&b_, &clip_dists[grp * 4u], cnt);
                const uint32_t wrmask = (1u << cnt) - 1u;
                struct _nir_store_output_indices idx{};
                idx.base = static_cast<int>(next_vout++);
                idx.range = 1;
                idx.write_mask = wrmask;
                idx.component = 0;
                idx.src_type = nir_type_float32;
                idx.io_semantics.location = (grp == 0u) ? VARYING_SLOT_CLIP_DIST0 : VARYING_SLOT_CLIP_DIST1;
                idx.io_semantics.num_slots = 1;
                meta_.output_compmask_by_slot[idx.io_semantics.location] = wrmask;
                _nir_build_store_output(&b_, vec, nir_imm_int(&b_, 0), idx);
                b_.shader->num_outputs = std::max(b_.shader->num_outputs, static_cast<unsigned>(idx.base + 1));
            }
        }
        return true;
    }

    bool lower_non_term_inst(const AirFunction &fn,
                             const AirInst &inst,
                             std::unordered_map<uint32_t, AirVal> &vals) {
        if (!bf16_lowering_enabled()) {
            if (type_uses_bfloat(inst.type_id) || (inst.aux_type_id != 0u && type_uses_bfloat(inst.aux_type_id))) {
                return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "unsupported LLVM bfloat instruction (BF16 lowering not implemented)");
            }
            for (uint32_t op_id : inst.operands) {
                auto vit = vals.find(op_id);
                if (vit != vals.end()) {
                    if (type_uses_bfloat(vit->second.type_id)) {
                        return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "unsupported LLVM bfloat operand (BF16 lowering not implemented)");
                    }
                } else if (const AirConstant *mc = cur_mod_->lookup_constant(&fn, op_id)) {
                    if (type_uses_bfloat(mc->type_id)) {
                        return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "unsupported LLVM bfloat constant operand (BF16 lowering not implemented)");
                    }
                }
            }
        }
        // Metal Shading Language allows FP contraction (fmul+fadd -> fma/mad) by default even
        // when fast_math is disabled (#pragma STDC FP_CONTRACT ON), matching SPIR-V/Vulkan unless
        // NoContraction is explicitly requested. Keep nir_fp_no_reassoc | nir_fp_no_transform when
        // fast_math is off, without setting nir_fp_no_contract so ir3 emits mad.f32/mad.f16.
        static constexpr nir_fp_math_control kNoFastMathAllowContract =
            static_cast<nir_fp_math_control>(nir_fp_no_reassoc | nir_fp_no_transform);
        b_.fp_math_ctrl = (inst.flags != 0 || cur_mod_->fast_math_enabled)
            ? nir_fp_fast_math
            : kNoFastMathAllowContract;
        AirVal res;
        res.type_id = inst.type_id;

        switch (inst.kind) {
            case InstKind::Phi:
                // Handled by CFG phi temp variables!
                return true;
            case InstKind::BinOp: {
                AirVal lv = get_val(fn, vals, inst.operands[0]);
                AirVal rv = get_val(fn, vals, inst.operands[1]);
                if (!lv.ssa || !rv.ssa) return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "BinOp missing SSA operand");
                nir_def *a = lv.ssa, *c = rv.ssa;
                const bool bf16 = bf16_lowering_enabled() && is_bf16_type(inst.type_id);
                const bool fp = is_fp_type(inst.type_id) || bf16;
                if (fp) {
                    if (bf16) { a = bf16_to_f32(a); c = bf16_to_f32(c); }
                    switch (inst.opcode) {
                        case 0: res.ssa = nir_fadd(&b_, a, c); break;
                        case 1: res.ssa = nir_fsub(&b_, a, c); break;
                        case 2: res.ssa = nir_fmul(&b_, a, c); break;
                        case 3: case 4: res.ssa = nir_fdiv(&b_, a, c); break;
                        case 5: case 6: res.ssa = nir_frem(&b_, a, c); break;
                        default: return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "unsupported FP BinOp " + std::to_string(inst.opcode));
                    }
                    if (bf16 && res.ssa) res.ssa = f32_to_bf16(res.ssa);
                } else {
                    switch (inst.opcode) {
                        case 0:  res.ssa = nir_iadd(&b_, a, c); break;
                        case 1:  res.ssa = nir_isub(&b_, a, c); break;
                        case 2:  res.ssa = nir_imul(&b_, a, c); break;
                        case 3:  res.ssa = nir_udiv(&b_, a, c); break;
                        case 4:  res.ssa = nir_idiv(&b_, a, c); break;
                        case 5:  res.ssa = nir_umod(&b_, a, c); break;
                        case 6:  res.ssa = nir_irem(&b_, a, c); break;
                        case 7:  res.ssa = nir_ishl(&b_, a, as_u32(c)); break;
                        case 8:  res.ssa = nir_ushr(&b_, a, as_u32(c)); break;
                        case 9:  res.ssa = nir_ishr(&b_, a, as_u32(c)); break;
                        case 10: res.ssa = nir_iand(&b_, a, c); break;
                        case 11: res.ssa = nir_ior(&b_, a, c); break;
                        case 12: res.ssa = nir_ixor(&b_, a, c); break;
                        default: return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "unsupported Int BinOp " + std::to_string(inst.opcode));
                    }
                }
                vals[inst.value_id] = std::move(res);
                return true;
            }
            case InstKind::UnOp: {
                AirVal av = get_val(fn, vals, inst.operands[0]);
                if (!av.ssa) return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "UnOp missing SSA operand");
                if (inst.opcode == 0) {
                    if (bf16_lowering_enabled() && is_bf16_type(inst.type_id)) {
                        res.ssa = nir_ixor(&b_, av.ssa, nir_imm_intN_t(&b_, 0x8000u, 16));
                    } else {
                        res.ssa = nir_fneg(&b_, av.ssa);
                    }
                    vals[inst.value_id] = std::move(res);
                    return true;
                }
                return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "unsupported UnOp " + std::to_string(inst.opcode));
            }
            case InstKind::Cast: {
                AirVal sv = get_val(fn, vals, inst.operands[0]);
                if (!lower_cast_val(sv, inst.type_id, inst.opcode, res)) return false;
                vals[inst.value_id] = std::move(res);
                return true;
            }
            case InstKind::Cmp: {
                AirVal lv = get_val(fn, vals, inst.operands[0]);
                AirVal rv = get_val(fn, vals, inst.operands[1]);
                if (lv.is_ptr && rv.is_ptr) {
                    // B1-P0.4: Check null_tex_cond FIRST before recursing into Selected leaves!
                    auto ptr_is_null = [&](auto &self, const PointerRef &p) -> nir_def * {
                        if (p.null_tex_cond) return p.null_tex_cond;
                        switch (p.kind) {
                            case PtrKind::Invalid:
                                return nir_imm_true(&b_);
                            case PtrKind::Texture:
                                return nir_imm_bool(&b_, p.is_null_tex);
                            case PtrKind::GlobalAddr:
                                return nir_ieq_imm(&b_, effective_global_va(p), 0);
                            case PtrKind::DeviceBuffer:
                            case PtrKind::ConstantBuffer:
                            case PtrKind::ArgumentBuffer: {
                                if (nir_def *va = materialize_buffer_va(p)) {
                                    return nir_ieq_imm(&b_, va, 0);
                                }
                                if (p.kind == PtrKind::DeviceBuffer) {
                                    // Graphics stages (VS/FS) do not carry compute's __nm_buf_va_table,
                                    // while NativeAdrenoMetalV2 zeroes unbound DeviceBuffer descriptors
                                    // (Turnip null SSBO) and packs bound DeviceBuffers with elements >= 1.
                                    // resinfo.b (get_ssbo_size) returns 0 iff the slot is unbound/null.
                                    if (opts_.bindless) meta_.uses_bindless = true;
                                    nir_def *buf = opts_.bindless
                                                       ? make_bindless_handle(stage_desc_set(), p.desc_slot)
                                                       : nir_imm_int(&b_, static_cast<int>(p.metal_index));
                                    struct _nir_get_ssbo_size_indices sidx{};
                                    nir_def *sz = _nir_build_get_ssbo_size(&b_, 32, buf, sidx);
                                    return nir_ieq_imm(&b_, sz, 0);
                                }
                                return nullptr;
                            }
                            case PtrKind::LocalAlloca:
                            case PtrKind::ConstGlobalData:
                            case PtrKind::FuncConstGlobal:
                            case PtrKind::FunctionRef:
                            case PtrKind::Sampler:
                            case PtrKind::InlineSampler:
                            case PtrKind::ThreadgroupBuffer:
                            case PtrKind::VisibleFuncTable:
                            case PtrKind::BufferArray:
                                return nir_imm_false(&b_);
                            case PtrKind::Selected: {
                                if (!p.sel_cond || !p.sel_true || !p.sel_false) return nullptr;
                                nir_def *tn = self(self, *p.sel_true);
                                nir_def *fn_c = self(self, *p.sel_false);
                                if (!tn || !fn_c) return nullptr;
                                return nir_bcsel(&b_, p.sel_cond, tn, fn_c);
                            }
                            default:
                                return nullptr;
                        }
                    };
                    if (inst.opcode == 32 || inst.opcode == 33) {
                        const bool is_ne = (inst.opcode == 33);
                        auto cmp_ptrs_eq = [&](auto &self, const PointerRef &a, const PointerRef &b) -> nir_def * {
                            if (a.kind == PtrKind::Invalid && b.kind == PtrKind::Invalid) {
                                return nir_imm_true(&b_);
                            }
                            if (a.kind == PtrKind::Invalid) return ptr_is_null(ptr_is_null, b);
                            if (b.kind == PtrKind::Invalid) return ptr_is_null(ptr_is_null, a);
                            if (a.kind == PtrKind::Selected && a.sel_cond && a.sel_true && a.sel_false) {
                                PointerRef at = *a.sel_true, af = *a.sel_false;
                                if (!at.byte_offset) at.byte_offset = a.byte_offset;
                                if (!af.byte_offset) af.byte_offset = a.byte_offset;
                                nir_def *te = self(self, at, b);
                                nir_def *fe = self(self, af, b);
                                if (!te || !fe) return nullptr;
                                nir_def *sel = nir_bcsel(&b_, a.sel_cond, te, fe);
                                if (a.null_tex_cond) {
                                    nir_def *bn = ptr_is_null(ptr_is_null, b);
                                    if (!bn) return nullptr;
                                    sel = nir_bcsel(&b_, a.null_tex_cond, bn, sel);
                                }
                                return sel;
                            }
                            if (b.kind == PtrKind::Selected && b.sel_cond && b.sel_true && b.sel_false) {
                                PointerRef bt = *b.sel_true, bf = *b.sel_false;
                                if (!bt.byte_offset) bt.byte_offset = b.byte_offset;
                                if (!bf.byte_offset) bf.byte_offset = b.byte_offset;
                                nir_def *te = self(self, a, bt);
                                nir_def *fe = self(self, a, bf);
                                if (!te || !fe) return nullptr;
                                nir_def *sel = nir_bcsel(&b_, b.sel_cond, te, fe);
                                if (b.null_tex_cond) {
                                    nir_def *an = ptr_is_null(ptr_is_null, a);
                                    if (!an) return nullptr;
                                    sel = nir_bcsel(&b_, b.null_tex_cond, an, sel);
                                }
                                return sel;
                            }
                            nir_def *base_eq = nullptr;
                            if (a.kind == PtrKind::GlobalAddr && b.kind == PtrKind::GlobalAddr) {
                                base_eq = nir_ieq(&b_, effective_global_va(a), effective_global_va(b));
                            } else if (ptr_same_storage_base(a, b)) {
                                nir_def *lo = a.byte_offset ? a.byte_offset : nir_imm_int(&b_, 0);
                                nir_def *ro = b.byte_offset ? b.byte_offset : nir_imm_int(&b_, 0);
                                base_eq = nir_ieq(&b_, lo, ro);
                            } else if (can_materialize_buffer_va(a) && can_materialize_buffer_va(b)) {
                                nir_def *va_a = materialize_buffer_va(a);
                                nir_def *va_b = materialize_buffer_va(b);
                                if (va_a && va_b) {
                                    base_eq = nir_ieq(&b_, va_a, va_b);
                                }
                            } else if ((a.kind == PtrKind::LocalAlloca && b.kind == PtrKind::LocalAlloca &&
                                        a.local_var && b.local_var && a.local_var != b.local_var) ||
                                       (a.kind == PtrKind::ConstGlobalData && b.kind == PtrKind::ConstGlobalData &&
                                        a.metal_index != b.metal_index) ||
                                       (a.kind == PtrKind::LocalAlloca && b.kind != PtrKind::LocalAlloca) ||
                                       (b.kind == PtrKind::LocalAlloca && a.kind != PtrKind::LocalAlloca)) {
                                base_eq = nir_imm_false(&b_);
                            }
                            if (!base_eq) return nullptr;
                            if (a.null_tex_cond || b.null_tex_cond) {
                                nir_def *an = a.null_tex_cond ? a.null_tex_cond : nir_imm_false(&b_);
                                nir_def *bn = b.null_tex_cond ? b.null_tex_cond : nir_imm_false(&b_);
                                nir_def *both_null = nir_iand(&b_, an, bn);
                                nir_def *either_null = nir_ior(&b_, an, bn);
                                return nir_bcsel(&b_, either_null, both_null, base_eq);
                            }
                            return base_eq;
                        };
                        if (nir_def *eq = cmp_ptrs_eq(cmp_ptrs_eq, lv.ptr, rv.ptr)) {
                            res.ssa = is_ne ? nir_inot(&b_, eq) : eq;
                            vals[inst.value_id] = std::move(res);
                            return true;
                        }
                    }
                    if (inst.opcode >= 34 && inst.opcode <= 41 &&
                        (ptr_same_storage_base(lv.ptr, rv.ptr) ||
                         (can_materialize_buffer_va(lv.ptr) && can_materialize_buffer_va(rv.ptr)))) {
                        nir_def *lo = nullptr;
                        nir_def *ro = nullptr;
                        if (ptr_same_storage_base(lv.ptr, rv.ptr)) {
                            lo = lv.ptr.byte_offset ? lv.ptr.byte_offset : nir_imm_int(&b_, 0);
                            ro = rv.ptr.byte_offset ? rv.ptr.byte_offset : nir_imm_int(&b_, 0);
                        } else {
                            lo = materialize_buffer_va(lv.ptr);
                            ro = materialize_buffer_va(rv.ptr);
                        }
                        if (lo && ro) {
                            switch (inst.opcode) {
                                case 34: res.ssa = nir_ult(&b_, ro, lo); break;
                                case 35: res.ssa = nir_uge(&b_, lo, ro); break;
                                case 36: res.ssa = nir_ult(&b_, lo, ro); break;
                                case 37: res.ssa = nir_uge(&b_, ro, lo); break;
                                case 38: res.ssa = nir_ilt(&b_, ro, lo); break;
                                case 39: res.ssa = nir_ige(&b_, lo, ro); break;
                                case 40: res.ssa = nir_ilt(&b_, lo, ro); break;
                                case 41: res.ssa = nir_ige(&b_, ro, lo); break;
                                default: break;
                            }
                            vals[inst.value_id] = std::move(res);
                            return true;
                        }
                    }
                }
                if (!lv.ssa || !rv.ssa) return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "Cmp missing SSA operand");
                nir_def *a = lv.ssa, *c = rv.ssa;
                if (bf16_lowering_enabled() && inst.opcode <= 15u &&
                    (is_bf16_type(lv.type_id) || is_bf16_type(rv.type_id))) {
                    a = bf16_to_f32(a);
                    c = bf16_to_f32(c);
                }
                const uint32_t nc = a->num_components;
                switch (inst.opcode) {
                    case 0:  res.ssa = nir_imm_zero(&b_, nc, 1); break;
                    case 1:  res.ssa = nir_feq(&b_, a, c); break;
                    case 2:  res.ssa = nir_flt(&b_, c, a); break;
                    case 3:  res.ssa = nir_fge(&b_, a, c); break;
                    case 4:  res.ssa = nir_flt(&b_, a, c); break;
                    case 5:  res.ssa = nir_fge(&b_, c, a); break;
                    case 6:  res.ssa = nir_iand(&b_, nir_fneu(&b_, a, c), nir_iand(&b_, nir_feq(&b_, a, a), nir_feq(&b_, c, c))); break;
                    case 7:  res.ssa = nir_iand(&b_, nir_feq(&b_, a, a), nir_feq(&b_, c, c)); break;
                    case 8:  res.ssa = nir_ior(&b_, nir_fneu(&b_, a, a), nir_fneu(&b_, c, c)); break;
                    case 9:  res.ssa = nir_ior(&b_, nir_feq(&b_, a, c), nir_ior(&b_, nir_fneu(&b_, a, a), nir_fneu(&b_, c, c))); break;
                    case 10: res.ssa = nir_inot(&b_, nir_fge(&b_, c, a)); break;
                    case 11: res.ssa = nir_inot(&b_, nir_flt(&b_, a, c)); break;
                    case 12: res.ssa = nir_inot(&b_, nir_fge(&b_, a, c)); break;
                    case 13: res.ssa = nir_inot(&b_, nir_flt(&b_, c, a)); break;
                    case 14: res.ssa = nir_fneu(&b_, a, c); break;
                    case 15: res.ssa = nir_imm_true(&b_); break;
                    case 32: res.ssa = nir_ieq(&b_, a, c); break;
                    case 33: res.ssa = nir_ine(&b_, a, c); break;
                    case 34: res.ssa = nir_ult(&b_, c, a); break;
                    case 35: res.ssa = nir_uge(&b_, a, c); break;
                    case 36: res.ssa = nir_ult(&b_, a, c); break;
                    case 37: res.ssa = nir_uge(&b_, c, a); break;
                    case 38: res.ssa = nir_ilt(&b_, c, a); break;
                    case 39: res.ssa = nir_ige(&b_, a, c); break;
                    case 40: res.ssa = nir_ilt(&b_, a, c); break;
                    case 41: res.ssa = nir_ige(&b_, c, a); break;
                    default: return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "unsupported Cmp predicate " + std::to_string(inst.opcode));
                }
                vals[inst.value_id] = std::move(res);
                return true;
            }
            case InstKind::Select: {
                AirVal cv = get_val(fn, vals, inst.operands[0]);
                AirVal tv = get_val(fn, vals, inst.operands[1]);
                AirVal fv = get_val(fn, vals, inst.operands[2]);
                if (!cv.ssa) return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "Select missing cond");
                auto select_air_val = [&](auto &self, nir_def *cond, const AirVal &tval,
                                          const AirVal &fval, AirVal &out_v) -> bool {
                    out_v = AirVal{};
                    out_v.type_id = tval.type_id ? tval.type_id : fval.type_id;
                    bool bval = false;
                    if (eval_const_bool(cond, bval)) {
                        out_v = bval ? tval : fval;
                        return true;
                    }
                    if (tval.is_ptr && fval.is_ptr) {
                        if (tval.ptr.kind == PtrKind::Texture && fval.ptr.kind == PtrKind::Texture &&
                            (tval.ptr.is_null_tex || fval.ptr.is_null_tex)) {
                            out_v = tval.ptr.is_null_tex ? fval : tval;
                            nir_def *tn = tval.ptr.null_tex_cond ? tval.ptr.null_tex_cond : nir_imm_bool(&b_, tval.ptr.is_null_tex);
                            nir_def *fn_c = fval.ptr.null_tex_cond ? fval.ptr.null_tex_cond : nir_imm_bool(&b_, fval.ptr.is_null_tex);
                            out_v.ptr.is_null_tex = tval.ptr.is_null_tex && fval.ptr.is_null_tex;
                            out_v.ptr.null_tex_cond = nir_bcsel(&b_, cond, tn, fn_c);
                            return true;
                        }
                        if (tval.ptr.kind == PtrKind::Invalid && fval.ptr.kind == PtrKind::Invalid) {
                            out_v = tval;
                            return true;
                        }
                        if (tval.ptr.kind == PtrKind::GlobalAddr && fval.ptr.kind == PtrKind::GlobalAddr) {
                            out_v = tval;
                            out_v.ptr.global_va = nir_bcsel(&b_, cond, effective_global_va(tval.ptr), effective_global_va(fval.ptr));
                            out_v.ptr.byte_offset = nir_imm_int(&b_, 0);
                            out_v.ptr.null_tex_cond = nullptr;
                            out_v.ptr.is_constant_space = (tval.ptr.is_constant_space && fval.ptr.is_constant_space);
                            out_v.ptr.from_direct_buf_arg = (tval.ptr.from_direct_buf_arg && fval.ptr.from_direct_buf_arg);
                            return true;
                        }
                        if (tval.ptr.kind == PtrKind::GlobalAddr && fval.ptr.kind == PtrKind::Invalid) {
                            out_v = tval;
                            out_v.ptr.global_va = nir_bcsel(&b_, cond, effective_global_va(tval.ptr), nir_imm_int64(&b_, 0));
                            out_v.ptr.byte_offset = nir_imm_int(&b_, 0);
                            out_v.ptr.null_tex_cond = nullptr;
                            return true;
                        }
                        if (fval.ptr.kind == PtrKind::GlobalAddr && tval.ptr.kind == PtrKind::Invalid) {
                            out_v = fval;
                            out_v.ptr.global_va = nir_bcsel(&b_, cond, nir_imm_int64(&b_, 0), effective_global_va(fval.ptr));
                            out_v.ptr.byte_offset = nir_imm_int(&b_, 0);
                            out_v.ptr.null_tex_cond = nullptr;
                            return true;
                        }
                        // Preserve nullability for `c ? nullptr : &x` and `c ? &x : nullptr`!
                        if (tval.ptr.kind == PtrKind::Invalid && fval.ptr.kind != PtrKind::Invalid) {
                            out_v = fval;
                            nir_def *fn_c = fval.ptr.null_tex_cond ? fval.ptr.null_tex_cond : nir_imm_bool(&b_, fval.ptr.is_null_tex);
                            out_v.ptr.null_tex_cond = nir_bcsel(&b_, cond, nir_imm_true(&b_), fn_c);
                            return true;
                        }
                        if (fval.ptr.kind == PtrKind::Invalid && tval.ptr.kind != PtrKind::Invalid) {
                            out_v = tval;
                            nir_def *tn = tval.ptr.null_tex_cond ? tval.ptr.null_tex_cond : nir_imm_bool(&b_, tval.ptr.is_null_tex);
                            out_v.ptr.null_tex_cond = nir_bcsel(&b_, cond, tn, nir_imm_true(&b_));
                            return true;
                        }
                        // B1-P0.3: Use combine_selected_ptrs() so distinct Selected trees/ArgBufs never collapse
                        // and GlobalAddr/byte_offset/null_tex_cond are all consistently combined.
                        out_v.is_ptr = true;
                        out_v.ptr = combine_selected_ptrs(cond, tval.ptr, fval.ptr, tval.ptr.pointee_tid);
                        return true;
                    }
                    if (tval.is_agg && fval.is_agg && tval.agg.size() == fval.agg.size()) {
                        out_v.is_agg = true;
                        out_v.agg.resize(tval.agg.size());
                        for (size_t fi = 0; fi < tval.agg.size(); ++fi) {
                            if (!self(self, cond, tval.agg[fi], fval.agg[fi], out_v.agg[fi])) return false;
                        }
                        return true;
                    }
                    if (!tval.ssa || !fval.ssa) return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "Select missing SSA operands");
                    out_v.ssa = nir_bcsel(&b_, cond, tval.ssa, fval.ssa);
                    return true;
                };
                if (!select_air_val(select_air_val, cv.ssa, tv, fv, res)) return false;
                vals[inst.value_id] = std::move(res);
                return true;
            }
            case InstKind::ExtractElement: {
                AirVal vv = get_val(fn, vals, inst.operands[0]);
                AirVal iv = get_val(fn, vals, inst.operands[1]);
                if (vv.is_agg && !vv.agg.empty() && iv.ssa) {
                    const AirConstant *ic = cur_mod_->lookup_constant(&fn, inst.operands[1]);
                    if (ic && (ic->kind == ValueKind::ConstInt || ic->kind == ValueKind::ConstNull)) {
                        const uint32_t lane = (ic->kind == ValueKind::ConstInt) ? static_cast<uint32_t>(ic->int_val) : 0u;
                        res = (lane < vv.agg.size()) ? vv.agg[lane] : make_zero_val(inst.type_id);
                    } else {
                        nir_def *idx32 = as_u32(iv.ssa);
                        nir_def *cur = vv.agg[0].ssa;
                        for (size_t k = 1; k < vv.agg.size(); ++k) {
                            if (vv.agg[k].ssa) {
                                cur = nir_bcsel(&b_, nir_ieq_imm(&b_, idx32, static_cast<int>(k)),
                                                vv.agg[k].ssa, cur);
                            }
                        }
                        res.ssa = cur;
                    }
                    vals[inst.value_id] = std::move(res);
                    return true;
                }
                if (!vv.ssa || !iv.ssa) return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "ExtractElement missing operands");
                const AirConstant *ic = cur_mod_->lookup_constant(&fn, inst.operands[1]);
                if (ic && ic->kind == ValueKind::ConstInt && ic->int_val < vv.ssa->num_components) {
                    res.ssa = nir_channel(&b_, vv.ssa, static_cast<unsigned>(ic->int_val));
                } else if (ic && ic->kind == ValueKind::ConstNull) {
                    res.ssa = nir_channel(&b_, vv.ssa, 0);
                } else {
                    res.ssa = nir_vector_extract(&b_, vv.ssa, as_u32(iv.ssa));
                }
                vals[inst.value_id] = std::move(res);
                return true;
            }
            case InstKind::InsertElement: {
                AirVal vv = get_val(fn, vals, inst.operands[0]);
                AirVal ev = get_val(fn, vals, inst.operands[1]);
                AirVal iv = get_val(fn, vals, inst.operands[2]);
                if (vv.is_agg && !vv.agg.empty() && ev.ssa && iv.ssa) {
                    res = std::move(vv);
                    res.type_id = inst.type_id;
                    const AirConstant *ic = cur_mod_->lookup_constant(&fn, inst.operands[2]);
                    if (ic && (ic->kind == ValueKind::ConstInt || ic->kind == ValueKind::ConstNull)) {
                        const uint32_t lane = (ic->kind == ValueKind::ConstInt) ? static_cast<uint32_t>(ic->int_val) : 0u;
                        if (lane < res.agg.size()) res.agg[lane].ssa = ev.ssa;
                    } else {
                        nir_def *idx32 = as_u32(iv.ssa);
                        for (size_t k = 0; k < res.agg.size(); ++k) {
                            if (res.agg[k].ssa) {
                                res.agg[k].ssa = nir_bcsel(&b_, nir_ieq_imm(&b_, idx32, static_cast<int>(k)),
                                                           ev.ssa, res.agg[k].ssa);
                            }
                        }
                    }
                    vals[inst.value_id] = std::move(res);
                    return true;
                }
                if (!vv.ssa || !ev.ssa || !iv.ssa) return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "InsertElement missing operands");
                const AirConstant *ic = cur_mod_->lookup_constant(&fn, inst.operands[2]);
                if (ic && (ic->kind == ValueKind::ConstInt || ic->kind == ValueKind::ConstNull)) {
                    const uint32_t lane = (ic->kind == ValueKind::ConstInt) ? static_cast<uint32_t>(ic->int_val) : 0u;
                    res.ssa = (lane < vv.ssa->num_components) ? nir_vector_insert_imm(&b_, vv.ssa, ev.ssa, lane) : vv.ssa;
                } else {
                    res.ssa = nir_vector_insert(&b_, vv.ssa, ev.ssa, as_u32(iv.ssa));
                }
                vals[inst.value_id] = std::move(res);
                return true;
            }
            case InstKind::ShuffleVector: {
                AirVal v1 = get_val(fn, vals, inst.operands[0]);
                AirVal v2 = get_val(fn, vals, inst.operands[1]);
                if (!v1.ssa && !(v1.is_agg && !v1.agg.empty())) {
                    if (v2.ssa) {
                        v1.ssa = nir_undef(&b_, v2.ssa->num_components, v2.ssa->bit_size);
                    } else if (v2.is_agg && !v2.agg.empty()) {
                        v1.is_agg = true;
                        v1.agg.reserve(v2.agg.size());
                        for (const auto &el : v2.agg) {
                            AirVal uv;
                            uv.type_id = el.type_id;
                            uv.ssa = el.ssa ? nir_undef(&b_, el.ssa->num_components, el.ssa->bit_size) : nir_undef(&b_, 1, 32);
                            v1.agg.push_back(std::move(uv));
                        }
                    } else {
                        uint32_t unc = 4, ubs = 32;
                        bool ufp = false;
                        get_vec_info(inst.type_id, unc, ubs, ufp);
                        v1.ssa = nir_undef(&b_, std::max<uint32_t>(1u, std::min<uint32_t>(unc, 4u)), ubs);
                    }
                }
                const AirConstant *mc = cur_mod_->lookup_constant(&fn, inst.operands[2]);
                const uint32_t n1 = v1.is_agg ? static_cast<uint32_t>(v1.agg.size())
                                              : (is_simdgroup_matrix_type(v1.type_id) ? 64u : v1.ssa->num_components);
                const uint32_t n2 = v2.is_agg ? static_cast<uint32_t>(v2.agg.size()) : (v2.ssa ? v2.ssa->num_components : 0u);
                const uint32_t bs = v1.is_agg ? (v1.agg[0].ssa ? v1.agg[0].ssa->bit_size : 32u) : v1.ssa->bit_size;
                uint32_t out_n = 1;
                uint32_t elem_tid = 0;
                if (inst.type_id < cur_mod_->types.size() && cur_mod_->types[inst.type_id].kind == TypeKind::Vector) {
                    out_n = held_places(inst.type_id);
                    elem_tid = cur_mod_->types[inst.type_id].elem_type;
                }
                auto pick_lane = [&](uint32_t i) -> nir_def * {
                    int64_t idx = 0;
                    bool is_undef = false;
                    if (!mc || mc->kind == ValueKind::ConstNull) {
                        idx = 0;
                    } else if (mc->kind == ValueKind::ConstUndef || mc->kind == ValueKind::ConstPoison) {
                        is_undef = true;
                    } else if (mc->kind == ValueKind::ConstDataSeq && i < mc->data.size()) {
                        idx = static_cast<int32_t>(mc->data[i]);
                    } else if (mc->kind == ValueKind::ConstAggregate && i < mc->elems.size()) {
                        const AirConstant *ec = cur_mod_->lookup_constant(&fn, mc->elems[i]);
                        if (!ec || ec->kind == ValueKind::ConstNull) idx = 0;
                        else if (ec->kind == ValueKind::ConstInt) idx = static_cast<int32_t>(ec->int_val);
                        else is_undef = true;
                    }
                    if (is_undef || idx < 0) return nir_undef(&b_, 1, bs);
                    const uint32_t ui = static_cast<uint32_t>(idx);
                    if (ui < n1) {
                        if (v1.is_agg) return v1.agg[ui].ssa;
                        if (ui < v1.ssa->num_components) return nir_channel(&b_, v1.ssa, ui);
                        return nir_undef(&b_, 1, bs);
                    }
                    if (ui - n1 < n2) {
                        return v2.is_agg ? v2.agg[ui - n1].ssa : nir_channel(&b_, v2.ssa, ui - n1);
                    }
                    return nir_undef(&b_, 1, bs);
                };
                if (is_non_nir_vector_type(inst.type_id)) {
                    res.is_agg = true;
                    res.agg.reserve(out_n);
                    for (uint32_t i = 0; i < out_n; ++i) {
                        AirVal ev;
                        ev.type_id = elem_tid;
                        ev.ssa = pick_lane(i);
                        res.agg.push_back(std::move(ev));
                    }
                } else {
                    nir_def *lanes[16];
                    for (uint32_t i = 0; i < out_n && i < 16; ++i) {
                        lanes[i] = pick_lane(i);
                    }
                    res.ssa = vec_or_fail(lanes, out_n);
                    if (!res.ssa) return false;
                }
                vals[inst.value_id] = std::move(res);
                return true;
            }
            case InstKind::ExtractValue: {
                AirVal cur = get_val(fn, vals, inst.operands[0]);
                for (uint32_t idx : inst.indices) {
                    if (!cur.is_agg || idx >= cur.agg.size()) {
                        return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "ExtractValue index out of range");
                    }
                    AirVal next = std::move(cur.agg[idx]);
                    cur = std::move(next);
                }
                vals[inst.value_id] = std::move(cur);
                return true;
            }
            case InstKind::InsertValue: {
                AirVal agg = get_val(fn, vals, inst.operands[0]);
                AirVal ins = get_val(fn, vals, inst.operands[1]);
                if (!agg.is_agg) agg = make_zero_val(inst.type_id);
                AirVal *cur = &agg;
                for (size_t k = 0; k < inst.indices.size(); ++k) {
                    const uint32_t idx = inst.indices[k];
                    if (!cur->is_agg || idx >= cur->agg.size()) {
                        return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "InsertValue index out of range");
                    }
                    cur = &cur->agg[idx];
                }
                *cur = std::move(ins);
                vals[inst.value_id] = std::move(agg);
                return true;
            }
            case InstKind::Alloca: {
                const uint32_t atid = inst.aux_type_id;
                res.is_ptr = true;
                res.ptr.kind = PtrKind::LocalAlloca;
                res.ptr.pointee_tid = atid;
                res.ptr.byte_offset = nir_imm_int(&b_, 0);
                // Only use typed scalar/array NIR variable if ALL uses are direct same-type loads/stores
                // (never bitcasted, passed to helper calls, GEP'd to sub-fields, or merged via PHI/Select).
                bool pure_scalar_uses = true;
                bool pure_array_uses = true;
                std::unordered_set<uint32_t> elem_geps;
                const uint32_t arr_elem_tid = (atid < cur_mod_->types.size() && cur_mod_->types[atid].kind == TypeKind::Array)
                                                  ? cur_mod_->types[atid].elem_type
                                                  : 0;
                for (const auto &bb : fn.blocks) {
                    for (const auto &ui : bb.insts) {
                        bool uses_self = false;
                        for (uint32_t op : ui.operands) {
                            if (op == inst.value_id) { uses_self = true; break; }
                        }
                        for (const auto &pi : ui.phi) {
                            if (pi.val_id == inst.value_id) { pure_scalar_uses = false; pure_array_uses = false; }
                        }
                        if (!uses_self) continue;
                        if (ui.kind == InstKind::Load && ui.operands.size() >= 1 && ui.operands[0] == inst.value_id) {
                            if (ui.type_id != atid) pure_scalar_uses = false;
                            pure_array_uses = false;
                        } else if (ui.kind == InstKind::Store && ui.operands.size() >= 2 && ui.operands[0] == inst.value_id) {
                            if (ui.operands[1] == inst.value_id) { pure_scalar_uses = false; pure_array_uses = false; }
                            pure_array_uses = false;
                        } else if (ui.kind == InstKind::Gep && ui.operands.size() == 3 &&
                                   ui.operands[0] == inst.value_id && ui.aux_type_id == atid) {
                            pure_scalar_uses = false;
                            elem_geps.insert(ui.value_id);
                        } else {
                            pure_scalar_uses = false;
                            pure_array_uses = false;
                        }
                    }
                }
                if (pure_array_uses && !elem_geps.empty()) {
                    for (const auto &bb : fn.blocks) {
                        for (const auto &ui : bb.insts) {
                            for (const auto &pi : ui.phi) {
                                if (elem_geps.count(pi.val_id)) pure_array_uses = false;
                            }
                            bool uses_g = false;
                            for (uint32_t op : ui.operands) {
                                if (elem_geps.count(op)) { uses_g = true; break; }
                            }
                            if (!uses_g) continue;
                            if (ui.kind == InstKind::Load && ui.type_id == arr_elem_tid) continue;
                            if (ui.kind == InstKind::Store && ui.operands.size() >= 2 && elem_geps.count(ui.operands[0]) &&
                                !elem_geps.count(ui.operands[1])) continue;
                            pure_array_uses = false;
                        }
                    }
                }
                uint32_t alloc_count = 1u;
                if (!inst.operands.empty()) {
                    const AirConstant *nc = cur_mod_->lookup_constant(&fn, inst.operands[0]);
                    if (nc && nc->kind == ValueKind::ConstInt && nc->int_val > 1u && nc->int_val <= 65536u) {
                        alloc_count = static_cast<uint32_t>(nc->int_val);
                    }
                }
                if (alloc_count == 1u && atid < cur_mod_->types.size()) {
                    const AirType &at = cur_mod_->types[atid];
                    if (pure_array_uses && at.kind == TypeKind::Array && at.count > 0 && at.count <= 256) {
                        uint32_t nc = 1, bs = 32; bool fp = false;
                        if (get_vec_info(at.elem_type, nc, bs, fp)) {
                            const struct glsl_type *et = glsl_type_for(at.elem_type);
                            res.ptr.local_var = create_temp_var(glsl_array_type(et, static_cast<unsigned>(at.count), 0), "alloca_arr");
                            res.ptr.local_is_typed_array = true;
                            res.ptr.local_elem_tid = at.elem_type;
                            const uint32_t esz = cur_mod_->type_size_bytes(at.elem_type);
                            const uint32_t eal = cur_mod_->type_align_bytes(at.elem_type);
                            res.ptr.local_elem_stride = (eal > 1) ? ((esz + eal - 1u) & ~(eal - 1u)) : esz;
                            vals[inst.value_id] = std::move(res);
                            return true;
                        }
                    } else if (pure_scalar_uses) {
                        uint32_t nc = 1, bs = 32; bool fp = false;
                        if (get_vec_info(atid, nc, bs, fp)) {
                            res.ptr.local_var = create_temp_var(glsl_type_for(atid), "alloca_val");
                            res.ptr.local_is_scalar_or_vec = true;
                            res.ptr.local_elem_tid = atid;
                            vals[inst.value_id] = std::move(res);
                            return true;
                        }
                    }
                }
                const uint32_t esz = std::max(1u, cur_mod_->type_size_bytes(atid));
                const uint32_t eal = cur_mod_->type_align_bytes(atid);
                const uint32_t elem_stride = (eal > 1u) ? ((esz + eal - 1u) & ~(eal - 1u)) : esz;
                const uint32_t total_b = std::max(4u, elem_stride * alloc_count);
                const uint32_t nwords = (total_b + 3u) / 4u;
                res.ptr.local_var = create_temp_var(glsl_array_type(glsl_uint_type(), nwords, 0), "alloca_raw");
                res.ptr.local_elem_stride = 4;
                if (alloc_count <= 64u) {
                    std::vector<uint64_t> poffs;
                    for (uint32_t ai = 0; ai < alloc_count && poffs.size() < 64u; ++ai) {
                        collect_type_ptr_offsets(atid, static_cast<uint64_t>(ai) * elem_stride, poffs);
                    }
                    if (!poffs.empty()) {
                        local_alloca_ptr_offsets_[res.ptr.local_var] = std::move(poffs);
                    }
                }
                vals[inst.value_id] = std::move(res);
                return true;
            }
            case InstKind::Gep: {
                AirVal base = get_val(fn, vals, inst.operands[0]);
                if (!base.is_ptr) return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "GEP on non-pointer");
                if (base.ptr.is_promoted_tp_argbuf && base.ptr.has_folded_dyn_off) {
                    if (auto fit = folded_argbuf_dyn_geps_.find(inst.value_id);
                        fit != folded_argbuf_dyn_geps_.end()) {
                        const uint32_t rem_vid = fit->second;
                        if (rem_vid == 0u) {
                            res = base;
                            res.type_id = inst.type_id;
                            res.ptr.has_folded_dyn_off = false;
                            if (inst.type_id < cur_mod_->types.size() &&
                                cur_mod_->types[inst.type_id].kind == TypeKind::Pointer) {
                                res.ptr.pointee_tid = cur_mod_->types[inst.type_id].elem_type;
                            }
                            vals[inst.value_id] = std::move(res);
                            return true;
                        }
                        PointerRef pr = base.ptr;
                        pr.has_folded_dyn_off = false;
                        std::vector<uint32_t> rem_idxs;
                        if (inst.operands.size() == 3u) {
                            rem_idxs = {inst.operands[1], rem_vid};
                        } else {
                            rem_idxs = {rem_vid};
                        }
                        if (!compute_gep(fn, vals, pr, inst.aux_type_id, rem_idxs, inst.type_id, res)) return false;
                        vals[inst.value_id] = std::move(res);
                        return true;
                    }
                }
                std::vector<uint32_t> idxs(inst.operands.begin() + 1, inst.operands.end());
                if (!compute_gep(fn, vals, base.ptr, inst.aux_type_id, idxs, inst.type_id, res)) return false;
                vals[inst.value_id] = std::move(res);
                return true;
            }
            case InstKind::Load: {
                AirVal pv = get_val(fn, vals, inst.operands[0]);
                if (!pv.is_ptr) return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "Load from non-pointer");
                if (!lower_load(pv.ptr, inst.type_id, inst.alignment, res, inst.value_id)) return false;
                vals[inst.value_id] = std::move(res);
                return true;
            }
            case InstKind::Store: {
                AirVal pv = get_val(fn, vals, inst.operands[0]);
                AirVal vv = get_val(fn, vals, inst.operands[1]);
                if (!pv.is_ptr) return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "Store to non-pointer");
                return lower_store(pv.ptr, vv, inst.alignment);
            }
            case InstKind::Fence: {
                if (!legacy_v34_mode()) {
                    // LLVM ordering <= 2 (NotAtomic/Unordered/Monotonic) or singlethread scope (0) -> no-op
                    if (inst.opcode <= 2u || inst.flags == 0u) return true;
                }
                struct _nir_barrier_indices idx{};
                idx.execution_scope = SCOPE_NONE;
                idx.memory_scope = SCOPE_DEVICE;
                if (!legacy_v34_mode() && inst.opcode == 3u) {
                    idx.memory_semantics = NIR_MEMORY_ACQUIRE;
                } else if (!legacy_v34_mode() && inst.opcode == 4u) {
                    idx.memory_semantics = NIR_MEMORY_RELEASE;
                } else {
                    idx.memory_semantics = static_cast<nir_memory_semantics>(NIR_MEMORY_ACQ_REL);
                }
                idx.memory_modes = static_cast<nir_variable_mode>(
                    nir_var_mem_ssbo | nir_var_mem_global | nir_var_mem_shared);
                _nir_build_barrier(&b_, idx);
                return true;
            }
            case InstKind::AtomicRmw: {
                AirVal pv = get_val(fn, vals, inst.operands[0]);
                AirVal vv = get_val(fn, vals, inst.operands[1]);
                if (!pv.is_ptr || !vv.ssa) return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "AtomicRmw invalid operands");
                if (inst.opcode == 4) {
                    // LLVM AtomicRmw opcode 4 is NAND (not supported natively by A740 NIR atomics) -> Contract 7 reject!
                    return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "unsupported AtomicRmw NAND opcode (4)");
                }
                static constexpr nir_atomic_op kMap[15] = {
                    nir_atomic_op_xchg, nir_atomic_op_iadd, nir_atomic_op_iadd, nir_atomic_op_iand,
                    nir_atomic_op_iand, nir_atomic_op_ior,  nir_atomic_op_ixor, nir_atomic_op_imax,
                    nir_atomic_op_imin, nir_atomic_op_umax, nir_atomic_op_umin, nir_atomic_op_fadd,
                    nir_atomic_op_fadd, nir_atomic_op_fmax, nir_atomic_op_fmin,
                };
                if (inst.opcode >= 15) return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "unsupported AtomicRmw op");
                nir_def *val = vv.ssa;
                if (inst.opcode == 2) val = nir_ineg(&b_, val);
                else if (inst.opcode == 12) val = nir_fneg(&b_, val);
                nir_def *old = nullptr;
                if (!lower_atomic_rmw(pv.ptr, kMap[inst.opcode], val, false, old)) return false;
                res.ssa = old;
                vals[inst.value_id] = std::move(res);
                return true;
            }
            case InstKind::CmpXchg: {
                AirVal pv = get_val(fn, vals, inst.operands[0]);
                AirVal cv = get_val(fn, vals, inst.operands[1]);
                AirVal nv = get_val(fn, vals, inst.operands[2]);
                if (!pv.is_ptr || !cv.ssa || !nv.ssa) return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "CmpXchg invalid operands");
                nir_def *old = nullptr;
                if (!lower_atomic_cmpxchg(pv.ptr, cv.ssa, nv.ssa, false, old)) return false;
                res.is_agg = true;
                AirVal f0; f0.type_id = cv.type_id; f0.ssa = old;
                AirVal f1; f1.type_id = cur_mod_->types[inst.type_id].fields[1]; f1.ssa = nir_ieq(&b_, old, cv.ssa);
                res.agg = {f0, f1};
                vals[inst.value_id] = std::move(res);
                return true;
            }
            case InstKind::Call: {
                if (const AirConstant *callee_c = cur_mod_->lookup_constant(&fn, inst.callee_val_id);
                    callee_c && callee_c->kind == ValueKind::ConstInlineAsm) {
                    // Chromium / ANGLE Metal injects empty side-effect inline asm (`__asm__("")`)
                    // inside GLSL->MSL loops to preserve forward progress. Lower an exact empty
                    // void/0-arg inline asm barrier as a no-op; reject any non-empty template,
                    // constraints, arguments, or return value honestly under Contract 7.
                    bool fn_ret_is_void = true;
                    if (inst.aux_type_id < cur_mod_->types.size() &&
                        cur_mod_->types[inst.aux_type_id].kind == TypeKind::Function) {
                        const uint32_t rtid = cur_mod_->types[inst.aux_type_id].elem_type;
                        fn_ret_is_void = (rtid < cur_mod_->types.size() &&
                                          cur_mod_->types[rtid].kind == TypeKind::Void);
                    }
                    if (callee_c->inline_asm.empty() && callee_c->inline_asm_constraints.empty() &&
                        inst.value_id == 0 && inst.operands.empty() && fn_ret_is_void) {
                        return true;
                    }
                    return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "unsupported inline asm call");
                }

                std::vector<AirVal> cargs;
                cargs.reserve(inst.operands.size());
                for (uint32_t op_id : inst.operands) cargs.push_back(get_val(fn, vals, op_id));

                const AirModule *callee_mod = cur_mod_;
                const AirFunction *callee = cur_mod_->lookup_function(inst.callee_val_id);
                if (!callee) {
                    AirVal fpv = get_val(fn, vals, inst.callee_val_id);
                    if (fpv.is_ptr && fpv.ptr.kind == PtrKind::FunctionRef && fpv.ptr.fn_ref) {
                        callee_mod = fpv.ptr.fn_ref_mod ? fpv.ptr.fn_ref_mod : cur_mod_;
                        callee = fpv.ptr.fn_ref;
                    }
                }
                if (callee) {
                    if (!callee->is_declaration) {
                        AirVal sub_ret;
                        if (!inline_call_target(*callee_mod, *callee, cargs, inst.type_id, sub_ret, nullptr)) return false;
                        if (inst.value_id != 0) vals[inst.value_id] = std::move(sub_ret);
                        return true;
                    }
                    if (starts_with(callee->name, "air.") || starts_with(callee->name, "llvm.")) {
                        if (!lower_intrinsic_call(callee->name, inst, cargs, res)) return false;
                        if (inst.value_id != 0) vals[inst.value_id] = std::move(res);
                        return true;
                    }
                    // Direct external / MTLLinkedFunctions / MTLFunctionStitchingGraph call
                    const std::string lookup_name = callee->name;
                    const std::string stripped = strip_vis_suffix(lookup_name);
                    const std::string mangled_base = extract_itanium_base_name(stripped);
                    auto lit = opts_.linked_functions.find(lookup_name);
                    if (lit == opts_.linked_functions.end() && stripped != lookup_name) {
                        lit = opts_.linked_functions.find(stripped);
                    }
                    if (lit == opts_.linked_functions.end() && !mangled_base.empty()) {
                        lit = opts_.linked_functions.find(mangled_base);
                    }
                    if (lit != opts_.linked_functions.end()) {
                        if (lit->second.module) {
                            const AirModule *lmod = lit->second.module.get();
                            const AirFunction *lfn = lmod->find_function_by_name(lit->second.entry_name);
                            if (lfn && !lfn->is_declaration) {
                                AirVal sub_ret;
                                if (!inline_call_target(*lmod, *lfn, cargs, inst.type_id, sub_ret,
                                                        &lit->second.func_constants)) {
                                    return false;
                                }
                                if (inst.value_id != 0) vals[inst.value_id] = std::move(sub_ret);
                                return true;
                            }
                        } else if (!lit->second.stitched_symbol.empty()) {
                            auto sgit = opts_.stitched_functions.find(lit->second.stitched_symbol);
                            if (sgit != opts_.stitched_functions.end()) {
                                AirVal sub_ret;
                                if (!inline_stitch_graph(sgit->second, cargs, cur_mod_, inst.type_id, sub_ret, nullptr, nullptr)) {
                                    return false;
                                }
                                if (inst.value_id != 0) vals[inst.value_id] = std::move(sub_ret);
                                return true;
                            }
                        }
                    }
                    auto sgit = opts_.stitched_functions.find(stripped);
                    if (sgit == opts_.stitched_functions.end() && !mangled_base.empty()) {
                        sgit = opts_.stitched_functions.find(mangled_base);
                    }
                    if (sgit != opts_.stitched_functions.end()) {
                        AirVal sub_ret;
                        if (!inline_stitch_graph(sgit->second, cargs, cur_mod_, inst.type_id, sub_ret, nullptr, nullptr)) {
                            return false;
                        }
                        if (inst.value_id != 0) vals[inst.value_id] = std::move(sub_ret);
                        return true;
                    }
                    if (stripped != lookup_name) {
                        // Also allow same-module [[visible]] definition matching stripped or Itanium base name
                        const AirFunction *same = callee_mod->find_function_by_name(stripped);
                        if (!same || same->is_declaration) {
                            const std::string &want = mangled_base.empty() ? stripped : mangled_base;
                            for (const auto &cf : callee_mod->functions) {
                                if (cf.is_declaration) continue;
                                if (extract_itanium_base_name(cf.name) == want) {
                                    same = &cf;
                                    break;
                                }
                            }
                        }
                        if (same && !same->is_declaration) {
                            AirVal sub_ret;
                            if (!inline_call_target(*callee_mod, *same, cargs, inst.type_id, sub_ret, nullptr)) return false;
                            if (inst.value_id != 0) vals[inst.value_id] = std::move(sub_ret);
                            return true;
                        }
                    }
                    // External non-intrinsic function declaration -> Contract 7 missing linked function!
                    std::vector<std::string> linked_names;
                    linked_names.reserve(opts_.linked_functions.size());
                    for (const auto &[k, _] : opts_.linked_functions) {
                        linked_names.push_back(strip_vis_suffix(k));
                    }
                    std::sort(linked_names.begin(), linked_names.end());
                    linked_names.erase(std::unique(linked_names.begin(), linked_names.end()), linked_names.end());
                    std::string linked_list;
                    const size_t show_n = std::min<size_t>(linked_names.size(), 8u);
                    for (size_t li = 0; li < show_n; ++li) {
                        if (li) linked_list += ",";
                        linked_list += linked_names[li];
                    }
                    if (linked_names.size() > show_n) linked_list += ",...";
                    return fail(NM_AIR_ERR_MISSING_LINKED_FUNCTION,
                                "unresolved external/linked function: " + callee->name +
                                    " (linked_n=" + std::to_string(linked_names.size()) +
                                    ", linked=[" + linked_list + "]" +
                                    ", stitched_n=" + std::to_string(opts_.stitched_functions.size()) +
                                    ", mtlb_n=" + std::to_string(opts_.mtlb_function_count) +
                                    ", fc_n=" + std::to_string(cur_func_constants_ ? cur_func_constants_->size() : 0u) +
                                    ", is_dag=" + std::to_string(cur_fn_is_dag_ ? 1u : 0u) +
                                    ", live_bbs=" + std::to_string(cur_fn_live_bbs_) + "/" +
                                    std::to_string(cur_fn_total_bbs_) + ")");
                }

                // Indirect function pointer call (MTLVisibleFunctionTable dispatch!)
                AirVal fpv = get_val(fn, vals, inst.callee_val_id);
                if (fpv.is_ptr && fpv.ptr.kind == PtrKind::PredicatedOff) {
                    if (inst.value_id != 0) vals[inst.value_id] = make_zero_val(inst.type_id);
                    return true;
                }
                if (!fpv.is_ptr || fpv.ptr.kind != PtrKind::VisibleFuncPtr) {
                    return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "indirect/unknown function call");
                }
                auto vit = opts_.visible_function_tables.find(fpv.ptr.vft_location);
                if (vit == opts_.visible_function_tables.end() || vit->second.empty()) {
                    return fail(NM_AIR_ERR_MISSING_LINKED_FUNCTION,
                                "unbound visible_function_table at location_index=" +
                                    std::to_string(fpv.ptr.vft_location));
                }
                const auto &table = vit->second;
                struct VftResolved {
                    const AirModule *mod = nullptr;
                    const AirFunction *fn = nullptr;
                    const std::unordered_map<uint32_t, FuncConstBinding> *fcs = nullptr;
                    const StitchGraphDef *stitch = nullptr;
                    bool is_empty = false;
                };
                std::vector<VftResolved> targets;
                targets.reserve(table.size());
                for (size_t ti = 0; ti < table.size(); ++ti) {
                    if (table[ti].is_empty_slot) {
                        targets.push_back(VftResolved{nullptr, nullptr, nullptr, nullptr, true});
                        continue;
                    }
                    if (!table[ti].stitched_symbol.empty()) {
                        auto sgit = opts_.stitched_functions.find(table[ti].stitched_symbol);
                        if (sgit == opts_.stitched_functions.end()) {
                            return fail(NM_AIR_ERR_MISSING_LINKED_FUNCTION,
                                        "visible_function_table[" + std::to_string(fpv.ptr.vft_location) + "][" +
                                            std::to_string(ti) + "] missing stitched graph: " + table[ti].stitched_symbol);
                        }
                        targets.push_back(VftResolved{nullptr, nullptr, nullptr, &sgit->second, false});
                        continue;
                    }
                    const AirModule *tm = table[ti].module.get();
                    const AirFunction *tf = tm ? tm->find_function_by_name(table[ti].entry_name) : nullptr;
                    if (!tm || !tf || tf->is_declaration) {
                        return fail(NM_AIR_ERR_MISSING_LINKED_FUNCTION,
                                    "visible_function_table[" + std::to_string(fpv.ptr.vft_location) + "][" +
                                        std::to_string(ti) + "] missing definition: " + table[ti].entry_name);
                    }
                    targets.push_back(VftResolved{tm, tf, &table[ti].func_constants, nullptr, false});
                }
                auto invoke_vft_target = [&](const VftResolved &t, AirVal &ret_out) -> bool {
                    if (t.is_empty) {
                        ret_out = make_zero_val(inst.type_id);
                        return true;
                    }
                    if (t.stitch) {
                        return inline_stitch_graph(*t.stitch, cargs, cur_mod_, inst.type_id, ret_out, nullptr, nullptr);
                    }
                    return inline_call_target(*t.mod, *t.fn, cargs, inst.type_id, ret_out, t.fcs);
                };
                nir_def *idx_def = fpv.ptr.vft_index ? fpv.ptr.vft_index : nir_imm_int(&b_, 0);
                uint64_t const_idx = 0;
                if (targets.size() == 1 || (eval_const_u64(idx_def, const_idx) && const_idx < targets.size())) {
                    const size_t pick = (targets.size() == 1) ? 0u : static_cast<size_t>(const_idx);
                    AirVal sub_ret;
                    if (!invoke_vft_target(targets[pick], sub_ret)) {
                        return false;
                    }
                    if (inst.value_id != 0) vals[inst.value_id] = std::move(sub_ret);
                    return true;
                }
                // Dynamic runtime VFT dispatch via if (idx == k) chain + recursive result SpillSlot
                SpillSlot ret_slot;
                const bool has_ret = (inst.value_id != 0) && create_spill_slot(inst.type_id, "vft_ret", ret_slot);
                std::function<void(SpillSlot &, const AirVal &)> store_vft = [&](SpillSlot &ss, const AirVal &v) {
                    if (ss.is_agg && v.is_agg) {
                        for (size_t fi = 0; fi < ss.agg_children.size() && fi < v.agg.size(); ++fi) {
                            store_vft(ss.agg_children[fi], v.agg[fi]);
                        }
                    } else if (ss.is_ptr_offset && v.is_ptr) {
                        if (!ss.has_ptr_tmpl && v.ptr.kind != PtrKind::Invalid) {
                            ss.ptr_tmpl = v.ptr;
                            ss.ptr_tmpl.byte_offset = nullptr;
                            ss.ptr_tmpl.null_tex_cond = nullptr;
                            ss.has_ptr_tmpl = true;
                        }
                        nir_store_var(&b_, ss.var, v.ptr.byte_offset ? v.ptr.byte_offset : nir_imm_int(&b_, 0), 1);
                        if (ss.null_tex_var) {
                            nir_def *nf = v.ptr.null_tex_cond
                                              ? v.ptr.null_tex_cond
                                              : nir_imm_bool(&b_, v.ptr.is_null_tex || v.ptr.kind == PtrKind::Invalid);
                            if (v.ptr.null_tex_cond || v.ptr.is_null_tex || v.ptr.kind == PtrKind::Invalid) {
                                ss.has_null_state = true;
                            }
                            nir_store_var(&b_, ss.null_tex_var, nf, 1);
                        }
                    } else if (ss.var && v.ssa) {
                        nir_store_var(&b_, ss.var, v.ssa, (1u << v.ssa->num_components) - 1u);
                    }
                };
                std::function<AirVal(const SpillSlot &)> load_vft = [&](const SpillSlot &ss) -> AirVal {
                    AirVal out_v;
                    out_v.type_id = ss.type_id;
                    if (ss.is_agg) {
                        out_v.is_agg = true;
                        out_v.agg.reserve(ss.agg_children.size());
                        for (const auto &ch : ss.agg_children) out_v.agg.push_back(load_vft(ch));
                    } else if (ss.is_ptr_offset && ss.has_ptr_tmpl) {
                        out_v.is_ptr = true;
                        out_v.ptr = ss.ptr_tmpl;
                        out_v.ptr.byte_offset = nir_load_var(&b_, ss.var);
                        if (ss.null_tex_var && ss.has_null_state) {
                            out_v.ptr.null_tex_cond = nir_load_var(&b_, ss.null_tex_var);
                        }
                    } else if (ss.var) {
                        out_v.ssa = nir_load_var(&b_, ss.var);
                    }
                    return out_v;
                };
                std::vector<nir_if *> ifs;
                for (size_t k = 0; k < targets.size(); ++k) {
                    const bool is_last = (k + 1 == targets.size());
                    if (!is_last) {
                        nir_if *nif = nir_push_if(&b_, nir_ieq_imm(&b_, idx_def, static_cast<int64_t>(k)));
                        ifs.push_back(nif);
                    }
                    AirVal branch_ret;
                    if (!invoke_vft_target(targets[k], branch_ret)) {
                        return false;
                    }
                    if (has_ret) store_vft(ret_slot, branch_ret);
                    if (!is_last) {
                        nir_push_else(&b_, ifs.back());
                    }
                }
                for (auto it = ifs.rbegin(); it != ifs.rend(); ++it) {
                    nir_pop_if(&b_, *it);
                }
                if (has_ret) {
                    vals[inst.value_id] = load_vft(ret_slot);
                }
                return true;
            }
            default:
                return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "unsupported LLVM instruction kind");
        }
    }

    static void remap_val_types(AirVal &v, const AirModule &dst_mod, uint32_t dst_tid) {
        if (dst_tid >= dst_mod.types.size()) {
            v.type_id = dst_tid;
            return;
        }
        const AirType &t = dst_mod.types[dst_tid];
        // Unwrap single-field wrapper struct (e.g. %struct.metal::texture2d{ opaque* } -> opaque*)
        if (v.is_agg && v.agg.size() == 1u && t.kind != TypeKind::Struct && t.kind != TypeKind::Array) {
            AirVal inner = std::move(v.agg[0]);
            v = std::move(inner);
        }
        // Wrap scalar/ptr into single-field wrapper struct (e.g. opaque* -> %struct.metal::texture2d{ opaque* })
        if (!v.is_agg && t.kind == TypeKind::Struct && t.fields.size() == 1u) {
            AirVal inner = std::move(v);
            remap_val_types(inner, dst_mod, t.fields[0]);
            v = AirVal{};
            v.is_agg = true;
            v.type_id = dst_tid;
            v.agg.push_back(std::move(inner));
            return;
        }
        v.type_id = dst_tid;
        if (v.is_ptr && t.kind == TypeKind::Pointer) {
            v.ptr.pointee_tid = t.elem_type;
        } else if (v.is_agg && t.kind == TypeKind::Struct) {
            for (size_t fi = 0; fi < v.agg.size() && fi < t.fields.size(); ++fi) {
                remap_val_types(v.agg[fi], dst_mod, t.fields[fi]);
            }
        } else if (v.is_agg && t.kind == TypeKind::Array) {
            for (auto &el : v.agg) {
                remap_val_types(el, dst_mod, t.elem_type);
            }
        }
    }

    bool inline_call_target(const AirModule &target_mod,
                            const AirFunction &target_fn,
                            const std::vector<AirVal> &cargs,
                            uint32_t caller_ret_tid,
                            AirVal &out_ret,
                            const std::unordered_map<uint32_t, FuncConstBinding> *callee_fcs) {
        if (inline_depth_ >= 16) {
            return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "max helper inline depth exceeded: " + target_fn.name);
        }
        const AirModule *saved_mod = cur_mod_;
        const AirFunction *saved_fn = cur_fn_;
        const auto *saved_fcs = cur_func_constants_;
        cur_mod_ = &target_mod;
        if (callee_fcs) {
            cur_func_constants_ = callee_fcs;
        }

        // Enforce required function constants on cross-module linked targets (Contract 7)
        if (callee_fcs) {
            for (const auto &fc : target_mod.func_constants) {
                if (fc.required && cur_func_constants_->find(fc.index) == cur_func_constants_->end()) {
                    cur_mod_ = saved_mod;
                    cur_fn_ = saved_fn;
                    cur_func_constants_ = saved_fcs;
                    return fail(NM_AIR_ERR_MISSING_REQUIRED_FC,
                                "required Metal function constant missing in linked function '" + target_fn.name +
                                    "': index=" + std::to_string(fc.index) + " (" + fc.user_name + ")");
                }
            }
        }

        // Run any unexecuted air.static_init constructors in cross-module linked targets once.
        if (initialized_mods_.insert(&target_mod).second) {
            const bool saved_init = in_static_init_;
            in_static_init_ = true;
            for (const auto &sfn : target_mod.functions) {
                const bool is_ctor = (sfn.section == "air.static_init") || starts_with(sfn.name, "_GLOBAL__sub_I_");
                if (!sfn.is_declaration && is_ctor && sfn.arg_value_ids.empty()) {
                    std::unordered_map<uint32_t, AirVal> init_vals;
                    AirVal init_ret;
                    if (!lower_function(sfn, init_vals, false, init_ret)) {
                        in_static_init_ = saved_init;
                        cur_mod_ = saved_mod;
                        cur_fn_ = saved_fn;
                        cur_func_constants_ = saved_fcs;
                        return false;
                    }
                }
            }
            in_static_init_ = saved_init;
        }

        // If a stitch graph passed an aggregate struct where the callee ABI flattened struct fields,
        // unpack matching aggregates left-to-right ONLY when cargs.size() < target_fn.arg_value_ids.size().
        std::vector<AirVal> bound_args = cargs;
        if (bound_args.size() < target_fn.arg_value_ids.size()) {
            std::vector<AirVal> expanded;
            expanded.reserve(target_fn.arg_value_ids.size());
            size_t ti = 0;
            for (size_t ci = 0; ci < bound_args.size(); ++ci) {
                const AirVal &a = bound_args[ci];
                const size_t rem_c = bound_args.size() - ci;
                const size_t rem_t = (ti < target_fn.arg_value_ids.size()) ? (target_fn.arg_value_ids.size() - ti) : 0u;
                bool should_unpack = false;
                if (a.is_agg && a.agg.size() > 1u && rem_c < rem_t && ti < target_fn.arg_type_ids.size()) {
                    const uint32_t ttid = target_fn.arg_type_ids[ti];
                    const bool target_same_struct =
                        (ttid < target_mod.types.size() && target_mod.types[ttid].kind == TypeKind::Struct &&
                         target_mod.types[ttid].fields.size() == a.agg.size());
                    if (!target_same_struct) should_unpack = true;
                }
                if (should_unpack) {
                    for (const auto &ch : a.agg) {
                        expanded.push_back(ch);
                        ++ti;
                    }
                } else {
                    expanded.push_back(a);
                    ++ti;
                }
            }
            if (expanded.size() == target_fn.arg_value_ids.size()) {
                bound_args = std::move(expanded);
            }
        }

        std::unordered_map<uint32_t, AirVal> sub_vals;
        for (size_t i = 0; i < target_fn.arg_value_ids.size() && i < bound_args.size(); ++i) {
            AirVal av = bound_args[i];
            if (i < target_fn.arg_type_ids.size()) {
                remap_val_types(av, target_mod, target_fn.arg_type_ids[i]);
            }
            sub_vals[target_fn.arg_value_ids[i]] = std::move(av);
        }
        ++inline_depth_;
        AirVal sub_ret;
        const bool ok = lower_function(target_fn, sub_vals, false, sub_ret);
        --inline_depth_;
        cur_mod_ = saved_mod;
        cur_fn_ = saved_fn;
        cur_func_constants_ = saved_fcs;
        if (!ok) return false;
        if (saved_mod && caller_ret_tid < saved_mod->types.size()) {
            remap_val_types(sub_ret, *saved_mod, caller_ret_tid);
        }
        out_ret = std::move(sub_ret);
        return true;
    }

    bool resolve_stitch_callee(const StitchGraphDef &graph,
                               const std::string &raw_name,
                               const AirModule *&out_mod,
                               const AirFunction *&out_fn,
                               const std::unordered_map<uint32_t, FuncConstBinding> *&out_fcs,
                               const StitchGraphDef *&out_sub_graph) const {
        out_mod = nullptr;
        out_fn = nullptr;
        out_fcs = nullptr;
        out_sub_graph = nullptr;
        const std::string stripped = strip_vis_suffix(raw_name);
        if (auto it = graph.functions.find(stripped); it != graph.functions.end() && it->second.module) {
            out_mod = it->second.module.get();
            out_fn = out_mod->find_function_by_name(it->second.entry_name);
            out_fcs = &it->second.func_constants;
            return out_fn && !out_fn->is_declaration;
        }
        auto lit = opts_.linked_functions.find(raw_name);
        if (lit == opts_.linked_functions.end() && stripped != raw_name) {
            lit = opts_.linked_functions.find(stripped);
        }
        if (lit != opts_.linked_functions.end()) {
            if (lit->second.module) {
                out_mod = lit->second.module.get();
                out_fn = out_mod->find_function_by_name(lit->second.entry_name);
                out_fcs = &lit->second.func_constants;
                return out_fn && !out_fn->is_declaration;
            }
            if (!lit->second.stitched_symbol.empty()) {
                auto git = opts_.stitched_functions.find(lit->second.stitched_symbol);
                if (git != opts_.stitched_functions.end()) {
                    out_sub_graph = &git->second;
                    return true;
                }
            }
        }
        if (auto git = opts_.stitched_functions.find(stripped); git != opts_.stitched_functions.end()) {
            out_sub_graph = &git->second;
            return true;
        }
        if (cur_mod_) {
            if (const AirFunction *same = cur_mod_->find_function_by_name(stripped); same && !same->is_declaration) {
                out_mod = cur_mod_;
                out_fn = same;
                out_fcs = cur_func_constants_;
                return true;
            }
        }
        return false;
    }

    bool inline_stitch_graph(const StitchGraphDef &graph,
                             const std::vector<AirVal> &inputs,
                             const AirModule *caller_mod,
                             uint32_t caller_ret_tid,
                             AirVal &out_ret,
                             const AirModule **out_ret_mod,
                             uint32_t *out_ret_tid) {
        if (inline_depth_ >= 16) {
            return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE,
                        "max stitch graph inline depth exceeded: " + graph.symbol_name);
        }
        if (graph.nodes.empty() || graph.output_node_index >= graph.nodes.size()) {
            return fail(NM_AIR_ERR_INVALID_ARGUMENT,
                        "invalid stitch graph output_node_index: " + graph.symbol_name);
        }
        const size_t nnodes = graph.nodes.size();
        std::vector<uint8_t> state(nnodes, 0u); // 0=unvisited, 1=visiting, 2=done
        std::vector<AirVal> results(nnodes);
        std::vector<const AirModule *> res_mods(nnodes, nullptr);
        std::vector<uint32_t> res_tids(nnodes, 0u);

        std::function<bool(uint32_t)> eval_node = [&](uint32_t ni) -> bool {
            if (ni >= nnodes) {
                return fail(NM_AIR_ERR_INVALID_ARGUMENT, "stitch node index out of bounds");
            }
            if (state[ni] == 2u) return true;
            if (state[ni] == 1u) {
                return fail(NM_AIR_ERR_INVALID_ARGUMENT,
                            "cycle detected in MTLFunctionStitchingGraph: " + graph.symbol_name);
            }
            state[ni] = 1u;
            const StitchNodeDef &node = graph.nodes[ni];
            std::vector<AirVal> nargs;
            nargs.reserve(node.args.size());
            for (const StitchArgDef &sa : node.args) {
                if (sa.is_input) {
                    if (sa.index >= inputs.size()) {
                        return fail(NM_AIR_ERR_INVALID_ARGUMENT,
                                    "stitch input index " + std::to_string(sa.index) +
                                        " out of range in graph: " + graph.symbol_name);
                    }
                    nargs.push_back(inputs[sa.index]);
                } else {
                    if (!eval_node(sa.index)) return false;
                    nargs.push_back(results[sa.index]);
                }
            }
            const AirModule *cmod = nullptr;
            const AirFunction *cfn = nullptr;
            const std::unordered_map<uint32_t, FuncConstBinding> *cfcs = nullptr;
            const StitchGraphDef *csub = nullptr;
            if (!resolve_stitch_callee(graph, node.callee_name, cmod, cfn, cfcs, csub)) {
                return fail(NM_AIR_ERR_MISSING_LINKED_FUNCTION,
                            "unresolved stitchable function '" + node.callee_name +
                                "' in stitched graph: " + graph.symbol_name);
            }
            AirVal rval;
            if (csub) {
                const AirModule *rm = nullptr;
                uint32_t rt = 0;
                ++inline_depth_;
                const bool ok = inline_stitch_graph(*csub, nargs, nullptr, 0u, rval, &rm, &rt);
                --inline_depth_;
                if (!ok) return false;
                res_mods[ni] = rm;
                res_tids[ni] = rt;
            } else {
                const uint32_t fn_ret_tid =
                    (cfn->func_type_id < cmod->types.size()) ? cmod->types[cfn->func_type_id].elem_type : 0u;
                // Keep return types in cmod's type space until the caller remaps them!
                const AirModule *saved_m = cur_mod_;
                cur_mod_ = cmod;
                const bool ok = inline_call_target(*cmod, *cfn, nargs, fn_ret_tid, rval, cfcs);
                cur_mod_ = saved_m;
                if (!ok) return false;
                res_mods[ni] = cmod;
                res_tids[ni] = fn_ret_tid;
            }
            results[ni] = std::move(rval);
            state[ni] = 2u;
            return true;
        };

        if (!eval_node(graph.output_node_index)) return false;
        AirVal final_ret = std::move(results[graph.output_node_index]);
        if (caller_mod && caller_ret_tid < caller_mod->types.size()) {
            remap_val_types(final_ret, *caller_mod, caller_ret_tid);
        }
        if (out_ret_mod) *out_ret_mod = res_mods[graph.output_node_index];
        if (out_ret_tid) *out_ret_tid = res_tids[graph.output_node_index];
        out_ret = std::move(final_ret);
        return true;
    }

    NirBuildOutput run_standalone_stitch() {
        NirBuildOutput out;
        auto git = opts_.stitched_functions.find(opts_.standalone_stitch_symbol);
        if (git == opts_.stitched_functions.end()) {
            out.status = NM_AIR_ERR_FUNCTION_NOT_FOUND;
            out.error_detail = "standalone stitched function not found: " + opts_.standalone_stitch_symbol;
            return out;
        }
        const StitchGraphDef &root_graph = git->second;

        mesa_shader_stage stage = MESA_SHADER_COMPUTE;
        if (entry_.stage == AirStage::Vertex) stage = MESA_SHADER_VERTEX;
        else if (entry_.stage == AirStage::Fragment) stage = MESA_SHADER_FRAGMENT;

        b_ = nir_builder_init_simple_shader(stage, ir3_get_compiler_options(compiler_),
                                            "%s", root_graph.symbol_name.c_str());
        b_.shader->info.internal = false;
        b_.shader->info.use_legacy_math_rules = false;
        b_.shader->info.num_ubos = 0;
        b_.shader->info.num_ssbos = 0;
        b_.shader->info.shared_size = 0;
        if (stage == MESA_SHADER_COMPUTE) {
            const bool has_fixed_ls =
                (opts_.local_size_override[0] || opts_.local_size_override[1] || opts_.local_size_override[2]);
            if (has_fixed_ls) {
                for (int i = 0; i < 3; ++i) {
                    const uint32_t ls = opts_.local_size_override[i] ? opts_.local_size_override[i] : 1u;
                    b_.shader->info.workgroup_size[i] = static_cast<uint16_t>(ls);
                    meta_.local_size[i] = ls;
                }
                b_.shader->info.workgroup_size_variable = false;
            } else {
                for (int i = 0; i < 3; ++i) {
                    b_.shader->info.workgroup_size[i] = 0;
                    meta_.local_size[i] = 0;
                }
                b_.shader->info.workgroup_size_variable = true;
            }
        }
        meta_.uses_bindless = opts_.bindless;

        // Discover graph inputs by walking reachable nodes from output_node_index.
        struct InputSpec {
            bool seen = false;
            const AirModule *mod = nullptr;
            const AirFunction *fn = nullptr;
            uint32_t param_pos = 0;
            uint32_t tid = 0;
            AirArgMeta meta;
        };
        std::map<uint32_t, InputSpec> input_specs;
        uint32_t max_input_idx = 0;
        bool has_any_input = false;
        std::function<bool(const StitchGraphDef &, uint32_t, const std::vector<int32_t> &, int)> scan_graph;
        scan_graph = [&](const StitchGraphDef &g, uint32_t start_ni,
                         const std::vector<int32_t> &input_remap, int depth) -> bool {
            if (depth > 16) return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "max nested stitch scan depth exceeded");
            std::unordered_set<uint32_t> vis_nodes;
            std::function<bool(uint32_t)> walk = [&](uint32_t ni) -> bool {
                if (ni >= g.nodes.size()) return false;
                if (!vis_nodes.insert(ni).second) return true;
                const StitchNodeDef &node = g.nodes[ni];
                const AirModule *cmod = nullptr;
                const AirFunction *cfn = nullptr;
                const std::unordered_map<uint32_t, FuncConstBinding> *cfcs = nullptr;
                const StitchGraphDef *csub = nullptr;
                if (!resolve_stitch_callee(g, node.callee_name, cmod, cfn, cfcs, csub)) {
                    return fail(NM_AIR_ERR_MISSING_LINKED_FUNCTION,
                                "unresolved stitchable function '" + node.callee_name +
                                    "' in standalone stitched graph: " + g.symbol_name);
                }
                std::vector<int32_t> child_remap;
                if (csub) child_remap.resize(node.args.size(), -1);
                for (size_t ai = 0; ai < node.args.size(); ++ai) {
                    const StitchArgDef &sa = node.args[ai];
                    if (!sa.is_input) {
                        if (!walk(sa.index)) return false;
                        continue;
                    }
                    int32_t root_in = -1;
                    if (depth == 0) {
                        root_in = static_cast<int32_t>(sa.index);
                        has_any_input = true;
                        max_input_idx = std::max(max_input_idx, sa.index);
                    } else if (sa.index < input_remap.size()) {
                        root_in = input_remap[sa.index];
                    }
                    if (csub) {
                        child_remap[ai] = root_in;
                    } else if (root_in >= 0 && cmod && cfn && ai < cfn->arg_type_ids.size()) {
                        auto &sp = input_specs[static_cast<uint32_t>(root_in)];
                        if (!sp.seen) {
                            sp.seen = true;
                            sp.mod = cmod;
                            sp.fn = cfn;
                            sp.param_pos = static_cast<uint32_t>(ai);
                            sp.tid = cfn->arg_type_ids[ai];
                            for (const auto &ep : cmod->entries) {
                                if (ep.func_name == cfn->name) {
                                    for (const auto &inm : ep.inputs) {
                                        if (inm.arg_index == ai) {
                                            sp.meta = inm;
                                            break;
                                        }
                                    }
                                    break;
                                }
                            }
                        }
                    }
                }
                if (csub) {
                    if (!scan_graph(*csub, csub->output_node_index, child_remap, depth + 1)) return false;
                }
                return true;
            };
            return walk(start_ni);
        };
        if (!scan_graph(root_graph, root_graph.output_node_index, {}, 0)) {
            ralloc_free(b_.shader);
            out.status = status_;
            out.error_detail = err_;
            return out;
        }

        const uint32_t num_inputs = has_any_input ? (max_input_idx + 1u) : 0u;
        std::vector<AirVal> graph_inputs(num_inputs);
        uint32_t next_buf = 0, next_tex = 0, next_samp = 0, next_frag_var = 0, next_vert_attr = 0;
        std::unordered_set<uint32_t> explicit_frag_vars;
        for (uint32_t k = 0; k < num_inputs; ++k) {
            auto it = input_specs.find(k);
            if (it == input_specs.end() || !it->second.seen || !it->second.mod) continue;
            const auto &sp = it->second;
            cur_mod_ = sp.mod;
            AirArgMeta am = sp.meta;
            am.arg_index = k;
            uint32_t bind_tid = sp.tid;
            if (am.kind == AirArgKind::Unknown && bind_tid < cur_mod_->types.size()) {
                uint32_t check_tid = bind_tid;
                if (cur_mod_->types[check_tid].kind == TypeKind::Struct &&
                    cur_mod_->types[check_tid].fields.size() == 1u) {
                    check_tid = cur_mod_->types[check_tid].fields[0];
                }
                const AirType &t = cur_mod_->types[check_tid];
                if (t.kind == TypeKind::Pointer) {
                    const std::string opq =
                        (t.elem_type < cur_mod_->types.size() && cur_mod_->types[t.elem_type].kind == TypeKind::Opaque)
                            ? cur_mod_->types[t.elem_type].name
                            : std::string();
                    if (opq.find("texture") != std::string::npos || opq.find("depth") != std::string::npos) {
                        am.kind = AirArgKind::Texture;
                        am.location_index = next_tex++;
                        am.has_location_index = true;
                        am.access = 1u;
                        am.tex_depth = (opq.find("depth") != std::string::npos);
                        am.tex_array = (opq.find("array") != std::string::npos);
                        if (opq.find("buffer") != std::string::npos) am.tex_dim = 5;
                        else if (opq.find("2d_ms") != std::string::npos) am.tex_dim = 6;
                        else if (opq.find("cube") != std::string::npos) am.tex_dim = 4;
                        else if (opq.find("3d") != std::string::npos) am.tex_dim = 3;
                        else if (opq.find("1d") != std::string::npos) am.tex_dim = 1;
                        else am.tex_dim = 2;
                        bind_tid = check_tid;
                    } else if (opq.find("sampler") != std::string::npos) {
                        am.kind = AirArgKind::Sampler;
                        am.location_index = next_samp++;
                        am.has_location_index = true;
                        bind_tid = check_tid;
                    } else {
                        am.kind = AirArgKind::Buffer;
                        am.location_index = next_buf++;
                        am.has_location_index = true;
                        am.address_space = t.addr_space ? t.addr_space : 1u;
                        am.access = (am.address_space == 2u) ? 1u : 3u;
                        bind_tid = check_tid;
                    }
                } else if (entry_.stage == AirStage::Vertex) {
                    am.kind = AirArgKind::VertexInput;
                    am.location_index = next_vert_attr++;
                    am.has_location_index = true;
                } else if (entry_.stage == AirStage::Fragment) {
                    if (am.arg_name == "position" && t.kind == TypeKind::Vector && t.count == 4) {
                        am.kind = AirArgKind::Position;
                    } else {
                        am.kind = AirArgKind::FragmentInput;
                        am.location_index = next_frag_var;
                        am.has_location_index = true;
                        explicit_frag_vars.insert(next_frag_var++);
                    }
                } else {
                    am.kind = AirArgKind::ThreadPosInGrid;
                }
            }
            if (!bind_single_entry_arg(am, bind_tid, explicit_frag_vars, next_frag_var, next_vert_attr, graph_inputs[k])) {
                ralloc_free(b_.shader);
                out.status = status_;
                out.error_detail = err_;
                return out;
            }
        }

        AirVal ret_val;
        const AirModule *ret_mod = nullptr;
        uint32_t ret_tid = 0;
        if (!inline_stitch_graph(root_graph, graph_inputs, nullptr, 0u, ret_val, &ret_mod, &ret_tid)) {
            ralloc_free(b_.shader);
            out.status = status_;
            out.error_detail = err_;
            return out;
        }

        if (entry_.stage != AirStage::Compute && ret_mod) {
            cur_mod_ = ret_mod;
            std::vector<AirOutputMeta> out_list;
            const std::string out_cname = root_graph.nodes[root_graph.output_node_index].callee_name;
            for (const auto &ep : ret_mod->entries) {
                if (ep.func_name == out_cname && !ep.outputs.empty() &&
                    ep.stage != AirStage::Visible) {
                    out_list = ep.outputs;
                    break;
                }
            }
            if (out_list.empty()) {
                AirOutputMeta om{};
                om.struct_elem_index = 0;
                if (entry_.stage == AirStage::Fragment) {
                    om.kind = AirOutputKind::RenderTarget;
                    om.rt_index = 0;
                } else if (entry_.stage == AirStage::Vertex) {
                    om.kind = AirOutputKind::Position;
                }
                out_list.push_back(om);
            }
            if (!emit_stage_outputs_list(out_list, ret_val)) {
                ralloc_free(b_.shader);
                out.status = status_;
                out.error_detail = err_;
                return out;
            }
        }

        if (status_ != NM_AIR_OK || !finalize_dynamic_threadgroup_layout()) {
            ralloc_free(b_.shader);
            out.status = (status_ != NM_AIR_OK) ? status_ : NM_AIR_ERR_NIR_LOWERING_FAILED;
            out.error_detail = err_;
            return out;
        }
        out.status = NM_AIR_OK;
        out.nir = b_.shader;
        out.meta = std::move(meta_);
        return out;
    }

    // Unified recursive spill/reload slot for cross-BB values, PHIs, and multi-exit returns
    // (SSA, Pointer, or arbitrarily nested Struct/Array aggregates; B1-P0.5 & B1-P0.6).
    // Mesa's nir_lower_vars_to_ssa converts all of these temp vars back into pure SSA!
    struct SpillSlot {
        uint32_t type_id = 0;
        bool is_ptr_offset = false;
        bool is_agg = false;
        bool has_ptr_tmpl = false;
        bool has_null_state = false;
        bool has_const_off = false;
        uint64_t const_off = 0;
        nir_variable *var = nullptr;            // SSA value or Pointer byte_offset
        nir_variable *global_va_var = nullptr;  // optional u64 GPU VA for PtrKind::GlobalAddr
        nir_variable *null_tex_var = nullptr;   // optional i1 for Pointer/Texture null state or Selected cond
        nir_variable *base_id_var = nullptr;    // optional u32 base selector for multi-base Pointer PHIs/spills
        PointerRef ptr_tmpl{};                  // local template for pointer fields inside nested aggregates / returns
        std::vector<PointerRef> multi_bases;    // distinct active storage bases when base_id_var != nullptr
        std::vector<SpillSlot> agg_children;    // recursive child slots for nested Struct/Array aggregates
    };

    bool create_spill_slot_rec(uint32_t tid, const char *prefix, SpillSlot &out, uint32_t &leaf_budget, int depth) {
        out = SpillSlot{};
        out.type_id = tid;
        if (depth > 12 || leaf_budget == 0 || tid >= cur_mod_->types.size()) return false;
        const AirType &t = cur_mod_->types[tid];
        if (t.kind == TypeKind::Pointer && !is_simdgroup_event_ptr_type(tid)) {
            --leaf_budget;
            out.is_ptr_offset = true;
            out.var = create_temp_var(glsl_uint_type(), prefix);
            out.global_va_var = create_temp_var(glsl_uint64_t_type(), "pva");
            out.null_tex_var = create_temp_var(glsl_bool_type(), "ptexnull");
            return true;
        }
        if (t.kind == TypeKind::Struct && !t.fields.empty() && t.fields.size() <= 256) {
            out.is_agg = true;
            out.agg_children.resize(t.fields.size());
            for (size_t fi = 0; fi < t.fields.size(); ++fi) {
                if (!create_spill_slot_rec(t.fields[fi], prefix, out.agg_children[fi], leaf_budget, depth + 1)) {
                    return false;
                }
            }
            return true;
        }
        if ((t.kind == TypeKind::Array || is_non_nir_vector_type(tid)) && t.count > 0 && t.count <= 256) {
            out.is_agg = true;
            out.agg_children.resize(static_cast<size_t>(t.count));
            for (size_t ei = 0; ei < static_cast<size_t>(t.count); ++ei) {
                if (!create_spill_slot_rec(t.elem_type, prefix, out.agg_children[ei], leaf_budget, depth + 1)) {
                    return false;
                }
            }
            return true;
        }
        uint32_t nc = 1, bs = 32; bool fp = false;
        if (get_vec_info(tid, nc, bs, fp)) {
            --leaf_budget;
            out.var = create_temp_var(glsl_type_for(tid), prefix);
            return true;
        }
        return false;
    }

    bool create_spill_slot(uint32_t tid, const char *prefix, SpillSlot &out) {
        uint32_t budget = 512u;
        return create_spill_slot_rec(tid, prefix, out, budget, 0);
    }

    struct PrePtrSummary {
        PointerRef tmpl{};
        bool has_tmpl = false;
        std::vector<PointerRef> bases;
        bool maybe_null = false;
    };

    struct CalleePrepassMemo {
        std::unordered_map<uint32_t, PointerRef> ret_ptr_templates;
        std::unordered_map<uint32_t, std::vector<PointerRef>> ret_ptr_multi_bases;
        std::unordered_set<uint32_t> ret_ptr_maybe_null;
        std::unordered_map<uint32_t, std::map<std::vector<uint32_t>, PrePtrSummary>> ret_agg_ptr_fields;
    };

    struct PreAllocaState {
        uint32_t next_synth_id = 1u;
        uint64_t mutations = 0u;
        uint64_t any_mut_gen = 0u;
        uint64_t cycles_seen = 0u;
        uint64_t callee_calls = 0u;
        std::unordered_map<uint64_t, uint64_t> alloca_ver;
        std::unordered_map<uint64_t, std::unordered_map<uint64_t, PrePtrSummary>> slot_summaries;
        std::unordered_map<uint64_t, PrePtrSummary> all_summaries;
        std::unordered_set<uint64_t> has_dyn_store;
        std::unordered_map<std::string, CalleePrepassMemo> callee_memo;
    };

    static void append_u64_sig(std::string &out, uint64_t v) {
        const char *bytes = reinterpret_cast<const char *>(&v);
        out.append(bytes, sizeof(v));
    }

    static void append_ptr_ref_sig(std::string &out, const PointerRef &p, uint32_t depth = 0u) {
        append_u64_sig(out, static_cast<uint64_t>(p.kind));
        append_u64_sig(out, (static_cast<uint64_t>(p.metal_index) << 32) | p.desc_slot);
        append_u64_sig(out, (static_cast<uint64_t>(p.array_length) << 32) | p.buffer_size);
        append_u64_sig(out, (static_cast<uint64_t>(p.pointee_tid) << 32) | p.tex_dim);
        const uint64_t flags =
            (p.tex_array ? 1ULL : 0ULL) |
            (p.tex_depth ? 2ULL : 0ULL) |
            (p.is_resource_array_ptr ? 4ULL : 0ULL) |
            (p.local_is_typed_array ? 8ULL : 0ULL) |
            (p.local_is_scalar_or_vec ? 16ULL : 0ULL) |
            (p.is_null_tex ? 32ULL : 0ULL) |
            (p.is_null_or_dead_const ? 64ULL : 0ULL) |
            (p.is_constant_space ? 128ULL : 0ULL) |
            (p.is_direct_st6_ubo ? 256ULL : 0ULL) |
            (p.tex_signed ? 512ULL : 0ULL);
        append_u64_sig(out, (flags << 40) | (static_cast<uint64_t>(p.access) << 20) | p.address_space);
        append_u64_sig(out, (static_cast<uint64_t>(p.fc_index) << 32) | p.shared_base);
        append_u64_sig(out, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p.local_var)));
        append_u64_sig(out, (static_cast<uint64_t>(p.local_elem_tid) << 32) | p.local_elem_stride);
        append_u64_sig(out, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p.argbuf_fields.get())));
        append_u64_sig(out, p.vft_location);
        append_u64_sig(out, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p.fn_ref_mod)));
        append_u64_sig(out, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p.fn_ref)));
        if (depth < 4u && (p.sel_true || p.sel_false)) {
            append_u64_sig(out, (p.sel_true ? 1ULL : 0ULL) | (p.sel_false ? 2ULL : 0ULL));
            if (p.sel_true) append_ptr_ref_sig(out, *p.sel_true, depth + 1u);
            if (p.sel_false) append_ptr_ref_sig(out, *p.sel_false, depth + 1u);
        }
    }

    static void append_pre_summary_sig(std::string &out, const PrePtrSummary &sum) {
        append_u64_sig(out, (sum.has_tmpl ? 1ULL : 0ULL) | (sum.maybe_null ? 2ULL : 0ULL) |
                                (static_cast<uint64_t>(sum.bases.size()) << 8));
        if (sum.has_tmpl) append_ptr_ref_sig(out, sum.tmpl);
        for (const auto &b : sum.bases) append_ptr_ref_sig(out, b);
    }

    struct PrePtrAnalysis {
        std::unordered_map<uint32_t, PointerRef> ptr_templates;
        std::unordered_map<uint32_t, std::vector<PointerRef>> ptr_multi_bases;
        std::unordered_set<uint32_t> ptr_maybe_null;
        std::unordered_map<uint32_t, std::map<std::vector<uint32_t>, PrePtrSummary>> agg_ptr_fields;
    };

    static uint64_t pre_alloca_key(const PointerRef &p) {
        if (p.local_var != nullptr) {
            return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p.local_var));
        }
        return (UINT64_C(1) << 63) | static_cast<uint64_t>(p.metal_index);
    }

    static bool is_synth_local_alloca(const PointerRef &p) {
        return p.kind == PtrKind::LocalAlloca && p.local_var == nullptr;
    }

    static bool is_better_ptr_tmpl(const PointerRef &cand, const PointerRef *cur) {
        if (cand.kind == PtrKind::Invalid) return false;
        if (!cur) return true;
        if (cur->kind == PtrKind::Invalid) return true;
        if (cur->is_null_tex && !cand.is_null_tex) return true;
        return false;
    }

    static bool merge_pre_summary(PrePtrSummary &dst, const PrePtrSummary &src, bool &changed, bool filter_synth = false) {
        if (src.maybe_null && !dst.maybe_null) {
            dst.maybe_null = true;
            changed = true;
        }
        if (src.has_tmpl && !(filter_synth && is_synth_local_alloca(src.tmpl)) &&
            is_better_ptr_tmpl(src.tmpl, dst.has_tmpl ? &dst.tmpl : nullptr)) {
            dst.tmpl = src.tmpl;
            dst.tmpl.byte_offset = nullptr;
            dst.tmpl.null_tex_cond = nullptr;
            dst.tmpl.sel_cond = nullptr;
            dst.has_tmpl = true;
            changed = true;
        }
        const size_t prev = dst.bases.size();
        for (const auto &b : src.bases) {
            if (filter_synth && is_synth_local_alloca(b)) continue;
            if (!collect_ptr_active_bases(b, dst.bases)) return false;
        }
        if (dst.bases.size() > prev) changed = true;
        return true;
    }

    bool compute_agg_path_byte_offset(uint32_t agg_tid,
                                      const std::vector<uint32_t> &path,
                                      uint64_t &out_off) const {
        out_off = 0u;
        uint32_t cur_tid = agg_tid;
        for (uint32_t idx : path) {
            if (cur_tid >= cur_mod_->types.size()) return false;
            const AirType &ct = cur_mod_->types[cur_tid];
            if (ct.kind == TypeKind::Struct) {
                if (idx >= ct.fields.size()) return false;
                out_off += cur_mod_->struct_field_offset(cur_tid, idx);
                cur_tid = ct.fields[idx];
            } else if (ct.kind == TypeKind::Array) {
                if (idx >= ct.count) return false;
                const uint32_t esz = cur_mod_->type_size_bytes(ct.elem_type);
                const uint32_t eal = cur_mod_->type_align_bytes(ct.elem_type);
                const uint32_t str = (eal > 1u) ? ((esz + eal - 1u) & ~(eal - 1u)) : esz;
                out_off += static_cast<uint64_t>(idx) * str;
                cur_tid = ct.elem_type;
            } else {
                return false;
            }
        }
        return true;
    }

    void collect_agg_ptr_paths(uint32_t tid,
                               std::vector<uint32_t> &cur_path,
                               uint64_t cur_off,
                               std::vector<std::pair<std::vector<uint32_t>, uint64_t>> &out,
                               uint32_t depth = 0) const {
        if (!cur_mod_ || tid >= cur_mod_->types.size() || depth > 8u || out.size() >= 64u) return;
        const AirType &t = cur_mod_->types[tid];
        if (t.kind == TypeKind::Pointer && !is_simdgroup_event_ptr_type(tid)) {
            out.push_back({cur_path, cur_off});
            return;
        }
        if (t.kind == TypeKind::Struct) {
            for (uint32_t fi = 0; fi < t.fields.size() && out.size() < 64u; ++fi) {
                cur_path.push_back(fi);
                collect_agg_ptr_paths(t.fields[fi], cur_path, cur_off + cur_mod_->struct_field_offset(tid, fi), out, depth + 1u);
                cur_path.pop_back();
            }
        } else if (t.kind == TypeKind::Array && t.count > 0 && t.count <= 256u) {
            const uint32_t esz = cur_mod_->type_size_bytes(t.elem_type);
            const uint32_t eal = cur_mod_->type_align_bytes(t.elem_type);
            const uint32_t str = (eal > 1u) ? ((esz + eal - 1u) & ~(eal - 1u)) : esz;
            for (uint32_t ei = 0; ei < static_cast<uint32_t>(t.count) && out.size() < 256u; ++ei) {
                cur_path.push_back(ei);
                collect_agg_ptr_paths(t.elem_type, cur_path, cur_off + static_cast<uint64_t>(ei) * str, out, depth + 1u);
                cur_path.pop_back();
            }
        }
    }

    void seed_pre_agg_from_airval(const AirVal &av,
                                  std::vector<uint32_t> &path,
                                  std::map<std::vector<uint32_t>, PrePtrSummary> &out,
                                  uint32_t depth = 0) const {
        if (depth > 12u || out.size() >= 256u) return;
        if (av.is_ptr) {
            PrePtrSummary sum;
            sum.tmpl = av.ptr;
            sum.tmpl.byte_offset = nullptr;
            sum.tmpl.null_tex_cond = nullptr;
            sum.tmpl.sel_cond = nullptr;
            sum.has_tmpl = (av.ptr.kind != PtrKind::Invalid);
            collect_ptr_active_bases(av.ptr, sum.bases);
            sum.maybe_null = (av.ptr.null_tex_cond != nullptr || av.ptr.is_null_tex || av.ptr.kind == PtrKind::Invalid);
            out[path] = std::move(sum);
            return;
        }
        if (av.is_agg) {
            for (uint32_t fi = 0; fi < av.agg.size() && out.size() < 256u; ++fi) {
                path.push_back(fi);
                seed_pre_agg_from_airval(av.agg[fi], path, out, depth + 1u);
                path.pop_back();
            }
        }
    }

    void trace_const_ptr_chain(const AirFunction &fn,
                               uint32_t start_vid,
                               uint32_t fallback_pointee_tid,
                               uint64_t &out_bo,
                               bool &out_is_const,
                               uint32_t &out_root_vid) const {
        out_bo = 0u;
        out_is_const = true;
        uint32_t cur_vid = start_vid;
        for (uint32_t step = 0; step < 16u; ++step) {
            if (const AirInst *si = fn.get_inst(cur_vid)) {
                if (si->kind == InstKind::Cast && !si->operands.empty() &&
                    (si->opcode == 11 || si->opcode == 12 || si->opcode == 0xFFFFu)) {
                    cur_vid = si->operands[0];
                    continue;
                }
                if (si->kind == InstKind::Gep && si->operands.size() >= 2) {
                    uint32_t ct_id = si->aux_type_id;
                    if (ct_id == 0u) {
                        if (const AirValueRef *op0 = cur_mod_->lookup_value(&fn, si->operands[0]);
                            op0 && op0->type_id < cur_mod_->types.size() &&
                            cur_mod_->types[op0->type_id].kind == TypeKind::Pointer) {
                            ct_id = cur_mod_->types[op0->type_id].elem_type;
                        } else {
                            ct_id = fallback_pointee_tid;
                        }
                    }
                    uint32_t step_bo = 0u;
                    for (size_t gi = 1; gi < si->operands.size(); ++gi) {
                        const AirConstant *ic = cur_mod_->lookup_constant(&fn, si->operands[gi]);
                        uint32_t iv = 0u;
                        if (ic && ic->kind == ValueKind::ConstNull) {
                            iv = 0u;
                        } else if (ic && ic->kind == ValueKind::ConstInt) {
                            iv = static_cast<uint32_t>(ic->int_val);
                        } else {
                            out_is_const = false;
                            break;
                        }
                        if (gi == 1) {
                            step_bo += iv * cur_mod_->type_size_bytes(ct_id);
                        } else if (ct_id < cur_mod_->types.size()) {
                            const AirType &ct = cur_mod_->types[ct_id];
                            if (ct.kind == TypeKind::Struct) {
                                step_bo += cur_mod_->struct_field_offset(ct_id, iv);
                                if (iv < ct.fields.size()) ct_id = ct.fields[iv];
                            } else if (ct.kind == TypeKind::Array) {
                                const uint32_t esz = cur_mod_->type_size_bytes(ct.elem_type);
                                const uint32_t eal = cur_mod_->type_align_bytes(ct.elem_type);
                                const uint32_t str = (eal > 1u) ? ((esz + eal - 1u) & ~(eal - 1u)) : esz;
                                step_bo += iv * str;
                                ct_id = ct.elem_type;
                            } else if (ct.kind == TypeKind::Vector) {
                                step_bo += iv * cur_mod_->type_size_bytes(ct.elem_type);
                                ct_id = ct.elem_type;
                            }
                        }
                    }
                    out_bo += step_bo;
                    cur_vid = si->operands[0];
                    continue;
                }
                break;
            }
            if (const AirConstant *c = cur_mod_->lookup_constant(&fn, cur_vid)) {
                if (c->kind == ValueKind::ConstExprCast && !c->elems.empty() &&
                    (c->opcode == 11 || c->opcode == 12)) {
                    cur_vid = c->elems[0];
                    continue;
                }
                if (c->kind == ValueKind::ConstExprGep && c->elems.size() >= 2) {
                    uint32_t ct_id = c->gep_src_type;
                    if (ct_id == 0u) {
                        if (const AirValueRef *op0 = cur_mod_->lookup_value(&fn, c->elems[0]);
                            op0 && op0->type_id < cur_mod_->types.size() &&
                            cur_mod_->types[op0->type_id].kind == TypeKind::Pointer) {
                            ct_id = cur_mod_->types[op0->type_id].elem_type;
                        } else {
                            ct_id = fallback_pointee_tid;
                        }
                    }
                    uint32_t step_bo = 0u;
                    for (size_t gi = 1; gi < c->elems.size(); ++gi) {
                        const AirConstant *ic = cur_mod_->lookup_constant(&fn, c->elems[gi]);
                        uint32_t iv = 0u;
                        if (ic && ic->kind == ValueKind::ConstNull) {
                            iv = 0u;
                        } else if (ic && ic->kind == ValueKind::ConstInt) {
                            iv = static_cast<uint32_t>(ic->int_val);
                        } else {
                            out_is_const = false;
                            break;
                        }
                        if (gi == 1) {
                            step_bo += iv * cur_mod_->type_size_bytes(ct_id);
                        } else if (ct_id < cur_mod_->types.size()) {
                            const AirType &ct = cur_mod_->types[ct_id];
                            if (ct.kind == TypeKind::Struct) {
                                step_bo += cur_mod_->struct_field_offset(ct_id, iv);
                                if (iv < ct.fields.size()) ct_id = ct.fields[iv];
                            } else if (ct.kind == TypeKind::Array) {
                                const uint32_t esz = cur_mod_->type_size_bytes(ct.elem_type);
                                const uint32_t eal = cur_mod_->type_align_bytes(ct.elem_type);
                                const uint32_t str = (eal > 1u) ? ((esz + eal - 1u) & ~(eal - 1u)) : esz;
                                step_bo += iv * str;
                                ct_id = ct.elem_type;
                            } else if (ct.kind == TypeKind::Vector) {
                                step_bo += iv * cur_mod_->type_size_bytes(ct.elem_type);
                                ct_id = ct.elem_type;
                            }
                        }
                    }
                    out_bo += step_bo;
                    cur_vid = c->elems[0];
                    continue;
                }
            }
            break;
        }
        out_root_vid = cur_vid;
    }

    bool run_ptr_prepass(const AirFunction &fn,
                         PrePtrAnalysis &an,
                         PreAllocaState &alloca_state,
                         std::unordered_set<const AirFunction *> &visiting,
                         uint32_t depth) {
        const size_t nbb = fn.blocks.size();
        const uint32_t entry_synth_id = alloca_state.next_synth_id;
        std::vector<uint64_t> local_synth_keys;
        struct LocalSynthCleanup {
            PreAllocaState &st;
            const std::vector<uint64_t> &keys;
            bool enabled;
            ~LocalSynthCleanup() {
                if (!enabled) return;
                for (uint64_t k : keys) {
                    st.slot_summaries.erase(k);
                    st.all_summaries.erase(k);
                    st.has_dyn_store.erase(k);
                    st.alloca_ver.erase(k);
                }
                // Keep next_synth_id strictly monotonic so sibling callees never collide in callee_memo.
            }
        } local_synth_cleanup{alloca_state, local_synth_keys, depth > 0u};
        auto note_alloca_mut = [&](const PointerRef &dp) {
            ++alloca_state.alloca_ver[pre_alloca_key(dp)];
            ++alloca_state.any_mut_gen;
            if (depth == 0u || dp.local_var != nullptr || dp.metal_index < entry_synth_id) {
                ++alloca_state.mutations;
            }
        };
        // Offset of a load or store within the object that a chain starts from. The start can be a parameter of an inlined
        // function whose argument already points into the object, at a constant or run-time offset. The offset within a
        // resource array has to be known: every element has its own descriptor slot.
        auto trace_chain = [&](uint32_t start_vid, uint32_t fallback_pointee_tid, uint64_t &out_bo, bool &out_is_const,
                               uint32_t &out_root_vid) {
            trace_const_ptr_chain(fn, start_vid, fallback_pointee_tid, out_bo, out_is_const, out_root_vid);
            if (!out_is_const) return;
            auto it = an.ptr_templates.find(out_root_vid);
            if (it == an.ptr_templates.end()) return;
            uint64_t start = 0u;
            if (it->second.byte_offset) {
                if (eval_const_u64(it->second.byte_offset, start)) out_bo += start;
                else out_is_const = false;
            } else if (it->second.is_resource_array_ptr) {
                out_is_const = false;
            }
        };
        std::unordered_set<uint32_t> known_alloca_roots;
        std::unordered_set<uint32_t> known_argbuf_roots;
        for (const auto &[vid, pr] : an.ptr_templates) {
            if (pr.kind == PtrKind::LocalAlloca) known_alloca_roots.insert(vid);
            if (pr.kind == PtrKind::ArgumentBuffer) known_argbuf_roots.insert(vid);
        }
        for (uint32_t bi = 0; bi < nbb; ++bi) {
            for (const auto &inst : fn.blocks[bi].insts) {
                if (inst.kind == InstKind::Alloca && inst.value_id != 0) {
                    known_alloca_roots.insert(inst.value_id);
                    if (!an.ptr_templates.count(inst.value_id)) {
                        PointerRef sp{};
                        sp.kind = PtrKind::LocalAlloca;
                        sp.local_var = nullptr;
                        sp.metal_index = alloca_state.next_synth_id++;
                        sp.pointee_tid = inst.aux_type_id;
                        local_synth_keys.push_back(pre_alloca_key(sp));
                        an.ptr_templates[inst.value_id] = sp;
                        an.ptr_multi_bases[inst.value_id] = {sp};
                    }
                }
            }
        }

        auto is_vid_maybe_null = [&](uint32_t vid) -> bool {
            if (an.ptr_maybe_null.count(vid)) return true;
            if (const AirConstant *c = cur_mod_->lookup_constant(&fn, vid)) {
                if (c->kind == ValueKind::ConstNull || c->kind == ValueKind::ConstUndef ||
                    c->kind == ValueKind::ConstPoison ||
                    (c->kind == ValueKind::ConstExprCast && c->opcode == 10u &&
                     c->type_id < cur_mod_->types.size() &&
                     cur_mod_->types[c->type_id].kind == TypeKind::Pointer)) {
                    return true;
                }
            }
            return false;
        };
        auto lookup_ptr_tmpl = [&](uint32_t vid, PointerRef &out_p) -> bool {
            if (auto it = an.ptr_templates.find(vid); it != an.ptr_templates.end()) {
                out_p = it->second;
                return true;
            }
            if (const AirGlobalVar *gv = cur_mod_->lookup_global(vid)) {
                out_p = materialize_global_ptr(vid, *gv);
                an.ptr_templates[vid] = out_p;
                std::vector<PointerRef> bases;
                if (collect_ptr_active_bases(out_p, bases) && !bases.empty()) an.ptr_multi_bases[vid] = std::move(bases);
                return true;
            }
            if (const AirFunction *f = cur_mod_->lookup_function(vid)) {
                out_p = PointerRef{};
                out_p.kind = PtrKind::FunctionRef;
                out_p.fn_ref_mod = cur_mod_;
                out_p.fn_ref = f;
                an.ptr_templates[vid] = out_p;
                an.ptr_multi_bases[vid] = {out_p};
                return true;
            }
            if (const AirConstant *c = cur_mod_->lookup_constant(&fn, vid)) {
                if (c->kind == ValueKind::ConstExprCast || c->kind == ValueKind::ConstExprGep) {
                    AirVal cv = materialize_constant(fn, *c);
                    if (cv.is_ptr && cv.ptr.kind != PtrKind::Invalid) {
                        out_p = cv.ptr;
                        an.ptr_templates[vid] = out_p;
                        std::vector<PointerRef> bases;
                        if (collect_ptr_active_bases(out_p, bases) && !bases.empty()) {
                            an.ptr_multi_bases[vid] = std::move(bases);
                        }
                        return true;
                    }
                }
            }
            return false;
        };
        auto lookup_ptr_bases = [&](uint32_t vid, std::vector<PointerRef> &out_bases) -> bool {
            if (auto it = an.ptr_multi_bases.find(vid); it != an.ptr_multi_bases.end()) {
                for (const auto &b : it->second) {
                    if (!collect_ptr_active_bases(b, out_bases)) return false;
                }
                return true;
            }
            PointerRef p;
            if (lookup_ptr_tmpl(vid, p)) {
                return collect_ptr_active_bases(p, out_bases);
            }
            return true;
        };
        auto build_vid_summary = [&](uint32_t vid, PrePtrSummary &out_sum) -> bool {
            out_sum = PrePtrSummary{};
            PointerRef tp;
            if (lookup_ptr_tmpl(vid, tp)) {
                out_sum.tmpl = tp;
                out_sum.has_tmpl = (tp.kind != PtrKind::Invalid);
            }
            if (!lookup_ptr_bases(vid, out_sum.bases)) return false;
            out_sum.maybe_null = is_vid_maybe_null(vid);
            return true;
        };
        auto resolve_internal_callee = [&](const AirInst &inst) -> const AirFunction * {
            const AirFunction *callee = cur_mod_->lookup_function(inst.callee_val_id);
            if (!callee) {
                PointerRef fp;
                if (lookup_ptr_tmpl(inst.callee_val_id, fp) && fp.kind == PtrKind::FunctionRef &&
                    fp.fn_ref && (fp.fn_ref_mod == nullptr || fp.fn_ref_mod == cur_mod_)) {
                    callee = fp.fn_ref;
                }
            }
            if (callee && !callee->is_declaration && !callee->blocks.empty()) {
                return callee;
            }
            return nullptr;
        };
        auto append_arg_alloca_vers = [&](std::string &out, const PointerRef &pr) {
            if (pr.kind == PtrKind::LocalAlloca) {
                const uint64_t ak = pre_alloca_key(pr);
                auto vit = alloca_state.alloca_ver.find(ak);
                append_u64_sig(out, ak);
                append_u64_sig(out, (vit != alloca_state.alloca_ver.end()) ? vit->second : 0ULL);
                // Include unconditional alloca mutation generation so non-root transitive LocalAlloca->LocalAlloca reads stay 100% sound.
                append_u64_sig(out, alloca_state.any_mut_gen);
            }
        };
        auto run_callee_prepass = [&](const AirFunction *callee,
                                      const AirInst &call_inst,
                                      PrePtrAnalysis &sub_an) -> bool {
            std::string memo_key;
            memo_key.reserve(128u);
            append_u64_sig(memo_key, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(callee)));
            const size_t nargs = std::min(callee->arg_value_ids.size(), call_inst.operands.size());
            append_u64_sig(memo_key, nargs);
            for (size_t ai = 0; ai < nargs; ++ai) {
                const uint32_t caller_vid = call_inst.operands[ai];
                const uint32_t callee_vid = callee->arg_value_ids[ai];
                uint64_t arg_bits = 0u;
                PointerRef tp;
                const bool has_tp = lookup_ptr_tmpl(caller_vid, tp);
                if (has_tp) {
                    sub_an.ptr_templates[callee_vid] = tp;
                    arg_bits |= 1u;
                }
                std::vector<PointerRef> bases;
                if (!lookup_ptr_bases(caller_vid, bases)) return false;
                if (!bases.empty()) {
                    arg_bits |= 2u;
                }
                const bool mnull = is_vid_maybe_null(caller_vid);
                if (mnull) {
                    sub_an.ptr_maybe_null.insert(callee_vid);
                    arg_bits |= 4u;
                }
                auto ait = an.agg_ptr_fields.find(caller_vid);
                const bool has_agg = (ait != an.agg_ptr_fields.end() && !ait->second.empty());
                if (has_agg) {
                    sub_an.agg_ptr_fields[callee_vid] = ait->second;
                    arg_bits |= 8u;
                }
                append_u64_sig(memo_key, (static_cast<uint64_t>(callee_vid) << 32) | arg_bits);
                if (has_tp) {
                    append_ptr_ref_sig(memo_key, tp);
                    append_arg_alloca_vers(memo_key, tp);
                }
                if (!bases.empty()) {
                    append_u64_sig(memo_key, bases.size());
                    for (const auto &b : bases) {
                        append_ptr_ref_sig(memo_key, b);
                        append_arg_alloca_vers(memo_key, b);
                    }
                    sub_an.ptr_multi_bases[callee_vid] = std::move(bases);
                }
                if (has_agg) {
                    append_u64_sig(memo_key, ait->second.size());
                    for (const auto &[path, fsum] : ait->second) {
                        append_u64_sig(memo_key, path.size());
                        for (uint32_t pi : path) append_u64_sig(memo_key, pi);
                        append_pre_summary_sig(memo_key, fsum);
                        if (fsum.has_tmpl) append_arg_alloca_vers(memo_key, fsum.tmpl);
                        for (const auto &b : fsum.bases) append_arg_alloca_vers(memo_key, b);
                    }
                }
            }
            if (auto mit = alloca_state.callee_memo.find(memo_key); mit != alloca_state.callee_memo.end()) {
                const CalleePrepassMemo &ce = mit->second;
                sub_an.ptr_templates = ce.ret_ptr_templates;
                sub_an.ptr_multi_bases = ce.ret_ptr_multi_bases;
                sub_an.ptr_maybe_null = ce.ret_ptr_maybe_null;
                sub_an.agg_ptr_fields = ce.ret_agg_ptr_fields;
                return true;
            }
            // Bound total interprocedural prepass work on pathological deep C++ template trees
            // (e.g. 360 KiB Apple tensorops matmul kernels) to prevent >180s compile timeouts.
            if (alloca_state.callee_calls >= 2048u) {
                ++alloca_state.cycles_seen;
                return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE,
                            "interprocedural pointer prepass exceeded call budget");
            }
            ++alloca_state.callee_calls;
            const uint64_t pre_mut = alloca_state.mutations;
            const uint64_t pre_cyc = alloca_state.cycles_seen;
            visiting.insert(callee);
            const bool ok = run_ptr_prepass(*callee, sub_an, alloca_state, visiting, depth + 1u);
            visiting.erase(callee);
            if (ok && alloca_state.mutations == pre_mut && alloca_state.cycles_seen == pre_cyc &&
                alloca_state.callee_memo.size() < 16384u) {
                CalleePrepassMemo ce;
                for (const auto &cbb : callee->blocks) {
                    for (const auto &ci : cbb.insts) {
                        if (ci.kind != InstKind::Ret || ci.operands.empty()) continue;
                        const uint32_t rvid = ci.operands[0];
                        if (auto it = sub_an.ptr_templates.find(rvid); it != sub_an.ptr_templates.end()) {
                            ce.ret_ptr_templates[rvid] = it->second;
                        }
                        if (auto it = sub_an.ptr_multi_bases.find(rvid); it != sub_an.ptr_multi_bases.end()) {
                            ce.ret_ptr_multi_bases[rvid] = it->second;
                        }
                        if (sub_an.ptr_maybe_null.count(rvid)) {
                            ce.ret_ptr_maybe_null.insert(rvid);
                        }
                        if (auto it = sub_an.agg_ptr_fields.find(rvid); it != sub_an.agg_ptr_fields.end()) {
                            ce.ret_agg_ptr_fields[rvid] = it->second;
                        }
                    }
                }
                alloca_state.callee_memo.emplace(std::move(memo_key), std::move(ce));
            }
            return ok;
        };

        const size_t max_ptr_passes = (depth == 0u) ? std::max<size_t>(32u, nbb * 2u)
                                                    : std::min<size_t>(16u, std::max<size_t>(4u, nbb * 2u));
        for (size_t pass = 0; pass < max_ptr_passes; ++pass) {
            bool changed = false;
            for (uint32_t bi = 0; bi < nbb; ++bi) {
                for (const auto &inst : fn.blocks[bi].insts) {
                    // (b) Scan Store into LocalAlloca so subsequent pointer / aggregate Loads see stored bases.
                    if (inst.kind == InstKind::Store && inst.operands.size() >= 2) {
                        const uint32_t dst_vid = inst.operands[0];
                        const uint32_t val_vid = inst.operands[1];
                        const AirValueRef *vref = cur_mod_->lookup_value(&fn, val_vid);
                        const uint32_t vtid = vref ? vref->type_id : UINT32_MAX;
                        const bool is_ptr_store = (vtid < cur_mod_->types.size() &&
                                                   cur_mod_->types[vtid].kind == TypeKind::Pointer);
                        auto ait = an.agg_ptr_fields.find(val_vid);
                        const bool is_agg_ptr_store = (!is_ptr_store && ait != an.agg_ptr_fields.end() && !ait->second.empty());
                        if (!is_ptr_store && !is_agg_ptr_store) continue;

                        std::vector<PointerRef> dst_bases;
                        lookup_ptr_bases(dst_vid, dst_bases);
                        if (dst_bases.empty()) {
                            PointerRef dp;
                            if (lookup_ptr_tmpl(dst_vid, dp)) dst_bases.push_back(dp);
                        }
                        uint64_t dst_bo = 0u;
                        bool is_const_off = false;
                        uint32_t root_vid = 0u;
                        trace_chain(dst_vid, 0u, dst_bo, is_const_off, root_vid);
                        const bool exact_off = is_const_off && (known_alloca_roots.count(root_vid) != 0u);

                        for (const auto &dp : dst_bases) {
                            if (dp.kind != PtrKind::LocalAlloca) continue;
                            const uint64_t akey = pre_alloca_key(dp);
                            if (is_ptr_store) {
                                PrePtrSummary vsum;
                                if (!build_vid_summary(val_vid, vsum)) {
                                    return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "local pointer store exceeds 16 distinct storage bases");
                                }
                                bool m = false;
                                if (!merge_pre_summary(alloca_state.all_summaries[akey], vsum, m)) {
                                    return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "local alloca exceeds 16 distinct storage bases");
                                }
                                if (exact_off) {
                                    if (!merge_pre_summary(alloca_state.slot_summaries[akey][dst_bo], vsum, m)) {
                                        return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "local pointer slot exceeds 16 distinct storage bases");
                                    }
                                } else {
                                    if (alloca_state.has_dyn_store.insert(akey).second) m = true;
                                }
                                if (m) {
                                    note_alloca_mut(dp);
                                    changed = true;
                                }
                            } else {
                                for (const auto &[path, fsum] : ait->second) {
                                    bool m = false;
                                    if (!merge_pre_summary(alloca_state.all_summaries[akey], fsum, m)) {
                                        return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "local alloca exceeds 16 distinct storage bases");
                                    }
                                    uint64_t fbo = 0u;
                                    if (exact_off && compute_agg_path_byte_offset(vtid, path, fbo)) {
                                        if (!merge_pre_summary(alloca_state.slot_summaries[akey][dst_bo + fbo], fsum, m)) {
                                            return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "local pointer slot exceeds 16 distinct storage bases");
                                        }
                                    } else {
                                        if (alloca_state.has_dyn_store.insert(akey).second) m = true;
                                    }
                                    if (m) {
                                        note_alloca_mut(dp);
                                        changed = true;
                                    }
                                }
                            }
                        }
                        continue;
                    }

                    // Void-returning Call: trace llvm.memcpy/memmove pointer copies into LocalAlloca AND
                    // internal Call with LocalAlloca out-parameter.
                    if (inst.kind == InstKind::Call && inst.type_id < cur_mod_->types.size() &&
                        cur_mod_->types[inst.type_id].kind == TypeKind::Void) {
                        const AirFunction *decl_callee = cur_mod_->lookup_function(inst.callee_val_id);
                        if (decl_callee && (starts_with(decl_callee->name, "llvm.memcpy.") ||
                                            starts_with(decl_callee->name, "llvm.memmove.")) &&
                            inst.operands.size() >= 3) {
                            const AirConstant *len_c = cur_mod_->lookup_constant(&fn, inst.operands[2]);
                            if (len_c && len_c->kind == ValueKind::ConstInt && len_c->int_val <= 4096u) {
                                const uint64_t nbytes = len_c->int_val;
                                std::vector<PointerRef> dst_bases, src_bases;
                                lookup_ptr_bases(inst.operands[0], dst_bases);
                                lookup_ptr_bases(inst.operands[1], src_bases);
                                uint64_t dst_bo = 0u, src_bo = 0u;
                                bool dst_const = false, src_const = false;
                                uint32_t dst_root = 0u, src_root = 0u;
                                trace_chain(inst.operands[0], 0u, dst_bo, dst_const, dst_root);
                                trace_chain(inst.operands[1], 0u, src_bo, src_const, src_root);
                                const bool dst_exact = dst_const && (known_alloca_roots.count(dst_root) != 0u);
                                for (const auto &dp : dst_bases) {
                                    if (dp.kind != PtrKind::LocalAlloca) continue;
                                    const uint64_t dkey = pre_alloca_key(dp);
                                    for (const auto &sp : src_bases) {
                                        if (sp.kind == PtrKind::Texture || sp.kind == PtrKind::Sampler || sp.is_resource_array_ptr) {
                                            const uint32_t cnt = std::min<uint32_t>(std::max(1u, sp.array_length), 64u);
                                            for (uint64_t off = 0; off + 8u <= nbytes; off += 8u) {
                                                PrePtrSummary esum;
                                                if (sp.is_resource_array_ptr) {
                                                    if (src_const) {
                                                        const uint32_t ei = static_cast<uint32_t>((src_bo + off) / 8u);
                                                        if (ei < cnt) {
                                                            PointerRef ep = make_resource_array_elem(sp, ei, 0u, false);
                                                            esum.tmpl = ep;
                                                            esum.has_tmpl = true;
                                                            collect_ptr_active_bases(ep, esum.bases);
                                                        }
                                                    } else {
                                                        for (uint32_t ei = 0; ei < cnt; ++ei) {
                                                            PointerRef ep = make_resource_array_elem(sp, ei, 0u, false);
                                                            if (!esum.has_tmpl) { esum.tmpl = ep; esum.has_tmpl = true; }
                                                            collect_ptr_active_bases(ep, esum.bases);
                                                        }
                                                    }
                                                } else {
                                                    PointerRef ep = sp;
                                                    ep.byte_offset = nullptr;
                                                    esum.tmpl = ep;
                                                    esum.has_tmpl = true;
                                                    collect_ptr_active_bases(ep, esum.bases);
                                                }
                                                bool m = false;
                                                if (!merge_pre_summary(alloca_state.all_summaries[dkey], esum, m)) return false;
                                                if (dst_exact) {
                                                    if (!merge_pre_summary(alloca_state.slot_summaries[dkey][dst_bo + off], esum, m)) return false;
                                                } else if (alloca_state.has_dyn_store.insert(dkey).second) {
                                                    m = true;
                                                }
                                                if (m) { note_alloca_mut(dp); changed = true; }
                                            }
                                        } else if (sp.kind == PtrKind::LocalAlloca) {
                                            const uint64_t skey = pre_alloca_key(sp);
                                            const bool src_exact = src_const && (known_alloca_roots.count(src_root) != 0u) &&
                                                                   !alloca_state.has_dyn_store.count(skey);
                                            if (src_exact) {
                                                if (auto sit = alloca_state.slot_summaries.find(skey); sit != alloca_state.slot_summaries.end()) {
                                                    for (const auto &[soff, ssum] : sit->second) {
                                                        if (soff < src_bo || soff >= src_bo + nbytes) continue;
                                                        bool m = false;
                                                        if (!merge_pre_summary(alloca_state.all_summaries[dkey], ssum, m)) return false;
                                                        if (dst_exact) {
                                                            if (!merge_pre_summary(alloca_state.slot_summaries[dkey][dst_bo + (soff - src_bo)], ssum, m)) return false;
                                                        } else if (alloca_state.has_dyn_store.insert(dkey).second) {
                                                            m = true;
                                                        }
                                                        if (m) { note_alloca_mut(dp); changed = true; }
                                                    }
                                                }
                                            } else if (auto ait = alloca_state.all_summaries.find(skey); ait != alloca_state.all_summaries.end()) {
                                                bool m = false;
                                                if (!merge_pre_summary(alloca_state.all_summaries[dkey], ait->second, m)) return false;
                                                if (alloca_state.has_dyn_store.insert(dkey).second) m = true;
                                                if (m) { note_alloca_mut(dp); changed = true; }
                                            }
                                        } else if (!opts_.tier2_argbuf && sp.kind == PtrKind::ArgumentBuffer && sp.argbuf_fields) {
                                            for (const auto &f : *sp.argbuf_fields) {
                                                if (f.kind == AirArgKind::Unknown) continue;
                                                const uint32_t span = std::max(std::max(1u, f.array_length) * 8u, f.byte_size);
                                                for (uint32_t foff = f.byte_offset; foff + 8u <= f.byte_offset + span; foff += 8u) {
                                                    if (src_const && (foff < src_bo || foff >= src_bo + nbytes)) continue;
                                                    PointerRef resolved;
                                                    if (!resolve_argbuf_ptr_field(sp, foff, 0u, resolved, false)) continue;
                                                    PrePtrSummary esum;
                                                    esum.tmpl = resolved;
                                                    esum.has_tmpl = true;
                                                    collect_ptr_active_bases(resolved, esum.bases);
                                                    bool m = false;
                                                    if (!merge_pre_summary(alloca_state.all_summaries[dkey], esum, m)) return false;
                                                    if (dst_exact && src_const) {
                                                        if (!merge_pre_summary(alloca_state.slot_summaries[dkey][dst_bo + (foff - src_bo)], esum, m)) return false;
                                                    } else if (alloca_state.has_dyn_store.insert(dkey).second) {
                                                        m = true;
                                                    }
                                                    if (m) { note_alloca_mut(dp); changed = true; }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            continue;
                        }
                        if (const AirFunction *callee = resolve_internal_callee(inst)) {
                            if (depth >= 8u || visiting.count(callee)) { ++alloca_state.cycles_seen; continue; }
                            bool has_alloca_arg = false;
                            for (uint32_t op_vid : inst.operands) {
                                std::vector<PointerRef> ob;
                                lookup_ptr_bases(op_vid, ob);
                                for (const auto &p : ob) {
                                    if (p.kind == PtrKind::LocalAlloca) { has_alloca_arg = true; break; }
                                }
                                if (has_alloca_arg) break;
                            }
                            if (has_alloca_arg) {
                                const uint64_t prev_mut = alloca_state.mutations;
                                PrePtrAnalysis sub_an;
                                if (!run_callee_prepass(callee, inst, sub_an)) return false;
                                if (alloca_state.mutations > prev_mut) changed = true;
                            }
                        }
                        continue;
                    }

                    if (inst.value_id == 0 || inst.type_id >= cur_mod_->types.size()) continue;
                    const TypeKind inst_tk = cur_mod_->types[inst.type_id].kind;

                    // (c) Aggregate (Struct/Array) pointer-field tracking through InsertValue / ExtractValue / Phi / Select / Load / Call.
                    if (inst_tk == TypeKind::Struct || inst_tk == TypeKind::Array) {
                        auto &dst_map = an.agg_ptr_fields[inst.value_id];
                        auto merge_agg_map = [&](const std::map<std::vector<uint32_t>, PrePtrSummary> &src_map,
                                                 bool filter_synth = false) -> bool {
                            for (const auto &[path, sum] : src_map) {
                                bool m = false;
                                if (!merge_pre_summary(dst_map[path], sum, m, filter_synth)) {
                                    return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "aggregate pointer field exceeds 16 distinct storage bases");
                                }
                                if (m) changed = true;
                            }
                            return true;
                        };
                        if (inst.kind == InstKind::InsertValue && inst.operands.size() >= 2) {
                            std::map<std::vector<uint32_t>, PrePtrSummary> next_map;
                            if (auto bit = an.agg_ptr_fields.find(inst.operands[0]); bit != an.agg_ptr_fields.end()) {
                                for (const auto &[p, s] : bit->second) {
                                    const bool overwritten = (p.size() >= inst.indices.size() &&
                                                              std::equal(inst.indices.begin(), inst.indices.end(), p.begin()));
                                    if (!overwritten) next_map[p] = s;
                                }
                            }
                            const uint32_t ins_vid = inst.operands[1];
                            const AirValueRef *iref = cur_mod_->lookup_value(&fn, ins_vid);
                            const uint32_t itid = iref ? iref->type_id : UINT32_MAX;
                            if (itid < cur_mod_->types.size() && cur_mod_->types[itid].kind == TypeKind::Pointer) {
                                PrePtrSummary isum;
                                if (!build_vid_summary(ins_vid, isum)) {
                                    return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "InsertValue pointer exceeds 16 distinct storage bases");
                                }
                                if (isum.has_tmpl || !isum.bases.empty() || isum.maybe_null) {
                                    next_map[inst.indices] = std::move(isum);
                                }
                            } else if (auto iit = an.agg_ptr_fields.find(ins_vid); iit != an.agg_ptr_fields.end()) {
                                for (const auto &[sub_p, sub_s] : iit->second) {
                                    std::vector<uint32_t> full_p = inst.indices;
                                    full_p.insert(full_p.end(), sub_p.begin(), sub_p.end());
                                    next_map[std::move(full_p)] = sub_s;
                                }
                            }
                            if (!merge_agg_map(next_map)) return false;
                        } else if (inst.kind == InstKind::ExtractValue && !inst.operands.empty()) {
                            if (auto sit = an.agg_ptr_fields.find(inst.operands[0]); sit != an.agg_ptr_fields.end()) {
                                for (const auto &[p, s] : sit->second) {
                                    if (p.size() > inst.indices.size() &&
                                        std::equal(inst.indices.begin(), inst.indices.end(), p.begin())) {
                                        std::vector<uint32_t> suf(p.begin() + inst.indices.size(), p.end());
                                        bool m = false;
                                        if (!merge_pre_summary(dst_map[suf], s, m)) {
                                            return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "ExtractValue aggregate exceeds 16 distinct storage bases");
                                        }
                                        if (m) changed = true;
                                    }
                                }
                            }
                        } else if (inst.kind == InstKind::Select && inst.operands.size() >= 3) {
                            if (auto tit = an.agg_ptr_fields.find(inst.operands[1]); tit != an.agg_ptr_fields.end()) {
                                if (!merge_agg_map(tit->second)) return false;
                            }
                            if (auto fit = an.agg_ptr_fields.find(inst.operands[2]); fit != an.agg_ptr_fields.end()) {
                                if (!merge_agg_map(fit->second)) return false;
                            }
                        } else if (inst.kind == InstKind::Phi) {
                            for (const auto &inc : inst.phi) {
                                if (auto iit = an.agg_ptr_fields.find(inc.val_id); iit != an.agg_ptr_fields.end()) {
                                    if (!merge_agg_map(iit->second)) return false;
                                }
                            }
                        } else if (inst.kind == InstKind::Load && !inst.operands.empty()) {
                            std::vector<std::pair<std::vector<uint32_t>, uint64_t>> ptr_paths;
                            std::vector<uint32_t> cur_path;
                            collect_agg_ptr_paths(inst.type_id, cur_path, 0u, ptr_paths);
                            if (!ptr_paths.empty()) {
                                std::vector<PointerRef> src_bases;
                                lookup_ptr_bases(inst.operands[0], src_bases);
                                if (src_bases.empty()) {
                                    PointerRef bp;
                                    if (lookup_ptr_tmpl(inst.operands[0], bp)) src_bases.push_back(bp);
                                }
                                uint64_t load_bo = 0u;
                                bool is_const_off = false;
                                uint32_t root_vid = 0u;
                                trace_chain(inst.operands[0], 0u, load_bo, is_const_off, root_vid);
                                const bool exact_off = is_const_off && (known_alloca_roots.count(root_vid) != 0u);
                                for (const auto &base_p : src_bases) {
                                    if (base_p.kind != PtrKind::LocalAlloca) continue;
                                    const uint64_t akey = pre_alloca_key(base_p);
                                    const bool use_slot = exact_off && !alloca_state.has_dyn_store.count(akey);
                                    for (const auto &[path, fbo] : ptr_paths) {
                                        const PrePtrSummary *src_s = nullptr;
                                        if (use_slot) {
                                            if (auto sit = alloca_state.slot_summaries.find(akey); sit != alloca_state.slot_summaries.end()) {
                                                if (auto oit = sit->second.find(load_bo + fbo); oit != sit->second.end()) {
                                                    src_s = &oit->second;
                                                }
                                            }
                                        } else {
                                            if (auto ait = alloca_state.all_summaries.find(akey); ait != alloca_state.all_summaries.end()) {
                                                src_s = &ait->second;
                                            }
                                        }
                                        if (src_s) {
                                            bool m = false;
                                            if (!merge_pre_summary(dst_map[path], *src_s, m)) {
                                                return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "aggregate LocalAlloca load exceeds 16 distinct storage bases");
                                            }
                                            if (m) changed = true;
                                        }
                                    }
                                }
                            }
                        } else if (inst.kind == InstKind::Call) {
                            if (const AirFunction *callee = resolve_internal_callee(inst)) {
                                if (depth >= 8u || visiting.count(callee)) { ++alloca_state.cycles_seen; continue; }
                                const uint64_t prev_mut = alloca_state.mutations;
                                PrePtrAnalysis sub_an;
                                if (!run_callee_prepass(callee, inst, sub_an)) return false;
                                if (alloca_state.mutations > prev_mut) changed = true;
                                for (const auto &cbb : callee->blocks) {
                                    for (const auto &ci : cbb.insts) {
                                        if (ci.kind != InstKind::Ret || ci.operands.empty()) continue;
                                        if (auto rit = sub_an.agg_ptr_fields.find(ci.operands[0]); rit != sub_an.agg_ptr_fields.end()) {
                                            if (!merge_agg_map(rit->second, true)) return false;
                                        }
                                    }
                                }
                            }
                        }
                        continue;
                    }

                    if (inst_tk != TypeKind::Pointer || is_simdgroup_event_ptr_type(inst.type_id)) continue;

                    const PointerRef *cur = an.ptr_templates.count(inst.value_id) ? &an.ptr_templates[inst.value_id] : nullptr;
                    PointerRef cand;
                    bool have_cand = false;
                    std::vector<PointerRef> cand_bases;
                    if (auto bit = an.ptr_multi_bases.find(inst.value_id); bit != an.ptr_multi_bases.end()) {
                        cand_bases = bit->second;
                    }
                    const size_t prev_base_count = cand_bases.size();
                    bool maybe_null = false;

                    auto merge_summary_into_cand = [&](const PrePtrSummary &sum, bool filter_synth = false) -> bool {
                        if (sum.maybe_null) maybe_null = true;
                        if (sum.has_tmpl && !(filter_synth && is_synth_local_alloca(sum.tmpl)) &&
                            is_better_ptr_tmpl(sum.tmpl, have_cand ? &cand : nullptr)) {
                            cand = sum.tmpl;
                            have_cand = true;
                        }
                        for (const auto &b : sum.bases) {
                            if (filter_synth && is_synth_local_alloca(b)) continue;
                            if (!collect_ptr_active_bases(b, cand_bases)) return false;
                        }
                        return true;
                    };

                    if (inst.kind == InstKind::Gep && !inst.operands.empty()) {
                        have_cand = lookup_ptr_tmpl(inst.operands[0], cand);
                        if (!lookup_ptr_bases(inst.operands[0], cand_bases)) {
                            return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "pointer GEP exceeds 16 distinct storage bases");
                        }
                        if (is_vid_maybe_null(inst.operands[0])) maybe_null = true;
                    } else if (inst.kind == InstKind::Cast && !inst.operands.empty() &&
                               (inst.opcode == 11 || inst.opcode == 12 || inst.opcode == 0xFFFFu)) {
                        have_cand = lookup_ptr_tmpl(inst.operands[0], cand);
                        if (!lookup_ptr_bases(inst.operands[0], cand_bases)) {
                            return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "pointer cast exceeds 16 distinct storage bases");
                        }
                        if (is_vid_maybe_null(inst.operands[0])) maybe_null = true;
                    } else if (inst.kind == InstKind::Select && inst.operands.size() >= 3) {
                        PointerRef tp, fp;
                        bool ht = lookup_ptr_tmpl(inst.operands[1], tp);
                        bool hf = lookup_ptr_tmpl(inst.operands[2], fp);
                        if (!lookup_ptr_bases(inst.operands[1], cand_bases) ||
                            !lookup_ptr_bases(inst.operands[2], cand_bases)) {
                            return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "pointer Select exceeds 16 distinct storage bases");
                        }
                        if (is_vid_maybe_null(inst.operands[1]) || is_vid_maybe_null(inst.operands[2])) maybe_null = true;
                        if (ht && hf && tp.kind != PtrKind::Invalid && fp.kind != PtrKind::Invalid &&
                            !tp.is_null_tex && !fp.is_null_tex && !ptr_same_storage_base(tp, fp)) {
                            cand.kind = PtrKind::Selected;
                            cand.sel_true = std::make_shared<PointerRef>(tp);
                            cand.sel_false = std::make_shared<PointerRef>(fp);
                            cand.sel_true->byte_offset = nullptr;
                            cand.sel_false->byte_offset = nullptr;
                            have_cand = true;
                        } else if (ht && (!hf || (!tp.is_null_tex && tp.kind != PtrKind::Invalid))) {
                            cand = tp;
                            have_cand = true;
                        } else if (hf) {
                            cand = fp;
                            have_cand = true;
                        }
                    } else if (inst.kind == InstKind::Phi) {
                        for (const auto &inc : inst.phi) {
                            PointerRef ip;
                            if (lookup_ptr_tmpl(inc.val_id, ip) && is_better_ptr_tmpl(ip, have_cand ? &cand : nullptr)) {
                                cand = ip;
                                have_cand = true;
                            }
                            if (!lookup_ptr_bases(inc.val_id, cand_bases)) {
                                return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "pointer PHI exceeds 16 distinct storage bases");
                            }
                            if (is_vid_maybe_null(inc.val_id)) maybe_null = true;
                        }
                    } else if (inst.kind == InstKind::ExtractValue && !inst.operands.empty()) {
                        if (auto sit = an.agg_ptr_fields.find(inst.operands[0]); sit != an.agg_ptr_fields.end()) {
                            if (auto fit = sit->second.find(inst.indices); fit != sit->second.end()) {
                                if (!merge_summary_into_cand(fit->second)) {
                                    return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "ExtractValue pointer exceeds 16 distinct storage bases");
                                }
                            }
                        }
                    } else if (inst.kind == InstKind::Load && !inst.operands.empty()) {
                        std::vector<PointerRef> src_bases;
                        lookup_ptr_bases(inst.operands[0], src_bases);
                        if (src_bases.empty()) {
                            PointerRef bp;
                            if (lookup_ptr_tmpl(inst.operands[0], bp)) src_bases.push_back(bp);
                        }
                        uint64_t load_bo = 0u;
                        bool is_const_off = false;
                        uint32_t root_vid = 0u;
                        trace_chain(inst.operands[0], 0u, load_bo, is_const_off, root_vid);
                        const bool exact_alloca_off = is_const_off && (known_alloca_roots.count(root_vid) != 0u);
                        for (const auto &base_p : src_bases) {
                            if (base_p.kind == PtrKind::BufferArray) {
                                const uint32_t ptid = (inst.type_id < cur_mod_->types.size() &&
                                                       cur_mod_->types[inst.type_id].kind == TypeKind::Pointer)
                                                          ? cur_mod_->types[inst.type_id].elem_type
                                                          : 0u;
                                auto add_buf_elem = [&](uint32_t elem_idx) -> bool {
                                    const uint32_t slot = base_p.metal_index + elem_idx;
                                    if (elem_idx >= base_p.array_length || slot >= 31u) {
                                        maybe_null = true;
                                        return true;
                                    }
                                    PointerRef dp{};
                                    dp.kind = PtrKind::DeviceBuffer;
                                    dp.metal_index = slot;
                                    dp.desc_slot = slot;
                                    dp.access = base_p.access ? base_p.access
                                                              : static_cast<uint32_t>(NM_AIR_ACCESS_READ | NM_AIR_ACCESS_WRITE);
                                    dp.pointee_tid = ptid;
                                    if (is_better_ptr_tmpl(dp, have_cand ? &cand : nullptr)) {
                                        cand = dp;
                                        have_cand = true;
                                    }
                                    return collect_ptr_active_bases(dp, cand_bases);
                                };
                                if (is_const_off) {
                                    if (!add_buf_elem(static_cast<uint32_t>(load_bo / 8u))) {
                                        return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE,
                                                    "buffer array pointer load exceeds max distinct storage bases");
                                    }
                                } else {
                                    for (uint32_t k = 0; k < base_p.array_length; ++k) {
                                        if (!add_buf_elem(k)) {
                                            return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE,
                                                        "buffer array pointer load exceeds max distinct storage bases");
                                        }
                                    }
                                }
                                continue;
                            }
                            if (base_p.is_resource_array_ptr &&
                                (base_p.kind == PtrKind::Texture || base_p.kind == PtrKind::Sampler ||
                                 base_p.kind == PtrKind::DeviceBuffer || base_p.kind == PtrKind::ConstantBuffer)) {
                                const uint32_t cnt = std::min<uint32_t>(std::max(1u, base_p.array_length), 64u);
                                const bool exact_arr_off = is_const_off && (an.ptr_templates.count(root_vid) != 0u &&
                                    an.ptr_templates[root_vid].is_resource_array_ptr);
                                if (exact_arr_off) {
                                    const uint32_t ei = static_cast<uint32_t>(load_bo / 8u);
                                    if (ei < cnt) {
                                        PointerRef ep = make_resource_array_elem(base_p, ei, cur_mod_->types[inst.type_id].elem_type, false);
                                        if (is_better_ptr_tmpl(ep, have_cand ? &cand : nullptr)) {
                                            cand = ep;
                                            have_cand = true;
                                        }
                                        if (!collect_ptr_active_bases(ep, cand_bases)) {
                                            return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE,
                                                        "resource array pointer load exceeds max distinct storage bases");
                                        }
                                    }
                                } else {
                                    for (uint32_t ei = 0; ei < cnt; ++ei) {
                                        PointerRef ep = make_resource_array_elem(base_p, ei, cur_mod_->types[inst.type_id].elem_type, false);
                                        if (is_better_ptr_tmpl(ep, have_cand ? &cand : nullptr)) {
                                            cand = ep;
                                            have_cand = true;
                                        }
                                        if (!collect_ptr_active_bases(ep, cand_bases)) {
                                            return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE,
                                                        "resource array pointer load exceeds max distinct storage bases");
                                        }
                                    }
                                }
                                continue;
                            }
                            if (!opts_.tier2_argbuf && base_p.kind == PtrKind::ArgumentBuffer) {
                                uint64_t ab_bo = load_bo;
                                bool ab_const = is_const_off;
                                uint32_t ab_root = root_vid;
                                if (!ab_const && base_p.pointee_tid != 0u) {
                                    trace_chain(inst.operands[0], base_p.pointee_tid, ab_bo, ab_const, ab_root);
                                }
                                const bool ab_exact = ab_const && (known_argbuf_roots.count(ab_root) != 0u);
                                bool matched_any_ab = false;
                                auto accept_ab_resolved = [&](const PointerRef &resolved) -> bool {
                                    if (!ptr_base_matches_result_ptr_type(resolved, inst.type_id)) return true;
                                    matched_any_ab = true;
                                    if (is_better_ptr_tmpl(resolved, have_cand ? &cand : nullptr)) {
                                        cand = resolved;
                                        have_cand = true;
                                    }
                                    if (!collect_ptr_active_bases(resolved, cand_bases)) {
                                        return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE,
                                                    "argument buffer pointer load exceeds max distinct storage bases");
                                    }
                                    return true;
                                };
                                if (ab_exact) {
                                    PointerRef resolved;
                                    if (resolve_argbuf_ptr_field(base_p, static_cast<uint32_t>(ab_bo),
                                                                 inst.type_id, resolved, false)) {
                                        if (!accept_ab_resolved(resolved)) return false;
                                    }
                                } else if (base_p.argbuf_fields) {
                                    for (const auto &f : *base_p.argbuf_fields) {
                                        if (f.kind == AirArgKind::Unknown) continue;
                                        const uint32_t span = std::max(std::max(1u, f.array_length) * 8u, f.byte_size);
                                        for (uint32_t foff = f.byte_offset; foff + 8u <= f.byte_offset + span; foff += 8u) {
                                            PointerRef resolved;
                                            if (resolve_argbuf_ptr_field(base_p, foff, inst.type_id, resolved, false)) {
                                                if (!accept_ab_resolved(resolved)) return false;
                                            }
                                        }
                                    }
                                }
                                if (matched_any_ab) continue;
                            } else if (base_p.kind == PtrKind::LocalAlloca) {
                                const uint64_t akey = pre_alloca_key(base_p);
                                const PrePtrSummary *src_s = nullptr;
                                if (exact_alloca_off && !alloca_state.has_dyn_store.count(akey)) {
                                    if (auto sit = alloca_state.slot_summaries.find(akey); sit != alloca_state.slot_summaries.end()) {
                                        if (auto oit = sit->second.find(load_bo); oit != sit->second.end()) {
                                            src_s = &oit->second;
                                        }
                                    }
                                } else {
                                    if (auto ait = alloca_state.all_summaries.find(akey); ait != alloca_state.all_summaries.end()) {
                                        src_s = &ait->second;
                                    }
                                }
                                if (src_s) {
                                    PrePtrSummary filtered;
                                    filtered.maybe_null = src_s->maybe_null;
                                    if (src_s->has_tmpl && ptr_base_matches_result_ptr_type(src_s->tmpl, inst.type_id)) {
                                        filtered.tmpl = src_s->tmpl;
                                        filtered.has_tmpl = true;
                                    }
                                    for (const auto &b : src_s->bases) {
                                        if (ptr_base_matches_result_ptr_type(b, inst.type_id)) {
                                            if (!filtered.has_tmpl && b.kind != PtrKind::Invalid) {
                                                filtered.tmpl = b;
                                                filtered.has_tmpl = true;
                                            }
                                            collect_ptr_active_bases(b, filtered.bases);
                                        }
                                    }
                                    const PrePtrSummary &use_s = (!filtered.bases.empty() || filtered.has_tmpl) ? filtered : *src_s;
                                    if (!merge_summary_into_cand(use_s)) {
                                        return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE,
                                                    "LocalAlloca pointer load exceeds max distinct storage bases");
                                    }
                                }
                                continue;
                            }
                            if (depth == 0u && src_bases.size() == 1u &&
                                (base_p.kind == PtrKind::ArgumentBuffer || base_p.kind == PtrKind::ConstantBuffer) &&
                                !base_p.is_promoted_tp_argbuf &&
                                base_p.metal_index < 31u && can_promote_argbuf_tp_in_stage()) {
                                auto ait = promotable_argbuf_tp_loads_.find(inst.value_id);
                                if (ait != promotable_argbuf_tp_loads_.end()) {
                                    uint64_t ab_bo = load_bo;
                                    bool ab_const = is_const_off;
                                    uint32_t ab_root = root_vid;
                                    if (!ab_const && base_p.pointee_tid != 0u) {
                                        trace_chain(inst.operands[0], base_p.pointee_tid, ab_bo, ab_const, ab_root);
                                    }
                                    if (ab_const && ab_bo <= 0xFFFFu &&
                                        an.ptr_templates.count(ab_root) != 0u &&
                                        !an.ptr_templates[ab_root].is_promoted_tp_argbuf &&
                                        (an.ptr_templates[ab_root].kind == PtrKind::ArgumentBuffer ||
                                         an.ptr_templates[ab_root].kind == PtrKind::ConstantBuffer)) {
                                        const uint8_t ssbo_mode = ait->second.ssbo_mode;
                                        const bool is_ssbo = (ssbo_mode != 0u);
                                        const uint32_t tp_slot = get_or_alloc_argbuf_tp_slot(
                                            base_p.metal_index, static_cast<uint32_t>(ab_bo),
                                            cur_mod_->types[inst.type_id].addr_space,
                                            ait->second.dyn_buf_idx, ait->second.dyn_byte_off,
                                            ait->second.max_bytes, ssbo_mode);
                                        const bool is_valid_tp = (tp_slot != UINT32_MAX);
                                        const bool is_direct_ubo = (is_valid_tp && (tp_slot & 0x80000000u) != 0u);
                                        if (is_direct_ubo || (is_valid_tp && tp_slot < 232u)) {
                                            const bool has_dyn = (ait->second.dyn_buf_idx < 31u);
                                            promoted_load_slot_[inst.value_id] = tp_slot;
                                            promoted_load_has_dyn_[inst.value_id] = has_dyn;
                                            promoted_load_ssbo_mode_[inst.value_id] = ssbo_mode;
                                            PointerRef dp{};
                                            if (!is_direct_ubo && (ssbo_mode == 4u || ssbo_mode == 5u)) {
                                                dp.kind = (ssbo_mode == 4u) ? PtrKind::Texture : PtrKind::Sampler;
                                                dp.metal_index = base_p.metal_index;
                                                dp.desc_slot = tp_slot;
                                                dp.access = NM_AIR_ACCESS_READ;
                                                dp.is_promoted_tp_argbuf = true;
                                                dp.pointee_tid = cur_mod_->types[inst.type_id].elem_type;
                                                if (ssbo_mode == 4u &&
                                                    dp.pointee_tid < cur_mod_->types.size() &&
                                                    cur_mod_->types[dp.pointee_tid].kind == TypeKind::Opaque) {
                                                    parse_tex_type_from_opaque_name(
                                                        cur_mod_->types[dp.pointee_tid].name,
                                                        dp.tex_dim, dp.tex_array, dp.tex_depth);
                                                }
                                            } else {
                                                dp.kind = (!is_direct_ubo && is_ssbo) ? PtrKind::DeviceBuffer : PtrKind::ConstantBuffer;
                                                dp.metal_index = base_p.metal_index;
                                                dp.desc_slot = is_direct_ubo ? (tp_slot & 0xFFu) : tp_slot;
                                                dp.is_direct_st6_ubo = is_direct_ubo;
                                                dp.address_space = (!is_direct_ubo && is_ssbo) ? 1u : 2u;
                                                dp.access = NM_AIR_ACCESS_READ;
                                                dp.is_constant_space = is_direct_ubo || !is_ssbo;
                                                dp.is_promoted_tp_argbuf = true;
                                                dp.is_promoted_tp_u8_buf = (!is_direct_ubo && ssbo_mode == 2u);
                                                dp.is_promoted_lsu_ssbo = (!is_direct_ubo && ssbo_mode == 3u);
                                                dp.has_folded_dyn_off = has_dyn;
                                            }
                                            if (is_better_ptr_tmpl(dp, have_cand ? &cand : nullptr)) {
                                                cand = dp;
                                                have_cand = true;
                                            }
                                            collect_ptr_active_bases(dp, cand_bases);
                                            continue;
                                        }
                                    } else if (log_argbuf_ubo_verbose()) {
                                        std::fprintf(stderr, "[NM-AIR-UBO-PRE-MISS] fn=%s v=%u ab_const=%d ab_bo=%llu ab_root=%u has_tmpl=%d kind=%u\n",
                                                     entry_.func_name.c_str(), inst.value_id, ab_const ? 1 : 0,
                                                     static_cast<unsigned long long>(ab_bo), ab_root,
                                                     an.ptr_templates.count(ab_root) ? 1 : 0,
                                                     an.ptr_templates.count(ab_root) ? static_cast<unsigned>(an.ptr_templates[ab_root].kind) : 99u);
                                    }
                                }
                            } else if (log_argbuf_ubo_verbose() && promotable_argbuf_tp_loads_.count(inst.value_id)) {
                                std::fprintf(stderr, "[NM-AIR-UBO-PRE-SKIP] fn=%s v=%u depth=%u nbase=%zu bkind=%u mi=%u\n",
                                             entry_.func_name.c_str(), inst.value_id, depth, src_bases.size(),
                                             static_cast<unsigned>(base_p.kind), base_p.metal_index);
                            }
                            if (base_p.kind == PtrKind::ArgumentBuffer ||
                                base_p.kind == PtrKind::GlobalAddr ||
                                base_p.kind == PtrKind::DeviceBuffer ||
                                base_p.kind == PtrKind::ConstantBuffer ||
                                base_p.kind == PtrKind::ThreadgroupBuffer) {
                                PointerRef ga{};
                                ga.kind = PtrKind::GlobalAddr;
                                if (is_better_ptr_tmpl(ga, have_cand ? &cand : nullptr)) {
                                    cand = ga;
                                    have_cand = true;
                                }
                                collect_ptr_active_bases(ga, cand_bases);
                            }
                        }
                    } else if (inst.kind == InstKind::Call) {
                        const AirFunction *callee = cur_mod_->lookup_function(inst.callee_val_id);
                        if (callee && starts_with(callee->name, "air.get_null_texture_")) {
                            cand.kind = PtrKind::Texture;
                            cand.is_null_tex = true;
                            have_cand = true;
                            maybe_null = true;
                        } else if (callee && callee->name == "air.get_function_pointer_visible_function_table" &&
                                   !inst.operands.empty()) {
                            PointerRef vft_p;
                            if (lookup_ptr_tmpl(inst.operands[0], vft_p) && vft_p.kind == PtrKind::VisibleFuncTable) {
                                cand.kind = PtrKind::VisibleFuncPtr;
                                cand.vft_location = vft_p.vft_location;
                                have_cand = true;
                                collect_ptr_active_bases(cand, cand_bases);
                            }
                        } else if (const AirFunction *icallee = resolve_internal_callee(inst)) {
                            if (depth >= 8u || visiting.count(icallee)) { ++alloca_state.cycles_seen; } else {
                            const uint64_t prev_mut = alloca_state.mutations;
                            PrePtrAnalysis sub_an;
                            if (!run_callee_prepass(icallee, inst, sub_an)) return false;
                            if (alloca_state.mutations > prev_mut) changed = true;
                            for (const auto &cbb : icallee->blocks) {
                                for (const auto &ci : cbb.insts) {
                                    if (ci.kind != InstKind::Ret || ci.operands.empty()) continue;
                                    const uint32_t rvid = ci.operands[0];
                                    PrePtrSummary rsum;
                                    if (auto tit = sub_an.ptr_templates.find(rvid); tit != sub_an.ptr_templates.end()) {
                                        rsum.tmpl = tit->second;
                                        rsum.has_tmpl = (tit->second.kind != PtrKind::Invalid);
                                    }
                                    if (auto bit = sub_an.ptr_multi_bases.find(rvid); bit != sub_an.ptr_multi_bases.end()) {
                                        for (const auto &b : bit->second) {
                                            if (!is_synth_local_alloca(b) && !collect_ptr_active_bases(b, rsum.bases)) {
                                                return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE,
                                                            "internal call pointer return exceeds 16 distinct storage bases");
                                            }
                                        }
                                    } else if (rsum.has_tmpl && !is_synth_local_alloca(rsum.tmpl)) {
                                        if (!collect_ptr_active_bases(rsum.tmpl, rsum.bases)) {
                                            return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE,
                                                        "internal call pointer return exceeds 16 distinct storage bases");
                                        }
                                    }
                                    if (sub_an.ptr_maybe_null.count(rvid)) {
                                        rsum.maybe_null = true;
                                    } else if (const AirConstant *rc = cur_mod_->lookup_constant(icallee, rvid)) {
                                        if (rc->kind == ValueKind::ConstNull || rc->kind == ValueKind::ConstUndef ||
                                            rc->kind == ValueKind::ConstPoison ||
                                            (rc->kind == ValueKind::ConstExprCast && rc->opcode == 10u &&
                                             rc->type_id < cur_mod_->types.size() &&
                                             cur_mod_->types[rc->type_id].kind == TypeKind::Pointer)) {
                                            rsum.maybe_null = true;
                                        }
                                    }
                                    if (!merge_summary_into_cand(rsum, true)) {
                                        return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE,
                                                    "internal call pointer return exceeds 16 distinct storage bases");
                                    }
                                }
                            }
                            }
                        }
                    }
                    if (maybe_null && an.ptr_maybe_null.insert(inst.value_id).second) {
                        changed = true;
                    }
                    if (have_cand && is_better_ptr_tmpl(cand, cur)) {
                        cand.pointee_tid = cur_mod_->types[inst.type_id].elem_type;
                        cand.byte_offset = nullptr;
                        cand.null_tex_cond = nullptr;
                        cand.sel_cond = nullptr;
                        an.ptr_templates[inst.value_id] = cand;
                        changed = true;
                    }
                    if (cand_bases.size() > prev_base_count) {
                        for (auto &b : cand_bases) b.pointee_tid = cur_mod_->types[inst.type_id].elem_type;
                        an.ptr_multi_bases[inst.value_id] = std::move(cand_bases);
                        changed = true;
                    }
                }
            }
            if (!changed) break;
        }
        return true;
    }

    bool lower_function(const AirFunction &fn,
                        std::unordered_map<uint32_t, AirVal> &vals,
                        bool is_entry,
                        AirVal &out_ret) {
        // Inlined callees re-enter lower_function; restore the caller's CFG diagnostics on return.
        struct CfgMetaGuard {
            bool &is_dag_ref;
            uint32_t &live_ref;
            uint32_t &total_ref;
            bool saved_is_dag;
            uint32_t saved_live;
            uint32_t saved_total;
            CfgMetaGuard(bool &d, uint32_t &l, uint32_t &t)
                : is_dag_ref(d), live_ref(l), total_ref(t), saved_is_dag(d), saved_live(l), saved_total(t) {}
            ~CfgMetaGuard() {
                is_dag_ref = saved_is_dag;
                live_ref = saved_live;
                total_ref = saved_total;
            }
        } cfg_meta_guard(cur_fn_is_dag_, cur_fn_live_bbs_, cur_fn_total_bbs_);
        cur_fn_ = &fn;
        cur_fn_is_dag_ = true;
        cur_fn_total_bbs_ = static_cast<uint32_t>(fn.blocks.size());
        cur_fn_live_bbs_ = cur_fn_total_bbs_;
        struct ArgbufTpGuard {
            bool &has_pre_ref;
            uint32_t &cfg_ro_ref;
            std::unordered_map<uint32_t, PromotedArgbufDynInfo> &prom_ref;
            std::unordered_map<uint32_t, uint32_t> &slot_ref;
            std::unordered_map<uint32_t, bool> &dyn_ref;
            std::unordered_map<uint32_t, uint8_t> &ssbo_ref;
            std::unordered_map<uint32_t, uint32_t> &gep_ref;
            bool saved_has_pre;
            uint32_t saved_cfg_ro;
            std::unordered_map<uint32_t, PromotedArgbufDynInfo> saved_prom;
            std::unordered_map<uint32_t, uint32_t> saved_slot;
            std::unordered_map<uint32_t, bool> saved_dyn;
            std::unordered_map<uint32_t, uint8_t> saved_ssbo;
            std::unordered_map<uint32_t, uint32_t> saved_gep;
            ArgbufTpGuard(bool &hp,
                          uint32_t &cr,
                          std::unordered_map<uint32_t, PromotedArgbufDynInfo> &pr,
                          std::unordered_map<uint32_t, uint32_t> &sl,
                          std::unordered_map<uint32_t, bool> &dr,
                          std::unordered_map<uint32_t, uint8_t> &sr,
                          std::unordered_map<uint32_t, uint32_t> &gr)
                : has_pre_ref(hp), cfg_ro_ref(cr), prom_ref(pr), slot_ref(sl), dyn_ref(dr), ssbo_ref(sr), gep_ref(gr),
                  saved_has_pre(hp), saved_cfg_ro(cr), saved_prom(std::move(pr)), saved_slot(std::move(sl)),
                  saved_dyn(std::move(dr)), saved_ssbo(std::move(sr)), saved_gep(std::move(gr)) {
                hp = false;
                cr = 0u;
                pr.clear();
                sl.clear();
                dr.clear();
                sr.clear();
                gr.clear();
            }
            ~ArgbufTpGuard() {
                has_pre_ref = saved_has_pre;
                cfg_ro_ref = saved_cfg_ro;
                prom_ref = std::move(saved_prom);
                slot_ref = std::move(saved_slot);
                dyn_ref = std::move(saved_dyn);
                ssbo_ref = std::move(saved_ssbo);
                gep_ref = std::move(saved_gep);
            }
        } argbuf_tp_guard(has_pre_an_, cfg_ro_direct_dev_mask_, promotable_argbuf_tp_loads_, promoted_load_slot_,
                          promoted_load_has_dyn_, promoted_load_ssbo_mode_, folded_argbuf_dyn_geps_);
        analyze_promotable_argbuf_tp_loads(fn, vals, is_entry);
        if (fn.blocks.empty()) return true;

        // Fast path: single basic block (straight-line shader — zero temp vars, zero loops!)
        if (fn.blocks.size() == 1) {
            for (const auto &inst : fn.blocks[0].insts) {
                if (inst.kind == InstKind::Ret) {
                    if (!inst.operands.empty()) {
                        AirVal rv = get_val(fn, vals, inst.operands[0]);
                        if (is_entry) { if (!emit_stage_outputs(rv)) return false; }
                        else out_ret = std::move(rv);
                    }
                    return true;
                }
                if (inst.kind == InstKind::Unreachable) return true;
                if (!lower_non_term_inst(fn, inst, vals)) return false;
            }
            return true;
        }

        // Multi-block CFG:
        // Step 1: Hoist all static Allocas in BB0 so they dominate all blocks.
        std::unordered_set<uint32_t> hoisted_allocas;
        for (const auto &inst : fn.blocks[0].insts) {
            if (inst.kind == InstKind::Alloca) {
                if (!lower_non_term_inst(fn, inst, vals)) return false;
                hoisted_allocas.insert(inst.value_id);
            }
        }

        const size_t nbb = fn.blocks.size();

        // Step 2: Pre-resolve base PointerRef templates, multi-base sets, aggregate pointer fields,
        // LocalAlloca pointer slots & nullability across the entire CFG (fixed-point) so pointer PHIs,
        // cross-BB pointer/struct spills, LocalAlloca dynamic loads, and internal helper calls work
        // across loop back-edges AND never silently drop alternate storage bases or null states!
        has_pre_an_ = true;
        PrePtrAnalysis pre_an;
        PreAllocaState pre_alloca;
        for (const auto &[vid, av] : vals) {
            if (av.is_ptr) {
                pre_an.ptr_templates[vid] = av.ptr;
                std::vector<PointerRef> bases;
                if (collect_ptr_active_bases(av.ptr, bases) && !bases.empty()) {
                    pre_an.ptr_multi_bases[vid] = std::move(bases);
                }
                if (av.ptr.null_tex_cond || av.ptr.is_null_tex || av.ptr.kind == PtrKind::Invalid) {
                    pre_an.ptr_maybe_null.insert(vid);
                }
            } else if (av.is_agg) {
                std::vector<uint32_t> path;
                std::map<std::vector<uint32_t>, PrePtrSummary> fmap;
                seed_pre_agg_from_airval(av, path, fmap);
                if (!fmap.empty()) pre_an.agg_ptr_fields[vid] = std::move(fmap);
            }
        }
        std::unordered_set<const AirFunction *> pre_visiting;
        pre_visiting.insert(&fn);
        if (!run_ptr_prepass(fn, pre_an, pre_alloca, pre_visiting, 0u)) return false;

        // Pre-seed LocalAlloca pointer slots for hoisted allocas from pre-pass summaries so loops and
        // forward/dynamic-offset loads see all storage bases stored anywhere in the CFG before lowering BBs.
        for (uint32_t avid : hoisted_allocas) {
            auto vit = vals.find(avid);
            if (vit == vals.end() || !vit->second.is_ptr || vit->second.ptr.kind != PtrKind::LocalAlloca ||
                !vit->second.ptr.local_var) {
                continue;
            }
            nir_variable *lvar = vit->second.ptr.local_var;
            const uint64_t akey = pre_alloca_key(vit->second.ptr);
            const bool has_dyn = (pre_alloca.has_dyn_store.count(akey) != 0u);
            auto seed_slot = [&](uint64_t bo, const PrePtrSummary &sum) -> bool {
                if (sum.bases.empty() && !sum.maybe_null) return true;
                LocalPtrSlot &lps = local_alloca_ptrs_[lvar][bo];
                if (!lps.base_id_var) {
                    lps.base_id_var = create_temp_var(glsl_uint_type(), "lptr_bid");
                    lps.offset_var = create_temp_var(glsl_uint_type(), "lptr_off");
                    lps.null_var = create_temp_var(glsl_bool_type(), "lptr_null");
                }
                for (const auto &b : sum.bases) {
                    if (is_synth_local_alloca(b)) continue;
                    if (!collect_ptr_active_bases(b, lps.bases)) {
                        return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "local pointer slot exceeded max distinct storage bases");
                    }
                }
                if (sum.maybe_null) lps.has_null_state = true;
                return true;
            };
            if (auto sit = pre_alloca.slot_summaries.find(akey); sit != pre_alloca.slot_summaries.end()) {
                for (const auto &[bo, sum] : sit->second) {
                    if (!seed_slot(bo, sum)) return false;
                }
            }
            if (has_dyn) {
                if (auto ait = pre_alloca.all_summaries.find(akey); ait != pre_alloca.all_summaries.end()) {
                    std::vector<uint64_t> dyn_offs;
                    if (auto oit = local_alloca_ptr_offsets_.find(lvar); oit != local_alloca_ptr_offsets_.end()) {
                        dyn_offs = oit->second;
                    }
                    if (auto sit = pre_alloca.slot_summaries.find(akey); sit != pre_alloca.slot_summaries.end()) {
                        for (const auto &[bo, _] : sit->second) {
                            if (std::find(dyn_offs.begin(), dyn_offs.end(), bo) == dyn_offs.end()) {
                                dyn_offs.push_back(bo);
                            }
                        }
                    }
                    if (dyn_offs.empty() && glsl_type_is_array(lvar->type)) {
                        const uint32_t total_bytes = glsl_get_length(lvar->type) * 4u;
                        if (total_bytes >= 8u && total_bytes / 8u <= 64u) {
                            for (uint32_t so = 0; so + 8u <= total_bytes; so += 8u) dyn_offs.push_back(so);
                        }
                    }
                    for (uint64_t bo : dyn_offs) {
                        if (!seed_slot(bo, ait->second)) return false;
                    }
                }
            }
        }

        auto &ptr_templates = pre_an.ptr_templates;
        auto &ptr_multi_bases = pre_an.ptr_multi_bases;
        auto &ptr_maybe_null = pre_an.ptr_maybe_null;
        auto &agg_ptr_fields = pre_an.agg_ptr_fields;
        auto is_better_tmpl = [](const PointerRef &cand, const PointerRef *cur) -> bool {
            return is_better_ptr_tmpl(cand, cur);
        };
        auto is_vid_maybe_null = [&](uint32_t vid) -> bool {
            if (ptr_maybe_null.count(vid)) return true;
            if (const AirConstant *c = cur_mod_->lookup_constant(&fn, vid)) {
                if (c->kind == ValueKind::ConstNull || c->kind == ValueKind::ConstUndef ||
                    c->kind == ValueKind::ConstPoison ||
                    (c->kind == ValueKind::ConstExprCast && c->opcode == 10u &&
                     c->type_id < cur_mod_->types.size() &&
                     cur_mod_->types[c->type_id].kind == TypeKind::Pointer)) {
                    return true;
                }
            }
            return false;
        };
        auto lookup_ptr_tmpl = [&](uint32_t vid, PointerRef &out_p) -> bool {
            if (auto it = ptr_templates.find(vid); it != ptr_templates.end()) {
                out_p = it->second;
                return true;
            }
            if (const AirGlobalVar *gv = cur_mod_->lookup_global(vid)) {
                out_p = materialize_global_ptr(vid, *gv);
                ptr_templates[vid] = out_p;
                std::vector<PointerRef> bases;
                if (collect_ptr_active_bases(out_p, bases) && !bases.empty()) ptr_multi_bases[vid] = std::move(bases);
                return true;
            }
            if (const AirFunction *f = cur_mod_->lookup_function(vid)) {
                out_p = PointerRef{};
                out_p.kind = PtrKind::FunctionRef;
                out_p.fn_ref_mod = cur_mod_;
                out_p.fn_ref = f;
                ptr_templates[vid] = out_p;
                ptr_multi_bases[vid] = {out_p};
                return true;
            }
            if (const AirConstant *c = cur_mod_->lookup_constant(&fn, vid)) {
                if (c->kind == ValueKind::ConstExprCast || c->kind == ValueKind::ConstExprGep) {
                    AirVal cv = materialize_constant(fn, *c);
                    if (cv.is_ptr && cv.ptr.kind != PtrKind::Invalid) {
                        out_p = cv.ptr;
                        ptr_templates[vid] = out_p;
                        std::vector<PointerRef> bases;
                        if (collect_ptr_active_bases(out_p, bases) && !bases.empty()) {
                            ptr_multi_bases[vid] = std::move(bases);
                        }
                        return true;
                    }
                }
            }
            return false;
        };
        auto lookup_ptr_bases = [&](uint32_t vid, std::vector<PointerRef> &out_bases) -> bool {
            if (auto it = ptr_multi_bases.find(vid); it != ptr_multi_bases.end()) {
                for (const auto &b : it->second) {
                    if (!collect_ptr_active_bases(b, out_bases)) return false;
                }
                return true;
            }
            PointerRef p;
            if (lookup_ptr_tmpl(vid, p)) {
                return collect_ptr_active_bases(p, out_bases);
            }
            return true;
        };

        auto attach_agg_ptr_slots = [&](auto &self,
                                        const std::map<std::vector<uint32_t>, PrePtrSummary> &fields,
                                        std::vector<uint32_t> &path,
                                        SpillSlot &ss) -> void {
            if (ss.is_ptr_offset) {
                auto fit = fields.find(path);
                if (fit != fields.end()) {
                    const PrePtrSummary &sum = fit->second;
                    if (sum.maybe_null) ss.has_null_state = true;
                    if (sum.has_tmpl && sum.tmpl.kind != PtrKind::Invalid && !is_synth_local_alloca(sum.tmpl)) {
                        ss.ptr_tmpl = sum.tmpl;
                        ss.ptr_tmpl.byte_offset = nullptr;
                        ss.ptr_tmpl.null_tex_cond = nullptr;
                        ss.ptr_tmpl.sel_cond = nullptr;
                        ss.has_ptr_tmpl = true;
                    }
                    std::vector<PointerRef> clean_bases;
                    for (const auto &b : sum.bases) {
                        if (!is_synth_local_alloca(b)) collect_ptr_active_bases(b, clean_bases);
                    }
                    if (clean_bases.size() >= 2u) {
                        ss.multi_bases = std::move(clean_bases);
                        ss.base_id_var = create_temp_var(glsl_uint_type(), "pbase");
                    }
                }
                return;
            }
            if (ss.is_agg) {
                for (uint32_t fi = 0; fi < ss.agg_children.size(); ++fi) {
                    path.push_back(fi);
                    self(self, fields, path, ss.agg_children[fi]);
                    path.pop_back();
                }
            }
        };

        auto attach_multi_base_slot = [&](uint32_t vid, SpillSlot &ss) {
            if (ss.is_agg) {
                if (auto ait = agg_ptr_fields.find(vid); ait != agg_ptr_fields.end() && !ait->second.empty()) {
                    std::vector<uint32_t> path;
                    attach_agg_ptr_slots(attach_agg_ptr_slots, ait->second, path, ss);
                }
                return;
            }
            if (!ss.is_ptr_offset) return;
            if (ptr_maybe_null.count(vid)) ss.has_null_state = true;
            auto bit = ptr_multi_bases.find(vid);
            if (bit != ptr_multi_bases.end() && bit->second.size() >= 2u) {
                ss.multi_bases = bit->second;
                ss.base_id_var = create_temp_var(glsl_uint_type(), "pbase");
            }
        };

        // Allocate NIR temp slots for ALL PHI nodes (lowered to pure SSA by nir_lower_vars_to_ssa!).
        std::unordered_map<uint32_t, SpillSlot> phi_slots;
        // Map (pred_bb, succ_bb) -> list of (phi_vid, incoming_val_id)
        std::map<std::pair<uint32_t, uint32_t>, std::vector<std::pair<uint32_t, uint32_t>>> edge_copies;
        for (uint32_t bi = 0; bi < nbb; ++bi) {
            for (const auto &inst : fn.blocks[bi].insts) {
                if (inst.kind != InstKind::Phi) continue;
                SpillSlot ss;
                if (!create_spill_slot(inst.type_id, "phi", ss)) {
                    return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE,
                                "unsupported aggregate/value type in PHI node");
                }
                attach_multi_base_slot(inst.value_id, ss);
                phi_slots[inst.value_id] = std::move(ss);
                for (const auto &inc : inst.phi) {
                    edge_copies[{inc.bb_idx, bi}].push_back({inst.value_id, inc.val_id});
                }
            }
        }

        // Identify all non-PHI values (SSA, Pointer, or Struct/Array) defined in one BB and referenced in another BB.
        std::unordered_map<uint32_t, uint32_t> def_bb;
        std::unordered_map<uint32_t, uint32_t> def_tid;
        for (uint32_t bi = 0; bi < nbb; ++bi) {
            for (const auto &inst : fn.blocks[bi].insts) {
                if (inst.value_id != 0 && !hoisted_allocas.count(inst.value_id)) {
                    def_bb[inst.value_id] = bi;
                    def_tid[inst.value_id] = inst.type_id;
                }
            }
        }
        std::unordered_map<uint32_t, SpillSlot> cross_bb_spills;
        auto mark_use = [&](uint32_t use_bb, uint32_t vid) -> bool {
            auto it = def_bb.find(vid);
            if (it == def_bb.end() || it->second == use_bb) return true;
            if (phi_slots.count(vid) || cross_bb_spills.count(vid)) return true;
            const uint32_t dt = def_tid[vid];
            if (dt < cur_mod_->types.size() && cur_mod_->types[dt].kind == TypeKind::Void) return true;
            SpillSlot ss;
            if (!create_spill_slot(dt, "xbb", ss)) {
                return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE,
                            "unsupported aggregate/value type spilled across basic blocks");
            }
            attach_multi_base_slot(vid, ss);
            cross_bb_spills[vid] = std::move(ss);
            return true;
        };
        for (uint32_t bi = 0; bi < nbb; ++bi) {
            for (const auto &inst : fn.blocks[bi].insts) {
                if (inst.kind == InstKind::Phi) {
                    for (const auto &inc : inst.phi) {
                        if (!mark_use(inc.bb_idx, inc.val_id)) return false;
                    }
                } else {
                    for (uint32_t op : inst.operands) {
                        if (!mark_use(bi, op)) return false;
                    }
                    if (inst.kind == InstKind::Call && !cur_mod_->lookup_function(inst.callee_val_id)) {
                        if (!mark_use(bi, inst.callee_val_id)) return false;
                    }
                    if (inst.kind == InstKind::Br && inst.br_is_cond) {
                        if (!mark_use(bi, inst.br_cond_val)) return false;
                    }
                }
            }
        }

        // Structured CFG Emitter:
        //  - Acyclic DAGs emit as flat depth-1 `if (pc == bi)` with zero nir_loop overhead.
        //  - Reducible cyclic CFGs decompose into nested natural-loop nir_loops so all lanes
        //    reconverge at every loop exit BEFORE any post-loop barrier / implicit-LOD sam / ddx/ddy!
        //  - Irreducible regions decompose via Tarjan SCCs so post-SCC tails reconverge outside the loop,
        //    and multi-entry SCCs containing barriers/subgroups/derivatives are rejected (Contract 7).
        nir_variable *pc_var = create_temp_var(glsl_uint_type(), "cfg_pc");
        nir_store_var(&b_, pc_var, nir_imm_int(&b_, 0), 1);

        // Unified return spill slot (B1-P0.5 multi-exit pointer returns & B1-P0.6 nested struct/array returns).
        constexpr uint32_t kRetSlotVid = 0xFFFFFFFEu;
        bool has_ret_slot = false;
        SpillSlot ret_slot{};
        uint32_t ret_tid = 0;
        if (fn.func_type_id < cur_mod_->types.size()) {
            ret_tid = cur_mod_->types[fn.func_type_id].elem_type;
            if (ret_tid < cur_mod_->types.size() && cur_mod_->types[ret_tid].kind != TypeKind::Void) {
                if (create_spill_slot(ret_tid, "fn_ret", ret_slot)) {
                    has_ret_slot = true;
                    if (ret_slot.is_ptr_offset) {
                        std::vector<PointerRef> ret_bases;
                        PointerRef ret_tmpl{};
                        bool have_ret_tmpl = false;
                        for (uint32_t bi = 0; bi < nbb; ++bi) {
                            for (const auto &inst : fn.blocks[bi].insts) {
                                if (inst.kind != InstKind::Ret || inst.operands.empty()) continue;
                                const uint32_t rvid = inst.operands[0];
                                PointerRef rp;
                                if (lookup_ptr_tmpl(rvid, rp) && is_better_tmpl(rp, have_ret_tmpl ? &ret_tmpl : nullptr)) {
                                    ret_tmpl = rp;
                                    have_ret_tmpl = true;
                                }
                                if (!lookup_ptr_bases(rvid, ret_bases)) {
                                    return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE,
                                                "helper pointer return exceeds 16 distinct storage bases");
                                }
                                if (is_vid_maybe_null(rvid)) ret_slot.has_null_state = true;
                            }
                        }
                        if (have_ret_tmpl) {
                            ret_tmpl.byte_offset = nullptr;
                            ret_tmpl.null_tex_cond = nullptr;
                            ret_tmpl.sel_cond = nullptr;
                            ptr_templates[kRetSlotVid] = ret_tmpl;
                            ret_slot.ptr_tmpl = ret_tmpl;
                            ret_slot.has_ptr_tmpl = true;
                        }
                        if (ret_bases.size() >= 2u) {
                            ret_slot.multi_bases = std::move(ret_bases);
                            ret_slot.base_id_var = create_temp_var(glsl_uint_type(), "ret_pbase");
                        }
                    } else if (ret_slot.is_agg) {
                        std::map<std::vector<uint32_t>, PrePtrSummary> merged_ret_fields;
                        for (uint32_t bi = 0; bi < nbb; ++bi) {
                            for (const auto &inst : fn.blocks[bi].insts) {
                                if (inst.kind != InstKind::Ret || inst.operands.empty()) continue;
                                if (auto ait = agg_ptr_fields.find(inst.operands[0]); ait != agg_ptr_fields.end()) {
                                    for (const auto &[path, sum] : ait->second) {
                                        bool dummy = false;
                                        if (!merge_pre_summary(merged_ret_fields[path], sum, dummy, true)) {
                                            return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE,
                                                        "helper aggregate pointer return exceeds 16 distinct storage bases");
                                        }
                                    }
                                }
                            }
                        }
                        if (!merged_ret_fields.empty()) {
                            std::vector<uint32_t> path;
                            attach_agg_ptr_slots(attach_agg_ptr_slots, merged_ret_fields, path, ret_slot);
                        }
                    }
                }
            }
        }

        // B1-P0.4: Check null_tex_cond FIRST before recursing into Selected leaves!
        auto eval_ptr_null_flag = [&](auto &self, const PointerRef &p) -> nir_def * {
            if (p.null_tex_cond) return p.null_tex_cond;
            if (p.kind == PtrKind::Selected && p.sel_cond && p.sel_true && p.sel_false) {
                return nir_bcsel(&b_, p.sel_cond, self(self, *p.sel_true), self(self, *p.sel_false));
            }
            return nir_imm_bool(&b_, p.is_null_tex || p.kind == PtrKind::Invalid);
        };
        auto resolve_ptr_base_id = [&](auto &self, const PointerRef &p,
                                       const std::vector<PointerRef> &bases,
                                       nir_def *&out_id) -> bool {
            if (p.kind == PtrKind::Invalid || (p.kind == PtrKind::Texture && p.is_null_tex)) {
                out_id = nir_imm_int(&b_, 0);
                return true;
            }
            if (p.kind == PtrKind::Selected && p.sel_cond && p.sel_true && p.sel_false) {
                nir_def *tid_v = nullptr, *fid_v = nullptr;
                if (!self(self, *p.sel_true, bases, tid_v) || !self(self, *p.sel_false, bases, fid_v)) return false;
                out_id = nir_bcsel(&b_, p.sel_cond, tid_v, fid_v);
                return true;
            }
            for (size_t k = 0; k < bases.size(); ++k) {
                if (ptr_same_storage_base(p, bases[k])) {
                    out_id = nir_imm_int(&b_, static_cast<int>(k));
                    return true;
                }
            }
            return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "multi-base pointer PHI/spill received untracked storage base");
        };
        auto build_selected_ptr_tree = [&](auto &self,
                                           const std::vector<PointerRef> &bases,
                                           size_t lo, size_t hi,
                                           nir_def *bid,
                                           nir_def *bo,
                                           nir_def *gva,
                                           uint32_t pointee_tid) -> PointerRef {
            if (lo + 1 >= hi) {
                PointerRef leaf = bases[lo];
                if (leaf.kind == PtrKind::GlobalAddr && gva) {
                    leaf.global_va = gva;
                    leaf.byte_offset = nir_imm_int(&b_, 0);
                } else {
                    leaf.byte_offset = bo;
                }
                if (pointee_tid) leaf.pointee_tid = pointee_tid;
                return leaf;
            }
            const size_t mid = lo + (hi - lo) / 2u;
            PointerRef sel{};
            sel.kind = PtrKind::Selected;
            sel.pointee_tid = pointee_tid ? pointee_tid : bases[lo].pointee_tid;
            sel.byte_offset = bo;
            sel.sel_cond = (lo + 1 == mid) ? nir_ieq_imm(&b_, bid, static_cast<int>(lo))
                                           : nir_ult_imm(&b_, bid, static_cast<int>(mid));
            sel.sel_true = std::make_shared<PointerRef>(self(self, bases, lo, mid, bid, nullptr, gva, pointee_tid));
            sel.sel_false = std::make_shared<PointerRef>(self(self, bases, mid, hi, bid, nullptr, gva, pointee_tid));
            return sel;
        };

        std::function<bool(uint32_t, SpillSlot &, const AirVal &)> store_to_slot =
            [&](uint32_t vid, SpillSlot &ss, const AirVal &dv) -> bool {
            if (ss.is_ptr_offset && dv.is_ptr) {
                const PointerRef *cur = ss.has_ptr_tmpl
                                            ? &ss.ptr_tmpl
                                            : ((vid != 0u && ptr_templates.count(vid)) ? &ptr_templates[vid] : nullptr);
                if (is_better_tmpl(dv.ptr, cur)) {
                    PointerRef tmpl = dv.ptr;
                    tmpl.byte_offset = nullptr;
                    tmpl.null_tex_cond = nullptr;
                    tmpl.sel_cond = nullptr;
                    ss.ptr_tmpl = tmpl;
                    ss.has_ptr_tmpl = true;
                    if (vid != 0u) ptr_templates[vid] = tmpl;
                }
                if (dv.ptr.null_tex_cond || dv.ptr.is_null_tex || dv.ptr.kind == PtrKind::Invalid) {
                    ss.has_null_state = true;
                }
                nir_def *bo_def = dv.ptr.byte_offset ? dv.ptr.byte_offset : nir_imm_int(&b_, 0);
                uint64_t cbo = 0;
                if (vid != 0u && cross_bb_spills.count(vid) && eval_const_u64(bo_def, cbo)) {
                    ss.has_const_off = true;
                    ss.const_off = cbo;
                }
                nir_store_var(&b_, ss.var, bo_def, 1);
                if (ss.global_va_var) {
                    if (dv.ptr.kind == PtrKind::GlobalAddr) {
                        nir_store_var(&b_, ss.global_va_var, effective_global_va(dv.ptr), 1);
                    } else if (dv.ptr.kind == PtrKind::Invalid) {
                        nir_store_var(&b_, ss.global_va_var, nir_imm_int64(&b_, 0), 1);
                    }
                }
                if (ss.base_id_var && !ss.multi_bases.empty()) {
                    nir_def *bid = nullptr;
                    if (!resolve_ptr_base_id(resolve_ptr_base_id, dv.ptr, ss.multi_bases, bid)) return false;
                    nir_store_var(&b_, ss.base_id_var, bid, 1);
                    if (ss.null_tex_var) {
                        nir_store_var(&b_, ss.null_tex_var, eval_ptr_null_flag(eval_ptr_null_flag, dv.ptr), 1);
                    }
                } else if (ss.null_tex_var) {
                    nir_def *flag = nullptr;
                    if (dv.ptr.kind == PtrKind::Selected) {
                        flag = dv.ptr.sel_cond ? dv.ptr.sel_cond : nir_imm_false(&b_);
                    } else {
                        flag = eval_ptr_null_flag(eval_ptr_null_flag, dv.ptr);
                    }
                    nir_store_var(&b_, ss.null_tex_var, flag, 1);
                }
            } else if (ss.is_agg && dv.is_agg) {
                for (size_t fi = 0; fi < ss.agg_children.size() && fi < dv.agg.size(); ++fi) {
                    if (!store_to_slot(0u, ss.agg_children[fi], dv.agg[fi])) return false;
                }
            } else if (ss.var && dv.ssa) {
                nir_store_var(&b_, ss.var, dv.ssa, (1u << dv.ssa->num_components) - 1u);
            }
            return true;
        };

        std::function<bool(uint32_t, const SpillSlot &, AirVal &)> load_from_slot =
            [&](uint32_t vid, const SpillSlot &ss, AirVal &out_av) -> bool {
            out_av = AirVal{};
            out_av.type_id = ss.type_id;
            if (ss.is_ptr_offset) {
                if (ss.base_id_var && ss.multi_bases.size() >= 2u) {
                    nir_def *bid = nir_load_var(&b_, ss.base_id_var);
                    nir_def *bo = nir_load_var(&b_, ss.var);
                    nir_def *gva = ss.global_va_var ? nir_load_var(&b_, ss.global_va_var) : nullptr;
                    const uint32_t ptid = (ss.type_id < cur_mod_->types.size() &&
                                           cur_mod_->types[ss.type_id].kind == TypeKind::Pointer)
                                              ? cur_mod_->types[ss.type_id].elem_type
                                              : 0u;
                    out_av.is_ptr = true;
                    out_av.ptr = build_selected_ptr_tree(build_selected_ptr_tree,
                                                         ss.multi_bases, 0u, ss.multi_bases.size(),
                                                         bid, bo, gva, ptid);
                    if (ss.null_tex_var && ss.has_null_state) {
                        out_av.ptr.null_tex_cond = nir_load_var(&b_, ss.null_tex_var);
                    }
                    return true;
                }
                const PointerRef *tmpl_p = nullptr;
                if (ss.has_ptr_tmpl) {
                    tmpl_p = &ss.ptr_tmpl;
                } else if (vid != 0u) {
                    auto tit = ptr_templates.find(vid);
                    if (tit != ptr_templates.end()) tmpl_p = &tit->second;
                }
                if (!tmpl_p) {
                    if (ss.has_null_state || (vid != 0u && ptr_maybe_null.count(vid))) {
                        out_av.is_ptr = true;
                        out_av.ptr.kind = PtrKind::Invalid;
                        out_av.ptr.is_null_or_dead_const = true;
                        out_av.ptr.byte_offset = nir_imm_int(&b_, 0);
                        if (ss.null_tex_var) {
                            out_av.ptr.null_tex_cond = nir_load_var(&b_, ss.null_tex_var);
                        }
                        return true;
                    }
                    return false;
                }
                out_av.is_ptr = true;
                out_av.ptr = *tmpl_p;
                if (out_av.ptr.kind == PtrKind::GlobalAddr && ss.global_va_var) {
                    out_av.ptr.global_va = nir_load_var(&b_, ss.global_va_var);
                    out_av.ptr.byte_offset = nir_imm_int(&b_, 0);
                    out_av.ptr.from_direct_buf_arg = false;
                } else if (ss.has_const_off && vid != 0u && cross_bb_spills.count(vid)) {
                    out_av.ptr.byte_offset = nir_imm_int(&b_, static_cast<int>(ss.const_off));
                } else {
                    out_av.ptr.byte_offset = nir_load_var(&b_, ss.var);
                }
                if (out_av.ptr.kind == PtrKind::VisibleFuncPtr) {
                    out_av.ptr.vft_index = out_av.ptr.byte_offset;
                } else if (out_av.ptr.kind == PtrKind::Selected && ss.null_tex_var) {
                    out_av.ptr.sel_cond = nir_load_var(&b_, ss.null_tex_var);
                } else if (ss.null_tex_var && (ss.has_null_state || out_av.ptr.kind == PtrKind::Texture ||
                                               (out_av.ptr.kind == PtrKind::ThreadgroupBuffer && out_av.ptr.address_space == 4))) {
                    out_av.ptr.null_tex_cond = nir_load_var(&b_, ss.null_tex_var);
                }
                return true;
            }
            if (ss.is_agg) {
                out_av.is_agg = true;
                out_av.agg.resize(ss.agg_children.size());
                for (size_t fi = 0; fi < ss.agg_children.size(); ++fi) {
                    if (!load_from_slot(0u, ss.agg_children[fi], out_av.agg[fi])) {
                        out_av.agg[fi] = make_zero_val(ss.agg_children[fi].type_id);
                    }
                }
                return true;
            }
            if (ss.var) {
                out_av.ssa = nir_load_var(&b_, ss.var);
                return true;
            }
            return false;
        };

        struct ConstScalar {
            uint64_t val = 0;
            uint32_t bit_size = 32;
        };
        struct PhiConstState {
            bool has_val = false;
            bool dynamic = false;
            uint64_t val = 0;
            uint32_t bit_size = 32;
        };
        std::unordered_map<uint32_t, ConstScalar> xbb_const_scalar;
        std::unordered_map<uint32_t, ConstScalar> finalized_const_phis;
        std::unordered_map<uint32_t, PhiConstState> phi_const_state;

        auto emit_edge_copies = [&](uint32_t from_bb, uint32_t to_bb,
                                    const std::unordered_map<uint32_t, AirVal> &bb_vals,
                                    bool track_const) -> bool {
            auto it = edge_copies.find({from_bb, to_bb});
            if (it == edge_copies.end()) return true;
            for (const auto &[phi_vid, inc_vid] : it->second) {
                auto ps = phi_slots.find(phi_vid);
                if (ps == phi_slots.end()) continue;
                AirVal av = get_val(fn, bb_vals, inc_vid);
                if (!store_to_slot(phi_vid, ps->second, av)) return false;
                if (track_const && !ps->second.is_ptr_offset && !ps->second.is_agg && ps->second.var) {
                    auto &st = phi_const_state[phi_vid];
                    uint64_t cv = 0;
                    if (!st.dynamic && av.ssa && av.ssa->num_components == 1 && eval_const_u64(av.ssa, cv)) {
                        if (!st.has_val) {
                            st.has_val = true;
                            st.val = cv;
                            st.bit_size = av.ssa->bit_size;
                        } else if (st.val != cv || st.bit_size != av.ssa->bit_size) {
                            st.dynamic = true;
                        }
                    } else {
                        st.dynamic = true;
                    }
                } else {
                    phi_const_state[phi_vid].dynamic = true;
                }
            }
            return true;
        };

        // Compute exact per-block needed PHI & cross-BB spill sets so we ONLY load variables
        // actually used in block `bi` (avoids O(B * V) dead nir_load_vars on 750-block uber-shaders!).
        std::vector<std::vector<uint32_t>> bb_needed_phis(nbb);
        std::vector<std::vector<uint32_t>> bb_needed_spills(nbb);
        for (uint32_t bi = 0; bi < nbb; ++bi) {
            std::unordered_set<uint32_t> seen_phi, seen_spill;
            auto need = [&](uint32_t vid) {
                if (phi_slots.count(vid) && seen_phi.insert(vid).second) bb_needed_phis[bi].push_back(vid);
                else if (cross_bb_spills.count(vid) && seen_spill.insert(vid).second) bb_needed_spills[bi].push_back(vid);
            };
            for (const auto &inst : fn.blocks[bi].insts) {
                if (inst.kind == InstKind::Phi) continue;
                for (uint32_t op : inst.operands) need(op);
                if (inst.kind == InstKind::Call && !cur_mod_->lookup_function(inst.callee_val_id)) {
                    need(inst.callee_val_id);
                }
                if (inst.kind == InstKind::Br && inst.br_is_cond) need(inst.br_cond_val);
            }
            // Outgoing edge copies from `bi` also read `inc_vid` at the end of `bi`!
            for (auto it = edge_copies.lower_bound({bi, 0u});
                 it != edge_copies.end() && it->first.first == bi; ++it) {
                for (const auto &[phi_vid, inc_vid] : it->second) {
                    (void)phi_vid;
                    need(inc_vid);
                }
            }
        }

        // Sound Sparse Conditional Constant Propagation (SCCP) FC-pruning pre-pass:
        // Evaluates scalar constants (incoming constant args, AirConstant, FuncConstGlobal,
        // immutable static-init const_global_shadow_ predicates, air.is_function_constant_defined,
        // air.normalize_function_constant_predicate, and scalar BinOp/Cmp/Cast/Select/Phi) strictly
        // over executable CFG edges BEFORE constructing cfg_succs. This prunes dead FC-guarded
        // branches (including dead external/visible function calls & dead loops) even in cyclic CFGs!
        enum class SccpKind : uint8_t { Top = 0, Const = 1, Bottom = 2 };
        struct SccpVal {
            SccpKind kind = SccpKind::Top;
            uint64_t val = 0;
            uint32_t bit_size = 32;
        };
        auto sccp_int_bits = [&](uint32_t tid) -> uint32_t {
            if (tid >= cur_mod_->types.size()) return 0u;
            const AirType &t = cur_mod_->types[tid];
            if (t.kind != TypeKind::Integer || t.bit_width == 0u || t.bit_width > 64u) return 0u;
            return t.bit_width;
        };
        auto sccp_sext = [](uint64_t v, uint32_t bs) -> int64_t {
            if (bs == 0u || bs >= 64u) return static_cast<int64_t>(v);
            const uint64_t m = (uint64_t(1) << bs) - 1u;
            v &= m;
            if (v & (uint64_t(1) << (bs - 1u))) v |= ~m;
            return static_cast<int64_t>(v);
        };
        auto sccp_meet = [](const SccpVal &a, const SccpVal &b) -> SccpVal {
            if (a.kind == SccpKind::Top) return b;
            if (b.kind == SccpKind::Top) return a;
            if (a.kind == SccpKind::Bottom || b.kind == SccpKind::Bottom) {
                return SccpVal{SccpKind::Bottom, 0, a.bit_size};
            }
            if (a.val == b.val && a.bit_size == b.bit_size) return a;
            return SccpVal{SccpKind::Bottom, 0, a.bit_size};
        };

        std::unordered_map<uint32_t, SccpVal> sccp_vals;
        // Pointers take part as a global and a byte offset into it, so a load of constant memory folds however the pointer came about:
        // the compositor reads its options from fields of `select(has_config, buffer, &generic_config)`.
        struct SccpPtr {
            SccpKind kind = SccpKind::Bottom;
            uint32_t gvid = UINT32_MAX;
            uint64_t offset = 0;
        };
        std::unordered_map<uint32_t, SccpPtr> sccp_ptrs;
        // Byte offset of a GEP; `index` returns false for an index that is not constant.
        auto sccp_gep_offset = [&](uint32_t tid, size_t count, auto &&index, uint64_t &out) -> bool {
            uint64_t total = 0;
            for (size_t k = 0; k < count; ++k) {
                uint64_t iv = 0;
                if (tid >= cur_mod_->types.size() || !index(k, iv) || iv > 0xFFFFFFu) return false;
                const AirType &t = cur_mod_->types[tid];
                if (k == 0) {
                    const uint32_t size = cur_mod_->type_size_bytes(tid), align = std::max(1u, cur_mod_->type_align_bytes(tid));
                    total += iv * ((size + align - 1u) & ~(align - 1u));
                } else if (t.kind == TypeKind::Struct) {
                    if (iv >= t.fields.size()) return false;
                    total += cur_mod_->struct_field_offset(tid, static_cast<uint32_t>(iv));
                    tid = t.fields[static_cast<size_t>(iv)];
                } else if (t.kind == TypeKind::Array || t.kind == TypeKind::Vector) {
                    const uint32_t size = cur_mod_->type_size_bytes(t.elem_type);
                    const uint32_t align = t.kind == TypeKind::Array ? std::max(1u, cur_mod_->type_align_bytes(t.elem_type)) : 1u;
                    total += iv * ((size + align - 1u) & ~(align - 1u));
                    tid = t.elem_type;
                } else {
                    return false;
                }
            }
            out = total;
            return true;
        };
        auto sccp_pointee = [&](uint32_t explicit_tid, uint32_t base_vid) -> uint32_t {
            if (explicit_tid != 0u) return explicit_tid;
            const AirValueRef *base = cur_mod_->lookup_value(&fn, base_vid);
            return base && base->type_id < cur_mod_->types.size() && cur_mod_->types[base->type_id].kind == TypeKind::Pointer
                       ? cur_mod_->types[base->type_id].elem_type
                       : UINT32_MAX;
        };
        auto get_sccp_ptr = [&](auto &self, uint32_t vid, int depth) -> SccpPtr {
            if (depth > 8) return {};
            if (cur_mod_->lookup_global(vid)) return {SccpKind::Const, vid, 0};
            if (auto it = sccp_ptrs.find(vid); it != sccp_ptrs.end()) return it->second;
            if (const AirConstant *c = cur_mod_->lookup_constant(&fn, vid)) {
                if (c->elems.empty()) return {};
                if (c->kind == ValueKind::ConstExprCast) return self(self, c->elems[0], depth + 1);
                if (c->kind == ValueKind::ConstExprGep) {
                    SccpPtr p = self(self, c->elems[0], depth + 1);
                    uint64_t off = 0;
                    if (p.kind != SccpKind::Const ||
                        !sccp_gep_offset(sccp_pointee(c->gep_src_type, c->elems[0]), c->elems.size() - 1u, [&](size_t k, uint64_t &iv) {
                            const AirConstant *ic = cur_mod_->lookup_constant(&fn, c->elems[k + 1u]);
                            if (!ic || (ic->kind != ValueKind::ConstNull && ic->kind != ValueKind::ConstInt)) return false;
                            iv = ic->kind == ValueKind::ConstNull ? 0u : static_cast<uint64_t>(ic->int_val);
                            return true;
                        }, off)) return {};
                    p.offset += off;
                    return p;
                }
                return {};
            }
            return def_bb.count(vid) ? SccpPtr{SccpKind::Top, UINT32_MAX, 0} : SccpPtr{};
        };
        auto sccp_meet_ptr = [](const SccpPtr &a, const SccpPtr &b) -> SccpPtr {
            if (a.kind == SccpKind::Top) return b;
            if (b.kind == SccpKind::Top) return a;
            return a.kind == SccpKind::Const && b.kind == SccpKind::Const && a.gvid == b.gvid && a.offset == b.offset ? a : SccpPtr{};
        };
        auto update_sccp_ptr = [&](uint32_t vid, const SccpPtr &nv) -> bool {
            if (vid == 0u || nv.kind == SccpKind::Top) return false;
            const auto [it, added] = sccp_ptrs.emplace(vid, nv);
            if (added) return true;
            const SccpPtr merged = sccp_meet_ptr(it->second, nv);
            if (merged.kind == it->second.kind) return false;   // a constant only ever changes to unknown
            it->second = merged;
            return true;
        };
        auto sccp_global_of = [&](uint32_t vid) -> uint32_t {
            const SccpPtr p = get_sccp_ptr(get_sccp_ptr, vid, 0);
            return p.kind == SccpKind::Const ? p.gvid : UINT32_MAX;
        };

        // Track any non-FC globals potentially written inside `fn` (including through Cast/Gep/Select/Phi)
        // so const_global_shadow_ folds stay 100% sound.
        std::unordered_map<uint32_t, std::unordered_set<uint32_t>> pre_gptr;
        auto collect_pre_g = [&](uint32_t vid, std::unordered_set<uint32_t> &dst) {
            const uint32_t g = sccp_global_of(vid);
            if (g != UINT32_MAX) dst.insert(g);
            if (auto it = pre_gptr.find(vid); it != pre_gptr.end()) {
                dst.insert(it->second.begin(), it->second.end());
            }
        };
        for (int pass = 0; pass < 4; ++pass) {
            bool ch = false;
            for (uint32_t bi = 0; bi < nbb; ++bi) {
                for (const auto &inst : fn.blocks[bi].insts) {
                    if (inst.value_id == 0u) continue;
                    std::unordered_set<uint32_t> tmp;
                    if ((inst.kind == InstKind::Cast || inst.kind == InstKind::Gep) && !inst.operands.empty()) {
                        collect_pre_g(inst.operands[0], tmp);
                    } else if (inst.kind == InstKind::Select && inst.operands.size() >= 3u) {
                        collect_pre_g(inst.operands[1], tmp);
                        collect_pre_g(inst.operands[2], tmp);
                    } else if (inst.kind == InstKind::Phi) {
                        for (const auto &inc : inst.phi) collect_pre_g(inc.val_id, tmp);
                    }
                    if (!tmp.empty()) {
                        auto &dst = pre_gptr[inst.value_id];
                        const size_t before = dst.size();
                        dst.insert(tmp.begin(), tmp.end());
                        if (dst.size() != before) ch = true;
                    }
                }
            }
            if (!ch) break;
        }
        std::unordered_set<uint32_t> sccp_mutated_globals;
        auto mark_mut_g = [&](uint32_t vid) { collect_pre_g(vid, sccp_mutated_globals); };
        for (uint32_t bi = 0; bi < nbb; ++bi) {
            for (const auto &inst : fn.blocks[bi].insts) {
                if ((inst.kind == InstKind::Store || inst.kind == InstKind::AtomicRmw ||
                     inst.kind == InstKind::CmpXchg) &&
                    !inst.operands.empty()) {
                    mark_mut_g(inst.operands[0]);
                } else if (inst.kind == InstKind::Call) {
                    const AirFunction *cf = cur_mod_->lookup_function(inst.callee_val_id);
                    if (!cf || cf->name != "air.is_function_constant_defined") {
                        for (uint32_t op : inst.operands) mark_mut_g(op);
                    }
                }
            }
        }

        auto try_eval_sccp_global = [&](uint32_t gvid, uint64_t offset, uint32_t dst_tid, SccpVal &out_sv) -> bool {
            const uint32_t bs = sccp_int_bits(dst_tid);
            if (bs == 0u) return false;
            const uint32_t nbytes = (bs == 1u) ? 1u : std::max<uint32_t>(1u, (bs + 7u) / 8u);
            const uint64_t mask = mask_for_bits(bs);

            // 1. Direct function constant global (always immutable)
            if (auto fcit = cur_mod_->global_to_fc_index.find(gvid); fcit != cur_mod_->global_to_fc_index.end()) {
                auto it = cur_func_constants_->find(fcit->second);
                uint64_t raw = 0u;
                if (it != cur_func_constants_->end()) {
                    const FuncConstBinding &fb = it->second;
                    const size_t valid = (fb.size > 0 && fb.size <= sizeof(fb.data))
                                             ? static_cast<size_t>(fb.size)
                                             : sizeof(fb.data);
                    const size_t cp = offset < valid ? std::min<size_t>(std::min<size_t>(nbytes, 8u), valid - offset) : 0u;
                    if (cp > 0) std::memcpy(&raw, reinterpret_cast<const uint8_t *>(&fb.data) + offset, cp);
                }
                const uint64_t v = (bs == 1u) ? ((raw & 0xFFu) ? 1u : 0u) : (raw & mask);
                out_sv = SccpVal{SccpKind::Const, v, bs};
                return true;
            }
            if (in_static_init_ || sccp_mutated_globals.count(gvid)) return false;

            // 2. Derived static_init global tracked in const_global_shadow_ (e.g. __metal_implicit_fc_pred_*)
            const std::pair<const AirModule *, uint32_t> gkey{cur_mod_, gvid};
            if (auto pit = const_global_ptrs_.find(gkey); pit != const_global_ptrs_.end() && pit->second.local_var) {
                auto sit = const_global_shadow_.find(pit->second.local_var);
                if (sit != const_global_shadow_.end() && offset + nbytes <= sit->second.size() * 4u) {
                    uint64_t raw = 0u;
                    for (uint32_t bi = 0; bi < nbytes && bi < 8u; ++bi) {
                        const uint64_t at = offset + bi;
                        const uint32_t w = sit->second[at / 4u];
                        const uint8_t b = static_cast<uint8_t>((w >> ((at % 4u) * 8u)) & 0xFFu);
                        raw |= static_cast<uint64_t>(b) << (bi * 8u);
                    }
                    const uint64_t v = (bs == 1u) ? ((raw & 0xFFu) ? 1u : 0u) : (raw & mask);
                    out_sv = SccpVal{SccpKind::Const, v, bs};
                    return true;
                }
                return false;
            }

            // 3. Immutable static constant global with scalar integer initializer
            const AirGlobalVar *gv = cur_mod_->lookup_global(gvid);
            if (gv && gv->is_const && gv->init_val_id > 0) {
                if (const AirConstant *ic = cur_mod_->lookup_constant(nullptr, gv->init_val_id - 1u)) {
                    if (ic->kind == ValueKind::ConstNull) {
                        out_sv = SccpVal{SccpKind::Const, 0u, bs};
                        return true;
                    }
                    if (ic->kind == ValueKind::ConstInt && offset == 0u) {
                        const uint64_t raw = static_cast<uint64_t>(ic->int_val);
                        const uint64_t v = (bs == 1u) ? ((raw & 0xFFu) ? 1u : 0u) : (raw & mask);
                        out_sv = SccpVal{SccpKind::Const, v, bs};
                        return true;
                    }
                }
            }
            return false;
        };

        // Seed SCCP from constant incoming arguments in `vals` (enables FC pruning inside inlined helpers!).
        for (const auto &[vid, av] : vals) {
            if (!av.is_ptr && !av.is_agg && av.ssa && av.ssa->num_components == 1) {
                uint64_t cv = 0;
                if (eval_const_u64(av.ssa, cv)) {
                    uint32_t bs = sccp_int_bits(av.type_id);
                    if (bs == 0u && av.ssa->bit_size >= 1u && av.ssa->bit_size <= 64u) bs = av.ssa->bit_size;
                    if (bs > 0u) {
                        sccp_vals[vid] = SccpVal{SccpKind::Const, cv & mask_for_bits(bs), bs};
                        continue;
                    }
                }
            }
            sccp_vals[vid] = SccpVal{SccpKind::Bottom, 0, 32};
        }

        auto get_sccp_val = [&](uint32_t vid) -> SccpVal {
            if (auto it = sccp_vals.find(vid); it != sccp_vals.end()) return it->second;
            if (const AirConstant *c = cur_mod_->lookup_constant(&fn, vid)) {
                const uint32_t bs = sccp_int_bits(c->type_id);
                if (bs > 0u) {
                    if (c->kind == ValueKind::ConstInt) {
                        return SccpVal{SccpKind::Const, static_cast<uint64_t>(c->int_val) & mask_for_bits(bs), bs};
                    }
                    if (c->kind == ValueKind::ConstNull) {
                        return SccpVal{SccpKind::Const, 0u, bs};
                    }
                }
                return SccpVal{SccpKind::Bottom, 0, 32};
            }
            if (def_bb.count(vid)) return SccpVal{SccpKind::Top, 0, 32};
            return SccpVal{SccpKind::Bottom, 0, 32};
        };

        auto update_sccp_val = [&](uint32_t vid, const SccpVal &nv) -> bool {
            if (vid == 0u || nv.kind == SccpKind::Top) return false;
            auto it = sccp_vals.find(vid);
            if (it == sccp_vals.end()) {
                sccp_vals.emplace(vid, nv);
                return true;
            }
            const SccpVal merged = sccp_meet(it->second, nv);
            if (merged.kind != it->second.kind || merged.val != it->second.val || merged.bit_size != it->second.bit_size) {
                it->second = merged;
                return true;
            }
            return false;
        };

        std::vector<uint8_t> sccp_bb_exec(nbb, 0);
        std::set<std::pair<uint32_t, uint32_t>> sccp_exec_edges;
        if (nbb > 0) sccp_bb_exec[0] = 1;

        auto mark_sccp_edge = [&](uint32_t u, uint32_t v) -> bool {
            if (v >= nbb) return false;
            bool ch = sccp_exec_edges.insert({u, v}).second;
            if (!sccp_bb_exec[v]) {
                sccp_bb_exec[v] = 1;
                ch = true;
            }
            return ch;
        };

        const size_t sccp_max_iters = std::min<size_t>(nbb * 16u + 64u, 2048u);
        bool sccp_converged = false;
        for (size_t iter = 0; iter < sccp_max_iters; ++iter) {
            bool changed = false;
            for (uint32_t bi = 0; bi < nbb; ++bi) {
                if (!sccp_bb_exec[bi]) continue;
                for (const auto &inst : fn.blocks[bi].insts) {
                    switch (inst.kind) {
                        case InstKind::Phi: {
                            const uint32_t bs = sccp_int_bits(inst.type_id);
                            if (bs == 0u) {
                                SccpPtr p{SccpKind::Top, UINT32_MAX, 0};
                                for (const auto &inc : inst.phi) {
                                    if (sccp_exec_edges.count({inc.bb_idx, bi})) p = sccp_meet_ptr(p, get_sccp_ptr(get_sccp_ptr, inc.val_id, 0));
                                }
                                changed |= update_sccp_ptr(inst.value_id, p);
                                changed |= update_sccp_val(inst.value_id, SccpVal{SccpKind::Bottom, 0, 32});
                                break;
                            }
                            SccpVal acc{SccpKind::Top, 0, bs};
                            for (const auto &inc : inst.phi) {
                                if (!sccp_exec_edges.count({inc.bb_idx, bi})) continue;
                                SccpVal iv = get_sccp_val(inc.val_id);
                                if (iv.kind == SccpKind::Const) {
                                    iv.bit_size = bs;
                                    iv.val &= mask_for_bits(bs);
                                }
                                acc = sccp_meet(acc, iv);
                            }
                            changed |= update_sccp_val(inst.value_id, acc);
                            break;
                        }
                        case InstKind::Load: {
                            SccpVal lv{SccpKind::Bottom, 0, 32};
                            if (!inst.operands.empty()) {
                                const SccpPtr p = get_sccp_ptr(get_sccp_ptr, inst.operands[0], 0);
                                if (p.kind == SccpKind::Top) break;
                                if (p.kind == SccpKind::Const && !inst.is_volatile) {
                                    (void)try_eval_sccp_global(p.gvid, p.offset, inst.type_id, lv);
                                }
                                // A vector stands for the memory it was loaded from; ExtractElement reads the element there.
                                const bool vector = inst.type_id < cur_mod_->types.size() && cur_mod_->types[inst.type_id].kind == TypeKind::Vector;
                                changed |= update_sccp_ptr(inst.value_id, vector && !inst.is_volatile ? p : SccpPtr{});
                            }
                            changed |= update_sccp_val(inst.value_id, lv);
                            break;
                        }
                        case InstKind::ExtractElement: {
                            SccpVal ev{SccpKind::Bottom, 0, 32};
                            const uint32_t bs = sccp_int_bits(inst.type_id);
                            if (inst.operands.size() >= 2u && bs >= 8u) {
                                const SccpPtr p = get_sccp_ptr(get_sccp_ptr, inst.operands[0], 0);
                                const SccpVal iv = get_sccp_val(inst.operands[1]);
                                if (p.kind == SccpKind::Top || iv.kind == SccpKind::Top) break;
                                if (p.kind == SccpKind::Const && iv.kind == SccpKind::Const && iv.val < 16u) {
                                    (void)try_eval_sccp_global(p.gvid, p.offset + iv.val * ((bs + 7u) / 8u), inst.type_id, ev);
                                }
                            }
                            changed |= update_sccp_val(inst.value_id, ev);
                            break;
                        }
                        case InstKind::Gep: {
                            if (!inst.operands.empty()) {
                                SccpPtr p = get_sccp_ptr(get_sccp_ptr, inst.operands[0], 0);
                                bool wait = p.kind == SccpKind::Top;
                                uint64_t off = 0;
                                if (p.kind == SccpKind::Const) {
                                    if (sccp_gep_offset(sccp_pointee(inst.aux_type_id, inst.operands[0]), inst.operands.size() - 1u,
                                                        [&](size_t k, uint64_t &iv) {
                                                            const SccpVal v = get_sccp_val(inst.operands[k + 1u]);
                                                            wait |= v.kind == SccpKind::Top;
                                                            iv = v.val;
                                                            return v.kind == SccpKind::Const;
                                                        }, off)) p.offset += off;
                                    else p = {};
                                }
                                if (!wait) changed |= update_sccp_ptr(inst.value_id, p);
                            }
                            changed |= update_sccp_val(inst.value_id, SccpVal{SccpKind::Bottom, 0, 32});
                            break;
                        }
                        case InstKind::Cast: {
                            // A cast pointer points where it did, and a bitcast vector still stands for the bytes it was loaded from.
                            const TypeKind to = inst.type_id < cur_mod_->types.size() ? cur_mod_->types[inst.type_id].kind : TypeKind::Void;
                            const bool same = !inst.operands.empty() &&
                                              ((to == TypeKind::Pointer && (inst.opcode == 11 || inst.opcode == 12 || inst.opcode == 0xFFFFu)) ||
                                               (to == TypeKind::Vector && inst.opcode == 11));
                            changed |= update_sccp_ptr(inst.value_id, same ? get_sccp_ptr(get_sccp_ptr, inst.operands[0], 0) : SccpPtr{});
                            const uint32_t dbs = sccp_int_bits(inst.type_id);
                            if (dbs == 0u || inst.operands.empty()) {
                                changed |= update_sccp_val(inst.value_id, SccpVal{SccpKind::Bottom, 0, 32});
                                break;
                            }
                            const SccpVal sv = get_sccp_val(inst.operands[0]);
                            if (sv.kind == SccpKind::Top) break;
                            if (sv.kind == SccpKind::Bottom) {
                                changed |= update_sccp_val(inst.value_id, SccpVal{SccpKind::Bottom, 0, dbs});
                                break;
                            }
                            SccpVal out{SccpKind::Bottom, 0, dbs};
                            const uint64_t dm = mask_for_bits(dbs);
                            if (inst.opcode == 0 || inst.opcode == 1 || inst.opcode == 0xFFFFu ||
                                (inst.opcode == 11 && sv.bit_size == dbs)) {
                                out = SccpVal{SccpKind::Const, sv.val & dm, dbs};
                            } else if (inst.opcode == 2) {
                                out = SccpVal{SccpKind::Const, static_cast<uint64_t>(sccp_sext(sv.val, sv.bit_size)) & dm, dbs};
                            }
                            changed |= update_sccp_val(inst.value_id, out);
                            break;
                        }
                        case InstKind::BinOp: {
                            const uint32_t bs = sccp_int_bits(inst.type_id);
                            changed |= update_sccp_ptr(inst.value_id, {});
                            if (bs == 0u || inst.operands.size() < 2u) {
                                changed |= update_sccp_val(inst.value_id, SccpVal{SccpKind::Bottom, 0, 32});
                                break;
                            }
                            const uint64_t mask = mask_for_bits(bs);
                            const SccpVal a = get_sccp_val(inst.operands[0]);
                            const SccpVal b = get_sccp_val(inst.operands[1]);
                            // Short-circuit identities (e.g. `hasColorProgram && runtimeCond` -> false)
                            if (inst.opcode == 10 &&
                                ((a.kind == SccpKind::Const && (a.val & mask) == 0u) ||
                                 (b.kind == SccpKind::Const && (b.val & mask) == 0u))) {
                                changed |= update_sccp_val(inst.value_id, SccpVal{SccpKind::Const, 0u, bs});
                                break;
                            }
                            if (inst.opcode == 11 &&
                                ((a.kind == SccpKind::Const && (a.val & mask) == mask) ||
                                 (b.kind == SccpKind::Const && (b.val & mask) == mask))) {
                                changed |= update_sccp_val(inst.value_id, SccpVal{SccpKind::Const, mask, bs});
                                break;
                            }
                            if (inst.opcode == 2 &&
                                ((a.kind == SccpKind::Const && (a.val & mask) == 0u) ||
                                 (b.kind == SccpKind::Const && (b.val & mask) == 0u))) {
                                changed |= update_sccp_val(inst.value_id, SccpVal{SccpKind::Const, 0u, bs});
                                break;
                            }
                            if (a.kind == SccpKind::Bottom || b.kind == SccpKind::Bottom) {
                                changed |= update_sccp_val(inst.value_id, SccpVal{SccpKind::Bottom, 0, bs});
                                break;
                            }
                            if (a.kind == SccpKind::Top || b.kind == SccpKind::Top) break;
                            const uint64_t ua = a.val & mask, ub = b.val & mask;
                            bool ok = true;
                            uint64_t rv = 0u;
                            switch (inst.opcode) {
                                case 0: rv = (ua + ub) & mask; break;
                                case 1: rv = (ua - ub) & mask; break;
                                case 2: rv = (ua * ub) & mask; break;
                                case 3: if (ub == 0u) ok = false; else rv = (ua / ub) & mask; break;
                                case 4: {
                                    const int64_t sa = sccp_sext(ua, bs), sb = sccp_sext(ub, bs);
                                    if (sb == 0 || (sb == -1 && sa == std::numeric_limits<int64_t>::min())) ok = false;
                                    else rv = static_cast<uint64_t>(sa / sb) & mask;
                                    break;
                                }
                                case 5: if (ub == 0u) ok = false; else rv = (ua % ub) & mask; break;
                                case 6: {
                                    const int64_t sa = sccp_sext(ua, bs), sb = sccp_sext(ub, bs);
                                    if (sb == 0 || (sb == -1 && sa == std::numeric_limits<int64_t>::min())) ok = false;
                                    else rv = static_cast<uint64_t>(sa % sb) & mask;
                                    break;
                                }
                                case 7: if (ub >= bs) ok = false; else rv = (ua << ub) & mask; break;
                                case 8: if (ub >= bs) ok = false; else rv = (ua >> ub) & mask; break;
                                case 9: if (ub >= bs) ok = false; else rv = static_cast<uint64_t>(sccp_sext(ua, bs) >> ub) & mask; break;
                                case 10: rv = (ua & ub) & mask; break;
                                case 11: rv = (ua | ub) & mask; break;
                                case 12: rv = (ua ^ ub) & mask; break;
                                default: ok = false; break;
                            }
                            changed |= update_sccp_val(
                                inst.value_id, ok ? SccpVal{SccpKind::Const, rv, bs} : SccpVal{SccpKind::Bottom, 0, bs});
                            break;
                        }
                        case InstKind::Cmp: {
                            if (inst.opcode < 32 || inst.opcode > 41 || inst.operands.size() < 2u ||
                                sccp_int_bits(inst.type_id) != 1u) {
                                changed |= update_sccp_ptr(inst.value_id, {});
                                changed |= update_sccp_val(inst.value_id, SccpVal{SccpKind::Bottom, 0, 1});
                                break;
                            }
                            const SccpVal a = get_sccp_val(inst.operands[0]);
                            const SccpVal b = get_sccp_val(inst.operands[1]);
                            if (a.kind == SccpKind::Bottom || b.kind == SccpKind::Bottom) {
                                changed |= update_sccp_val(inst.value_id, SccpVal{SccpKind::Bottom, 0, 1});
                                break;
                            }
                            if (a.kind == SccpKind::Top || b.kind == SccpKind::Top) break;
                            const uint32_t bs = a.bit_size;
                            if (bs == 0u || bs != b.bit_size) {
                                changed |= update_sccp_val(inst.value_id, SccpVal{SccpKind::Bottom, 0, 1});
                                break;
                            }
                            const uint64_t m = mask_for_bits(bs);
                            const uint64_t ua = a.val & m, ub = b.val & m;
                            const int64_t sa = sccp_sext(ua, bs), sb = sccp_sext(ub, bs);
                            bool r = false;
                            switch (inst.opcode) {
                                case 32: r = (ua == ub); break;
                                case 33: r = (ua != ub); break;
                                case 34: r = (ua > ub); break;
                                case 35: r = (ua >= ub); break;
                                case 36: r = (ua < ub); break;
                                case 37: r = (ua <= ub); break;
                                case 38: r = (sa > sb); break;
                                case 39: r = (sa >= sb); break;
                                case 40: r = (sa < sb); break;
                                case 41: r = (sa <= sb); break;
                                default: break;
                            }
                            changed |= update_sccp_val(inst.value_id, SccpVal{SccpKind::Const, r ? 1u : 0u, 1});
                            break;
                        }
                        case InstKind::Select: {
                            const uint32_t bs = sccp_int_bits(inst.type_id);
                            if (bs == 0u || inst.operands.size() < 3u) {
                                if (inst.operands.size() >= 3u) {
                                    const SccpVal pick = get_sccp_val(inst.operands[0]);
                                    const SccpPtr a = get_sccp_ptr(get_sccp_ptr, inst.operands[1], 0), b = get_sccp_ptr(get_sccp_ptr, inst.operands[2], 0);
                                    if (pick.kind != SccpKind::Top) {
                                        changed |= update_sccp_ptr(inst.value_id, pick.kind == SccpKind::Bottom ? sccp_meet_ptr(a, b)
                                                                                  : (pick.val & 1u)              ? a
                                                                                                                 : b);
                                    }
                                }
                                changed |= update_sccp_val(inst.value_id, SccpVal{SccpKind::Bottom, 0, 32});
                                break;
                            }
                            const SccpVal cv = get_sccp_val(inst.operands[0]);
                            if (cv.kind == SccpKind::Top) break;
                            if (cv.kind == SccpKind::Const) {
                                SccpVal picked = get_sccp_val((cv.val & 1u) ? inst.operands[1] : inst.operands[2]);
                                if (picked.kind == SccpKind::Const) {
                                    picked.bit_size = bs;
                                    picked.val &= mask_for_bits(bs);
                                }
                                changed |= update_sccp_val(inst.value_id, picked);
                            } else {
                                const SccpVal tv = get_sccp_val(inst.operands[1]);
                                const SccpVal fv = get_sccp_val(inst.operands[2]);
                                changed |= update_sccp_val(inst.value_id, sccp_meet(tv, fv));
                            }
                            break;
                        }
                        case InstKind::Call: {
                            const AirFunction *cf = cur_mod_->lookup_function(inst.callee_val_id);
                            if (cf && cf->name == "air.is_function_constant_defined") {
                                if (!inst.operands.empty()) {
                                    const uint32_t g = sccp_global_of(inst.operands[0]);
                                    if (g != UINT32_MAX) {
                                        auto fcit = cur_mod_->global_to_fc_index.find(g);
                                        const bool defined = (fcit != cur_mod_->global_to_fc_index.end()) &&
                                                             (cur_func_constants_->find(fcit->second) !=
                                                              cur_func_constants_->end());
                                        changed |= update_sccp_val(
                                            inst.value_id, SccpVal{SccpKind::Const, defined ? 1u : 0u, 1});
                                        break;
                                    }
                                }
                                changed |= update_sccp_val(inst.value_id, SccpVal{SccpKind::Bottom, 0, 1});
                                break;
                            }
                            if (cf && starts_with(cf->name, "air.normalize_function_constant_predicate")) {
                                const uint32_t dbs = sccp_int_bits(inst.type_id);
                                if (dbs > 0u && !inst.operands.empty()) {
                                    const SccpVal sv = get_sccp_val(inst.operands[0]);
                                    if (sv.kind == SccpKind::Top) break;
                                    if (sv.kind == SccpKind::Const) {
                                        changed |= update_sccp_val(
                                            inst.value_id, SccpVal{SccpKind::Const, (sv.val != 0u) ? 1u : 0u, dbs});
                                        break;
                                    }
                                }
                                changed |= update_sccp_val(inst.value_id, SccpVal{SccpKind::Bottom, 0, dbs ? dbs : 1u});
                                break;
                            }
                            if (inst.value_id != 0u) {
                                changed |= update_sccp_ptr(inst.value_id, {});
                                changed |= update_sccp_val(inst.value_id, SccpVal{SccpKind::Bottom, 0, 32});
                            }
                            break;
                        }
                        case InstKind::Br: {
                            if (!inst.br_is_cond) {
                                changed |= mark_sccp_edge(bi, inst.br_true_bb);
                            } else {
                                const SccpVal cv = get_sccp_val(inst.br_cond_val);
                                if (cv.kind == SccpKind::Const) {
                                    changed |= mark_sccp_edge(bi, (cv.val & 1u) ? inst.br_true_bb : inst.br_false_bb);
                                } else if (cv.kind == SccpKind::Bottom) {
                                    changed |= mark_sccp_edge(bi, inst.br_true_bb);
                                    changed |= mark_sccp_edge(bi, inst.br_false_bb);
                                }
                            }
                            break;
                        }
                        case InstKind::Switch: {
                            if (inst.operands.empty()) {
                                changed |= mark_sccp_edge(bi, inst.br_false_bb);
                                break;
                            }
                            const SccpVal sv = get_sccp_val(inst.operands[0]);
                            if (sv.kind == SccpKind::Const) {
                                const uint64_t sm = mask_for_bits(sv.bit_size);
                                uint32_t target = inst.br_false_bb;
                                for (const auto &sc : inst.sw_cases) {
                                    if ((sc.val & sm) == (sv.val & sm)) {
                                        target = sc.bb_idx;
                                        break;
                                    }
                                }
                                changed |= mark_sccp_edge(bi, target);
                            } else if (sv.kind == SccpKind::Bottom) {
                                changed |= mark_sccp_edge(bi, inst.br_false_bb);
                                for (const auto &sc : inst.sw_cases) changed |= mark_sccp_edge(bi, sc.bb_idx);
                            }
                            break;
                        }
                        default:
                            if (inst.value_id != 0u) {
                                changed |= update_sccp_ptr(inst.value_id, {});
                                changed |= update_sccp_val(inst.value_id, SccpVal{SccpKind::Bottom, 0, 32});
                            }
                            break;
                    }
                }
            }
            if (!changed) {
                // Soundness guard: a value of a reached block that is still Top at the fixed point (e.g., self-referential unseeded PHI) is
                // not known. Left at Top, a PHI or a select would take its other operand for the result. Values other than PHIs go first:
                // a PHI may still get a value from them.
                bool promoted = false;
                for (int phis = 0; phis < 2 && !promoted; ++phis) {
                    for (uint32_t bi = 0; bi < nbb; ++bi) {
                        if (!sccp_bb_exec[bi]) continue;
                        for (const auto &inst : fn.blocks[bi].insts) {
                            if (inst.value_id == 0u || (inst.kind == InstKind::Phi) != (phis == 1)) continue;
                            if (get_sccp_val(inst.value_id).kind == SccpKind::Top) promoted |= update_sccp_val(inst.value_id, SccpVal{SccpKind::Bottom, 0, 32});
                            if (get_sccp_ptr(get_sccp_ptr, inst.value_id, 0).kind == SccpKind::Top) promoted |= update_sccp_ptr(inst.value_id, {});
                        }
                    }
                }
                for (uint32_t bi = 0; bi < nbb; ++bi) {
                    if (!sccp_bb_exec[bi] || fn.blocks[bi].insts.empty()) continue;
                    const auto &term = fn.blocks[bi].insts.back();
                    if (term.kind == InstKind::Br && term.br_is_cond &&
                        get_sccp_val(term.br_cond_val).kind == SccpKind::Top) {
                        promoted |= update_sccp_val(term.br_cond_val, SccpVal{SccpKind::Bottom, 0, 1});
                    } else if (term.kind == InstKind::Switch && !term.operands.empty() &&
                               get_sccp_val(term.operands[0]).kind == SccpKind::Top) {
                        promoted |= update_sccp_val(term.operands[0], SccpVal{SccpKind::Bottom, 0, 32});
                    }
                }
                if (!promoted) {
                    sccp_converged = true;
                    break;
                }
            }
        }

        // Check reachability from BB0 & run Kahn's topological sort to detect acyclic DAGs!
        // Acyclic DAGs (including 754-block QuartzCore uber-shaders!) emit as a flat, depth-1
        // sequence of `if (pc == bi)` with NO nir_loop, so nir_lower_vars_to_ssa + nir_opt_dead_cf
        // collapses dead FC branches in milliseconds!
        std::vector<std::vector<uint32_t>> cfg_succs(nbb);
        for (uint32_t bi = 0; bi < nbb; ++bi) {
            if (fn.blocks[bi].insts.empty()) continue;
            if (sccp_converged && !sccp_bb_exec[bi]) continue;
            const auto &term = fn.blocks[bi].insts.back();
            auto add_s = [&](uint32_t s) {
                if (s >= nbb) return;
                if (sccp_converged && !sccp_exec_edges.count({bi, s})) return;
                if (std::find(cfg_succs[bi].begin(), cfg_succs[bi].end(), s) == cfg_succs[bi].end()) {
                    cfg_succs[bi].push_back(s);
                }
            };
            if (term.kind == InstKind::Br) {
                add_s(term.br_true_bb);
                if (term.br_is_cond) add_s(term.br_false_bb);
            } else if (term.kind == InstKind::Switch) {
                add_s(term.br_false_bb);
                for (const auto &sc : term.sw_cases) add_s(sc.bb_idx);
            }
        }
        std::vector<uint8_t> reach(nbb, 0);
        std::vector<uint32_t> bfs;
        if (nbb > 0) { reach[0] = 1; bfs.push_back(0); }
        for (size_t qi = 0; qi < bfs.size(); ++qi) {
            for (uint32_t s : cfg_succs[bfs[qi]]) {
                if (!reach[s]) { reach[s] = 1; bfs.push_back(s); }
            }
        }
        std::vector<uint32_t> indeg(nbb, 0);
        for (uint32_t u : bfs) {
            for (uint32_t v : cfg_succs[u]) ++indeg[v];
        }
        std::vector<uint32_t> topo;
        topo.reserve(bfs.size());
        std::vector<uint32_t> q;
        for (uint32_t u : bfs) {
            if (indeg[u] == 0) q.push_back(u);
        }
        for (size_t qi = 0; qi < q.size(); ++qi) {
            uint32_t u = q[qi];
            topo.push_back(u);
            for (uint32_t v : cfg_succs[u]) {
                if (--indeg[v] == 0) q.push_back(v);
            }
        }
        const bool is_dag = (topo.size() == bfs.size());
        cur_fn_is_dag_ = is_dag;
        cur_fn_live_bbs_ = static_cast<uint32_t>(bfs.size());
        std::vector<uint8_t> live_bb(nbb, 0);
        std::vector<uint8_t> bb_is_dynamic(nbb, 0);
        if (nbb > 0) {
            live_bb[0] = 1;
            bb_is_dynamic[0] = (dynamic_cf_depth_ > 0) ? 1u : 0u;
        }

        // The value of an integer the propagation proved constant, as an immediate: calls then hand constants to the functions inlined
        // in their place, whose own branches fold the same way.
        auto sccp_immediate = [&](uint32_t vid, uint32_t tid, AirVal &out) -> bool {
            const uint32_t bs = sccp_int_bits(tid);
            if (!sccp_converged || vid == 0u || (bs != 1u && bs != 8u && bs != 16u && bs != 32u && bs != 64u)) return false;
            const SccpVal v = get_sccp_val(vid);
            if (v.kind != SccpKind::Const || v.bit_size != bs) return false;
            out = AirVal{};
            out.type_id = tid;
            out.ssa = bs == 1u ? nir_imm_bool(&b_, (v.val & 1u) != 0) : nir_imm_intN_t(&b_, v.val, bs);
            return true;
        };

        // Unified block prefix emitter (loads PHIs/spills, lowers all non-terminator instructions,
        // spills cross-BB defs, and returns the block's terminator instruction if present).
        auto emit_block_prefix = [&](uint32_t bi,
                                     bool dag_mode,
                                     bool irr_loop_mode,
                                     std::unordered_map<uint32_t, AirVal> &bb_vals,
                                     const AirInst *&out_term) -> bool {
            bb_vals = vals;
            out_term = nullptr;
            if (dag_mode) {
                // At top-level DAG (outside all loops), all predecessors of `bi` have already been emitted,
                // so any constant PHI defined in `bi` is permanently invariant across all dominated loops!
                for (const auto &inst : fn.blocks[bi].insts) {
                    if (inst.kind != InstKind::Phi) break;
                    auto pit = phi_const_state.find(inst.value_id);
                    if (pit != phi_const_state.end() && pit->second.has_val && !pit->second.dynamic) {
                        finalized_const_phis[inst.value_id] = ConstScalar{pit->second.val, pit->second.bit_size};
                    }
                }
            }
            for (uint32_t vid : bb_needed_phis[bi]) {
                if (AirVal av; sccp_immediate(vid, phi_slots[vid].type_id, av)) {
                    bb_vals[vid] = std::move(av);
                    continue;
                }
                if (dag_mode) {
                    auto pit = phi_const_state.find(vid);
                    if (pit != phi_const_state.end() && pit->second.has_val && !pit->second.dynamic) {
                        AirVal av;
                        av.type_id = phi_slots[vid].type_id;
                        av.ssa = (pit->second.bit_size == 1)
                                     ? nir_imm_bool(&b_, (pit->second.val & 1u) != 0)
                                     : nir_imm_intN_t(&b_, pit->second.val, pit->second.bit_size);
                        bb_vals[vid] = std::move(av);
                        continue;
                    }
                } else if (!irr_loop_mode) {
                    auto fit = finalized_const_phis.find(vid);
                    if (fit != finalized_const_phis.end()) {
                        AirVal av;
                        av.type_id = phi_slots[vid].type_id;
                        av.ssa = (fit->second.bit_size == 1)
                                     ? nir_imm_bool(&b_, (fit->second.val & 1u) != 0)
                                     : nir_imm_intN_t(&b_, fit->second.val, fit->second.bit_size);
                        bb_vals[vid] = std::move(av);
                        continue;
                    }
                }
                AirVal av;
                if (load_from_slot(vid, phi_slots[vid], av)) bb_vals[vid] = std::move(av);
            }
            for (uint32_t vid : bb_needed_spills[bi]) {
                if (!irr_loop_mode) {
                    auto xit = xbb_const_scalar.find(vid);
                    if (xit != xbb_const_scalar.end()) {
                        AirVal av;
                        av.type_id = cross_bb_spills[vid].type_id;
                        av.ssa = (xit->second.bit_size == 1)
                                     ? nir_imm_bool(&b_, (xit->second.val & 1u) != 0)
                                     : nir_imm_intN_t(&b_, xit->second.val, xit->second.bit_size);
                        bb_vals[vid] = std::move(av);
                        continue;
                    }
                }
                AirVal av;
                if (load_from_slot(vid, cross_bb_spills[vid], av)) bb_vals[vid] = std::move(av);
            }
            for (const auto &inst : fn.blocks[bi].insts) {
                if (inst.kind == InstKind::Phi) continue;
                if (bi == 0 && hoisted_allocas.count(inst.value_id)) continue;
                if (inst.kind == InstKind::Ret || inst.kind == InstKind::Unreachable ||
                    inst.kind == InstKind::Br || inst.kind == InstKind::Switch) {
                    out_term = &inst;
                    break;
                }
                const bool pure = inst.kind == InstKind::BinOp || inst.kind == InstKind::Cmp || inst.kind == InstKind::Cast ||
                                  inst.kind == InstKind::Select || inst.kind == InstKind::ExtractElement ||
                                  (inst.kind == InstKind::Load && !inst.is_volatile);
                if (AirVal av; pure && sccp_immediate(inst.value_id, inst.type_id, av)) {
                    bb_vals[inst.value_id] = std::move(av);
                } else if (!lower_non_term_inst(fn, inst, bb_vals)) {
                    return false;
                }
                if (inst.value_id != 0) {
                    if (auto sit = cross_bb_spills.find(inst.value_id); sit != cross_bb_spills.end()) {
                        const AirVal &dv = bb_vals[inst.value_id];
                        if (!store_to_slot(inst.value_id, sit->second, dv)) return false;
                        if (!irr_loop_mode && !sit->second.is_ptr_offset && !sit->second.is_agg && sit->second.var &&
                            dv.ssa && dv.ssa->num_components == 1) {
                            uint64_t cv = 0;
                            if (eval_const_u64(dv.ssa, cv)) {
                                xbb_const_scalar[inst.value_id] = ConstScalar{cv, dv.ssa->bit_size};
                            } else {
                                xbb_const_scalar.erase(inst.value_id);
                            }
                        } else {
                            xbb_const_scalar.erase(inst.value_id);
                        }
                    }
                }
            }
            return true;
        };

        auto emit_block_term_pcvar = [&](uint32_t bi,
                                         const AirInst *term,
                                         std::unordered_map<uint32_t, AirVal> &bb_vals,
                                         bool dag_mode,
                                         uint32_t loop_hdr,
                                         const std::unordered_set<uint32_t> *loop_members,
                                         bool irr_loop_mode) -> bool {
            auto emit_exit = [&]() {
                nir_store_var(&b_, pc_var, nir_imm_int(&b_, static_cast<int>(nbb)), 1);
                if (loop_hdr != UINT32_MAX || irr_loop_mode) {
                    nir_jump(&b_, nir_jump_break);
                }
            };
            auto emit_edge_transition = [&](uint32_t target, bool track_const) -> bool {
                if (!emit_edge_copies(bi, target, bb_vals, track_const)) return false;
                nir_store_var(&b_, pc_var, nir_imm_int(&b_, static_cast<int>(target)), 1);
                if ((loop_hdr != UINT32_MAX || irr_loop_mode) && loop_members && !loop_members->count(target)) {
                    nir_jump(&b_, nir_jump_break);
                } else if (loop_hdr != UINT32_MAX && target == loop_hdr) {
                    nir_jump(&b_, nir_jump_continue);
                }
                return true;
            };
            if (!term) {
                emit_exit();
                return true;
            }
            if (term->kind == InstKind::Ret) {
                if (!term->operands.empty()) {
                    AirVal rv = get_val(fn, bb_vals, term->operands[0]);
                    if (has_ret_slot) {
                        if (!store_to_slot(kRetSlotVid, ret_slot, rv)) return false;
                    } else {
                        out_ret = std::move(rv);
                    }
                }
                emit_exit();
                return true;
            }
            if (term->kind == InstKind::Unreachable) {
                emit_exit();
                return true;
            }
            if (term->kind == InstKind::Br) {
                if (!term->br_is_cond) {
                    if (term->br_true_bb < nbb) {
                        live_bb[term->br_true_bb] = 1;
                        if (bb_is_dynamic[bi]) bb_is_dynamic[term->br_true_bb] = 1;
                    }
                    return emit_edge_transition(term->br_true_bb, dag_mode);
                }
                AirVal cond = get_val(fn, bb_vals, term->br_cond_val);
                nir_def *c1 = cond.ssa ? cond.ssa : nir_imm_false(&b_);
                bool const_cond = false;
                bool have_const_cond = eval_const_bool(c1, const_cond);
                if (!have_const_cond && sccp_converged) {
                    const SccpVal scv = get_sccp_val(term->br_cond_val);
                    if (scv.kind == SccpKind::Const) {
                        const_cond = (scv.val & 1u) != 0;
                        have_const_cond = true;
                    }
                }
                if (have_const_cond) {
                    const uint32_t target = const_cond ? term->br_true_bb : term->br_false_bb;
                    if (target < nbb) {
                        live_bb[target] = 1;
                        if (bb_is_dynamic[bi]) bb_is_dynamic[target] = 1;
                    }
                    return emit_edge_transition(target, dag_mode);
                }
                if (term->br_true_bb < nbb) {
                    live_bb[term->br_true_bb] = 1;
                    bb_is_dynamic[term->br_true_bb] = 1;
                }
                if (term->br_false_bb < nbb) {
                    live_bb[term->br_false_bb] = 1;
                    bb_is_dynamic[term->br_false_bb] = 1;
                }
                nir_if *bif = nir_push_if(&b_, c1);
                bool ok = emit_edge_transition(term->br_true_bb, dag_mode);
                nir_push_else(&b_, bif);
                if (ok) ok = emit_edge_transition(term->br_false_bb, dag_mode);
                nir_pop_if(&b_, bif);
                return ok;
            }
            if (term->kind == InstKind::Switch) {
                AirVal sv = get_val(fn, bb_vals, term->operands[0]);
                nir_def *sval = sv.ssa ? sv.ssa : nir_imm_int(&b_, 0);
                uint64_t const_sv = 0;
                bool have_const_sv = eval_const_u64(sval, const_sv);
                if (!have_const_sv && sccp_converged && !term->operands.empty()) {
                    const SccpVal ssv = get_sccp_val(term->operands[0]);
                    if (ssv.kind == SccpKind::Const) {
                        const_sv = ssv.val;
                        have_const_sv = true;
                    }
                }
                if (have_const_sv) {
                    uint32_t target = term->br_false_bb;
                    const uint64_t sm = mask_for_bits(sval->bit_size);
                    for (const auto &sc : term->sw_cases) {
                        if ((sc.val & sm) == (const_sv & sm)) {
                            target = sc.bb_idx;
                            break;
                        }
                    }
                    if (target < nbb) {
                        live_bb[target] = 1;
                        if (bb_is_dynamic[bi]) bb_is_dynamic[target] = 1;
                    }
                    return emit_edge_transition(target, dag_mode);
                }
                std::vector<nir_if *> sw_ifs;
                bool ok = true;
                for (const auto &sc : term->sw_cases) {
                    if (sc.bb_idx < nbb) {
                        live_bb[sc.bb_idx] = 1;
                        bb_is_dynamic[sc.bb_idx] = 1;
                    }
                    nir_if *sif = nir_push_if(&b_, nir_ieq_imm(&b_, sval, static_cast<int64_t>(sc.val)));
                    sw_ifs.push_back(sif);
                    if (ok) ok = emit_edge_transition(sc.bb_idx, dag_mode);
                    nir_push_else(&b_, sif);
                }
                if (term->br_false_bb < nbb) {
                    live_bb[term->br_false_bb] = 1;
                    bb_is_dynamic[term->br_false_bb] = 1;
                }
                if (ok) ok = emit_edge_transition(term->br_false_bb, dag_mode);
                for (auto it = sw_ifs.rbegin(); it != sw_ifs.rend(); ++it) {
                    nir_pop_if(&b_, *it);
                }
                return ok;
            }
            emit_exit();
            return true;
        };

        // Unified block emitter (pc_var mode):
        auto emit_block = [&](uint32_t bi,
                              bool dag_mode,
                              uint32_t loop_hdr,
                              const std::unordered_set<uint32_t> *loop_members,
                              bool irr_loop_mode) -> bool {
            std::unordered_map<uint32_t, AirVal> bb_vals;
            const AirInst *term = nullptr;
            if (!emit_block_prefix(bi, dag_mode, irr_loop_mode, bb_vals, term)) return false;
            return emit_block_term_pcvar(bi, term, bb_vals, dag_mode, loop_hdr, loop_members, irr_loop_mode);
        };

        // Post-dominator-driven structured DAG emitter:
        // Replaces flat `if (pc_var == K)` state-machine dispatch with true nested
        // `nir_push_if / nir_push_else` control flow and direct single-successor fallthrough,
        // eliminating hundreds of `cmps.s.eq` + `sel.b32` state checks and collapsing live ranges
        // so complex CS/FS shaders achieve full register efficiency & wave occupancy.
        struct DagSuperNode {
            uint32_t entry = 0;
            bool is_loop = false;
        };
        static const bool s_disable_structured_cfg = []() {
            const char *e = std::getenv("NM_AIR_DISABLE_STRUCTURED_CFG");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        auto emit_structured_dag =
            [&](const std::vector<DagSuperNode> &snodes,
                const std::unordered_map<uint32_t, uint32_t> &bb_to_sn,
                const std::vector<std::vector<uint32_t>> &sn_succs,
                const std::vector<uint32_t> &sn_topo,
                const std::unordered_set<uint32_t> *region_set,
                uint32_t loop_hdr,
                uint32_t region_entry,
                const std::function<bool(uint32_t)> &emit_child_loop,
                const std::function<const std::unordered_set<uint32_t> &(uint32_t)> *get_loop_members) -> bool {
            const uint32_t nsn = static_cast<uint32_t>(snodes.size());
            const uint32_t EXIT = nsn;
            const bool top_level_dag = (loop_hdr == UINT32_MAX);
            auto entry_it = bb_to_sn.find(region_entry);
            if (nsn == 0u || entry_it == bb_to_sn.end()) return true;

            std::vector<std::vector<uint32_t>> sn_preds(nsn);
            for (uint32_t u = 0u; u < nsn; ++u) {
                for (uint32_t v : sn_succs[u]) {
                    sn_preds[v].push_back(u);
                }
            }

            std::vector<uint8_t> sn_has_ext_exit(nsn, 0);
            std::vector<uint8_t> sn_has_bypass(nsn, 0);
            auto inspect_bb = [&](uint32_t u, uint32_t bi, const std::unordered_set<uint32_t> *child_set) {
                bool saw_term = false;
                for (const auto &inst : fn.blocks[bi].insts) {
                    if (inst.kind == InstKind::Ret || inst.kind == InstKind::Unreachable) {
                        saw_term = true;
                        sn_has_ext_exit[u] = 1;
                        if (top_level_dag || child_set != nullptr) sn_has_bypass[u] = 1;
                        break;
                    }
                    if (inst.kind == InstKind::Br || inst.kind == InstKind::Switch) {
                        saw_term = true;
                        break;
                    }
                }
                if (!saw_term) {
                    sn_has_ext_exit[u] = 1;
                    if (top_level_dag || child_set != nullptr) sn_has_bypass[u] = 1;
                }
                for (uint32_t t : cfg_succs[bi]) {
                    if (child_set && child_set->count(t)) continue;
                    if (loop_hdr != UINT32_MAX && t == loop_hdr) {
                        sn_has_ext_exit[u] = 1;
                        if (child_set != nullptr) sn_has_bypass[u] = 1;
                    } else if (region_set && !region_set->count(t)) {
                        sn_has_ext_exit[u] = 1;
                        if (child_set != nullptr) sn_has_bypass[u] = 1;
                    } else if (!bb_to_sn.count(t)) {
                        sn_has_ext_exit[u] = 1;
                        if (top_level_dag || child_set != nullptr) sn_has_bypass[u] = 1;
                    }
                }
            };
            for (uint32_t u = 0u; u < nsn; ++u) {
                if (snodes[u].is_loop && get_loop_members) {
                    const auto &cset = (*get_loop_members)(snodes[u].entry);
                    for (uint32_t bi : cset) inspect_bb(u, bi, &cset);
                } else {
                    inspect_bb(u, snodes[u].entry, nullptr);
                }
            }

            // Immediate post-dominator tree over DAG supernodes + virtual EXIT node.
            std::vector<uint32_t> ipdom(nsn + 1u, EXIT);
            std::vector<uint32_t> pdom_depth(nsn + 1u, 0u);
            auto pdom_lca = [&](uint32_t a, uint32_t b) -> uint32_t {
                while (a != b) {
                    if (pdom_depth[a] > pdom_depth[b]) a = ipdom[a];
                    else if (pdom_depth[b] > pdom_depth[a]) b = ipdom[b];
                    else { a = ipdom[a]; b = ipdom[b]; }
                }
                return a;
            };
            for (size_t ri = sn_topo.size(); ri > 0u; --ri) {
                const uint32_t u = sn_topo[ri - 1u];
                uint32_t d = UINT32_MAX;
                for (uint32_t v : sn_succs[u]) {
                    d = (d == UINT32_MAX) ? v : pdom_lca(d, v);
                }
                if (sn_has_bypass[u] || d == UINT32_MAX) {
                    d = (d == UINT32_MAX) ? EXIT : pdom_lca(d, EXIT);
                }
                ipdom[u] = d;
                pdom_depth[u] = pdom_depth[d] + 1u;
            }

            auto collect_sub = [&](uint32_t start, uint32_t stop) -> std::unordered_set<uint32_t> {
                std::unordered_set<uint32_t> sub;
                if (start == stop || start >= nsn) return sub;
                std::vector<uint32_t> q;
                q.push_back(start);
                sub.insert(start);
                for (size_t qi = 0; qi < q.size(); ++qi) {
                    const uint32_t cur = q[qi];
                    for (uint32_t v : sn_succs[cur]) {
                        if (v == stop || v >= nsn) continue;
                        if (sub.insert(v).second) q.push_back(v);
                    }
                }
                return sub;
            };

            static const bool s_disable_struct_tail = []() {
                const char *e = std::getenv("NM_AIR_DISABLE_STRUCT_TAIL");
                return e && e[0] != '\0' && e[0] != '0';
            }();

            auto is_dup_leaf = [&](uint32_t x, uint32_t stop) -> bool {
                if (x >= nsn || snodes[x].is_loop) return false;
                if (sn_has_bypass[x]) return false;
                if (!sn_succs[x].empty()) {
                    if (s_disable_struct_tail || stop == EXIT ||
                        sn_succs[x].size() != 1u || sn_succs[x][0] != stop) {
                        return false;
                    }
                }
                const auto &insts = fn.blocks[snodes[x].entry].insts;
                if (s_disable_struct_tail) {
                    return insts.size() <= 8u;
                }
                if (insts.size() > 24u) return false;
                size_t non_phi = 0u;
                for (const auto &ins : insts) {
                    if (ins.kind != InstKind::Phi) ++non_phi;
                }
                return non_phi <= 12u;
            };

            auto is_clean_single_entry = [&](uint32_t start, uint32_t stop, uint32_t parent_u,
                                             const std::unordered_set<uint32_t> &sub) -> bool {
                if (sub.empty()) return true;
                if (!is_dup_leaf(start, stop)) {
                    if (sn_preds[start].size() != 1u || sn_preds[start][0] != parent_u) return false;
                }
                for (uint32_t x : sub) {
                    if (stop != EXIT && sn_has_bypass[x]) return false;
                    if (x == start || is_dup_leaf(x, stop)) continue;
                    for (uint32_t p : sn_preds[x]) {
                        if (!sub.count(p)) return false;
                    }
                }
                return true;
            };

            auto is_clean_bounded_region = [&](uint32_t start, uint32_t m_stop) -> bool {
                if (m_stop == EXIT || m_stop >= nsn || start == m_stop) return false;
                if (sn_has_bypass[start] || (s_disable_struct_tail && sn_has_ext_exit[start])) return false;
                const auto reg = collect_sub(start, m_stop);
                for (uint32_t x : reg) {
                    if (sn_has_bypass[x] || (s_disable_struct_tail && sn_has_ext_exit[x])) return false;
                    if (x == start) continue;
                    for (uint32_t p : sn_preds[x]) {
                        if (!reg.count(p)) return false;
                    }
                }
                return true;
            };

            auto map_bb_to_sn = [&](uint32_t t_bb) -> uint32_t {
                if (loop_hdr != UINT32_MAX && t_bb == loop_hdr) return EXIT;
                if (region_set && !region_set->count(t_bb)) return EXIT;
                auto it = bb_to_sn.find(t_bb);
                return (it != bb_to_sn.end()) ? it->second : EXIT;
            };

            std::function<bool(uint32_t, uint32_t, bool)> emit_range;

            auto emit_pcvar_fallback_tail = [&](uint32_t u_start, uint32_t stop_sn) -> bool {
                const auto sub = collect_sub(u_start, stop_sn);
                std::vector<uint32_t> sub_topo;
                sub_topo.reserve(sub.size());
                for (uint32_t sni : sn_topo) {
                    if (sni == u_start || !sub.count(sni)) continue;
                    sub_topo.push_back(sni);
                }
                std::unordered_set<uint32_t> emitted;
                emitted.reserve(sub_topo.size());
                for (size_t idx = 0; idx < sub_topo.size(); ++idx) {
                    const uint32_t sni = sub_topo[idx];
                    if (emitted.count(sni)) continue;
                    const DagSuperNode &sn = snodes[sni];
                    if (!live_bb[sn.entry]) continue;

                    // Single-entry structured resumption: if all remaining un-emitted nodes in
                    // sub_topo after `sni` can ONLY be entered through `sni` (no bypass edge
                    // from any already-emitted or external node), resume full structured
                    // `emit_range` inside a single `if (pc == sn.entry)` guard!
                    if (idx + 1u < sub_topo.size()) {
                        std::unordered_set<uint32_t> rem_set;
                        rem_set.reserve(sub_topo.size() - idx - 1u);
                        for (size_t j = idx + 1u; j < sub_topo.size(); ++j) {
                            if (!emitted.count(sub_topo[j])) rem_set.insert(sub_topo[j]);
                        }
                        bool can_resume = !rem_set.empty();
                        for (uint32_t rx : rem_set) {
                            for (uint32_t p : sn_preds[rx]) {
                                if (p != sni && !rem_set.count(p)) {
                                    can_resume = false;
                                    break;
                                }
                            }
                            if (!can_resume) break;
                        }
                        if (can_resume) {
                            const bool dyn = top_level_dag && (bb_is_dynamic[sn.entry] != 0);
                            if (dyn) ++dynamic_cf_depth_;
                            nir_if *nif = nir_push_if(
                                &b_, nir_ieq_imm(&b_, nir_load_var(&b_, pc_var), static_cast<int>(sn.entry)));
                            bool ok = emit_range(sni, stop_sn, false);
                            nir_pop_if(&b_, nif);
                            if (dyn) --dynamic_cf_depth_;
                            return ok;
                        }

                        // Sub-hammock structured resumption: when a shared merge/tail node `h_stop`
                        // (e.g. loop latch or early-out target reachable from `u_start`) blocked
                        // full-suffix resumption, still emit the closed single-entry hammock
                        // `[sni .. h_stop)` with full structured `emit_range` and store `pc_var = h_stop`
                        // strictly on edges transitioning to `h_stop`!
                        if (!s_disable_struct_tail) {
                            auto try_hammock_stop = [&](uint32_t h_stop,
                                                        std::unordered_set<uint32_t> &out_h) -> bool {
                                if (h_stop == EXIT || h_stop >= nsn || h_stop == sni) return false;
                                if (h_stop != stop_sn && !sub.count(h_stop)) return false;
                                auto h = collect_sub(sni, h_stop);
                                if (h.size() < 2u) return false;
                                for (uint32_t x : h) {
                                    if (emitted.count(x) || !sub.count(x)) return false;
                                    if (sn_has_bypass[x]) return false;
                                    if (x != sni) {
                                        for (uint32_t p : sn_preds[x]) {
                                            if (!h.count(p)) return false;
                                        }
                                    }
                                    for (uint32_t v : sn_succs[x]) {
                                        if (v != h_stop && !h.count(v)) return false;
                                    }
                                }
                                out_h = std::move(h);
                                return true;
                            };

                            std::vector<uint32_t> cand_stops;
                            // 1) Earliest reachable node in sub_topo with an external predecessor.
                            const auto reach_all = collect_sub(sni, stop_sn);
                            for (size_t j = idx + 1u; j < sub_topo.size(); ++j) {
                                const uint32_t cj = sub_topo[j];
                                if (emitted.count(cj) || !reach_all.count(cj)) continue;
                                bool has_ext_pred = false;
                                for (uint32_t p : sn_preds[cj]) {
                                    if (!reach_all.count(p)) {
                                        has_ext_pred = true;
                                        break;
                                    }
                                }
                                if (has_ext_pred) {
                                    cand_stops.push_back(cj);
                                    break;
                                }
                            }
                            // 2) Walk ipdom chain from sni inside sub.
                            for (uint32_t cur = ipdom[sni];
                                 cur != EXIT && cur != stop_sn && cur < nsn;
                                 cur = ipdom[cur]) {
                                if (sub.count(cur)) cand_stops.push_back(cur);
                            }

                            uint32_t chosen_stop = UINT32_MAX;
                            std::unordered_set<uint32_t> chosen_h;
                            for (uint32_t cs : cand_stops) {
                                std::unordered_set<uint32_t> h;
                                if (try_hammock_stop(cs, h) && h.size() > chosen_h.size()) {
                                    chosen_stop = cs;
                                    chosen_h = std::move(h);
                                }
                            }
                            if (chosen_stop != UINT32_MAX) {
                                const bool dyn = top_level_dag && (bb_is_dynamic[sn.entry] != 0);
                                if (dyn) ++dynamic_cf_depth_;
                                nir_if *nif = nir_push_if(
                                    &b_, nir_ieq_imm(&b_, nir_load_var(&b_, pc_var), static_cast<int>(sn.entry)));
                                bool ok = emit_range(sni, chosen_stop, /*store_pc_on_stop=*/true);
                                nir_pop_if(&b_, nif);
                                if (dyn) --dynamic_cf_depth_;
                                if (!ok) return false;
                                for (uint32_t x : chosen_h) emitted.insert(x);
                                continue;
                            }
                        }
                    }

                    const bool dyn = top_level_dag && (bb_is_dynamic[sn.entry] != 0);
                    if (dyn) ++dynamic_cf_depth_;
                    nir_if *nif = nir_push_if(
                        &b_, nir_ieq_imm(&b_, nir_load_var(&b_, pc_var), static_cast<int>(sn.entry)));
                    bool ok = true;
                    if (!sn.is_loop) {
                        ok = emit_block(sn.entry, top_level_dag, loop_hdr, region_set, false);
                    } else {
                        ok = emit_child_loop(sn.entry);
                    }
                    nir_pop_if(&b_, nif);
                    if (dyn) --dynamic_cf_depth_;
                    if (!ok) return false;
                    emitted.insert(sni);
                }
                return true;
            };

            emit_range =
                [&](uint32_t u, uint32_t stop, bool store_pc_on_stop) -> bool {
                auto mark_stop_pc = [&]() {
                    if (store_pc_on_stop && stop != EXIT && stop < nsn) {
                        nir_store_var(&b_, pc_var,
                                      nir_imm_int(&b_, static_cast<int>(snodes[stop].entry)), 1);
                    }
                };
                while (u != stop && u != EXIT) {
                    const DagSuperNode &sn = snodes[u];
                    live_bb[sn.entry] = 1;
                    if (sn.is_loop) {
                        if (!emit_child_loop(sn.entry)) return false;
                        if (!sn_has_ext_exit[u] && sn_succs[u].size() == 1u) {
                            const uint32_t ex = sn_succs[u][0];
                            if (ex == stop) {
                                mark_stop_pc();
                                return true;
                            }
                            if ((sn_preds[ex].size() == 1u && sn_preds[ex][0] == u) ||
                                is_dup_leaf(ex, stop)) {
                                u = ex;
                                continue;
                            }
                        }
                        if (sn_succs[u].empty()) return true;
                        const uint32_t lm = ipdom[u];
                        if (lm != EXIT && lm != stop && pdom_depth[lm] >= pdom_depth[stop] &&
                            is_clean_bounded_region(u, lm)) {
                            if (!emit_pcvar_fallback_tail(u, lm)) return false;
                            u = lm;
                            continue;
                        }
                        return emit_pcvar_fallback_tail(u, stop);
                    }

                    const uint32_t bi = sn.entry;
                    std::unordered_map<uint32_t, AirVal> bb_vals;
                    const AirInst *term = nullptr;
                    if (!emit_block_prefix(bi, top_level_dag, false, bb_vals, term)) return false;

                    auto emit_exit_local = [&]() {
                        nir_store_var(&b_, pc_var, nir_imm_int(&b_, static_cast<int>(nbb)), 1);
                        if (loop_hdr != UINT32_MAX) {
                            nir_jump(&b_, nir_jump_break);
                        }
                    };

                    if (!term || term->kind == InstKind::Ret || term->kind == InstKind::Unreachable) {
                        if (term && term->kind == InstKind::Ret && !term->operands.empty()) {
                            AirVal rv = get_val(fn, bb_vals, term->operands[0]);
                            if (has_ret_slot) {
                                if (!store_to_slot(kRetSlotVid, ret_slot, rv)) return false;
                            } else {
                                out_ret = std::move(rv);
                            }
                        }
                        emit_exit_local();
                        return true;
                    }

                    // Resolve unconditional or compile-time constant-folded single target.
                    uint32_t single_target = UINT32_MAX;
                    nir_def *dyn_br_cond = nullptr;
                    nir_def *dyn_sw_val = nullptr;
                    if (term->kind == InstKind::Br) {
                        if (!term->br_is_cond) {
                            single_target = term->br_true_bb;
                        } else {
                            AirVal cond = get_val(fn, bb_vals, term->br_cond_val);
                            nir_def *c1 = cond.ssa ? cond.ssa : nir_imm_false(&b_);
                            bool const_cond = false;
                            bool have_const = eval_const_bool(c1, const_cond);
                            if (!have_const && sccp_converged) {
                                const SccpVal scv = get_sccp_val(term->br_cond_val);
                                if (scv.kind == SccpKind::Const) {
                                    const_cond = (scv.val & 1u) != 0;
                                    have_const = true;
                                }
                            }
                            if (have_const) {
                                single_target = const_cond ? term->br_true_bb : term->br_false_bb;
                            } else {
                                dyn_br_cond = c1;
                            }
                        }
                    } else if (term->kind == InstKind::Switch) {
                        AirVal sv = get_val(fn, bb_vals, term->operands[0]);
                        nir_def *sval = sv.ssa ? sv.ssa : nir_imm_int(&b_, 0);
                        uint64_t const_sv = 0;
                        bool have_const_sv = eval_const_u64(sval, const_sv);
                        if (!have_const_sv && sccp_converged && !term->operands.empty()) {
                            const SccpVal ssv = get_sccp_val(term->operands[0]);
                            if (ssv.kind == SccpKind::Const) {
                                const_sv = ssv.val;
                                have_const_sv = true;
                            }
                        }
                        if (have_const_sv) {
                            single_target = term->br_false_bb;
                            const uint64_t sm = mask_for_bits(sval->bit_size);
                            for (const auto &sc : term->sw_cases) {
                                if ((sc.val & sm) == (const_sv & sm)) {
                                    single_target = sc.bb_idx;
                                    break;
                                }
                            }
                        } else {
                            dyn_sw_val = sval;
                        }
                    }

                    if (single_target != UINT32_MAX) {
                        if (single_target < nbb) {
                            live_bb[single_target] = 1;
                            if (bb_is_dynamic[bi]) bb_is_dynamic[single_target] = 1;
                        }
                        if (!emit_edge_copies(bi, single_target, bb_vals, top_level_dag)) return false;
                        if (loop_hdr != UINT32_MAX && region_set && !region_set->count(single_target)) {
                            nir_store_var(&b_, pc_var, nir_imm_int(&b_, static_cast<int>(single_target)), 1);
                            nir_jump(&b_, nir_jump_break);
                            return true;
                        }
                        if (loop_hdr != UINT32_MAX && single_target == loop_hdr) {
                            nir_store_var(&b_, pc_var, nir_imm_int(&b_, static_cast<int>(loop_hdr)), 1);
                            nir_jump(&b_, nir_jump_continue);
                            return true;
                        }
                        const uint32_t st = map_bb_to_sn(single_target);
                        if (st == stop) {
                            mark_stop_pc();
                            return true;
                        }
                        if (st == EXIT) return true;
                        if ((sn_preds[st].size() == 1u && sn_preds[st][0] == u) ||
                            is_dup_leaf(st, stop)) {
                            u = st;
                            continue;
                        }
                        nir_store_var(&b_, pc_var, nir_imm_int(&b_, static_cast<int>(single_target)), 1);
                        const uint32_t sm = ipdom[u];
                        if (sm != EXIT && sm != stop && pdom_depth[sm] >= pdom_depth[stop] &&
                            is_clean_bounded_region(u, sm)) {
                            if (!emit_pcvar_fallback_tail(u, sm)) return false;
                            u = sm;
                            continue;
                        }
                        return emit_pcvar_fallback_tail(u, stop);
                    }

                    if (dyn_br_cond != nullptr) {
                        const uint32_t t_bb = term->br_true_bb;
                        const uint32_t f_bb = term->br_false_bb;
                        const uint32_t st = map_bb_to_sn(t_bb);
                        const uint32_t sf = map_bb_to_sn(f_bb);

                        // Structured loop early-continue / early-break guard: emit the jumping arm
                        // directly as `if (jump_cond) { edge_copies; continue/break; }` and continue
                        // linearly along the staying arm without nesting or falling back to pc_var.
                        const bool t_is_jump = (loop_hdr != UINT32_MAX && region_set != nullptr) &&
                                               (t_bb == loop_hdr || !region_set->count(t_bb));
                        const bool f_is_jump = (loop_hdr != UINT32_MAX && region_set != nullptr) &&
                                               (f_bb == loop_hdr || !region_set->count(f_bb));
                        if (t_is_jump || f_is_jump) {
                            if (t_bb < nbb) { live_bb[t_bb] = 1; bb_is_dynamic[t_bb] = 1; }
                            if (f_bb < nbb) { live_bb[f_bb] = 1; bb_is_dynamic[f_bb] = 1; }
                            if (t_is_jump && f_is_jump) {
                                ++dynamic_cf_depth_;
                                nir_if *jif = nir_push_if(&b_, dyn_br_cond);
                                bool ok = emit_edge_copies(bi, t_bb, bb_vals, top_level_dag);
                                if (ok) {
                                    nir_store_var(&b_, pc_var, nir_imm_int(&b_, static_cast<int>(t_bb)), 1);
                                    nir_jump(&b_, (t_bb == loop_hdr) ? nir_jump_continue : nir_jump_break);
                                }
                                nir_push_else(&b_, jif);
                                if (ok) ok = emit_edge_copies(bi, f_bb, bb_vals, top_level_dag);
                                if (ok) {
                                    nir_store_var(&b_, pc_var, nir_imm_int(&b_, static_cast<int>(f_bb)), 1);
                                    nir_jump(&b_, (f_bb == loop_hdr) ? nir_jump_continue : nir_jump_break);
                                }
                                nir_pop_if(&b_, jif);
                                --dynamic_cf_depth_;
                                return ok;
                            }
                            const uint32_t j_bb = t_is_jump ? t_bb : f_bb;
                            const uint32_t stay_bb = t_is_jump ? f_bb : t_bb;
                            const uint32_t stay_sn = t_is_jump ? sf : st;
                            nir_def *j_cond = t_is_jump ? dyn_br_cond : nir_inot(&b_, dyn_br_cond);
                            ++dynamic_cf_depth_;
                            nir_if *jif = nir_push_if(&b_, j_cond);
                            bool ok = emit_edge_copies(bi, j_bb, bb_vals, top_level_dag);
                            if (ok) {
                                nir_store_var(&b_, pc_var, nir_imm_int(&b_, static_cast<int>(j_bb)), 1);
                                nir_jump(&b_, (j_bb == loop_hdr) ? nir_jump_continue : nir_jump_break);
                            }
                            nir_pop_if(&b_, jif);
                            --dynamic_cf_depth_;
                            if (!ok) return false;
                            if (!emit_edge_copies(bi, stay_bb, bb_vals, top_level_dag)) return false;
                            if (stay_sn == stop) {
                                mark_stop_pc();
                                return true;
                            }
                            if (stay_sn == EXIT) return true;
                            if ((sn_preds[stay_sn].size() == 1u && sn_preds[stay_sn][0] == u) ||
                                is_dup_leaf(stay_sn, stop)) {
                                u = stay_sn;
                                continue;
                            }
                            nir_store_var(&b_, pc_var, nir_imm_int(&b_, static_cast<int>(stay_bb)), 1);
                            const uint32_t sm = ipdom[u];
                            if (sm != EXIT && sm != stop && pdom_depth[sm] >= pdom_depth[stop] &&
                                is_clean_bounded_region(u, sm)) {
                                if (!emit_pcvar_fallback_tail(u, sm)) return false;
                                u = sm;
                                continue;
                            }
                            return emit_pcvar_fallback_tail(u, stop);
                        }

                        uint32_t m = ipdom[u];
                        if (!s_disable_struct_tail && m == EXIT && stop != EXIT && !top_level_dag) {
                            m = stop;
                        }
                        const bool depth_ok = (pdom_depth[m] >= pdom_depth[stop]);
                        bool can_struct = depth_ok;
                        std::unordered_set<uint32_t> St, Sf;
                        if (can_struct) {
                            St = collect_sub(st, m);
                            Sf = collect_sub(sf, m);
                            for (uint32_t x : St) {
                                if (!is_dup_leaf(x, m) && Sf.count(x)) { can_struct = false; break; }
                            }
                        }
                        if (can_struct) {
                            can_struct = is_clean_single_entry(st, m, u, St) &&
                                         is_clean_single_entry(sf, m, u, Sf);
                        }
                        if (can_struct) {
                            if (t_bb < nbb) { live_bb[t_bb] = 1; bb_is_dynamic[t_bb] = 1; }
                            if (f_bb < nbb) { live_bb[f_bb] = 1; bb_is_dynamic[f_bb] = 1; }
                            const bool arm_store_stop = store_pc_on_stop && (m == stop);
                            auto emit_branch_arm = [&](uint32_t arm_bb, uint32_t arm_sn) -> bool {
                                if (!emit_edge_copies(bi, arm_bb, bb_vals, top_level_dag)) return false;
                                if (loop_hdr != UINT32_MAX && region_set && !region_set->count(arm_bb)) {
                                    nir_store_var(&b_, pc_var, nir_imm_int(&b_, static_cast<int>(arm_bb)), 1);
                                    nir_jump(&b_, nir_jump_break);
                                    return true;
                                }
                                if (loop_hdr != UINT32_MAX && arm_bb == loop_hdr) {
                                    nir_store_var(&b_, pc_var, nir_imm_int(&b_, static_cast<int>(loop_hdr)), 1);
                                    nir_jump(&b_, nir_jump_continue);
                                    return true;
                                }
                                if (arm_sn == m) {
                                    if (arm_store_stop) mark_stop_pc();
                                    return true;
                                }
                                if (arm_sn != EXIT) {
                                    return emit_range(arm_sn, m, arm_store_stop);
                                }
                                return true;
                            };
                            ++dynamic_cf_depth_;
                            nir_if *bif = nir_push_if(&b_, dyn_br_cond);
                            bool ok = emit_branch_arm(t_bb, st);
                            nir_push_else(&b_, bif);
                            if (ok) ok = emit_branch_arm(f_bb, sf);
                            nir_pop_if(&b_, bif);
                            --dynamic_cf_depth_;
                            if (!ok) return false;
                            u = m;
                            continue;
                        }

                        // v321: Structured triangle-with-early-exit (e.g. SNL_FS14 contact-shadow raymarch
                        // `if (hit) { if (++hits >= max) break; } next_step;`). When an inner early break/ret
                        // forces ipdom[u] == EXIT, one arm (body_sn) still merges cleanly into the sibling arm
                        // (merge_sn) for all non-exiting paths. Emit `if (c) { body } else { edge_copies }` and
                        // continue linearly at merge_sn with zero pc_var dispatch and real hardware `br` break!
                        if (!s_disable_struct_tail && loop_hdr != UINT32_MAX &&
                            st != EXIT && sf != EXIT && st != sf) {
                            auto try_tri_merge = [&](uint32_t body_sn, uint32_t merge_sn,
                                                     std::unordered_set<uint32_t> &Bsub) -> bool {
                                Bsub = collect_sub(body_sn, merge_sn);
                                if (Bsub.empty()) return false;
                                if (!is_clean_single_entry(body_sn, merge_sn, u, Bsub)) return false;
                                // Require non-loop body nodes so every EXIT inside Bsub emits a real
                                // nir_jump_break / nir_jump_continue out of the enclosing loop (never
                                // falling through past the if into merge_sn).
                                for (uint32_t x : Bsub) {
                                    if (snodes[x].is_loop) return false;
                                    for (uint32_t sc : sn_succs[x]) {
                                        if (sc != merge_sn && sc != EXIT && !Bsub.count(sc)) return false;
                                    }
                                }
                                // To continue linearly into merge_sn (when merge_sn != stop), merge_sn must
                                // have no external predecessors outside {u} U Bsub (or be a dup leaf).
                                if (merge_sn != stop && !is_dup_leaf(merge_sn, stop)) {
                                    for (uint32_t pr : sn_preds[merge_sn]) {
                                        if (pr != u && !Bsub.count(pr)) return false;
                                    }
                                }
                                return true;
                            };
                            std::unordered_set<uint32_t> tri_sub;
                            const bool tri_true_body = try_tri_merge(st, sf, tri_sub);
                            const bool tri_false_body = !tri_true_body && try_tri_merge(sf, st, tri_sub);
                            if (tri_true_body || tri_false_body) {
                                if (t_bb < nbb) { live_bb[t_bb] = 1; bb_is_dynamic[t_bb] = 1; }
                                if (f_bb < nbb) { live_bb[f_bb] = 1; bb_is_dynamic[f_bb] = 1; }
                                const uint32_t merge_sn = tri_true_body ? sf : st;
                                const bool merge_is_stop = (merge_sn == stop);
                                const bool arm_store_stop = store_pc_on_stop && merge_is_stop;
                                ++dynamic_cf_depth_;
                                nir_if *tif = nir_push_if(&b_, dyn_br_cond);
                                bool ok = emit_edge_copies(bi, t_bb, bb_vals, top_level_dag);
                                if (ok) {
                                    if (tri_true_body) {
                                        ok = emit_range(st, sf, arm_store_stop);
                                    } else if (arm_store_stop) {
                                        mark_stop_pc();
                                    }
                                }
                                nir_push_else(&b_, tif);
                                if (ok) ok = emit_edge_copies(bi, f_bb, bb_vals, top_level_dag);
                                if (ok) {
                                    if (tri_false_body) {
                                        ok = emit_range(sf, st, arm_store_stop);
                                    } else if (arm_store_stop) {
                                        mark_stop_pc();
                                    }
                                }
                                nir_pop_if(&b_, tif);
                                --dynamic_cf_depth_;
                                if (!ok) return false;
                                if (merge_is_stop) return true;
                                u = merge_sn;
                                continue;
                            }
                        }
                    }

                    // v307: Structured InstKind::Switch lowering via post-dominator ipdom[u].
                    // Replaces pc_var state-machine dispatch (24+ insns/switch in WLE m6 light loops)
                    // with mutually-exclusive nested if/else-if/else directly in NIR so ir3 shares
                    // registers across switch arms and eliminates redundant state-variable compares.
                    static const bool s_no_struct_switch = []() {
                        const char *e = std::getenv("NM_AIR_NO_STRUCT_SWITCH");
                        return e && e[0] != '\0' && e[0] != '0';
                    }();
                    if (dyn_sw_val != nullptr && !s_no_struct_switch) {
                        uint32_t m = ipdom[u];
                        if (!s_disable_struct_tail && m == EXIT && stop != EXIT && !top_level_dag) {
                            m = stop;
                        }
                        const bool depth_ok = (pdom_depth[m] >= pdom_depth[stop]);
                        const uint32_t def_bb = term->br_false_bb;
                        struct SwitchArm {
                            uint32_t bb = UINT32_MAX;
                            uint32_t sn = UINT32_MAX;
                            std::vector<uint64_t> vals;
                        };
                        std::vector<SwitchArm> arms;
                        for (const auto &sc : term->sw_cases) {
                            if (sc.bb_idx == def_bb) continue;
                            bool found = false;
                            for (auto &a : arms) {
                                if (a.bb == sc.bb_idx) {
                                    a.vals.push_back(sc.val);
                                    found = true;
                                    break;
                                }
                            }
                            if (!found) {
                                SwitchArm na;
                                na.bb = sc.bb_idx;
                                na.sn = map_bb_to_sn(sc.bb_idx);
                                na.vals.push_back(sc.val);
                                arms.push_back(std::move(na));
                            }
                        }
                        const uint32_t def_sn = map_bb_to_sn(def_bb);
                        bool can_struct = depth_ok && (arms.size() <= 16u);
                        std::vector<std::unordered_set<uint32_t>> arm_subs;
                        std::unordered_set<uint32_t> def_sub;
                        if (can_struct) {
                            arm_subs.reserve(arms.size());
                            std::unordered_set<uint32_t> seen_nodes;
                            for (const auto &a : arms) {
                                auto sub = collect_sub(a.sn, m);
                                if (!is_clean_single_entry(a.sn, m, u, sub)) {
                                    can_struct = false;
                                    break;
                                }
                                for (uint32_t x : sub) {
                                    if (!is_dup_leaf(x, m) && !seen_nodes.insert(x).second) {
                                        can_struct = false;
                                        break;
                                    }
                                }
                                if (!can_struct) break;
                                arm_subs.push_back(std::move(sub));
                            }
                            if (can_struct) {
                                def_sub = collect_sub(def_sn, m);
                                if (!is_clean_single_entry(def_sn, m, u, def_sub)) {
                                    can_struct = false;
                                } else {
                                    for (uint32_t x : def_sub) {
                                        if (!is_dup_leaf(x, m) && !seen_nodes.insert(x).second) {
                                            can_struct = false;
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                        if (can_struct) {
                            const bool arm_store_stop = store_pc_on_stop && (m == stop);
                            auto emit_sw_arm = [&](uint32_t arm_bb, uint32_t arm_sn) -> bool {
                                if (arm_bb < nbb) {
                                    live_bb[arm_bb] = 1;
                                    bb_is_dynamic[arm_bb] = 1;
                                }
                                if (!emit_edge_copies(bi, arm_bb, bb_vals, top_level_dag)) return false;
                                if (loop_hdr != UINT32_MAX && region_set && !region_set->count(arm_bb)) {
                                    nir_store_var(&b_, pc_var, nir_imm_int(&b_, static_cast<int>(arm_bb)), 1);
                                    nir_jump(&b_, nir_jump_break);
                                    return true;
                                }
                                if (loop_hdr != UINT32_MAX && arm_bb == loop_hdr) {
                                    nir_store_var(&b_, pc_var, nir_imm_int(&b_, static_cast<int>(loop_hdr)), 1);
                                    nir_jump(&b_, nir_jump_continue);
                                    return true;
                                }
                                if (arm_sn == m) {
                                    if (arm_store_stop) mark_stop_pc();
                                    return true;
                                }
                                if (arm_sn != EXIT) {
                                    return emit_range(arm_sn, m, arm_store_stop);
                                }
                                return true;
                            };
                            if (arms.empty()) {
                                if (!emit_sw_arm(def_bb, def_sn)) return false;
                                u = m;
                                continue;
                            }
                            ++dynamic_cf_depth_;
                            std::vector<nir_if *> sw_ifs;
                            sw_ifs.reserve(arms.size());
                            bool ok = true;
                            for (const auto &a : arms) {
                                nir_def *cond = nir_ieq_imm(&b_, dyn_sw_val, static_cast<int64_t>(a.vals[0]));
                                for (size_t vi = 1u; vi < a.vals.size(); ++vi) {
                                    cond = nir_ior(&b_, cond,
                                                   nir_ieq_imm(&b_, dyn_sw_val, static_cast<int64_t>(a.vals[vi])));
                                }
                                nir_if *sif = nir_push_if(&b_, cond);
                                sw_ifs.push_back(sif);
                                if (ok) ok = emit_sw_arm(a.bb, a.sn);
                                nir_push_else(&b_, sif);
                            }
                            if (ok) ok = emit_sw_arm(def_bb, def_sn);
                            for (auto it = sw_ifs.rbegin(); it != sw_ifs.rend(); ++it) {
                                nir_pop_if(&b_, *it);
                            }
                            --dynamic_cf_depth_;
                            if (!ok) return false;
                            u = m;
                            continue;
                        }
                    }

                    // Local fallback to pc_var dispatch ONLY for unstructured multi-entry diamonds / switches.
                    // Bound the fallback to `ipdom[u]` whenever the sub-region is single-entry so structured
                    // emission immediately resumes at the merge point `bm` for the rest of the shader.
                    if (!emit_block_term_pcvar(bi, term, bb_vals, top_level_dag, loop_hdr, region_set, false)) {
                        return false;
                    }
                    const uint32_t bm = ipdom[u];
                    if (bm != EXIT && bm != stop && pdom_depth[bm] >= pdom_depth[stop] &&
                        is_clean_bounded_region(u, bm)) {
                        if (!emit_pcvar_fallback_tail(u, bm)) return false;
                        u = bm;
                        continue;
                    }
                    return emit_pcvar_fallback_tail(u, stop);
                }
                return true;
            };

            return emit_range(entry_it->second, EXIT, false);
        };

        if (is_dag) {
            if (!s_disable_structured_cfg) {
                std::vector<DagSuperNode> snodes;
                std::unordered_map<uint32_t, uint32_t> bb_to_sn;
                snodes.reserve(topo.size());
                for (uint32_t bi : topo) {
                    const uint32_t sni = static_cast<uint32_t>(snodes.size());
                    snodes.push_back(DagSuperNode{bi, false});
                    bb_to_sn[bi] = sni;
                }
                std::vector<std::vector<uint32_t>> sn_succs(snodes.size());
                std::vector<uint32_t> sn_topo(snodes.size());
                for (uint32_t i = 0u; i < static_cast<uint32_t>(snodes.size()); ++i) {
                    sn_topo[i] = i;
                    const uint32_t u = snodes[i].entry;
                    for (uint32_t v : cfg_succs[u]) {
                        auto it = bb_to_sn.find(v);
                        if (it != bb_to_sn.end() &&
                            std::find(sn_succs[i].begin(), sn_succs[i].end(), it->second) == sn_succs[i].end()) {
                            sn_succs[i].push_back(it->second);
                        }
                    }
                }
                auto no_child = [&](uint32_t) -> bool { return false; };
                if (!emit_structured_dag(snodes, bb_to_sn, sn_succs, sn_topo,
                                         nullptr, UINT32_MAX, 0u, no_child, nullptr)) {
                    return false;
                }
            } else {
                for (uint32_t bi : topo) {
                    if (!live_bb[bi]) continue;
                    const bool dyn = bb_is_dynamic[bi] != 0;
                    if (dyn) ++dynamic_cf_depth_;
                    bool ok = true;
                    if (bi == 0) {
                        ok = emit_block(0, true, UINT32_MAX, nullptr, false);
                    } else {
                        nir_if *nif = nir_push_if(&b_, nir_ieq_imm(&b_, nir_load_var(&b_, pc_var), static_cast<int>(bi)));
                        ok = emit_block(bi, true, UINT32_MAX, nullptr, false);
                        nir_pop_if(&b_, nif);
                    }
                    if (dyn) --dynamic_cf_depth_;
                    if (!ok) return false;
                }
            }
        } else {
            // Cyclic CFG: compute dominators + natural loops over reachable blocks so reducible
            // loops emit as nested structured nir_loops with guaranteed lane reconvergence at every
            // loop exit before any post-loop barrier / implicit-LOD sam / derivative!
            const size_t M = bfs.size();
            std::vector<int32_t> bb_to_idx(nbb, -1);
            for (size_t i = 0; i < M; ++i) bb_to_idx[bfs[i]] = static_cast<int32_t>(i);
            std::vector<std::vector<uint32_t>> reach_preds(nbb);
            for (uint32_t u : bfs) {
                for (uint32_t v : cfg_succs[u]) {
                    if (reach[v]) reach_preds[v].push_back(u);
                }
            }
            const size_t nwords = (M + 63u) / 64u;
            std::vector<std::vector<uint64_t>> dom(M, std::vector<uint64_t>(nwords, ~uint64_t(0)));
            const uint64_t last_mask = (M % 64u == 0u) ? ~uint64_t(0) : ((uint64_t(1) << (M % 64u)) - 1u);
            for (size_t i = 0; i < M; ++i) dom[i][nwords - 1] &= last_mask;
            std::fill(dom[0].begin(), dom[0].end(), 0u);
            dom[0][0] = 1u;

            bool dom_changed = true;
            while (dom_changed) {
                dom_changed = false;
                for (size_t i = 1; i < M; ++i) {
                    const uint32_t v = bfs[i];
                    if (reach_preds[v].empty()) continue;
                    std::vector<uint64_t> nd(nwords, ~uint64_t(0));
                    nd[nwords - 1] &= last_mask;
                    for (uint32_t p : reach_preds[v]) {
                        const size_t pi = static_cast<size_t>(bb_to_idx[p]);
                        for (size_t w = 0; w < nwords; ++w) nd[w] &= dom[pi][w];
                    }
                    nd[i >> 6] |= (uint64_t(1) << (i & 63u));
                    if (nd != dom[i]) {
                        dom[i] = std::move(nd);
                        dom_changed = true;
                    }
                }
            }
            auto dominates = [&](uint32_t h, uint32_t u) -> bool {
                const int32_t hi = bb_to_idx[h];
                const int32_t ui = bb_to_idx[u];
                if (hi < 0 || ui < 0) return false;
                return ((dom[static_cast<size_t>(ui)][static_cast<size_t>(hi) >> 6] >> (static_cast<size_t>(hi) & 63u)) & 1u) != 0;
            };

            // Collect natural loops: for each backedge u -> h (h dominates u), reverse-BFS from u to h.
            std::map<uint32_t, std::unordered_set<uint32_t>> nat_loops;
            for (uint32_t u : bfs) {
                for (uint32_t h : cfg_succs[u]) {
                    if (!reach[h] || !dominates(h, u)) continue;
                    auto &body = nat_loops[h];
                    body.insert(h);
                    if (body.insert(u).second) {
                        std::vector<uint32_t> stack = {u};
                        while (!stack.empty()) {
                            uint32_t cur = stack.back();
                            stack.pop_back();
                            if (cur == h) continue;
                            for (uint32_t p : reach_preds[cur]) {
                                if (body.insert(p).second) stack.push_back(p);
                            }
                        }
                    }
                }
            }

            // B1-P0.8: Transitive convergent-op detector (barriers, simd/quad subgroup ops, derivatives)
            // spanning direct calls, internal helpers, linked functions, and visible function tables.
            auto is_convergent_intrinsic_name = [](const std::string &name) -> bool {
                return name == "air.wg.barrier" ||
                       name == "air.simdgroup.barrier" ||
                       starts_with(name, "air.simd_") ||
                       starts_with(name, "air.simdgroup_") ||
                       starts_with(name, "air.quad_") ||
                       starts_with(name, "air.dfdx") ||
                       starts_with(name, "air.fast_dfdx") ||
                       starts_with(name, "air.dfdy") ||
                       starts_with(name, "air.fast_dfdy") ||
                       starts_with(name, "air.fwidth");
            };
            std::unordered_map<const AirFunction *, uint8_t> fn_conv_memo; // 1=visiting, 2=no, 3=yes
            std::unordered_set<const StitchGraphDef *> sg_conv_vis;
            std::function<bool(const AirModule *, const AirFunction *)> fn_has_convergent_op;
            std::function<bool(const StitchGraphDef *)> sg_has_convergent_op =
                [&](const StitchGraphDef *sg) -> bool {
                if (!sg || !sg_conv_vis.insert(sg).second) return false;
                for (const auto &nd : sg->nodes) {
                    const AirModule *cm = nullptr;
                    const AirFunction *cf = nullptr;
                    const std::unordered_map<uint32_t, FuncConstBinding> *cfcs = nullptr;
                    const StitchGraphDef *csub = nullptr;
                    if (resolve_stitch_callee(*sg, nd.callee_name, cm, cf, cfcs, csub)) {
                        if (csub && sg_has_convergent_op(csub)) return true;
                        if (cm && cf && fn_has_convergent_op(cm, cf)) return true;
                    }
                }
                return false;
            };
            auto inst_has_convergent_op = [&](const AirModule *m, const AirInst &inst) -> bool {
                if (inst.kind != InstKind::Call) return false;
                const AirFunction *callee = m->lookup_function(inst.callee_val_id);
                if (callee) {
                    if (is_convergent_intrinsic_name(callee->name)) return true;
                    if (!callee->is_declaration) {
                        return fn_has_convergent_op(m, callee);
                    }
                    const std::string stripped = strip_vis_suffix(callee->name);
                    auto lit = opts_.linked_functions.find(callee->name);
                    if (lit == opts_.linked_functions.end() && stripped != callee->name) {
                        lit = opts_.linked_functions.find(stripped);
                    }
                    if (lit != opts_.linked_functions.end()) {
                        if (lit->second.module) {
                            const AirFunction *lfn = lit->second.module->find_function_by_name(lit->second.entry_name);
                            return fn_has_convergent_op(lit->second.module.get(), lfn);
                        }
                        if (!lit->second.stitched_symbol.empty()) {
                            auto sgit = opts_.stitched_functions.find(lit->second.stitched_symbol);
                            if (sgit != opts_.stitched_functions.end()) return sg_has_convergent_op(&sgit->second);
                        }
                    }
                    if (auto sgit = opts_.stitched_functions.find(stripped); sgit != opts_.stitched_functions.end()) {
                        return sg_has_convergent_op(&sgit->second);
                    }
                    if (stripped != callee->name) {
                        const AirFunction *same = m->find_function_by_name(stripped);
                        if (same && !same->is_declaration) return fn_has_convergent_op(m, same);
                    }
                    return false;
                }
                // Indirect VFT call: conservatively scan bound visible function table targets
                for (const auto &[loc, tbl] : opts_.visible_function_tables) {
                    (void)loc;
                    for (const auto &ef : tbl) {
                        if (ef.module) {
                            const AirFunction *tf = ef.module->find_function_by_name(ef.entry_name);
                            if (fn_has_convergent_op(ef.module.get(), tf)) return true;
                        } else if (!ef.stitched_symbol.empty()) {
                            auto sgit = opts_.stitched_functions.find(ef.stitched_symbol);
                            if (sgit != opts_.stitched_functions.end() && sg_has_convergent_op(&sgit->second)) return true;
                        }
                    }
                }
                return false;
            };
            fn_has_convergent_op = [&](const AirModule *m, const AirFunction *f) -> bool {
                if (!m || !f) return false;
                auto it = fn_conv_memo.find(f);
                if (it != fn_conv_memo.end()) return it->second == 3u;
                fn_conv_memo[f] = 1u;
                bool found = false;
                for (const auto &blk : f->blocks) {
                    for (const auto &inst : blk.insts) {
                        if (inst_has_convergent_op(m, inst)) {
                            found = true;
                            break;
                        }
                    }
                    if (found) break;
                }
                fn_conv_memo[f] = found ? 3u : 2u;
                return found;
            };
            auto block_has_convergent_op = [&](uint32_t bi) -> bool {
                for (const auto &inst : fn.blocks[bi].insts) {
                    if (inst_has_convergent_op(cur_mod_, inst)) return true;
                }
                return false;
            };

            auto is_subset = [](const std::unordered_set<uint32_t> &a,
                                const std::unordered_set<uint32_t> &b) -> bool {
                if (a.size() > b.size()) return false;
                for (uint32_t x : a) if (!b.count(x)) return false;
                return true;
            };
            auto is_disjoint = [](const std::unordered_set<uint32_t> &a,
                                  const std::unordered_set<uint32_t> &b) -> bool {
                for (uint32_t x : a) if (b.count(x)) return false;
                return true;
            };

            std::function<bool(const std::unordered_set<uint32_t> &, uint32_t, uint32_t)> emit_region =
                [&](const std::unordered_set<uint32_t> &region_set,
                    uint32_t loop_hdr,
                    uint32_t region_entry) -> bool {
                // 1. Identify child natural loops strictly inside region_set and check laminar nesting.
                bool irreducible = false;
                std::vector<uint32_t> child_hdrs;
                for (const auto &[ch, cbody] : nat_loops) {
                    if (ch == loop_hdr) continue;
                    if (!region_set.count(ch)) continue;
                    if (!is_subset(cbody, region_set)) {
                        irreducible = true;
                        break;
                    }
                    child_hdrs.push_back(ch);
                }
                if (!irreducible) {
                    for (size_t i = 0; i < child_hdrs.size() && !irreducible; ++i) {
                        for (size_t j = i + 1; j < child_hdrs.size(); ++j) {
                            const auto &a = nat_loops[child_hdrs[i]];
                            const auto &b = nat_loops[child_hdrs[j]];
                            if (!is_disjoint(a, b) && !is_subset(a, b) && !is_subset(b, a)) {
                                irreducible = true;
                                break;
                            }
                        }
                    }
                }

                // Keep only maximal child loops within region_set.
                std::vector<uint32_t> max_child_hdrs;
                if (!irreducible) {
                    for (uint32_t ch : child_hdrs) {
                        bool strictly_nested = false;
                        for (uint32_t oh : child_hdrs) {
                            if (oh == ch) continue;
                            const auto &a = nat_loops[ch];
                            const auto &b = nat_loops[oh];
                            if (a.size() < b.size() && is_subset(a, b)) {
                                strictly_nested = true;
                                break;
                            }
                        }
                        if (!strictly_nested) max_child_hdrs.push_back(ch);
                    }
                }

                struct SuperNode {
                    uint32_t entry = 0;
                    bool is_loop = false;
                };
                std::vector<SuperNode> snodes;
                std::unordered_map<uint32_t, uint32_t> bb_to_sn;

                if (!irreducible) {
                    for (uint32_t ch : max_child_hdrs) {
                        const uint32_t sni = static_cast<uint32_t>(snodes.size());
                        snodes.push_back(SuperNode{ch, true});
                        for (uint32_t x : nat_loops[ch]) bb_to_sn[x] = sni;
                    }
                    std::vector<uint32_t> standalone;
                    for (uint32_t bi : region_set) {
                        if (!bb_to_sn.count(bi)) standalone.push_back(bi);
                    }
                    std::sort(standalone.begin(), standalone.end());
                    for (uint32_t bi : standalone) {
                        const uint32_t sni = static_cast<uint32_t>(snodes.size());
                        snodes.push_back(SuperNode{bi, false});
                        bb_to_sn[bi] = sni;
                    }

                    const size_t nsn = snodes.size();
                    std::vector<std::vector<uint32_t>> sn_succs(nsn);
                    std::vector<uint32_t> sn_indeg(nsn, 0);
                    for (uint32_t u : region_set) {
                        const uint32_t su = bb_to_sn[u];
                        for (uint32_t v : cfg_succs[u]) {
                            if (!region_set.count(v)) continue;
                            if (loop_hdr != UINT32_MAX && v == loop_hdr) continue; // backedge of enclosing loop
                            const uint32_t sv = bb_to_sn[v];
                            if (su == sv) continue;
                            if (snodes[sv].is_loop && v != snodes[sv].entry) {
                                irreducible = true;
                                break;
                            }
                            if (std::find(sn_succs[su].begin(), sn_succs[su].end(), sv) == sn_succs[su].end()) {
                                sn_succs[su].push_back(sv);
                                ++sn_indeg[sv];
                            }
                        }
                        if (irreducible) break;
                    }

                    std::vector<uint32_t> sn_topo;
                    if (!irreducible) {
                        sn_topo.reserve(nsn);
                        std::vector<uint32_t> sn_q;
                        auto entry_sn_it = bb_to_sn.find(region_entry);
                        if (entry_sn_it != bb_to_sn.end() && sn_indeg[entry_sn_it->second] == 0) {
                            sn_q.push_back(entry_sn_it->second);
                        }
                        for (uint32_t i = 0; i < nsn; ++i) {
                            if (sn_indeg[i] == 0 &&
                                (entry_sn_it == bb_to_sn.end() || i != entry_sn_it->second)) {
                                sn_q.push_back(i);
                            }
                        }
                        for (size_t qi = 0; qi < sn_q.size(); ++qi) {
                            const uint32_t u = sn_q[qi];
                            sn_topo.push_back(u);
                            for (uint32_t v : sn_succs[u]) {
                                if (--sn_indeg[v] == 0) sn_q.push_back(v);
                            }
                        }
                        if (sn_topo.size() != nsn) irreducible = true;
                    }

                    if (!irreducible) {
                        if (!s_disable_structured_cfg) {
                            std::vector<DagSuperNode> dnodes;
                            dnodes.reserve(snodes.size());
                            for (const auto &sn : snodes) {
                                dnodes.push_back(DagSuperNode{sn.entry, sn.is_loop});
                            }
                            auto emit_child = [&](uint32_t ch) -> bool {
                                nir_loop *cloop = nir_push_loop(&b_);
                                nir_loop_add_continue_construct(cloop);
                                const bool ok = emit_region(nat_loops[ch], ch, ch);
                                if (ok && !nir_block_ends_in_jump(nir_cursor_current_block(b_.cursor))) {
                                    nir_if *ex_if = nir_push_if(
                                        &b_, nir_ine_imm(&b_, nir_load_var(&b_, pc_var), static_cast<int>(ch)));
                                    nir_jump(&b_, nir_jump_break);
                                    nir_pop_if(&b_, ex_if);
                                }
                                nir_pop_loop(&b_, cloop);
                                return ok;
                            };
                            std::function<const std::unordered_set<uint32_t> &(uint32_t)> get_lm =
                                [&](uint32_t ch) -> const std::unordered_set<uint32_t> & {
                                return nat_loops[ch];
                            };
                            return emit_structured_dag(
                                dnodes, bb_to_sn, sn_succs, sn_topo,
                                (loop_hdr != UINT32_MAX) ? &region_set : nullptr,
                                loop_hdr, region_entry, emit_child, &get_lm);
                        }
                        // Fallback flat pc_var emission (`NM_AIR_DISABLE_STRUCTURED_CFG=1`).
                        const bool top_level_dag = (loop_hdr == UINT32_MAX);
                        live_bb[region_entry] = 1;
                        for (size_t idx = 0; idx < sn_topo.size(); ++idx) {
                            const SuperNode &sn = snodes[sn_topo[idx]];
                            if (!live_bb[sn.entry]) continue;
                            const bool uncond_first = (idx == 0 && sn.entry == region_entry);
                            if (!sn.is_loop) {
                                if (uncond_first) {
                                    if (!emit_block(sn.entry, top_level_dag, loop_hdr,
                                                    (loop_hdr != UINT32_MAX) ? &region_set : nullptr, false)) {
                                        return false;
                                    }
                                } else {
                                    nir_if *nif = nir_push_if(
                                        &b_, nir_ieq_imm(&b_, nir_load_var(&b_, pc_var), static_cast<int>(sn.entry)));
                                    const bool ok = emit_block(sn.entry, top_level_dag, loop_hdr,
                                                               (loop_hdr != UINT32_MAX) ? &region_set : nullptr, false);
                                    nir_pop_if(&b_, nif);
                                    if (!ok) return false;
                                }
                            } else {
                                const uint32_t ch = sn.entry;
                                nir_if *guard_if = nullptr;
                                if (!uncond_first) {
                                    guard_if = nir_push_if(
                                        &b_, nir_ieq_imm(&b_, nir_load_var(&b_, pc_var), static_cast<int>(ch)));
                                }
                                nir_loop *cloop = nir_push_loop(&b_);
                                nir_loop_add_continue_construct(cloop);
                                const bool ok = emit_region(nat_loops[ch], ch, ch);
                                if (ok && !nir_block_ends_in_jump(nir_cursor_current_block(b_.cursor))) {
                                    nir_if *ex_if = nir_push_if(
                                        &b_, nir_ine_imm(&b_, nir_load_var(&b_, pc_var), static_cast<int>(ch)));
                                    nir_jump(&b_, nir_jump_break);
                                    nir_pop_if(&b_, ex_if);
                                }
                                nir_pop_loop(&b_, cloop);
                                if (guard_if) nir_pop_if(&b_, guard_if);
                                if (!ok) return false;
                            }
                        }
                        return true;
                    }
                }

                // B1-P0.8: Irreducible region Tarjan SCC topological decomposition.
                // Singleton acyclic SCCs (including post-SCC tails!) emit OUTSIDE any pc_var loop so
                // lanes reconverge before post-SCC barriers/subgroups/derivatives; single-entry cyclic
                // SCCs recurse as nested structured loops; only multi-entry irreducible SCCs run in a
                // localized pc_var nir_loop (and reject convergent ops honestly under Contract 7).
                std::vector<uint32_t> reg_bbs(region_set.begin(), region_set.end());
                std::sort(reg_bbs.begin(), reg_bbs.end());
                const size_t rn = reg_bbs.size();
                std::unordered_map<uint32_t, uint32_t> reg_idx;
                reg_idx.reserve(rn);
                for (size_t i = 0; i < rn; ++i) reg_idx[reg_bbs[i]] = static_cast<uint32_t>(i);

                std::vector<std::vector<uint32_t>> reg_succs(rn);
                for (size_t i = 0; i < rn; ++i) {
                    const uint32_t u = reg_bbs[i];
                    for (uint32_t v : cfg_succs[u]) {
                        if (loop_hdr != UINT32_MAX && v == loop_hdr) continue;
                        auto vit = reg_idx.find(v);
                        if (vit != reg_idx.end()) reg_succs[i].push_back(vit->second);
                    }
                }

                std::vector<int32_t> disc(rn, -1), low(rn, 0);
                std::vector<uint8_t> on_stack(rn, 0);
                std::vector<uint32_t> tstack;
                std::vector<std::vector<uint32_t>> sccs;
                std::vector<uint32_t> node_to_scc(rn, 0);
                int32_t timer = 0;
                std::function<void(uint32_t)> tarjan = [&](uint32_t u) {
                    disc[u] = low[u] = timer++;
                    tstack.push_back(u);
                    on_stack[u] = 1;
                    for (uint32_t v : reg_succs[u]) {
                        if (disc[v] < 0) {
                            tarjan(v);
                            low[u] = std::min(low[u], low[v]);
                        } else if (on_stack[v]) {
                            low[u] = std::min(low[u], disc[v]);
                        }
                    }
                    if (low[u] == disc[u]) {
                        const uint32_t sid = static_cast<uint32_t>(sccs.size());
                        std::vector<uint32_t> comp;
                        while (true) {
                            const uint32_t w = tstack.back();
                            tstack.pop_back();
                            on_stack[w] = 0;
                            node_to_scc[w] = sid;
                            comp.push_back(reg_bbs[w]);
                            if (w == u) break;
                        }
                        std::sort(comp.begin(), comp.end());
                        sccs.push_back(std::move(comp));
                    }
                };
                if (auto eit = reg_idx.find(region_entry); eit != reg_idx.end()) {
                    tarjan(eit->second);
                }
                for (uint32_t i = 0; i < rn; ++i) {
                    if (disc[i] < 0) tarjan(i);
                }

                const size_t nscc = sccs.size();
                std::vector<std::vector<uint32_t>> scc_succs(nscc);
                std::vector<uint32_t> scc_indeg(nscc, 0);
                for (size_t i = 0; i < rn; ++i) {
                    const uint32_t su = node_to_scc[i];
                    for (uint32_t vi : reg_succs[i]) {
                        const uint32_t sv = node_to_scc[vi];
                        if (su == sv) continue;
                        if (std::find(scc_succs[su].begin(), scc_succs[su].end(), sv) == scc_succs[su].end()) {
                            scc_succs[su].push_back(sv);
                            ++scc_indeg[sv];
                        }
                    }
                }
                std::vector<uint32_t> scc_topo;
                scc_topo.reserve(nscc);
                std::vector<uint32_t> scc_q;
                uint32_t entry_scc = UINT32_MAX;
                if (auto eit = reg_idx.find(region_entry); eit != reg_idx.end()) {
                    entry_scc = node_to_scc[eit->second];
                    if (scc_indeg[entry_scc] == 0) scc_q.push_back(entry_scc);
                }
                for (uint32_t i = 0; i < nscc; ++i) {
                    if (scc_indeg[i] == 0 && i != entry_scc) scc_q.push_back(i);
                }
                for (size_t qi = 0; qi < scc_q.size(); ++qi) {
                    const uint32_t su = scc_q[qi];
                    scc_topo.push_back(su);
                    for (uint32_t sv : scc_succs[su]) {
                        if (--scc_indeg[sv] == 0) scc_q.push_back(sv);
                    }
                }

                for (size_t idx = 0; idx < scc_topo.size(); ++idx) {
                    const auto &scc_bbs = sccs[scc_topo[idx]];
                    bool is_cyclic = (scc_bbs.size() > 1u);
                    if (!is_cyclic && scc_bbs.size() == 1u) {
                        const uint32_t ui = reg_idx[scc_bbs[0]];
                        for (uint32_t vi : reg_succs[ui]) {
                            if (vi == ui) { is_cyclic = true; break; }
                        }
                    }

                    if (!is_cyclic) {
                        const uint32_t u = scc_bbs[0];
                        const bool uncond_first = (idx == 0 && u == region_entry);
                        if (uncond_first) {
                            if (!emit_block(u, false, loop_hdr,
                                            (loop_hdr != UINT32_MAX) ? &region_set : nullptr, false)) {
                                return false;
                            }
                        } else {
                            nir_if *nif = nir_push_if(
                                &b_, nir_ieq_imm(&b_, nir_load_var(&b_, pc_var), static_cast<int>(u)));
                            const bool ok = emit_block(u, false, loop_hdr,
                                                       (loop_hdr != UINT32_MAX) ? &region_set : nullptr, false);
                            nir_pop_if(&b_, nif);
                            if (!ok) return false;
                        }
                        continue;
                    }

                    std::unordered_set<uint32_t> scc_set(scc_bbs.begin(), scc_bbs.end());
                    std::vector<uint32_t> entries;
                    for (uint32_t v : scc_bbs) {
                        bool is_entry_node = (v == region_entry);
                        if (!is_entry_node && !(loop_hdr != UINT32_MAX && v == loop_hdr)) {
                            for (uint32_t p : reach_preds[v]) {
                                if (region_set.count(p) && !scc_set.count(p)) {
                                    is_entry_node = true;
                                    break;
                                }
                            }
                        }
                        if (is_entry_node) entries.push_back(v);
                    }

                    // Single-entry cyclic SCC: peel as nested structured nir_loop & recurse!
                    if (entries.size() == 1u &&
                        (scc_set.size() < region_set.size() || (loop_hdr == UINT32_MAX && entries[0] == region_entry))) {
                        const uint32_t eh = entries[0];
                        const bool uncond_first = (idx == 0 && eh == region_entry);
                        nir_if *guard_if = nullptr;
                        if (!uncond_first) {
                            guard_if = nir_push_if(
                                &b_, nir_ieq_imm(&b_, nir_load_var(&b_, pc_var), static_cast<int>(eh)));
                        }
                        nir_loop *cloop = nir_push_loop(&b_);
                        nir_loop_add_continue_construct(cloop);
                        const bool ok = emit_region(scc_set, eh, eh);
                        if (ok && !nir_block_ends_in_jump(nir_cursor_current_block(b_.cursor))) {
                            nir_if *ex_if = nir_push_if(
                                &b_, nir_ine_imm(&b_, nir_load_var(&b_, pc_var), static_cast<int>(eh)));
                            nir_jump(&b_, nir_jump_break);
                            nir_pop_if(&b_, ex_if);
                        }
                        nir_pop_loop(&b_, cloop);
                        if (guard_if) nir_pop_if(&b_, guard_if);
                        if (!ok) return false;
                        continue;
                    }

                    // Multi-entry irreducible SCC: reject convergent ops (barriers/subgroups/derivatives).
                    for (uint32_t bi : scc_bbs) {
                        if (block_has_convergent_op(bi)) {
                            return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE,
                                        "irreducible CFG SCC containing convergent op (barrier/subgroup/derivative) cannot guarantee reconvergent execution");
                        }
                    }

                    nir_if *guard_if = nullptr;
                    if (!entries.empty() && !(idx == 0 && entries.size() == 1u && entries[0] == region_entry)) {
                        nir_def *epc = nir_load_var(&b_, pc_var);
                        nir_def *in_ent = nir_ieq_imm(&b_, epc, static_cast<int>(entries[0]));
                        for (size_t ei = 1; ei < entries.size(); ++ei) {
                            in_ent = nir_ior(&b_, in_ent, nir_ieq_imm(&b_, epc, static_cast<int>(entries[ei])));
                        }
                        guard_if = nir_push_if(&b_, in_ent);
                    }

                    nir_loop *iloop = nir_push_loop(&b_);
                    nir_def *cur_pc = nir_load_var(&b_, pc_var);
                    std::function<bool(size_t, size_t)> emit_irr = [&](size_t lo, size_t hi) -> bool {
                        if (lo >= hi) {
                            nir_jump(&b_, nir_jump_break);
                            return true;
                        }
                        if (lo + 1 == hi) {
                            const uint32_t bbi = scc_bbs[lo];
                            nir_if *eif = nir_push_if(&b_, nir_ieq_imm(&b_, cur_pc, static_cast<int>(bbi)));
                            const bool ok = emit_block(bbi, false, UINT32_MAX, &scc_set, true);
                            nir_push_else(&b_, eif);
                            nir_jump(&b_, nir_jump_break);
                            nir_pop_if(&b_, eif);
                            return ok;
                        }
                        const size_t mid = lo + (hi - lo) / 2u;
                        nir_if *nif = nir_push_if(&b_, nir_ult_imm(&b_, cur_pc, static_cast<int>(scc_bbs[mid])));
                        bool ok = emit_irr(lo, mid);
                        nir_push_else(&b_, nif);
                        if (ok) ok = emit_irr(mid, hi);
                        nir_pop_if(&b_, nif);
                        return ok;
                    };
                    const bool irr_ok = emit_irr(0u, scc_bbs.size());
                    nir_pop_loop(&b_, iloop);
                    if (guard_if) nir_pop_if(&b_, guard_if);
                    if (!irr_ok) return false;
                }
                return true;
            };

            std::unordered_set<uint32_t> all_reach(bfs.begin(), bfs.end());
            ++dynamic_cf_depth_;
            const bool cfg_ok = emit_region(all_reach, UINT32_MAX, 0u);
            --dynamic_cf_depth_;
            if (!cfg_ok) return false;
        }

        // Reconstruct return value AFTER structured CFG so stage outputs (VS/FS store_output) always emit
        // at top-level function exit (never inside a loop!).
        if (has_ret_slot) {
            AirVal rv;
            if (!load_from_slot(kRetSlotVid, ret_slot, rv)) {
                rv = make_zero_val(ret_tid);
            }
            if (is_entry) {
                if (!emit_stage_outputs(rv)) return false;
            } else {
                out_ret = std::move(rv);
            }
        }
        return true;
    }
};

} // namespace

NirBuildOutput lower_air_to_nir(struct ir3_compiler *compiler,
                                const AirModule &mod,
                                const AirEntryPointMeta &entry,
                                const LoweringOptions &opts) {
    AirToNirLowerer lowerer(compiler, mod, entry, opts);
    return lowerer.run();
}

#endif // NM_AIR_HAS_MESA

} // namespace nm::air
