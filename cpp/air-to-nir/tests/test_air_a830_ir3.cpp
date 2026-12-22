// SPDX-License-Identifier: BSD-2-Clause-Patent
// Adreno 830 (Gen8, 0x44050001) Phase 1 AIR -> NIR -> IR3, QCTDD10982019 pvtmem,
// VS/FS linkage, and cross-chip air_cache isolation verification suite.
#include "air_to_nir/air_cache_cabi.h"
#include "air_to_nir/air_to_nir.hpp"
#include "air_to_nir/air_to_nir_cabi.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

#ifdef NM_AIR_HAS_MESA
#include "air_to_nir_internal.hpp"
#endif

using namespace nm::air;

namespace {

bool check(bool cond, const char *msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        return false;
    }
    return true;
}

bool test_profiles_pvtmem_and_cache_keys_offline() {
    const NmAirChipProfile *p740 = nm_air_chip_profile_for_chip(NM_AIR_CHIP_ADRENO_740);
    const NmAirChipProfile *p750 = nm_air_chip_profile_for_chip(NM_AIR_CHIP_ADRENO_750);
    const NmAirChipProfile *p830 = nm_air_chip_profile_for_chip(NM_AIR_CHIP_ADRENO_830);
    if (!check(p740 && p750 && p830, "known chip profiles present")) return false;
    if (!check(nm_air_chip_profile_for_chip(0x12345678u) == nullptr, "unknown chip profile is NULL")) return false;

    if (!check(p740->gpu_gen == 7u && p740->air_ir3_supported == 1u &&
               p740->supports_double_threadsize == 1u && p740->pvtmem_double_per_wave == 0u,
               "A740 profile invariants")) return false;
    if (!check(p750->gpu_gen == 7u && p750->air_ir3_supported == 1u &&
               p750->supports_double_threadsize == 1u && p750->pvtmem_double_per_wave == 0u,
               "A750 profile invariants")) return false;
    if (!check(p830->gpu_gen == 8u && p830->air_ir3_supported == 1u &&
               p830->early_preamble_default == 1u && p830->preamble_consts_default == 1u &&
               p830->supports_double_threadsize == 0u && p830->has_dual_wave_dispatch == 1u &&
               p830->pvtmem_double_per_wave == 1u && p830->num_sp_cores == 6u &&
               p830->fibers_per_sp == 4096u,
               "A830 profile invariants")) return false;

    // QCTDD10982019 per-wave pvtmem doubling math:
    // raw=512 -> per_fiber=512, A740/A750 per_sp = 512*4096 = 2 MiB, total = 12 MiB;
    // A830 per_wave=1 -> per_sp = 4 MiB, total = 24 MiB; A830 per_wave=0 -> unchanged 2 MiB / 12 MiB.
    uint32_t pf740 = 0, sp740 = 0, pf750 = 0, sp750 = 0, pf830w = 0, sp830w = 0, pf830f = 0, sp830f = 0;
    uint64_t tot740 = 0, tot750 = 0, tot830w = 0, tot830f = 0;
    if (!check(nm_air_compute_pvtmem_layout(NM_AIR_CHIP_ADRENO_740, 512u, 1u, &pf740, &sp740, &tot740) == 1 &&
               nm_air_compute_pvtmem_layout(NM_AIR_CHIP_ADRENO_750, 512u, 1u, &pf750, &sp750, &tot750) == 1 &&
               nm_air_compute_pvtmem_layout(NM_AIR_CHIP_ADRENO_830, 512u, 1u, &pf830w, &sp830w, &tot830w) == 1 &&
               nm_air_compute_pvtmem_layout(NM_AIR_CHIP_ADRENO_830, 512u, 0u, &pf830f, &sp830f, &tot830f) == 1,
               "nm_air_compute_pvtmem_layout valid chips")) return false;
    if (!check(pf740 == 512u && sp740 == 2097152u && tot740 == 12582912ull, "A740 pvtmem 512B layout")) return false;
    if (!check(pf750 == pf740 && sp750 == sp740 && tot750 == tot740, "A750 matches A740 pvtmem layout")) return false;
    if (!check(pf830w == 512u && sp830w == sp740 * 2u && tot830w == tot740 * 2ull,
               "A830 QCTDD10982019 per-wave pvtmem doubled")) return false;
    if (!check(pf830f == 512u && sp830f == sp740 && tot830f == tot740,
               "A830 per-fiber pvtmem not doubled")) return false;
    if (!check(nm_air_compute_pvtmem_layout(NM_AIR_CHIP_ADRENO_830, 0u, 1u, &pf830w, &sp830w, &tot830w) == 1 &&
               pf830w == 0u && sp830w == 0u && tot830w == 0ull,
               "A830 zero pvtmem returns 0")) return false;
    if (!check(nm_air_compute_pvtmem_layout(0xDEADBEEFu, 512u, 1u, &pf830w, &sp830w, &tot830w) == 0,
               "unknown chip pvtmem rejected")) return false;

    // Compiler C ABI create/destroy & revision checks across all 3 chips
    if (!check(std::strstr(nm_air_compiler_revision(), "mesa-6faf5977d56fb4d7b859a6047590e30b2573f811") != nullptr,
               "compiler revision tracks Mesa 6faf5977d56f")) return false;
    for (uint32_t chip : {NM_AIR_CHIP_ADRENO_740, NM_AIR_CHIP_ADRENO_750, NM_AIR_CHIP_ADRENO_830}) {
        NmAirCompiler *c = nullptr;
        if (!check(nm_air_compiler_create(chip, &c) == NM_AIR_OK && c != nullptr,
                   "nm_air_compiler_create succeeds for A740/A750/A830")) return false;
#ifdef NM_AIR_HAS_MESA
        if (!check(nm_air_compiler_has_mesa_backend(c) == 1, "Mesa backend active")) {
            nm_air_compiler_destroy(c);
            return false;
        }
#else
        if (!check(nm_air_compiler_has_mesa_backend(c) == 0, "Zero-Mesa backend honestly inactive")) {
            nm_air_compiler_destroy(c);
            return false;
        }
#endif
        nm_air_compiler_destroy(c);
    }
    {
        NmAirCompiler *bad = nullptr;
        if (!check(nm_air_compiler_create(0x44059999u, &bad) == NM_AIR_ERR_UNSUPPORTED_CHIP && bad == nullptr,
                   "unknown chip rejected by nm_air_compiler_create")) return false;
    }

    // air_cache key isolation across A740 / A750 / A830 for identical request payload
    static const uint8_t kFakeBitcode[16] = {'B', 'C', 0xC0, 0xDE, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    NmAirCompileRequest req{};
    req.bitcode_bytes = kFakeBitcode;
    req.bitcode_size = sizeof(kFakeBitcode);
    req.function_name = "kernel_main";
    req.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS;

    NmAirCacheKey k740{}, k750{}, k830{}, k830_2{};
    if (!check(nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &req, &k740) == NM_AIR_OK &&
               nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_750, &req, &k750) == NM_AIR_OK &&
               nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_830, &req, &k830) == NM_AIR_OK &&
               nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_830, &req, &k830_2) == NM_AIR_OK,
               "nm_air_cache_compute_key succeeds for A740/A750/A830")) return false;
    if (!check(std::memcmp(k830.bytes, k830_2.bytes, NM_AIR_CACHE_KEY_BYTES) == 0,
               "A830 cache key deterministic")) return false;
    if (!check(std::memcmp(k740.bytes, k830.bytes, NM_AIR_CACHE_KEY_BYTES) != 0 &&
               std::memcmp(k750.bytes, k830.bytes, NM_AIR_CACHE_KEY_BYTES) != 0 &&
               std::memcmp(k740.bytes, k750.bytes, NM_AIR_CACHE_KEY_BYTES) != 0,
               "A740/A750/A830 cache keys strictly distinct")) return false;

    std::printf("[PASS] offline_profiles_pvtmem_and_cache_keys (A740=%.*s A750=%.*s A830=%.*s)\n",
                12, k740.hex, 12, k750.hex, 12, k830.hex);
    return true;
}

#ifdef NM_AIR_HAS_MESA

struct ModBuilder {
    AirModule mod;
    ModBuilder() { mod.target_triple = "air64_v28-apple-macosx26.0.0"; }

    uint32_t add_type(AirType t) {
        const uint32_t id = static_cast<uint32_t>(mod.types.size());
        mod.types.push_back(std::move(t));
        return id;
    }
    uint32_t t_void() { AirType t; t.kind = TypeKind::Void; return add_type(t); }
    uint32_t t_int(uint32_t bits) { AirType t; t.kind = TypeKind::Integer; t.bit_width = bits; return add_type(t); }
    uint32_t t_half() { AirType t; t.kind = TypeKind::Half; return add_type(t); }
    uint32_t t_float() { AirType t; t.kind = TypeKind::Float; return add_type(t); }
    uint32_t t_vec(uint32_t elem, uint64_t n) { AirType t; t.kind = TypeKind::Vector; t.elem_type = elem; t.count = n; return add_type(t); }
    uint32_t t_arr(uint32_t elem, uint64_t n) { AirType t; t.kind = TypeKind::Array; t.elem_type = elem; t.count = n; return add_type(t); }
    uint32_t t_ptr(uint32_t elem, uint32_t as = 0) { AirType t; t.kind = TypeKind::Pointer; t.elem_type = elem; t.addr_space = as; return add_type(t); }
    uint32_t t_struct(std::vector<uint32_t> fields, const std::string &name = "") {
        AirType t; t.kind = TypeKind::Struct; t.fields = std::move(fields); t.name = name; return add_type(t);
    }
    uint32_t t_opaque(const std::string &name) { AirType t; t.kind = TypeKind::Opaque; t.name = name; return add_type(t); }
    uint32_t t_fn(uint32_t ret, std::vector<uint32_t> params) {
        AirType t; t.kind = TypeKind::Function; t.elem_type = ret; t.fields = std::move(params); return add_type(t);
    }

    uint32_t add_const_int(uint32_t tid, uint64_t val) {
        AirConstant c; c.kind = ValueKind::ConstInt; c.type_id = tid; c.int_val = val;
        const uint32_t cidx = static_cast<uint32_t>(mod.constants.size());
        mod.constants.push_back(std::move(c));
        const uint32_t vid = static_cast<uint32_t>(mod.values.size());
        mod.values.push_back(AirValueRef{ValueKind::ConstInt, tid, cidx});
        return vid;
    }
    uint32_t add_const_float(uint32_t tid, float fval) {
        uint32_t bits = 0; std::memcpy(&bits, &fval, 4);
        AirConstant c; c.kind = ValueKind::ConstFloat; c.type_id = tid; c.int_val = bits;
        const uint32_t cidx = static_cast<uint32_t>(mod.constants.size());
        mod.constants.push_back(std::move(c));
        const uint32_t vid = static_cast<uint32_t>(mod.values.size());
        mod.values.push_back(AirValueRef{ValueKind::ConstFloat, tid, cidx});
        return vid;
    }
    uint32_t add_const_half_bits(uint32_t tid, uint16_t hbits) {
        AirConstant c; c.kind = ValueKind::ConstFloat; c.type_id = tid; c.int_val = hbits;
        const uint32_t cidx = static_cast<uint32_t>(mod.constants.size());
        mod.constants.push_back(std::move(c));
        const uint32_t vid = static_cast<uint32_t>(mod.values.size());
        mod.values.push_back(AirValueRef{ValueKind::ConstFloat, tid, cidx});
        return vid;
    }
    uint32_t add_const_null(uint32_t tid) {
        AirConstant c; c.kind = ValueKind::ConstNull; c.type_id = tid;
        const uint32_t cidx = static_cast<uint32_t>(mod.constants.size());
        mod.constants.push_back(std::move(c));
        const uint32_t vid = static_cast<uint32_t>(mod.values.size());
        mod.values.push_back(AirValueRef{ValueKind::ConstNull, tid, cidx});
        return vid;
    }
    uint32_t add_const_undef(uint32_t tid) {
        AirConstant c; c.kind = ValueKind::ConstUndef; c.type_id = tid;
        const uint32_t cidx = static_cast<uint32_t>(mod.constants.size());
        mod.constants.push_back(std::move(c));
        const uint32_t vid = static_cast<uint32_t>(mod.values.size());
        mod.values.push_back(AirValueRef{ValueKind::ConstUndef, tid, cidx});
        return vid;
    }
    uint32_t add_const_agg(uint32_t tid, std::vector<uint32_t> elem_vids) {
        AirConstant c; c.kind = ValueKind::ConstAggregate; c.type_id = tid; c.elems = std::move(elem_vids);
        const uint32_t cidx = static_cast<uint32_t>(mod.constants.size());
        mod.constants.push_back(std::move(c));
        const uint32_t vid = static_cast<uint32_t>(mod.values.size());
        mod.values.push_back(AirValueRef{ValueKind::ConstAggregate, tid, cidx});
        return vid;
    }
    uint32_t add_global(const std::string &name, uint32_t val_tid, uint32_t addr_space, uint32_t init_vid_plus1 = 0) {
        const uint32_t p_tid = t_ptr(val_tid, addr_space);
        const uint32_t gidx = static_cast<uint32_t>(mod.globals.size());
        const uint32_t vid = static_cast<uint32_t>(mod.values.size());
        AirGlobalVar gv;
        gv.name = name; gv.value_id = vid; gv.value_type_id = val_tid;
        gv.ptr_type_id = p_tid; gv.addr_space = addr_space;
        gv.is_const = (addr_space == 2); gv.init_val_id = init_vid_plus1;
        mod.globals.push_back(std::move(gv));
        mod.values.push_back(AirValueRef{ValueKind::GlobalVar, p_tid, gidx});
        return vid;
    }
    uint32_t add_func(const std::string &name, uint32_t fn_tid, bool is_decl) {
        const uint32_t p_tid = t_ptr(fn_tid, 0);
        const uint32_t fidx = static_cast<uint32_t>(mod.functions.size());
        const uint32_t vid = static_cast<uint32_t>(mod.values.size());
        AirFunction fn;
        fn.name = name; fn.value_id = vid; fn.func_type_id = fn_tid;
        fn.ptr_type_id = p_tid; fn.is_declaration = is_decl;
        mod.functions.push_back(std::move(fn));
        mod.values.push_back(AirValueRef{ValueKind::Function, p_tid, fidx});
        return fidx;
    }
    void begin_func_body(uint32_t fidx, uint32_t num_blocks) {
        AirFunction &fn = mod.functions[fidx];
        fn.is_declaration = false;
        fn.local_value_base = static_cast<uint32_t>(mod.values.size());
        const auto &params = mod.types[fn.func_type_id].fields;
        for (size_t i = 0; i < params.size(); ++i) {
            const uint32_t vid = fn.local_value_base + static_cast<uint32_t>(fn.local_values.size());
            fn.local_values.push_back(AirValueRef{ValueKind::Argument, params[i], static_cast<uint32_t>(i)});
            fn.inst_locs.push_back({0, 0});
            fn.arg_value_ids.push_back(vid);
            fn.arg_type_ids.push_back(params[i]);
        }
        fn.blocks.resize(num_blocks);
        for (uint32_t bi = 0; bi < num_blocks; ++bi) fn.blocks[bi].index = bi;
    }
    uint32_t emit(uint32_t fidx, uint32_t bb, AirInst inst, bool has_result = true) {
        AirFunction &fn = mod.functions[fidx];
        const uint32_t inst_idx = static_cast<uint32_t>(fn.blocks[bb].insts.size());
        if (has_result) {
            const uint32_t loc_idx = static_cast<uint32_t>(fn.local_values.size());
            const uint32_t vid = fn.local_value_base + loc_idx;
            inst.value_id = vid;
            fn.local_values.push_back(AirValueRef{ValueKind::Instruction, inst.type_id, loc_idx});
            fn.inst_locs.push_back({bb, inst_idx});
        } else {
            inst.value_id = 0;
        }
        fn.blocks[bb].insts.push_back(std::move(inst));
        return fn.blocks[bb].insts.back().value_id;
    }
};

AirArgMeta make_buf_arg(uint32_t idx, uint32_t loc, uint32_t as, uint32_t access = 3,
                        uint32_t buf_sz = 0, uint32_t elem_sz = 4) {
    AirArgMeta a;
    a.arg_index = idx;
    a.kind = AirArgKind::Buffer;
    a.location_index = loc;
    a.has_location_index = true;
    a.address_space = as;
    a.access = access;
    a.type_size = elem_sz;
    a.buffer_size = buf_sz;
    return a;
}

AirArgMeta make_sys_arg(uint32_t idx, AirArgKind kind) {
    AirArgMeta a;
    a.arg_index = idx;
    a.kind = kind;
    return a;
}

struct ChipCompiler {
    uint32_t chip_id = 0;
    struct fd_dev_id dev_id{};
    struct fd_dev_info dev_info{};
    struct ir3_compiler *ir3 = nullptr;

    bool init(uint32_t cid) {
        chip_id = cid;
        dev_id.chip_id = cid;
        dev_info = fd_dev_info(&dev_id);
        if (dev_info.chip == 0) return false;
        const NmAirChipProfile *prof = nm_air_chip_profile_for_chip(cid);
        if (!prof) return false;
        dev_info.props.has_early_preamble = (prof->early_preamble_default != 0u);
        if (prof->preamble_consts_default) {
            dev_info.props.load_shader_consts_via_preamble = true;
        }
        struct ir3_compiler_options opts{};
        opts.disable_cache = true;
        opts.push_ubo_with_preamble = true;
        opts.bindless_fb_read_descriptor = -1;
        opts.bindless_fb_read_slot = -1;
        opts.storage_16bit = dev_info.props.storage_16bit;
        opts.storage_8bit = false;
        opts.uche_trap_base = 0x0001fffffffff000ull;
        ir3 = ir3_compiler_create(nullptr, &dev_id, &dev_info, &opts);
        if (!ir3) return false;
        if (ir3->gen >= 7) {
            ir3->has_predication = false;
            ir3->max_const_geom = 128;
            ir3->max_const_frag = 384;
        }
        return true;
    }

    void destroy() {
        if (ir3) {
            ir3_compiler_destroy(ir3);
            ir3 = nullptr;
        }
    }
};

bool dump_bin_if_requested(const std::string &dump_dir, const char *name, const std::vector<uint8_t> &bytes) {
    if (dump_dir.empty()) return true;
    std::filesystem::create_directories(dump_dir);
    const std::string path = dump_dir + "/" + name;
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    return static_cast<bool>(ofs);
}

bool sha256_nonzero(const uint8_t digest[32]) {
    for (int i = 0; i < 32; ++i) {
        if (digest[i] != 0u) return true;
    }
    return false;
}

// 1. Compute shader: UBO (constant buf 0) + SSBO read (buf 1) + SSBO write (buf 2) + FP16 mad + FP32 ALU
bool test_live_compute_ubo_ssbo_fp16(ChipCompiler &c740, ChipCompiler &c750, ChipCompiler &c830,
                                     const std::string &dump_dir) {
    ModBuilder mb2;
    const uint32_t tv2 = mb2.t_void();
    const uint32_t ti32_2 = mb2.t_int(32);
    const uint32_t tf16_2 = mb2.t_half();
    const uint32_t tf32_2 = mb2.t_float();
    const uint32_t tv4f_2 = mb2.t_vec(tf32_2, 4);
    const uint32_t tp_ubo2 = mb2.t_ptr(tv4f_2, 2);
    const uint32_t tp_in2 = mb2.t_ptr(tf16_2, 1);
    const uint32_t tp_out2 = mb2.t_ptr(tf32_2, 1);
    const uint32_t fn_t2 = mb2.t_fn(tv2, {tp_ubo2, tp_in2, tp_out2, ti32_2});
    const uint32_t fidx2 = mb2.add_func("a830_compute_ubo_ssbo_fp16", fn_t2, false);
    const uint32_t c0 = mb2.add_const_int(ti32_2, 0);
    const uint32_t c1 = mb2.add_const_int(ti32_2, 1);
    const uint32_t h_scale = mb2.add_const_half_bits(tf16_2, 0x3E00u); // 1.5h
    const uint32_t h_add = mb2.add_const_half_bits(tf16_2, 0x3800u);   // 0.5h

    mb2.begin_func_body(fidx2, 1);
    const auto &a = mb2.mod.functions[fidx2].arg_value_ids;
    AirInst uld{}; uld.kind = InstKind::Load; uld.type_id = tv4f_2; uld.operands = {a[0]}; uld.alignment = 16;
    const uint32_t uv = mb2.emit(fidx2, 0, uld);
    AirInst ex0{}; ex0.kind = InstKind::ExtractElement; ex0.type_id = tf32_2; ex0.operands = {uv, c0};
    const uint32_t p_scale = mb2.emit(fidx2, 0, ex0);
    AirInst ex1{}; ex1.kind = InstKind::ExtractElement; ex1.type_id = tf32_2; ex1.operands = {uv, c1};
    const uint32_t p_bias = mb2.emit(fidx2, 0, ex1);

    AirInst gi{}; gi.kind = InstKind::Gep; gi.type_id = tp_in2; gi.aux_type_id = tf16_2; gi.operands = {a[1], a[3]};
    const uint32_t pi = mb2.emit(fidx2, 0, gi);
    AirInst li{}; li.kind = InstKind::Load; li.type_id = tf16_2; li.operands = {pi}; li.alignment = 2;
    const uint32_t hx = mb2.emit(fidx2, 0, li);
    // Native FP16 mul + add -> mad.f16
    AirInst hmul{}; hmul.kind = InstKind::BinOp; hmul.type_id = tf16_2; hmul.opcode = 2; hmul.operands = {hx, h_scale};
    const uint32_t h1 = mb2.emit(fidx2, 0, hmul);
    AirInst hadd{}; hadd.kind = InstKind::BinOp; hadd.type_id = tf16_2; hadd.opcode = 0; hadd.operands = {h1, h_add};
    const uint32_t h2 = mb2.emit(fidx2, 0, hadd);
    // Widen to FP32 and combine with UBO parameters (opcode 7 = FPExt)
    AirInst fpext{}; fpext.kind = InstKind::Cast; fpext.type_id = tf32_2; fpext.opcode = 7; fpext.operands = {h2};
    const uint32_t fx = mb2.emit(fidx2, 0, fpext);
    AirInst fmul{}; fmul.kind = InstKind::BinOp; fmul.type_id = tf32_2; fmul.opcode = 2; fmul.operands = {fx, p_scale};
    const uint32_t f1 = mb2.emit(fidx2, 0, fmul);
    AirInst fadd{}; fadd.kind = InstKind::BinOp; fadd.type_id = tf32_2; fadd.opcode = 0; fadd.operands = {f1, p_bias};
    const uint32_t f2 = mb2.emit(fidx2, 0, fadd);

    AirInst go{}; go.kind = InstKind::Gep; go.type_id = tp_out2; go.aux_type_id = tf32_2; go.operands = {a[2], a[3]};
    const uint32_t po = mb2.emit(fidx2, 0, go);
    AirInst st{}; st.kind = InstKind::Store; st.type_id = tv2; st.operands = {po, f2}; st.alignment = 4;
    mb2.emit(fidx2, 0, st, false);
    AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv2;
    mb2.emit(fidx2, 0, ret, false);

    AirEntryPointMeta ep{};
    ep.stage = AirStage::Compute;
    ep.func_val_id = mb2.mod.functions[fidx2].value_id;
    ep.func_name = "a830_compute_ubo_ssbo_fp16";
    ep.reqd_workgroup_size[0] = 64; ep.reqd_workgroup_size[1] = 1; ep.reqd_workgroup_size[2] = 1;
    ep.inputs = {
        make_buf_arg(0, 0, 2, 1, 16, 16), // constant UBO [[buffer(0)]]
        make_buf_arg(1, 1, 1, 1, 0, 2),   // readonly device half* [[buffer(1)]]
        make_buf_arg(2, 2, 1, 2, 0, 4),   // writeonly device float* [[buffer(2)]]
        make_sys_arg(3, AirArgKind::ThreadPosInGrid),
    };

    LoweringOptions opts{};
    opts.allow_fp16 = true;
    opts.bindless = true;
    opts.capture_disasm = true;

    for (ChipCompiler *cc : {&c740, &c750, &c830}) {
        LoweringResult res = compile_air_entry_to_ir3(cc->ir3, cc->chip_id, mb2.mod, ep, opts);
        if (!check(res.status == NM_AIR_OK, "compute_ubo_ssbo_fp16 compile OK")) {
            std::fprintf(stderr, "  chip=0x%08x st=%d err=%s\n", cc->chip_id, res.status, res.error_detail.c_str());
            return false;
        }
        if (!check(res.ir3_bytes.size() >= 8u && (res.ir3_bytes.size() % 8u) == 0u, "compute IR3 8B aligned")) return false;
        if (!check(res.reflection.chip_id == cc->chip_id, "compute chip_id matches")) return false;
        if (!check(res.reflection.stage == NM_AIR_STAGE_COMPUTE, "compute stage matches")) return false;
        if (!check(res.reflection.constlen_vec4s <= 512u, "compute constlen within 512 vec4s")) return false;
        if (!check(res.reflection.max_waves > 0u, "compute max_waves > 0")) return false;
        if (!check(sha256_nonzero(res.reflection.binary_sha256), "compute sha256 non-zero")) return false;
        if (!check(res.disasm_text.find("end") != std::string::npos, "compute disasm contains end")) return false;
        if (cc->chip_id == NM_AIR_CHIP_ADRENO_830) {
            if (!check((res.reflection.flags & NM_AIR_REFL_DOUBLE_THREADSIZE) == 0u,
                       "A830 compute MUST NOT set DOUBLE_THREADSIZE")) return false;
            if (!check(res.reflection.subgroup_size == 64u, "A830 compute subgroup_size == 64")) return false;
            if (!check(dump_bin_if_requested(dump_dir, "a830_compute_ubo_ssbo_fp16.ir3.bin", res.ir3_bytes),
                       "dump a830_compute_ubo_ssbo_fp16.ir3.bin")) return false;
            std::printf("[PASS] A830 live compute (UBO+SSBO+FP16): bytes=%zu dwords=%u full_r=%u half_r=%u constlen=%u waves=%u subgrp=%u early_pre=%u\n",
                        res.ir3_bytes.size(), res.reflection.sizedwords, res.reflection.full_reg_footprint,
                        res.reflection.half_reg_footprint, res.reflection.constlen_vec4s, res.reflection.max_waves,
                        res.reflection.subgroup_size, (res.reflection.flags & NM_AIR_REFL_EARLY_PREAMBLE) ? 1u : 0u);
        }
    }
    return true;
}

// 2. Graphics VS + FS with UBO, texture2d + inline sampler, derivatives, FS_DESC_SET_1, and VS->FS linkage
bool test_live_vs_fs_texture_sampler_and_link(ChipCompiler &c740, ChipCompiler &c750, ChipCompiler &c830,
                                              const std::string &dump_dir) {
    // Vertex shader: (float4 pos [[attribute(0)]], float2 uv [[attribute(1)]], constant float4 *ubo [[buffer(0)]])
    // -> { float4 pos [[position]], float2 uv [[user(0)]] }
    ModBuilder mb_vs;
    const uint32_t vs_tf32 = mb_vs.t_float();
    const uint32_t vs_tv2f = mb_vs.t_vec(vs_tf32, 2);
    const uint32_t vs_tv4f = mb_vs.t_vec(vs_tf32, 4);
    const uint32_t vs_tpubo = mb_vs.t_ptr(vs_tv4f, 2);
    const uint32_t vs_tret = mb_vs.t_struct({vs_tv4f, vs_tv2f}, "VsOut");
    const uint32_t vs_fn_t = mb_vs.t_fn(vs_tret, {vs_tv4f, vs_tv2f, vs_tpubo});
    const uint32_t vs_fidx = mb_vs.add_func("a830_vs_ubo", vs_fn_t, false);
    const uint32_t vs_undef = mb_vs.add_const_undef(vs_tret);

    mb_vs.begin_func_body(vs_fidx, 1);
    {
        const auto &a = mb_vs.mod.functions[vs_fidx].arg_value_ids;
        AirInst ld{}; ld.kind = InstKind::Load; ld.type_id = vs_tv4f; ld.operands = {a[2]}; ld.alignment = 16;
        const uint32_t u = mb_vs.emit(vs_fidx, 0, ld);
        AirInst mul{}; mul.kind = InstKind::BinOp; mul.type_id = vs_tv4f; mul.opcode = 2; mul.operands = {a[0], u};
        const uint32_t pos_out = mb_vs.emit(vs_fidx, 0, mul);
        AirInst iv0{}; iv0.kind = InstKind::InsertValue; iv0.type_id = vs_tret; iv0.operands = {vs_undef, pos_out}; iv0.indices = {0};
        const uint32_t s0 = mb_vs.emit(vs_fidx, 0, iv0);
        AirInst iv1{}; iv1.kind = InstKind::InsertValue; iv1.type_id = vs_tret; iv1.operands = {s0, a[1]}; iv1.indices = {1};
        const uint32_t s1 = mb_vs.emit(vs_fidx, 0, iv1);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = vs_tret; ret.operands = {s1};
        mb_vs.emit(vs_fidx, 0, ret, false);
    }

    AirEntryPointMeta ep_vs{};
    ep_vs.stage = AirStage::Vertex;
    ep_vs.func_val_id = mb_vs.mod.functions[vs_fidx].value_id;
    ep_vs.func_name = "a830_vs_ubo";
    {
        AirArgMeta a0{}; a0.arg_index = 0; a0.kind = AirArgKind::VertexInput; a0.location_index = 0; a0.has_location_index = true; a0.arg_name = "pos"; a0.type_name = "float4";
        AirArgMeta a1{}; a1.arg_index = 1; a1.kind = AirArgKind::VertexInput; a1.location_index = 1; a1.has_location_index = true; a1.arg_name = "uv"; a1.type_name = "float2";
        AirArgMeta a2 = make_buf_arg(2, 0, 2, 1, 16, 16);
        ep_vs.inputs = {a0, a1, a2};
        AirOutputMeta o0{}; o0.struct_elem_index = 0; o0.kind = AirOutputKind::Position; o0.type_name = "float4";
        AirOutputMeta o1{}; o1.struct_elem_index = 1; o1.kind = AirOutputKind::VertexOutput; o1.stage_io_tag = "user(uv0)"; o1.type_name = "float2";
        ep_vs.outputs = {o0, o1};
    }

    // Fragment shader: texture2d<float> [[texture(0)]] + inline sampler + float2 uv [[user(uv0)]] +
    // constant float4 *tint [[buffer(0)]] + air.sample_texture_2d + air.dfdx.v4f16 -> float4 color [[color(0)]]
    ModBuilder mb_fs;
    const uint32_t ti1 = mb_fs.t_int(1);
    const uint32_t ti8 = mb_fs.t_int(8);
    const uint32_t ti32 = mb_fs.t_int(32);
    const uint32_t ti64 = mb_fs.t_int(64);
    const uint32_t tf16 = mb_fs.t_half();
    const uint32_t tf32 = mb_fs.t_float();
    const uint32_t tv2f = mb_fs.t_vec(tf32, 2);
    const uint32_t tv4f = mb_fs.t_vec(tf32, 4);
    const uint32_t tv4h = mb_fs.t_vec(tf16, 4);
    const uint32_t tv2i = mb_fs.t_vec(ti32, 2);
    const uint32_t ttex_opq = mb_fs.t_opaque("struct._texture_2d_t");
    const uint32_t tsmp_opq = mb_fs.t_opaque("struct._sampler_t");
    const uint32_t tp_tex = mb_fs.t_ptr(ttex_opq, 1);
    const uint32_t tp_smp = mb_fs.t_ptr(tsmp_opq, 2);
    const uint32_t tp_ubo = mb_fs.t_ptr(tv4f, 2);
    const uint32_t tsmp_arr = mb_fs.t_arr(ti64, 2);
    const uint32_t tres = mb_fs.t_struct({tv4f, ti8}, "TexRes");

    const uint32_t cw0 = mb_fs.add_const_int(ti64, 0x007bff0000080049ull);
    const uint32_t cw1 = mb_fs.add_const_int(ti64, 0ull);
    const uint32_t cinit = mb_fs.add_const_agg(tsmp_arr, {cw0, cw1});
    const uint32_t gsmp = mb_fs.add_global("__air_sampler_state", tsmp_arr, 2, cinit + 1u);
    mb_fs.mod.inline_sampler_global_idx[gsmp] = 0u;

    const uint32_t samp_t = mb_fs.t_fn(tres, {tp_tex, tp_smp, tv2f, ti1, tv2i, ti1, tf32, tf32, ti32});
    const uint32_t f_samp = mb_fs.add_func("air.sample_texture_2d.v4f32", samp_t, true);
    const uint32_t f_dfdx = mb_fs.add_func("air.dfdx.v4f16", mb_fs.t_fn(tv4h, {tv4h}), true);
    const uint32_t fs_fn_t = mb_fs.t_fn(tv4f, {tp_tex, tv2f, tp_ubo});
    const uint32_t fs_fidx = mb_fs.add_func("a830_fs_tex_deriv", fs_fn_t, false);

    const uint32_t cfalse = mb_fs.add_const_int(ti1, 0);
    const uint32_t coff0 = mb_fs.add_const_null(tv2i);
    const uint32_t cf0 = mb_fs.add_const_float(tf32, 0.0f);
    const uint32_t cmode0 = mb_fs.add_const_int(ti32, 0);

    mb_fs.begin_func_body(fs_fidx, 1);
    {
        const auto &a = mb_fs.mod.functions[fs_fidx].arg_value_ids;
        AirInst ca{}; ca.kind = InstKind::Call; ca.type_id = tres;
        ca.callee_val_id = mb_fs.mod.functions[f_samp].value_id;
        ca.operands = {a[0], gsmp, a[1], cfalse, coff0, cfalse, cf0, cf0, cmode0};
        const uint32_t tr = mb_fs.emit(fs_fidx, 0, ca);
        AirInst ev{}; ev.kind = InstKind::ExtractValue; ev.type_id = tv4f; ev.operands = {tr}; ev.indices = {0};
        const uint32_t texel = mb_fs.emit(fs_fidx, 0, ev);
        AirInst ld_tint{}; ld_tint.kind = InstKind::Load; ld_tint.type_id = tv4f; ld_tint.operands = {a[2]}; ld_tint.alignment = 16;
        const uint32_t tint = mb_fs.emit(fs_fidx, 0, ld_tint);
        AirInst modulated{}; modulated.kind = InstKind::BinOp; modulated.type_id = tv4f; modulated.opcode = 2; modulated.operands = {texel, tint};
        const uint32_t c0 = mb_fs.emit(fs_fidx, 0, modulated);
        // Exercise FP16 derivative path on Gen8 as well: fptrunc(opcode 6) -> air.dfdx.v4f16 -> fpext(opcode 7) -> add
        AirInst to_h{}; to_h.kind = InstKind::Cast; to_h.type_id = tv4h; to_h.opcode = 6; to_h.operands = {c0};
        const uint32_t h0 = mb_fs.emit(fs_fidx, 0, to_h);
        AirInst cd{}; cd.kind = InstKind::Call; cd.type_id = tv4h;
        cd.callee_val_id = mb_fs.mod.functions[f_dfdx].value_id;
        cd.operands = {h0};
        const uint32_t dh = mb_fs.emit(fs_fidx, 0, cd);
        AirInst to_f{}; to_f.kind = InstKind::Cast; to_f.type_id = tv4f; to_f.opcode = 7; to_f.operands = {dh};
        const uint32_t df = mb_fs.emit(fs_fidx, 0, to_f);
        AirInst sum{}; sum.kind = InstKind::BinOp; sum.type_id = tv4f; sum.opcode = 0; sum.operands = {c0, df};
        const uint32_t out_c = mb_fs.emit(fs_fidx, 0, sum);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv4f; ret.operands = {out_c};
        mb_fs.emit(fs_fidx, 0, ret, false);
    }

    AirEntryPointMeta ep_fs{};
    ep_fs.stage = AirStage::Fragment;
    ep_fs.func_val_id = mb_fs.mod.functions[fs_fidx].value_id;
    ep_fs.func_name = "a830_fs_tex_deriv";
    {
        AirArgMeta a0{}; a0.arg_index = 0; a0.kind = AirArgKind::Texture; a0.location_index = 0; a0.has_location_index = true; a0.tex_dim = 2;
        AirArgMeta a1{}; a1.arg_index = 1; a1.kind = AirArgKind::FragmentInput; a1.stage_io_tag = "user(uv0)"; a1.type_name = "float2";
        AirArgMeta a2 = make_buf_arg(2, 0, 2, 1, 16, 16);
        ep_fs.inputs = {a0, a1, a2};
        AirOutputMeta o0{}; o0.struct_elem_index = 0; o0.kind = AirOutputKind::RenderTarget; o0.rt_index = 0; o0.type_name = "float4";
        ep_fs.outputs = {o0};
    }

    LoweringOptions vs_opts{};
    vs_opts.allow_fp16 = true;
    vs_opts.bindless = true;
    vs_opts.capture_disasm = true;

    LoweringOptions fs_opts = vs_opts;
    fs_opts.fs_desc_set_1 = true;

    for (ChipCompiler *cc : {&c740, &c750, &c830}) {
        LoweringResult vs_res = compile_air_entry_to_ir3(cc->ir3, cc->chip_id, mb_vs.mod, ep_vs, vs_opts);
        if (!check(vs_res.status == NM_AIR_OK && !vs_res.ir3_bytes.empty(), "VS compile OK")) {
            std::fprintf(stderr, "  VS chip=0x%08x st=%d err=%s\n", cc->chip_id, vs_res.status, vs_res.error_detail.c_str());
            return false;
        }
        LoweringResult fs_res = compile_air_entry_to_ir3(cc->ir3, cc->chip_id, mb_fs.mod, ep_fs, fs_opts);
        if (!check(fs_res.status == NM_AIR_OK && !fs_res.ir3_bytes.empty(), "FS compile OK")) {
            std::fprintf(stderr, "  FS chip=0x%08x st=%d err=%s\n", cc->chip_id, fs_res.status, fs_res.error_detail.c_str());
            return false;
        }

        if (!check(vs_res.reflection.vs_pos_regid != NM_AIR_INVALID_REGID, "VS writes position")) return false;
        // Verify VS non-sysval VertexInput slots record float vs integer type in interp_mode
        // so the runtime sets NM_VTX_DST_REGID_FLOAT_CONVERT (VFD USCALED/SSCALED) for float/half inputs.
        {
            uint32_t seen_float_vs_in = 0u;
            for (const auto &in_slot : vs_res.meta.inputs) {
                if (!in_slot.sysval && (in_slot.location == 0u || in_slot.location == 1u)) {
                    if (!check(in_slot.interp_mode == NM_AIR_VS_INPUT_TYPE_FLOAT,
                               "VS float VertexInput slot records NM_AIR_VS_INPUT_TYPE_FLOAT")) return false;
                    seen_float_vs_in |= (1u << in_slot.location);
                }
            }
            if (!check(seen_float_vs_in == 3u, "VS float VertexInput slots 0 and 1 reflected")) return false;
        }
        if (!check(vs_res.reflection.constlen_vec4s <= 128u, "VS constlen <= 128")) return false;
        if (!check(fs_res.reflection.constlen_vec4s <= 384u, "FS constlen <= 384")) return false;
        if (!check((fs_res.reflection.fs_mrt_written_mask & 1u) != 0u, "FS writes RT0")) return false;
        if (!check(fs_res.disasm_text.find("sam") != std::string::npos, "FS emits sam texture op")) return false;
        if (!check(fs_res.disasm_text.find("end") != std::string::npos &&
                   vs_res.disasm_text.find("end") != std::string::npos, "VS/FS disasm contain end")) return false;

        vs_res.reflection.outputs = vs_res.meta.outputs.data();
        vs_res.reflection.output_count = static_cast<uint32_t>(vs_res.meta.outputs.size());
        fs_res.reflection.inputs = fs_res.meta.inputs.data();
        fs_res.reflection.input_count = static_cast<uint32_t>(fs_res.meta.inputs.size());
        NmAirVsFsLinkage lk{};
        if (!check(nm_air_link_vs_fs(&vs_res.reflection, &fs_res.reflection, &lk) == NM_AIR_OK,
                   "nm_air_link_vs_fs succeeds")) return false;
        if (!check(vs_res.reflection.constlen_vec4s + fs_res.reflection.constlen_vec4s <= 512u,
                   "VS+FS combined constlen <= 512")) return false;

        if (cc->chip_id == NM_AIR_CHIP_ADRENO_830) {
            if (!check((vs_res.reflection.flags & NM_AIR_REFL_DOUBLE_THREADSIZE) == 0u &&
                       (fs_res.reflection.flags & NM_AIR_REFL_DOUBLE_THREADSIZE) == 0u,
                       "A830 VS/FS MUST NOT set DOUBLE_THREADSIZE")) return false;
            if (!check(dump_bin_if_requested(dump_dir, "a830_vs_ubo.ir3.bin", vs_res.ir3_bytes) &&
                       dump_bin_if_requested(dump_dir, "a830_fs_tex_deriv.ir3.bin", fs_res.ir3_bytes),
                       "dump A830 VS/FS binaries")) return false;
            std::printf("[PASS] A830 live VS+FS+Link: VS=%zuB(r=%u,cl=%u) FS=%zuB(r=%u,hr=%u,cl=%u,ismp=%zu) stride_vpc=%u nonpos=%u\n",
                        vs_res.ir3_bytes.size(), vs_res.reflection.full_reg_footprint, vs_res.reflection.constlen_vec4s,
                        fs_res.ir3_bytes.size(), fs_res.reflection.full_reg_footprint, fs_res.reflection.half_reg_footprint,
                        fs_res.reflection.constlen_vec4s, fs_res.meta.inline_samplers.size(),
                        lk.stride_in_vpc, lk.num_nonpos_var);
        }
    }

    // Also verify mixed float + integer VS VertexInput attributes emit distinct interp_mode tags
    // (NM_AIR_VS_INPUT_TYPE_FLOAT vs NM_AIR_VS_INPUT_TYPE_INT) on A830.
    {
        ModBuilder mb_vint;
        const uint32_t tf32 = mb_vint.t_float();
        const uint32_t ti32 = mb_vint.t_int(32);
        const uint32_t tv4f = mb_vint.t_vec(tf32, 4);
        const uint32_t tv2i = mb_vint.t_vec(ti32, 2);
        const uint32_t tfn = mb_vint.t_fn(tv4f, {tv4f, tv2i});
        const uint32_t fidx = mb_vint.add_func("a830_vs_mixed_vfd", tfn, false);
        const uint32_t c0 = mb_vint.add_const_int(ti32, 0);
        mb_vint.begin_func_body(fidx, 1);
        const auto &a = mb_vint.mod.functions[fidx].arg_value_ids;
        AirInst ex0{}; ex0.kind = InstKind::ExtractElement; ex0.type_id = ti32; ex0.operands = {a[1], c0};
        const uint32_t ix = mb_vint.emit(fidx, 0, ex0);
        AirInst uitofp{}; uitofp.kind = InstKind::Cast; uitofp.type_id = tf32; uitofp.opcode = 4; uitofp.operands = {ix};
        const uint32_t fx = mb_vint.emit(fidx, 0, uitofp);
        AirInst ins0{}; ins0.kind = InstKind::InsertElement; ins0.type_id = tv4f; ins0.operands = {a[0], fx, c0};
        const uint32_t pos = mb_vint.emit(fidx, 0, ins0);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv4f; ret.operands = {pos};
        mb_vint.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep{};
        ep.stage = AirStage::Vertex;
        ep.func_val_id = mb_vint.mod.functions[fidx].value_id;
        ep.func_name = "a830_vs_mixed_vfd";
        AirArgMeta a0{}; a0.arg_index = 0; a0.kind = AirArgKind::VertexInput; a0.location_index = 0; a0.has_location_index = true; a0.arg_name = "pos"; a0.type_name = "float4";
        AirArgMeta a1{}; a1.arg_index = 1; a1.kind = AirArgKind::VertexInput; a1.location_index = 1; a1.has_location_index = true; a1.arg_name = "ids"; a1.type_name = "uint2";
        ep.inputs = {a0, a1};
        AirOutputMeta o0{}; o0.kind = AirOutputKind::Position; o0.type_name = "float4";
        ep.outputs = {o0};

        LoweringResult r = compile_air_entry_to_ir3(c830.ir3, c830.chip_id, mb_vint.mod, ep, vs_opts);
        if (!check(r.status == NM_AIR_OK, "VS mixed float+int VertexInput compiles OK")) return false;
        uint32_t seen = 0u;
        for (const auto &in_slot : r.meta.inputs) {
            if (!in_slot.sysval && in_slot.location == 0u) {
                if (!check(in_slot.interp_mode == NM_AIR_VS_INPUT_TYPE_FLOAT,
                           "VS mixed slot 0 (float4) -> NM_AIR_VS_INPUT_TYPE_FLOAT")) return false;
                seen |= 1u;
            } else if (!in_slot.sysval && in_slot.location == 1u) {
                if (!check(in_slot.interp_mode == NM_AIR_VS_INPUT_TYPE_INT,
                           "VS mixed slot 1 (uint2) -> NM_AIR_VS_INPUT_TYPE_INT")) return false;
                seen |= 2u;
            }
        }
        if (!check(seen == 3u, "VS mixed float+int VertexInput slots reflected")) return false;
    }
    return true;
}

// 3. Private memory spill (QCTDD10982019 per-wave doubling) + live air_cache round-trip & cross-chip rejection
bool test_live_pvtmem_spill_qctdd10982019_and_cache(ChipCompiler &c740, ChipCompiler &c750, ChipCompiler &c830,
                                                    const std::string &dump_dir) {
    // Compute shader with dynamically indexed [256 x i32] (1024B) local array:
    //   arr[idx0 & 255] = val0;
    //   arr[(idx0 + 1) & 255] = val1;
    //   out[tid] = arr[idx1 & 255] + arr[(idx1 + 1) & 255];
    // Exceeds the 128-element indirect-deref if-else threshold so ir3 allocates hardware pvtmem
    // (>= 1024B) and sets QCTDD10982019 per-wave doubling on Adreno 830.
    ModBuilder mb;
    const uint32_t tv = mb.t_void();
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t tarr = mb.t_arr(ti32, 256);
    const uint32_t tp_arr = mb.t_ptr(tarr, 0);
    const uint32_t tp_loc = mb.t_ptr(ti32, 0);
    const uint32_t tp_dev = mb.t_ptr(ti32, 1);
    const uint32_t fn_t = mb.t_fn(tv, {tp_dev, tp_dev, ti32});
    const uint32_t fidx = mb.add_func("a830_compute_pvtmem_spill", fn_t, false);

    const uint32_t c0 = mb.add_const_int(ti32, 0);
    const uint32_t c1 = mb.add_const_int(ti32, 1);
    const uint32_t c2 = mb.add_const_int(ti32, 2);
    const uint32_t c3 = mb.add_const_int(ti32, 3);
    const uint32_t c4 = mb.add_const_int(ti32, 4);
    const uint32_t cmask = mb.add_const_int(ti32, 255);

    mb.begin_func_body(fidx, 1);
    const auto &a = mb.mod.functions[fidx].arg_value_ids;

    AirInst al{}; al.kind = InstKind::Alloca; al.type_id = tp_arr; al.aux_type_id = tarr; al.operands = {c1}; al.alignment = 4;
    const uint32_t arr = mb.emit(fidx, 0, al);

    // base = tid * 4
    AirInst base_i{}; base_i.kind = InstKind::BinOp; base_i.type_id = ti32; base_i.opcode = 2; base_i.operands = {a[2], c4};
    const uint32_t base = mb.emit(fidx, 0, base_i);

    auto load_in = [&](uint32_t off_const) -> uint32_t {
        AirInst add{}; add.kind = InstKind::BinOp; add.type_id = ti32; add.opcode = 0; add.operands = {base, off_const};
        const uint32_t idx = mb.emit(fidx, 0, add);
        AirInst gp{}; gp.kind = InstKind::Gep; gp.type_id = tp_dev; gp.aux_type_id = ti32; gp.operands = {a[0], idx};
        const uint32_t p = mb.emit(fidx, 0, gp);
        AirInst ld{}; ld.kind = InstKind::Load; ld.type_id = ti32; ld.operands = {p}; ld.alignment = 4;
        return mb.emit(fidx, 0, ld);
    };

    const uint32_t raw_i0 = load_in(c0);
    const uint32_t raw_i1 = load_in(c1);
    const uint32_t val0 = load_in(c2);
    const uint32_t val1 = load_in(c3);

    // opcode 10 = And in LLVM bitcode BinOp (Add=0, Sub=1, Mul=2, ..., And=10, Or=11)
    auto mask_idx = [&](uint32_t v) -> uint32_t {
        AirInst m{}; m.kind = InstKind::BinOp; m.type_id = ti32; m.opcode = 10; m.operands = {v, cmask};
        return mb.emit(fidx, 0, m);
    };
    const uint32_t idx0 = mask_idx(raw_i0);
    AirInst i0p1_i{}; i0p1_i.kind = InstKind::BinOp; i0p1_i.type_id = ti32; i0p1_i.opcode = 0; i0p1_i.operands = {raw_i0, c1};
    const uint32_t idx0b = mask_idx(mb.emit(fidx, 0, i0p1_i));
    const uint32_t idx1 = mask_idx(raw_i1);
    AirInst i1p1_i{}; i1p1_i.kind = InstKind::BinOp; i1p1_i.type_id = ti32; i1p1_i.opcode = 0; i1p1_i.operands = {raw_i1, c1};
    const uint32_t idx1b = mask_idx(mb.emit(fidx, 0, i1p1_i));

    auto arr_ptr = [&](uint32_t idx) -> uint32_t {
        AirInst gp{}; gp.kind = InstKind::Gep; gp.type_id = tp_loc; gp.aux_type_id = tarr; gp.operands = {arr, c0, idx};
        return mb.emit(fidx, 0, gp);
    };

    AirInst st0{}; st0.kind = InstKind::Store; st0.type_id = tv; st0.operands = {arr_ptr(idx0), val0}; st0.alignment = 4;
    mb.emit(fidx, 0, st0, false);
    AirInst st1{}; st1.kind = InstKind::Store; st1.type_id = tv; st1.operands = {arr_ptr(idx0b), val1}; st1.alignment = 4;
    mb.emit(fidx, 0, st1, false);

    AirInst ld0{}; ld0.kind = InstKind::Load; ld0.type_id = ti32; ld0.operands = {arr_ptr(idx1)}; ld0.alignment = 4;
    const uint32_t r0 = mb.emit(fidx, 0, ld0);
    AirInst ld1{}; ld1.kind = InstKind::Load; ld1.type_id = ti32; ld1.operands = {arr_ptr(idx1b)}; ld1.alignment = 4;
    const uint32_t r1 = mb.emit(fidx, 0, ld1);
    AirInst sum{}; sum.kind = InstKind::BinOp; sum.type_id = ti32; sum.opcode = 0; sum.operands = {r0, r1};
    const uint32_t out_v = mb.emit(fidx, 0, sum);

    AirInst gpo{}; gpo.kind = InstKind::Gep; gpo.type_id = tp_dev; gpo.aux_type_id = ti32; gpo.operands = {a[1], a[2]};
    const uint32_t po = mb.emit(fidx, 0, gpo);
    AirInst sto{}; sto.kind = InstKind::Store; sto.type_id = tv; sto.operands = {po, out_v}; sto.alignment = 4;
    mb.emit(fidx, 0, sto, false);
    AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
    mb.emit(fidx, 0, ret, false);

    AirEntryPointMeta ep{};
    ep.stage = AirStage::Compute;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "a830_compute_pvtmem_spill";
    ep.reqd_workgroup_size[0] = 64; ep.reqd_workgroup_size[1] = 1; ep.reqd_workgroup_size[2] = 1;
    ep.inputs = {
        make_buf_arg(0, 0, 1, 1, 0, 4),
        make_buf_arg(1, 1, 1, 2, 0, 4),
        make_sys_arg(2, AirArgKind::ThreadPosInGrid),
    };

    LoweringOptions opts{};
    opts.allow_fp16 = true;
    opts.bindless = true;
    opts.capture_disasm = true;

    LoweringResult r740 = compile_air_entry_to_ir3(c740.ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
    LoweringResult r750 = compile_air_entry_to_ir3(c750.ir3, NM_AIR_CHIP_ADRENO_750, mb.mod, ep, opts);
    LoweringResult r830 = compile_air_entry_to_ir3(c830.ir3, NM_AIR_CHIP_ADRENO_830, mb.mod, ep, opts);

    if (!check(r740.status == NM_AIR_OK && r750.status == NM_AIR_OK && r830.status == NM_AIR_OK,
               "pvtmem spill shader compiles on A740/A750/A830")) {
        std::fprintf(stderr, "  st740=%d st750=%d st830=%d err830=%s\n",
                     r740.status, r750.status, r830.status, r830.error_detail.c_str());
        return false;
    }

    if (!check(r740.reflection.pvtmem_size_bytes >= 512u &&
               r750.reflection.pvtmem_size_bytes >= 512u &&
               r830.reflection.pvtmem_size_bytes >= 512u,
               "pvtmem_size_bytes >= 512 on A740/A750/A830")) {
        std::fprintf(stderr, "  pvtmem: 740=%u 750=%u 830=%u\n",
                     r740.reflection.pvtmem_size_bytes, r750.reflection.pvtmem_size_bytes,
                     r830.reflection.pvtmem_size_bytes);
        return false;
    }

    const bool pw740 = (r740.reflection.flags & NM_AIR_REFL_PVTMEM_PER_WAVE) != 0u;
    const bool pw750 = (r750.reflection.flags & NM_AIR_REFL_PVTMEM_PER_WAVE) != 0u;
    const bool pw830 = (r830.reflection.flags & NM_AIR_REFL_PVTMEM_PER_WAVE) != 0u;
    if (!check(pw740 && pw750 && pw830, "pvtmem_per_wave set on A740/A750/A830")) return false;

    if (!check((r740.reflection.flags & NM_AIR_REFL_PVTMEM_DOUBLE_PER_WAVE) == 0u,
               "A740 does NOT set QCTDD10982019 double-per-wave flag")) return false;
    if (!check((r750.reflection.flags & NM_AIR_REFL_PVTMEM_DOUBLE_PER_WAVE) == 0u,
               "A750 does NOT set QCTDD10982019 double-per-wave flag")) return false;
    if (!check((r830.reflection.flags & NM_AIR_REFL_PVTMEM_DOUBLE_PER_WAVE) != 0u,
               "A830 SETS NM_AIR_REFL_PVTMEM_DOUBLE_PER_WAVE (QCTDD10982019)")) return false;
    if (!check((r830.reflection.flags & NM_AIR_REFL_DOUBLE_THREADSIZE) == 0u,
               "A830 pvtmem shader MUST NOT set DOUBLE_THREADSIZE")) return false;
    if (!check(r830.disasm_text.find("stp") != std::string::npos &&
               r830.disasm_text.find("ldp") != std::string::npos,
               "A830 pvtmem disasm contains stp + ldp")) return false;

    uint32_t pf740 = 0, sp740 = 0, pf830 = 0, sp830 = 0;
    uint64_t tot740 = 0, tot830 = 0;
    if (!check(nm_air_compute_pvtmem_layout(NM_AIR_CHIP_ADRENO_740, r740.reflection.pvtmem_size_bytes, 1u,
                                            &pf740, &sp740, &tot740) == 1 &&
               nm_air_compute_pvtmem_layout(NM_AIR_CHIP_ADRENO_830, r830.reflection.pvtmem_size_bytes, 1u,
                                            &pf830, &sp830, &tot830) == 1,
               "compute pvtmem layout for live compiled sizes")) return false;
    if (!check(r830.reflection.pvtmem_size_bytes == r740.reflection.pvtmem_size_bytes &&
               sp830 == sp740 * 2u && tot830 == tot740 * 2ull,
               "live A830 per-SP and total pvtmem BO bytes are exact 2x A740")) return false;

    if (!check(dump_bin_if_requested(dump_dir, "a830_compute_pvtmem_spill.ir3.bin", r830.ir3_bytes),
               "dump a830_compute_pvtmem_spill.ir3.bin")) return false;

    std::printf("[PASS] A830 live pvtmem spill (QCTDD10982019): raw=%uB per_fiber=%uB per_sp=%uB(2x %uB) total=%lluB(2x %lluB)\n",
                r830.reflection.pvtmem_size_bytes, pf830, sp830, sp740,
                static_cast<unsigned long long>(tot830), static_cast<unsigned long long>(tot740));

    // Verify air_cache persistence preserves A830 chip_id + NM_AIR_REFL_PVTMEM_DOUBLE_PER_WAVE
    // and strictly rejects loading an A830 entry under A740 or A750.
    const std::string cache_dir =
        "/tmp/nm_air_a830_cache_test_" + std::to_string(static_cast<unsigned long>(::getpid()));
    std::filesystem::remove_all(cache_dir);
    std::filesystem::create_directories(cache_dir);

    static const uint8_t kSyntheticBc[16] = {'B', 'C', 0xC0, 0xDE, 'A', '8', '3', '0', 0, 1, 2, 3, 4, 5, 6, 7};
    NmAirCompileRequest creq{};
    creq.bitcode_bytes = kSyntheticBc;
    creq.bitcode_size = sizeof(kSyntheticBc);
    creq.function_name = "a830_compute_pvtmem_spill";
    creq.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS;

    NmAirCacheKey k830{};
    if (!check(nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_830, &creq, &k830) == NM_AIR_OK,
               "compute cache key for live A830 shader")) {
        std::filesystem::remove_all(cache_dir);
        return false;
    }

    NmAirCompiledShader to_store{};
    to_store.ir3_bytes = r830.ir3_bytes.data();
    to_store.ir3_byte_count = r830.ir3_bytes.size();
    to_store.reflection = r830.reflection;
    to_store.reflection.bindings = r830.meta.bindings.empty() ? nullptr : r830.meta.bindings.data();
    to_store.reflection.binding_count = static_cast<uint32_t>(r830.meta.bindings.size());
    to_store.reflection.inputs = r830.meta.inputs.empty() ? nullptr : r830.meta.inputs.data();
    to_store.reflection.input_count = static_cast<uint32_t>(r830.meta.inputs.size());
    to_store.reflection.outputs = r830.meta.outputs.empty() ? nullptr : r830.meta.outputs.data();
    to_store.reflection.output_count = static_cast<uint32_t>(r830.meta.outputs.size());
    to_store.reflection.ubo_ranges = r830.ubo_ranges.empty() ? nullptr : r830.ubo_ranges.data();
    to_store.reflection.ubo_range_count = static_cast<uint32_t>(r830.ubo_ranges.size());
    to_store.reflection.imm_words = r830.imm_words.empty() ? nullptr : r830.imm_words.data();
    to_store.reflection.imm_word_count = static_cast<uint32_t>(r830.imm_words.size());

    if (!check(nm_air_cache_store(cache_dir.c_str(), &k830, &to_store) == NM_AIR_CACHE_STORED,
               "nm_air_cache_store A830 shader")) {
        std::filesystem::remove_all(cache_dir);
        return false;
    }

    NmAirCompiledShader loaded{};
    const NmAirCacheStatus st_hit = nm_air_cache_load(cache_dir.c_str(), NM_AIR_CHIP_ADRENO_830, &k830, &loaded);
    const bool hit_ok = (st_hit == NM_AIR_CACHE_HIT &&
                         loaded.ir3_byte_count == r830.ir3_bytes.size() &&
                         std::memcmp(loaded.ir3_bytes, r830.ir3_bytes.data(), loaded.ir3_byte_count) == 0 &&
                         loaded.reflection.chip_id == NM_AIR_CHIP_ADRENO_830 &&
                         loaded.reflection.pvtmem_size_bytes == r830.reflection.pvtmem_size_bytes &&
                         loaded.reflection.flags == r830.reflection.flags &&
                         (loaded.reflection.flags & NM_AIR_REFL_PVTMEM_DOUBLE_PER_WAVE) != 0u);
    nm_air_shader_free(&loaded);

    NmAirCompiledShader wrong740{}, wrong750{};
    const NmAirCacheStatus st_740 = nm_air_cache_load(cache_dir.c_str(), NM_AIR_CHIP_ADRENO_740, &k830, &wrong740);
    const NmAirCacheStatus st_750 = nm_air_cache_load(cache_dir.c_str(), NM_AIR_CHIP_ADRENO_750, &k830, &wrong750);
    nm_air_shader_free(&wrong740);
    nm_air_shader_free(&wrong750);
    std::filesystem::remove_all(cache_dir);

    if (!check(hit_ok, "A830 air_cache load hit preserves binary + chip_id + QCTDD10982019 flag")) return false;
    if (!check(st_740 == NM_AIR_CACHE_ERR_MISMATCH && st_750 == NM_AIR_CACHE_ERR_MISMATCH,
               "air_cache strictly rejects loading A830 blob under A740 or A750")) return false;

    std::printf("[PASS] A830 air_cache round-trip + cross-chip rejection (A740=%d A750=%d)\n", st_740, st_750);
    return true;
}

bool test_live_float_atomics_cas_lowering(const ChipCompiler &c740,
                                          const ChipCompiler &c750,
                                          const ChipCompiler &c830,
                                          const std::string &dump_dir) {
    // Test Metal 3.0 32-bit atomic_float CAS loop lowering across device (SSBO) and
    // threadgroup (shared) memory for fadd, fsub, fmin, and fmax on A740, A750, and A830.
    ModBuilder mb;
    const uint32_t tv = mb.t_void();
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t tf32 = mb.t_float();
    const uint32_t tp_dev = mb.t_ptr(tf32, 1);
    const uint32_t tp_tg = mb.t_ptr(tf32, 3);

    const uint32_t fn_add_g = mb.add_func("air.atomic.global.add.f.f32", mb.t_fn(tf32, {tp_dev, tf32}), true);
    const uint32_t fn_sub_g = mb.add_func("air.atomic.global.sub.f.f32", mb.t_fn(tf32, {tp_dev, tf32}), true);
    const uint32_t fn_min_g = mb.add_func("air.atomic.global.min.f.f32", mb.t_fn(tf32, {tp_dev, tf32}), true);
    const uint32_t fn_max_g = mb.add_func("air.atomic.global.max.f.f32", mb.t_fn(tf32, {tp_dev, tf32}), true);
    const uint32_t fn_add_l = mb.add_func("air.atomic.local.add.f.f32", mb.t_fn(tf32, {tp_tg, tf32}), true);
    const uint32_t fn_min_l = mb.add_func("air.atomic.local.min.f.f32", mb.t_fn(tf32, {tp_tg, tf32}), true);
    const uint32_t fn_max_l = mb.add_func("air.atomic.local.max.f.f32", mb.t_fn(tf32, {tp_tg, tf32}), true);

    const uint32_t fn_t = mb.t_fn(tv, {tp_dev, tp_dev, tp_tg, ti32});
    const uint32_t fn_id = mb.add_func("a830_atomic_float_cas_cs", fn_t, false);
    const uint32_t c0 = mb.add_const_int(ti32, 0);
    const uint32_t c1 = mb.add_const_int(ti32, 1);
    const uint32_t c2 = mb.add_const_int(ti32, 2);
    const uint32_t c3 = mb.add_const_int(ti32, 3);
    const uint32_t cf15 = mb.add_const_float(tf32, 1.5f);
    const uint32_t cf05 = mb.add_const_float(tf32, 0.5f);

    mb.begin_func_body(fn_id, 1);
    const auto &args = mb.mod.functions[fn_id].arg_value_ids;
    auto gep = [&](uint32_t base, uint32_t idx, uint32_t ptr_t) -> uint32_t {
        AirInst g{};
        g.kind = InstKind::Gep;
        g.type_id = ptr_t;
        g.aux_type_id = tf32;
        g.operands = {base, idx};
        return mb.emit(fn_id, 0, g);
    };
    auto call2 = [&](uint32_t callee_fidx, uint32_t a0, uint32_t a1) -> uint32_t {
        AirInst c{};
        c.kind = InstKind::Call;
        c.type_id = tf32;
        c.callee_val_id = mb.mod.functions[callee_fidx].value_id;
        c.operands = {a0, a1};
        return mb.emit(fn_id, 0, c);
    };

    // Device (SSBO) fadd / fsub / fmin / fmax + Threadgroup (shared) fadd / fmin / fmax
    const uint32_t r0 = call2(fn_add_g, gep(args[0], c0, tp_dev), cf15);
    const uint32_t r1 = call2(fn_sub_g, gep(args[0], c1, tp_dev), cf05);
    const uint32_t r2 = call2(fn_min_g, gep(args[0], c2, tp_dev), cf05);
    const uint32_t r3 = call2(fn_max_g, gep(args[0], c3, tp_dev), cf15);
    const uint32_t t0 = call2(fn_add_l, gep(args[2], c0, tp_tg), cf15);
    const uint32_t t1 = call2(fn_min_l, gep(args[2], c1, tp_tg), cf05);
    const uint32_t t2 = call2(fn_max_l, gep(args[2], c2, tp_tg), cf15);

    // Store returned old values so dead-code elimination keeps every single atomic loop live.
    auto store_out = [&](uint32_t slot, uint32_t val) {
        AirInst st{};
        st.kind = InstKind::Store;
        st.type_id = tv;
        st.operands = {gep(args[1], slot, tp_dev), val};
        st.alignment = 4;
        mb.emit(fn_id, 0, st, false);
    };
    store_out(c0, r0);
    store_out(c1, r1);
    store_out(c2, r2);
    store_out(c3, r3);
    store_out(mb.add_const_int(ti32, 4), t0);
    store_out(mb.add_const_int(ti32, 5), t1);
    store_out(mb.add_const_int(ti32, 6), t2);

    AirInst ret{};
    ret.kind = InstKind::Ret;
    ret.type_id = tv;
    mb.emit(fn_id, 0, ret, false);

    AirEntryPointMeta ep{};
    ep.stage = AirStage::Compute;
    ep.func_val_id = mb.mod.functions[fn_id].value_id;
    ep.func_name = "a830_atomic_float_cas_cs";
    ep.reqd_workgroup_size[0] = 64u;
    ep.reqd_workgroup_size[1] = 1u;
    ep.reqd_workgroup_size[2] = 1u;
    ep.inputs = {
        make_buf_arg(0, 0, 1, 3),
        make_buf_arg(1, 1, 1, 3),
        make_buf_arg(2, 0, 3, 3, 256u, 4u),
        make_sys_arg(3, AirArgKind::ThreadPosInGrid),
    };

    LoweringOptions opts{};
    opts.bindless = true;
    opts.capture_disasm = true;

    LoweringResult r740 = compile_air_entry_to_ir3(c740.ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
    LoweringResult r750 = compile_air_entry_to_ir3(c750.ir3, NM_AIR_CHIP_ADRENO_750, mb.mod, ep, opts);
    LoweringResult r830 = compile_air_entry_to_ir3(c830.ir3, NM_AIR_CHIP_ADRENO_830, mb.mod, ep, opts);

    if (!check(r740.status == NM_AIR_OK && r750.status == NM_AIR_OK && r830.status == NM_AIR_OK,
               "atomic_float fadd/fsub/fmin/fmax (device+threadgroup) compiles on A740/A750/A830")) {
        std::fprintf(stderr, "  st740=%d(%s) st750=%d(%s) st830=%d(%s)\n",
                     r740.status, r740.error_detail.c_str(),
                     r750.status, r750.error_detail.c_str(),
                     r830.status, r830.error_detail.c_str());
        return false;
    }

    // Verify IR3 disassembly emits hardware cmpxchg loops for both SSBO/global and shared memory.
    const bool has_global_cas = (r830.disasm_text.find("atomic.b.cmpxchg") != std::string::npos ||
                                 r830.disasm_text.find("atomic.cmpxchg.g") != std::string::npos);
    const bool has_shared_cas = (r830.disasm_text.find("atomic.cmpxchg") != std::string::npos &&
                                 (r830.disasm_text.find(".l ") != std::string::npos ||
                                  r830.disasm_text.find("cmpxchg.l") != std::string::npos));
    const bool has_fp_alu = (r830.disasm_text.find("add.f") != std::string::npos &&
                             r830.disasm_text.find("cmps.f.lt") != std::string::npos);
    if (!check(has_global_cas && has_shared_cas && has_fp_alu,
               "A830 atomic_float CAS disassembly contains global + local cmpxchg and FP ALU")) {
        std::fprintf(stderr, "  disasm:\n%s\n", r830.disasm_text.c_str());
        return false;
    }
    if (!check(dump_bin_if_requested(dump_dir, "a830_atomic_float_cas.ir3.bin", r830.ir3_bytes),
               "dump a830_atomic_float_cas.ir3.bin")) {
        return false;
    }
    std::printf("[PASS] Metal 3.0 atomic_float CAS lowering (A740=%zuB A750=%zuB A830=%zuB, global+local cmpxchg)\n",
                r740.ir3_bytes.size(), r750.ir3_bytes.size(), r830.ir3_bytes.size());
    return true;
}

#endif // NM_AIR_HAS_MESA

} // namespace

int main(int argc, char **argv) {
    const std::string dump_dir = (argc >= 2 && argv[1] && argv[1][0]) ? std::string(argv[1]) : std::string();
    int failures = 0;

    if (!test_profiles_pvtmem_and_cache_keys_offline()) ++failures;

#ifdef NM_AIR_HAS_MESA
    glsl_type_singleton_init_or_ref();
    ChipCompiler c740{}, c750{}, c830{};
    if (!c740.init(NM_AIR_CHIP_ADRENO_740) ||
        !c750.init(NM_AIR_CHIP_ADRENO_750) ||
        !c830.init(NM_AIR_CHIP_ADRENO_830)) {
        std::fprintf(stderr, "[FAIL] failed to initialize Mesa 6faf5977 ir3_compiler for A740/A750/A830\n");
        c740.destroy(); c750.destroy(); c830.destroy();
        glsl_type_singleton_decref();
        return 1;
    }

    if (!check(c830.ir3->gen == 8u && !c830.ir3->info->props.supports_double_threadsize &&
               c830.ir3->info->props.has_dual_wave_dispatch &&
               FD_QUIRK(c830.ir3->info, QCTDD10982019_double_pvtmem_size),
               "Mesa 6faf5977 A830 ir3_compiler hardware properties & QCTDD10982019 quirk")) {
        ++failures;
    }

    if (!test_live_compute_ubo_ssbo_fp16(c740, c750, c830, dump_dir)) ++failures;
    if (!test_live_vs_fs_texture_sampler_and_link(c740, c750, c830, dump_dir)) ++failures;
    if (!test_live_pvtmem_spill_qctdd10982019_and_cache(c740, c750, c830, dump_dir)) ++failures;
    if (!test_live_float_atomics_cas_lowering(c740, c750, c830, dump_dir)) ++failures;

    c740.destroy();
    c750.destroy();
    c830.destroy();
    glsl_type_singleton_decref();
#endif

    std::printf("test_air_a830_ir3: failures=%d\n", failures);
    return failures == 0 ? 0 : 1;
}
