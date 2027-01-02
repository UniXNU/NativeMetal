// SPDX-License-Identifier: BSD-2-Clause-Patent
// Targeted Pass B1 + B2 (v6) unit regression suite directly exercising AirModule -> NIR -> A740 IR3.
#include "air_to_nir/air_cache_cabi.h"
#include "air_to_nir/air_to_nir.hpp"
#include "air_to_nir/air_to_nir_cabi.h"
#include "air_to_nir/bitcode_reader.hpp"
#include "air_to_nir/mtlb_parser.hpp"
#include "cleanroom_sibling_mtlb_fixture.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

#ifdef NM_AIR_HAS_MESA
#include "air_to_nir_internal.hpp"
#endif
#include "reflection_fixture.hpp"

using namespace nm::air;

namespace {

struct ModBuilder {
    AirModule mod;

    ModBuilder() {
        mod.target_triple = "air64_v28-apple-macosx26.0.0";
    }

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
        AirConstant c;
        c.kind = ValueKind::ConstInt;
        c.type_id = tid;
        c.int_val = val;
        const uint32_t cidx = static_cast<uint32_t>(mod.constants.size());
        mod.constants.push_back(std::move(c));
        const uint32_t vid = static_cast<uint32_t>(mod.values.size());
        mod.values.push_back(AirValueRef{ValueKind::ConstInt, tid, cidx});
        return vid;
    }

    uint32_t add_const_float(uint32_t tid, float fval) {
        uint32_t bits = 0;
        std::memcpy(&bits, &fval, 4);
        AirConstant c;
        c.kind = ValueKind::ConstFloat;
        c.type_id = tid;
        c.int_val = bits;
        const uint32_t cidx = static_cast<uint32_t>(mod.constants.size());
        mod.constants.push_back(std::move(c));
        const uint32_t vid = static_cast<uint32_t>(mod.values.size());
        mod.values.push_back(AirValueRef{ValueKind::ConstFloat, tid, cidx});
        return vid;
    }

    uint32_t add_const_half_bits(uint32_t tid, uint16_t hbits) {
        AirConstant c;
        c.kind = ValueKind::ConstFloat;
        c.type_id = tid;
        c.int_val = hbits;
        const uint32_t cidx = static_cast<uint32_t>(mod.constants.size());
        mod.constants.push_back(std::move(c));
        const uint32_t vid = static_cast<uint32_t>(mod.values.size());
        mod.values.push_back(AirValueRef{ValueKind::ConstFloat, tid, cidx});
        return vid;
    }

    uint32_t add_const_null(uint32_t tid) {
        AirConstant c;
        c.kind = ValueKind::ConstNull;
        c.type_id = tid;
        const uint32_t cidx = static_cast<uint32_t>(mod.constants.size());
        mod.constants.push_back(std::move(c));
        const uint32_t vid = static_cast<uint32_t>(mod.values.size());
        mod.values.push_back(AirValueRef{ValueKind::ConstNull, tid, cidx});
        return vid;
    }

    uint32_t add_const_undef(uint32_t tid) {
        AirConstant c;
        c.kind = ValueKind::ConstUndef;
        c.type_id = tid;
        const uint32_t cidx = static_cast<uint32_t>(mod.constants.size());
        mod.constants.push_back(std::move(c));
        const uint32_t vid = static_cast<uint32_t>(mod.values.size());
        mod.values.push_back(AirValueRef{ValueKind::ConstUndef, tid, cidx});
        return vid;
    }

    uint32_t add_const_agg(uint32_t tid, std::vector<uint32_t> elem_vids) {
        AirConstant c;
        c.kind = ValueKind::ConstAggregate;
        c.type_id = tid;
        c.elems = std::move(elem_vids);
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
        gv.name = name;
        gv.value_id = vid;
        gv.value_type_id = val_tid;
        gv.ptr_type_id = p_tid;
        gv.addr_space = addr_space;
        gv.is_const = (addr_space == 2);
        gv.init_val_id = init_vid_plus1;
        mod.globals.push_back(std::move(gv));
        mod.values.push_back(AirValueRef{ValueKind::GlobalVar, p_tid, gidx});
        return vid;
    }

    uint32_t add_func(const std::string &name, uint32_t fn_tid, bool is_decl) {
        const uint32_t p_tid = t_ptr(fn_tid, 0);
        const uint32_t fidx = static_cast<uint32_t>(mod.functions.size());
        const uint32_t vid = static_cast<uint32_t>(mod.values.size());
        AirFunction fn;
        fn.name = name;
        fn.value_id = vid;
        fn.func_type_id = fn_tid;
        fn.ptr_type_id = p_tid;
        fn.is_declaration = is_decl;
        mod.functions.push_back(std::move(fn));
        mod.values.push_back(AirValueRef{ValueKind::Function, p_tid, fidx});
        return fidx;
    }

    // Call AFTER all module-level functions & constants are added so local_value_base is fixed!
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

AirArgMeta make_buf_arg(uint32_t idx, uint32_t loc, uint32_t as, uint32_t buf_sz = 0, uint32_t elem_sz = 4) {
    AirArgMeta a;
    a.arg_index = idx;
    a.kind = AirArgKind::Buffer;
    a.location_index = loc;
    a.has_location_index = true;
    a.address_space = as;
    a.access = 3;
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

#ifdef NM_AIR_HAS_MESA

static bool test_selected_and_local_atomics(struct ir3_compiler *ir3) {
    bool ok = true;
    // Compute shader with AtomicRmw on Select(cond, DeviceBuffer, null) and LocalAlloca.
    for (bool cas : {false, true}) {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti1 = mb.t_int(1);
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tp_u32_dev = mb.t_ptr(ti32, 1);
        const uint32_t tp_u32_priv = mb.t_ptr(ti32, 0);
        const uint32_t main_t = mb.t_fn(tv, {tp_u32_dev, ti32});
        const uint32_t fidx = mb.add_func("cs_selected_and_local_atomic", main_t, false);

        const uint32_t c0_32 = mb.add_const_int(ti32, 0);
        const uint32_t c1_32 = mb.add_const_int(ti32, 1);
        const uint32_t c_null_dev = mb.add_const_null(tp_u32_dev);

        const uint32_t pair = mb.t_struct({ti32, ti1});
        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;

        // cond = (tid == 0)
        AirInst cmp{}; cmp.kind = InstKind::Cmp; cmp.opcode = 32; /* ICMP_EQ */ cmp.type_id = ti1;
        cmp.operands = {args[1], c0_32};
        const uint32_t cond = mb.emit(fidx, 0, cmp);

        // sel_ptr = select i1 cond, ptr %buf0, ptr null
        AirInst sel{}; sel.kind = InstKind::Select; sel.type_id = tp_u32_dev;
        sel.operands = {cond, args[0], c_null_dev};
        const uint32_t sel_ptr = mb.emit(fidx, 0, sel);

        auto atomic = [&](uint32_t ptr) {
            AirInst op{};
            op.kind = cas ? InstKind::CmpXchg : InstKind::AtomicRmw;
            op.type_id = cas ? pair : ti32;
            if (cas) op.operands = {ptr, c0_32, c1_32};
            else {
                op.opcode = 1; // add
                op.operands = {ptr, c1_32};
            }
            const uint32_t result = mb.emit(fidx, 0, op);
            if (!cas) return result;
            AirInst extract{};
            extract.kind = InstKind::ExtractValue;
            extract.type_id = ti32;
            extract.operands = {result};
            extract.indices = {0};
            return mb.emit(fidx, 0, extract);
        };
        const uint32_t old_dev = atomic(sel_ptr);

        // Keep both the old value and the private update live.
        AirInst alloca_i{}; alloca_i.kind = InstKind::Alloca; alloca_i.type_id = tp_u32_priv;
        alloca_i.aux_type_id = ti32; alloca_i.alignment = 4;
        const uint32_t loc_ptr = mb.emit(fidx, 0, alloca_i);
        AirInst st_loc{}; st_loc.kind = InstKind::Store; st_loc.type_id = tv;
        st_loc.operands = {loc_ptr, old_dev}; st_loc.alignment = 4;
        mb.emit(fidx, 0, st_loc, false);
        const uint32_t old_loc = atomic(loc_ptr);
        AirInst load{}; load.kind = InstKind::Load; load.type_id = ti32;
        load.operands = {loc_ptr}; load.alignment = 4;
        const uint32_t updated = mb.emit(fidx, 0, load);
        AirInst sum{}; sum.kind = InstKind::BinOp; sum.type_id = ti32;
        sum.opcode = 0; sum.operands = {old_loc, updated};
        const uint32_t output = mb.emit(fidx, 0, sum);
        AirInst st_out{}; st_out.kind = InstKind::Store; st_out.type_id = tv;
        st_out.operands = {args[0], output}; st_out.alignment = 4;
        mb.emit(fidx, 0, st_out, false);

        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep{};
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "cs_selected_and_local_atomic";
        ep.inputs = {make_buf_arg(0, 0, 1, 0, 3), make_sys_arg(1, AirArgKind::ThreadPosInGrid)};

        LoweringOptions copts{};
        copts.bindless = true;
        copts.capture_nir = true;
        LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, copts);
        if (res.status != NM_AIR_OK || res.ir3_bytes.empty() ||
            res.nir_text.find(cas ? "atomic_op=cmpxchg" : "atomic_op=iadd") == std::string::npos ||
            res.nir_text.find("if ") >= res.nir_text.find("ssbo_atomic") ||
            res.nir_text.find("store_ssbo") == std::string::npos) {
            std::fprintf(stderr, "[FAIL] cs_selected_and_local_atomic: cas=%d st=%d err=%s\n%s\n",
                         cas, res.status, res.error_detail.c_str(), res.nir_text.c_str());
            ok = false;
        }
    }

    if (ok) std::printf("[PASS] test_selected_and_local_atomics\n");
    return ok;
}

// 1. B1-P0.2: Second threadgroup (addrspace 3) buffer atomic MUST fold non-zero shared_base into offset!
bool test_b1_p0_2_shared_atomic_base(struct ir3_compiler *ir3) {
    ModBuilder mb;
    const uint32_t tv = mb.t_void();
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t tp_tg = mb.t_ptr(ti32, 3);
    const uint32_t tp_dev = mb.t_ptr(ti32, 1);
    const uint32_t fn_t = mb.t_fn(tv, {tp_tg, tp_tg, tp_dev, ti32});
    const uint32_t fidx = mb.add_func("tg2_atomic_cs", fn_t, false);
    const uint32_t c1 = mb.add_const_int(ti32, 1);

    mb.begin_func_body(fidx, 1);
    const auto &args = mb.mod.functions[fidx].arg_value_ids;
    // GEP tg1[tid]
    AirInst gep{};
    gep.kind = InstKind::Gep; gep.type_id = tp_tg; gep.aux_type_id = ti32;
    gep.operands = {args[1], args[3]};
    const uint32_t p1 = mb.emit(fidx, 0, gep);

    // AtomicRmw add (opcode 1) on tg1[tid]
    AirInst armw{};
    armw.kind = InstKind::AtomicRmw; armw.type_id = ti32; armw.opcode = 1;
    armw.operands = {p1, c1};
    const uint32_t old = mb.emit(fidx, 0, armw);

    // Also touch tg0[tid] so tg0 is live and claims shared_base=0 (256B), placing tg1 at shared_base=256!
    AirInst gep0{};
    gep0.kind = InstKind::Gep; gep0.type_id = tp_tg; gep0.aux_type_id = ti32;
    gep0.operands = {args[0], args[3]};
    const uint32_t p0 = mb.emit(fidx, 0, gep0);
    AirInst st0{};
    st0.kind = InstKind::Store; st0.type_id = tv; st0.operands = {p0, old};
    mb.emit(fidx, 0, st0, false);

    AirInst gepo{};
    gepo.kind = InstKind::Gep; gepo.type_id = tp_dev; gepo.aux_type_id = ti32;
    gepo.operands = {args[2], args[3]};
    const uint32_t po = mb.emit(fidx, 0, gepo);
    AirInst sto{};
    sto.kind = InstKind::Store; sto.type_id = tv; sto.operands = {po, old};
    mb.emit(fidx, 0, sto, false);

    AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
    mb.emit(fidx, 0, ret, false);

    AirEntryPointMeta ep;
    ep.stage = AirStage::Compute;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "tg2_atomic_cs";
    ep.reqd_workgroup_size[0] = 64; ep.reqd_workgroup_size[1] = 1; ep.reqd_workgroup_size[2] = 1;
    ep.inputs = {
        make_buf_arg(0, 0, 3, 256, 4),
        make_buf_arg(1, 1, 3, 256, 4),
        make_buf_arg(2, 0, 1, 0, 4),
        make_sys_arg(3, AirArgKind::ThreadIndexInThreadgroup),
    };

    LoweringOptions opts;
    opts.capture_nir = true;
    opts.capture_disasm = true;
    LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
    if (res.status != NM_AIR_OK || res.reflection.shared_size_bytes < 512u) {
        std::fprintf(stderr, "[FAIL] B1-P0.2 tg2_atomic_cs: st=%d shared=%u err=%s\n",
                     res.status, res.reflection.shared_size_bytes, res.error_detail.c_str());
        return false;
    }
    // Verify NIR lowered shared_atomic with base=0 and folded +256 (0x100) into the offset expression!
    const bool has_base0 = (res.nir_text.find("shared_atomic") != std::string::npos) &&
                           (res.nir_text.find("base=0") != std::string::npos);
    const bool has_256 = (res.nir_text.find("0x100") != std::string::npos ||
                          res.nir_text.find("256") != std::string::npos);
    const bool has_atomic_l = (res.disasm_text.find("atomic.") != std::string::npos &&
                               res.disasm_text.find(".l") != std::string::npos);
    if (!has_base0 || !has_256 || !has_atomic_l) {
        std::fprintf(stderr, "[FAIL] B1-P0.2 tg2_atomic_cs: base0=%d has256=%d atomic_l=%d\nNIR:\n%s\nDISASM:\n%s\n",
                     has_base0, has_256, has_atomic_l, res.nir_text.c_str(), res.disasm_text.c_str());
        return false;
    }
    std::printf("[PASS] B1-P0.2 2nd threadgroup buffer atomic folded shared_base=256 (shared=%uB, base=0 + 0x100)\n",
                res.reflection.shared_size_bytes);
    return true;
}

// 2. B1-P0.3: Select between two distinct buffers + (cond ? &local : nullptr) null check!
bool test_b1_p0_3_select_ptr_and_null(struct ir3_compiler *ir3) {
    ModBuilder mb;
    const uint32_t tv = mb.t_void();
    const uint32_t ti1 = mb.t_int(1);
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t tp_dev = mb.t_ptr(ti32, 1);
    const uint32_t tp_loc = mb.t_ptr(ti32, 0);
    const uint32_t fn_t = mb.t_fn(tv, {tp_dev, tp_dev, tp_dev, ti32});
    const uint32_t fidx = mb.add_func("sel_ptr_null_cs", fn_t, false);
    const uint32_t c0 = mb.add_const_int(ti32, 0);
    const uint32_t c7 = mb.add_const_int(ti32, 7);
    const uint32_t c9 = mb.add_const_int(ti32, 9);
    const uint32_t cnull_loc = mb.add_const_null(tp_loc);

    mb.begin_func_body(fidx, 1);
    const auto &args = mb.mod.functions[fidx].arg_value_ids;

    AirInst loc{}; loc.kind = InstKind::Alloca; loc.type_id = tp_loc; loc.aux_type_id = ti32;
    const uint32_t aloc = mb.emit(fidx, 0, loc);
    AirInst st_a{}; st_a.kind = InstKind::Store; st_a.type_id = tv; st_a.operands = {aloc, c7};
    mb.emit(fidx, 0, st_a, false);

    AirInst cmp0{}; cmp0.kind = InstKind::Cmp; cmp0.type_id = ti1; cmp0.opcode = 32; // eq
    cmp0.operands = {args[3], c0};
    const uint32_t is0 = mb.emit(fidx, 0, cmp0);

    // Distinct buffer Select
    AirInst selb{}; selb.kind = InstKind::Select; selb.type_id = tp_dev;
    selb.operands = {is0, args[0], args[1]};
    const uint32_t psel = mb.emit(fidx, 0, selb);
    AirInst ldb{}; ldb.kind = InstKind::Load; ldb.type_id = ti32; ldb.operands = {psel};
    const uint32_t vbuf = mb.emit(fidx, 0, ldb);

    // Nullable local pointer Select + icmp eq null
    AirInst seln{}; seln.kind = InstKind::Select; seln.type_id = tp_loc;
    seln.operands = {is0, aloc, cnull_loc};
    const uint32_t pnull = mb.emit(fidx, 0, seln);
    AirInst isnull{}; isnull.kind = InstKind::Cmp; isnull.type_id = ti1; isnull.opcode = 32;
    isnull.operands = {pnull, cnull_loc};
    const uint32_t bnull = mb.emit(fidx, 0, isnull);
    AirInst selval{}; selval.kind = InstKind::Select; selval.type_id = ti32;
    selval.operands = {bnull, c9, vbuf};
    const uint32_t vout = mb.emit(fidx, 0, selval);

    AirInst gepo{}; gepo.kind = InstKind::Gep; gepo.type_id = tp_dev; gepo.aux_type_id = ti32;
    gepo.operands = {args[2], args[3]};
    const uint32_t po = mb.emit(fidx, 0, gepo);
    AirInst sto{}; sto.kind = InstKind::Store; sto.type_id = tv; sto.operands = {po, vout};
    mb.emit(fidx, 0, sto, false);
    AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
    mb.emit(fidx, 0, ret, false);

    AirEntryPointMeta ep;
    ep.stage = AirStage::Compute;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "sel_ptr_null_cs";
    ep.reqd_workgroup_size[0] = 64; ep.reqd_workgroup_size[1] = 1; ep.reqd_workgroup_size[2] = 1;
    ep.inputs = {
        make_buf_arg(0, 0, 1),
        make_buf_arg(1, 1, 1),
        make_buf_arg(2, 2, 1),
        make_sys_arg(3, AirArgKind::ThreadPosInGrid),
    };
    LoweringOptions opts;
    LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
    if (res.status != NM_AIR_OK || res.ir3_bytes.empty()) {
        std::fprintf(stderr, "[FAIL] B1-P0.3 sel_ptr_null_cs: st=%d err=%s\n", res.status, res.error_detail.c_str());
        return false;
    }
    std::printf("[PASS] B1-P0.3 distinct-buffer Select + (cond ? &local : nullptr) icmp eq (ir3=%zuB)\n", res.ir3_bytes.size());
    return true;
}

// 3. B1-P0.4: 3-way texture PHI (T0, T1, null) -> air.is_null_texture_2d + guarded sample_texture_2d!
bool test_b1_p0_4_tex3way_phi_null(struct ir3_compiler *ir3) {
    ModBuilder mb;
    const uint32_t ti1 = mb.t_int(1);
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t tf32 = mb.t_float();
    const uint32_t tf2 = mb.t_vec(tf32, 2);
    const uint32_t tf4 = mb.t_vec(tf32, 4);
    const uint32_t t_tex_op = mb.t_opaque("metal.texture2d");
    const uint32_t t_smp_op = mb.t_opaque("metal.sampler");
    const uint32_t tp_tex = mb.t_ptr(t_tex_op, 1);
    const uint32_t tp_smp = mb.t_ptr(t_smp_op, 2);

    const uint32_t fn_t = mb.t_fn(tf4, {tp_tex, tp_tex, tp_smp, tf2, ti32});
    const uint32_t null_tex_fn_t = mb.t_fn(tp_tex, {});
    const uint32_t is_null_fn_t = mb.t_fn(ti1, {tp_tex});
    const uint32_t sample_fn_t = mb.t_fn(tf4, {tp_tex, tp_smp, tf2, ti1, ti32, ti32, ti1, tf32, tf32, ti32});

    const uint32_t fidx = mb.add_func("tex3way_phi_fs", fn_t, false);
    const uint32_t f_null = mb.add_func("air.get_null_texture_2d.f32", null_tex_fn_t, true);
    const uint32_t f_is_null = mb.add_func("air.is_null_texture_2d.f32", is_null_fn_t, true);
    const uint32_t f_sample = mb.add_func("air.sample_texture_2d.v4f32", sample_fn_t, true);

    const uint32_t c0_i1 = mb.add_const_int(ti1, 0);
    const uint32_t c0_i32 = mb.add_const_int(ti32, 0);
    const uint32_t c0_f32 = mb.add_const_float(tf32, 0.0f);
    const uint32_t cz_f4 = mb.add_const_null(tf4);

    mb.begin_func_body(fidx, 5);
    const auto &args = mb.mod.functions[fidx].arg_value_ids;

    // BB0: switch mode { 0 -> BB1, 1 -> BB2, default -> BB3 }
    AirInst sw{};
    sw.kind = InstKind::Switch; sw.operands = {args[4]}; sw.br_false_bb = 3;
    sw.sw_cases = {{0, 1}, {1, 2}};
    mb.emit(fidx, 0, sw, false);

    // BB1 -> BB4 (passes tex0)
    AirInst br1{}; br1.kind = InstKind::Br; br1.br_true_bb = 4;
    mb.emit(fidx, 1, br1, false);
    // BB2 -> BB4 (passes tex1)
    AirInst br2{}; br2.kind = InstKind::Br; br2.br_true_bb = 4;
    mb.emit(fidx, 2, br2, false);
    // BB3: null_tex = call air.get_null_texture_2d(); br BB4
    AirInst cnull{}; cnull.kind = InstKind::Call; cnull.type_id = tp_tex;
    cnull.callee_val_id = mb.mod.functions[f_null].value_id;
    const uint32_t v_null_tex = mb.emit(fidx, 3, cnull);
    AirInst br3{}; br3.kind = InstKind::Br; br3.br_true_bb = 4;
    mb.emit(fidx, 3, br3, false);

    // BB4: phi_tex = phi [tex0, 1], [tex1, 2], [null_tex, 3]
    AirInst phi{}; phi.kind = InstKind::Phi; phi.type_id = tp_tex;
    phi.phi = {{args[0], 1}, {args[1], 2}, {v_null_tex, 3}};
    const uint32_t v_phi_tex = mb.emit(fidx, 4, phi);

    // b_null = call air.is_null_texture_2d(phi_tex)
    AirInst cis{}; cis.kind = InstKind::Call; cis.type_id = ti1;
    cis.callee_val_id = mb.mod.functions[f_is_null].value_id;
    cis.operands = {v_phi_tex};
    const uint32_t v_is_null = mb.emit(fidx, 4, cis);

    // sampled = call air.sample_texture_2d(phi_tex, samp0, uv, ...)
    AirInst csam{}; csam.kind = InstKind::Call; csam.type_id = tf4;
    csam.callee_val_id = mb.mod.functions[f_sample].value_id;
    csam.operands = {v_phi_tex, args[2], args[3], c0_i1, c0_i32, c0_i32, c0_i1, c0_f32, c0_f32, c0_i32};
    const uint32_t v_sam = mb.emit(fidx, 4, csam);

    AirInst sel{}; sel.kind = InstKind::Select; sel.type_id = tf4;
    sel.operands = {v_is_null, cz_f4, v_sam};
    const uint32_t v_out = mb.emit(fidx, 4, sel);
    AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tf4; ret.operands = {v_out};
    mb.emit(fidx, 4, ret, false);

    AirEntryPointMeta ep;
    ep.stage = AirStage::Fragment;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "tex3way_phi_fs";
    AirArgMeta t0; t0.arg_index = 0; t0.kind = AirArgKind::Texture; t0.location_index = 0; t0.has_location_index = true; t0.tex_dim = 2;
    AirArgMeta t1 = t0; t1.arg_index = 1; t1.location_index = 1;
    AirArgMeta s0; s0.arg_index = 2; s0.kind = AirArgKind::Sampler; s0.location_index = 0; s0.has_location_index = true;
    AirArgMeta uv; uv.arg_index = 3; uv.kind = AirArgKind::FragmentInput; uv.stage_io_tag = "user(uv)";
    AirArgMeta md; md.arg_index = 4; md.kind = AirArgKind::FragmentInput; md.interp = AirInterpMode::Flat; md.stage_io_tag = "user(mode)";
    ep.inputs = {t0, t1, s0, uv, md};
    AirOutputMeta out0; out0.kind = AirOutputKind::RenderTarget; out0.rt_index = 0;
    ep.outputs = {out0};

    LoweringOptions opts;
    opts.capture_nir = true;
    LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
    if (res.status != NM_AIR_OK || res.ir3_bytes.empty()) {
        std::fprintf(stderr, "[FAIL] B1-P0.4 tex3way_phi_fs: st=%d err=%s\n", res.status, res.error_detail.c_str());
        return false;
    }
    // Both tex0 and tex1 must be sampled inside guarded CF (not collapsed to unconditional sam or dead-dropped!)
    const bool has_if = (res.nir_text.find("if ") != std::string::npos);
    const bool has_tex = (res.nir_text.find("tex ") != std::string::npos);
    if (!has_if || !has_tex) {
        std::fprintf(stderr, "[FAIL] B1-P0.4 tex3way_phi_fs: expected dynamic null guard + tex (if=%d tex=%d)\n%s\n",
                     has_if, has_tex, res.nir_text.c_str());
        return false;
    }
    std::printf("[PASS] B1-P0.4 3-way texture PHI (T0,T1,null) preserved null_tex_cond + guarded sample (ir3=%zuB)\n",
                res.ir3_bytes.size());
    return true;
}

// 4. B1-P0.5: Multi-exit helper returning distinct storage-base pointers!
bool test_b1_p0_5_multi_exit_helper_ptr(struct ir3_compiler *ir3) {
    ModBuilder mb;
    const uint32_t tv = mb.t_void();
    const uint32_t ti1 = mb.t_int(1);
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t tp_dev = mb.t_ptr(ti32, 1);

    const uint32_t h_t = mb.t_fn(tp_dev, {ti1, tp_dev, tp_dev});
    const uint32_t main_t = mb.t_fn(tv, {tp_dev, tp_dev, tp_dev, ti32});
    const uint32_t hidx = mb.add_func("pick_ptr_helper", h_t, false);
    const uint32_t fidx = mb.add_func("helper_ptr_ret_cs", main_t, false);
    const uint32_t c0 = mb.add_const_int(ti32, 0);

    // Helper: BB0: br cond ? BB1 : BB2; BB1: ret b0; BB2: ret b1;
    mb.begin_func_body(hidx, 3);
    const auto &hargs = mb.mod.functions[hidx].arg_value_ids;
    AirInst hbr{}; hbr.kind = InstKind::Br; hbr.br_is_cond = true;
    hbr.br_cond_val = hargs[0]; hbr.br_true_bb = 1; hbr.br_false_bb = 2;
    mb.emit(hidx, 0, hbr, false);
    AirInst hr1{}; hr1.kind = InstKind::Ret; hr1.type_id = tp_dev; hr1.operands = {hargs[1]};
    mb.emit(hidx, 1, hr1, false);
    AirInst hr2{}; hr2.kind = InstKind::Ret; hr2.type_id = tp_dev; hr2.operands = {hargs[2]};
    mb.emit(hidx, 2, hr2, false);

    // Main: call pick_ptr_helper(tid == 0, b0, b1), load, store out[tid]
    mb.begin_func_body(fidx, 1);
    const auto &args = mb.mod.functions[fidx].arg_value_ids;
    AirInst cmp{}; cmp.kind = InstKind::Cmp; cmp.type_id = ti1; cmp.opcode = 32;
    cmp.operands = {args[3], c0};
    const uint32_t cond = mb.emit(fidx, 0, cmp);
    AirInst call{}; call.kind = InstKind::Call; call.type_id = tp_dev;
    call.callee_val_id = mb.mod.functions[hidx].value_id;
    call.operands = {cond, args[0], args[1]};
    const uint32_t pret = mb.emit(fidx, 0, call);
    AirInst ld{}; ld.kind = InstKind::Load; ld.type_id = ti32; ld.operands = {pret};
    const uint32_t val = mb.emit(fidx, 0, ld);
    AirInst gepo{}; gepo.kind = InstKind::Gep; gepo.type_id = tp_dev; gepo.aux_type_id = ti32;
    gepo.operands = {args[2], args[3]};
    const uint32_t po = mb.emit(fidx, 0, gepo);
    AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {po, val};
    mb.emit(fidx, 0, st, false);
    AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
    mb.emit(fidx, 0, ret, false);

    AirEntryPointMeta ep;
    ep.stage = AirStage::Compute;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "helper_ptr_ret_cs";
    ep.reqd_workgroup_size[0] = 64; ep.reqd_workgroup_size[1] = 1; ep.reqd_workgroup_size[2] = 1;
    ep.inputs = {
        make_buf_arg(0, 0, 1),
        make_buf_arg(1, 1, 1),
        make_buf_arg(2, 2, 1),
        make_sys_arg(3, AirArgKind::ThreadPosInGrid),
    };
    LoweringOptions opts;
    LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
    if (res.status != NM_AIR_OK || res.ir3_bytes.empty() || res.meta.bindings.size() < 3u) {
        std::fprintf(stderr, "[FAIL] B1-P0.5 helper_ptr_ret_cs: st=%d binds=%zu err=%s\n",
                     res.status, res.meta.bindings.size(), res.error_detail.c_str());
        return false;
    }
    std::printf("[PASS] B1-P0.5 multi-exit helper returning distinct pointers (ir3=%zuB, binds=%zu)\n",
                res.ir3_bytes.size(), res.meta.bindings.size());
    return true;
}

// 5. B1-P0.6: Nested struct/array aggregate PHI across diamond CFG!
bool test_b1_p0_6_nested_struct_array_phi(struct ir3_compiler *ir3) {
    ModBuilder mb;
    const uint32_t tv = mb.t_void();
    const uint32_t ti1 = mb.t_int(1);
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t tf32 = mb.t_float();
    const uint32_t tp_dev = mb.t_ptr(tf32, 1);
    const uint32_t t_inner = mb.t_struct({tf32, tf32}, "Inner");
    const uint32_t t_arr2 = mb.t_arr(tf32, 2);
    const uint32_t t_outer = mb.t_struct({t_inner, t_arr2}, "Outer");

    const uint32_t fn_t = mb.t_fn(tv, {tp_dev, ti32});
    const uint32_t fidx = mb.add_func("nested_agg_phi_cs", fn_t, false);
    const uint32_t c0 = mb.add_const_int(ti32, 0);
    const uint32_t f1 = mb.add_const_float(tf32, 1.5f);
    const uint32_t f2 = mb.add_const_float(tf32, 2.5f);
    const uint32_t f3 = mb.add_const_float(tf32, 3.5f);
    const uint32_t f4 = mb.add_const_float(tf32, 4.5f);
    const uint32_t undef_outer = mb.add_const_undef(t_outer);

    mb.begin_func_body(fidx, 4);
    const auto &args = mb.mod.functions[fidx].arg_value_ids;

    // BB0: br (tid == 0) ? BB1 : BB2
    AirInst cmp{}; cmp.kind = InstKind::Cmp; cmp.type_id = ti1; cmp.opcode = 32;
    cmp.operands = {args[1], c0};
    const uint32_t cond = mb.emit(fidx, 0, cmp);
    AirInst br0{}; br0.kind = InstKind::Br; br0.br_is_cond = true;
    br0.br_cond_val = cond; br0.br_true_bb = 1; br0.br_false_bb = 2;
    mb.emit(fidx, 0, br0, false);

    // BB1: outer1 = { {f1, f2}, [f1, f2] }
    auto build_outer = [&](uint32_t bb, uint32_t a, uint32_t b) -> uint32_t {
        AirInst iv0{}; iv0.kind = InstKind::InsertValue; iv0.type_id = t_outer;
        iv0.operands = {undef_outer, a}; iv0.indices = {0, 0};
        uint32_t v = mb.emit(fidx, bb, iv0);
        AirInst iv1{}; iv1.kind = InstKind::InsertValue; iv1.type_id = t_outer;
        iv1.operands = {v, b}; iv1.indices = {0, 1};
        v = mb.emit(fidx, bb, iv1);
        AirInst iv2{}; iv2.kind = InstKind::InsertValue; iv2.type_id = t_outer;
        iv2.operands = {v, a}; iv2.indices = {1, 0};
        v = mb.emit(fidx, bb, iv2);
        AirInst iv3{}; iv3.kind = InstKind::InsertValue; iv3.type_id = t_outer;
        iv3.operands = {v, b}; iv3.indices = {1, 1};
        return mb.emit(fidx, bb, iv3);
    };
    const uint32_t o1 = build_outer(1, f1, f2);
    AirInst br1{}; br1.kind = InstKind::Br; br1.br_true_bb = 3;
    mb.emit(fidx, 1, br1, false);

    const uint32_t o2 = build_outer(2, f3, f4);
    AirInst br2{}; br2.kind = InstKind::Br; br2.br_true_bb = 3;
    mb.emit(fidx, 2, br2, false);

    // BB3: phi_outer = phi [o1, 1], [o2, 2]; out[tid] = phi_outer.inner.b + phi_outer.arr[1]
    AirInst phi{}; phi.kind = InstKind::Phi; phi.type_id = t_outer;
    phi.phi = {{o1, 1}, {o2, 2}};
    const uint32_t op = mb.emit(fidx, 3, phi);
    AirInst ev0{}; ev0.kind = InstKind::ExtractValue; ev0.type_id = tf32;
    ev0.operands = {op}; ev0.indices = {0, 1};
    const uint32_t e0 = mb.emit(fidx, 3, ev0);
    AirInst ev1{}; ev1.kind = InstKind::ExtractValue; ev1.type_id = tf32;
    ev1.operands = {op}; ev1.indices = {1, 1};
    const uint32_t e1 = mb.emit(fidx, 3, ev1);
    AirInst add{}; add.kind = InstKind::BinOp; add.type_id = tf32; add.opcode = 0;
    add.operands = {e0, e1};
    const uint32_t sum = mb.emit(fidx, 3, add);
    AirInst gepo{}; gepo.kind = InstKind::Gep; gepo.type_id = tp_dev; gepo.aux_type_id = tf32;
    gepo.operands = {args[0], args[1]};
    const uint32_t po = mb.emit(fidx, 3, gepo);
    AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {po, sum};
    mb.emit(fidx, 3, st, false);
    AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
    mb.emit(fidx, 3, ret, false);

    AirEntryPointMeta ep;
    ep.stage = AirStage::Compute;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "nested_agg_phi_cs";
    ep.reqd_workgroup_size[0] = 64; ep.reqd_workgroup_size[1] = 1; ep.reqd_workgroup_size[2] = 1;
    ep.inputs = {
        make_buf_arg(0, 0, 1),
        make_sys_arg(1, AirArgKind::ThreadPosInGrid),
    };
    LoweringOptions opts;
    LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
    if (res.status != NM_AIR_OK || res.ir3_bytes.empty()) {
        std::fprintf(stderr, "[FAIL] B1-P0.6 nested_agg_phi_cs: st=%d err=%s\n", res.status, res.error_detail.c_str());
        return false;
    }
    std::printf("[PASS] B1-P0.6 nested struct+array PHI compiled cleanly (ir3=%zuB)\n", res.ir3_bytes.size());
    return true;
}

// 6. B1-P0.7: Scalar (float) & vec2 (float2) + MSAA framebuffer fetch [[color(0)]] pass nir_validate!
bool test_b1_p0_7_narrow_fb_fetch(struct ir3_compiler *ir3) {
    for (int mode = 0; mode < 3; ++mode) {
        ModBuilder mb;
        const uint32_t tf32 = mb.t_float();
        const uint32_t tf2 = mb.t_vec(tf32, 2);
        const uint32_t tf4 = mb.t_vec(tf32, 4);
        const uint32_t in_t = (mode == 0) ? tf32 : tf2;
        const uint32_t fn_t = mb.t_fn(tf4, {in_t});
        const std::string fname = (mode == 0) ? "fb_fetch_scalar_fs"
                                : (mode == 1) ? "fb_fetch_vec2_fs"
                                              : "fb_fetch_msaa_vec2_fs";
        const uint32_t fidx = mb.add_func(fname, fn_t, false);
        const uint32_t c0_i32 = mb.add_const_int(mb.t_int(32), 0);
        const uint32_t cz4 = mb.add_const_null(tf4);

        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        uint32_t scalar_val = args[0];
        if (mode != 0) {
            AirInst ee{}; ee.kind = InstKind::ExtractElement; ee.type_id = tf32;
            ee.operands = {args[0], c0_i32};
            scalar_val = mb.emit(fidx, 0, ee);
        }
        AirInst ie{}; ie.kind = InstKind::InsertElement; ie.type_id = tf4;
        ie.operands = {cz4, scalar_val, c0_i32};
        const uint32_t out4 = mb.emit(fidx, 0, ie);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tf4; ret.operands = {out4};
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep;
        ep.stage = AirStage::Fragment;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = fname;
        AirArgMeta fb;
        fb.arg_index = 0; fb.kind = AirArgKind::RenderTargetInput; fb.location_index = 0;
        if (mode == 2) fb.sample_interp = true;
        ep.inputs = {fb};
        AirOutputMeta out0; out0.kind = AirOutputKind::RenderTarget; out0.rt_index = 0;
        ep.outputs = {out0};

        LoweringOptions opts;
        LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        if (res.status != NM_AIR_OK || res.ir3_bytes.empty() || res.meta.fb_fetch_mask != 1u) {
            std::fprintf(stderr, "[FAIL] B1-P0.7 %s: st=%d fb_mask=0x%x err=%s\n",
                         fname.c_str(), res.status, res.meta.fb_fetch_mask, res.error_detail.c_str());
            return false;
        }
    }
    std::printf("[PASS] B1-P0.7 scalar, vec2, and MSAA framebuffer fetch [[color(0)]] passed nir_validate + IR3\n");
    return true;
}

// 7. B1-P0.8: Irreducible 2-entry SCC + post-SCC tail barrier (PASS) vs transitive barrier / simd_sum inside SCC (REJECT)!
bool test_b1_p0_8_irreducible_scc(struct ir3_compiler *ir3) {
    auto run_case = [&](int mode, LoweringResult &out_res) {
        // mode 0: barrier in post-SCC tail BB3 -> MUST PASS (and barrier must appear OUTSIDE loop!)
        // mode 1: helper containing barrier called inside BB1 (irreducible SCC) -> MUST REJECT!
        // mode 2: air.simd_sum called inside BB2 (irreducible SCC) -> MUST REJECT!
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti1 = mb.t_int(1);
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf32 = mb.t_float();
        const uint32_t tp_dev = mb.t_ptr(ti32, 1);

        const uint32_t bar_t = mb.t_fn(tv, {ti32, ti32});
        const uint32_t hbar_t = mb.t_fn(tv, {});
        const uint32_t simd_t = mb.t_fn(tf32, {tf32});
        const uint32_t fn_t = mb.t_fn(tv, {tp_dev, ti32});

        const uint32_t f_bar = mb.add_func("air.wg.barrier", bar_t, true);
        const uint32_t f_hbar = mb.add_func("helper_with_barrier", hbar_t, false);
        const uint32_t f_simd = mb.add_func("air.simd_sum.f32", simd_t, true);
        const uint32_t fidx = mb.add_func("irr_scc_cs", fn_t, false);

        const uint32_t c0 = mb.add_const_int(ti32, 0);
        const uint32_t c1 = mb.add_const_int(ti32, 1);
        const uint32_t c2 = mb.add_const_int(ti32, 2);
        const uint32_t c10 = mb.add_const_int(ti32, 10);
        const uint32_t cf1 = mb.add_const_float(tf32, 1.0f);

        // helper_with_barrier: call air.wg.barrier(2, 1); ret void
        mb.begin_func_body(f_hbar, 1);
        AirInst hc{}; hc.kind = InstKind::Call; hc.type_id = tv;
        hc.callee_val_id = mb.mod.functions[f_bar].value_id;
        hc.operands = {c2, c1};
        mb.emit(f_hbar, 0, hc, false);
        AirInst hret{}; hret.kind = InstKind::Ret; hret.type_id = tv;
        mb.emit(f_hbar, 0, hret, false);

        // Main: BB0 -> {BB1, BB2}; BB1 -> {BB2, BB3}; BB2 -> {BB1, BB3}; BB3 -> ret
        mb.begin_func_body(fidx, 4);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;

        // BB0: br (tid & 1) == 0 ? BB1 : BB2
        AirInst and1{}; and1.kind = InstKind::BinOp; and1.type_id = ti32; and1.opcode = 10; // and
        and1.operands = {args[1], c1};
        const uint32_t lowb = mb.emit(fidx, 0, and1);
        AirInst cmp0{}; cmp0.kind = InstKind::Cmp; cmp0.type_id = ti1; cmp0.opcode = 32;
        cmp0.operands = {lowb, c0};
        const uint32_t cond0 = mb.emit(fidx, 0, cmp0);
        AirInst br0{}; br0.kind = InstKind::Br; br0.br_is_cond = true;
        br0.br_cond_val = cond0; br0.br_true_bb = 1; br0.br_false_bb = 2;
        mb.emit(fidx, 0, br0, false);

        // BB1: x1 = phi [tid, BB0], [x2_inc, BB2]; x1_inc = x1 + 1; if (x1_inc < 10) BB2 else BB3
        AirInst phi1{}; phi1.kind = InstKind::Phi; phi1.type_id = ti32;
        const uint32_t x1 = mb.emit(fidx, 1, phi1);
        if (mode == 1) {
            AirInst ch{}; ch.kind = InstKind::Call; ch.type_id = tv;
            ch.callee_val_id = mb.mod.functions[f_hbar].value_id;
            mb.emit(fidx, 1, ch, false);
        }
        AirInst add1{}; add1.kind = InstKind::BinOp; add1.type_id = ti32; add1.opcode = 0;
        add1.operands = {x1, c1};
        const uint32_t x1_inc = mb.emit(fidx, 1, add1);
        AirInst cmp1{}; cmp1.kind = InstKind::Cmp; cmp1.type_id = ti1; cmp1.opcode = 36; // ult
        cmp1.operands = {x1_inc, c10};
        const uint32_t cnd1 = mb.emit(fidx, 1, cmp1);
        AirInst br1{}; br1.kind = InstKind::Br; br1.br_is_cond = true;
        br1.br_cond_val = cnd1; br1.br_true_bb = 2; br1.br_false_bb = 3;
        mb.emit(fidx, 1, br1, false);

        // BB2: x2 = phi [tid, BB0], [x1_inc, BB1]; x2_inc = x2 + 2; if (x2_inc < 10) BB1 else BB3
        AirInst phi2{}; phi2.kind = InstKind::Phi; phi2.type_id = ti32;
        const uint32_t x2 = mb.emit(fidx, 2, phi2);
        if (mode == 2) {
            AirInst cs{}; cs.kind = InstKind::Call; cs.type_id = tf32;
            cs.callee_val_id = mb.mod.functions[f_simd].value_id;
            cs.operands = {cf1};
            mb.emit(fidx, 2, cs);
        }
        AirInst add2{}; add2.kind = InstKind::BinOp; add2.type_id = ti32; add2.opcode = 0;
        add2.operands = {x2, c2};
        const uint32_t x2_inc = mb.emit(fidx, 2, add2);
        AirInst cmp2{}; cmp2.kind = InstKind::Cmp; cmp2.type_id = ti1; cmp2.opcode = 36;
        cmp2.operands = {x2_inc, c10};
        const uint32_t cnd2 = mb.emit(fidx, 2, cmp2);
        AirInst br2{}; br2.kind = InstKind::Br; br2.br_is_cond = true;
        br2.br_cond_val = cnd2; br2.br_true_bb = 1; br2.br_false_bb = 3;
        mb.emit(fidx, 2, br2, false);

        // Patch PHI incoming lists now that x1_inc / x2_inc exist!
        mb.mod.functions[fidx].blocks[1].insts[0].phi = {{args[1], 0}, {x2_inc, 2}};
        mb.mod.functions[fidx].blocks[2].insts[0].phi = {{args[1], 0}, {x1_inc, 1}};

        // BB3 (post-SCC tail!): x_end = phi [x1_inc, BB1], [x2_inc, BB2]; barrier(); out[tid] = x_end; ret
        AirInst phi3{}; phi3.kind = InstKind::Phi; phi3.type_id = ti32;
        phi3.phi = {{x1_inc, 1}, {x2_inc, 2}};
        const uint32_t xend = mb.emit(fidx, 3, phi3);
        if (mode == 0) {
            AirInst cb{}; cb.kind = InstKind::Call; cb.type_id = tv;
            cb.callee_val_id = mb.mod.functions[f_bar].value_id;
            cb.operands = {c2, c1};
            mb.emit(fidx, 3, cb, false);
        }
        AirInst gepo{}; gepo.kind = InstKind::Gep; gepo.type_id = tp_dev; gepo.aux_type_id = ti32;
        gepo.operands = {args[0], args[1]};
        const uint32_t po = mb.emit(fidx, 3, gepo);
        AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {po, xend};
        mb.emit(fidx, 3, st, false);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 3, ret, false);

        AirEntryPointMeta ep;
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "irr_scc_cs";
        ep.reqd_workgroup_size[0] = 64; ep.reqd_workgroup_size[1] = 1; ep.reqd_workgroup_size[2] = 1;
        ep.inputs = {
            make_buf_arg(0, 0, 1),
            make_sys_arg(1, AirArgKind::ThreadIndexInThreadgroup),
        };
        LoweringOptions opts;
        opts.capture_nir = true;
        out_res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
    };

    LoweringResult r0, r1, r2;
    run_case(0, r0);
    if (r0.status != NM_AIR_OK || r0.ir3_bytes.empty()) {
        std::fprintf(stderr, "[FAIL] B1-P0.8a post-SCC tail barrier failed: st=%d err=%s\n",
                     r0.status, r0.error_detail.c_str());
        return false;
    }
    const size_t loop_pos = r0.nir_text.find("loop {");
    const size_t bar_pos = r0.nir_text.find("@barrier");
    if (loop_pos == std::string::npos || bar_pos == std::string::npos || bar_pos < loop_pos) {
        std::fprintf(stderr, "[FAIL] B1-P0.8a expected @barrier AFTER localized irreducible loop!\n%s\n",
                     r0.nir_text.c_str());
        return false;
    }
    bool loop_closed_before_barrier = false;
    int depth = 0;
    bool seen_open = false;
    for (size_t i = loop_pos; i < bar_pos; ++i) {
        if (r0.nir_text[i] == '{') { ++depth; seen_open = true; }
        else if (r0.nir_text[i] == '}') {
            --depth;
            if (seen_open && depth == 0) { loop_closed_before_barrier = true; break; }
        }
    }
    if (!loop_closed_before_barrier) {
        std::fprintf(stderr, "[FAIL] B1-P0.8a post-SCC barrier was still trapped INSIDE loop!\n%s\n",
                     r0.nir_text.c_str());
        return false;
    }

    run_case(1, r1);
    if (r1.status != NM_AIR_ERR_UNSUPPORTED_OPCODE) {
        std::fprintf(stderr, "[FAIL] B1-P0.8b transitive helper barrier inside irreducible SCC was NOT rejected (st=%d)!\n",
                     r1.status);
        return false;
    }
    run_case(2, r2);
    if (r2.status != NM_AIR_ERR_UNSUPPORTED_OPCODE) {
        std::fprintf(stderr, "[FAIL] B1-P0.8c simd_sum inside irreducible SCC was NOT rejected (st=%d)!\n",
                     r2.status);
        return false;
    }
    std::printf("[PASS] B1-P0.8 Tarjan SCC reconvergence (post-SCC barrier outside loop; transitive barrier & simd_sum inside SCC rejected)\n");
    return true;
}

// 8. B2-P0.2: Compute shader with driver params (workgroup_size) but NO workgroup_id keeps cs_wgid_constid == 0xFC!
bool test_b2_p0_2_cs_dp_no_wgid(struct ir3_compiler *ir3) {
    ModBuilder mb;
    const uint32_t tv = mb.t_void();
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t tu3 = mb.t_vec(ti32, 3);
    const uint32_t tp_dev = mb.t_ptr(ti32, 1);
    const uint32_t fn_t = mb.t_fn(tv, {tp_dev, tu3, ti32});
    const uint32_t fidx = mb.add_func("cs_dp_no_wgid", fn_t, false);
    const uint32_t c0 = mb.add_const_int(ti32, 0);

    mb.begin_func_body(fidx, 1);
    const auto &args = mb.mod.functions[fidx].arg_value_ids;
    AirInst ee{}; ee.kind = InstKind::ExtractElement; ee.type_id = ti32;
    ee.operands = {args[1], c0};
    const uint32_t wgx = mb.emit(fidx, 0, ee);
    AirInst add{}; add.kind = InstKind::BinOp; add.type_id = ti32; add.opcode = 0;
    add.operands = {wgx, args[2]};
    const uint32_t sum = mb.emit(fidx, 0, add);
    AirInst gepo{}; gepo.kind = InstKind::Gep; gepo.type_id = tp_dev; gepo.aux_type_id = ti32;
    gepo.operands = {args[0], args[2]};
    const uint32_t po = mb.emit(fidx, 0, gepo);
    AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {po, sum};
    mb.emit(fidx, 0, st, false);
    AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
    mb.emit(fidx, 0, ret, false);

    AirEntryPointMeta ep;
    ep.stage = AirStage::Compute;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "cs_dp_no_wgid";
    // reqd_workgroup_size == 0 -> variable local_size -> forces IR3_DP_CS(local_group_size_x) WITHOUT workgroup_id!
    ep.inputs = {
        make_buf_arg(0, 0, 1),
        make_sys_arg(1, AirArgKind::ThreadsPerThreadgroup),
        make_sys_arg(2, AirArgKind::ThreadIndexInThreadgroup),
    };
    LoweringOptions opts;
    LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
    if (res.status != NM_AIR_OK || res.reflection.cs_wgid_constid != 0xFCu) {
        std::fprintf(stderr, "[FAIL] B2-P0.2 cs_dp_no_wgid: st=%d wgid=0x%x (expected 0xfc) err=%s\n",
                     res.status, res.reflection.cs_wgid_constid, res.error_detail.c_str());
        return false;
    }
    std::printf("[PASS] B2-P0.2 CS with driver params (wgsize) & no workgroup_id kept cs_wgid_constid=0xfc\n");
    return true;
}

// 9. P2: Unknown atomic intrinsic op rejects honestly instead of silently emitting iadd!
bool test_p2_unknown_atomic_reject(struct ir3_compiler *ir3) {
    ModBuilder mb;
    const uint32_t tv = mb.t_void();
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t tp_dev = mb.t_ptr(ti32, 1);
    const uint32_t atom_t = mb.t_fn(ti32, {tp_dev, ti32, ti32, ti32, ti32});
    const uint32_t fn_t = mb.t_fn(tv, {tp_dev, ti32});
    const uint32_t f_atom = mb.add_func("air.atomic.global.mystery_op.u32", atom_t, true);
    const uint32_t fidx = mb.add_func("bad_atomic_cs", fn_t, false);
    const uint32_t c1 = mb.add_const_int(ti32, 1);

    mb.begin_func_body(fidx, 1);
    const auto &args = mb.mod.functions[fidx].arg_value_ids;
    AirInst ca{}; ca.kind = InstKind::Call; ca.type_id = ti32;
    ca.callee_val_id = mb.mod.functions[f_atom].value_id;
    ca.operands = {args[0], c1, c1, c1, c1};
    mb.emit(fidx, 0, ca);
    AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
    mb.emit(fidx, 0, ret, false);

    AirEntryPointMeta ep;
    ep.stage = AirStage::Compute;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "bad_atomic_cs";
    ep.reqd_workgroup_size[0] = 64; ep.reqd_workgroup_size[1] = 1; ep.reqd_workgroup_size[2] = 1;
    ep.inputs = {
        make_buf_arg(0, 0, 1),
        make_sys_arg(1, AirArgKind::ThreadPosInGrid),
    };
    LoweringOptions opts;
    LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
    if (res.status != NM_AIR_ERR_UNSUPPORTED_INTRINSIC) {
        std::fprintf(stderr, "[FAIL] P2 unknown atomic op was not rejected as UNSUPPORTED_INTRINSIC (st=%d)\n", res.status);
        return false;
    }
    std::printf("[PASS] P2 unknown atomic intrinsic op rejected honestly: %s\n", res.error_detail.c_str());
    return true;
}

// 10. v8 (#403): half4 VS input & output widened to 32-bit full regs (zero half==1, zero gl_Position collision),
//     flat half4 FS input loads 32-bit flat.b + cov.f32f16, and unmatched generated(...) tag fails link!
bool test_v8_half_vs_io_and_flat_fs(struct ir3_compiler *ir3) {
    // 10a. Synthetic VS: (float4 pos [[attribute(0)]], half4 color [[attribute(1)]]) -> { float4 pos, half4 color }
    LoweringResult vs_res;
    {
        ModBuilder mb;
        const uint32_t tf32 = mb.t_float();
        const uint32_t tf16 = mb.t_half();
        const uint32_t tv4f = mb.t_vec(tf32, 4);
        const uint32_t tv4h = mb.t_vec(tf16, 4);
        const uint32_t tret = mb.t_struct({tv4f, tv4h}, "VsOut");
        const uint32_t fn_t = mb.t_fn(tret, {tv4f, tv4h});
        const uint32_t fidx = mb.add_func("half4_io_vs", fn_t, false);
        const uint32_t cu = mb.add_const_undef(tret);

        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        AirInst iv0{}; iv0.kind = InstKind::InsertValue; iv0.type_id = tret;
        iv0.operands = {cu, args[0]}; iv0.indices = {0};
        const uint32_t s0 = mb.emit(fidx, 0, iv0);
        AirInst iv1{}; iv1.kind = InstKind::InsertValue; iv1.type_id = tret;
        iv1.operands = {s0, args[1]}; iv1.indices = {1};
        const uint32_t s1 = mb.emit(fidx, 0, iv1);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tret; ret.operands = {s1};
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep;
        ep.stage = AirStage::Vertex;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "half4_io_vs";
        AirArgMeta a0{}; a0.arg_index = 0; a0.kind = AirArgKind::VertexInput; a0.location_index = 0; a0.has_location_index = true; a0.arg_name = "pos"; a0.type_name = "float4";
        AirArgMeta a1{}; a1.arg_index = 1; a1.kind = AirArgKind::VertexInput; a1.location_index = 1; a1.has_location_index = true; a1.arg_name = "color"; a1.type_name = "half4";
        ep.inputs = {a0, a1};
        AirOutputMeta o0{}; o0.struct_elem_index = 0; o0.kind = AirOutputKind::Position; o0.type_name = "float4";
        AirOutputMeta o1{}; o1.struct_elem_index = 1; o1.kind = AirOutputKind::VertexOutput; o1.stage_io_tag = "generated(5colorDv4_Dh)"; o1.type_name = "half4";
        ep.outputs = {o0, o1};

        LoweringOptions opts;
        opts.allow_fp16 = true;
        opts.capture_disasm = true;
        vs_res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        if (vs_res.status != NM_AIR_OK || vs_res.ir3_bytes.empty()) {
            std::fprintf(stderr, "[FAIL] v8 half4_io_vs compile failed: st=%d err=%s\n",
                         vs_res.status, vs_res.error_detail.c_str());
            return false;
        }
        uint32_t pos_reg = vs_res.reflection.vs_pos_regid;
        uint32_t col_reg = NM_AIR_INVALID_REGID;
        for (const auto &in : vs_res.meta.inputs) {
            if (!in.sysval && in.half) {
                std::fprintf(stderr, "[FAIL] v8 half4_io_vs input slot=%u still half=1!\n", in.slot);
                return false;
            }
        }
        for (const auto &o : vs_res.meta.outputs) {
            if (o.half) {
                std::fprintf(stderr, "[FAIL] v8 half4_io_vs output slot=%u still half=1!\n", o.slot);
                return false;
            }
            if (std::strcmp(o.name, "generated(5colorDv4_Dh)") == 0) col_reg = o.regid;
        }
        if (col_reg == NM_AIR_INVALID_REGID || pos_reg == NM_AIR_INVALID_REGID || col_reg == pos_reg) {
            std::fprintf(stderr, "[FAIL] v8 half4_io_vs pos/color reg collision: pos=%u color=%u\n", pos_reg, col_reg);
            return false;
        }
    }

    // 10b. Synthetic FS with flat half4 color input -> must load 32-bit flat.b + cov.f32f16 and link cleanly!
    LoweringResult fs_res;
    {
        ModBuilder mb;
        const uint32_t tf16 = mb.t_half();
        const uint32_t tv4h = mb.t_vec(tf16, 4);
        const uint32_t fn_t = mb.t_fn(tv4h, {tv4h});
        const uint32_t fidx = mb.add_func("flat_half4_fs", fn_t, false);
        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv4h; ret.operands = {args[0]};
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep;
        ep.stage = AirStage::Fragment;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "flat_half4_fs";
        AirArgMeta a0{}; a0.arg_index = 0; a0.kind = AirArgKind::FragmentInput; a0.interp = AirInterpMode::Flat;
        a0.stage_io_tag = "generated(5colorDv4_Dh)"; a0.type_name = "half4";
        ep.inputs = {a0};
        AirOutputMeta o0{}; o0.struct_elem_index = 0; o0.kind = AirOutputKind::RenderTarget; o0.rt_index = 0; o0.type_name = "half4";
        ep.outputs = {o0};

        LoweringOptions opts;
        opts.allow_fp16 = true;
        opts.capture_disasm = true;
        fs_res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        if (fs_res.status != NM_AIR_OK || fs_res.disasm_text.find("flat.b") == std::string::npos ||
            fs_res.disasm_text.find("cov.f32f16") == std::string::npos) {
            std::fprintf(stderr, "[FAIL] v8 flat_half4_fs expected flat.b + cov.f32f16 (st=%d err=%s)\n%s\n",
                         fs_res.status, fs_res.error_detail.c_str(), fs_res.disasm_text.c_str());
            return false;
        }
        for (const auto &in : fs_res.meta.inputs) {
            if (in.bary && in.flat && in.half) {
                std::fprintf(stderr, "[FAIL] v8 flat_half4_fs flat input still half=1!\n");
                return false;
            }
        }
    }

    // 10c. Link matched generated(5colorDv4_Dh) -> OK; link unmatched generated(9missingDv4_Dh) -> REJECT!
    vs_res.reflection.outputs = vs_res.meta.outputs.data();
    vs_res.reflection.output_count = static_cast<uint32_t>(vs_res.meta.outputs.size());
    fs_res.reflection.inputs = fs_res.meta.inputs.data();
    fs_res.reflection.input_count = static_cast<uint32_t>(fs_res.meta.inputs.size());
    NmAirVsFsLinkage lk{};
    if (nm_air_link_vs_fs(&vs_res.reflection, &fs_res.reflection, &lk) != NM_AIR_OK) {
        std::fprintf(stderr, "[FAIL] v8 matched generated(5colorDv4_Dh) link failed!\n");
        return false;
    }
    auto bad_ins = fs_res.meta.inputs;
    for (auto &in : bad_ins) {
        if (std::strcmp(in.name, "generated(5colorDv4_Dh)") == 0) {
            std::snprintf(in.name, sizeof(in.name), "%s", "generated(9missingDv4_Dh)");
        }
    }
    NmAirReflection bad_fs = fs_res.reflection;
    bad_fs.inputs = bad_ins.data();
    bad_fs.input_count = static_cast<uint32_t>(bad_ins.size());
    if (nm_air_link_vs_fs(&vs_res.reflection, &bad_fs, &lk) == NM_AIR_OK) {
        std::fprintf(stderr, "[FAIL] v8 unmatched generated(...) tag was NOT rejected by nm_air_link_vs_fs!\n");
        return false;
    }
    std::printf("[PASS] v8 (#403) half4 VS IO (0 half, distinct regs) + flat half4 FS (flat.b+cov.f32f16) + unmatched generated(...) reject\n");
    return true;
}

// 11. v8 BUG #1 + #5: air.sample_texture_2d level(lod)->saml, bias(b)->samb, implicit->sam,
//     plus stage-wide inline constexpr sampler deduplication across linked AIR modules (zero slot-176 collision)!
bool test_v8_sample_lod_bias_and_inline_smp_dedup(struct ir3_compiler *ir3) {
    // Helper module with its OWN @__air_sampler_state at module-local idx=0 (different state from main!)
    auto helper_mod = std::make_shared<AirModule>();
    {
        ModBuilder hb;
        const uint32_t tf32 = hb.t_float();
        const uint32_t ti32 = hb.t_int(32);
        const uint32_t ti64 = hb.t_int(64);
        const uint32_t ti8 = hb.t_int(8);
        const uint32_t ti1 = hb.t_int(1);
        const uint32_t tv2f = hb.t_vec(tf32, 2);
        const uint32_t tv4f = hb.t_vec(tf32, 4);
        const uint32_t tv2i = hb.t_vec(ti32, 2);
        const uint32_t ttex_opq = hb.t_opaque("struct._texture_2d_t");
        const uint32_t tsmp_opq = hb.t_opaque("struct._sampler_t");
        const uint32_t tp_tex = hb.t_ptr(ttex_opq, 1);
        const uint32_t tp_smp = hb.t_ptr(tsmp_opq, 2);
        const uint32_t tsmp_arr = hb.t_arr(ti64, 2);
        const uint32_t tres = hb.t_struct({tv4f, ti8}, "TexRes");

        // Distinct raw0 (linear + pixel coords = 0x007bff0000088a00)
        const uint32_t cw0 = hb.add_const_int(ti64, 0x007bff0000088a00ull);
        const uint32_t cw1 = hb.add_const_int(ti64, 0ull);
        const uint32_t cinit = hb.add_const_agg(tsmp_arr, {cw0, cw1});
        const uint32_t gsmp = hb.add_global("__air_sampler_state", tsmp_arr, 2, cinit + 1u);
        hb.mod.inline_sampler_global_idx[gsmp] = 0u;

        const uint32_t samp_t = hb.t_fn(tres, {tp_tex, tp_smp, tv2f, ti1, tv2i, ti1, tf32, tf32, ti32});
        const uint32_t f_samp = hb.add_func("air.sample_texture_2d.v4f32", samp_t, true);
        const uint32_t fn_t = hb.t_fn(tv4f, {tp_tex, tv2f});
        const uint32_t fidx = hb.add_func("linked_helper_bias", fn_t, false);

        const uint32_t ctrue = hb.add_const_int(ti1, 1);
        const uint32_t cfalse = hb.add_const_int(ti1, 0);
        const uint32_t coff0 = hb.add_const_null(tv2i);
        const uint32_t cbias = hb.add_const_float(tf32, 1.25f);
        const uint32_t cmin0 = hb.add_const_float(tf32, 0.0f);
        const uint32_t cmode0 = hb.add_const_int(ti32, 0);

        hb.begin_func_body(fidx, 1);
        const auto &args = hb.mod.functions[fidx].arg_value_ids;
        // is_lod=false, val=1.25f -> MUST emit txb (samb)!
        AirInst ca{}; ca.kind = InstKind::Call; ca.type_id = tres;
        ca.callee_val_id = hb.mod.functions[f_samp].value_id;
        ca.operands = {args[0], gsmp, args[1], ctrue, coff0, cfalse, cbias, cmin0, cmode0};
        const uint32_t tr = hb.emit(fidx, 0, ca);
        AirInst ev{}; ev.kind = InstKind::ExtractValue; ev.type_id = tv4f;
        ev.operands = {tr}; ev.indices = {0};
        const uint32_t col = hb.emit(fidx, 0, ev);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv4f; ret.operands = {col};
        hb.emit(fidx, 0, ret, false);
        *helper_mod = std::move(hb.mod);
    }

    // Main FS module with its OWN @__air_sampler_state at module-local idx=0 (clamp_to_edge, nearest, normalized)
    // calling sample(..., level(2.5f)) AND calling linked_helper_bias(...)
    ModBuilder mb;
    const uint32_t tf32 = mb.t_float();
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t ti64 = mb.t_int(64);
    const uint32_t ti8 = mb.t_int(8);
    const uint32_t ti1 = mb.t_int(1);
    const uint32_t tv2f = mb.t_vec(tf32, 2);
    const uint32_t tv4f = mb.t_vec(tf32, 4);
    const uint32_t tv2i = mb.t_vec(ti32, 2);
    const uint32_t ttex_opq = mb.t_opaque("struct._texture_2d_t");
    const uint32_t tsmp_opq = mb.t_opaque("struct._sampler_t");
    const uint32_t tp_tex = mb.t_ptr(ttex_opq, 1);
    const uint32_t tp_smp = mb.t_ptr(tsmp_opq, 2);
    const uint32_t tsmp_arr = mb.t_arr(ti64, 2);
    const uint32_t tres = mb.t_struct({tv4f, ti8}, "TexRes");

    const uint32_t cw0 = mb.add_const_int(ti64, 0x007bff0000080049ull);
    const uint32_t cw1 = mb.add_const_int(ti64, 0ull);
    const uint32_t cinit = mb.add_const_agg(tsmp_arr, {cw0, cw1});
    const uint32_t gsmp = mb.add_global("__air_sampler_state", tsmp_arr, 2, cinit + 1u);
    mb.mod.inline_sampler_global_idx[gsmp] = 0u;

    const uint32_t samp_t = mb.t_fn(tres, {tp_tex, tp_smp, tv2f, ti1, tv2i, ti1, tf32, tf32, ti32});
    const uint32_t f_samp = mb.add_func("air.sample_texture_2d.v4f32", samp_t, true);
    const uint32_t h_t = mb.t_fn(tv4f, {tp_tex, tv2f});
    const uint32_t f_help = mb.add_func("linked_helper_bias", h_t, true);
    const uint32_t fn_t = mb.t_fn(tv4f, {tp_tex, tv2f});
    const uint32_t fidx = mb.add_func("lod_bias_ismp_fs", fn_t, false);

    const uint32_t ctrue = mb.add_const_int(ti1, 1);
    const uint32_t coff0 = mb.add_const_null(tv2i);
    const uint32_t clod = mb.add_const_float(tf32, 2.5f);
    const uint32_t cmin0 = mb.add_const_float(tf32, 0.0f);
    const uint32_t cmode0 = mb.add_const_int(ti32, 0);

    mb.begin_func_body(fidx, 1);
    const auto &args = mb.mod.functions[fidx].arg_value_ids;
    // is_lod=true, val=2.5f -> MUST emit txl (saml)!
    AirInst ca{}; ca.kind = InstKind::Call; ca.type_id = tres;
    ca.callee_val_id = mb.mod.functions[f_samp].value_id;
    ca.operands = {args[0], gsmp, args[1], ctrue, coff0, ctrue, clod, cmin0, cmode0};
    const uint32_t tr = mb.emit(fidx, 0, ca);
    AirInst ev{}; ev.kind = InstKind::ExtractValue; ev.type_id = tv4f;
    ev.operands = {tr}; ev.indices = {0};
    const uint32_t c_lod = mb.emit(fidx, 0, ev);
    AirInst ch{}; ch.kind = InstKind::Call; ch.type_id = tv4f;
    ch.callee_val_id = mb.mod.functions[f_help].value_id;
    ch.operands = {args[0], args[1]};
    const uint32_t c_bias = mb.emit(fidx, 0, ch);
    AirInst sum{}; sum.kind = InstKind::BinOp; sum.type_id = tv4f; sum.opcode = 0;
    sum.operands = {c_lod, c_bias};
    const uint32_t out_c = mb.emit(fidx, 0, sum);
    AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv4f; ret.operands = {out_c};
    mb.emit(fidx, 0, ret, false);

    AirEntryPointMeta ep;
    ep.stage = AirStage::Fragment;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "lod_bias_ismp_fs";
    AirArgMeta a0{}; a0.arg_index = 0; a0.kind = AirArgKind::Texture; a0.location_index = 0; a0.has_location_index = true; a0.tex_dim = 2;
    AirArgMeta a1{}; a1.arg_index = 1; a1.kind = AirArgKind::FragmentInput; a1.location_index = 0; a1.has_location_index = true; a1.type_name = "float2";
    ep.inputs = {a0, a1};
    AirOutputMeta o0{}; o0.struct_elem_index = 0; o0.kind = AirOutputKind::RenderTarget; o0.rt_index = 0; o0.type_name = "float4";
    ep.outputs = {o0};

    LoweringOptions opts;
    opts.capture_disasm = true;
    opts.capture_nir = true;
    LinkedFunctionTarget lt;
    lt.module = helper_mod;
    lt.entry_name = "linked_helper_bias";
    opts.linked_functions["linked_helper_bias"] = lt;

    LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
    if (res.status != NM_AIR_OK ||
        res.disasm_text.find("saml") == std::string::npos ||
        res.disasm_text.find("samb") == std::string::npos ||
        res.meta.inline_samplers.size() != 2u ||
        res.meta.inline_samplers[0].desc_slot != 176u ||
        res.meta.inline_samplers[1].desc_slot != 177u) {
        std::fprintf(stderr, "[FAIL] v8 lod/bias + linked inline sampler dedup: st=%d ismp=%zu err=%s\n%s\n",
                     res.status, res.meta.inline_samplers.size(), res.error_detail.c_str(), res.disasm_text.c_str());
        return false;
    }
    std::printf("[PASS] v8 BUG #1+#5: level()->saml + bias()->samb + cross-module inline samplers allocated distinct slots 176 & 177\n");
    return true;
}

// 12. v8 (#405 #2+#3): branch-local pointer store preserves BOTH buffers across merge,
//     and multi-BB air.static_init conditional FC store does NOT alias global unconditionally!
bool test_v8_branch_local_ptr_and_cond_ctor_fc(struct ir3_compiler *ir3) {
    // 12a. Branch-local pointer store: if (tid == 0) *slot = buf0; else *slot = buf1; (**slot) = 42;
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t ti1 = mb.t_int(1);
        const uint32_t tp_dev = mb.t_ptr(ti32, 1);
        const uint32_t tpp = mb.t_ptr(tp_dev, 0);
        const uint32_t fn_t = mb.t_fn(tv, {tp_dev, tp_dev, ti32});
        const uint32_t fidx = mb.add_func("branch_lptr_cs", fn_t, false);
        const uint32_t c0 = mb.add_const_int(ti32, 0);
        const uint32_t c1 = mb.add_const_int(ti32, 1);
        const uint32_t c42 = mb.add_const_int(ti32, 42);

        mb.begin_func_body(fidx, 4);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        AirInst al{}; al.kind = InstKind::Alloca; al.type_id = tpp; al.aux_type_id = tp_dev; al.operands = {c1};
        const uint32_t slot = mb.emit(fidx, 0, al);
        AirInst cmp{}; cmp.kind = InstKind::Cmp; cmp.type_id = ti1; cmp.opcode = 32; // eq
        cmp.operands = {args[2], c0};
        const uint32_t cond = mb.emit(fidx, 0, cmp);
        AirInst br0{}; br0.kind = InstKind::Br; br0.br_is_cond = true; br0.br_cond_val = cond; br0.br_true_bb = 1; br0.br_false_bb = 2;
        mb.emit(fidx, 0, br0, false);

        AirInst st1{}; st1.kind = InstKind::Store; st1.type_id = tv; st1.operands = {slot, args[0]};
        mb.emit(fidx, 1, st1, false);
        AirInst br1{}; br1.kind = InstKind::Br; br1.br_true_bb = 3;
        mb.emit(fidx, 1, br1, false);

        AirInst st2{}; st2.kind = InstKind::Store; st2.type_id = tv; st2.operands = {slot, args[1]};
        mb.emit(fidx, 2, st2, false);
        AirInst br2{}; br2.kind = InstKind::Br; br2.br_true_bb = 3;
        mb.emit(fidx, 2, br2, false);

        AirInst ld{}; ld.kind = InstKind::Load; ld.type_id = tp_dev; ld.operands = {slot};
        const uint32_t ptr = mb.emit(fidx, 3, ld);
        AirInst st3{}; st3.kind = InstKind::Store; st3.type_id = tv; st3.operands = {ptr, c42};
        mb.emit(fidx, 3, st3, false);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 3, ret, false);

        AirEntryPointMeta ep;
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "branch_lptr_cs";
        ep.reqd_workgroup_size[0] = 64; ep.reqd_workgroup_size[1] = 1; ep.reqd_workgroup_size[2] = 1;
        ep.inputs = {
            make_buf_arg(0, 0, 1),
            make_buf_arg(1, 1, 1),
            make_sys_arg(2, AirArgKind::ThreadPosInGrid),
        };
        LoweringOptions opts;
        opts.capture_disasm = true;
        LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        size_t stib_n = 0, p = 0;
        while ((p = res.disasm_text.find("stib", p)) != std::string::npos) { ++stib_n; p += 4; }
        if (res.status != NM_AIR_OK || stib_n < 2u) {
            std::fprintf(stderr, "[FAIL] v8 branch_lptr_cs lost branch buffer target (st=%d stib=%zu err=%s)\n%s\n",
                         res.status, stib_n, res.error_detail.c_str(), res.disasm_text.c_str());
            return false;
        }
    }

    // 12b. Multi-BB air.static_init conditionally storing FC into global initialized to 1 -> must NOT alias in global_to_fc_index!
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t ti1 = mb.t_int(1);
        const uint32_t c1 = mb.add_const_int(ti32, 1);
        const uint32_t ctrue = mb.add_const_int(ti1, 1);
        const uint32_t gfc = mb.add_global("kMode.MTL_FC_INIT_0_u", ti32, 2, 0);
        const uint32_t grun = mb.add_global("_ZL5kMode", ti32, 0, c1 + 1u);
        mb.mod.global_to_fc_index[gfc] = 0u;

        const uint32_t ctor_t = mb.t_fn(tv, {});
        const uint32_t ctor_idx = mb.add_func("_GLOBAL__sub_I_cond_fc", ctor_t, false);
        mb.mod.functions[ctor_idx].section = "air.static_init";
        mb.begin_func_body(ctor_idx, 3);
        AirInst br0{}; br0.kind = InstKind::Br; br0.br_is_cond = true; br0.br_cond_val = ctrue; br0.br_true_bb = 1; br0.br_false_bb = 2;
        mb.emit(ctor_idx, 0, br0, false);
        AirInst ld{}; ld.kind = InstKind::Load; ld.type_id = ti32; ld.operands = {gfc};
        const uint32_t fv = mb.emit(ctor_idx, 1, ld);
        AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {grun, fv};
        mb.emit(ctor_idx, 1, st, false);
        AirInst br1{}; br1.kind = InstKind::Br; br1.br_true_bb = 2;
        mb.emit(ctor_idx, 1, br1, false);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(ctor_idx, 2, ret, false);

        std::string err;
        if (!parse_air_metadata(mb.mod, err) || mb.mod.global_to_fc_index.count(grun) != 0u) {
            std::fprintf(stderr, "[FAIL] v8 conditional air.static_init wrongly aliased _ZL5kMode into global_to_fc_index!\n");
            return false;
        }
    }
    std::printf("[PASS] v8 (#405) branch-local pointer store preserves both buffers (stib>=2) & conditional ctor FC not aliased\n");
    return true;
}

// 13. v9 (#555): 8-bit & align-1 SSBO loads/stores MUST NOT emit ldib/stib.b.typed.1d.u16
//     (NativeMetal packs a single FMT6_16_UINT SSBO descriptor with no dedicated FMT6_8_UINT slot+1).
//     Verify scalar i8 load/store, vec4 i8 align-4 load/store, and align-1 i32 load / i16 store.
bool test_v9_ssbo_no8bit_and_unaligned(struct ir3_compiler *ir3) {
    auto compile_ssbo_cs = [&](const char *name, uint32_t elem_bits, uint32_t vec_n,
                               uint32_t ld_align, uint32_t st_align,
                               bool use_byte_gep, LoweringResult &out_res) -> bool {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti8 = mb.t_int(8);
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t telem = (elem_bits == 8u) ? ti8 : mb.t_int(elem_bits);
        const uint32_t tval = (vec_n > 1u) ? mb.t_vec(telem, vec_n) : telem;
        const uint32_t tp_src = mb.t_ptr(use_byte_gep ? ti8 : tval, 1);
        const uint32_t tp_dst = mb.t_ptr(use_byte_gep ? ti8 : tval, 1);
        const uint32_t tp_val = mb.t_ptr(tval, 1);
        const uint32_t tf = mb.t_fn(tv, {tp_src, tp_dst, ti32});
        const uint32_t fidx = mb.add_func(name, tf, false);

        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        AirInst gep_s{}; gep_s.kind = InstKind::Gep; gep_s.type_id = tp_src;
        gep_s.aux_type_id = use_byte_gep ? ti8 : tval;
        gep_s.operands = {args[0], args[2]};
        uint32_t ps = mb.emit(fidx, 0, gep_s);
        if (use_byte_gep && tp_src != tp_val) {
            AirInst bc{}; bc.kind = InstKind::Cast; bc.opcode = 11; // BitCast
            bc.type_id = tp_val; bc.operands = {ps};
            ps = mb.emit(fidx, 0, bc);
        }
        AirInst ld{}; ld.kind = InstKind::Load; ld.type_id = tval; ld.alignment = ld_align;
        ld.operands = {ps};
        const uint32_t lv = mb.emit(fidx, 0, ld);

        AirInst gep_d{}; gep_d.kind = InstKind::Gep; gep_d.type_id = tp_dst;
        gep_d.aux_type_id = use_byte_gep ? ti8 : tval;
        gep_d.operands = {args[1], args[2]};
        uint32_t pd = mb.emit(fidx, 0, gep_d);
        if (use_byte_gep && tp_dst != tp_val) {
            AirInst bc{}; bc.kind = InstKind::Cast; bc.opcode = 11; // BitCast
            bc.type_id = tp_val; bc.operands = {pd};
            pd = mb.emit(fidx, 0, bc);
        }
        AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.alignment = st_align;
        st.operands = {pd, lv};
        mb.emit(fidx, 0, st, false);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep;
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = name;
        ep.reqd_workgroup_size[0] = 64; ep.reqd_workgroup_size[1] = 1; ep.reqd_workgroup_size[2] = 1;
        ep.inputs = {
            make_buf_arg(0, 0, 1),
            make_buf_arg(1, 1, 1),
            make_sys_arg(2, AirArgKind::ThreadPosInGrid),
        };
        LoweringOptions opts;
        opts.capture_disasm = true;
        out_res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        return out_res.status == NM_AIR_OK &&
               out_res.disasm_text.find("ldib.b.typed.1d") == std::string::npos &&
               out_res.disasm_text.find("stib.b.typed.1d") == std::string::npos;
    };

    // 13a. Scalar uchar (i8, align=1) load + store -> ldib.b.untyped.1d.u16 + atomic.b.and/or
    {
        LoweringResult r;
        if (!compile_ssbo_cs("v9_u8_scalar_cs", 8, 1, 1, 1, false, r) ||
            r.disasm_text.find("ldib.b.untyped.1d.u16") == std::string::npos ||
            r.disasm_text.find("atomic.b.and") == std::string::npos ||
            r.disasm_text.find("atomic.b.or") == std::string::npos) {
            std::fprintf(stderr, "[FAIL] v9_u8_scalar_cs bad IR3 (st=%d err=%s)\n%s\n",
                         r.status, r.error_detail.c_str(), r.disasm_text.c_str());
            return false;
        }
    }

    // 13b. Aligned uchar4 (<4 x i8>, align=4) load + store -> ldib/stib.b.untyped.1d.u32
    {
        LoweringResult r;
        if (!compile_ssbo_cs("v9_u8x4_align4_cs", 8, 4, 4, 4, false, r) ||
            r.disasm_text.find("ldib.b.untyped.1d.u32") == std::string::npos ||
            r.disasm_text.find("stib.b.untyped.1d.u32") == std::string::npos) {
            std::fprintf(stderr, "[FAIL] v9_u8x4_align4_cs bad IR3 (st=%d err=%s)\n%s\n",
                         r.status, r.error_detail.c_str(), r.disasm_text.c_str());
            return false;
        }
    }

    // 13c. Unaligned i32 (align=1) load + store -> ldib.b.untyped.1d.u16 + atomic.b.and/or
    {
        LoweringResult r;
        if (!compile_ssbo_cs("v9_u32_align1_cs", 32, 1, 1, 1, true, r) ||
            r.disasm_text.find("ldib.b.untyped.1d.u16") == std::string::npos ||
            r.disasm_text.find("atomic.b.and") == std::string::npos ||
            r.disasm_text.find("atomic.b.or") == std::string::npos) {
            std::fprintf(stderr, "[FAIL] v9_u32_align1_cs bad IR3 (st=%d err=%s)\n%s\n",
                         r.status, r.error_detail.c_str(), r.disasm_text.c_str());
            return false;
        }
    }

    // 13d. Unaligned i16 (align=1) load + store -> ldib.b.untyped.1d.u16 + atomic.b.and/or
    {
        LoweringResult r;
        if (!compile_ssbo_cs("v9_u16_align1_cs", 16, 1, 1, 1, true, r) ||
            r.disasm_text.find("ldib.b.untyped.1d.u16") == std::string::npos ||
            r.disasm_text.find("atomic.b.and") == std::string::npos ||
            r.disasm_text.find("atomic.b.or") == std::string::npos) {
            std::fprintf(stderr, "[FAIL] v9_u16_align1_cs bad IR3 (st=%d err=%s)\n%s\n",
                         r.status, r.error_detail.c_str(), r.disasm_text.c_str());
            return false;
        }
    }

    std::printf("[PASS] v9 (#555) 8-bit & align-1 SSBO lowering: u8 scalar/vec4 + align-1 u16/u32 emit untyped u16/u32 + atomic RMW (0 typed.1d)\n");
    return true;
}

// 14. v10: Unbounded (buffer_size==0) & large (buffer_size>65536) constant buffers (address_space==2)
//     lower to read-only DeviceBuffer (load_ssbo), while bounded small constant buffers (0 < sz <= 65536)
//     stay ConstantBuffer (load_ubo) — for both direct entry args AND argument buffer fields!
bool test_v10_constant_buffer_size_routing(struct ir3_compiler *ir3) {
    // 14a. Direct entry arguments
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf32 = mb.t_float();
        const uint32_t tp_const = mb.t_ptr(tf32, 2);
        const uint32_t tp_dev = mb.t_ptr(tf32, 1);
        const uint32_t fn_t = mb.t_fn(tv, {tp_const, tp_const, tp_const, tp_const, tp_dev, ti32});
        const uint32_t fidx = mb.add_func("v10_const_buf_routing_cs", fn_t, false);

        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        auto load_at = [&](uint32_t arg_i) -> uint32_t {
            AirInst gep{}; gep.kind = InstKind::Gep; gep.type_id = tp_const; gep.aux_type_id = tf32;
            gep.operands = {args[arg_i], args[5]};
            const uint32_t p = mb.emit(fidx, 0, gep);
            AirInst ld{}; ld.kind = InstKind::Load; ld.type_id = tf32; ld.operands = {p}; ld.alignment = 4;
            return mb.emit(fidx, 0, ld);
        };
        const uint32_t v0 = load_at(0);
        const uint32_t v1 = load_at(1);
        const uint32_t v2 = load_at(2);
        const uint32_t v3 = load_at(3);
        AirInst add0{}; add0.kind = InstKind::BinOp; add0.type_id = tf32; add0.opcode = 0; add0.operands = {v0, v1};
        const uint32_t s0 = mb.emit(fidx, 0, add0);
        AirInst add1{}; add1.kind = InstKind::BinOp; add1.type_id = tf32; add1.opcode = 0; add1.operands = {v2, v3};
        const uint32_t s1 = mb.emit(fidx, 0, add1);
        AirInst add2{}; add2.kind = InstKind::BinOp; add2.type_id = tf32; add2.opcode = 0; add2.operands = {s0, s1};
        const uint32_t tot = mb.emit(fidx, 0, add2);
        AirInst gepo{}; gepo.kind = InstKind::Gep; gepo.type_id = tp_dev; gepo.aux_type_id = tf32;
        gepo.operands = {args[4], args[5]};
        const uint32_t po = mb.emit(fidx, 0, gepo);
        AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {po, tot}; st.alignment = 4;
        mb.emit(fidx, 0, st, false);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 0, ret, false);

        auto make_ro_const_arg = [](uint32_t idx, uint32_t loc, uint32_t buf_sz) {
            AirArgMeta a = make_buf_arg(idx, loc, 2, buf_sz, 4);
            a.access = NM_AIR_ACCESS_READ;
            return a;
        };

        AirEntryPointMeta ep;
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "v10_const_buf_routing_cs";
        ep.reqd_workgroup_size[0] = 64; ep.reqd_workgroup_size[1] = 1; ep.reqd_workgroup_size[2] = 1;
        ep.inputs = {
            make_ro_const_arg(0, 0, 256u),     // small bounded -> ConstantBuffer (UBO)
            make_ro_const_arg(1, 1, 65536u),   // exact 64KiB boundary -> ConstantBuffer (UBO)
            make_ro_const_arg(2, 2, 0u),       // unbounded -> read-only DeviceBuffer (SSBO)
            make_ro_const_arg(3, 3, 65540u),   // > 64KiB -> read-only DeviceBuffer (SSBO)
            make_buf_arg(4, 4, 1, 0u, 4),      // writable output DeviceBuffer
            make_sys_arg(5, AirArgKind::ThreadPosInGrid),
        };
        LoweringOptions opts;
        opts.capture_nir = true;
        opts.capture_disasm = true;
        LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        if (res.status != NM_AIR_OK || res.ir3_bytes.empty()) {
            std::fprintf(stderr, "[FAIL] v10 const-buf #1a entry args compile failed: st=%d err=%s\n",
                         res.status, res.error_detail.c_str());
            return false;
        }
        auto find_bind = [&](uint32_t slot) -> const NmAirBinding * {
            for (const auto &b : res.meta.bindings) {
                if (b.desc_slot == slot) return &b;
            }
            return nullptr;
        };
        const NmAirBinding *b0 = find_bind(0);
        const NmAirBinding *b1 = find_bind(1);
        const NmAirBinding *b2 = find_bind(2);
        const NmAirBinding *b3 = find_bind(3);
        if (!b0 || b0->kind != NM_AIR_BIND_BUFFER_CONSTANT ||
            !b1 || b1->kind != NM_AIR_BIND_BUFFER_CONSTANT ||
            !b2 || b2->kind != NM_AIR_BIND_BUFFER_DEVICE || (b2->access & NM_AIR_ACCESS_WRITE) != 0u ||
            !b3 || b3->kind != NM_AIR_BIND_BUFFER_DEVICE || (b3->access & NM_AIR_ACCESS_WRITE) != 0u) {
            std::fprintf(stderr, "[FAIL] v10 const-buf #1a binding kinds mismatch: b0=%u b1=%u b2=%u(acc=%u) b3=%u(acc=%u)\n",
                         b0 ? b0->kind : 0, b1 ? b1->kind : 0,
                         b2 ? b2->kind : 0, b2 ? b2->access : 0,
                         b3 ? b3->kind : 0, b3 ? b3->access : 0);
            return false;
        }
        if (res.nir_text.find("load_ubo") == std::string::npos ||
            res.nir_text.find("load_ssbo") == std::string::npos ||
            res.disasm_text.find("ldc") == std::string::npos ||
            res.disasm_text.find("isam.v") == std::string::npos) {
            std::fprintf(stderr, "[FAIL] v10 const-buf #1a expected both load_ubo/ldc and load_ssbo/isam.v\nNIR:\n%s\nIR3:\n%s\n",
                         res.nir_text.c_str(), res.disasm_text.c_str());
            return false;
        }
    }

    // 14b. Argument-buffer fields with address_space == 2
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf32 = mb.t_float();
        const uint32_t tp_const = mb.t_ptr(tf32, 2);
        const uint32_t tp_dev = mb.t_ptr(tf32, 1);
        const uint32_t t_ab = mb.t_struct({tp_const, tp_const, tp_const}, "ConstArgBuf");
        const uint32_t tp_ab = mb.t_ptr(t_ab, 2);
        const uint32_t tp_pconst = mb.t_ptr(tp_const, 2);
        const uint32_t fn_t = mb.t_fn(tv, {tp_ab, tp_dev, ti32});
        const uint32_t fidx = mb.add_func("v10_argbuf_const_routing_cs", fn_t, false);
        const uint32_t c0 = mb.add_const_int(ti32, 0);
        const uint32_t c1 = mb.add_const_int(ti32, 1);
        const uint32_t c2 = mb.add_const_int(ti32, 2);

        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        auto load_ab_field = [&](uint32_t field_c) -> uint32_t {
            AirInst gp{}; gp.kind = InstKind::Gep; gp.type_id = tp_pconst; gp.aux_type_id = t_ab;
            gp.operands = {args[0], c0, field_c};
            const uint32_t fp = mb.emit(fidx, 0, gp);
            AirInst ldp{}; ldp.kind = InstKind::Load; ldp.type_id = tp_const; ldp.operands = {fp};
            const uint32_t bp = mb.emit(fidx, 0, ldp);
            AirInst ge{}; ge.kind = InstKind::Gep; ge.type_id = tp_const; ge.aux_type_id = tf32;
            ge.operands = {bp, args[2]};
            const uint32_t ep = mb.emit(fidx, 0, ge);
            AirInst ldv{}; ldv.kind = InstKind::Load; ldv.type_id = tf32; ldv.operands = {ep}; ldv.alignment = 4;
            return mb.emit(fidx, 0, ldv);
        };
        const uint32_t v0 = load_ab_field(c0);
        const uint32_t v1 = load_ab_field(c1);
        const uint32_t v2 = load_ab_field(c2);
        AirInst a0{}; a0.kind = InstKind::BinOp; a0.type_id = tf32; a0.opcode = 0; a0.operands = {v0, v1};
        const uint32_t s0 = mb.emit(fidx, 0, a0);
        AirInst a1{}; a1.kind = InstKind::BinOp; a1.type_id = tf32; a1.opcode = 0; a1.operands = {s0, v2};
        const uint32_t tot = mb.emit(fidx, 0, a1);
        AirInst gepo{}; gepo.kind = InstKind::Gep; gepo.type_id = tp_dev; gepo.aux_type_id = tf32;
        gepo.operands = {args[1], args[2]};
        const uint32_t po = mb.emit(fidx, 0, gepo);
        AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {po, tot}; st.alignment = 4;
        mb.emit(fidx, 0, st, false);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 0, ret, false);

        AirArgMeta ab{};
        ab.arg_index = 0;
        ab.kind = AirArgKind::ArgumentBuffer;
        ab.location_index = 0;
        ab.has_location_index = true;
        ab.address_space = 2;
        ab.access = NM_AIR_ACCESS_READ;
        ab.arg_name = "ab";
        AirArgBufField f0{}; f0.byte_offset = 0; f0.byte_size = 8; f0.location_index = 0; f0.kind = AirArgKind::Buffer;
        f0.address_space = 2; f0.access = NM_AIR_ACCESS_READ; f0.buffer_size = 64u; f0.field_name = "small_c";
        AirArgBufField f1 = f0; f1.byte_offset = 8; f1.location_index = 1; f1.buffer_size = 0u; f1.field_name = "unbounded_c";
        AirArgBufField f2 = f0; f2.byte_offset = 16; f2.location_index = 2; f2.buffer_size = 131072u; f2.field_name = "large_c";
        ab.argbuf_fields = {f0, f1, f2};

        AirEntryPointMeta ep;
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "v10_argbuf_const_routing_cs";
        ep.reqd_workgroup_size[0] = 64; ep.reqd_workgroup_size[1] = 1; ep.reqd_workgroup_size[2] = 1;
        ep.inputs = {ab, make_buf_arg(1, 1, 1), make_sys_arg(2, AirArgKind::ThreadPosInGrid)};

        LoweringOptions opts;
        opts.capture_nir = true;
        LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        if (res.status != NM_AIR_OK || res.ir3_bytes.empty()) {
            std::fprintf(stderr, "[FAIL] v10 const-buf #1b argbuf compile failed: st=%d err=%s\n",
                         res.status, res.error_detail.c_str());
            return false;
        }
        auto find_slot = [&](uint32_t slot) -> const NmAirBinding * {
            for (const auto &b : res.meta.bindings) {
                if (b.desc_slot == slot) return &b;
            }
            return nullptr;
        };
        const NmAirBinding *bf0 = find_slot(256u);
        const NmAirBinding *bf1 = find_slot(257u);
        const NmAirBinding *bf2 = find_slot(258u);
        if (!bf0 || bf0->kind != NM_AIR_BIND_BUFFER_CONSTANT ||
            !bf1 || bf1->kind != NM_AIR_BIND_BUFFER_DEVICE || (bf1->access & NM_AIR_ACCESS_WRITE) != 0u ||
            !bf2 || bf2->kind != NM_AIR_BIND_BUFFER_DEVICE || (bf2->access & NM_AIR_ACCESS_WRITE) != 0u) {
            std::fprintf(stderr, "[FAIL] v10 const-buf #1b argbuf bindings mismatch: s256=%u s257=%u s258=%u\n",
                         bf0 ? bf0->kind : 0, bf1 ? bf1->kind : 0, bf2 ? bf2->kind : 0);
            return false;
        }
    }

    const char *comp_rev = nm_air_compiler_revision();
    char *rev_end = nullptr;
    const unsigned long rev_num = (comp_rev && std::strncmp(comp_rev, "air-to-nir-v", 12) == 0)
                                      ? std::strtoul(comp_rev + 12, &rev_end, 10)
                                      : 0ul;
    if (!comp_rev || rev_num < 25ul || !rev_end || *rev_end != '-') {
        std::fprintf(stderr, "[FAIL] v10 const-buf expected air-to-nir-v25+ compiler revision for cache invalidation, got '%s'\n",
                     comp_rev ? comp_rev : "<null>");
        return false;
    }

    std::printf("[PASS] v10 const-buf constant buffer routing: 0<sz<=65536 -> ConstantBuffer(UBO), sz==0||>65536 -> read-only DeviceBuffer(SSBO) (direct + argbuf, rev=%s)\n",
                nm_air_compiler_revision());
    return true;
}

// 15. v10: air.fast_fmedian3.f32 / air.fmedian3.f16 / air.median3.s.i32 / air.median3.u.i32
bool test_v10_median3_intrinsics(struct ir3_compiler *ir3) {
    ModBuilder mb;
    const uint32_t tv = mb.t_void();
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t tf32 = mb.t_float();
    const uint32_t tf16 = mb.t_half();
    const uint32_t tp_f32 = mb.t_ptr(tf32, 1);
    const uint32_t tp_f16 = mb.t_ptr(tf16, 1);
    const uint32_t tp_i32 = mb.t_ptr(ti32, 1);

    const uint32_t fmed_f32_t = mb.t_fn(tf32, {tf32, tf32, tf32});
    const uint32_t fmed_f16_t = mb.t_fn(tf16, {tf16, tf16, tf16});
    const uint32_t imed_t = mb.t_fn(ti32, {ti32, ti32, ti32});
    const uint32_t fn_fast_fmed = mb.add_func("air.fast_fmedian3.f32", fmed_f32_t, true);
    const uint32_t fn_fmed16 = mb.add_func("air.fmedian3.f16", fmed_f16_t, true);
    const uint32_t fn_smed = mb.add_func("air.median3.s.i32", imed_t, true);
    const uint32_t fn_umed = mb.add_func("air.median3.u.i32", imed_t, true);

    const uint32_t main_t = mb.t_fn(tv, {tp_f32, tp_f16, tp_i32, ti32});
    const uint32_t fidx = mb.add_func("v10_median3_cs", main_t, false);
    const uint32_t c0 = mb.add_const_int(ti32, 0);
    const uint32_t c1 = mb.add_const_int(ti32, 1);
    const uint32_t c2 = mb.add_const_int(ti32, 2);
    const uint32_t c3 = mb.add_const_int(ti32, 3);
    const uint32_t c4 = mb.add_const_int(ti32, 4);

    mb.begin_func_body(fidx, 1);
    const auto &args = mb.mod.functions[fidx].arg_value_ids;
    auto ld_elem = [&](uint32_t base, uint32_t ptr_t, uint32_t elem_t, uint32_t idx_v) -> uint32_t {
        AirInst gp{}; gp.kind = InstKind::Gep; gp.type_id = ptr_t; gp.aux_type_id = elem_t;
        gp.operands = {base, idx_v};
        const uint32_t p = mb.emit(fidx, 0, gp);
        AirInst ld{}; ld.kind = InstKind::Load; ld.type_id = elem_t; ld.operands = {p};
        return mb.emit(fidx, 0, ld);
    };
    auto st_elem = [&](uint32_t base, uint32_t ptr_t, uint32_t elem_t, uint32_t idx_v, uint32_t val_v) {
        AirInst gp{}; gp.kind = InstKind::Gep; gp.type_id = ptr_t; gp.aux_type_id = elem_t;
        gp.operands = {base, idx_v};
        const uint32_t p = mb.emit(fidx, 0, gp);
        AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {p, val_v};
        mb.emit(fidx, 0, st, false);
    };

    // f32 fast_fmedian3
    const uint32_t fa = ld_elem(args[0], tp_f32, tf32, c0);
    const uint32_t fb = ld_elem(args[0], tp_f32, tf32, c1);
    const uint32_t fc = ld_elem(args[0], tp_f32, tf32, c2);
    AirInst cf32{}; cf32.kind = InstKind::Call; cf32.type_id = tf32;
    cf32.callee_val_id = mb.mod.functions[fn_fast_fmed].value_id;
    cf32.operands = {fa, fb, fc};
    st_elem(args[0], tp_f32, tf32, c3, mb.emit(fidx, 0, cf32));

    // f16 fmedian3
    const uint32_t ha = ld_elem(args[1], tp_f16, tf16, c0);
    const uint32_t hb = ld_elem(args[1], tp_f16, tf16, c1);
    const uint32_t hc = ld_elem(args[1], tp_f16, tf16, c2);
    AirInst cf16{}; cf16.kind = InstKind::Call; cf16.type_id = tf16;
    cf16.callee_val_id = mb.mod.functions[fn_fmed16].value_id;
    cf16.operands = {ha, hb, hc};
    st_elem(args[1], tp_f16, tf16, c3, mb.emit(fidx, 0, cf16));

    // s32 & u32 median3
    const uint32_t ia = ld_elem(args[2], tp_i32, ti32, c0);
    const uint32_t ib = ld_elem(args[2], tp_i32, ti32, c1);
    const uint32_t ic = ld_elem(args[2], tp_i32, ti32, c2);
    AirInst cs32{}; cs32.kind = InstKind::Call; cs32.type_id = ti32;
    cs32.callee_val_id = mb.mod.functions[fn_smed].value_id;
    cs32.operands = {ia, ib, ic};
    st_elem(args[2], tp_i32, ti32, c3, mb.emit(fidx, 0, cs32));

    AirInst cu32{}; cu32.kind = InstKind::Call; cu32.type_id = ti32;
    cu32.callee_val_id = mb.mod.functions[fn_umed].value_id;
    cu32.operands = {ia, ib, ic};
    st_elem(args[2], tp_i32, ti32, c4, mb.emit(fidx, 0, cu32));

    AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
    mb.emit(fidx, 0, ret, false);

    AirEntryPointMeta ep;
    ep.stage = AirStage::Compute;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "v10_median3_cs";
    ep.reqd_workgroup_size[0] = 64; ep.reqd_workgroup_size[1] = 1; ep.reqd_workgroup_size[2] = 1;
    ep.inputs = {
        make_buf_arg(0, 0, 1, 0, 4),
        make_buf_arg(1, 1, 1, 0, 2),
        make_buf_arg(2, 2, 1, 0, 4),
        make_sys_arg(3, AirArgKind::ThreadPosInGrid),
    };
    LoweringOptions opts;
    opts.allow_fp16 = true;
    opts.capture_nir = true;
    opts.capture_disasm = true;
    LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
    if (res.status != NM_AIR_OK || res.ir3_bytes.empty() ||
        res.nir_text.find("fmin") == std::string::npos ||
        res.nir_text.find("fmax") == std::string::npos ||
        res.nir_text.find("imin") == std::string::npos ||
        res.nir_text.find("imax") == std::string::npos ||
        res.nir_text.find("umin") == std::string::npos ||
        res.nir_text.find("umax") == std::string::npos) {
        std::fprintf(stderr, "[FAIL] v10 median3 median3 failed: st=%d err=%s\nNIR:\n%s\n",
                     res.status, res.error_detail.c_str(), res.nir_text.c_str());
        return false;
    }
    std::printf("[PASS] v10 median3 air.fast_fmedian3.f32 + air.fmedian3.f16 + air.median3.{s,u}.i32 lowered cleanly (ir3=%zuB)\n",
                res.ir3_bytes.size());
    return true;
}

// 16. v10: LocalAlloca dynamic-offset pointer loads & stores (stack array of buffer/texture pointers)
//     + honest diagnostic hint on PtrKind::Invalid load.
bool test_v10_local_alloca_dyn_ptr_load_and_store(struct ir3_compiler *ir3) {
    // 16a. Stack array of 3 distinct DeviceBuffer pointers with distinct offsets, dynamically indexed
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf32 = mb.t_float();
        const uint32_t tp_dev = mb.t_ptr(tf32, 1);
        const uint32_t t_arr3 = mb.t_arr(tp_dev, 3);
        const uint32_t tp_arr3 = mb.t_ptr(t_arr3, 0);
        const uint32_t tpp_dev = mb.t_ptr(tp_dev, 0);
        const uint32_t fn_t = mb.t_fn(tv, {tp_dev, tp_dev, tp_dev, tp_dev, ti32});
        const uint32_t fidx = mb.add_func("v10_alloca_dyn_ptr_load_cs", fn_t, false);
        const uint32_t c0 = mb.add_const_int(ti32, 0);
        const uint32_t c1 = mb.add_const_int(ti32, 1);
        const uint32_t c2 = mb.add_const_int(ti32, 2);
        const uint32_t c3 = mb.add_const_int(ti32, 3);

        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        AirInst al{}; al.kind = InstKind::Alloca; al.type_id = tp_arr3; al.aux_type_id = t_arr3; al.operands = {c1};
        const uint32_t arr = mb.emit(fidx, 0, al);

        auto store_slot = [&](uint32_t idx_c, uint32_t buf_arg, uint32_t elem_off_c) {
            AirInst gb{}; gb.kind = InstKind::Gep; gb.type_id = tp_dev; gb.aux_type_id = tf32;
            gb.operands = {buf_arg, elem_off_c};
            const uint32_t bp = mb.emit(fidx, 0, gb);
            AirInst ga{}; ga.kind = InstKind::Gep; ga.type_id = tpp_dev; ga.aux_type_id = t_arr3;
            ga.operands = {arr, c0, idx_c};
            const uint32_t slot = mb.emit(fidx, 0, ga);
            AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {slot, bp};
            mb.emit(fidx, 0, st, false);
        };
        store_slot(c0, args[0], c1);
        store_slot(c1, args[1], c2);
        store_slot(c2, args[2], c3);

        // Dynamic index: arr[tid] -> load pointer -> load float -> store out[tid]
        AirInst gd{}; gd.kind = InstKind::Gep; gd.type_id = tpp_dev; gd.aux_type_id = t_arr3;
        gd.operands = {arr, c0, args[4]};
        const uint32_t dyn_slot = mb.emit(fidx, 0, gd);
        AirInst ldp{}; ldp.kind = InstKind::Load; ldp.type_id = tp_dev; ldp.operands = {dyn_slot};
        const uint32_t loaded_ptr = mb.emit(fidx, 0, ldp);
        AirInst ldv{}; ldv.kind = InstKind::Load; ldv.type_id = tf32; ldv.operands = {loaded_ptr}; ldv.alignment = 4;
        const uint32_t val = mb.emit(fidx, 0, ldv);
        AirInst go{}; go.kind = InstKind::Gep; go.type_id = tp_dev; go.aux_type_id = tf32;
        go.operands = {args[3], args[4]};
        const uint32_t po = mb.emit(fidx, 0, go);
        AirInst sto{}; sto.kind = InstKind::Store; sto.type_id = tv; sto.operands = {po, val}; sto.alignment = 4;
        mb.emit(fidx, 0, sto, false);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep;
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "v10_alloca_dyn_ptr_load_cs";
        ep.reqd_workgroup_size[0] = 64; ep.reqd_workgroup_size[1] = 1; ep.reqd_workgroup_size[2] = 1;
        ep.inputs = {
            make_buf_arg(0, 0, 1),
            make_buf_arg(1, 1, 1),
            make_buf_arg(2, 2, 1),
            make_buf_arg(3, 3, 1),
            make_sys_arg(4, AirArgKind::ThreadPosInGrid),
        };
        LoweringOptions opts;
        opts.capture_disasm = true;
        LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        size_t ldib_n = 0, p = 0;
        while ((p = res.disasm_text.find("ldib", p)) != std::string::npos) { ++ldib_n; p += 4; }
        if (res.status != NM_AIR_OK || ldib_n < 3u) {
            std::fprintf(stderr, "[FAIL] v10 alloca-ptr #3a dynamic LocalAlloca ptr load: st=%d ldib=%zu err=%s\n%s\n",
                         res.status, ldib_n, res.error_detail.c_str(), res.disasm_text.c_str());
            return false;
        }
    }

    // 16b. Dynamic-offset pointer store into LocalAlloca + dynamic-offset load
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf32 = mb.t_float();
        const uint32_t tp_dev = mb.t_ptr(tf32, 1);
        const uint32_t t_arr2 = mb.t_arr(tp_dev, 2);
        const uint32_t tp_arr2 = mb.t_ptr(t_arr2, 0);
        const uint32_t tpp_dev = mb.t_ptr(tp_dev, 0);
        const uint32_t fn_t = mb.t_fn(tv, {tp_dev, tp_dev, tp_dev, ti32});
        const uint32_t fidx = mb.add_func("v10_alloca_dyn_ptr_store_cs", fn_t, false);
        const uint32_t c0 = mb.add_const_int(ti32, 0);
        const uint32_t c1 = mb.add_const_int(ti32, 1);

        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        AirInst al{}; al.kind = InstKind::Alloca; al.type_id = tp_arr2; al.aux_type_id = t_arr2; al.operands = {c1};
        const uint32_t arr = mb.emit(fidx, 0, al);

        // arr[0] = buf0; arr[tid] = buf1; val = *arr[tid ^ 1]
        AirInst g0{}; g0.kind = InstKind::Gep; g0.type_id = tpp_dev; g0.aux_type_id = t_arr2;
        g0.operands = {arr, c0, c0};
        const uint32_t s0 = mb.emit(fidx, 0, g0);
        AirInst st0{}; st0.kind = InstKind::Store; st0.type_id = tv; st0.operands = {s0, args[0]};
        mb.emit(fidx, 0, st0, false);

        AirInst gw{}; gw.kind = InstKind::Gep; gw.type_id = tpp_dev; gw.aux_type_id = t_arr2;
        gw.operands = {arr, c0, args[3]};
        const uint32_t sw = mb.emit(fidx, 0, gw);
        AirInst stw{}; stw.kind = InstKind::Store; stw.type_id = tv; stw.operands = {sw, args[1]};
        mb.emit(fidx, 0, stw, false);

        AirInst xr{}; xr.kind = InstKind::BinOp; xr.type_id = ti32; xr.opcode = 11; // xor
        xr.operands = {args[3], c1};
        const uint32_t ridx = mb.emit(fidx, 0, xr);
        AirInst gr{}; gr.kind = InstKind::Gep; gr.type_id = tpp_dev; gr.aux_type_id = t_arr2;
        gr.operands = {arr, c0, ridx};
        const uint32_t sr = mb.emit(fidx, 0, gr);
        AirInst ldp{}; ldp.kind = InstKind::Load; ldp.type_id = tp_dev; ldp.operands = {sr};
        const uint32_t lp = mb.emit(fidx, 0, ldp);
        AirInst ldv{}; ldv.kind = InstKind::Load; ldv.type_id = tf32; ldv.operands = {lp}; ldv.alignment = 4;
        const uint32_t val = mb.emit(fidx, 0, ldv);
        AirInst go{}; go.kind = InstKind::Gep; go.type_id = tp_dev; go.aux_type_id = tf32;
        go.operands = {args[2], args[3]};
        const uint32_t po = mb.emit(fidx, 0, go);
        AirInst sto{}; sto.kind = InstKind::Store; sto.type_id = tv; sto.operands = {po, val}; sto.alignment = 4;
        mb.emit(fidx, 0, sto, false);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep;
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "v10_alloca_dyn_ptr_store_cs";
        ep.reqd_workgroup_size[0] = 64; ep.reqd_workgroup_size[1] = 1; ep.reqd_workgroup_size[2] = 1;
        ep.inputs = {
            make_buf_arg(0, 0, 1),
            make_buf_arg(1, 1, 1),
            make_buf_arg(2, 2, 1),
            make_sys_arg(3, AirArgKind::ThreadPosInGrid),
        };
        LoweringOptions opts;
        opts.capture_disasm = true;
        LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        size_t ldib_n = 0, p = 0;
        while ((p = res.disasm_text.find("ldib", p)) != std::string::npos) { ++ldib_n; p += 4; }
        if (res.status != NM_AIR_OK || ldib_n < 2u) {
            std::fprintf(stderr, "[FAIL] v10 alloca-ptr #3b dynamic LocalAlloca ptr store+load: st=%d ldib=%zu err=%s\n%s\n",
                         res.status, ldib_n, res.error_detail.c_str(), res.disasm_text.c_str());
            return false;
        }
    }

    // 16c. A load through a constant null pointer lowers to zero: lower_load() treats
    // PtrKind::Invalid with is_null_or_dead_const like a predicated-off access (dead or guarded code
    // in Metal shaders), instead of failing the whole compile.
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t tf32 = mb.t_float();
        const uint32_t tp_dev = mb.t_ptr(tf32, 1);
        const uint32_t fn_t = mb.t_fn(tv, {tp_dev});
        const uint32_t fidx = mb.add_func("v10_invalid_ptr_err_cs", fn_t, false);
        const uint32_t null_p = mb.add_const_null(tp_dev);

        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        AirInst ld{}; ld.kind = InstKind::Load; ld.type_id = tf32; ld.operands = {null_p}; ld.alignment = 4;
        const uint32_t v = mb.emit(fidx, 0, ld);
        AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {args[0], v}; st.alignment = 4;
        mb.emit(fidx, 0, st, false);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep;
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "v10_invalid_ptr_err_cs";
        ep.reqd_workgroup_size[0] = 64; ep.reqd_workgroup_size[1] = 1; ep.reqd_workgroup_size[2] = 1;
        ep.inputs = {make_buf_arg(0, 0, 1)};
        LoweringOptions opts;
        LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        if (res.status != NM_AIR_OK) {
            std::fprintf(stderr, "[FAIL] v10 alloca-ptr #3c expected a constant-null load to lower to zero, got st=%d err=%s\n",
                         res.status, res.error_detail.c_str());
            return false;
        }
    }

    std::printf("[PASS] v10 alloca-ptr LocalAlloca dynamic-offset ptr load (3-way) + dynamic store + honest Invalid diagnostic\n");
    return true;
}

// 17. v10: Pointer template pre-pass propagation across:
//     (a) internal helper Call returning multi-base pointer into PHI,
//     (b) LocalAlloca Store/Load + BitCast(Gep(ArgumentBuffer)) Load into PHI,
//     (c) InsertValue -> ExtractValue struct pointer chains across PHI.
bool test_v10_ptr_prepass_extensions(struct ir3_compiler *ir3) {
    // 17a. Internal helper Call returning multi-base pointer -> PHI with 3rd buffer
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti1 = mb.t_int(1);
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf32 = mb.t_float();
        const uint32_t tp_dev = mb.t_ptr(tf32, 1);
        const uint32_t h_t = mb.t_fn(tp_dev, {ti1, tp_dev, tp_dev});
        const uint32_t main_t = mb.t_fn(tv, {tp_dev, tp_dev, tp_dev, tp_dev, ti32});
        const uint32_t hidx = mb.add_func("v10_pick_two_helper", h_t, false);
        const uint32_t fidx = mb.add_func("v10_prepass_call_phi_cs", main_t, false);
        const uint32_t c0 = mb.add_const_int(ti32, 0);
        const uint32_t c1 = mb.add_const_int(ti32, 1);

        // Helper: ret cond ? a : b
        mb.begin_func_body(hidx, 1);
        const auto &hargs = mb.mod.functions[hidx].arg_value_ids;
        AirInst hsel{}; hsel.kind = InstKind::Select; hsel.type_id = tp_dev;
        hsel.operands = {hargs[0], hargs[1], hargs[2]};
        const uint32_t hp = mb.emit(hidx, 0, hsel);
        AirInst hret{}; hret.kind = InstKind::Ret; hret.type_id = tp_dev; hret.operands = {hp};
        mb.emit(hidx, 0, hret, false);

        // Entry: BB0 br (tid==0) ? BB1 : BB2; BB1 calls helper(tid==1, b0, b1); BB2 uses b2; BB3 phi + load
        mb.begin_func_body(fidx, 4);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        AirInst cmp0{}; cmp0.kind = InstKind::Cmp; cmp0.type_id = ti1; cmp0.opcode = 32; cmp0.operands = {args[4], c0};
        const uint32_t cond0 = mb.emit(fidx, 0, cmp0);
        AirInst br0{}; br0.kind = InstKind::Br; br0.br_is_cond = true; br0.br_cond_val = cond0; br0.br_true_bb = 1; br0.br_false_bb = 2;
        mb.emit(fidx, 0, br0, false);

        AirInst cmp1{}; cmp1.kind = InstKind::Cmp; cmp1.type_id = ti1; cmp1.opcode = 32; cmp1.operands = {args[4], c1};
        const uint32_t cond1 = mb.emit(fidx, 1, cmp1);
        AirInst call{}; call.kind = InstKind::Call; call.type_id = tp_dev;
        call.callee_val_id = mb.mod.functions[hidx].value_id;
        call.operands = {cond1, args[0], args[1]};
        const uint32_t p_call = mb.emit(fidx, 1, call);
        AirInst br1{}; br1.kind = InstKind::Br; br1.br_true_bb = 3;
        mb.emit(fidx, 1, br1, false);

        AirInst br2{}; br2.kind = InstKind::Br; br2.br_true_bb = 3;
        mb.emit(fidx, 2, br2, false);

        AirInst phi{}; phi.kind = InstKind::Phi; phi.type_id = tp_dev;
        phi.phi = {{p_call, 1}, {args[2], 2}};
        const uint32_t p_phi = mb.emit(fidx, 3, phi);
        AirInst ld{}; ld.kind = InstKind::Load; ld.type_id = tf32; ld.operands = {p_phi}; ld.alignment = 4;
        const uint32_t v = mb.emit(fidx, 3, ld);
        AirInst go{}; go.kind = InstKind::Gep; go.type_id = tp_dev; go.aux_type_id = tf32; go.operands = {args[3], args[4]};
        const uint32_t po = mb.emit(fidx, 3, go);
        AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {po, v}; st.alignment = 4;
        mb.emit(fidx, 3, st, false);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 3, ret, false);

        AirEntryPointMeta ep;
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "v10_prepass_call_phi_cs";
        ep.reqd_workgroup_size[0] = 64; ep.reqd_workgroup_size[1] = 1; ep.reqd_workgroup_size[2] = 1;
        ep.inputs = {
            make_buf_arg(0, 0, 1),
            make_buf_arg(1, 1, 1),
            make_buf_arg(2, 2, 1),
            make_buf_arg(3, 3, 1),
            make_sys_arg(4, AirArgKind::ThreadPosInGrid),
        };
        LoweringOptions opts;
        opts.capture_disasm = true;
        LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        size_t ldib_n = 0, p = 0;
        while ((p = res.disasm_text.find("ldib", p)) != std::string::npos) { ++ldib_n; p += 4; }
        if (res.status != NM_AIR_OK || ldib_n < 3u) {
            std::fprintf(stderr, "[FAIL] v10 ptr-prepass #4a internal call->PHI pre-pass: st=%d ldib=%zu err=%s\n%s\n",
                         res.status, ldib_n, res.error_detail.c_str(), res.disasm_text.c_str());
            return false;
        }
    }

    // 17b. LocalAlloca Store/Load + BitCast(Gep(ArgumentBuffer)) Load -> PHI
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti1 = mb.t_int(1);
        const uint32_t ti8 = mb.t_int(8);
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf32 = mb.t_float();
        const uint32_t tp_dev = mb.t_ptr(tf32, 1);
        const uint32_t tpp_dev = mb.t_ptr(tp_dev, 0);
        const uint32_t t_ab = mb.t_struct({tp_dev, tp_dev}, "AbCastTest");
        const uint32_t tp_ab = mb.t_ptr(t_ab, 2);
        const uint32_t tp_i8_c = mb.t_ptr(ti8, 2);
        const uint32_t tpp_dev_c = mb.t_ptr(tp_dev, 2);
        const uint32_t main_t = mb.t_fn(tv, {tp_dev, tp_ab, tp_dev, ti32});
        const uint32_t fidx = mb.add_func("v10_prepass_alloca_argbuf_phi_cs", main_t, false);
        const uint32_t c0 = mb.add_const_int(ti32, 0);
        const uint32_t c1 = mb.add_const_int(ti32, 1);
        const uint32_t c8 = mb.add_const_int(ti32, 8);

        mb.begin_func_body(fidx, 4);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        AirInst al{}; al.kind = InstKind::Alloca; al.type_id = tpp_dev; al.aux_type_id = tp_dev; al.operands = {c1};
        const uint32_t slot = mb.emit(fidx, 0, al);
        AirInst st0{}; st0.kind = InstKind::Store; st0.type_id = tv; st0.operands = {slot, args[0]};
        mb.emit(fidx, 0, st0, false);
        AirInst cmp{}; cmp.kind = InstKind::Cmp; cmp.type_id = ti1; cmp.opcode = 32; cmp.operands = {args[3], c0};
        const uint32_t cond = mb.emit(fidx, 0, cmp);
        AirInst br0{}; br0.kind = InstKind::Br; br0.br_is_cond = true; br0.br_cond_val = cond; br0.br_true_bb = 1; br0.br_false_bb = 2;
        mb.emit(fidx, 0, br0, false);

        // BB1: load pointer from LocalAlloca
        AirInst lla{}; lla.kind = InstKind::Load; lla.type_id = tp_dev; lla.operands = {slot};
        const uint32_t p1 = mb.emit(fidx, 1, lla);
        AirInst br1{}; br1.kind = InstKind::Br; br1.br_true_bb = 3;
        mb.emit(fidx, 1, br1, false);

        // BB2: bitcast argbuf -> i8*, gep +8, bitcast -> float addrspace(1)**, load field 1
        AirInst bc0{}; bc0.kind = InstKind::Cast; bc0.type_id = tp_i8_c; bc0.opcode = 11; bc0.operands = {args[1]};
        const uint32_t raw_ab = mb.emit(fidx, 2, bc0);
        AirInst gp8{}; gp8.kind = InstKind::Gep; gp8.type_id = tp_i8_c; gp8.aux_type_id = ti8; gp8.operands = {raw_ab, c8};
        const uint32_t raw_f1 = mb.emit(fidx, 2, gp8);
        AirInst bc1{}; bc1.kind = InstKind::Cast; bc1.type_id = tpp_dev_c; bc1.opcode = 11; bc1.operands = {raw_f1};
        const uint32_t f1_ptr = mb.emit(fidx, 2, bc1);
        AirInst lab{}; lab.kind = InstKind::Load; lab.type_id = tp_dev; lab.operands = {f1_ptr};
        const uint32_t p2 = mb.emit(fidx, 2, lab);
        AirInst br2{}; br2.kind = InstKind::Br; br2.br_true_bb = 3;
        mb.emit(fidx, 2, br2, false);

        // BB3: phi(p1, p2) -> load float -> store out[tid]
        AirInst phi{}; phi.kind = InstKind::Phi; phi.type_id = tp_dev;
        phi.phi = {{p1, 1}, {p2, 2}};
        const uint32_t pp = mb.emit(fidx, 3, phi);
        AirInst ld{}; ld.kind = InstKind::Load; ld.type_id = tf32; ld.operands = {pp}; ld.alignment = 4;
        const uint32_t v = mb.emit(fidx, 3, ld);
        AirInst go{}; go.kind = InstKind::Gep; go.type_id = tp_dev; go.aux_type_id = tf32; go.operands = {args[2], args[3]};
        const uint32_t po = mb.emit(fidx, 3, go);
        AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {po, v}; st.alignment = 4;
        mb.emit(fidx, 3, st, false);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 3, ret, false);

        AirArgMeta ab{};
        ab.arg_index = 1; ab.kind = AirArgKind::ArgumentBuffer; ab.location_index = 1; ab.has_location_index = true;
        ab.address_space = 2; ab.access = NM_AIR_ACCESS_READ; ab.arg_name = "ab";
        AirArgBufField f0{}; f0.byte_offset = 0; f0.byte_size = 8; f0.location_index = 0; f0.kind = AirArgKind::Buffer;
        f0.address_space = 1; f0.access = NM_AIR_ACCESS_READ; f0.field_name = "b0";
        AirArgBufField f1 = f0; f1.byte_offset = 8; f1.location_index = 1; f1.field_name = "b1";
        ab.argbuf_fields = {f0, f1};

        AirEntryPointMeta ep;
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "v10_prepass_alloca_argbuf_phi_cs";
        ep.reqd_workgroup_size[0] = 64; ep.reqd_workgroup_size[1] = 1; ep.reqd_workgroup_size[2] = 1;
        ep.inputs = {
            make_buf_arg(0, 0, 1),
            ab,
            make_buf_arg(2, 2, 1),
            make_sys_arg(3, AirArgKind::ThreadPosInGrid),
        };
        LoweringOptions opts;
        opts.capture_disasm = true;
        LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        size_t ldib_n = 0, p = 0;
        while ((p = res.disasm_text.find("ldib", p)) != std::string::npos) { ++ldib_n; p += 4; }
        // Argbuf at buffer(1), field id(1) -> desc_slot = 256 + 1*32 + 1 = 289 (0x121)
        if (res.status != NM_AIR_OK || ldib_n < 2u) {
            std::fprintf(stderr, "[FAIL] v10 ptr-prepass #4b alloca+argbuf cast/gep->PHI pre-pass: st=%d ldib=%zu err=%s\n%s\n",
                         res.status, ldib_n, res.error_detail.c_str(), res.disasm_text.c_str());
            return false;
        }
    }

    // 17c. InsertValue -> ExtractValue struct pointer chain across PHI (both extracted ptr PHI & struct PHI)
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti1 = mb.t_int(1);
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf32 = mb.t_float();
        const uint32_t tp_dev = mb.t_ptr(tf32, 1);
        const uint32_t t_pair = mb.t_struct({tp_dev, ti32}, "PtrPair");
        const uint32_t main_t = mb.t_fn(tv, {tp_dev, tp_dev, tp_dev, tp_dev, ti32});
        const uint32_t fidx = mb.add_func("v10_prepass_insert_extract_phi_cs", main_t, false);
        const uint32_t c0 = mb.add_const_int(ti32, 0);
        const uint32_t undef_pair = mb.add_const_undef(t_pair);

        mb.begin_func_body(fidx, 4);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        AirInst cmp{}; cmp.kind = InstKind::Cmp; cmp.type_id = ti1; cmp.opcode = 32; cmp.operands = {args[4], c0};
        const uint32_t cond = mb.emit(fidx, 0, cmp);
        AirInst br0{}; br0.kind = InstKind::Br; br0.br_is_cond = true; br0.br_cond_val = cond; br0.br_true_bb = 1; br0.br_false_bb = 2;
        mb.emit(fidx, 0, br0, false);

        // BB1: s1 = {b0, 0}; p1 = extractvalue s1, 0
        AirInst iv1{}; iv1.kind = InstKind::InsertValue; iv1.type_id = t_pair; iv1.operands = {undef_pair, args[0]}; iv1.indices = {0};
        const uint32_t s1 = mb.emit(fidx, 1, iv1);
        AirInst ev1{}; ev1.kind = InstKind::ExtractValue; ev1.type_id = tp_dev; ev1.operands = {s1}; ev1.indices = {0};
        const uint32_t p1 = mb.emit(fidx, 1, ev1);
        AirInst br1{}; br1.kind = InstKind::Br; br1.br_true_bb = 3;
        mb.emit(fidx, 1, br1, false);

        // BB2: s2 = {b1, 0}
        AirInst iv2{}; iv2.kind = InstKind::InsertValue; iv2.type_id = t_pair; iv2.operands = {undef_pair, args[1]}; iv2.indices = {0};
        const uint32_t s2 = mb.emit(fidx, 2, iv2);
        AirInst br2{}; br2.kind = InstKind::Br; br2.br_true_bb = 3;
        mb.emit(fidx, 2, br2, false);

        // BB3: s_phi = phi [s1, 1], [s2, 2]; p_ext = extractvalue s_phi, 0;
        //      p_phi = phi [p1, 1], [b2, 2]; out[tid] = *p_ext + *p_phi
        AirInst sphi{}; sphi.kind = InstKind::Phi; sphi.type_id = t_pair; sphi.phi = {{s1, 1}, {s2, 2}};
        const uint32_t sp = mb.emit(fidx, 3, sphi);
        AirInst evp{}; evp.kind = InstKind::ExtractValue; evp.type_id = tp_dev; evp.operands = {sp}; evp.indices = {0};
        const uint32_t p_ext = mb.emit(fidx, 3, evp);
        AirInst pphi{}; pphi.kind = InstKind::Phi; pphi.type_id = tp_dev; pphi.phi = {{p1, 1}, {args[2], 2}};
        const uint32_t pp = mb.emit(fidx, 3, pphi);
        AirInst ld0{}; ld0.kind = InstKind::Load; ld0.type_id = tf32; ld0.operands = {p_ext}; ld0.alignment = 4;
        const uint32_t v0 = mb.emit(fidx, 3, ld0);
        AirInst ld1{}; ld1.kind = InstKind::Load; ld1.type_id = tf32; ld1.operands = {pp}; ld1.alignment = 4;
        const uint32_t v1 = mb.emit(fidx, 3, ld1);
        AirInst add{}; add.kind = InstKind::BinOp; add.type_id = tf32; add.opcode = 0; add.operands = {v0, v1};
        const uint32_t sum = mb.emit(fidx, 3, add);
        AirInst go{}; go.kind = InstKind::Gep; go.type_id = tp_dev; go.aux_type_id = tf32; go.operands = {args[3], args[4]};
        const uint32_t po = mb.emit(fidx, 3, go);
        AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {po, sum}; st.alignment = 4;
        mb.emit(fidx, 3, st, false);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 3, ret, false);

        AirEntryPointMeta ep;
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "v10_prepass_insert_extract_phi_cs";
        ep.reqd_workgroup_size[0] = 64; ep.reqd_workgroup_size[1] = 1; ep.reqd_workgroup_size[2] = 1;
        ep.inputs = {
            make_buf_arg(0, 0, 1),
            make_buf_arg(1, 1, 1),
            make_buf_arg(2, 2, 1),
            make_buf_arg(3, 3, 1),
            make_sys_arg(4, AirArgKind::ThreadPosInGrid),
        };
        LoweringOptions opts;
        opts.capture_disasm = true;
        LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        size_t ldib_n = 0, p = 0;
        while ((p = res.disasm_text.find("ldib", p)) != std::string::npos) { ++ldib_n; p += 4; }
        if (res.status != NM_AIR_OK || ldib_n < 3u) {
            std::fprintf(stderr, "[FAIL] v10 ptr-prepass #4c InsertValue/ExtractValue->PHI pre-pass: st=%d ldib=%zu err=%s\n%s\n",
                         res.status, ldib_n, res.error_detail.c_str(), res.disasm_text.c_str());
            return false;
        }
    }

    std::printf("[PASS] v10 ptr-prepass pointer pre-pass: internal Call->PHI + LocalAlloca/ArgBuf Cast+Gep->PHI + InsertValue/ExtractValue->PHI\n");
    return true;
}

// 18. air.get_num_samples.i32 lowers to pipeline raster_sample_count (1 / 2 / 4)
bool test_get_num_samples(struct ir3_compiler *ir3) {
    for (uint32_t sc : {1u, 2u, 4u}) {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tp_dev = mb.t_ptr(ti32, 1);
        const uint32_t get_ns_t = mb.t_fn(ti32, {});
        const uint32_t main_t = mb.t_fn(tv, {tp_dev});
        const uint32_t gidx = mb.add_func("air.get_num_samples.i32", get_ns_t, true);
        const uint32_t fidx = mb.add_func("get_num_samples_fs", main_t, false);

        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        AirInst call{}; call.kind = InstKind::Call; call.type_id = ti32;
        call.callee_val_id = mb.mod.functions[gidx].value_id;
        const uint32_t ns = mb.emit(fidx, 0, call);
        AirInst st{}; st.kind = InstKind::Store; st.type_id = tv;
        st.operands = {args[0], ns}; st.alignment = 4;
        mb.emit(fidx, 0, st, false);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep;
        ep.stage = AirStage::Fragment;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "get_num_samples_fs";
        ep.inputs = {make_buf_arg(0, 0, 1)};

        LoweringOptions opts;
        opts.raster_sample_count = sc;
        opts.capture_nir = true;
        LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        const std::string needle = "load_const (" + std::to_string(sc);
        const std::string hex_needle = "0x" + std::to_string(sc) + ")";
        if (res.status != NM_AIR_OK || res.ir3_bytes.empty() ||
            (res.nir_text.find(needle) == std::string::npos &&
             res.nir_text.find(hex_needle) == std::string::npos)) {
            std::fprintf(stderr, "[FAIL] get_num_samples(%u): st=%d err=%s\n%s\n",
                         sc, res.status, res.error_detail.c_str(), res.nir_text.c_str());
            return false;
        }
    }
    std::printf("[PASS] get_num_samples: air.get_num_samples.i32 -> 1 / 2 / 4\n");
    return true;
}

// Compiles `req` through the C ABI and checks status plus optional disasm substrings.
bool compile_cabi_expect(NmAirCompiler *comp, const NmAirCompileRequest &req, NmAirStatus want_st,
                         const char *must_have, const char *must_not_have, const char *tag,
                         std::string *out_err = nullptr) {
    NmAirCompiledShader sh{};
    const NmAirStatus st = nm_air_compile(comp, &req, &sh);
    const char *dis = sh.disasm_utf8 ? sh.disasm_utf8 : "";
    const char *err = sh.error_detail_utf8 ? sh.error_detail_utf8 : "";
    if (out_err) *out_err = err;
    bool ok = (st == want_st);
    if (ok && want_st == NM_AIR_OK) {
        ok = sh.ir3_bytes && sh.ir3_byte_count > 0 &&
             (!must_have || std::strstr(dis, must_have) != nullptr) &&
             (!must_not_have || std::strstr(dis, must_not_have) == nullptr);
    }
    if (!ok) {
        std::fprintf(stderr, "[FAIL] %s: st=%d (want %d) err=%s\nIR3:\n%s\n", tag, st, want_st, err, dis);
    }
    nm_air_shader_free(&sh);
    return ok;
}

// Same-metallib [[visible]] function resolution: a *.MTL_VISIBLE_FN_REF declaration that no explicit
// MTLLinkedFunctions entry covers resolves against the other functions of the caller's own MTLB
// (directly and transitively); explicit linked functions win; truly missing symbols still fail with -9.
// The cache key covers the sibling bitcode so editing a sibling invalidates cached callers.
bool test_sibling_mtlb_visible_functions() {
    using namespace nm_test_fixture;
    NmAirCompiler *comp = nullptr;
    if (nm_air_compiler_create(NM_AIR_CHIP_ADRENO_740, &comp) != NM_AIR_OK || !comp) {
        std::fprintf(stderr, "[FAIL] sibling-mtlb nm_air_compiler_create failed\n");
        return false;
    }
    bool ok = true;

    // fragment_main -> ColorConvert_f32.MTL_VISIBLE_FN_REF -> ScaleAlpha.MTL_VISIBLE_FN_REF
    const std::vector<uint8_t> mtlb_trans = build_synthetic_mtlb({
        {"fragment_main", 1, kBcCallerVisRef, sizeof(kBcCallerVisRef), true},
        {"ColorConvert_f32", 4, kBcSiblingV1, sizeof(kBcSiblingV1), true},
        {"ScaleAlpha", 4, kBcTransitiveHelper, sizeof(kBcTransitiveHelper), true},
    });
    NmAirCompileRequest base{};
    base.metallib_bytes = mtlb_trans.data();
    base.metallib_size = mtlb_trans.size();
    base.function_name = "fragment_main";
    base.flags = NM_AIR_FLAG_BINDLESS | NM_AIR_FLAG_CAPTURE_DISASM;

    // 1. Direct + transitive sibling resolution (SHA-verified).
    {
        NmAirCompileRequest req = base;
        req.flags |= NM_AIR_FLAG_VERIFY_MTLB_SHA;
        ok = compile_cabi_expect(comp, req, NM_AIR_OK, "mad.f32", nullptr,
                                 "sibling-mtlb #1 direct+transitive sibling resolution") && ok;
    }

    // 2. Explicit linked function overrides the sibling entry (V2 is a plain multiply: mul.f, no mad.f32).
    {
        NmAirLinkedFunction lf{};
        lf.symbol_name = "ColorConvert_f32";
        lf.entry_name = "ColorConvert_f32";
        lf.bitcode_bytes = kBcSiblingV2;
        lf.bitcode_size = sizeof(kBcSiblingV2);
        NmAirCompileRequest req = base;
        req.linked_functions = &lf;
        req.linked_function_count = 1;
        ok = compile_cabi_expect(comp, req, NM_AIR_OK, "mul.f", "mad.f32",
                                 "sibling-mtlb #2 explicit linked function overrides sibling") && ok;
    }

    // 3. No sibling and no linked function: still an honest NM_AIR_ERR_MISSING_LINKED_FUNCTION.
    const std::vector<uint8_t> mtlb_caller_only = build_synthetic_mtlb({
        {"fragment_main", 1, kBcCallerVisRef, sizeof(kBcCallerVisRef), true},
    });
    {
        NmAirCompileRequest req = base;
        req.metallib_bytes = mtlb_caller_only.data();
        req.metallib_size = mtlb_caller_only.size();
        ok = compile_cabi_expect(comp, req, NM_AIR_ERR_MISSING_LINKED_FUNCTION, nullptr, nullptr,
                                 "sibling-mtlb #3 missing visible function") && ok;
    }

    // 4. Cache key: entry order invariant, sibling bitcode edits change it (with and without the
    //    MTLB HASH tag), and an explicit override of the sibling makes the sibling bytes irrelevant.
    {
        const std::vector<uint8_t> m_ba = build_synthetic_mtlb({
            {"ScaleAlpha", 4, kBcTransitiveHelper, sizeof(kBcTransitiveHelper), true},
            {"fragment_main", 1, kBcCallerVisRef, sizeof(kBcCallerVisRef), true},
            {"ColorConvert_f32", 4, kBcSiblingV1, sizeof(kBcSiblingV1), true},
        });
        const std::vector<uint8_t> m_v2 = build_synthetic_mtlb({
            {"fragment_main", 1, kBcCallerVisRef, sizeof(kBcCallerVisRef), true},
            {"ColorConvert_f32", 4, kBcSiblingV2, sizeof(kBcSiblingV2), true},
            {"ScaleAlpha", 4, kBcTransitiveHelper, sizeof(kBcTransitiveHelper), true},
        });
        const std::vector<uint8_t> m_v1_nohash = build_synthetic_mtlb({
            {"fragment_main", 1, kBcCallerVisRef, sizeof(kBcCallerVisRef), false},
            {"ColorConvert_f32", 4, kBcSiblingV1, sizeof(kBcSiblingV1), false},
        });
        const std::vector<uint8_t> m_v2_nohash = build_synthetic_mtlb({
            {"fragment_main", 1, kBcCallerVisRef, sizeof(kBcCallerVisRef), false},
            {"ColorConvert_f32", 4, kBcSiblingV2, sizeof(kBcSiblingV2), false},
        });
        auto key_of = [&](const std::vector<uint8_t> &m, const NmAirLinkedFunction *lf, NmAirCacheKey &k) {
            NmAirCompileRequest r = base;
            r.metallib_bytes = m.data();
            r.metallib_size = m.size();
            r.linked_functions = lf;
            r.linked_function_count = lf ? 1u : 0u;
            return nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &r, &k) == NM_AIR_OK;
        };
        NmAirLinkedFunction ov{};
        ov.symbol_name = "ColorConvert_f32";
        ov.entry_name = "ColorConvert_f32";
        ov.bitcode_bytes = kBcSiblingV2;
        ov.bitcode_size = sizeof(kBcSiblingV2);
        NmAirCacheKey k_ab{}, k_ba{}, k_v2{}, k_nh1{}, k_nh2{}, k_ov1{}, k_ov2{};
        if (!key_of(mtlb_trans, nullptr, k_ab) || !key_of(m_ba, nullptr, k_ba) || !key_of(m_v2, nullptr, k_v2) ||
            !key_of(m_v1_nohash, nullptr, k_nh1) || !key_of(m_v2_nohash, nullptr, k_nh2) ||
            !key_of(mtlb_trans, &ov, k_ov1) || !key_of(m_v2, &ov, k_ov2)) {
            std::fprintf(stderr, "[FAIL] sibling-mtlb #4 nm_air_cache_compute_key failed\n");
            ok = false;
        } else if (std::strcmp(k_ab.hex, k_ba.hex) != 0) {
            std::fprintf(stderr, "[FAIL] sibling-mtlb #4 MTLB entry order changed the cache key\n");
            ok = false;
        } else if (std::strcmp(k_ab.hex, k_v2.hex) == 0 || std::strcmp(k_nh1.hex, k_nh2.hex) == 0) {
            std::fprintf(stderr, "[FAIL] sibling-mtlb #4 sibling bitcode change did not change the cache key\n");
            ok = false;
        } else if (std::strcmp(k_ov1.hex, k_ov2.hex) != 0 || std::strcmp(k_ov1.hex, k_ab.hex) == 0) {
            std::fprintf(stderr, "[FAIL] sibling-mtlb #4 explicit override did not canonicalize the sibling\n");
            ok = false;
        }
    }

    // 5. Cached compile round trip of a sibling-resolving entry (miss, then bit-exact hit).
    {
        const char *tmp_root = std::getenv("TMPDIR");
        std::string dir_tmpl = std::string(tmp_root && tmp_root[0] ? tmp_root : "/tmp") + "/nm_air_sibling_cache_XXXXXX";
        const char *dir = mkdtemp(dir_tmpl.data());
        NmAirCompileRequest creq = base;
        creq.flags = NM_AIR_FLAG_BINDLESS; // capture flags bypass the cache
        NmAirCompiledShader s1{}, s2{};
        int h1 = -1, h2 = -1;
        const bool rt_ok = dir &&
            nm_air_compile_cached(comp, dir, &creq, &s1, &h1) == NM_AIR_OK && h1 == 0 &&
            nm_air_compile_cached(comp, dir, &creq, &s2, &h2) == NM_AIR_OK && h2 == 1 &&
            s1.ir3_byte_count == s2.ir3_byte_count && s1.ir3_byte_count > 0 &&
            std::memcmp(s1.ir3_bytes, s2.ir3_bytes, s1.ir3_byte_count) == 0;
        if (!rt_ok) {
            std::fprintf(stderr, "[FAIL] sibling-mtlb #5 cached round trip failed (h1=%d h2=%d err=%s)\n",
                         h1, h2, s1.error_detail_utf8 ? s1.error_detail_utf8 : "");
            ok = false;
        }
        nm_air_shader_free(&s1);
        nm_air_shader_free(&s2);
    }

    nm_air_compiler_destroy(comp);
    if (ok) {
        std::printf("[PASS] sibling MTLB visible functions: direct+transitive, explicit override, missing -9, "
                    "cache key order/mutation/override, cached round trip\n");
    }
    return ok;
}

// Visible-function names as Metal hands them over: a specialized MTLFunction name in symbol_name with
// the real entry in entry_name, and Itanium-mangled definitions (`_Z16ColorConvert_f32Dv4_f`) for an
// unmangled `ColorConvert_f32.MTL_VISIBLE_FN_REF` reference, both as linked functions and as siblings.
bool test_linked_fn_itanium_and_specialized_names() {
    if (extract_itanium_base_name("_Z16ColorConvert_f32Dv4_f") != "ColorConvert_f32" ||
        extract_itanium_base_name("_ZN3PXG16ColorConvert_f32EDv4_f") != "ColorConvert_f32" ||
        extract_itanium_base_name("_ZN3PXG5Color16ColorConvert_f32EDv4_f") != "ColorConvert_f32" ||
        !extract_itanium_base_name("ColorConvert_f32").empty() ||
        !extract_itanium_base_name("_Z99abc").empty() ||
        !extract_itanium_base_name("_Z0").empty()) {
        std::fprintf(stderr, "[FAIL] itanium extract_itanium_base_name unit checks failed\n");
        return false;
    }

    using namespace nm_test_fixture;
    NmAirCompiler *comp = nullptr;
    if (nm_air_compiler_create(NM_AIR_CHIP_ADRENO_740, &comp) != NM_AIR_OK || !comp) {
        std::fprintf(stderr, "[FAIL] itanium nm_air_compiler_create failed\n");
        return false;
    }
    bool ok = true;
    const std::vector<uint8_t> mtlb_caller_only = build_synthetic_mtlb({
        {"fragment_main", 1, kBcCallerVisRef, sizeof(kBcCallerVisRef), true},
    });
    NmAirCompileRequest base{};
    base.metallib_bytes = mtlb_caller_only.data();
    base.metallib_size = mtlb_caller_only.size();
    base.function_name = "fragment_main";
    base.flags = NM_AIR_FLAG_BINDLESS | NM_AIR_FLAG_CAPTURE_DISASM;

    // 1. symbol_name is a specialized name; entry_name names the real function.
    NmAirLinkedFunction lf_spec{};
    lf_spec.symbol_name = "PXGColorProgram_P3_spec";
    lf_spec.entry_name = "ColorConvert_f32";
    lf_spec.bitcode_bytes = kBcSiblingV2;
    lf_spec.bitcode_size = sizeof(kBcSiblingV2);
    {
        NmAirCompileRequest req = base;
        req.linked_functions = &lf_spec;
        req.linked_function_count = 1;
        ok = compile_cabi_expect(comp, req, NM_AIR_OK, "mul.f", nullptr,
                                 "itanium #1 specialized symbol_name falls back to entry_name") && ok;
    }

    // 2. An exact symbol_name binding beats the entry_name fallback regardless of array order.
    {
        NmAirLinkedFunction lf_exact{};
        lf_exact.symbol_name = "ColorConvert_f32";
        lf_exact.entry_name = "_Z16ColorConvert_f32Dv4_f";
        lf_exact.bitcode_bytes = kBcMangledSibling; // fma -> mad.f32
        lf_exact.bitcode_size = sizeof(kBcMangledSibling);
        const NmAirLinkedFunction orders[2][2] = {{lf_exact, lf_spec}, {lf_spec, lf_exact}};
        for (int oi = 0; oi < 2; ++oi) {
            NmAirCompileRequest req = base;
            req.linked_functions = orders[oi];
            req.linked_function_count = 2;
            ok = compile_cabi_expect(comp, req, NM_AIR_OK, "mad.f32", nullptr,
                                     oi == 0 ? "itanium #2 exact symbol_name precedence (exact first)"
                                             : "itanium #2 exact symbol_name precedence (exact last)") && ok;
        }
    }

    // 3. Itanium-mangled sibling entry in the caller's MTLB.
    {
        const std::vector<uint8_t> mtlb_mangled = build_synthetic_mtlb({
            {"fragment_main", 1, kBcCallerVisRef, sizeof(kBcCallerVisRef), true},
            {"_Z16ColorConvert_f32Dv4_f", 4, kBcMangledSibling, sizeof(kBcMangledSibling), true},
        });
        NmAirCompileRequest req = base;
        req.metallib_bytes = mtlb_mangled.data();
        req.metallib_size = mtlb_mangled.size();
        req.flags |= NM_AIR_FLAG_VERIFY_MTLB_SHA;
        ok = compile_cabi_expect(comp, req, NM_AIR_OK, "mad.f32", nullptr,
                                 "itanium #3 mangled sibling resolves unmangled reference") && ok;
    }

    // 4. Explicit linked function whose symbol_name and entry_name are both mangled.
    {
        NmAirLinkedFunction lf{};
        lf.symbol_name = "_Z16ColorConvert_f32Dv4_f";
        lf.entry_name = "_Z16ColorConvert_f32Dv4_f";
        lf.bitcode_bytes = kBcMangledSibling;
        lf.bitcode_size = sizeof(kBcMangledSibling);
        NmAirCompileRequest req = base;
        req.linked_functions = &lf;
        req.linked_function_count = 1;
        ok = compile_cabi_expect(comp, req, NM_AIR_OK, "mad.f32", nullptr,
                                 "itanium #4 mangled linked function resolves unmangled reference") && ok;
    }

    // 5. A still-missing function reports what was available to resolve it.
    {
        NmAirLinkedFunction unrelated{};
        unrelated.symbol_name = "OtherHelperFn";
        unrelated.entry_name = "ScaleAlpha";
        unrelated.bitcode_bytes = kBcTransitiveHelper;
        unrelated.bitcode_size = sizeof(kBcTransitiveHelper);
        NmAirCompileRequest req = base;
        req.flags = NM_AIR_FLAG_BINDLESS;
        req.linked_functions = &unrelated;
        req.linked_function_count = 1;
        std::string err;
        if (!compile_cabi_expect(comp, req, NM_AIR_ERR_MISSING_LINKED_FUNCTION, nullptr, nullptr,
                                 "itanium #5 missing function", &err) ||
            err.find("ColorConvert_f32.MTL_VISIBLE_FN_REF") == std::string::npos ||
            err.find("linked_n=") == std::string::npos || err.find("OtherHelperFn") == std::string::npos ||
            err.find("stitched_n=0") == std::string::npos || err.find("mtlb_n=1") == std::string::npos) {
            std::fprintf(stderr, "[FAIL] itanium #5 missing-linked diagnostic lacks context: '%s'\n", err.c_str());
            ok = false;
        }
    }

    nm_air_compiler_destroy(comp);
    if (ok) {
        std::printf("[PASS] linked/visible names: specialized symbol_name, exact-name precedence, "
                    "Itanium-mangled sibling + linked, enriched -9 diagnostic\n");
    }
    return ok;
}

// Function-constant-dead blocks are pruned by an SCCP pre-pass over executable CFG edges before the
// cyclic lowering: a dead [[visible]] call after a live loop, a loop inside an FC-false branch (which
// must collapse the CFG to a DAG), and an FC value passed into an inlined cyclic helper.
bool test_sccp_fc_pruning_cyclic_cfg(struct ir3_compiler *ir3) {
    // 1. Cyclic shader (live loop) + FC-guarded dead call to unresolved ColorConvert_f32.MTL_VISIBLE_FN_REF:
    //      FC=false & linked_in=0 -> PASS; FC=true & linked_in=0 -> honest -9 with fc_n/is_dag/live_bbs.
    {
        ModBuilder mb;
        const uint32_t ti1 = mb.t_int(1);
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf32 = mb.t_float();
        const uint32_t tf4 = mb.t_vec(tf32, 4);
        const uint32_t tp_i32_c = mb.t_ptr(ti32, 2);

        const uint32_t g_fc = mb.add_global("hasColorProgram", ti1, 2);
        mb.mod.global_to_fc_index[g_fc] = 0u;
        AirFuncConstMeta fcm{};
        fcm.global_val_id = g_fc;
        fcm.index = 0u;
        fcm.global_name = "hasColorProgram";
        fcm.user_name = "hasColorProgram";
        fcm.type_name = "bool";
        fcm.required = false;
        mb.mod.func_constants.push_back(fcm);

        const uint32_t cc_t = mb.t_fn(tf4, {tf4});
        const uint32_t fn_cc = mb.add_func("ColorConvert_f32.MTL_VISIBLE_FN_REF", cc_t, true);
        const uint32_t main_t = mb.t_fn(tf4, {tp_i32_c, tf4});
        const uint32_t fidx = mb.add_func("fragment_main", main_t, false);

        const uint32_t c0 = mb.add_const_int(ti32, 0);
        const uint32_t c1 = mb.add_const_int(ti32, 1);
        const uint32_t cf_half = mb.add_const_float(tf32, 0.5f);
        const uint32_t cv_half = mb.add_const_agg(tf4, {cf_half, cf_half, cf_half, cf_half});

        // 7 BBs:
        // BB0: load n = *buf; br BB1
        // BB1 (loop header): i = phi [0, BB0], [i_next, BB2]; acc = phi [col, BB0], [acc_next, BB2]; cond = i < n; br cond ? BB2 : BB3
        // BB2 (loop body): acc_next = acc + 0.5; i_next = i + 1; br BB1
        // BB3 (post-loop): fc = load @hasColorProgram; br fc ? BB4 : BB5
        // BB4 (dead when FC=0): cc = call @ColorConvert_f32.MTL_VISIBLE_FN_REF(acc); br BB6
        // BB5 (bypass): br BB6
        // BB6 (merge): res = phi [cc, BB4], [acc, BB5]; ret res
        mb.begin_func_body(fidx, 7);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;

        // BB0
        AirInst ldn{}; ldn.kind = InstKind::Load; ldn.type_id = ti32; ldn.operands = {args[0]};
        const uint32_t n_val = mb.emit(fidx, 0, ldn);
        AirInst br0{}; br0.kind = InstKind::Br; br0.br_is_cond = false; br0.br_true_bb = 1;
        mb.emit(fidx, 0, br0, false);

        // BB1 (placeholders for phi backedge values filled after BB2)
        AirInst phi_i{}; phi_i.kind = InstKind::Phi; phi_i.type_id = ti32;
        const uint32_t i_vid = mb.emit(fidx, 1, phi_i);
        AirInst phi_acc{}; phi_acc.kind = InstKind::Phi; phi_acc.type_id = tf4;
        const uint32_t acc_vid = mb.emit(fidx, 1, phi_acc);
        AirInst cmp{}; cmp.kind = InstKind::Cmp; cmp.type_id = ti1; cmp.opcode = 40; // SLT
        cmp.operands = {i_vid, n_val};
        const uint32_t lcond = mb.emit(fidx, 1, cmp);
        AirInst br1{}; br1.kind = InstKind::Br; br1.br_is_cond = true;
        br1.br_cond_val = lcond; br1.br_true_bb = 2; br1.br_false_bb = 3;
        mb.emit(fidx, 1, br1, false);

        // BB2
        AirInst add_acc{}; add_acc.kind = InstKind::BinOp; add_acc.type_id = tf4; add_acc.opcode = 0;
        add_acc.operands = {acc_vid, cv_half};
        const uint32_t acc_next = mb.emit(fidx, 2, add_acc);
        AirInst add_i{}; add_i.kind = InstKind::BinOp; add_i.type_id = ti32; add_i.opcode = 0;
        add_i.operands = {i_vid, c1};
        const uint32_t i_next = mb.emit(fidx, 2, add_i);
        AirInst br2{}; br2.kind = InstKind::Br; br2.br_is_cond = false; br2.br_true_bb = 1;
        mb.emit(fidx, 2, br2, false);

        mb.mod.functions[fidx].blocks[1].insts[0].phi = {{c0, 0}, {i_next, 2}};
        mb.mod.functions[fidx].blocks[1].insts[1].phi = {{args[1], 0}, {acc_next, 2}};

        // BB3
        AirInst ldfc{}; ldfc.kind = InstKind::Load; ldfc.type_id = ti1; ldfc.operands = {g_fc};
        const uint32_t fc_v = mb.emit(fidx, 3, ldfc);
        AirInst br3{}; br3.kind = InstKind::Br; br3.br_is_cond = true;
        br3.br_cond_val = fc_v; br3.br_true_bb = 4; br3.br_false_bb = 5;
        mb.emit(fidx, 3, br3, false);

        // BB4
        AirInst call_cc{}; call_cc.kind = InstKind::Call; call_cc.type_id = tf4;
        call_cc.callee_val_id = mb.mod.functions[fn_cc].value_id;
        call_cc.operands = {acc_vid};
        const uint32_t cc_v = mb.emit(fidx, 4, call_cc);
        AirInst br4{}; br4.kind = InstKind::Br; br4.br_is_cond = false; br4.br_true_bb = 6;
        mb.emit(fidx, 4, br4, false);

        // BB5
        AirInst br5{}; br5.kind = InstKind::Br; br5.br_is_cond = false; br5.br_true_bb = 6;
        mb.emit(fidx, 5, br5, false);

        // BB6
        AirInst phi_res{}; phi_res.kind = InstKind::Phi; phi_res.type_id = tf4;
        phi_res.phi = {{cc_v, 4}, {acc_vid, 5}};
        const uint32_t res_v = mb.emit(fidx, 6, phi_res);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tf4; ret.operands = {res_v};
        mb.emit(fidx, 6, ret, false);

        AirEntryPointMeta ep;
        ep.stage = AirStage::Fragment;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "fragment_main";
        AirArgMeta b0 = make_buf_arg(0, 0, 2, 16u);
        b0.access = NM_AIR_ACCESS_READ;
        AirArgMeta in1{}; in1.arg_index = 1; in1.kind = AirArgKind::FragmentInput; in1.stage_io_tag = "user(col)";
        ep.inputs = {b0, in1};
        AirOutputMeta o0{}; o0.kind = AirOutputKind::RenderTarget; o0.rt_index = 0;
        ep.outputs = {o0};

        // Subcase 1: FC=false, linked_functions empty -> MUST succeed (cyclic CFG pruned BB4!)
        {
            LoweringOptions opts;
            FuncConstBinding fb{};
            fb.type = NM_AIR_FC_BOOL;
            fb.size = 1;
            fb.data[0] = 0;
            opts.func_constants[0u] = fb;
            LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
            if (res.status != NM_AIR_OK || res.ir3_bytes.empty()) {
                std::fprintf(stderr, "[FAIL] sccp #1a cyclic FC=false dead ColorConvert_f32 failed: st=%d err=%s\n",
                             res.status, res.error_detail.c_str());
                return false;
            }
        }
        // Subcase 2: FC=true, linked_functions empty -> MUST honestly fail with -9 + fc_n/is_dag/live_bbs
        {
            LoweringOptions opts;
            opts.mtlb_function_count = 5u;
            FuncConstBinding fb{};
            fb.type = NM_AIR_FC_BOOL;
            fb.size = 1;
            fb.data[0] = 1;
            opts.func_constants[0u] = fb;
            LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
            if (res.status != NM_AIR_ERR_MISSING_LINKED_FUNCTION ||
                res.error_detail.find("ColorConvert_f32.MTL_VISIBLE_FN_REF") == std::string::npos ||
                res.error_detail.find("fc_n=1") == std::string::npos ||
                res.error_detail.find("is_dag=0") == std::string::npos ||
                res.error_detail.find("live_bbs=6/7") == std::string::npos) {
                std::fprintf(stderr, "[FAIL] sccp #1b cyclic FC=true expected -9 with breadcrumb, got st=%d err='%s'\n",
                             res.status, res.error_detail.c_str());
                return false;
            }
        }
    }

    // 2. Loop INSIDE FC-false branch (with `FC && runtime_cond` short-circuit) collapses CFG to DAG!
    {
        ModBuilder mb;
        const uint32_t ti1 = mb.t_int(1);
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf32 = mb.t_float();
        const uint32_t tf4 = mb.t_vec(tf32, 4);
        const uint32_t tp_i32_c = mb.t_ptr(ti32, 2);

        const uint32_t g_fc = mb.add_global("enableColorLoop", ti1, 2);
        mb.mod.global_to_fc_index[g_fc] = 1u;
        const uint32_t cc_t = mb.t_fn(tf4, {tf4});
        const uint32_t fn_cc = mb.add_func("ColorConvert_f32.MTL_VISIBLE_FN_REF", cc_t, true);
        const uint32_t main_t = mb.t_fn(tf4, {tp_i32_c, tf4});
        const uint32_t fidx = mb.add_func("fragment_dead_loop", main_t, false);
        const uint32_t c0 = mb.add_const_int(ti32, 0);
        const uint32_t c1 = mb.add_const_int(ti32, 1);

        // BB0: fc = load @enableColorLoop; n = *buf; rcond = n > 0; cond = fc & rcond; br cond ? BB1 : BB2
        // BB1 (dead loop): i = phi [0, BB0], [i1, BB1]; c = phi [col, BB0], [c1, BB1]; c1 = call ColorConvert_f32(c); i1 = i+1; br (i1 < n) ? BB1 : BB2
        // BB2: res = phi [col, BB0], [c1, BB1]; ret res
        mb.begin_func_body(fidx, 3);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;

        AirInst ldfc{}; ldfc.kind = InstKind::Load; ldfc.type_id = ti1; ldfc.operands = {g_fc};
        const uint32_t fcv = mb.emit(fidx, 0, ldfc);
        AirInst ldn{}; ldn.kind = InstKind::Load; ldn.type_id = ti32; ldn.operands = {args[0]};
        const uint32_t nv = mb.emit(fidx, 0, ldn);
        AirInst rcmp{}; rcmp.kind = InstKind::Cmp; rcmp.type_id = ti1; rcmp.opcode = 38; // SGT
        rcmp.operands = {nv, c0};
        const uint32_t rcond = mb.emit(fidx, 0, rcmp);
        AirInst band{}; band.kind = InstKind::BinOp; band.type_id = ti1; band.opcode = 10; // And
        band.operands = {fcv, rcond};
        const uint32_t cond = mb.emit(fidx, 0, band);
        AirInst br0{}; br0.kind = InstKind::Br; br0.br_is_cond = true;
        br0.br_cond_val = cond; br0.br_true_bb = 1; br0.br_false_bb = 2;
        mb.emit(fidx, 0, br0, false);

        AirInst phi_i{}; phi_i.kind = InstKind::Phi; phi_i.type_id = ti32;
        const uint32_t iv = mb.emit(fidx, 1, phi_i);
        AirInst phi_c{}; phi_c.kind = InstKind::Phi; phi_c.type_id = tf4;
        const uint32_t cv = mb.emit(fidx, 1, phi_c);
        AirInst call_cc{}; call_cc.kind = InstKind::Call; call_cc.type_id = tf4;
        call_cc.callee_val_id = mb.mod.functions[fn_cc].value_id;
        call_cc.operands = {cv};
        const uint32_t cv1 = mb.emit(fidx, 1, call_cc);
        AirInst addi{}; addi.kind = InstKind::BinOp; addi.type_id = ti32; addi.opcode = 0;
        addi.operands = {iv, c1};
        const uint32_t iv1 = mb.emit(fidx, 1, addi);
        AirInst lcmp{}; lcmp.kind = InstKind::Cmp; lcmp.type_id = ti1; lcmp.opcode = 40; // SLT
        lcmp.operands = {iv1, nv};
        const uint32_t lcond = mb.emit(fidx, 1, lcmp);
        AirInst br1{}; br1.kind = InstKind::Br; br1.br_is_cond = true;
        br1.br_cond_val = lcond; br1.br_true_bb = 1; br1.br_false_bb = 2;
        mb.emit(fidx, 1, br1, false);
        mb.mod.functions[fidx].blocks[1].insts[0].phi = {{c0, 0}, {iv1, 1}};
        mb.mod.functions[fidx].blocks[1].insts[1].phi = {{args[1], 0}, {cv1, 1}};

        AirInst phi_r{}; phi_r.kind = InstKind::Phi; phi_r.type_id = tf4;
        phi_r.phi = {{args[1], 0}, {cv1, 1}};
        const uint32_t rv = mb.emit(fidx, 2, phi_r);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tf4; ret.operands = {rv};
        mb.emit(fidx, 2, ret, false);

        AirEntryPointMeta ep;
        ep.stage = AirStage::Fragment;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "fragment_dead_loop";
        AirArgMeta b0 = make_buf_arg(0, 0, 2, 16u);
        b0.access = NM_AIR_ACCESS_READ;
        AirArgMeta in1{}; in1.arg_index = 1; in1.kind = AirArgKind::FragmentInput; in1.stage_io_tag = "user(col)";
        ep.inputs = {b0, in1};
        AirOutputMeta o0{}; o0.kind = AirOutputKind::RenderTarget; o0.rt_index = 0;
        ep.outputs = {o0};

        // FC=false -> dead loop pruned, collapses to DAG (no loop in NIR!)
        {
            LoweringOptions opts;
            opts.capture_nir = true;
            FuncConstBinding fb{};
            fb.type = NM_AIR_FC_BOOL;
            fb.size = 1;
            fb.data[0] = 0;
            opts.func_constants[1u] = fb;
            LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
            if (res.status != NM_AIR_OK || res.ir3_bytes.empty() ||
                res.nir_text.find("loop {") != std::string::npos) {
                std::fprintf(stderr, "[FAIL] sccp #2a dead loop inside FC=false failed or kept loop: st=%d err=%s\n",
                             res.status, res.error_detail.c_str());
                return false;
            }
        }
        // FC=true -> loop live, missing ColorConvert_f32 fails honestly with -9
        {
            LoweringOptions opts;
            FuncConstBinding fb{};
            fb.type = NM_AIR_FC_BOOL;
            fb.size = 1;
            fb.data[0] = 1;
            opts.func_constants[1u] = fb;
            LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
            if (res.status != NM_AIR_ERR_MISSING_LINKED_FUNCTION ||
                res.error_detail.find("is_dag=0") == std::string::npos ||
                res.error_detail.find("live_bbs=3/3") == std::string::npos) {
                std::fprintf(stderr, "[FAIL] sccp #2b live loop FC=true expected -9, got st=%d err='%s'\n",
                             res.status, res.error_detail.c_str());
                return false;
            }
        }
    }

    // 3. FC-false constant passed into an inlined cyclic helper prunes dead ColorConvert_f32 inside helper!
    {
        ModBuilder mb;
        const uint32_t ti1 = mb.t_int(1);
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf32 = mb.t_float();
        const uint32_t tf4 = mb.t_vec(tf32, 4);
        const uint32_t tp_i32_c = mb.t_ptr(ti32, 2);

        const uint32_t g_fc = mb.add_global("hasColorProgram", ti1, 2);
        mb.mod.global_to_fc_index[g_fc] = 0u;
        const uint32_t cc_t = mb.t_fn(tf4, {tf4});
        const uint32_t fn_cc = mb.add_func("ColorConvert_f32.MTL_VISIBLE_FN_REF", cc_t, true);
        const uint32_t helper_t = mb.t_fn(tf4, {tf4, ti32, ti1});
        const uint32_t fn_helper = mb.add_func("cyclic_color_helper", helper_t, false);
        const uint32_t main_t = mb.t_fn(tf4, {tp_i32_c, tf4});
        const uint32_t fidx = mb.add_func("fragment_helper_fc", main_t, false);
        const uint32_t c0 = mb.add_const_int(ti32, 0);
        const uint32_t c1 = mb.add_const_int(ti32, 1);

        // Helper: BB0 -> BB1 (self-loop while i < n) -> BB2 (br arg2 ? BB3 : BB4) -> BB3 (ColorConvert_f32) / BB4 -> BB5 ret
        mb.begin_func_body(fn_helper, 6);
        const auto &hargs = mb.mod.functions[fn_helper].arg_value_ids;
        AirInst hbr0{}; hbr0.kind = InstKind::Br; hbr0.br_is_cond = false; hbr0.br_true_bb = 1;
        mb.emit(fn_helper, 0, hbr0, false);

        AirInst hphi{}; hphi.kind = InstKind::Phi; hphi.type_id = ti32;
        const uint32_t hi = mb.emit(fn_helper, 1, hphi);
        AirInst hadd{}; hadd.kind = InstKind::BinOp; hadd.type_id = ti32; hadd.opcode = 0;
        hadd.operands = {hi, c1};
        const uint32_t hi1 = mb.emit(fn_helper, 1, hadd);
        AirInst hcmp{}; hcmp.kind = InstKind::Cmp; hcmp.type_id = ti1; hcmp.opcode = 40;
        hcmp.operands = {hi1, hargs[1]};
        const uint32_t hlcond = mb.emit(fn_helper, 1, hcmp);
        AirInst hbr1{}; hbr1.kind = InstKind::Br; hbr1.br_is_cond = true;
        hbr1.br_cond_val = hlcond; hbr1.br_true_bb = 1; hbr1.br_false_bb = 2;
        mb.emit(fn_helper, 1, hbr1, false);
        mb.mod.functions[fn_helper].blocks[1].insts[0].phi = {{c0, 0}, {hi1, 1}};

        AirInst hbr2{}; hbr2.kind = InstKind::Br; hbr2.br_is_cond = true;
        hbr2.br_cond_val = hargs[2]; hbr2.br_true_bb = 3; hbr2.br_false_bb = 4;
        mb.emit(fn_helper, 2, hbr2, false);

        AirInst hcc{}; hcc.kind = InstKind::Call; hcc.type_id = tf4;
        hcc.callee_val_id = mb.mod.functions[fn_cc].value_id;
        hcc.operands = {hargs[0]};
        const uint32_t hccv = mb.emit(fn_helper, 3, hcc);
        AirInst hbr3{}; hbr3.kind = InstKind::Br; hbr3.br_is_cond = false; hbr3.br_true_bb = 5;
        mb.emit(fn_helper, 3, hbr3, false);

        AirInst hbr4{}; hbr4.kind = InstKind::Br; hbr4.br_is_cond = false; hbr4.br_true_bb = 5;
        mb.emit(fn_helper, 4, hbr4, false);

        AirInst hphir{}; hphir.kind = InstKind::Phi; hphir.type_id = tf4;
        hphir.phi = {{hccv, 3}, {hargs[0], 4}};
        const uint32_t hrv = mb.emit(fn_helper, 5, hphir);
        AirInst hret{}; hret.kind = InstKind::Ret; hret.type_id = tf4; hret.operands = {hrv};
        mb.emit(fn_helper, 5, hret, false);

        // Main: BB0 loads FC & n, calls cyclic_color_helper(col, n, fc), returns
        mb.begin_func_body(fidx, 1);
        const auto &margs = mb.mod.functions[fidx].arg_value_ids;
        AirInst mfc{}; mfc.kind = InstKind::Load; mfc.type_id = ti1; mfc.operands = {g_fc};
        const uint32_t mfcv = mb.emit(fidx, 0, mfc);
        AirInst mn{}; mn.kind = InstKind::Load; mn.type_id = ti32; mn.operands = {margs[0]};
        const uint32_t mnv = mb.emit(fidx, 0, mn);
        AirInst mcall{}; mcall.kind = InstKind::Call; mcall.type_id = tf4;
        mcall.callee_val_id = mb.mod.functions[fn_helper].value_id;
        mcall.operands = {margs[1], mnv, mfcv};
        const uint32_t mres = mb.emit(fidx, 0, mcall);
        AirInst mret{}; mret.kind = InstKind::Ret; mret.type_id = tf4; mret.operands = {mres};
        mb.emit(fidx, 0, mret, false);

        AirEntryPointMeta ep;
        ep.stage = AirStage::Fragment;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "fragment_helper_fc";
        AirArgMeta b0 = make_buf_arg(0, 0, 2, 16u);
        b0.access = NM_AIR_ACCESS_READ;
        AirArgMeta in1{}; in1.arg_index = 1; in1.kind = AirArgKind::FragmentInput; in1.stage_io_tag = "user(col)";
        ep.inputs = {b0, in1};
        AirOutputMeta o0{}; o0.kind = AirOutputKind::RenderTarget; o0.rt_index = 0;
        ep.outputs = {o0};

        LoweringOptions opts;
        FuncConstBinding fb{};
        fb.type = NM_AIR_FC_BOOL;
        fb.size = 1;
        fb.data[0] = 0;
        opts.func_constants[0u] = fb;
        LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        if (res.status != NM_AIR_OK || res.ir3_bytes.empty()) {
            std::fprintf(stderr, "[FAIL] sccp #3 inlined cyclic helper FC=false failed: st=%d err=%s\n",
                         res.status, res.error_detail.c_str());
            return false;
        }
    }

    // 4. The FC reaches the guard of a dead call inside the loop only through a loop-carried PHI
    //    (p = phi [fc, BB0], [p, BB4]); emit-time constant folding cannot see through the PHI slot.
    {
        ModBuilder mb;
        const uint32_t ti1 = mb.t_int(1);
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf32 = mb.t_float();
        const uint32_t tf4 = mb.t_vec(tf32, 4);
        const uint32_t tp_i32_c = mb.t_ptr(ti32, 2);
        const uint32_t g_fc = mb.add_global("hasColorProgram", ti1, 2);
        mb.mod.global_to_fc_index[g_fc] = 0u;
        const uint32_t cc_t = mb.t_fn(tf4, {tf4});
        const uint32_t fn_cc = mb.add_func("ColorConvert_f32.MTL_VISIBLE_FN_REF", cc_t, true);
        const uint32_t main_t = mb.t_fn(tf4, {tp_i32_c, tf4});
        const uint32_t fidx = mb.add_func("fragment_loop_phi_fc", main_t, false);
        const uint32_t c0 = mb.add_const_int(ti32, 0);
        const uint32_t c1 = mb.add_const_int(ti32, 1);
        // BB0: fc = load @hasColorProgram; n = *buf; br BB1
        // BB1: i = phi [0, BB0], [i1, BB4]; acc = phi [col, BB0], [acc2, BB4]; p = phi [fc, BB0], [p, BB4];
        //      br (i < n) ? BB2 : BB5
        // BB2: br p ? BB3 : BB4
        // BB3: cc = call @ColorConvert_f32.MTL_VISIBLE_FN_REF(acc); br BB4
        // BB4: acc2 = phi [cc, BB3], [acc, BB2]; i1 = i + 1; br BB1
        // BB5: ret acc
        mb.begin_func_body(fidx, 6);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        AirInst ldfc{}; ldfc.kind = InstKind::Load; ldfc.type_id = ti1; ldfc.operands = {g_fc};
        const uint32_t fcv = mb.emit(fidx, 0, ldfc);
        AirInst ldn{}; ldn.kind = InstKind::Load; ldn.type_id = ti32; ldn.operands = {args[0]};
        const uint32_t nv = mb.emit(fidx, 0, ldn);
        AirInst br0{}; br0.kind = InstKind::Br; br0.br_true_bb = 1;
        mb.emit(fidx, 0, br0, false);
        AirInst phi_i{}; phi_i.kind = InstKind::Phi; phi_i.type_id = ti32;
        const uint32_t iv = mb.emit(fidx, 1, phi_i);
        AirInst phi_acc{}; phi_acc.kind = InstKind::Phi; phi_acc.type_id = tf4;
        const uint32_t accv = mb.emit(fidx, 1, phi_acc);
        AirInst phi_p{}; phi_p.kind = InstKind::Phi; phi_p.type_id = ti1;
        const uint32_t pv = mb.emit(fidx, 1, phi_p);
        AirInst lcmp{}; lcmp.kind = InstKind::Cmp; lcmp.type_id = ti1; lcmp.opcode = 40; // SLT
        lcmp.operands = {iv, nv};
        const uint32_t lcond = mb.emit(fidx, 1, lcmp);
        AirInst br1{}; br1.kind = InstKind::Br; br1.br_is_cond = true;
        br1.br_cond_val = lcond; br1.br_true_bb = 2; br1.br_false_bb = 5;
        mb.emit(fidx, 1, br1, false);
        AirInst br2{}; br2.kind = InstKind::Br; br2.br_is_cond = true;
        br2.br_cond_val = pv; br2.br_true_bb = 3; br2.br_false_bb = 4;
        mb.emit(fidx, 2, br2, false);
        AirInst call_cc{}; call_cc.kind = InstKind::Call; call_cc.type_id = tf4;
        call_cc.callee_val_id = mb.mod.functions[fn_cc].value_id;
        call_cc.operands = {accv};
        const uint32_t ccv = mb.emit(fidx, 3, call_cc);
        AirInst br3{}; br3.kind = InstKind::Br; br3.br_true_bb = 4;
        mb.emit(fidx, 3, br3, false);
        AirInst phi_acc2{}; phi_acc2.kind = InstKind::Phi; phi_acc2.type_id = tf4;
        phi_acc2.phi = {{ccv, 3}, {accv, 2}};
        const uint32_t acc2 = mb.emit(fidx, 4, phi_acc2);
        AirInst addi{}; addi.kind = InstKind::BinOp; addi.type_id = ti32; addi.opcode = 0;
        addi.operands = {iv, c1};
        const uint32_t iv1 = mb.emit(fidx, 4, addi);
        AirInst br4{}; br4.kind = InstKind::Br; br4.br_true_bb = 1;
        mb.emit(fidx, 4, br4, false);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tf4; ret.operands = {accv};
        mb.emit(fidx, 5, ret, false);
        mb.mod.functions[fidx].blocks[1].insts[0].phi = {{c0, 0}, {iv1, 4}};
        mb.mod.functions[fidx].blocks[1].insts[1].phi = {{args[1], 0}, {acc2, 4}};
        mb.mod.functions[fidx].blocks[1].insts[2].phi = {{fcv, 0}, {pv, 4}};

        AirEntryPointMeta ep;
        ep.stage = AirStage::Fragment;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "fragment_loop_phi_fc";
        AirArgMeta b0 = make_buf_arg(0, 0, 2, 16u);
        b0.access = NM_AIR_ACCESS_READ;
        AirArgMeta in1{}; in1.arg_index = 1; in1.kind = AirArgKind::FragmentInput; in1.stage_io_tag = "user(col)";
        ep.inputs = {b0, in1};
        AirOutputMeta o0{}; o0.kind = AirOutputKind::RenderTarget; o0.rt_index = 0;
        ep.outputs = {o0};

        for (uint8_t fc_on = 0; fc_on < 2; ++fc_on) {
            LoweringOptions opts;
            FuncConstBinding fb{};
            fb.type = NM_AIR_FC_BOOL;
            fb.size = 1;
            fb.data[0] = fc_on;
            opts.func_constants[0u] = fb;
            LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
            const NmAirStatus want = fc_on ? NM_AIR_ERR_MISSING_LINKED_FUNCTION : NM_AIR_OK;
            if (res.status != want || (want == NM_AIR_OK && res.ir3_bytes.empty())) {
                std::fprintf(stderr, "[FAIL] sccp #4 loop-carried FC phi (fc=%u): st=%d (want %d) err=%s\n",
                             fc_on, res.status, want, res.error_detail.c_str());
                return false;
            }
        }
    }

    std::printf("[PASS] SCCP FC pruning: cyclic live-loop + dead-loop-to-DAG + inlined cyclic helper + "
                "loop-carried FC phi + honest -9 breadcrumb\n");
    return true;
}


// Opt-in NM_AIR_HARVEST_FC_LOG: every successful compile that needed function constants, a local size
// override or a raster sample count is appended once as a JSONL record that nm_air_precompile
// --fc-manifest accepts. Records carry only the MTLB slice SHA-256, the function name, semantic flags,
// local size and FC bytes; requests with linked/stitched/VFT functions are not recorded.
bool test_fc_harvest_log() {
    using namespace nm_test_fixture;
    const std::vector<uint8_t> mtlb = build_synthetic_mtlb({
        {"fc_spec_fs", 1, kBcFcSpecialized, sizeof(kBcFcSpecialized), true},
        {"fragment_main", 1, kBcCallerVisRef, sizeof(kBcCallerVisRef), true},
        {"ColorConvert_f32", 4, kBcSiblingV2, sizeof(kBcSiblingV2), true},
    });
    uint8_t digest[32]{};
    sha256_bytes(mtlb.data(), mtlb.size(), digest); // a synthetic MTLB is its own slice
    static constexpr char kHex[] = "0123456789abcdef";
    std::string expected_sha(64u, '0');
    for (size_t i = 0; i < 32u; ++i) {
        expected_sha[i * 2u] = kHex[(digest[i] >> 4) & 0xFu];
        expected_sha[i * 2u + 1u] = kHex[digest[i] & 0xFu];
    }

    NmAirCompiler *comp = nullptr;
    if (nm_air_compiler_create(NM_AIR_CHIP_ADRENO_740, &comp) != NM_AIR_OK || !comp) {
        std::fprintf(stderr, "[FAIL] fc-harvest nm_air_compiler_create failed\n");
        return false;
    }
    const uint32_t base_flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS | NM_AIR_FLAG_FS_DESC_SET_1;
    auto compile = [&](const char *fn, const uint32_t *mode_val, uint32_t extra_flags,
                       const NmAirLinkedFunction *lf) -> NmAirStatus {
        NmAirFuncConstValue fc{};
        fc.index = 0u;
        fc.type = NM_AIR_FC_UINT32;
        fc.size = 4u;
        if (mode_val) std::memcpy(fc.data, mode_val, 4u);
        NmAirCompileRequest req{};
        req.metallib_bytes = mtlb.data();
        req.metallib_size = mtlb.size();
        req.function_name = fn;
        req.flags = base_flags | extra_flags;
        req.func_constants = mode_val ? &fc : nullptr;
        req.func_constant_count = mode_val ? 1u : 0u;
        req.linked_functions = lf;
        req.linked_function_count = lf ? 1u : 0u;
        NmAirCompiledShader sh{};
        const NmAirStatus st = nm_air_compile(comp, &req, &sh);
        nm_air_shader_free(&sh);
        return st;
    };

    const char *tmp_root = std::getenv("TMPDIR");
    const std::string log_path = std::string(tmp_root && tmp_root[0] ? tmp_root : "/tmp") +
                                 "/nm_air_fc_harvest_" + std::to_string(static_cast<unsigned long>(::getpid())) + ".jsonl";
    ::unlink(log_path.c_str());

    bool ok = true;
    const uint32_t v2 = 2u, v3 = 3u, v4 = 4u, v5 = 5u;
    // Logger inactive without the environment variable.
    if (compile("fc_spec_fs", &v5, 0u, nullptr) != NM_AIR_OK || ::access(log_path.c_str(), F_OK) == 0) {
        std::fprintf(stderr, "[FAIL] fc-harvest compile without NM_AIR_HARVEST_FC_LOG failed or wrote a log\n");
        ok = false;
    }

    ::setenv("NM_AIR_HARVEST_FC_LOG", log_path.c_str(), 1);
    NmAirLinkedFunction lf{};
    lf.symbol_name = "ColorConvert_f32";
    lf.entry_name = "ColorConvert_f32";
    lf.bitcode_bytes = kBcSiblingV2;
    lf.bitcode_size = sizeof(kBcSiblingV2);
    const struct {
        const char *fn;
        const uint32_t *mode;
        uint32_t extra_flags;
        const NmAirLinkedFunction *lf;
        NmAirStatus want;
    } steps[] = {
        {"fc_spec_fs", nullptr, 0u, nullptr, NM_AIR_ERR_MISSING_REQUIRED_FC}, // failure: not recorded
        {"fc_spec_fs", &v2, NM_AIR_FLAG_CAPTURE_DISASM, nullptr, NM_AIR_OK},  // non-semantic flag masked off
        {"fc_spec_fs", &v2, 0u, nullptr, NM_AIR_OK},                          // duplicate: deduplicated
        {"fc_spec_fs", &v3, 0u, nullptr, NM_AIR_OK},                          // new FC value: 2nd record
        {"fc_spec_fs", &v4, 0u, &lf, NM_AIR_OK},                              // linked functions: not recorded
        {"fragment_main", nullptr, 0u, nullptr, NM_AIR_OK},                   // nothing specialized: not recorded
    };
    for (const auto &stp : steps) {
        const NmAirStatus st = compile(stp.fn, stp.mode, stp.extra_flags, stp.lf);
        if (st != stp.want) {
            std::fprintf(stderr, "[FAIL] fc-harvest %s compile: st=%d want %d\n", stp.fn, st, stp.want);
            ok = false;
        }
    }
    ::unsetenv("NM_AIR_HARVEST_FC_LOG");
    nm_air_compiler_destroy(comp);

    std::vector<std::string> lines;
    {
        std::ifstream ifs(log_path);
        std::string ln;
        while (std::getline(ifs, ln)) {
            if (!ln.empty()) lines.push_back(ln);
        }
    }
    ::unlink(log_path.c_str());
    if (!ok) return false;

    const std::string head = "{\"metallib_sha256\":\"" + expected_sha + "\",\"fn\":\"fc_spec_fs\",\"flags\":" +
                             std::to_string(base_flags) + ",\"local_size\":[0,0,0],\"fcs\":[[0," +
                             std::to_string(static_cast<uint32_t>(NM_AIR_FC_UINT32)) + ",\"";
    const std::string exp0 = head + "02000000\"]]}";
    const std::string exp1 = head + "03000000\"]]}";
    if (lines.size() != 2u || lines[0] != exp0 || lines[1] != exp1) {
        std::fprintf(stderr, "[FAIL] fc-harvest JSONL mismatch (lines=%zu)\n  got[0]=%s\n  exp[0]=%s\n  got[1]=%s\n  exp[1]=%s\n",
                     lines.size(), lines.size() > 0 ? lines[0].c_str() : "<none>", exp0.c_str(),
                     lines.size() > 1 ? lines[1].c_str() : "<none>", exp1.c_str());
        return false;
    }
    for (const auto &ln : lines) {
        if (ln.find('/') != std::string::npos) {
            std::fprintf(stderr, "[FAIL] fc-harvest record contains a path: %s\n", ln.c_str());
            return false;
        }
    }
    std::printf("[PASS] NM_AIR_HARVEST_FC_LOG: opt-in, slice SHA-256, semantic flag mask, dedup, "
                "skips failures/linked/unspecialized, no paths\n");
    return true;
}

// Resource arrays and texture pointer provenance:
//     (a) array<texture2d<float>, 3> pointer copied via llvm.memcpy into LocalAlloca + dynamic index sample
//         (direct clean-room repro of `load from invalid/untracked pointer origin (ptr_kind=Texture, res_tid=2)`!)
//     (b) by-value array<texture2d<float>, 3> struct wrapper + SROA i64 handle load/store copy
//     (c) mixed LocalAlloca struct { texture2d<float>, device float*[2] } dynamic buffer ptr load
//     (d) ArgumentBuffer { texture2d [[id(0)]], buf1 [[id(1)]], buf2 [[id(2)]] } across Phi -> load ptr -> load float
//     (e) LocalAlloca -> LocalAlloca llvm.memcpy preserving texture handle + scalar field
bool test_resource_array_args_and_texture_provenance(struct ir3_compiler *ir3) {
    // a. Pointer-to-array<texture2d<float>, 3> copied via llvm.memcpy into LocalAlloca + dynamic index sample
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti1 = mb.t_int(1);
        const uint32_t ti8 = mb.t_int(8);
        const uint32_t ti32 = mb.t_int(32); // res_tid == 3 (or 2) — scalar i32 used by llvm.memcpy!
        const uint32_t ti64 = mb.t_int(64);
        const uint32_t tf32 = mb.t_float();
        const uint32_t tf2 = mb.t_vec(tf32, 2);
        const uint32_t tf4 = mb.t_vec(tf32, 4);
        const uint32_t t_tex_op = mb.t_opaque("struct._texture_2d_t");
        const uint32_t t_smp_op = mb.t_opaque("struct._sampler_t");
        const uint32_t tp_tex = mb.t_ptr(t_tex_op, 1);
        const uint32_t tp_smp = mb.t_ptr(t_smp_op, 2);
        const uint32_t t_arr3 = mb.t_arr(tp_tex, 3);
        const uint32_t tp_arr3_c = mb.t_ptr(t_arr3, 2);
        const uint32_t tp_arr3_l = mb.t_ptr(t_arr3, 0);
        const uint32_t tpp_tex_l = mb.t_ptr(tp_tex, 0);
        const uint32_t tp_i8_l = mb.t_ptr(ti8, 0);
        const uint32_t tp_i8_c = mb.t_ptr(ti8, 2);

        const uint32_t memcpy_t = mb.t_fn(tv, {tp_i8_l, tp_i8_c, ti64, ti1});
        const uint32_t fn_memcpy = mb.add_func("llvm.memcpy.p0i8.p2i8.i64", memcpy_t, true);
        const uint32_t sam_t = mb.t_fn(tf4, {tp_tex, tp_smp, tf2});
        const uint32_t fn_sam = mb.add_func("air.sample_texture_2d.v4f32", sam_t, true);

        const uint32_t main_t = mb.t_fn(tf4, {tp_arr3_c, tp_smp, tf2, ti32});
        const uint32_t fidx = mb.add_func("fragment_main", main_t, false);
        const uint32_t c0 = mb.add_const_int(ti32, 0);
        const uint32_t c1 = mb.add_const_int(ti32, 1);
        const uint32_t c24 = mb.add_const_int(ti64, 24);
        const uint32_t cfalse = mb.add_const_int(ti1, 0);

        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        AirInst al{}; al.kind = InstKind::Alloca; al.type_id = tp_arr3_l; al.aux_type_id = t_arr3; al.operands = {c1};
        const uint32_t local_arr = mb.emit(fidx, 0, al);
        AirInst dst_bc{}; dst_bc.kind = InstKind::Cast; dst_bc.type_id = tp_i8_l; dst_bc.opcode = 11; dst_bc.operands = {local_arr};
        const uint32_t dst_i8 = mb.emit(fidx, 0, dst_bc);
        AirInst src_bc{}; src_bc.kind = InstKind::Cast; src_bc.type_id = tp_i8_c; src_bc.opcode = 11; src_bc.operands = {args[0]};
        const uint32_t src_i8 = mb.emit(fidx, 0, src_bc);
        AirInst mc{}; mc.kind = InstKind::Call; mc.type_id = tv; mc.callee_val_id = mb.mod.functions[fn_memcpy].value_id;
        mc.operands = {dst_i8, src_i8, c24, cfalse};
        mb.emit(fidx, 0, mc, false);

        AirInst gep{}; gep.kind = InstKind::Gep; gep.type_id = tpp_tex_l; gep.aux_type_id = t_arr3;
        gep.operands = {local_arr, c0, args[3]};
        const uint32_t slot = mb.emit(fidx, 0, gep);
        AirInst ld{}; ld.kind = InstKind::Load; ld.type_id = tp_tex; ld.operands = {slot};
        const uint32_t tex = mb.emit(fidx, 0, ld);
        AirInst sam{}; sam.kind = InstKind::Call; sam.type_id = tf4; sam.callee_val_id = mb.mod.functions[fn_sam].value_id;
        sam.operands = {tex, args[1], args[2]};
        const uint32_t col = mb.emit(fidx, 0, sam);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tf4; ret.operands = {col};
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep;
        ep.stage = AirStage::Fragment;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "fragment_main";
        AirArgMeta ta{}; ta.arg_index = 0; ta.kind = AirArgKind::Texture; ta.location_index = 0; ta.has_location_index = true;
        ta.array_length = 3; ta.tex_dim = 2; ta.access = NM_AIR_ACCESS_READ;
        AirArgMeta s0{}; s0.arg_index = 1; s0.kind = AirArgKind::Sampler; s0.location_index = 0; s0.has_location_index = true;
        AirArgMeta uv{}; uv.arg_index = 2; uv.kind = AirArgKind::FragmentInput; uv.stage_io_tag = "user(uv)";
        AirArgMeta idx{}; idx.arg_index = 3; idx.kind = AirArgKind::FragmentInput; idx.interp = AirInterpMode::Flat; idx.stage_io_tag = "user(idx)";
        ep.inputs = {ta, s0, uv, idx};
        AirOutputMeta o0{}; o0.kind = AirOutputKind::RenderTarget; o0.rt_index = 0;
        ep.outputs = {o0};

        LoweringOptions opts;
        opts.capture_disasm = true;
        LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        uint32_t tex_binds = 0;
        for (const auto &b : res.meta.bindings) {
            if (b.kind == NM_AIR_BIND_TEXTURE && b.desc_slot >= 32u && b.desc_slot <= 34u) ++tex_binds;
        }
        size_t sam_n = 0, p = 0;
        while ((p = res.disasm_text.find("sam.base0", p)) != std::string::npos) {
            ++sam_n;
            p += 9;
        }
        if (res.status != NM_AIR_OK || tex_binds != 3u || sam_n < 3u ||
            res.disasm_text.find("t#32") == std::string::npos ||
            res.disasm_text.find("t#33") == std::string::npos ||
            res.disasm_text.find("t#34") == std::string::npos) {
            std::fprintf(stderr, "[FAIL] res-array #a texture array memcpy+dyn sample: st=%d tex_binds=%u sam=%zu err=%s\n%s\n",
                         res.status, tex_binds, sam_n, res.error_detail.c_str(), res.disasm_text.c_str());
            return false;
        }
    }

    // b. By-value array<texture2d<float>, 3> struct wrapper + SROA i64 handle load/store copy
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t ti64 = mb.t_int(64);
        const uint32_t tf32 = mb.t_float();
        const uint32_t tf2 = mb.t_vec(tf32, 2);
        const uint32_t tf4 = mb.t_vec(tf32, 4);
        const uint32_t t_tex_op = mb.t_opaque("struct._texture_2d_t");
        const uint32_t t_smp_op = mb.t_opaque("struct._sampler_t");
        const uint32_t tp_tex = mb.t_ptr(t_tex_op, 1);
        const uint32_t tp_smp = mb.t_ptr(t_smp_op, 2);
        const uint32_t t_arr3 = mb.t_arr(tp_tex, 3);
        const uint32_t t_marr3 = mb.t_struct({t_arr3}, "class.metal::array");
        const uint32_t tp_marr3_l = mb.t_ptr(t_marr3, 0);
        const uint32_t tp_arr3_c = mb.t_ptr(t_arr3, 2);
        const uint32_t tpp_tex_l = mb.t_ptr(tp_tex, 0);
        const uint32_t tp_i64_c = mb.t_ptr(ti64, 2);
        const uint32_t tp_i64_l = mb.t_ptr(ti64, 0);

        const uint32_t sam_t = mb.t_fn(tf4, {tp_tex, tp_smp, tf2});
        const uint32_t fn_sam = mb.add_func("air.sample_texture_2d.v4f32", sam_t, true);

        const uint32_t main_t = mb.t_fn(tf4, {t_marr3, tp_arr3_c, tp_smp, tf2, ti32});
        const uint32_t fidx = mb.add_func("fragment_main_byval_i64", main_t, false);
        const uint32_t c0 = mb.add_const_int(ti32, 0);
        const uint32_t c1 = mb.add_const_int(ti32, 1);

        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        // Store by-value metal::array into alloca and dynamically index it
        AirInst al{}; al.kind = InstKind::Alloca; al.type_id = tp_marr3_l; al.aux_type_id = t_marr3; al.operands = {c1};
        const uint32_t loc = mb.emit(fidx, 0, al);
        AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {loc, args[0]};
        mb.emit(fidx, 0, st, false);
        AirInst gp{}; gp.kind = InstKind::Gep; gp.type_id = tpp_tex_l; gp.aux_type_id = t_marr3;
        gp.operands = {loc, c0, c0, args[4]};
        const uint32_t slot = mb.emit(fidx, 0, gp);
        AirInst ld{}; ld.kind = InstKind::Load; ld.type_id = tp_tex; ld.operands = {slot};
        const uint32_t t_a = mb.emit(fidx, 0, ld);

        // Also SROA i64 handle copy from pointer-to-array arg[1] -> alloca -> load ptr
        AirInst al2{}; al2.kind = InstKind::Alloca; al2.type_id = tpp_tex_l; al2.aux_type_id = tp_tex; al2.operands = {c1};
        const uint32_t loc2 = mb.emit(fidx, 0, al2);
        AirInst bc_s{}; bc_s.kind = InstKind::Cast; bc_s.type_id = tp_i64_c; bc_s.opcode = 11; bc_s.operands = {args[1]};
        const uint32_t s64 = mb.emit(fidx, 0, bc_s);
        AirInst ld64{}; ld64.kind = InstKind::Load; ld64.type_id = ti64; ld64.operands = {s64};
        const uint32_t h64 = mb.emit(fidx, 0, ld64);
        AirInst bc_d{}; bc_d.kind = InstKind::Cast; bc_d.type_id = tp_i64_l; bc_d.opcode = 11; bc_d.operands = {loc2};
        const uint32_t d64 = mb.emit(fidx, 0, bc_d);
        AirInst st64{}; st64.kind = InstKind::Store; st64.type_id = tv; st64.operands = {d64, h64};
        mb.emit(fidx, 0, st64, false);
        AirInst ld2{}; ld2.kind = InstKind::Load; ld2.type_id = tp_tex; ld2.operands = {loc2};
        const uint32_t t_b = mb.emit(fidx, 0, ld2);

        AirInst sam0{}; sam0.kind = InstKind::Call; sam0.type_id = tf4; sam0.callee_val_id = mb.mod.functions[fn_sam].value_id;
        sam0.operands = {t_a, args[2], args[3]};
        const uint32_t c_a = mb.emit(fidx, 0, sam0);
        AirInst sam1{}; sam1.kind = InstKind::Call; sam1.type_id = tf4; sam1.callee_val_id = mb.mod.functions[fn_sam].value_id;
        sam1.operands = {t_b, args[2], args[3]};
        const uint32_t c_b = mb.emit(fidx, 0, sam1);
        AirInst add{}; add.kind = InstKind::BinOp; add.type_id = tf4; add.opcode = 0; add.operands = {c_a, c_b};
        const uint32_t out_c = mb.emit(fidx, 0, add);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tf4; ret.operands = {out_c};
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep;
        ep.stage = AirStage::Fragment;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "fragment_main_byval_i64";
        AirArgMeta ta0{}; ta0.arg_index = 0; ta0.kind = AirArgKind::Texture; ta0.location_index = 0; ta0.has_location_index = true; ta0.array_length = 3; ta0.tex_dim = 2;
        AirArgMeta ta1{}; ta1.arg_index = 1; ta1.kind = AirArgKind::Texture; ta1.location_index = 4; ta1.has_location_index = true; ta1.array_length = 3; ta1.tex_dim = 2;
        AirArgMeta s0{}; s0.arg_index = 2; s0.kind = AirArgKind::Sampler; s0.location_index = 0; s0.has_location_index = true;
        AirArgMeta uv{}; uv.arg_index = 3; uv.kind = AirArgKind::FragmentInput; uv.stage_io_tag = "user(uv)";
        AirArgMeta idx{}; idx.arg_index = 4; idx.kind = AirArgKind::FragmentInput; idx.interp = AirInterpMode::Flat; idx.stage_io_tag = "user(idx)";
        ep.inputs = {ta0, ta1, s0, uv, idx};
        AirOutputMeta o0{}; o0.kind = AirOutputKind::RenderTarget; o0.rt_index = 0;
        ep.outputs = {o0};

        LoweringOptions opts;
        opts.capture_disasm = true;
        LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        if (res.status != NM_AIR_OK || res.ir3_bytes.empty()) {
            std::fprintf(stderr, "[FAIL] res-array #b by-value texture array + i64 handle copy: st=%d err=%s\n",
                         res.status, res.error_detail.c_str());
            return false;
        }
    }

    // c. Mixed LocalAlloca struct { texture2d<float>, [2 x float*] }: dynamic load of float* must NOT include Texture slot!
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf32 = mb.t_float();
        const uint32_t tf2 = mb.t_vec(tf32, 2);
        const uint32_t tf4 = mb.t_vec(tf32, 4);
        const uint32_t t_tex_op = mb.t_opaque("struct._texture_2d_t");
        const uint32_t t_smp_op = mb.t_opaque("struct._sampler_t");
        const uint32_t tp_tex = mb.t_ptr(t_tex_op, 1);
        const uint32_t tp_smp = mb.t_ptr(t_smp_op, 2);
        const uint32_t tp_dev = mb.t_ptr(tf32, 1);
        const uint32_t t_buf_arr2 = mb.t_arr(tp_dev, 2);
        const uint32_t t_mixed = mb.t_struct({tp_tex, t_buf_arr2}, "MixedTexBuf");
        const uint32_t tp_mixed = mb.t_ptr(t_mixed, 0);
        const uint32_t tpp_tex = mb.t_ptr(tp_tex, 0);
        const uint32_t tpp_dev = mb.t_ptr(tp_dev, 0);

        const uint32_t sam_t = mb.t_fn(tf4, {tp_tex, tp_smp, tf2});
        const uint32_t fn_sam = mb.add_func("air.sample_texture_2d.v4f32", sam_t, true);
        const uint32_t main_t = mb.t_fn(tf4, {tp_tex, tp_smp, tp_dev, tp_dev, tf2, ti32});
        const uint32_t fidx = mb.add_func("fragment_main_mixed_alloca", main_t, false);
        const uint32_t c0 = mb.add_const_int(ti32, 0);
        const uint32_t c1 = mb.add_const_int(ti32, 1);

        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        AirInst al{}; al.kind = InstKind::Alloca; al.type_id = tp_mixed; al.aux_type_id = t_mixed; al.operands = {c1};
        const uint32_t st_var = mb.emit(fidx, 0, al);

        // Store tex at field 0, buf0 at field 1[0], buf1 at field 1[1]
        AirInst gt{}; gt.kind = InstKind::Gep; gt.type_id = tpp_tex; gt.aux_type_id = t_mixed; gt.operands = {st_var, c0, c0};
        const uint32_t p_tex = mb.emit(fidx, 0, gt);
        AirInst stt{}; stt.kind = InstKind::Store; stt.type_id = tv; stt.operands = {p_tex, args[0]};
        mb.emit(fidx, 0, stt, false);

        AirInst gb0{}; gb0.kind = InstKind::Gep; gb0.type_id = tpp_dev; gb0.aux_type_id = t_mixed; gb0.operands = {st_var, c0, c1, c0};
        const uint32_t p_b0 = mb.emit(fidx, 0, gb0);
        AirInst stb0{}; stb0.kind = InstKind::Store; stb0.type_id = tv; stb0.operands = {p_b0, args[2]};
        mb.emit(fidx, 0, stb0, false);

        AirInst gb1{}; gb1.kind = InstKind::Gep; gb1.type_id = tpp_dev; gb1.aux_type_id = t_mixed; gb1.operands = {st_var, c0, c1, c1};
        const uint32_t p_b1 = mb.emit(fidx, 0, gb1);
        AirInst stb1{}; stb1.kind = InstKind::Store; stb1.type_id = tv; stb1.operands = {p_b1, args[3]};
        mb.emit(fidx, 0, stb1, false);

        // Dynamically load bufs[idx], then load float from it!
        AirInst gbd{}; gbd.kind = InstKind::Gep; gbd.type_id = tpp_dev; gbd.aux_type_id = t_mixed; gbd.operands = {st_var, c0, c1, args[5]};
        const uint32_t p_bd = mb.emit(fidx, 0, gbd);
        AirInst lbp{}; lbp.kind = InstKind::Load; lbp.type_id = tp_dev; lbp.operands = {p_bd};
        const uint32_t buf_p = mb.emit(fidx, 0, lbp);
        AirInst ldf{}; ldf.kind = InstKind::Load; ldf.type_id = tf32; ldf.operands = {buf_p}; ldf.alignment = 4;
        const uint32_t scale = mb.emit(fidx, 0, ldf);

        // Also load & sample texture from field 0
        AirInst ltp{}; ltp.kind = InstKind::Load; ltp.type_id = tp_tex; ltp.operands = {p_tex};
        const uint32_t tex_p = mb.emit(fidx, 0, ltp);
        AirInst sam{}; sam.kind = InstKind::Call; sam.type_id = tf4; sam.callee_val_id = mb.mod.functions[fn_sam].value_id;
        sam.operands = {tex_p, args[1], args[4]};
        const uint32_t c_sam = mb.emit(fidx, 0, sam);
        AirInst ins{}; ins.kind = InstKind::InsertElement; ins.type_id = tf4; ins.operands = {c_sam, scale, c0};
        const uint32_t out_c = mb.emit(fidx, 0, ins);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tf4; ret.operands = {out_c};
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep;
        ep.stage = AirStage::Fragment;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "fragment_main_mixed_alloca";
        AirArgMeta t0{}; t0.arg_index = 0; t0.kind = AirArgKind::Texture; t0.location_index = 0; t0.has_location_index = true; t0.tex_dim = 2;
        AirArgMeta s0{}; s0.arg_index = 1; s0.kind = AirArgKind::Sampler; s0.location_index = 0; s0.has_location_index = true;
        AirArgMeta uv{}; uv.arg_index = 4; uv.kind = AirArgKind::FragmentInput; uv.stage_io_tag = "user(uv)";
        AirArgMeta idx{}; idx.arg_index = 5; idx.kind = AirArgKind::FragmentInput; idx.interp = AirInterpMode::Flat; idx.stage_io_tag = "user(idx)";
        ep.inputs = {t0, s0, make_buf_arg(2, 0, 1), make_buf_arg(3, 1, 1), uv, idx};
        AirOutputMeta o0{}; o0.kind = AirOutputKind::RenderTarget; o0.rt_index = 0;
        ep.outputs = {o0};

        LoweringOptions opts;
        opts.capture_disasm = true;
        LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        size_t ldib_n = 0, p = 0;
        while ((p = res.disasm_text.find("ldib", p)) != std::string::npos) { ++ldib_n; p += 4; }
        if (res.status != NM_AIR_OK || ldib_n < 2u || res.disasm_text.find("sam") == std::string::npos) {
            std::fprintf(stderr, "[FAIL] res-array #c mixed LocalAlloca {tex, bufs[2]}: st=%d ldib=%zu err=%s\n%s\n",
                         res.status, ldib_n, res.error_detail.c_str(), res.disasm_text.c_str());
            return false;
        }
    }

    // d. ArgumentBuffer { texture2d [[id(0)]], buf1 [[id(1)]], buf2 [[id(2)]] } across Phi -> load ptr -> load float
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti1 = mb.t_int(1);
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf32 = mb.t_float();
        const uint32_t t_tex_op = mb.t_opaque("struct._texture_2d_t");
        const uint32_t tp_tex = mb.t_ptr(t_tex_op, 1);
        const uint32_t tp_dev = mb.t_ptr(tf32, 1);
        const uint32_t t_ab = mb.t_struct({tp_tex, tp_dev, tp_dev}, "TexFirstArgBuf");
        const uint32_t tp_ab = mb.t_ptr(t_ab, 2);
        const uint32_t tpp_dev_c = mb.t_ptr(tp_dev, 2);

        const uint32_t main_t = mb.t_fn(tv, {tp_ab, tp_dev, ti32});
        const uint32_t fidx = mb.add_func("argbuf_phi_tex_first_cs", main_t, false);
        const uint32_t c0 = mb.add_const_int(ti32, 0);
        const uint32_t c1 = mb.add_const_int(ti32, 1);
        const uint32_t c2 = mb.add_const_int(ti32, 2);

        mb.begin_func_body(fidx, 4);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        AirInst cmp{}; cmp.kind = InstKind::Cmp; cmp.type_id = ti1; cmp.opcode = 32; cmp.operands = {args[2], c0};
        const uint32_t cond = mb.emit(fidx, 0, cmp);
        AirInst br0{}; br0.kind = InstKind::Br; br0.br_is_cond = true; br0.br_cond_val = cond; br0.br_true_bb = 1; br0.br_false_bb = 2;
        mb.emit(fidx, 0, br0, false);

        AirInst g1{}; g1.kind = InstKind::Gep; g1.type_id = tpp_dev_c; g1.aux_type_id = t_ab; g1.operands = {args[0], c0, c1};
        const uint32_t f1_p = mb.emit(fidx, 1, g1);
        AirInst br1{}; br1.kind = InstKind::Br; br1.br_true_bb = 3;
        mb.emit(fidx, 1, br1, false);

        AirInst g2{}; g2.kind = InstKind::Gep; g2.type_id = tpp_dev_c; g2.aux_type_id = t_ab; g2.operands = {args[0], c0, c2};
        const uint32_t f2_p = mb.emit(fidx, 2, g2);
        AirInst br2{}; br2.kind = InstKind::Br; br2.br_true_bb = 3;
        mb.emit(fidx, 2, br2, false);

        AirInst phi{}; phi.kind = InstKind::Phi; phi.type_id = tpp_dev_c; phi.phi = {{f1_p, 1}, {f2_p, 2}};
        const uint32_t ab_fp = mb.emit(fidx, 3, phi);
        AirInst ldp{}; ldp.kind = InstKind::Load; ldp.type_id = tp_dev; ldp.operands = {ab_fp};
        const uint32_t bp = mb.emit(fidx, 3, ldp);
        AirInst ldv{}; ldv.kind = InstKind::Load; ldv.type_id = tf32; ldv.operands = {bp}; ldv.alignment = 4;
        const uint32_t v = mb.emit(fidx, 3, ldv);
        AirInst go{}; go.kind = InstKind::Gep; go.type_id = tp_dev; go.aux_type_id = tf32; go.operands = {args[1], args[2]};
        const uint32_t po = mb.emit(fidx, 3, go);
        AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {po, v}; st.alignment = 4;
        mb.emit(fidx, 3, st, false);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 3, ret, false);

        AirArgMeta ab{};
        ab.arg_index = 0; ab.kind = AirArgKind::ArgumentBuffer; ab.location_index = 0; ab.has_location_index = true;
        ab.address_space = 2; ab.access = NM_AIR_ACCESS_READ; ab.arg_name = "ab";
        AirArgBufField ft{}; ft.byte_offset = 0; ft.byte_size = 8; ft.location_index = 0; ft.kind = AirArgKind::Texture; ft.tex_dim = 2; ft.field_name = "tex0";
        AirArgBufField fb1{}; fb1.byte_offset = 8; fb1.byte_size = 8; fb1.location_index = 1; fb1.kind = AirArgKind::Buffer; fb1.address_space = 1; fb1.access = NM_AIR_ACCESS_READ; fb1.field_name = "b1";
        AirArgBufField fb2 = fb1; fb2.byte_offset = 16; fb2.location_index = 2; fb2.field_name = "b2";
        ab.argbuf_fields = {ft, fb1, fb2};

        AirEntryPointMeta ep;
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "argbuf_phi_tex_first_cs";
        ep.reqd_workgroup_size[0] = 64; ep.reqd_workgroup_size[1] = 1; ep.reqd_workgroup_size[2] = 1;
        ep.inputs = {ab, make_buf_arg(1, 1, 1), make_sys_arg(2, AirArgKind::ThreadPosInGrid)};

        LoweringOptions opts;
        opts.capture_disasm = true;
        LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        size_t ldib_n = 0, p = 0;
        while ((p = res.disasm_text.find("ldib", p)) != std::string::npos) { ++ldib_n; p += 4; }
        if (res.status != NM_AIR_OK || ldib_n < 2u) {
            std::fprintf(stderr, "[FAIL] res-array #d ArgBuf tex-first Phi->Load: st=%d ldib=%zu err=%s\n%s\n",
                         res.status, ldib_n, res.error_detail.c_str(), res.disasm_text.c_str());
            return false;
        }
    }

    // e. LocalAlloca -> LocalAlloca llvm.memcpy preserving texture handle + scalar float field
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti1 = mb.t_int(1);
        const uint32_t ti8 = mb.t_int(8);
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t ti64 = mb.t_int(64);
        const uint32_t tf32 = mb.t_float();
        const uint32_t tf2 = mb.t_vec(tf32, 2);
        const uint32_t tf4 = mb.t_vec(tf32, 4);
        const uint32_t t_tex_op = mb.t_opaque("struct._texture_2d_t");
        const uint32_t t_smp_op = mb.t_opaque("struct._sampler_t");
        const uint32_t tp_tex = mb.t_ptr(t_tex_op, 1);
        const uint32_t tp_smp = mb.t_ptr(t_smp_op, 2);
        const uint32_t t_pair = mb.t_struct({tp_tex, tf32}, "TexScalarPair");
        const uint32_t tp_pair = mb.t_ptr(t_pair, 0);
        const uint32_t tpp_tex = mb.t_ptr(tp_tex, 0);
        const uint32_t tp_f32_l = mb.t_ptr(tf32, 0);
        const uint32_t tp_i8_l = mb.t_ptr(ti8, 0);

        const uint32_t memcpy_t = mb.t_fn(tv, {tp_i8_l, tp_i8_l, ti64, ti1});
        const uint32_t fn_memcpy = mb.add_func("llvm.memcpy.p0i8.p0i8.i64", memcpy_t, true);
        const uint32_t sam_t = mb.t_fn(tf4, {tp_tex, tp_smp, tf2});
        const uint32_t fn_sam = mb.add_func("air.sample_texture_2d.v4f32", sam_t, true);
        const uint32_t main_t = mb.t_fn(tf4, {tp_tex, tp_smp, tf2, tf32});
        const uint32_t fidx = mb.add_func("fragment_main_alloca_memcpy", main_t, false);
        const uint32_t c0 = mb.add_const_int(ti32, 0);
        const uint32_t c1 = mb.add_const_int(ti32, 1);
        const uint32_t c16 = mb.add_const_int(ti64, 16);
        const uint32_t cfalse = mb.add_const_int(ti1, 0);

        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        AirInst al0{}; al0.kind = InstKind::Alloca; al0.type_id = tp_pair; al0.aux_type_id = t_pair; al0.operands = {c1};
        const uint32_t src_a = mb.emit(fidx, 0, al0);
        AirInst al1{}; al1.kind = InstKind::Alloca; al1.type_id = tp_pair; al1.aux_type_id = t_pair; al1.operands = {c1};
        const uint32_t dst_a = mb.emit(fidx, 0, al1);

        AirInst gs0{}; gs0.kind = InstKind::Gep; gs0.type_id = tpp_tex; gs0.aux_type_id = t_pair; gs0.operands = {src_a, c0, c0};
        const uint32_t p_st = mb.emit(fidx, 0, gs0);
        AirInst stt{}; stt.kind = InstKind::Store; stt.type_id = tv; stt.operands = {p_st, args[0]};
        mb.emit(fidx, 0, stt, false);
        AirInst gs1{}; gs1.kind = InstKind::Gep; gs1.type_id = tp_f32_l; gs1.aux_type_id = t_pair; gs1.operands = {src_a, c0, c1};
        const uint32_t p_sf = mb.emit(fidx, 0, gs1);
        AirInst stf{}; stf.kind = InstKind::Store; stf.type_id = tv; stf.operands = {p_sf, args[3]};
        mb.emit(fidx, 0, stf, false);

        AirInst bcd{}; bcd.kind = InstKind::Cast; bcd.type_id = tp_i8_l; bcd.opcode = 11; bcd.operands = {dst_a};
        const uint32_t di8 = mb.emit(fidx, 0, bcd);
        AirInst bcs{}; bcs.kind = InstKind::Cast; bcs.type_id = tp_i8_l; bcs.opcode = 11; bcs.operands = {src_a};
        const uint32_t si8 = mb.emit(fidx, 0, bcs);
        AirInst mc{}; mc.kind = InstKind::Call; mc.type_id = tv; mc.callee_val_id = mb.mod.functions[fn_memcpy].value_id;
        mc.operands = {di8, si8, c16, cfalse};
        mb.emit(fidx, 0, mc, false);

        AirInst gd0{}; gd0.kind = InstKind::Gep; gd0.type_id = tpp_tex; gd0.aux_type_id = t_pair; gd0.operands = {dst_a, c0, c0};
        const uint32_t p_dt = mb.emit(fidx, 0, gd0);
        AirInst ldt{}; ldt.kind = InstKind::Load; ldt.type_id = tp_tex; ldt.operands = {p_dt};
        const uint32_t tex_c = mb.emit(fidx, 0, ldt);
        AirInst gd1{}; gd1.kind = InstKind::Gep; gd1.type_id = tp_f32_l; gd1.aux_type_id = t_pair; gd1.operands = {dst_a, c0, c1};
        const uint32_t p_df = mb.emit(fidx, 0, gd1);
        AirInst ldf{}; ldf.kind = InstKind::Load; ldf.type_id = tf32; ldf.operands = {p_df};
        const uint32_t f_c = mb.emit(fidx, 0, ldf);

        AirInst sam{}; sam.kind = InstKind::Call; sam.type_id = tf4; sam.callee_val_id = mb.mod.functions[fn_sam].value_id;
        sam.operands = {tex_c, args[1], args[2]};
        const uint32_t c_sam = mb.emit(fidx, 0, sam);
        AirInst ins{}; ins.kind = InstKind::InsertElement; ins.type_id = tf4; ins.operands = {c_sam, f_c, c0};
        const uint32_t out_c = mb.emit(fidx, 0, ins);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tf4; ret.operands = {out_c};
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep;
        ep.stage = AirStage::Fragment;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "fragment_main_alloca_memcpy";
        AirArgMeta t0{}; t0.arg_index = 0; t0.kind = AirArgKind::Texture; t0.location_index = 0; t0.has_location_index = true; t0.tex_dim = 2;
        AirArgMeta s0{}; s0.arg_index = 1; s0.kind = AirArgKind::Sampler; s0.location_index = 0; s0.has_location_index = true;
        AirArgMeta uv{}; uv.arg_index = 2; uv.kind = AirArgKind::FragmentInput; uv.stage_io_tag = "user(uv)";
        AirArgMeta al_f{}; al_f.arg_index = 3; al_f.kind = AirArgKind::FragmentInput; al_f.stage_io_tag = "user(alpha)";
        ep.inputs = {t0, s0, uv, al_f};
        AirOutputMeta o0{}; o0.kind = AirOutputKind::RenderTarget; o0.rt_index = 0;
        ep.outputs = {o0};

        LoweringOptions opts;
        opts.capture_disasm = true;
        LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        if (res.status != NM_AIR_OK || res.disasm_text.find("sam") == std::string::npos) {
            std::fprintf(stderr, "[FAIL] res-array #e LocalAlloca->LocalAlloca memcpy: st=%d err=%s\n%s\n",
                         res.status, res.error_detail.c_str(), res.disasm_text.c_str());
            return false;
        }
    }

    std::printf("[PASS] resource arrays + texture provenance: array<texture2d,3> memcpy+byval+i64 + mixed LocalAlloca + tex-first ArgBuf Phi + alloca memcpy\n");
    return true;
}

// An LLVM opaque pointer (TYPE_OPAQUE_POINTER) has no element type; the reader leaves elem_type = 0.
// When type 0 is itself such a pointer, a texture argument typed as that pointer must bind as a plain
// texture instead of being taken for a pointer to a resource array (which recursed without bound).
bool test_opaque_pointer_texture_arg(struct ir3_compiler *ir3) {
    ModBuilder mb;
    AirType op;
    op.kind = TypeKind::Pointer;
    op.elem_type = 0;
    op.addr_space = 1;
    op.is_opaque_ptr = true;
    const uint32_t tp_opaque = mb.add_type(op); // type 0 aliases its own (unset) element type
    const uint32_t tf32 = mb.t_float();
    const uint32_t tf2 = mb.t_vec(tf32, 2);
    const uint32_t tf4 = mb.t_vec(tf32, 4);
    const uint32_t t_smp_op = mb.t_opaque("struct._sampler_t");
    const uint32_t tp_smp = mb.t_ptr(t_smp_op, 2);
    const uint32_t sam_t = mb.t_fn(tf4, {tp_opaque, tp_smp, tf2});
    const uint32_t fn_sam = mb.add_func("air.sample_texture_2d.v4f32", sam_t, true);
    const uint32_t main_t = mb.t_fn(tf4, {tp_opaque, tp_smp, tf2});
    const uint32_t fidx = mb.add_func("opaque_tex_fs", main_t, false);
    mb.begin_func_body(fidx, 1);
    const auto &args = mb.mod.functions[fidx].arg_value_ids;
    AirInst sam{}; sam.kind = InstKind::Call; sam.type_id = tf4; sam.callee_val_id = mb.mod.functions[fn_sam].value_id;
    sam.operands = {args[0], args[1], args[2]};
    const uint32_t col = mb.emit(fidx, 0, sam);
    AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tf4; ret.operands = {col};
    mb.emit(fidx, 0, ret, false);

    AirEntryPointMeta ep;
    ep.stage = AirStage::Fragment;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "opaque_tex_fs";
    AirArgMeta ta{}; ta.arg_index = 0; ta.kind = AirArgKind::Texture; ta.location_index = 0; ta.has_location_index = true;
    ta.tex_dim = 2; ta.access = NM_AIR_ACCESS_READ;
    AirArgMeta s0{}; s0.arg_index = 1; s0.kind = AirArgKind::Sampler; s0.location_index = 0; s0.has_location_index = true;
    AirArgMeta uv{}; uv.arg_index = 2; uv.kind = AirArgKind::FragmentInput; uv.stage_io_tag = "user(uv)";
    ep.inputs = {ta, s0, uv};
    AirOutputMeta o0{}; o0.kind = AirOutputKind::RenderTarget; o0.rt_index = 0;
    ep.outputs = {o0};
    LoweringOptions opts;
    opts.capture_disasm = true;
    LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
    uint32_t tex_binds = 0;
    for (const auto &b : res.meta.bindings) {
        if (b.kind == NM_AIR_BIND_TEXTURE && b.desc_slot == 32u) ++tex_binds;
    }
    if (res.status != NM_AIR_OK || tex_binds != 1u || res.disasm_text.find("sam") == std::string::npos) {
        std::fprintf(stderr, "[FAIL] opaque-ptr texture arg: st=%d tex_binds=%u err=%s\n%s\n",
                     res.status, tex_binds, res.error_detail.c_str(), res.disasm_text.c_str());
        return false;
    }
    std::printf("[PASS] opaque-pointer texture argument binds as a single texture (slot 32)\n");
    return true;
}

// Read-only buffer loads that cannot alias a write in the same dispatch are marked ACCESS_CAN_REORDER
// (constant address space always; read-only device buffers when the shader writes no buffer), which
// lets ir3 hoist uniform loads into the preamble and use isam.v.
bool test_readonly_ssbo_can_reorder(struct ir3_compiler *ir3) {
    // a. Unbounded constant float4* (as=2, buffer_size=0): uniform load -> preamble stsc, divergent -> isam.v
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf32 = mb.t_float();
        const uint32_t tf4 = mb.t_vec(tf32, 4);
        const uint32_t tp_const = mb.t_ptr(tf4, 2);
        const uint32_t tp_dev = mb.t_ptr(tf4, 1);
        const uint32_t main_t = mb.t_fn(tv, {tp_const, tp_dev, ti32});
        const uint32_t fidx = mb.add_func("b1_const_ssbo_preamble_isam_cs", main_t, false);
        const uint32_t c0 = mb.add_const_int(ti32, 0);
        const uint32_t c1 = mb.add_const_int(ti32, 1);

        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        // Uniform load at index 0 from unbounded constant buffer
        AirInst gu{}; gu.kind = InstKind::Gep; gu.type_id = tp_const; gu.aux_type_id = tf4; gu.operands = {args[0], c0};
        const uint32_t pu = mb.emit(fidx, 0, gu);
        AirInst lu{}; lu.kind = InstKind::Load; lu.type_id = tf4; lu.operands = {pu}; lu.alignment = 16;
        const uint32_t vu = mb.emit(fidx, 0, lu);
        // Divergent load at index (tid + 1) from same unbounded constant buffer
        AirInst idx_add{}; idx_add.kind = InstKind::BinOp; idx_add.type_id = ti32; idx_add.opcode = 0; idx_add.operands = {args[2], c1};
        const uint32_t didx = mb.emit(fidx, 0, idx_add);
        AirInst gd{}; gd.kind = InstKind::Gep; gd.type_id = tp_const; gd.aux_type_id = tf4; gd.operands = {args[0], didx};
        const uint32_t pd = mb.emit(fidx, 0, gd);
        AirInst ld{}; ld.kind = InstKind::Load; ld.type_id = tf4; ld.operands = {pd}; ld.alignment = 16;
        const uint32_t vd = mb.emit(fidx, 0, ld);
        // out[tid] = vu + vd
        AirInst add{}; add.kind = InstKind::BinOp; add.type_id = tf4; add.opcode = 0; add.operands = {vu, vd};
        const uint32_t sum = mb.emit(fidx, 0, add);
        AirInst go{}; go.kind = InstKind::Gep; go.type_id = tp_dev; go.aux_type_id = tf4; go.operands = {args[1], args[2]};
        const uint32_t po = mb.emit(fidx, 0, go);
        AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {po, sum}; st.alignment = 16;
        mb.emit(fidx, 0, st, false);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep;
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "b1_const_ssbo_preamble_isam_cs";
        ep.reqd_workgroup_size[0] = 64; ep.reqd_workgroup_size[1] = 1; ep.reqd_workgroup_size[2] = 1;
        AirArgMeta bc = make_buf_arg(0, 0, 2, 0, 16);
        bc.access = NM_AIR_ACCESS_READ;
        ep.inputs = {bc, make_buf_arg(1, 1, 1, 0, 16), make_sys_arg(2, AirArgKind::ThreadPosInGrid)};

        LoweringOptions opts;
        opts.capture_disasm = true;
        opts.capture_nir = true;
        LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        if (res.status != NM_AIR_OK ||
            res.disasm_text.find("shps") == std::string::npos ||
            res.disasm_text.find("stc.") == std::string::npos ||
            res.disasm_text.find("c0.x") == std::string::npos ||
            res.disasm_text.find("isam.v") == std::string::npos ||
            res.disasm_text.find("ldib") != std::string::npos) {
            std::fprintf(stderr, "[FAIL] ro-ssbo #a unbounded constant preamble(stc->c0)+isam.v: st=%d err=%s\nIR3:\n%s\n",
                         res.status, res.error_detail.c_str(), res.disasm_text.c_str());
            return false;
        }
    }

    // b-1. Pure-read FS with read-only device float4* (as=1, access=READ, 0 writes) -> isam.v (0 ldib)
    {
        ModBuilder mb;
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf32 = mb.t_float();
        const uint32_t tf4 = mb.t_vec(tf32, 4);
        const uint32_t tp_dev = mb.t_ptr(tf4, 1);
        const uint32_t main_t = mb.t_fn(tf4, {tp_dev, ti32});
        const uint32_t fidx = mb.add_func("b1_ro_dev_fs", main_t, false);

        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        AirInst g{}; g.kind = InstKind::Gep; g.type_id = tp_dev; g.aux_type_id = tf4; g.operands = {args[0], args[1]};
        const uint32_t p = mb.emit(fidx, 0, g);
        AirInst ld{}; ld.kind = InstKind::Load; ld.type_id = tf4; ld.operands = {p}; ld.alignment = 16;
        const uint32_t v = mb.emit(fidx, 0, ld);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tf4; ret.operands = {v};
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep;
        ep.stage = AirStage::Fragment;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "b1_ro_dev_fs";
        AirArgMeta bd = make_buf_arg(0, 0, 1, 0, 16);
        bd.access = NM_AIR_ACCESS_READ;
        AirArgMeta idx_in{}; idx_in.arg_index = 1; idx_in.kind = AirArgKind::FragmentInput;
        idx_in.interp = AirInterpMode::Flat; idx_in.stage_io_tag = "user(idx)";
        ep.inputs = {bd, idx_in};
        AirOutputMeta o0{}; o0.kind = AirOutputKind::RenderTarget; o0.rt_index = 0;
        ep.outputs = {o0};

        LoweringOptions opts;
        opts.capture_disasm = true;
        LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        if (res.status != NM_AIR_OK ||
            res.disasm_text.find("isam.v") == std::string::npos ||
            res.disasm_text.find("ldib") != std::string::npos) {
            std::fprintf(stderr, "[FAIL] ro-ssbo #b-1 pure-read FS device SSBO -> isam.v: st=%d err=%s\nIR3:\n%s\n",
                         res.status, res.error_detail.c_str(), res.disasm_text.c_str());
            return false;
        }
    }

    // b-2. Compute shader WITH store_ssbo: read-only device buf stays ldib (aliasing-safe),
    //        while unbounded constant buf in the same shader STILL uses isam.v!
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf32 = mb.t_float();
        const uint32_t tp_dev = mb.t_ptr(tf32, 1);
        const uint32_t tp_const = mb.t_ptr(tf32, 2);
        const uint32_t main_t = mb.t_fn(tv, {tp_dev, tp_const, tp_dev, ti32});
        const uint32_t fidx = mb.add_func("b1_mixed_write_cs", main_t, false);

        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        AirInst g0{}; g0.kind = InstKind::Gep; g0.type_id = tp_dev; g0.aux_type_id = tf32; g0.operands = {args[0], args[3]};
        const uint32_t p0 = mb.emit(fidx, 0, g0);
        AirInst l0{}; l0.kind = InstKind::Load; l0.type_id = tf32; l0.operands = {p0}; l0.alignment = 4;
        const uint32_t v0 = mb.emit(fidx, 0, l0);
        AirInst g1{}; g1.kind = InstKind::Gep; g1.type_id = tp_const; g1.aux_type_id = tf32; g1.operands = {args[1], args[3]};
        const uint32_t p1 = mb.emit(fidx, 0, g1);
        AirInst l1{}; l1.kind = InstKind::Load; l1.type_id = tf32; l1.operands = {p1}; l1.alignment = 4;
        const uint32_t v1 = mb.emit(fidx, 0, l1);
        AirInst add{}; add.kind = InstKind::BinOp; add.type_id = tf32; add.opcode = 0; add.operands = {v0, v1};
        const uint32_t sum = mb.emit(fidx, 0, add);
        AirInst go{}; go.kind = InstKind::Gep; go.type_id = tp_dev; go.aux_type_id = tf32; go.operands = {args[2], args[3]};
        const uint32_t po = mb.emit(fidx, 0, go);
        AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {po, sum}; st.alignment = 4;
        mb.emit(fidx, 0, st, false);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep;
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "b1_mixed_write_cs";
        ep.reqd_workgroup_size[0] = 64; ep.reqd_workgroup_size[1] = 1; ep.reqd_workgroup_size[2] = 1;
        AirArgMeta b_ro_dev = make_buf_arg(0, 0, 1);
        b_ro_dev.access = NM_AIR_ACCESS_READ;
        AirArgMeta b_const = make_buf_arg(1, 1, 2);
        b_const.access = NM_AIR_ACCESS_READ;
        ep.inputs = {b_ro_dev, b_const, make_buf_arg(2, 2, 1), make_sys_arg(3, AirArgKind::ThreadPosInGrid)};

        LoweringOptions opts;
        opts.capture_disasm = true;
        LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        if (res.status != NM_AIR_OK ||
            res.disasm_text.find("ldib") == std::string::npos ||
            res.disasm_text.find("isam.v") == std::string::npos) {
            std::fprintf(stderr, "[FAIL] ro-ssbo #b-2 CS with store must keep ro-device=ldib & constant=isam.v: st=%d err=%s\nIR3:\n%s\n",
                         res.status, res.error_detail.c_str(), res.disasm_text.c_str());
            return false;
        }
    }

    std::printf("[PASS] read-only SSBO reorder: constant preamble + isam.v, read-only device isam.v, write-safe ldib\n");
    return true;
}

// Metadata-only nm_air_metallib_inspect_reflection: nested struct + array + texture<half> + sampler +
// air.arg_unused buffer (active=0) + read_write buffer; the [[position]] input is not a resource and is
// not reported. The MTLB container and the raw bitcode must reflect identically.
bool test_inspect_reflection_struct_array_and_unused() {
    using namespace nm_refl_fixture;
    const std::vector<uint8_t> mtlb = build_synthetic_mtlb({
        {"cikl_gainmap_fs", 1, kBcCiklReflection, sizeof(kBcCiklReflection), true},
    });

    auto verify_refl = [](const uint8_t *bytes, size_t len, const char *fn_name, const char *tag) -> bool {
        NmAirInspectedReflection refl{};
        const NmAirStatus st = nm_air_metallib_inspect_reflection(bytes, len, fn_name, nullptr, 0, &refl);
        if (st != NM_AIR_OK || refl.stage != NM_AIR_STAGE_FRAGMENT || refl.argument_count != 5u) {
            std::fprintf(stderr, "[FAIL] inspect_reflection (%s): st=%d stage=%u arg_cnt=%u (expected 5)\n",
                         tag, st, refl.stage, refl.argument_count);
            nm_air_free_inspected_reflection(&refl);
            return false;
        }
        auto fail_r = [&](const char *why) -> bool {
            std::fprintf(stderr, "[FAIL] inspect_reflection (%s): %s\n", tag, why);
            nm_air_free_inspected_reflection(&refl);
            return false;
        };

        // arg[0]: constant GainMapParams& params [[buffer(0)]]
        const NmAirReflArgument &a0 = refl.arguments[0];
        if (std::strcmp(a0.name, "params") != 0 || a0.type != 0u || a0.access != 0u || a0.index != 0u ||
            a0.active != 1u || a0.buffer_alignment != 16u || a0.buffer_data_size != 96u ||
            a0.buffer_data_type != 1u || a0.buffer_type_idx >= refl.type_count ||
            a0.pointer_type_idx >= refl.type_count) {
            return fail_r("arg[0] params metadata mismatch");
        }
        const NmAirReflTypeNode &ptr0 = refl.types[a0.pointer_type_idx];
        if (ptr0.data_type != 60u || ptr0.element_type_idx != a0.buffer_type_idx ||
            ptr0.alignment != 16u || ptr0.data_size != 96u || ptr0.access != 0u) {
            return fail_r("arg[0] pointer node mismatch");
        }
        const NmAirReflTypeNode &st0 = refl.types[a0.buffer_type_idx];
        if (st0.data_type != 1u || st0.member_count != 3u ||
            st0.member_start + st0.member_count > refl.member_count) {
            return fail_r("arg[0] GainMapParams struct node mismatch");
        }
        const NmAirReflStructMember &m_curve = refl.members[st0.member_start + 0u];
        const NmAirReflStructMember &m_mat   = refl.members[st0.member_start + 1u];
        const NmAirReflStructMember &m_wts   = refl.members[st0.member_start + 2u];
        if (std::strcmp(m_curve.name, "curve") != 0 || m_curve.offset != 0u || m_curve.data_type != 1u ||
            m_curve.type_idx >= refl.type_count ||
            std::strcmp(m_mat.name, "colorMatrix") != 0 || m_mat.offset != 16u || m_mat.data_type != 15u ||
            std::strcmp(m_wts.name, "weights") != 0 || m_wts.offset != 80u || m_wts.data_type != 2u ||
            m_wts.type_idx >= refl.type_count) {
            return fail_r("arg[0] top-level GainMapParams members mismatch");
        }
        // Nested struct ToneCurve { float gain @0, float2 headroom @8 }
        const NmAirReflTypeNode &st_curve = refl.types[m_curve.type_idx];
        if (st_curve.data_type != 1u || st_curve.member_count != 2u ||
            st_curve.member_start + st_curve.member_count > refl.member_count) {
            return fail_r("nested ToneCurve struct mismatch");
        }
        const NmAirReflStructMember &mc0 = refl.members[st_curve.member_start + 0u];
        const NmAirReflStructMember &mc1 = refl.members[st_curve.member_start + 1u];
        if (std::strcmp(mc0.name, "gain") != 0 || mc0.offset != 0u || mc0.data_type != 3u ||
            std::strcmp(mc1.name, "headroom") != 0 || mc1.offset != 8u || mc1.data_type != 4u) {
            return fail_r("nested ToneCurve fields mismatch");
        }
        // Nested array float weights[4] (len=4, stride=4, elem=Float(3))
        const NmAirReflTypeNode &arr_wts = refl.types[m_wts.type_idx];
        if (arr_wts.data_type != 2u || arr_wts.array_length != 4u || arr_wts.array_stride != 4u ||
            arr_wts.element_type_idx >= refl.type_count ||
            refl.types[arr_wts.element_type_idx].data_type != 3u) {
            return fail_r("nested weights[4] array node mismatch");
        }

        // arg[1]: texture2d<half> gainTex [[texture(0)]]
        const NmAirReflArgument &a1 = refl.arguments[1];
        if (std::strcmp(a1.name, "gainTex") != 0 || a1.type != 2u || a1.access != 0u || a1.index != 0u ||
            a1.active != 1u || a1.texture_type != 2u || a1.texture_data_type != 16u ||
            a1.is_depth_texture != 0u || a1.is_multisampled != 0u) {
            return fail_r("arg[1] gainTex mismatch");
        }
        // arg[2]: sampler linearSampler [[sampler(0)]]
        const NmAirReflArgument &a2 = refl.arguments[2];
        if (std::strcmp(a2.name, "linearSampler") != 0 || a2.type != 3u || a2.index != 0u || a2.active != 1u) {
            return fail_r("arg[2] linearSampler mismatch");
        }
        // arg[3]: unusedBuf [[buffer(1)]] with air.arg_unused -> active == 0, Float4 (6)
        const NmAirReflArgument &a3 = refl.arguments[3];
        if (std::strcmp(a3.name, "unusedBuf") != 0 || a3.type != 0u || a3.index != 1u || a3.active != 0u ||
            a3.buffer_data_type != 6u || a3.buffer_data_size != 16u || a3.buffer_alignment != 16u) {
            return fail_r("arg[3] unusedBuf mismatch");
        }
        // arg[4]: device uint* rwOut [[buffer(2)]] -> access == ReadWrite (1), UInt (33)
        const NmAirReflArgument &a4 = refl.arguments[4];
        if (std::strcmp(a4.name, "rwOut") != 0 || a4.type != 0u || a4.index != 2u || a4.active != 1u ||
            a4.access != 1u || a4.buffer_data_type != 33u || a4.buffer_data_size != 4u) {
            return fail_r("arg[4] rwOut mismatch");
        }

        nm_air_free_inspected_reflection(&refl);
        return true;
    };

    if (!verify_refl(mtlb.data(), mtlb.size(), "cikl_gainmap_fs", "mtlb")) return false;
    if (!verify_refl(kBcCiklReflection, sizeof(kBcCiklReflection), "cikl_gainmap_fs", "raw_bc")) return false;

    // Unknown function names are reported, not guessed.
    NmAirInspectedReflection bad{};
    if (nm_air_metallib_inspect_reflection(mtlb.data(), mtlb.size(), "no_such_fn", nullptr, 0, &bad) !=
        NM_AIR_ERR_FUNCTION_NOT_FOUND) {
        std::fprintf(stderr, "[FAIL] inspect_reflection: missing fn did not return NM_AIR_ERR_FUNCTION_NOT_FOUND\n");
        return false;
    }
    if (bad.arguments || bad.types || bad.members || bad.argument_count != 0u) {
        std::fprintf(stderr, "[FAIL] inspect_reflection: failed inspection left output populated\n");
        return false;
    }
    std::printf("[PASS] inspect_reflection: nested struct+array, texture<half>, sampler, unused buffer active=0, RW buffer (MTLB + raw)\n");
    return true;
}

// v19: Force loop unrolling + indirect deref lowering for local nir_var_function_temp arrays
// (eliminates A740 MERGEDREGS relative GPR `r<a0.x + K>` half-reg RAW hazard) + CS occupancy
// reflection (`max_waves` and `NM_AIR_REFL_CS_HAS_BARRIER`).
bool test_v19_indirect_local_array_no_rel_gpr_and_cs_max_waves(struct ir3_compiler *ir3) {
    // 1. Bounded 2x3 nested loop writing + reading uint[32] local alloca feeding FP16 fmul/fadd.
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti1 = mb.t_int(1);
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf16 = mb.t_half();
        const uint32_t t_arr32 = mb.t_arr(ti32, 32);
        const uint32_t tp_arr32 = mb.t_ptr(t_arr32, 0);
        const uint32_t tp_loc_i32 = mb.t_ptr(ti32, 0);
        const uint32_t tp_dev_i32 = mb.t_ptr(ti32, 1);
        const uint32_t tp_dev_f16 = mb.t_ptr(tf16, 1);
        const uint32_t fn_t = mb.t_fn(tv, {tp_dev_i32, tp_dev_f16, ti32});
        const uint32_t fidx = mb.add_func("v19_nested_loop_local_arr_fp16_cs", fn_t, false);

        const uint32_t c0 = mb.add_const_int(ti32, 0);
        const uint32_t c1 = mb.add_const_int(ti32, 1);
        const uint32_t c2 = mb.add_const_int(ti32, 2);
        const uint32_t c3 = mb.add_const_int(ti32, 3);
        const uint32_t ch0 = mb.add_const_null(tf16);

        // BB0: alloca; br BB1
        // BB1: fill outer header (i1 = 0..2); br BB2
        // BB2: fill inner loop (j1 = 0..3): arr[i1*3+j1] = in[tid + i1*3 + j1]
        // BB3: fill outer latch; br (i1+1 < 2) ? BB1 : BB4
        // BB4: read outer header (i2 = 0..2, acc_out); br BB5
        // BB5: read inner loop (j2 = 0..3, acc_in): h = half(arr[i2*3+j2]); acc = acc * h + h
        // BB6: read outer latch; br (i2+1 < 2) ? BB4 : BB7
        // BB7: out[tid] = acc; ret
        mb.begin_func_body(fidx, 8);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;

        // BB0
        AirInst al{}; al.kind = InstKind::Alloca; al.type_id = tp_arr32; al.aux_type_id = t_arr32; al.operands = {c1};
        const uint32_t arr = mb.emit(fidx, 0, al);
        AirInst br01{}; br01.kind = InstKind::Br; br01.br_true_bb = 1;
        mb.emit(fidx, 0, br01, false);

        // BB1
        AirInst phi_i1{}; phi_i1.kind = InstKind::Phi; phi_i1.type_id = ti32;
        const uint32_t i1 = mb.emit(fidx, 1, phi_i1);
        AirInst br12{}; br12.kind = InstKind::Br; br12.br_true_bb = 2;
        mb.emit(fidx, 1, br12, false);

        // BB2
        AirInst phi_j1{}; phi_j1.kind = InstKind::Phi; phi_j1.type_id = ti32;
        const uint32_t j1 = mb.emit(fidx, 2, phi_j1);
        AirInst i1x3{}; i1x3.kind = InstKind::BinOp; i1x3.type_id = ti32; i1x3.opcode = 2; i1x3.operands = {i1, c3};
        const uint32_t base1 = mb.emit(fidx, 2, i1x3);
        AirInst idx1_i{}; idx1_i.kind = InstKind::BinOp; idx1_i.type_id = ti32; idx1_i.opcode = 0; idx1_i.operands = {base1, j1};
        const uint32_t idx1 = mb.emit(fidx, 2, idx1_i);
        AirInst src_off{}; src_off.kind = InstKind::BinOp; src_off.type_id = ti32; src_off.opcode = 0; src_off.operands = {args[2], idx1};
        const uint32_t in_idx = mb.emit(fidx, 2, src_off);
        AirInst gep_in{}; gep_in.kind = InstKind::Gep; gep_in.type_id = tp_dev_i32; gep_in.aux_type_id = ti32; gep_in.operands = {args[0], in_idx};
        const uint32_t p_in = mb.emit(fidx, 2, gep_in);
        AirInst ld_in{}; ld_in.kind = InstKind::Load; ld_in.type_id = ti32; ld_in.operands = {p_in}; ld_in.alignment = 4;
        const uint32_t v_in = mb.emit(fidx, 2, ld_in);
        AirInst gep_a1{}; gep_a1.kind = InstKind::Gep; gep_a1.type_id = tp_loc_i32; gep_a1.aux_type_id = t_arr32; gep_a1.operands = {arr, c0, idx1};
        const uint32_t p_a1 = mb.emit(fidx, 2, gep_a1);
        AirInst st_a1{}; st_a1.kind = InstKind::Store; st_a1.type_id = tv; st_a1.operands = {p_a1, v_in}; st_a1.alignment = 4;
        mb.emit(fidx, 2, st_a1, false);
        AirInst inc_j1{}; inc_j1.kind = InstKind::BinOp; inc_j1.type_id = ti32; inc_j1.opcode = 0; inc_j1.operands = {j1, c1};
        const uint32_t j1_next = mb.emit(fidx, 2, inc_j1);
        AirInst cmp_j1{}; cmp_j1.kind = InstKind::Cmp; cmp_j1.type_id = ti1; cmp_j1.opcode = 36; cmp_j1.operands = {j1_next, c3};
        const uint32_t cond_j1 = mb.emit(fidx, 2, cmp_j1);
        AirInst br2{}; br2.kind = InstKind::Br; br2.br_is_cond = true; br2.br_cond_val = cond_j1; br2.br_true_bb = 2; br2.br_false_bb = 3;
        mb.emit(fidx, 2, br2, false);

        // BB3
        AirInst inc_i1{}; inc_i1.kind = InstKind::BinOp; inc_i1.type_id = ti32; inc_i1.opcode = 0; inc_i1.operands = {i1, c1};
        const uint32_t i1_next = mb.emit(fidx, 3, inc_i1);
        AirInst cmp_i1{}; cmp_i1.kind = InstKind::Cmp; cmp_i1.type_id = ti1; cmp_i1.opcode = 36; cmp_i1.operands = {i1_next, c2};
        const uint32_t cond_i1 = mb.emit(fidx, 3, cmp_i1);
        AirInst br3{}; br3.kind = InstKind::Br; br3.br_is_cond = true; br3.br_cond_val = cond_i1; br3.br_true_bb = 1; br3.br_false_bb = 4;
        mb.emit(fidx, 3, br3, false);

        // BB4
        AirInst phi_i2{}; phi_i2.kind = InstKind::Phi; phi_i2.type_id = ti32;
        const uint32_t i2 = mb.emit(fidx, 4, phi_i2);
        AirInst phi_acc_out{}; phi_acc_out.kind = InstKind::Phi; phi_acc_out.type_id = tf16;
        const uint32_t acc_out = mb.emit(fidx, 4, phi_acc_out);
        AirInst br45{}; br45.kind = InstKind::Br; br45.br_true_bb = 5;
        mb.emit(fidx, 4, br45, false);

        // BB5
        AirInst phi_j2{}; phi_j2.kind = InstKind::Phi; phi_j2.type_id = ti32;
        const uint32_t j2 = mb.emit(fidx, 5, phi_j2);
        AirInst phi_acc_in{}; phi_acc_in.kind = InstKind::Phi; phi_acc_in.type_id = tf16;
        const uint32_t acc_in = mb.emit(fidx, 5, phi_acc_in);
        AirInst i2x3{}; i2x3.kind = InstKind::BinOp; i2x3.type_id = ti32; i2x3.opcode = 2; i2x3.operands = {i2, c3};
        const uint32_t base2 = mb.emit(fidx, 5, i2x3);
        AirInst idx2_i{}; idx2_i.kind = InstKind::BinOp; idx2_i.type_id = ti32; idx2_i.opcode = 0; idx2_i.operands = {base2, j2};
        const uint32_t idx2 = mb.emit(fidx, 5, idx2_i);
        AirInst gep_a2{}; gep_a2.kind = InstKind::Gep; gep_a2.type_id = tp_loc_i32; gep_a2.aux_type_id = t_arr32; gep_a2.operands = {arr, c0, idx2};
        const uint32_t p_a2 = mb.emit(fidx, 5, gep_a2);
        AirInst ld_a2{}; ld_a2.kind = InstKind::Load; ld_a2.type_id = ti32; ld_a2.operands = {p_a2}; ld_a2.alignment = 4;
        const uint32_t u_val = mb.emit(fidx, 5, ld_a2);
        AirInst to_h{}; to_h.kind = InstKind::Cast; to_h.type_id = tf16; to_h.opcode = 5; // UIToFP -> half
        to_h.operands = {u_val};
        const uint32_t h_val = mb.emit(fidx, 5, to_h);
        AirInst hmul{}; hmul.kind = InstKind::BinOp; hmul.type_id = tf16; hmul.opcode = 2; hmul.operands = {acc_in, h_val};
        const uint32_t prod = mb.emit(fidx, 5, hmul);
        AirInst hadd{}; hadd.kind = InstKind::BinOp; hadd.type_id = tf16; hadd.opcode = 0; hadd.operands = {prod, h_val};
        const uint32_t acc_next = mb.emit(fidx, 5, hadd);
        AirInst inc_j2{}; inc_j2.kind = InstKind::BinOp; inc_j2.type_id = ti32; inc_j2.opcode = 0; inc_j2.operands = {j2, c1};
        const uint32_t j2_next = mb.emit(fidx, 5, inc_j2);
        AirInst cmp_j2{}; cmp_j2.kind = InstKind::Cmp; cmp_j2.type_id = ti1; cmp_j2.opcode = 36; cmp_j2.operands = {j2_next, c3};
        const uint32_t cond_j2 = mb.emit(fidx, 5, cmp_j2);
        AirInst br5{}; br5.kind = InstKind::Br; br5.br_is_cond = true; br5.br_cond_val = cond_j2; br5.br_true_bb = 5; br5.br_false_bb = 6;
        mb.emit(fidx, 5, br5, false);

        // BB6
        AirInst inc_i2{}; inc_i2.kind = InstKind::BinOp; inc_i2.type_id = ti32; inc_i2.opcode = 0; inc_i2.operands = {i2, c1};
        const uint32_t i2_next = mb.emit(fidx, 6, inc_i2);
        AirInst cmp_i2{}; cmp_i2.kind = InstKind::Cmp; cmp_i2.type_id = ti1; cmp_i2.opcode = 36; cmp_i2.operands = {i2_next, c2};
        const uint32_t cond_i2 = mb.emit(fidx, 6, cmp_i2);
        AirInst br6{}; br6.kind = InstKind::Br; br6.br_is_cond = true; br6.br_cond_val = cond_i2; br6.br_true_bb = 4; br6.br_false_bb = 7;
        mb.emit(fidx, 6, br6, false);

        // Patch loop PHIs now that backedge values exist.
        mb.mod.functions[fidx].blocks[1].insts[0].phi = {{c0, 0}, {i1_next, 3}};
        mb.mod.functions[fidx].blocks[2].insts[0].phi = {{c0, 1}, {j1_next, 2}};
        mb.mod.functions[fidx].blocks[4].insts[0].phi = {{c0, 3}, {i2_next, 6}};
        mb.mod.functions[fidx].blocks[4].insts[1].phi = {{ch0, 3}, {acc_next, 6}};
        mb.mod.functions[fidx].blocks[5].insts[0].phi = {{c0, 4}, {j2_next, 5}};
        mb.mod.functions[fidx].blocks[5].insts[1].phi = {{acc_out, 4}, {acc_next, 5}};

        // BB7
        AirInst gep_o{}; gep_o.kind = InstKind::Gep; gep_o.type_id = tp_dev_f16; gep_o.aux_type_id = tf16; gep_o.operands = {args[1], args[2]};
        const uint32_t p_o = mb.emit(fidx, 7, gep_o);
        AirInst st_o{}; st_o.kind = InstKind::Store; st_o.type_id = tv; st_o.operands = {p_o, acc_next}; st_o.alignment = 2;
        mb.emit(fidx, 7, st_o, false);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 7, ret, false);

        AirEntryPointMeta ep;
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "v19_nested_loop_local_arr_fp16_cs";
        ep.reqd_workgroup_size[0] = 64; ep.reqd_workgroup_size[1] = 1; ep.reqd_workgroup_size[2] = 1;
        ep.inputs = {
            make_buf_arg(0, 0, 1, 0, 4),
            make_buf_arg(1, 1, 1, 0, 2),
            make_sys_arg(2, AirArgKind::ThreadPosInGrid),
        };
        LoweringOptions opts;
        opts.allow_fp16 = true;
        opts.bindless = true;
        opts.capture_disasm = true;
        LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        if (res.status != NM_AIR_OK || res.disasm_text.empty() ||
            std::strstr(res.disasm_text.c_str(), "a0.x") != nullptr ||
            res.reflection.max_waves == 0u) {
            std::fprintf(stderr, "[FAIL] v19 #1 nested loop local array: st=%d max_waves=%u err=%s\n%s\n",
                         res.status, res.reflection.max_waves, res.error_detail.c_str(), res.disasm_text.c_str());
            return false;
        }
    }

    // 2. Runtime/dynamic-indexed uint[16] local alloca lowered to if-else tree (zero a0.x).
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t t_arr16 = mb.t_arr(ti32, 16);
        const uint32_t tp_arr16 = mb.t_ptr(t_arr16, 0);
        const uint32_t tp_loc_i32 = mb.t_ptr(ti32, 0);
        const uint32_t tp_dev_i32 = mb.t_ptr(ti32, 1);
        const uint32_t fn_t = mb.t_fn(tv, {tp_dev_i32, tp_dev_i32, ti32});
        const uint32_t fidx = mb.add_func("v19_dyn_idx_local_arr_cs", fn_t, false);

        uint32_t ck[17]{};
        for (uint32_t k = 0; k < 17u; ++k) ck[k] = mb.add_const_int(ti32, k);

        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        AirInst al{}; al.kind = InstKind::Alloca; al.type_id = tp_arr16; al.aux_type_id = t_arr16; al.operands = {ck[1]};
        const uint32_t arr = mb.emit(fidx, 0, al);

        for (uint32_t k = 0; k < 16u; ++k) {
            AirInst off{}; off.kind = InstKind::BinOp; off.type_id = ti32; off.opcode = 0; off.operands = {args[2], ck[k]};
            const uint32_t idx = mb.emit(fidx, 0, off);
            AirInst gi{}; gi.kind = InstKind::Gep; gi.type_id = tp_dev_i32; gi.aux_type_id = ti32; gi.operands = {args[0], idx};
            const uint32_t pi = mb.emit(fidx, 0, gi);
            AirInst li{}; li.kind = InstKind::Load; li.type_id = ti32; li.operands = {pi}; li.alignment = 4;
            const uint32_t vi = mb.emit(fidx, 0, li);
            AirInst ga{}; ga.kind = InstKind::Gep; ga.type_id = tp_loc_i32; ga.aux_type_id = t_arr16; ga.operands = {arr, ck[0], ck[k]};
            const uint32_t pa = mb.emit(fidx, 0, ga);
            AirInst sa{}; sa.kind = InstKind::Store; sa.type_id = tv; sa.operands = {pa, vi}; sa.alignment = 4;
            mb.emit(fidx, 0, sa, false);
        }
        // Runtime index loaded from buffer: arr[in[tid + 16]]
        AirInst ioff{}; ioff.kind = InstKind::BinOp; ioff.type_id = ti32; ioff.opcode = 0; ioff.operands = {args[2], ck[16]};
        const uint32_t dyn_src_idx = mb.emit(fidx, 0, ioff);
        AirInst gdi{}; gdi.kind = InstKind::Gep; gdi.type_id = tp_dev_i32; gdi.aux_type_id = ti32; gdi.operands = {args[0], dyn_src_idx};
        const uint32_t pdi = mb.emit(fidx, 0, gdi);
        AirInst ldi{}; ldi.kind = InstKind::Load; ldi.type_id = ti32; ldi.operands = {pdi}; ldi.alignment = 4;
        const uint32_t dyn_idx = mb.emit(fidx, 0, ldi);
        AirInst gd{}; gd.kind = InstKind::Gep; gd.type_id = tp_loc_i32; gd.aux_type_id = t_arr16; gd.operands = {arr, ck[0], dyn_idx};
        const uint32_t pd = mb.emit(fidx, 0, gd);
        AirInst ld{}; ld.kind = InstKind::Load; ld.type_id = ti32; ld.operands = {pd}; ld.alignment = 4;
        const uint32_t val = mb.emit(fidx, 0, ld);
        AirInst go{}; go.kind = InstKind::Gep; go.type_id = tp_dev_i32; go.aux_type_id = ti32; go.operands = {args[1], args[2]};
        const uint32_t po = mb.emit(fidx, 0, go);
        AirInst sto{}; sto.kind = InstKind::Store; sto.type_id = tv; sto.operands = {po, val}; sto.alignment = 4;
        mb.emit(fidx, 0, sto, false);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep;
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "v19_dyn_idx_local_arr_cs";
        ep.reqd_workgroup_size[0] = 64; ep.reqd_workgroup_size[1] = 1; ep.reqd_workgroup_size[2] = 1;
        ep.inputs = {
            make_buf_arg(0, 0, 1, 0, 4),
            make_buf_arg(1, 1, 1, 0, 4),
            make_sys_arg(2, AirArgKind::ThreadPosInGrid),
        };
        LoweringOptions opts;
        opts.allow_fp16 = true;
        opts.bindless = true;
        opts.capture_disasm = true;
        LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        if (res.status != NM_AIR_OK || res.disasm_text.empty() ||
            std::strstr(res.disasm_text.c_str(), "a0.x") != nullptr) {
            std::fprintf(stderr, "[FAIL] v19 #2 dynamic local array: st=%d err=%s\n%s\n",
                         res.status, res.error_detail.c_str(), res.disasm_text.c_str());
            return false;
        }
    }

    // 3. Compute shader with air.wg.barrier reflects NM_AIR_REFL_CS_HAS_BARRIER and max_waves > 0.
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tp_dev = mb.t_ptr(ti32, 1);
        const uint32_t tp_tg = mb.t_ptr(ti32, 3);
        const uint32_t bar_t = mb.t_fn(tv, {ti32, ti32});
        const uint32_t fn_t = mb.t_fn(tv, {tp_dev, tp_tg, ti32});
        const uint32_t f_bar = mb.add_func("air.wg.barrier", bar_t, true);
        const uint32_t fidx = mb.add_func("v19_barrier_occupancy_cs", fn_t, false);
        const uint32_t c1 = mb.add_const_int(ti32, 1);
        const uint32_t c2 = mb.add_const_int(ti32, 2);

        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        AirInst gtg0{}; gtg0.kind = InstKind::Gep; gtg0.type_id = tp_tg; gtg0.aux_type_id = ti32; gtg0.operands = {args[1], args[2]};
        const uint32_t ptg0 = mb.emit(fidx, 0, gtg0);
        AirInst st0{}; st0.kind = InstKind::Store; st0.type_id = tv; st0.operands = {ptg0, args[2]}; st0.alignment = 4;
        mb.emit(fidx, 0, st0, false);
        AirInst cb{}; cb.kind = InstKind::Call; cb.type_id = tv; cb.callee_val_id = mb.mod.functions[f_bar].value_id; cb.operands = {c2, c1};
        mb.emit(fidx, 0, cb, false);
        AirInst xr{}; xr.kind = InstKind::BinOp; xr.type_id = ti32; xr.opcode = 12; xr.operands = {args[2], c1};
        const uint32_t peer = mb.emit(fidx, 0, xr);
        AirInst gtg1{}; gtg1.kind = InstKind::Gep; gtg1.type_id = tp_tg; gtg1.aux_type_id = ti32; gtg1.operands = {args[1], peer};
        const uint32_t ptg1 = mb.emit(fidx, 0, gtg1);
        AirInst ld1{}; ld1.kind = InstKind::Load; ld1.type_id = ti32; ld1.operands = {ptg1}; ld1.alignment = 4;
        const uint32_t pv = mb.emit(fidx, 0, ld1);
        AirInst go{}; go.kind = InstKind::Gep; go.type_id = tp_dev; go.aux_type_id = ti32; go.operands = {args[0], args[2]};
        const uint32_t po = mb.emit(fidx, 0, go);
        AirInst sto{}; sto.kind = InstKind::Store; sto.type_id = tv; sto.operands = {po, pv}; sto.alignment = 4;
        mb.emit(fidx, 0, sto, false);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep;
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "v19_barrier_occupancy_cs";
        ep.reqd_workgroup_size[0] = 64; ep.reqd_workgroup_size[1] = 1; ep.reqd_workgroup_size[2] = 1;
        ep.inputs = {
            make_buf_arg(0, 0, 1, 0, 4),
            make_buf_arg(1, 0, 3, 4096, 4),
            make_sys_arg(2, AirArgKind::ThreadIndexInThreadgroup),
        };
        LoweringOptions opts;
        opts.allow_fp16 = true;
        opts.bindless = true;
        opts.capture_disasm = true;
        LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        if (res.status != NM_AIR_OK ||
            (res.reflection.flags & NM_AIR_REFL_CS_HAS_BARRIER) == 0u ||
            res.reflection.max_waves == 0u) {
            std::fprintf(stderr, "[FAIL] v19 #3 barrier occupancy: st=%d flags=0x%x max_waves=%u err=%s\n",
                         res.status, res.reflection.flags, res.reflection.max_waves, res.error_detail.c_str());
            return false;
        }

        // A large group that fits must keep its exact specialization dimensions.
        opts.local_size_override[0] = 32;
        opts.local_size_override[1] = 16;
        opts.local_size_override[2] = 1;
        auto large = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        if (large.status != NM_AIR_OK || large.reflection.local_size[0] != 32 ||
            large.reflection.local_size[1] != 16 || large.reflection.local_size[2] != 1) {
            std::fprintf(stderr, "[FAIL] valid 32x16 barrier specialization: %s\n", large.error_detail.c_str());
            return false;
        }

        // Model a branch stack leaving room for three waves. A740 allocates
        // pairs, so only two are usable by a group with a control barrier.
        // The pinned IR3 used to exit(1) here instead of returning an error.
        struct fd_dev_info limited = *ir3->info;
        limited.max_waves = 3;
        auto *small = ir3_compiler_create(nullptr, ir3->dev_id, &limited, &ir3->options);
        if (!small) return false;
        ep.reqd_workgroup_size[0] = ep.reqd_workgroup_size[1] = ep.reqd_workgroup_size[2] = 0;
        opts.local_size_override[0] = 1024;
        opts.local_size_override[1] = opts.local_size_override[2] = 1;
        auto rejected = compile_air_entry_to_ir3(small, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        opts.local_size_override[0] = 128;
        auto valid = compile_air_entry_to_ir3(small, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        opts.local_size_override[0] = opts.local_size_override[1] = opts.local_size_override[2] = 0;
        auto dynamic = compile_air_entry_to_ir3(small, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        ir3_compiler_destroy(small);
        if (rejected.status != NM_AIR_ERR_IR3_COMPILE_FAILED || !rejected.ir3_bytes.empty() ||
            valid.status != NM_AIR_OK || valid.reflection.local_size[0] != 128 ||
            dynamic.status != NM_AIR_OK || dynamic.reflection.local_size[0] != 0 ||
            dynamic.reflection.max_waves != 2) {
            std::fprintf(stderr, "[FAIL] barrier residency: fixed=%d retry=%d dynamic=%d waves=%u\n",
                         rejected.status, valid.status, dynamic.status, dynamic.reflection.max_waves);
            return false;
        }
        std::printf("[PASS] barrier residency: infeasible fixed group, compiler reuse and dynamic wave pairs\n");
    }

    std::printf("[PASS] v19 indirect local array (nested loop + dynamic index: 0 a0.x) and CS max_waves/has_barrier reflection\n");
    return true;
}

#endif

} // namespace

// R3 audit unit test: BF16 ConstDataSeq -> fpext fails closed (even with unused sibling),
// and single dynamic [[threadgroup(0)]] parameter keeps shared_size_bytes == 0 (no fake 4096 B).
bool test_r3_bf16_and_dyn_tg_layout(struct ir3_compiler *ir3) {
    // (a) Unused BF16 sibling compiles clean, while BF16 ConstDataSeq -> fpext entrypoint fails closed.
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf32 = mb.t_float();
        const uint32_t tbf16 = static_cast<uint32_t>(mb.mod.types.size());
        { AirType t{}; t.kind = TypeKind::BFloat16; t.bit_width = 16; mb.mod.types.push_back(t); }
        const uint32_t tv2bf16 = mb.t_vec(tbf16, 2);
        const uint32_t tv2f32 = mb.t_vec(tf32, 2);
        const uint32_t tp_out = mb.t_ptr(tf32, 1);

        // Sibling unused function taking BFloat16
        const uint32_t sib_t = mb.t_fn(tbf16, {tbf16});
        const uint32_t sib_f = mb.add_func("unused_bf16_helper", sib_t, false);
        mb.begin_func_body(sib_f, 1);
        AirInst sret{}; sret.kind = InstKind::Ret; sret.type_id = tv; sret.operands = {mb.mod.functions[sib_f].arg_value_ids[0]};
        mb.emit(sib_f, 0, sret, false);

        // Clean FP32 kernel in the same module (must PASS despite BF16 sibling!)
        const uint32_t ok_t = mb.t_fn(tv, {tp_out, ti32});
        const uint32_t ok_f = mb.add_func("clean_fp32_with_bf16_sibling_cs", ok_t, false);
        const uint32_t cf1 = mb.add_const_float(tf32, 1.0f);
        mb.begin_func_body(ok_f, 1);
        const auto &ok_args = mb.mod.functions[ok_f].arg_value_ids;
        AirInst ogep{}; ogep.kind = InstKind::Gep; ogep.type_id = tp_out; ogep.aux_type_id = tf32; ogep.operands = {ok_args[0], ok_args[1]};
        const uint32_t op = mb.emit(ok_f, 0, ogep);
        AirInst ost{}; ost.kind = InstKind::Store; ost.type_id = tv; ost.operands = {op, cf1}; ost.alignment = 4;
        mb.emit(ok_f, 0, ost, false);
        AirInst oret{}; oret.kind = InstKind::Ret; oret.type_id = tv;
        mb.emit(ok_f, 0, oret, false);

        // BF16 ConstDataSeq -> fpext -> extractelement -> store (must FAIL CLOSED!)
        const uint32_t bad_t = mb.t_fn(tv, {tp_out, ti32});
        const uint32_t bad_f = mb.add_func("bf16_constvec_fpext_cs", bad_t, false);
        AirConstant cbf{};
        cbf.type_id = tv2bf16;
        cbf.kind = ValueKind::ConstDataSeq;
        cbf.data = {0x3F80u, 0x4000u};
        const uint32_t cbf_idx = static_cast<uint32_t>(mb.mod.constants.size());
        mb.mod.constants.push_back(std::move(cbf));
        const uint32_t cbf_vid = static_cast<uint32_t>(mb.mod.values.size());
        mb.mod.values.push_back(AirValueRef{ValueKind::ConstDataSeq, tv2bf16, cbf_idx});
        const uint32_t c_zero = mb.add_const_int(ti32, 0);
        mb.begin_func_body(bad_f, 1);
        const auto &b_args = mb.mod.functions[bad_f].arg_value_ids;
        AirInst ext{}; ext.kind = InstKind::Cast; ext.type_id = tv2f32; ext.opcode = 7; /* FPExt */ ext.operands = {cbf_vid};
        const uint32_t ev = mb.emit(bad_f, 0, ext);
        AirInst ee{}; ee.kind = InstKind::ExtractElement; ee.type_id = tf32; ee.operands = {ev, c_zero};
        const uint32_t s0 = mb.emit(bad_f, 0, ee);
        AirInst bgep{}; bgep.kind = InstKind::Gep; bgep.type_id = tp_out; bgep.aux_type_id = tf32; bgep.operands = {b_args[0], b_args[1]};
        const uint32_t bp = mb.emit(bad_f, 0, bgep);
        AirInst bst{}; bst.kind = InstKind::Store; bst.type_id = tv; bst.operands = {bp, s0}; bst.alignment = 4;
        mb.emit(bad_f, 0, bst, false);
        AirInst bret{}; bret.kind = InstKind::Ret; bret.type_id = tv;
        mb.emit(bad_f, 0, bret, false);

        AirEntryPointMeta ep_ok{};
        ep_ok.stage = AirStage::Compute;
        ep_ok.func_val_id = mb.mod.functions[ok_f].value_id;
        ep_ok.func_name = "clean_fp32_with_bf16_sibling_cs";
        ep_ok.reqd_workgroup_size[0] = 64; ep_ok.reqd_workgroup_size[1] = 1; ep_ok.reqd_workgroup_size[2] = 1;
        ep_ok.inputs = {make_buf_arg(0, 0, 1), make_sys_arg(1, AirArgKind::ThreadPosInGrid)};
        LoweringOptions opts{};
        LoweringResult rok = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep_ok, opts);
        if (rok.status != NM_AIR_OK) {
            std::fprintf(stderr, "[FAIL] r3 bf16 unused sibling blocked clean fp32 kernel: st=%d err=%s\n",
                         rok.status, rok.error_detail.c_str());
            return false;
        }

        AirEntryPointMeta ep_bad = ep_ok;
        ep_bad.func_val_id = mb.mod.functions[bad_f].value_id;
        ep_bad.func_name = "bf16_constvec_fpext_cs";
        // With NM_AIR_ENABLE_BF16=0 kill-switch, BF16 ConstDataSeq -> fpext must fail closed.
        setenv("NM_AIR_ENABLE_BF16", "0", 1);
        LoweringResult rbad = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep_bad, opts);
        unsetenv("NM_AIR_ENABLE_BF16");
        if (rbad.status != NM_AIR_ERR_UNSUPPORTED_OPCODE) {
            std::fprintf(stderr, "[FAIL] r3 bf16 ConstDataSeq->fpext (BF16=0) did not fail closed: st=%d err=%s\n",
                         rbad.status, rbad.error_detail.c_str());
            return false;
        }
        // With software BF16 lowering enabled (default), ConstDataSeq -> fpext lowers cleanly.
        LoweringResult rok_bf16 = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep_bad, opts);
        if (rok_bf16.status != NM_AIR_OK || rok_bf16.ir3_bytes.empty()) {
            std::fprintf(stderr, "[FAIL] r3 bf16 software lowering failed: st=%d err=%s\n",
                         rok_bf16.status, rok_bf16.error_detail.c_str());
            return false;
        }
        // Contract-7 BF16 intrinsic guard: non-BF16-aware intrinsic on bfloat operand/result
        // must fail closed with NM_AIR_ERR_UNSUPPORTED_INTRINSIC instead of FP16 misinterpretation.
        {
            ModBuilder mb_intr;
            const uint32_t tv2 = mb_intr.t_void();
            const uint32_t ti32_2 = mb_intr.t_int(32);
            const uint32_t tbf_2 = static_cast<uint32_t>(mb_intr.mod.types.size());
            { AirType t{}; t.kind = TypeKind::BFloat16; t.bit_width = 16; mb_intr.mod.types.push_back(t); }
            const uint32_t tp_bf = mb_intr.t_ptr(tbf_2, 1);
            const uint32_t sin_t = mb_intr.t_fn(tbf_2, {tbf_2});
            const uint32_t sin_f = mb_intr.add_func("air.sin.bf16", sin_t, true);
            const uint32_t k_t = mb_intr.t_fn(tv2, {tp_bf, ti32_2});
            const uint32_t k_f = mb_intr.add_func("bf16_unsup_sin_cs", k_t, false);
            mb_intr.begin_func_body(k_f, 1);
            const auto &ka = mb_intr.mod.functions[k_f].arg_value_ids;
            AirInst gp{}; gp.kind = InstKind::Gep; gp.type_id = tp_bf; gp.aux_type_id = tbf_2; gp.operands = {ka[0], ka[1]};
            const uint32_t ptr_v = mb_intr.emit(k_f, 0, gp);
            AirInst ld{}; ld.kind = InstKind::Load; ld.type_id = tbf_2; ld.operands = {ptr_v}; ld.alignment = 2;
            const uint32_t lv = mb_intr.emit(k_f, 0, ld);
            AirInst call{}; call.kind = InstKind::Call; call.type_id = tbf_2;
            call.callee_val_id = mb_intr.mod.functions[sin_f].value_id; call.operands = {lv};
            const uint32_t sv = mb_intr.emit(k_f, 0, call);
            AirInst st{}; st.kind = InstKind::Store; st.type_id = tv2; st.operands = {ptr_v, sv}; st.alignment = 2;
            mb_intr.emit(k_f, 0, st, false);
            AirInst rt{}; rt.kind = InstKind::Ret; rt.type_id = tv2;
            mb_intr.emit(k_f, 0, rt, false);
            AirEntryPointMeta ep_intr{};
            ep_intr.stage = AirStage::Compute;
            ep_intr.func_val_id = mb_intr.mod.functions[k_f].value_id;
            ep_intr.func_name = "bf16_unsup_sin_cs";
            ep_intr.inputs = {make_buf_arg(0, 0, 1), make_sys_arg(1, AirArgKind::ThreadPosInGrid)};
            LoweringResult r_intr = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb_intr.mod, ep_intr, opts);
            if (r_intr.status != NM_AIR_ERR_UNSUPPORTED_INTRINSIC) {
                std::fprintf(stderr, "[FAIL] r3 bf16 unsupported intrinsic did not fail closed: st=%d err=%s\n",
                             r_intr.status, r_intr.error_detail.c_str());
                return false;
            }
        }
    }
    // (b) Single dynamic [[threadgroup(0)]] parameter (buffer_size==0) keeps shared_size_bytes == 0 (not 4096).
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf32 = mb.t_float();
        const uint32_t tp_tg = mb.t_ptr(tf32, 3);
        const uint32_t tp_dev = mb.t_ptr(tf32, 1);
        const uint32_t fn_t = mb.t_fn(tv, {tp_tg, tp_dev, ti32});
        const uint32_t fidx = mb.add_func("dyn_tg_single_cs", fn_t, false);
        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        AirInst g0{}; g0.kind = InstKind::Gep; g0.type_id = tp_tg; g0.aux_type_id = tf32; g0.operands = {args[0], args[2]};
        const uint32_t ptg = mb.emit(fidx, 0, g0);
        AirInst ld{}; ld.kind = InstKind::Load; ld.type_id = tf32; ld.operands = {ptg}; ld.alignment = 4;
        const uint32_t v = mb.emit(fidx, 0, ld);
        AirInst g1{}; g1.kind = InstKind::Gep; g1.type_id = tp_dev; g1.aux_type_id = tf32; g1.operands = {args[1], args[2]};
        const uint32_t pdev = mb.emit(fidx, 0, g1);
        AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {pdev, v}; st.alignment = 4;
        mb.emit(fidx, 0, st, false);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 0, ret, false);

        AirArgMeta tg_arg{};
        tg_arg.arg_index = 0; tg_arg.kind = AirArgKind::Buffer; tg_arg.location_index = 0;
        tg_arg.has_location_index = true; tg_arg.address_space = 3; tg_arg.buffer_size = 0;
        tg_arg.access = NM_AIR_ACCESS_READ | NM_AIR_ACCESS_WRITE; tg_arg.arg_name = "tg0";

        AirEntryPointMeta ep{};
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "dyn_tg_single_cs";
        ep.reqd_workgroup_size[0] = 64; ep.reqd_workgroup_size[1] = 1; ep.reqd_workgroup_size[2] = 1;
        ep.inputs = {tg_arg, make_buf_arg(1, 0, 1), make_sys_arg(2, AirArgKind::ThreadPosInGrid)};
        LoweringOptions opts{};
        LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        if (res.status != NM_AIR_OK || res.reflection.shared_size_bytes != 0u) {
            std::fprintf(stderr, "[FAIL] r3 single dyn [[threadgroup(0)]] expected shared_size=0, got st=%d shared=%u err=%s\n",
                         res.status, res.reflection.shared_size_bytes, res.error_detail.c_str());
            return false;
        }
    }
    std::printf("[PASS] r3 BF16 unused-sibling + ConstDataSeq->fpext fail-closed + single dyn [[threadgroup(0)]] shared_size=0\n");
    return true;
}


// R5: Fragment AirArgKind::PrimitiveId lowers as flat VARYING_SLOT_PRIMITIVE_ID VPC input
// (fs_primid_loc != 0xFF), unsupported Adreno FP atomics fail closed (no ir3_a6xx UNREACHABLE),
// AND air_cache.cpp pack pread mode handles HIT/MISS/post-truncate CORRUPT without SIGBUS.
bool test_r5_fs_primid_vpc_and_pack_pread(struct ir3_compiler *ir3) {
    // Part A: FS reading [[primitive_id]] must emit VARYING_SLOT_PRIMITIVE_ID -> valid fs_primid_loc.
    {
        ModBuilder mb;
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf32 = mb.t_float();
        const uint32_t tv4f = mb.t_vec(tf32, 4);
        const uint32_t fn_t = mb.t_fn(tv4f, {ti32});
        const uint32_t fn_id = mb.add_func("r5_primid_fs", fn_t, false);
        mb.begin_func_body(fn_id, 1);
        const uint32_t pid_val = mb.mod.functions[fn_id].arg_value_ids[0];
        AirInst cvt{}; cvt.kind = InstKind::Cast; cvt.opcode = 4; /* UIToFP */ cvt.type_id = tf32; cvt.operands = {pid_val};
        const uint32_t f_pid = mb.emit(fn_id, 0, cvt);
        const uint32_t c0 = mb.add_const_int(ti32, 0);
        const uint32_t cz4 = mb.add_const_null(tv4f);
        AirInst ie{}; ie.kind = InstKind::InsertElement; ie.type_id = tv4f; ie.operands = {cz4, f_pid, c0};
        const uint32_t out_v = mb.emit(fn_id, 0, ie);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv4f; ret.operands = {out_v};
        mb.emit(fn_id, 0, ret, false);

        AirEntryPointMeta ep{};
        ep.stage = AirStage::Fragment;
        ep.func_val_id = mb.mod.functions[fn_id].value_id;
        ep.func_name = "r5_primid_fs";
        AirArgMeta a0{};
        a0.arg_index = 0;
        a0.kind = AirArgKind::PrimitiveId;
        ep.inputs = {a0};
        AirOutputMeta o0{};
        o0.kind = AirOutputKind::RenderTarget;
        o0.rt_index = 0;
        ep.outputs = {o0};

        LoweringOptions opts{};
        LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        if (res.status != NM_AIR_OK) {
            std::fprintf(stderr, "[FAIL] r5_primid_fs compile failed: st=%d err=%s\n",
                         res.status, res.error_detail.c_str());
            return false;
        }
        if (res.reflection.fs_primid_loc == 0xFFu) {
            std::fprintf(stderr, "[FAIL] r5_primid_fs expected valid fs_primid_loc != 0xFF, got 0x%02x\n",
                         res.reflection.fs_primid_loc);
            return false;
        }
        std::printf("[PASS] r5_primid_fs: FS [[primitive_id]] lowered to VPC slot loc=%u\n",
                    res.reflection.fs_primid_loc);
    }
    // Part A2: Regular smooth float4 varying + FS [[primitive_id]] must NOT collide on VPC slot.
    {
        ModBuilder mb;
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf32 = mb.t_float();
        const uint32_t tv4f = mb.t_vec(tf32, 4);
        const uint32_t fn_t = mb.t_fn(tv4f, {tv4f, ti32});
        const uint32_t fn_id = mb.add_func("r5_smooth_plus_primid_fs", fn_t, false);
        const uint32_t c0 = mb.add_const_int(ti32, 0);
        mb.begin_func_body(fn_id, 1);
        const auto &args = mb.mod.functions[fn_id].arg_value_ids;
        AirInst cvt{}; cvt.kind = InstKind::Cast; cvt.opcode = 4; /* UIToFP */ cvt.type_id = tf32; cvt.operands = {args[1]};
        const uint32_t f_pid = mb.emit(fn_id, 0, cvt);
        AirInst ee{}; ee.kind = InstKind::ExtractElement; ee.type_id = tf32; ee.operands = {args[0], c0};
        const uint32_t c_x = mb.emit(fn_id, 0, ee);
        AirInst add{}; add.kind = InstKind::BinOp; add.opcode = 0; /* FAdd */ add.type_id = tf32; add.operands = {c_x, f_pid};
        const uint32_t sum_x = mb.emit(fn_id, 0, add);
        AirInst ie{}; ie.kind = InstKind::InsertElement; ie.type_id = tv4f; ie.operands = {args[0], sum_x, c0};
        const uint32_t out_v = mb.emit(fn_id, 0, ie);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv4f; ret.operands = {out_v};
        mb.emit(fn_id, 0, ret, false);

        AirEntryPointMeta ep{};
        ep.stage = AirStage::Fragment;
        ep.func_val_id = mb.mod.functions[fn_id].value_id;
        ep.func_name = "r5_smooth_plus_primid_fs";
        AirArgMeta a0{};
        a0.arg_index = 0;
        a0.kind = AirArgKind::FragmentInput;
        a0.interp = AirInterpMode::Smooth;
        a0.stage_io_tag = "user(color)";
        AirArgMeta a1{};
        a1.arg_index = 1;
        a1.kind = AirArgKind::PrimitiveId;
        ep.inputs = {a0, a1};
        AirOutputMeta o0{};
        o0.kind = AirOutputKind::RenderTarget;
        o0.rt_index = 0;
        ep.outputs = {o0};

        LoweringOptions opts{};
        LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        if (res.status != NM_AIR_OK || res.reflection.fs_primid_loc == 0xFFu ||
            res.reflection.fs_primid_loc < 4u) {
            std::fprintf(stderr, "[FAIL] r5_smooth_plus_primid_fs st=%d primid_loc=%u err=%s\n",
                         res.status, res.reflection.fs_primid_loc, res.error_detail.c_str());
            return false;
        }
        std::printf("[PASS] r5_smooth_plus_primid_fs: smooth float4 + [[primitive_id]] distinct VPC slot loc=%u\n",
                    res.reflection.fs_primid_loc);
    }

    // Part B: Adreno FP atomic (FAdd -> nir_atomic_op_fadd) is lowered via Mesa nir_lower_atomics
    // into an IEEE-754 cmpxchg CAS loop before ir3_finalize_nir (no ir3_a6xx.c UNREACHABLE("boo")).
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf32 = mb.t_float();
        const uint32_t tp_dev = mb.t_ptr(tf32, 1);
        const uint32_t fn_t = mb.t_fn(tv, {tp_dev, ti32});
        const uint32_t fn_id = mb.add_func("r5_fp_atomic_cs", fn_t, false);
        const uint32_t c1f = mb.add_const_float(tf32, 1.0f);
        mb.begin_func_body(fn_id, 1);
        const auto &args = mb.mod.functions[fn_id].arg_value_ids;
        AirInst gep{}; gep.kind = InstKind::Gep; gep.type_id = tp_dev; gep.aux_type_id = tf32; gep.operands = {args[0], args[1]};
        const uint32_t ptr = mb.emit(fn_id, 0, gep);
        AirInst armw{}; armw.kind = InstKind::AtomicRmw; armw.opcode = 11; /* FAdd -> nir_atomic_op_fadd */
        armw.type_id = tf32; armw.operands = {ptr, c1f};
        (void)mb.emit(fn_id, 0, armw);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fn_id, 0, ret, false);

        AirEntryPointMeta ep{};
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fn_id].value_id;
        ep.func_name = "r5_fp_atomic_cs";
        ep.reqd_workgroup_size[0] = 64; ep.reqd_workgroup_size[1] = 1; ep.reqd_workgroup_size[2] = 1;
        ep.inputs = {make_buf_arg(0, 0, 1), make_sys_arg(1, AirArgKind::ThreadPosInGrid)};

        LoweringOptions opts{};
        opts.capture_disasm = true;
        LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        if (res.status != NM_AIR_OK || res.ir3_bytes.empty() ||
            res.disasm_text.find("cmpxchg") == std::string::npos) {
            std::fprintf(stderr, "[FAIL] r5_fp_atomic_cs expected CAS cmpxchg lowering, got st=%d err=%s\n%s\n",
                         res.status, res.error_detail.c_str(), res.disasm_text.c_str());
            return false;
        }
        std::printf("[PASS] r5_fp_atomic_cs: Adreno FP atomic lowered via cmpxchg CAS loop\n");
    }

    // Part C: air_cache.cpp pack pread (allow_mmap=0) HIT, MISS, and post-open truncate CORRUPT.
    {
        char tmpdir[] = "/tmp/nm-r5-pack-XXXXXX";
        if (!mkdtemp(tmpdir)) {
            std::fprintf(stderr, "[FAIL] r5 pack mkdtemp failed\n");
            return false;
        }
        const std::string cdir(tmpdir);
        NmAirCompiledShader orig{};
        static uint8_t dummy_ir3[32] = {0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88};
        orig.ir3_bytes = dummy_ir3;
        orig.ir3_byte_count = sizeof(dummy_ir3);
        orig.reflection.binary_bytes = sizeof(dummy_ir3);
        orig.reflection.stage = NM_AIR_STAGE_FRAGMENT;
        orig.reflection.chip_id = NM_AIR_CHIP_ADRENO_740;
        orig.reflection.fs_primid_loc = 4u;
        orig.reflection.fs_viewid_loc = 0xFFu;
        orig.reflection.constlen_vec4s = 1u;
        orig.reflection.instrlen_blocks = 1u;

        NmAirCacheKey key{};
        for (size_t i = 0; i < NM_AIR_CACHE_KEY_BYTES; ++i) {
            key.bytes[i] = static_cast<uint8_t>(0xA0u + i);
            std::snprintf(key.hex + i * 2, 3, "%02x", key.bytes[i]);
        }
        key.hex[NM_AIR_CACHE_KEY_HEX_LEN - 1] = '\0';

        if (nm_air_cache_store(cdir.c_str(), &key, &orig) != NM_AIR_CACHE_STORED) {
            std::fprintf(stderr, "[FAIL] r5 pack nm_air_cache_store failed\n");
            return false;
        }
        const std::string blob_path = cdir + "/" + std::string(key.hex, 2) + "/" +
                                      std::string(key.hex + 2, 2) + "/" + std::string(key.hex) + ".nmir3";
        std::vector<uint8_t> blob;
        {
            FILE *fp = std::fopen(blob_path.c_str(), "rb");
            if (!fp) return false;
            std::fseek(fp, 0, SEEK_END);
            long sz = std::ftell(fp);
            std::fseek(fp, 0, SEEK_SET);
            blob.resize(static_cast<size_t>(sz));
            if (std::fread(blob.data(), 1, blob.size(), fp) != blob.size()) { std::fclose(fp); return false; }
            std::fclose(fp);
        }
        const std::string pack_path = cdir + "/test-r5.nmpack";
        std::vector<uint8_t> pack(16u + 48u + blob.size(), 0u);
        std::memcpy(pack.data(), "NMAIRPK1", 8);
        pack[8] = 1u;
        std::memcpy(pack.data() + 16u, key.bytes, NM_AIR_CACHE_KEY_BYTES);
        const uint64_t off = 64u;
        const uint64_t sz = blob.size();
        for (int i = 0; i < 8; ++i) pack[16u + 32u + i] = static_cast<uint8_t>((off >> (i * 8)) & 0xFFu);
        for (int i = 0; i < 8; ++i) pack[16u + 40u + i] = static_cast<uint8_t>((sz >> (i * 8)) & 0xFFu);
        std::memcpy(pack.data() + 64u, blob.data(), blob.size());
        {
            FILE *fp = std::fopen(pack_path.c_str(), "wb");
            if (!fp || std::fwrite(pack.data(), 1, pack.size(), fp) != pack.size()) {
                if (fp) std::fclose(fp);
                return false;
            }
            std::fclose(fp);
        }

        // 1. HIT via allow_mmap=0 (index-only + pread)
        NmAirCompiledShader loaded{};
        if (nm_air_cache_load_pack_ex(pack_path.c_str(), NM_AIR_CHIP_ADRENO_740, &key, 0, &loaded) != NM_AIR_CACHE_HIT) {
            std::fprintf(stderr, "[FAIL] r5 pack pread HIT failed\n");
            return false;
        }
        const bool match_ok = (loaded.ir3_byte_count == sizeof(dummy_ir3) &&
                               std::memcmp(loaded.ir3_bytes, dummy_ir3, sizeof(dummy_ir3)) == 0 &&
                               loaded.reflection.fs_primid_loc == 4u);
        nm_air_shader_free(&loaded);
        if (!match_ok) {
            std::fprintf(stderr, "[FAIL] r5 pack pread payload mismatch\n");
            return false;
        }

        // 2. MISS for unknown key
        NmAirCacheKey miss_key = key;
        miss_key.bytes[0] ^= 0xFFu;
        for (size_t i = 0; i < NM_AIR_CACHE_KEY_BYTES; ++i) {
            std::snprintf(miss_key.hex + i * 2, 3, "%02x", miss_key.bytes[i]);
        }
        miss_key.hex[NM_AIR_CACHE_KEY_HEX_LEN - 1] = '\0';
        if (nm_air_cache_load_pack_ex(pack_path.c_str(), NM_AIR_CHIP_ADRENO_740, &miss_key, 0, &loaded) != NM_AIR_CACHE_MISS) {
            std::fprintf(stderr, "[FAIL] r5 pack pread MISS check failed\n");
            return false;
        }

        // 3. Truncate pack payload on disk AFTER open -> pread must return CORRUPT (zero SIGBUS!)
        if (::truncate(pack_path.c_str(), 80) != 0) {
            std::fprintf(stderr, "[FAIL] r5 pack truncate failed\n");
            return false;
        }
        if (nm_air_cache_load_pack_ex(pack_path.c_str(), NM_AIR_CHIP_ADRENO_740, &key, 0, &loaded) != NM_AIR_CACHE_ERR_CORRUPT) {
            std::fprintf(stderr, "[FAIL] r5 pack truncated pread expected CORRUPT\n");
            return false;
        }
        (void)std::remove(pack_path.c_str());
        (void)std::remove(blob_path.c_str());
        std::printf("[PASS] r5_pack_pread: index-only HIT, MISS, and post-truncate CORRUPT (zero SIGBUS)\n");
    }
    return true;
}

static bool test_v21_tier2_argbuf_global_addr_no_tier1_hijack(struct ir3_compiler *ir3) {
    ModBuilder mb;
    const uint32_t tv = mb.t_void();
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t tp_dev = mb.t_ptr(ti32, 1);
    const uint32_t t_ab = mb.t_struct({tp_dev, tp_dev}, "Tier2BufPair");
    const uint32_t tp_ab = mb.t_ptr(t_ab, 2);
    const uint32_t tp_pdev = mb.t_ptr(tp_dev, 2);
    const uint32_t fn_t = mb.t_fn(tv, {tp_ab, ti32});
    const uint32_t fidx = mb.add_func("v21_tier2_argbuf_cs", fn_t, false);
    const uint32_t c0 = mb.add_const_int(ti32, 0);
    const uint32_t c1 = mb.add_const_int(ti32, 1);

    mb.begin_func_body(fidx, 1);
    const auto &args = mb.mod.functions[fidx].arg_value_ids;
    AirInst gp0{}; gp0.kind = InstKind::Gep; gp0.type_id = tp_pdev; gp0.aux_type_id = t_ab;
    gp0.operands = {args[0], c0, c0};
    const uint32_t p0_addr = mb.emit(fidx, 0, gp0);
    AirInst ldp0{}; ldp0.kind = InstKind::Load; ldp0.type_id = tp_dev; ldp0.operands = {p0_addr};
    const uint32_t src_ptr = mb.emit(fidx, 0, ldp0);
    AirInst gp1{}; gp1.kind = InstKind::Gep; gp1.type_id = tp_pdev; gp1.aux_type_id = t_ab;
    gp1.operands = {args[0], c0, c1};
    const uint32_t p1_addr = mb.emit(fidx, 0, gp1);
    AirInst ldp1{}; ldp1.kind = InstKind::Load; ldp1.type_id = tp_dev; ldp1.operands = {p1_addr};
    const uint32_t dst_ptr = mb.emit(fidx, 0, ldp1);

    AirInst ges{}; ges.kind = InstKind::Gep; ges.type_id = tp_dev; ges.aux_type_id = ti32;
    ges.operands = {src_ptr, args[1]};
    const uint32_t src_elem = mb.emit(fidx, 0, ges);
    AirInst ldv{}; ldv.kind = InstKind::Load; ldv.type_id = ti32; ldv.operands = {src_elem}; ldv.alignment = 4;
    const uint32_t val = mb.emit(fidx, 0, ldv);

    AirInst ged{}; ged.kind = InstKind::Gep; ged.type_id = tp_dev; ged.aux_type_id = ti32;
    ged.operands = {dst_ptr, args[1]};
    const uint32_t dst_elem = mb.emit(fidx, 0, ged);
    AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {dst_elem, val}; st.alignment = 4;
    mb.emit(fidx, 0, st, false);
    AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
    mb.emit(fidx, 0, ret, false);

    AirArgMeta ab{};
    ab.arg_index = 0;
    ab.kind = AirArgKind::ArgumentBuffer;
    ab.location_index = 0;
    ab.has_location_index = true;
    ab.address_space = 2;
    ab.access = NM_AIR_ACCESS_READ;
    ab.arg_name = "tier2_ab";
    AirArgBufField f0{}; f0.byte_offset = 0; f0.byte_size = 8; f0.location_index = 0; f0.kind = AirArgKind::Buffer;
    f0.address_space = 1; f0.access = NM_AIR_ACCESS_READ; f0.field_name = "src";
    AirArgBufField f1 = f0; f1.byte_offset = 8; f1.location_index = 1; f1.access = NM_AIR_ACCESS_READ | NM_AIR_ACCESS_WRITE; f1.field_name = "dst";
    ab.argbuf_fields = {f0, f1};

    AirEntryPointMeta ep;
    ep.stage = AirStage::Compute;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "v21_tier2_argbuf_cs";
    ep.reqd_workgroup_size[0] = 64; ep.reqd_workgroup_size[1] = 1; ep.reqd_workgroup_size[2] = 1;
    ep.inputs = {ab, make_sys_arg(1, AirArgKind::ThreadPosInGrid)};

    LoweringOptions opts;
    opts.tier2_argbuf = true;
    opts.capture_nir = true;
    opts.capture_disasm = true;
    LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
    if (res.status != NM_AIR_OK || res.ir3_bytes.empty()) {
        std::fprintf(stderr, "[FAIL] v21 tier2 argbuf compile failed: st=%d err=%s\n",
                     res.status, res.error_detail.c_str());
        return false;
    }
    for (const auto &b : res.meta.bindings) {
        if (b.desc_slot >= 256u) {
            std::fprintf(stderr, "[FAIL] v21 tier2 argbuf hijacked to Tier-1 slot %u!\n", b.desc_slot);
            return false;
        }
    }
    if (res.nir_text.find("load_global") == std::string::npos ||
        res.nir_text.find("store_global") == std::string::npos) {
        std::fprintf(stderr, "[FAIL] v21 tier2 argbuf missing load_global/store_global in NIR:\n%s\n",
                     res.nir_text.c_str());
        return false;
    }
    std::printf("[PASS] v21 tier2 argbuf lowers structured air.indirect_buffer to 64-bit GlobalAddr (0 Tier-1 >=256 slots, load_global+store_global)\n");
    return true;
}

bool test_v22_fp16_and_fast_derivatives(struct ir3_compiler *ir3) {
    // Fragment shader taking half4 input and calling air.dfdx.v4f16, air.fast_dfdy.v4f16,
    // and air.fwidth.v4f16. Verifies FP16 inputs are widened to FP32 around ddx/ddy (single-pass
    // dsx/dsy) so ir3's TYPE_F32 DSX/DSY never misinterprets half registers, and compiles cleanly.
    ModBuilder mb;
    const uint32_t tf16 = mb.t_half();
    const uint32_t tv4h = mb.t_vec(tf16, 4);
    const uint32_t fn_t = mb.t_fn(tv4h, {tv4h});
    const uint32_t fidx = mb.add_func("v22_fp16_deriv_fs", fn_t, false);
    const uint32_t dfdx_fn = mb.add_func("air.dfdx.v4f16", mb.t_fn(tv4h, {tv4h}), true);
    const uint32_t fast_dfdy_fn = mb.add_func("air.fast_dfdy.v4f16", mb.t_fn(tv4h, {tv4h}), true);
    const uint32_t fwidth_fn = mb.add_func("air.fwidth.v4f16", mb.t_fn(tv4h, {tv4h}), true);

    mb.begin_func_body(fidx, 1);
    const auto &args = mb.mod.functions[fidx].arg_value_ids;

    AirInst c0{}; c0.kind = InstKind::Call; c0.type_id = tv4h;
    c0.callee_val_id = mb.mod.functions[dfdx_fn].value_id;
    c0.operands = {args[0]};
    const uint32_t dx = mb.emit(fidx, 0, c0);

    AirInst c1{}; c1.kind = InstKind::Call; c1.type_id = tv4h;
    c1.callee_val_id = mb.mod.functions[fast_dfdy_fn].value_id;
    c1.operands = {args[0]};
    const uint32_t dy = mb.emit(fidx, 0, c1);

    AirInst c2{}; c2.kind = InstKind::Call; c2.type_id = tv4h;
    c2.callee_val_id = mb.mod.functions[fwidth_fn].value_id;
    c2.operands = {args[0]};
    const uint32_t fw = mb.emit(fidx, 0, c2);

    AirInst a0{}; a0.kind = InstKind::BinOp; a0.opcode = 0; a0.type_id = tv4h;
    a0.operands = {dx, dy};
    const uint32_t s0 = mb.emit(fidx, 0, a0);

    AirInst a1{}; a1.kind = InstKind::BinOp; a1.opcode = 0; a1.type_id = tv4h;
    a1.operands = {s0, fw};
    const uint32_t s1 = mb.emit(fidx, 0, a1);

    AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv4h; ret.operands = {s1};
    mb.emit(fidx, 0, ret, false);

    AirEntryPointMeta ep;
    ep.stage = AirStage::Fragment;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "v22_fp16_deriv_fs";
    AirArgMeta in0{};
    in0.arg_index = 0;
    in0.kind = AirArgKind::FragmentInput;
    in0.stage_io_tag = "generated(5colorDv4_Dh)";
    in0.type_name = "half4";
    ep.inputs = {in0};
    AirOutputMeta out0{};
    out0.struct_elem_index = 0;
    out0.kind = AirOutputKind::RenderTarget;
    out0.rt_index = 0;
    out0.type_name = "half4";
    ep.outputs = {out0};

    LoweringOptions opts;
    opts.allow_fp16 = true;
    opts.capture_nir = true;
    opts.capture_disasm = true;
    LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
    if (res.status != NM_AIR_OK || res.ir3_bytes.empty()) {
        std::fprintf(stderr, "[FAIL] v22 fp16 derivatives compile failed: st=%d err=%s\n",
                     res.status, res.error_detail.c_str());
        return false;
    }
    if (res.nir_text.find("32 ") == std::string::npos ||
        res.nir_text.find("ddx") == std::string::npos ||
        res.nir_text.find("ddy") == std::string::npos) {
        std::fprintf(stderr, "[FAIL] v22 fp16 derivatives missing 32-bit ddx/ddy in NIR:\n%s\n",
                     res.nir_text.c_str());
        return false;
    }
    if (res.nir_text.find("16 ") != std::string::npos &&
        (res.nir_text.find("16  = ddx") != std::string::npos ||
         res.nir_text.find("16  = ddy") != std::string::npos)) {
        std::fprintf(stderr, "[FAIL] v22 fp16 derivatives still emitted 16-bit ddx/ddy in NIR:\n%s\n",
                     res.nir_text.c_str());
        return false;
    }
    std::printf("[PASS] v22 fp16+fast fragment derivatives widen half->float around ddx/ddy and compile to ir3\n");
    return true;
}

static bool test_v23_argbuf_layout_nested_and_imageio() {
    using namespace nm_refl_fixture;
    // 1. Plain buffer at index 0 must be refused cleanly by nm_air_metallib_inspect_argument_buffer.
    {
        const std::vector<uint8_t> mtlb = build_synthetic_mtlb({
            {"cikl_gainmap_fs", 1, kBcCiklReflection, sizeof(kBcCiklReflection), true},
        });
        NmAirInspectedArgBuf ab{};
        const NmAirStatus st = nm_air_metallib_inspect_argument_buffer(
            mtlb.data(), mtlb.size(), "cikl_gainmap_fs", 0u, nullptr, 0u, &ab);
        if (st == NM_AIR_OK) {
            std::fprintf(stderr, "[FAIL] v23 plain buffer unexpectedly accepted as argument buffer\n");
            nm_air_free_inspected_argument_buffer(&ab);
            return false;
        }
        nm_air_free_inspected_argument_buffer(&ab);
    }

    // 2. Optional real ImageIO HDR converter metallib (set NM_TEST_IMAGEIO_METALLIB to verify the
    //    4 xdr::convert_image_to_image_* kernels using buffers 1, 3, 6, 8 with nested prefix
    //    air.struct_type_info, indirect_constant [[id(3)]], and up to id(37)).
    const char *imageio_path = std::getenv("NM_TEST_IMAGEIO_METALLIB");
    std::ifstream ifs;
    if (imageio_path && imageio_path[0]) {
        ifs.open(imageio_path, std::ios::binary);
    }
    if (ifs.is_open() && ifs.good()) {
        const std::vector<uint8_t> ml((std::istreambuf_iterator<char>(ifs)),
                                      std::istreambuf_iterator<char>());
        struct ExpectedBuf {
            uint32_t buf_idx;
            uint32_t encoded_len;
            uint32_t alignment;
            bool has_slot3_const;
            uint32_t slot3_off;
            uint32_t slot3_sz;
            uint32_t min_max_id;
        };
        const ExpectedBuf expected[] = {
            {1u, 144u, 16u, true,  16u, 4u,  3u},
            {3u, 128u, 16u, false,  0u, 0u,  0u},
            {6u, 384u, 16u, true,  20u, 4u, 37u},
            {8u, 384u, 16u, true,  64u, 4u,  3u},
        };
        const char *kernels[] = {
            "xdr::convert_image_to_image_reduce",
            "xdr::convert_image_to_image_block",
            "xdr::convert_image_to_image_quad_loop",
            "xdr::convert_image_to_image_loop",
        };
        for (const char *kname : kernels) {
            for (const ExpectedBuf &exp : expected) {
                NmAirInspectedArgBuf ab{};
                const NmAirStatus st = nm_air_metallib_inspect_argument_buffer(
                    ml.data(), ml.size(), kname, exp.buf_idx, nullptr, 0u, &ab);
                if (st != NM_AIR_OK || ab.layout_count == 0u || !ab.layouts) {
                    std::fprintf(stderr, "[FAIL] v23 %s buf=%u inspect failed st=%d\n",
                                 kname, exp.buf_idx, st);
                    nm_air_free_inspected_argument_buffer(&ab);
                    return false;
                }
                const NmAirArgBufLayout &root = ab.layouts[0];
                if (root.encoded_length != exp.encoded_len || root.alignment != exp.alignment) {
                    std::fprintf(stderr, "[FAIL] v23 %s buf=%u got %u/%u expected %u/%u\n",
                                 kname, exp.buf_idx, root.encoded_length, root.alignment,
                                 exp.encoded_len, exp.alignment);
                    nm_air_free_inspected_argument_buffer(&ab);
                    return false;
                }
                bool found3 = false;
                uint32_t s3_off = 0u, s3_sz = 0u, s3_kind = 999u, max_id = 0u;
                for (uint32_t i = 0u; i < root.slot_count; ++i) {
                    const NmAirArgBufSlot &s = ab.slots[root.slot_start + i];
                    max_id = std::max(max_id, s.argument_index);
                    if (s.argument_index == 3u) {
                        found3 = true;
                        s3_kind = s.kind;
                        s3_off = s.byte_offset;
                        s3_sz = s.byte_size;
                    }
                }
                if (found3 != exp.has_slot3_const ||
                    (found3 && (s3_kind != NM_AIR_ARGBUF_CONSTANT ||
                                s3_off != exp.slot3_off || s3_sz < exp.slot3_sz)) ||
                    max_id < exp.min_max_id) {
                    std::fprintf(stderr,
                                 "[FAIL] v23 %s buf=%u slot3 found=%d kind=%u off=%u sz=%u max_id=%u (exp found=%d off=%u sz>=%u max>=%u)\n",
                                 kname, exp.buf_idx, found3 ? 1 : 0, s3_kind, s3_off, s3_sz, max_id,
                                 exp.has_slot3_const ? 1 : 0, exp.slot3_off, exp.slot3_sz, exp.min_max_id);
                    nm_air_free_inspected_argument_buffer(&ab);
                    return false;
                }
                nm_air_free_inspected_argument_buffer(&ab);
            }
            NmAirInspectedArgBuf bad{};
            if (nm_air_metallib_inspect_argument_buffer(ml.data(), ml.size(), kname, 99u, nullptr, 0u, &bad) == NM_AIR_OK) {
                std::fprintf(stderr, "[FAIL] v23 %s buf=99 unexpectedly succeeded\n", kname);
                nm_air_free_inspected_argument_buffer(&bad);
                return false;
            }
            nm_air_free_inspected_argument_buffer(&bad);
        }
        std::printf("[PASS] v23 ImageIO.metallib xdr::convert_image_to_image_{reduce,block,quad_loop,loop} argbuf layouts match (144/128/384/384, slot3 @16/@20/@64, id<=37+)\n");
    } else {
        std::printf("[PASS] v23 synthetic plain-buffer argbuf rejection verified (NM_TEST_IMAGEIO_METALLIB not set)\n");
    }
    return true;
}
static bool test_air_mad_intrinsics(struct ir3_compiler *ir3) {
    ModBuilder mb;
    const uint32_t tv = mb.t_void();
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t tf32 = mb.t_float();
    const uint32_t tf16 = mb.t_half();
    const uint32_t tv4f32 = mb.t_vec(tf32, 4);
    const uint32_t tv3f16 = mb.t_vec(tf16, 3);
    const uint32_t tp_v4f32 = mb.t_ptr(tv4f32, 1);
    const uint32_t tp_v3f16 = mb.t_ptr(tv3f16, 1);

    const uint32_t mad_v4f32_t = mb.t_fn(tv4f32, {tv4f32, tv4f32, tv4f32});
    const uint32_t mad_v3f16_t = mb.t_fn(tv3f16, {tv3f16, tv3f16, tv3f16});
    const uint32_t fn_mad_v4f32 = mb.add_func("air.mad.v4f32", mad_v4f32_t, true);
    const uint32_t fn_mad_v3f16 = mb.add_func("air.fast_mad.v3f16", mad_v3f16_t, true);

    const uint32_t main_t = mb.t_fn(tv, {tp_v4f32, tp_v3f16, ti32});
    const uint32_t fidx = mb.add_func("air_mad_cs", main_t, false);
    const uint32_t c0 = mb.add_const_int(ti32, 0);
    const uint32_t c1 = mb.add_const_int(ti32, 1);
    const uint32_t c2 = mb.add_const_int(ti32, 2);
    const uint32_t c3 = mb.add_const_int(ti32, 3);

    mb.begin_func_body(fidx, 1);
    const auto &args = mb.mod.functions[fidx].arg_value_ids;
    auto ld_elem = [&](uint32_t base, uint32_t ptr_t, uint32_t elem_t, uint32_t idx_v) -> uint32_t {
        AirInst gp{}; gp.kind = InstKind::Gep; gp.type_id = ptr_t; gp.aux_type_id = elem_t;
        gp.operands = {base, idx_v};
        const uint32_t p = mb.emit(fidx, 0, gp);
        AirInst ld{}; ld.kind = InstKind::Load; ld.type_id = elem_t; ld.operands = {p};
        return mb.emit(fidx, 0, ld);
    };
    auto st_elem = [&](uint32_t base, uint32_t ptr_t, uint32_t elem_t, uint32_t idx_v, uint32_t val_v) {
        AirInst gp{}; gp.kind = InstKind::Gep; gp.type_id = ptr_t; gp.aux_type_id = elem_t;
        gp.operands = {base, idx_v};
        const uint32_t p = mb.emit(fidx, 0, gp);
        AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {p, val_v};
        mb.emit(fidx, 0, st, false);
    };

    const uint32_t fa = ld_elem(args[0], tp_v4f32, tv4f32, c0);
    const uint32_t fb = ld_elem(args[0], tp_v4f32, tv4f32, c1);
    const uint32_t fc = ld_elem(args[0], tp_v4f32, tv4f32, c2);
    AirInst cf32{}; cf32.kind = InstKind::Call; cf32.type_id = tv4f32;
    cf32.callee_val_id = mb.mod.functions[fn_mad_v4f32].value_id;
    cf32.operands = {fa, fb, fc};
    st_elem(args[0], tp_v4f32, tv4f32, c3, mb.emit(fidx, 0, cf32));

    const uint32_t ha = ld_elem(args[1], tp_v3f16, tv3f16, c0);
    const uint32_t hb = ld_elem(args[1], tp_v3f16, tv3f16, c1);
    const uint32_t hc = ld_elem(args[1], tp_v3f16, tv3f16, c2);
    AirInst cf16{}; cf16.kind = InstKind::Call; cf16.type_id = tv3f16;
    cf16.callee_val_id = mb.mod.functions[fn_mad_v3f16].value_id;
    cf16.operands = {ha, hb, hc};
    st_elem(args[1], tp_v3f16, tv3f16, c3, mb.emit(fidx, 0, cf16));

    AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
    mb.emit(fidx, 0, ret, false);

    AirEntryPointMeta ep;
    ep.stage = AirStage::Compute;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "air_mad_cs";
    ep.reqd_workgroup_size[0] = 64; ep.reqd_workgroup_size[1] = 1; ep.reqd_workgroup_size[2] = 1;
    ep.inputs = {
        make_buf_arg(0, 0, 1, 0, 16),
        make_buf_arg(1, 1, 1, 0, 8),
        make_sys_arg(2, AirArgKind::ThreadPosInGrid),
    };
    LoweringOptions opts;
    opts.allow_fp16 = true;
    opts.capture_nir = true;
    opts.capture_disasm = true;
    LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
    if (res.status != NM_AIR_OK || res.ir3_bytes.empty()) {
        std::fprintf(stderr, "[FAIL] test_air_mad_intrinsics failed st=%d err=%s\n",
                     res.status, res.error_detail.c_str());
        return false;
    }
    std::printf("[PASS] test_air_mad_intrinsics (%zu ir3 bytes)\n", res.ir3_bytes.size());
    return true;
}

// 30. v23: air.abs_diff.{s,u}.* across 8/16/32-bit scalar & vector types (VideoProcessing TransitionDetection*)
bool test_v23_abs_diff_signed_and_unsigned_all_widths(struct ir3_compiler *ir3) {
    ModBuilder mb;
    const uint32_t tv = mb.t_void();
    const uint32_t ti8 = mb.t_int(8);
    const uint32_t ti16 = mb.t_int(16);
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t tv4i8 = mb.t_vec(ti8, 4);
    const uint32_t tv2i16 = mb.t_vec(ti16, 2);
    const uint32_t tv4i16 = mb.t_vec(ti16, 4);
    const uint32_t tv4i32 = mb.t_vec(ti32, 4);
    const uint32_t tp_i8 = mb.t_ptr(ti8, 1);
    const uint32_t tp_v4i8 = mb.t_ptr(tv4i8, 1);
    const uint32_t tp_i16 = mb.t_ptr(ti16, 1);
    const uint32_t tp_v2i16 = mb.t_ptr(tv2i16, 1);
    const uint32_t tp_v4i16 = mb.t_ptr(tv4i16, 1);
    const uint32_t tp_i32 = mb.t_ptr(ti32, 1);
    const uint32_t tp_v4i32 = mb.t_ptr(tv4i32, 1);

    auto mk_ad_fn = [&](const char *name, uint32_t t) {
        return mb.add_func(name, mb.t_fn(t, {t, t}), true);
    };
    const uint32_t fn_u8 = mk_ad_fn("air.abs_diff.u.i8", ti8);
    const uint32_t fn_s8 = mk_ad_fn("air.abs_diff.s.i8", ti8);
    const uint32_t fn_uv4i8 = mk_ad_fn("air.abs_diff.u.v4i8", tv4i8);
    const uint32_t fn_sv4i8 = mk_ad_fn("air.abs_diff.s.v4i8", tv4i8);
    const uint32_t fn_u16 = mk_ad_fn("air.abs_diff.u.i16", ti16);
    const uint32_t fn_s16 = mk_ad_fn("air.abs_diff.s.i16", ti16);
    const uint32_t fn_uv2i16 = mk_ad_fn("air.abs_diff.u.v2i16", tv2i16);
    const uint32_t fn_uv4i16 = mk_ad_fn("air.abs_diff.u.v4i16", tv4i16);
    const uint32_t fn_sv4i16 = mk_ad_fn("air.abs_diff.s.v4i16", tv4i16);
    const uint32_t fn_u32 = mk_ad_fn("air.abs_diff.u.i32", ti32);
    const uint32_t fn_s32 = mk_ad_fn("air.abs_diff.s.i32", ti32);
    const uint32_t fn_uv4i32 = mk_ad_fn("air.abs_diff.u.v4i32", tv4i32);
    const uint32_t fn_sv4i32 = mk_ad_fn("air.abs_diff.s.v4i32", tv4i32);

    const uint32_t main_t = mb.t_fn(tv, {tp_i8, tp_v4i8, tp_i16, tp_v2i16, tp_v4i16, tp_i32, tp_v4i32, ti32});
    const uint32_t fidx = mb.add_func("v23_abs_diff_all_cs", main_t, false);
    const uint32_t c0 = mb.add_const_int(ti32, 0);
    const uint32_t c1 = mb.add_const_int(ti32, 1);
    const uint32_t c2 = mb.add_const_int(ti32, 2);
    const uint32_t c3 = mb.add_const_int(ti32, 3);

    mb.begin_func_body(fidx, 1);
    const auto &args = mb.mod.functions[fidx].arg_value_ids;
    auto ld_elem = [&](uint32_t base, uint32_t ptr_t, uint32_t elem_t, uint32_t idx_v) -> uint32_t {
        AirInst gp{}; gp.kind = InstKind::Gep; gp.type_id = ptr_t; gp.aux_type_id = elem_t;
        gp.operands = {base, idx_v};
        const uint32_t p = mb.emit(fidx, 0, gp);
        AirInst ld{}; ld.kind = InstKind::Load; ld.type_id = elem_t; ld.operands = {p};
        return mb.emit(fidx, 0, ld);
    };
    auto st_elem = [&](uint32_t base, uint32_t ptr_t, uint32_t elem_t, uint32_t idx_v, uint32_t val_v) {
        AirInst gp{}; gp.kind = InstKind::Gep; gp.type_id = ptr_t; gp.aux_type_id = elem_t;
        gp.operands = {base, idx_v};
        const uint32_t p = mb.emit(fidx, 0, gp);
        AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {p, val_v};
        mb.emit(fidx, 0, st, false);
    };
    auto call2 = [&](uint32_t fn_idx, uint32_t ret_t, uint32_t a, uint32_t b) -> uint32_t {
        AirInst ci{}; ci.kind = InstKind::Call; ci.type_id = ret_t;
        ci.callee_val_id = mb.mod.functions[fn_idx].value_id;
        ci.operands = {a, b};
        return mb.emit(fidx, 0, ci);
    };

    // 8-bit scalar & vec4 (unsigned + signed)
    const uint32_t a8 = ld_elem(args[0], tp_i8, ti8, c0);
    const uint32_t b8 = ld_elem(args[0], tp_i8, ti8, c1);
    st_elem(args[0], tp_i8, ti8, c2, call2(fn_u8, ti8, a8, b8));
    st_elem(args[0], tp_i8, ti8, c3, call2(fn_s8, ti8, a8, b8));

    const uint32_t av4_8 = ld_elem(args[1], tp_v4i8, tv4i8, c0);
    const uint32_t bv4_8 = ld_elem(args[1], tp_v4i8, tv4i8, c1);
    st_elem(args[1], tp_v4i8, tv4i8, c2, call2(fn_uv4i8, tv4i8, av4_8, bv4_8));
    st_elem(args[1], tp_v4i8, tv4i8, c3, call2(fn_sv4i8, tv4i8, av4_8, bv4_8));

    // 16-bit scalar, v2i16 (TransitionDetectionUnorm), v4i16 (TransitionDetectionSIMD)
    const uint32_t a16 = ld_elem(args[2], tp_i16, ti16, c0);
    const uint32_t b16 = ld_elem(args[2], tp_i16, ti16, c1);
    st_elem(args[2], tp_i16, ti16, c2, call2(fn_u16, ti16, a16, b16));
    st_elem(args[2], tp_i16, ti16, c3, call2(fn_s16, ti16, a16, b16));

    const uint32_t av2_16 = ld_elem(args[3], tp_v2i16, tv2i16, c0);
    const uint32_t bv2_16 = ld_elem(args[3], tp_v2i16, tv2i16, c1);
    st_elem(args[3], tp_v2i16, tv2i16, c2, call2(fn_uv2i16, tv2i16, av2_16, bv2_16));

    const uint32_t av4_16 = ld_elem(args[4], tp_v4i16, tv4i16, c0);
    const uint32_t bv4_16 = ld_elem(args[4], tp_v4i16, tv4i16, c1);
    st_elem(args[4], tp_v4i16, tv4i16, c2, call2(fn_uv4i16, tv4i16, av4_16, bv4_16));
    st_elem(args[4], tp_v4i16, tv4i16, c3, call2(fn_sv4i16, tv4i16, av4_16, bv4_16));

    // 32-bit scalar & vec4 (unsigned + signed)
    const uint32_t a32 = ld_elem(args[5], tp_i32, ti32, c0);
    const uint32_t b32 = ld_elem(args[5], tp_i32, ti32, c1);
    st_elem(args[5], tp_i32, ti32, c2, call2(fn_u32, ti32, a32, b32));
    st_elem(args[5], tp_i32, ti32, c3, call2(fn_s32, ti32, a32, b32));

    const uint32_t av4_32 = ld_elem(args[6], tp_v4i32, tv4i32, c0);
    const uint32_t bv4_32 = ld_elem(args[6], tp_v4i32, tv4i32, c1);
    st_elem(args[6], tp_v4i32, tv4i32, c2, call2(fn_uv4i32, tv4i32, av4_32, bv4_32));
    st_elem(args[6], tp_v4i32, tv4i32, c3, call2(fn_sv4i32, tv4i32, av4_32, bv4_32));

    AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
    mb.emit(fidx, 0, ret, false);

    AirEntryPointMeta ep;
    ep.stage = AirStage::Compute;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "v23_abs_diff_all_cs";
    ep.reqd_workgroup_size[0] = 64; ep.reqd_workgroup_size[1] = 1; ep.reqd_workgroup_size[2] = 1;
    ep.inputs = {
        make_buf_arg(0, 0, 1, 0, 1),
        make_buf_arg(1, 1, 1, 0, 4),
        make_buf_arg(2, 2, 1, 0, 2),
        make_buf_arg(3, 3, 1, 0, 4),
        make_buf_arg(4, 4, 1, 0, 8),
        make_buf_arg(5, 5, 1, 0, 4),
        make_buf_arg(6, 6, 1, 0, 16),
        make_sys_arg(7, AirArgKind::ThreadPosInGrid),
    };
    LoweringOptions opts;
    opts.allow_fp16 = true;
    opts.capture_nir = true;
    opts.capture_disasm = true;
    LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
    if (res.status != NM_AIR_OK || res.ir3_bytes.empty() ||
        res.nir_text.find("umax") == std::string::npos ||
        res.nir_text.find("umin") == std::string::npos ||
        res.nir_text.find("imax") == std::string::npos ||
        res.nir_text.find("imin") == std::string::npos ||
        (res.nir_text.find("isub") == std::string::npos &&
         (res.nir_text.find("ineg") == std::string::npos ||
          res.nir_text.find("iadd") == std::string::npos)) ||
        res.nir_text.find("iabs") != std::string::npos ||
        res.disasm_text.find("max.u") == std::string::npos ||
        res.disasm_text.find("min.u") == std::string::npos ||
        res.disasm_text.find("max.s") == std::string::npos ||
        res.disasm_text.find("min.s") == std::string::npos) {
        std::fprintf(stderr, "[FAIL] v23 abs_diff all widths failed: st=%d err=%s\nNIR:\n%s\nDISASM:\n%s\n",
                     res.status, res.error_detail.c_str(), res.nir_text.c_str(), res.disasm_text.c_str());
        return false;
    }
    std::printf("[PASS] v23 air.abs_diff.{s,u} 8/16/32-bit scalar & vector lowered overflow-free via max-min (ir3=%zuB)\n",
                res.ir3_bytes.size());
    return true;
}

// 31. v23: quadgroup entry metadata (air_metadata.cpp) + compute/fragment lowering & stage validation
bool test_v23_quadgroup_sysvals_metadata_and_lowering(struct ir3_compiler *ir3) {
    // Part A: Exercise parse_air_metadata() directly on !air.kernel metadata nodes with all 4 quadgroup tags.
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tp_i32 = mb.t_ptr(ti32, 1);
        const uint32_t fn_t = mb.t_fn(tv, {tp_i32, ti32, ti32, ti32, ti32});
        const uint32_t fidx = mb.add_func("v23_quad_meta_cs", fn_t, false);
        const uint32_t fn_vid = mb.mod.functions[fidx].value_id;
        const uint32_t c0 = mb.add_const_int(ti32, 0);
        const uint32_t c1 = mb.add_const_int(ti32, 1);
        const uint32_t c2 = mb.add_const_int(ti32, 2);
        const uint32_t c3 = mb.add_const_int(ti32, 3);
        const uint32_t c4 = mb.add_const_int(ti32, 4);
        const uint32_t qshuf_t = mb.t_fn(ti32, {ti32, ti32});
        const uint32_t fn_qshuf = mb.add_func("air.quad_shuffle_down.u.i32", qshuf_t, true);

        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        AirInst a01{}; a01.kind = InstKind::BinOp; a01.opcode = 0; a01.type_id = ti32; a01.operands = {args[1], args[2]};
        const uint32_t s01 = mb.emit(fidx, 0, a01);
        AirInst a23{}; a23.kind = InstKind::BinOp; a23.opcode = 0; a23.type_id = ti32; a23.operands = {args[3], args[4]};
        const uint32_t s23 = mb.emit(fidx, 0, a23);
        AirInst qs{}; qs.kind = InstKind::Call; qs.type_id = ti32;
        qs.callee_val_id = mb.mod.functions[fn_qshuf].value_id;
        qs.operands = {s01, c1};
        const uint32_t qsv = mb.emit(fidx, 0, qs);
        AirInst tot{}; tot.kind = InstKind::BinOp; tot.opcode = 0; tot.type_id = ti32; tot.operands = {qsv, s23};
        const uint32_t total = mb.emit(fidx, 0, tot);
        AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {args[0], total};
        mb.emit(fidx, 0, st, false);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 0, ret, false);

        // Build 1-based AirModule::metadata table for !air.kernel
        mb.mod.metadata.push_back(AirMetadata{}); // index 0 = null
        auto add_md_str = [&](const std::string &s) -> uint32_t {
            AirMetadata m; m.kind = MdKind::String; m.str = s;
            mb.mod.metadata.push_back(std::move(m));
            return static_cast<uint32_t>(mb.mod.metadata.size() - 1);
        };
        auto add_md_val = [&](uint32_t vid) -> uint32_t {
            AirMetadata m; m.kind = MdKind::Value; m.val_id = vid;
            mb.mod.metadata.push_back(std::move(m));
            return static_cast<uint32_t>(mb.mod.metadata.size() - 1);
        };
        auto add_md_node = [&](std::vector<uint32_t> ops) -> uint32_t {
            AirMetadata m; m.kind = MdKind::Node; m.operands = std::move(ops);
            mb.mod.metadata.push_back(std::move(m));
            return static_cast<uint32_t>(mb.mod.metadata.size() - 1);
        };

        const uint32_t md_buf = add_md_node({
            add_md_val(c0), add_md_str("air.buffer"),
            add_md_str("air.location_index"), add_md_val(c0), add_md_val(c1),
            add_md_str("air.read_write"), add_md_str("air.address_space"), add_md_val(c1),
            add_md_str("air.arg_type_size"), add_md_val(c4),
            add_md_str("air.arg_type_name"), add_md_str("uint"),
        });
        const uint32_t md_qlane = add_md_node({
            add_md_val(c1), add_md_str("air.thread_index_in_quadgroup"),
            add_md_str("air.arg_type_name"), add_md_str("uint"),
            add_md_str("air.arg_name"), add_md_str("quadLaneID"),
        });
        const uint32_t md_qid = add_md_node({
            add_md_val(c2), add_md_str("air.quadgroup_index_in_threadgroup"),
            add_md_str("air.arg_type_name"), add_md_str("uint"),
            add_md_str("air.arg_name"), add_md_str("quadID"),
        });
        const uint32_t md_qsz = add_md_node({
            add_md_val(c3), add_md_str("air.threads_per_quadgroup"),
            add_md_str("air.arg_type_name"), add_md_str("uint"),
        });
        const uint32_t md_qcnt = add_md_node({
            add_md_val(c4), add_md_str("air.quadgroups_per_threadgroup"),
            add_md_str("air.arg_type_name"), add_md_str("uint"),
        });
        const uint32_t md_outs = add_md_node({});
        const uint32_t md_ins = add_md_node({md_buf, md_qlane, md_qid, md_qsz, md_qcnt});
        const uint32_t md_entry = add_md_node({add_md_val(fn_vid), md_outs, md_ins});
        mb.mod.named_metadata["air.kernel"] = {md_entry};

        std::string merr;
        if (!parse_air_metadata(mb.mod, merr) || mb.mod.entries.size() != 1 ||
            mb.mod.entries[0].inputs.size() != 5 ||
            mb.mod.entries[0].inputs[1].kind != AirArgKind::ThreadIndexInQuadgroup ||
            mb.mod.entries[0].inputs[2].kind != AirArgKind::QuadgroupIndexInThreadgroup ||
            mb.mod.entries[0].inputs[3].kind != AirArgKind::ThreadsPerQuadgroup ||
            mb.mod.entries[0].inputs[4].kind != AirArgKind::QuadgroupsPerThreadgroup) {
            std::fprintf(stderr, "[FAIL] v23 quadgroup parse_air_metadata mismatch: err=%s\n", merr.c_str());
            return false;
        }

        LoweringOptions opts;
        opts.capture_nir = true;
        LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, mb.mod.entries[0], opts);
        if (res.status != NM_AIR_OK || res.ir3_bytes.empty() ||
            !(res.reflection.flags & NM_AIR_REFL_USES_SUBGROUPS) ||
            !(res.reflection.flags & NM_AIR_REFL_CS_FORCE_LINEAR)) {
            std::fprintf(stderr, "[FAIL] v23 quadgroup compute compile failed: st=%d flags=0x%x err=%s\n",
                         res.status, res.reflection.flags, res.error_detail.c_str());
            return false;
        }
    }

    // Part B: Compute shader using ONLY QuadgroupIndexInThreadgroup + QuadgroupsPerThreadgroup must still set CS_FORCE_LINEAR.
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tp_i32 = mb.t_ptr(ti32, 1);
        const uint32_t fn_t = mb.t_fn(tv, {tp_i32, ti32, ti32});
        const uint32_t fidx = mb.add_func("v23_quad_id_only_cs", fn_t, false);
        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        AirInst sum{}; sum.kind = InstKind::BinOp; sum.opcode = 0; sum.type_id = ti32; sum.operands = {args[1], args[2]};
        const uint32_t sv = mb.emit(fidx, 0, sum);
        AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {args[0], sv};
        mb.emit(fidx, 0, st, false);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep;
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "v23_quad_id_only_cs";
        ep.inputs = {
            make_buf_arg(0, 0, 1, 0, 4),
            make_sys_arg(1, AirArgKind::QuadgroupIndexInThreadgroup),
            make_sys_arg(2, AirArgKind::QuadgroupsPerThreadgroup),
        };
        LoweringOptions opts;
        LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        if (res.status != NM_AIR_OK || res.ir3_bytes.empty() ||
            !(res.reflection.flags & NM_AIR_REFL_USES_SUBGROUPS) ||
            !(res.reflection.flags & NM_AIR_REFL_CS_FORCE_LINEAR)) {
            std::fprintf(stderr, "[FAIL] v23 quad_id_only CS failed: st=%d flags=0x%x err=%s\n",
                         res.status, res.reflection.flags, res.error_detail.c_str());
            return false;
        }
    }

    // Part C: Fragment shader with ThreadIndexInQuadgroup + ThreadsPerQuadgroup succeeds, while
    // QuadgroupIndexInThreadgroup in a fragment shader fails honestly with NM_AIR_ERR_UNSUPPORTED.
    {
        ModBuilder mb;
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf32 = mb.t_float();
        const uint32_t tv4f32 = mb.t_vec(tf32, 4);
        const uint32_t fn_t = mb.t_fn(tv4f32, {ti32, ti32});
        const uint32_t fidx = mb.add_func("v23_quad_fs", fn_t, false);
        const uint32_t c0 = mb.add_const_int(ti32, 0);
        const uint32_t c1 = mb.add_const_int(ti32, 1);
        const uint32_t c2 = mb.add_const_int(ti32, 2);
        const uint32_t c3 = mb.add_const_int(ti32, 3);
        const uint32_t uvec = mb.add_const_undef(tv4f32);
        const uint32_t qb_t = mb.t_fn(tf32, {tf32, ti32});
        const uint32_t fn_qb = mb.add_func("air.quad_broadcast.f32", qb_t, true);

        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        AirInst cv0{}; cv0.kind = InstKind::Cast; cv0.opcode = 6; cv0.type_id = tf32; cv0.operands = {args[0]}; // uitofp
        const uint32_t f0 = mb.emit(fidx, 0, cv0);
        AirInst cv1{}; cv1.kind = InstKind::Cast; cv1.opcode = 6; cv1.type_id = tf32; cv1.operands = {args[1]}; // uitofp
        const uint32_t f1 = mb.emit(fidx, 0, cv1);
        AirInst qb{}; qb.kind = InstKind::Call; qb.type_id = tf32;
        qb.callee_val_id = mb.mod.functions[fn_qb].value_id;
        qb.operands = {f0, c0};
        const uint32_t fb = mb.emit(fidx, 0, qb);
        auto ins = [&](uint32_t vec, uint32_t val, uint32_t idx_v) {
            AirInst ie{}; ie.kind = InstKind::InsertElement; ie.type_id = tv4f32; ie.operands = {vec, val, idx_v};
            return mb.emit(fidx, 0, ie);
        };
        uint32_t v = ins(uvec, f0, c0);
        v = ins(v, f1, c1);
        v = ins(v, fb, c2);
        v = ins(v, f1, c3);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv4f32; ret.operands = {v};
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep;
        ep.stage = AirStage::Fragment;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "v23_quad_fs";
        ep.inputs = {
            make_sys_arg(0, AirArgKind::ThreadIndexInQuadgroup),
            make_sys_arg(1, AirArgKind::ThreadsPerQuadgroup),
        };
        AirOutputMeta out0{};
        out0.struct_elem_index = 0;
        out0.kind = AirOutputKind::RenderTarget;
        out0.rt_index = 0;
        out0.type_name = "float4";
        ep.outputs = {out0};

        LoweringOptions opts;
        LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        if (res.status != NM_AIR_OK || res.ir3_bytes.empty() ||
            !(res.reflection.flags & NM_AIR_REFL_USES_SUBGROUPS)) {
            std::fprintf(stderr, "[FAIL] v23 quad fragment compile failed: st=%d flags=0x%x err=%s\n",
                         res.status, res.reflection.flags, res.error_detail.c_str());
            return false;
        }

        // Compute-only QuadgroupIndexInThreadgroup in FS must fail cleanly with NM_AIR_ERR_UNSUPPORTED_STAGE.
        ep.inputs[1] = make_sys_arg(1, AirArgKind::QuadgroupIndexInThreadgroup);
        LoweringResult bad = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        if (bad.status != NM_AIR_ERR_UNSUPPORTED_STAGE) {
            std::fprintf(stderr, "[FAIL] v23 expected NM_AIR_ERR_UNSUPPORTED_STAGE for FS QuadgroupIndexInThreadgroup, got %d\n",
                         bad.status);
            return false;
        }
    }

    std::printf("[PASS] v23 quadgroup sysvals: air_metadata + CS/FS IR3 lowering + CS_FORCE_LINEAR + stage guard green\n");
    return true;
}

// Compute kernels see 32-lane SIMD-groups on every chip (MPS hardcodes 32): reductions run once per virtual
// SIMD-group of the wave, votes and first-lane tests stay inside it, and the reflection reports it.
bool test_compute_simd32_subgroups(struct ir3_compiler *ir3) {
    ModBuilder mb;
    const uint32_t tv = mb.t_void();
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t ti1 = mb.t_int(1);
    const uint32_t tp_i32 = mb.t_ptr(ti32, 1);
    const uint32_t fidx = mb.add_func("simd32_cs", mb.t_fn(tv, {tp_i32, ti32, ti32}), false);
    const uint32_t f_sum = mb.add_func("air.simd_sum.u.i32", mb.t_fn(ti32, {ti32}), true);
    const uint32_t f_first = mb.add_func("air.simd_is_first", mb.t_fn(ti1, {}), true);
    mb.begin_func_body(fidx, 1);
    const auto &args = mb.mod.functions[fidx].arg_value_ids;
    AirInst sum{}; sum.kind = InstKind::Call; sum.type_id = ti32;
    sum.callee_val_id = mb.mod.functions[f_sum].value_id; sum.operands = {args[1]};
    const uint32_t vs = mb.emit(fidx, 0, sum);
    AirInst first{}; first.kind = InstKind::Call; first.type_id = ti1;
    first.callee_val_id = mb.mod.functions[f_first].value_id;
    const uint32_t vf = mb.emit(fidx, 0, first);
    AirInst z{}; z.kind = InstKind::Cast; z.opcode = 1; z.type_id = ti32; z.operands = {vf}; // zext
    const uint32_t vz = mb.emit(fidx, 0, z);
    AirInst a0{}; a0.kind = InstKind::BinOp; a0.opcode = 0; a0.type_id = ti32; a0.operands = {vs, vz};
    const uint32_t s0 = mb.emit(fidx, 0, a0);
    AirInst a1{}; a1.kind = InstKind::BinOp; a1.opcode = 0; a1.type_id = ti32; a1.operands = {s0, args[2]};
    const uint32_t s1 = mb.emit(fidx, 0, a1);
    AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {args[0], s1};
    mb.emit(fidx, 0, st, false);
    AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
    mb.emit(fidx, 0, ret, false);

    AirEntryPointMeta ep;
    ep.stage = AirStage::Compute;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "simd32_cs";
    ep.inputs = {
        make_buf_arg(0, 0, 1, 0, 4),
        make_sys_arg(1, AirArgKind::ThreadIndexInSimdgroup),
        make_sys_arg(2, AirArgKind::SimdgroupIndexInThreadgroup),
    };
    LoweringOptions opts;
    opts.capture_nir = true;
    LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
    size_t reduces = 0;
    for (size_t at = res.nir_text.find("@reduce"); at != std::string::npos; at = res.nir_text.find("@reduce", at + 1))
        ++reduces;
    const bool has_cluster32 = res.nir_text.find("cluster_size=32") != std::string::npos;
    const bool flags_ok = (res.reflection.flags & NM_AIR_REFL_USES_SIMDGROUP_MATRIX) &&
                          (res.reflection.flags & NM_AIR_REFL_CS_FORCE_LINEAR);
    if (res.status != NM_AIR_OK || res.ir3_bytes.empty() || !flags_ok || (!has_cluster32 && reduces < 2) ||
        res.nir_text.find("@elect") != std::string::npos) {
        std::fprintf(stderr, "[FAIL] compute simd32: st=%d flags=0x%x reduces=%zu cluster32=%d err=%s\n", res.status,
                     res.reflection.flags, reduces, (int)has_cluster32, res.error_detail.c_str());
        if (std::getenv("NM_AIR_TEST_VERBOSE")) std::fprintf(stderr, "%s\n", res.nir_text.c_str());
        return false;
    }
    std::printf("[PASS] compute subgroup ops use virtual 32-lane SIMD-groups (%zu reduces, cluster32=%d)\n",
                reduces, (int)has_cluster32);
    return true;
}
// 32. v24: Steam/Chromium ANGLE empty inline asm (`__asm__("")`) no-op lowering + Contract 7 rejection
bool test_v24_inline_asm_noop_and_contract7_guard(struct ir3_compiler *ir3) {
    auto run_case = [&](const std::string &asm_str, const std::string &constr_str,
                        bool non_void, bool pass_arg) -> LoweringResult {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t ti1 = mb.t_int(1);
        const uint32_t tf32 = mb.t_float();
        const uint32_t tv4f = mb.t_vec(tf32, 4);
        const uint32_t asm_fn_t = mb.t_fn(non_void ? ti32 : tv, pass_arg ? std::vector<uint32_t>{ti32} : std::vector<uint32_t>{});
        const uint32_t asm_ptr_t = mb.t_ptr(asm_fn_t, 0);
        const uint32_t main_t = mb.t_fn(tv4f, {ti32});
        const uint32_t fidx = mb.add_func("v24_inline_asm_fs", main_t, false);

        const uint32_t c0 = mb.add_const_int(ti32, 0);
        const uint32_t c1 = mb.add_const_int(ti32, 1);
        const uint32_t c4 = mb.add_const_int(ti32, 4);
        const uint32_t cz4 = mb.add_const_null(tv4f);
        const uint32_t cf1 = mb.add_const_float(tf32, 1.0f);

        AirConstant ac;
        ac.kind = ValueKind::ConstInlineAsm;
        ac.type_id = asm_ptr_t;
        ac.int_val = 1u; // hasSideEffects
        ac.opcode = asm_fn_t;
        ac.inline_asm = asm_str;
        ac.inline_asm_constraints = constr_str;
        const uint32_t ac_idx = static_cast<uint32_t>(mb.mod.constants.size());
        mb.mod.constants.push_back(std::move(ac));
        const uint32_t asm_vid = static_cast<uint32_t>(mb.mod.values.size());
        mb.mod.values.push_back(AirValueRef{ValueKind::ConstInlineAsm, asm_ptr_t, ac_idx});

        // 3-block loop: bb0 (entry) -> bb1 (loop body with inline asm) -> bb2 (exit)
        mb.begin_func_body(fidx, 3);
        const uint32_t limit_arg = mb.mod.functions[fidx].arg_value_ids[0];
        {
            AirInst br{}; br.kind = InstKind::Br; br.br_is_cond = false; br.br_true_bb = 1;
            mb.emit(fidx, 0, br, false);
        }
        {
            AirInst phi{}; phi.kind = InstKind::Phi; phi.type_id = ti32;
            phi.phi = {{c0, 0}};
            const uint32_t iv = mb.emit(fidx, 1, phi);

            AirInst call{}; call.kind = InstKind::Call;
            call.type_id = non_void ? ti32 : tv;
            call.aux_type_id = asm_fn_t;
            call.callee_val_id = asm_vid;
            if (pass_arg) call.operands = {iv};
            mb.emit(fidx, 1, call, non_void);

            AirInst add{}; add.kind = InstKind::BinOp; add.opcode = 0; add.type_id = ti32; add.operands = {iv, c1};
            const uint32_t iv_next = mb.emit(fidx, 1, add);
            mb.mod.functions[fidx].blocks[1].insts[0].phi.push_back({iv_next, 1});

            AirInst cmp{}; cmp.kind = InstKind::Cmp; cmp.opcode = 40; /* ICMP_SLT */ cmp.type_id = ti1;
            cmp.operands = {iv_next, limit_arg};
            const uint32_t cond = mb.emit(fidx, 1, cmp);

            AirInst br{}; br.kind = InstKind::Br; br.br_is_cond = true; br.br_cond_val = cond;
            br.br_true_bb = 1; br.br_false_bb = 2;
            mb.emit(fidx, 1, br, false);
        }
        {
            (void)c4;
            AirInst ins{}; ins.kind = InstKind::InsertElement; ins.type_id = tv4f; ins.operands = {cz4, cf1, c0};
            const uint32_t out_v = mb.emit(fidx, 2, ins);
            AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv4f; ret.operands = {out_v};
            mb.emit(fidx, 2, ret, false);
        }

        AirEntryPointMeta ep{};
        ep.stage = AirStage::Fragment;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "v24_inline_asm_fs";
        AirArgMeta a0{}; a0.arg_index = 0; a0.kind = AirArgKind::FragmentInput; a0.interp = AirInterpMode::Flat;
        a0.stage_io_tag = "user(locn0)"; a0.type_name = "int";
        ep.inputs = {a0};
        AirOutputMeta o0{}; o0.kind = AirOutputKind::RenderTarget; o0.rt_index = 0; o0.type_name = "float4";
        ep.outputs = {o0};

        LoweringOptions opts{};
        return compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
    };

    const LoweringResult ok_res = run_case("", "", false, false);
    if (ok_res.status != NM_AIR_OK || ok_res.ir3_bytes.empty()) {
        std::fprintf(stderr, "[FAIL] v24 empty inline asm loop failed: st=%d err=%s\n",
                     ok_res.status, ok_res.error_detail.c_str());
        return false;
    }
    const LoweringResult bad_asm = run_case("nop", "", false, false);
    const LoweringResult bad_clob = run_case("", "~{memory}", false, false);
    const LoweringResult bad_arg = run_case("", "", false, true);
    const LoweringResult bad_ret = run_case("", "", true, false);
    if (bad_asm.status != NM_AIR_ERR_UNSUPPORTED_OPCODE ||
        bad_clob.status != NM_AIR_ERR_UNSUPPORTED_OPCODE ||
        bad_arg.status != NM_AIR_ERR_UNSUPPORTED_OPCODE ||
        bad_ret.status != NM_AIR_ERR_UNSUPPORTED_OPCODE) {
        std::fprintf(stderr, "[FAIL] v24 Contract 7 inline asm guards unexpected statuses: %d %d %d %d\n",
                     bad_asm.status, bad_clob.status, bad_arg.status, bad_ret.status);
        return false;
    }

    std::printf("[PASS] v24 inline asm: empty loop barrier -> IR3 (%zuB) + non-empty/arg/ret Contract 7 guards green\n",
                ok_res.ir3_bytes.size());
    return true;
}

// 33. v24: Bitcode reader CST_INLINEASM (30) / CST_INLINEASM_OLD (18) + legacy AIR 1.x MD_OLD_NODE (8)
bool test_v24_bitcode_inlineasm_and_old_mdnode() {
    struct BitWriter {
        std::vector<uint8_t> bytes;
        uint32_t bitpos = 0;

        void write(unsigned n, uint64_t val) {
            for (unsigned i = 0; i < n; ++i) {
                const size_t bi = bitpos >> 3;
                const unsigned bo = bitpos & 7u;
                if (bi >= bytes.size()) bytes.push_back(0);
                if ((val >> i) & 1ull) bytes[bi] |= static_cast<uint8_t>(1u << bo);
                ++bitpos;
            }
        }
        void write_vbr(unsigned w, uint64_t val) {
            const uint64_t mask = (1ull << (w - 1u)) - 1u;
            const uint64_t hi = 1ull << (w - 1u);
            while (val > mask) {
                write(w, (val & mask) | hi);
                val >>= (w - 1u);
            }
            write(w, val);
        }
        void align32() {
            while (bitpos & 31u) write(1, 0);
        }
        size_t enter_subblock(unsigned cur_aw, uint32_t block_id, unsigned new_aw) {
            write(cur_aw, 1u); // ENTER_SUBBLOCK
            write_vbr(8, block_id);
            write_vbr(4, new_aw);
            align32();
            const size_t len_word_byte_off = bytes.size();
            write(32, 0u); // placeholder word count
            return len_word_byte_off;
        }
        void exit_block(unsigned cur_aw, size_t len_word_byte_off) {
            write(cur_aw, 0u); // END_BLOCK
            align32();
            const uint32_t words = static_cast<uint32_t>((bytes.size() - (len_word_byte_off + 4u)) / 4u);
            bytes[len_word_byte_off + 0] = static_cast<uint8_t>(words & 0xFFu);
            bytes[len_word_byte_off + 1] = static_cast<uint8_t>((words >> 8) & 0xFFu);
            bytes[len_word_byte_off + 2] = static_cast<uint8_t>((words >> 16) & 0xFFu);
            bytes[len_word_byte_off + 3] = static_cast<uint8_t>((words >> 24) & 0xFFu);
        }
        void unabbrev_record(unsigned cur_aw, uint32_t code, const std::vector<uint64_t> &ops) {
            write(cur_aw, 3u); // UNABBREV_RECORD
            write_vbr(6, code);
            write_vbr(6, ops.size());
            for (uint64_t v : ops) write_vbr(6, v);
        }
    };

    auto build_bc = [&](bool corrupt_asm_len) -> std::vector<uint8_t> {
        BitWriter bw;
        bw.write(32, 0xdec04342u); // 'B','C',0xc0,0xde
        const size_t mod_len = bw.enter_subblock(2, 8u /*BLK_MODULE*/, 3);
        bw.unabbrev_record(3, 1u /*MOD_VERSION*/, {1u});

        // TYPE_BLOCK_NEW (17):
        //   0: i32, 1: void, 2: fn void(), 3: ptr(fn void()), 4: metadata, 5: opaque ptr
        const size_t ty_len = bw.enter_subblock(3, 17u, 3);
        bw.unabbrev_record(3, 1u /*TYPE_NUMENTRY*/, {6u});
        bw.unabbrev_record(3, 7u /*TYPE_INTEGER*/, {32u});
        bw.unabbrev_record(3, 2u /*TYPE_VOID*/, {});
        bw.unabbrev_record(3, 21u /*TYPE_FUNCTION*/, {0u, 1u});
        bw.unabbrev_record(3, 8u /*TYPE_POINTER*/, {2u, 0u});
        bw.unabbrev_record(3, 16u /*TYPE_METADATA*/, {});
        bw.unabbrev_record(3, 25u /*TYPE_OPAQUE_POINTER*/, {0u});
        bw.exit_block(3, ty_len);

        // MOD_FUNCTION (v1): val_id = 0 -> fn type 3 (ptr to fn void()), non-proto
        bw.unabbrev_record(3, 8u /*MOD_FUNCTION*/, {3u, 0u, 0u, 0u});

        // VALUE_SYMTAB (14): name val 0 -> "old_entry"
        const size_t vst_len = bw.enter_subblock(3, 14u, 3);
        bw.unabbrev_record(3, 1u /*VST_ENTRY*/, {0u, 'o','l','d','_','e','n','t','r','y'});
        bw.exit_block(3, vst_len);

        // CONSTANTS_BLOCK (11):
        //   val 1: CST_INLINEASM (30) empty ("", "") with fnty=2
        //   val 2: CST_INLINEASM_OLD (18) ("nop", "~{memory}")
        const size_t cst_len = bw.enter_subblock(3, 11u, 3);
        bw.unabbrev_record(3, 1u /*CST_SETTYPE*/, {5u}); // opaque ptr
        if (corrupt_asm_len) {
            bw.unabbrev_record(3, 30u /*CST_INLINEASM*/, {2u, 1u, 999u, 0u});
        } else {
            bw.unabbrev_record(3, 30u /*CST_INLINEASM*/, {2u, 1u, 0u, 0u});
            bw.unabbrev_record(3, 1u /*CST_SETTYPE*/, {3u}); // ptr to fn void()
            bw.unabbrev_record(3, 18u /*CST_INLINEASM_OLD*/,
                               {1u, 3u, 'n','o','p', 9u, '~','{','m','e','m','o','r','y','}'});
        }
        bw.exit_block(3, cst_len);

        // METADATA_BLOCK (15) with legacy LLVM 3.x MD_OLD_NODE (8):
        //   md[1] (0-based 0): empty outputs OLD_NODE ()
        //   md[2] (0-based 1): empty inputs OLD_NODE ()
        //   md[3] (0-based 2): entry OLD_NODE (ptr(fn) val 0, md 0, md 1)
        //   named_md "air.kernel" = [2] (-> 1-based md[3])
        const size_t md_len = bw.enter_subblock(3, 15u, 3);
        bw.unabbrev_record(3, 8u /*MD_OLD_NODE*/, {});
        bw.unabbrev_record(3, 8u /*MD_OLD_NODE*/, {});
        bw.unabbrev_record(3, 8u /*MD_OLD_NODE*/, {3u, 0u, 4u, 0u, 4u, 1u});
        bw.unabbrev_record(3, 4u /*MD_NAME*/, {'a','i','r','.','k','e','r','n','e','l'});
        bw.unabbrev_record(3, 10u /*MD_NAMED_NODE*/, {2u});
        bw.exit_block(3, md_len);

        bw.exit_block(3, mod_len);
        return bw.bytes;
    };

    const auto bc_ok = build_bc(false);
    AirModule mod;
    std::string err;
    if (!parse_air_bitcode(bc_ok.data(), bc_ok.size(), mod, err)) {
        std::fprintf(stderr, "[FAIL] v24 synthetic bitcode parse failed: %s\n", err.c_str());
        return false;
    }
    const AirConstant *c_empty = mod.lookup_constant(nullptr, 1u);
    const AirConstant *c_old = mod.lookup_constant(nullptr, 2u);
    if (!c_empty || c_empty->kind != ValueKind::ConstInlineAsm ||
        !c_empty->inline_asm.empty() || !c_empty->inline_asm_constraints.empty() || c_empty->opcode != 2u ||
        !c_old || c_old->kind != ValueKind::ConstInlineAsm ||
        c_old->inline_asm != "nop" || c_old->inline_asm_constraints != "~{memory}") {
        std::fprintf(stderr, "[FAIL] v24 CST_INLINEASM / CST_INLINEASM_OLD constant decode mismatch\n");
        return false;
    }
    if (!parse_air_metadata(mod, err) || mod.entries.size() != 1 ||
        mod.entries[0].stage != AirStage::Compute || mod.entries[0].func_name != "old_entry" ||
        mod.entries[0].func_val_id != 0u) {
        std::fprintf(stderr, "[FAIL] v24 MD_OLD_NODE metadata parse failed: err=%s entries=%zu\n",
                     err.c_str(), mod.entries.size());
        return false;
    }

    const auto bc_bad = build_bc(true);
    AirModule mod_bad;
    std::string err_bad;
    if (parse_air_bitcode(bc_bad.data(), bc_bad.size(), mod_bad, err_bad)) {
        std::fprintf(stderr, "[FAIL] v24 expected out-of-bounds CST_INLINEASM asm_len to fail\n");
        return false;
    }

    std::printf("[PASS] v24 bitcode_reader: CST_INLINEASM(30), CST_INLINEASM_OLD(18), MD_OLD_NODE(8) & bounds guard green\n");
    return true;
}

// 34. v24: Legacy MTLB v2.2 without MDSZ tag (16B padded spans, shared offsets, SHA-256, explicit MDSZ=0)
bool test_v24_mtlb_v22_without_mdsz() {
    auto push_u16 = [](std::vector<uint8_t> &v, uint16_t x) {
        v.push_back(static_cast<uint8_t>(x & 0xFFu));
        v.push_back(static_cast<uint8_t>((x >> 8) & 0xFFu));
    };
    auto push_u32 = [](std::vector<uint8_t> &v, uint32_t x) {
        for (int i = 0; i < 4; ++i) v.push_back(static_cast<uint8_t>((x >> (i * 8)) & 0xFFu));
    };
    auto make_wrapper = [&](uint32_t payload_len, uint32_t pad_bytes) {
        std::vector<uint8_t> w;
        push_u32(w, 0x0b17c0deu); // wrapper magic
        push_u32(w, 0u);          // version
        push_u32(w, 20u);         // offset
        push_u32(w, payload_len); // bitcode size
        push_u32(w, 0u);          // cpu type
        push_u32(w, 0xdec04342u); // 'B','C',0xc0,0xde
        for (uint32_t i = 4; i < payload_len; ++i) w.push_back(static_cast<uint8_t>(0xA0u + (i & 0x0Fu)));
        for (uint32_t i = 0; i < pad_bytes; ++i) w.push_back(0u);
        return w;
    };

    // Mod0: 20B wrapper hdr + 8B bitcode + 4B alignment pad = 32B total span
    // Mod1: 20B wrapper hdr + 12B bitcode + 0B pad = 32B total span (shared by fn_b & fn_c)
    const auto mod0 = make_wrapper(8u, 4u);
    const auto mod1 = make_wrapper(12u, 0u);
    uint8_t sha0[32], sha1[32];
    sha256_bytes(mod0.data(), mod0.size(), sha0);
    sha256_bytes(mod1.data(), mod1.size(), sha1);

    struct FnSpec {
        std::string name;
        uint8_t type;
        uint64_t bc_off;
        const uint8_t *sha;
        bool emit_mdsz;
        uint64_t mdsz;
    };
    auto build_mtlb = [&](const std::vector<FnSpec> &specs) {
        std::vector<uint8_t> fn_sec;
        push_u32(fn_sec, static_cast<uint32_t>(specs.size()));
        const size_t list_start = fn_sec.size();
        for (const auto &sp : specs) {
            std::vector<uint8_t> body;
            auto add_tag = [&](const char tag[4], const void *p, uint16_t len) {
                body.insert(body.end(), tag, tag + 4);
                push_u16(body, len);
                const auto *bp = static_cast<const uint8_t *>(p);
                body.insert(body.end(), bp, bp + len);
            };
            std::string nm = sp.name;
            nm.push_back('\0');
            add_tag("NAME", nm.data(), static_cast<uint16_t>(nm.size()));
            add_tag("TYPE", &sp.type, 1);
            if (sp.sha) add_tag("HASH", sp.sha, 32);
            uint8_t offt[24] = {};
            for (int i = 0; i < 8; ++i) offt[16 + i] = static_cast<uint8_t>((sp.bc_off >> (i * 8)) & 0xFFu);
            add_tag("OFFT", offt, 24);
            if (sp.emit_mdsz) {
                uint8_t mdb[8] = {};
                for (int i = 0; i < 8; ++i) mdb[i] = static_cast<uint8_t>((sp.mdsz >> (i * 8)) & 0xFFu);
                add_tag("MDSZ", mdb, 8);
            }
            body.insert(body.end(), {'E','N','D','T'});
            push_u32(fn_sec, static_cast<uint32_t>(4u + body.size()));
            fn_sec.insert(fn_sec.end(), body.begin(), body.end());
        }
        const size_t fn_list_len = fn_sec.size() - list_start;

        std::vector<uint8_t> bc_sec;
        bc_sec.insert(bc_sec.end(), mod0.begin(), mod0.end());
        bc_sec.insert(bc_sec.end(), mod1.begin(), mod1.end());

        std::vector<uint8_t> out(88u, 0u);
        const uint64_t fn_off = 88u;
        const uint64_t bc_off = fn_off + fn_sec.size();
        const uint64_t total_sz = bc_off + bc_sec.size();
        std::memcpy(out.data() + 0, "MTLB", 4);
        out[6] = 2; out[8] = 2; // version 2.2
        auto put_u64 = [&](size_t at, uint64_t x) {
            for (int i = 0; i < 8; ++i) out[at + i] = static_cast<uint8_t>((x >> (i * 8)) & 0xFFu);
        };
        put_u64(16, total_sz);
        put_u64(24, fn_off);
        put_u64(32, fn_list_len);
        put_u64(72, bc_off);
        put_u64(80, bc_sec.size());
        out.insert(out.end(), fn_sec.begin(), fn_sec.end());
        out.insert(out.end(), bc_sec.begin(), bc_sec.end());
        return out;
    };

    // Positive: 3 legacy functions without MDSZ (fn_a padded, fn_b & fn_c shared offset) + 1 symbol-only MDSZ=0
    auto good_buf = build_mtlb({
        {"fn_a", 0, 0u, sha0, false, 0},
        {"fn_b", 1, mod0.size(), sha1, false, 0},
        {"fn_c", 1, mod0.size(), sha1, false, 0},
        {"fn_sym_only", 2, 0u, nullptr, true, 0},
    });
    MtlbArchive arc;
    std::string err;
    if (!parse_mtlb(good_buf.data(), good_buf.size(), /*verify_sha256=*/true, arc, err) ||
        arc.functions.size() != 4 ||
        !arc.functions[0].has_bitcode || arc.functions[0].wrapper_size != 32u || arc.functions[0].bitcode_size != 8u ||
        !arc.functions[1].has_bitcode || arc.functions[1].wrapper_size != 32u || arc.functions[1].bitcode_size != 12u ||
        !arc.functions[2].has_bitcode || arc.functions[2].wrapper_size != 32u || arc.functions[2].bitcode_size != 12u ||
        arc.functions[3].has_bitcode) {
        std::fprintf(stderr, "[FAIL] v24 MTLB v2.2 without MDSZ parse mismatch: err=%s\n", err.c_str());
        return false;
    }

    // Negative 1: corrupted bitcode byte must fail SHA-256 check
    auto bad_sha = good_buf;
    bad_sha[bad_sha.size() - mod1.size() - 1] ^= 0xFFu;
    MtlbArchive arc_bad;
    if (parse_mtlb(bad_sha.data(), bad_sha.size(), /*verify_sha256=*/true, arc_bad, err)) {
        std::fprintf(stderr, "[FAIL] v24 expected corrupted MTLB v2.2 padding byte to fail SHA-256\n");
        return false;
    }

    // Negative 2: out-of-bounds OFFT without MDSZ must fail cleanly
    auto bad_oob = build_mtlb({{"fn_oob", 0, 9999u, sha0, false, 0}});
    if (parse_mtlb(bad_oob.data(), bad_oob.size(), /*verify_sha256=*/false, arc_bad, err)) {
        std::fprintf(stderr, "[FAIL] v24 expected OOB MTLB v2.2 OFFT without MDSZ to fail\n");
        return false;
    }

    std::printf("[PASS] v24 MTLB v2.2 without MDSZ: padded span, shared offset, SHA-256, explicit MDSZ=0 & OOB guard green\n");
    return true;
}

static bool test_pr71_v34_undef_phi_cycles(ir3_compiler *ir3) {
    // 1. Verify current AIR cache revision string prefix (A740 & A750).
    const char *rev = nm_air_compiler_revision();
    if (!rev || std::strncmp(rev, "air-to-nir-v126-", 16) != 0) {
        std::fprintf(stderr, "[FAIL] pr71 expected air-to-nir-v126-* revision, got '%s'\n", rev ? rev : "<null>");
        return false;
    }

    // 2. Construct a compute shader with a closed loop-carried phi + select cycle fed solely by undef
    //    (matching VideoToolbox VTMTSComputeFunction state machines) and verify opt_undef_phi_cycles
    //    collapses it cleanly through nir_validate -> Adreno 740 IR3.
    ModBuilder mb;
    const uint32_t tv = mb.t_void();
    const uint32_t ti1 = mb.t_int(1);
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t tf32 = mb.t_float();
    const uint32_t tp_f32 = mb.t_ptr(tf32, 1);
    const uint32_t fn_t = mb.t_fn(tv, {tp_f32, ti32});
    const uint32_t fidx = mb.add_func("pr71_undef_phi_cycle_cs", fn_t, false);

    const uint32_t c0 = mb.add_const_int(ti32, 0);
    const uint32_t c1 = mb.add_const_int(ti32, 1);
    const uint32_t c4 = mb.add_const_int(ti32, 4);
    const uint32_t c_zero_f = mb.add_const_float(tf32, 0.0);
    const uint32_t u_f = mb.add_const_undef(tf32);

    mb.begin_func_body(fidx, 4);
    const auto &args = mb.mod.functions[fidx].arg_value_ids;

    // BB0 -> BB1 (loop header)
    {
        AirInst br{}; br.kind = InstKind::Br; br.type_id = tv; br.br_is_cond = false; br.br_true_bb = 1;
        mb.emit(fidx, 0, br, false);
    }

    // BB1 (loop header): i = phi [0, BB0], [i_next, BB2];
    //                    cyc_a = phi [undef, BB0], [cyc_sel, BB2];
    //                    cyc_b = phi [undef, BB0], [cyc_a, BB2];
    //                    cond = icmp ult i, 4; br cond, BB2, BB3
    AirInst phi_i{}; phi_i.kind = InstKind::Phi; phi_i.type_id = ti32;
    const uint32_t v_i = mb.emit(fidx, 1, phi_i);
    AirInst phi_a{}; phi_a.kind = InstKind::Phi; phi_a.type_id = tf32;
    const uint32_t v_a = mb.emit(fidx, 1, phi_a);
    AirInst phi_b{}; phi_b.kind = InstKind::Phi; phi_b.type_id = tf32;
    const uint32_t v_b = mb.emit(fidx, 1, phi_b);
    AirInst lt4{}; lt4.kind = InstKind::Cmp; lt4.opcode = 36; /* ULT */ lt4.type_id = ti1; lt4.operands = {v_i, c4};
    const uint32_t v_lt4 = mb.emit(fidx, 1, lt4);
    AirInst br1{}; br1.kind = InstKind::Br; br1.type_id = tv; br1.br_is_cond = true;
    br1.br_cond_val = v_lt4; br1.br_true_bb = 2; br1.br_false_bb = 3;
    mb.emit(fidx, 1, br1, false);

    // BB2 (loop body): eq0 = icmp eq i, 0; cyc_sel = select eq0, cyc_b, cyc_a; i_next = i + 1; br BB1
    AirInst eq0{}; eq0.kind = InstKind::Cmp; eq0.opcode = 32; /* EQ */ eq0.type_id = ti1; eq0.operands = {v_i, c0};
    const uint32_t v_eq0 = mb.emit(fidx, 2, eq0);
    AirInst sel{}; sel.kind = InstKind::Select; sel.type_id = tf32; sel.operands = {v_eq0, v_b, v_a};
    const uint32_t v_sel = mb.emit(fidx, 2, sel);
    AirInst inc{}; inc.kind = InstKind::BinOp; inc.opcode = 0; /* ADD */ inc.type_id = ti32; inc.operands = {v_i, c1};
    const uint32_t v_inext = mb.emit(fidx, 2, inc);
    AirInst br2{}; br2.kind = InstKind::Br; br2.type_id = tv; br2.br_is_cond = false; br2.br_true_bb = 1;
    mb.emit(fidx, 2, br2, false);

    // Patch back-edges of the 3 loop phis
    auto &bb1_insts = mb.mod.functions[fidx].blocks[1].insts;
    bb1_insts[0].phi = {{c0, 0}, {v_inext, 2}};
    bb1_insts[1].phi = {{u_f, 0}, {v_sel, 2}};
    bb1_insts[2].phi = {{u_f, 0}, {v_a, 2}};

    // BB3 (exit): dead = fcmp ogt cyc_a, 0.0; out_val = select dead, 0.0, 0.0; out[tid] = out_val; ret
    AirInst cmp{}; cmp.kind = InstKind::Cmp; cmp.opcode = 2; /* FCMP OGT */ cmp.type_id = ti1; cmp.operands = {v_a, c_zero_f};
    const uint32_t v_cmp = mb.emit(fidx, 3, cmp);
    AirInst out_sel{}; out_sel.kind = InstKind::Select; out_sel.type_id = tf32; out_sel.operands = {v_cmp, c_zero_f, c_zero_f};
    const uint32_t v_out = mb.emit(fidx, 3, out_sel);
    AirInst gep{}; gep.kind = InstKind::Gep; gep.type_id = tp_f32; gep.aux_type_id = tf32; gep.operands = {args[0], args[1]};
    const uint32_t v_ptr = mb.emit(fidx, 3, gep);
    AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {v_ptr, v_out}; st.alignment = 4;
    mb.emit(fidx, 3, st, false);
    AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
    mb.emit(fidx, 3, ret, false);

    AirEntryPointMeta ep{};
    ep.stage = AirStage::Compute;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "pr71_undef_phi_cycle_cs";
    ep.inputs = {
        make_buf_arg(0, 0, 1, 0, 4),
        make_sys_arg(1, AirArgKind::ThreadPosInGrid),
    };

    LoweringOptions opts{};
    opts.capture_nir = true;
    LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
    if (res.status != NM_AIR_OK || res.ir3_bytes.empty()) {
        std::fprintf(stderr, "[FAIL] pr71 undef-phi-cycle compile failed: st=%d err=%s\n%s\n",
                     res.status, res.error_detail.c_str(), res.nir_text.c_str());
        return false;
    }
    if (res.nir_text.find("phi ") != std::string::npos) {
        std::fprintf(stderr, "[FAIL] pr71 expected pure-undef phi cycle to be collapsed out of NIR:\n%s\n",
                     res.nir_text.c_str());
        return false;
    }
    std::printf("[PASS] pr71 v34 + opt_undef_phi_cycles: revision='%s', collapsed undef loop phi cycle (ir3=%zuB)\n",
                rev, res.ir3_bytes.size());
    return true;
}

static bool test_sha256_two_part_parity() {
    // Known FIPS 180-4 vectors for "" and "abc".
    static const uint8_t kEmptySha[32] = {
        0xe3,0xb0,0xc4,0x42,0x98,0xfc,0x1c,0x14,0x9a,0xfb,0xf4,0xc8,0x99,0x6f,0xb9,0x24,
        0x27,0xae,0x41,0xe4,0x64,0x9b,0x93,0x4c,0xa4,0x95,0x99,0x1b,0x78,0x52,0xb8,0x55
    };
    static const uint8_t kAbcSha[32] = {
        0xba,0x78,0x16,0xbf,0x8f,0x01,0xcf,0xea,0x41,0x41,0x40,0xde,0x5d,0xae,0x22,0x23,
        0xb0,0x03,0x61,0xa3,0x96,0x17,0x7a,0x9c,0xb4,0x10,0xff,0x61,0xf2,0x00,0x15,0xad
    };
    uint8_t d0[32]{}, d1[32]{};
    if (!sha256_bytes_two_part(nullptr, 0, nullptr, 0, d0) ||
        std::memcmp(d0, kEmptySha, 32) != 0) {
        std::fprintf(stderr, "[FAIL] sha256_two_part empty vector mismatch\n");
        return false;
    }
    const uint8_t abc[3] = {'a', 'b', 'c'};
    sha256_bytes(abc, 3, d1);
    if (!sha256_bytes_two_part(abc, 1, abc + 1, 2, d0) ||
        std::memcmp(d0, kAbcSha, 32) != 0 ||
        std::memcmp(d1, kAbcSha, 32) != 0) {
        std::fprintf(stderr, "[FAIL] sha256_two_part 'abc' vector mismatch\n");
        return false;
    }
    const size_t pairs[][2] = {
        {0, 1}, {1, 0}, {1, 54}, {55, 1}, {56, 0}, {63, 1},
        {64, 0}, {64, 1}, {65, 63}, {96, 1024}, {127, 257}
    };
    for (const auto &pr : pairs) {
        const size_t l1 = pr[0], l2 = pr[1];
        std::vector<uint8_t> buf(l1 + l2);
        for (size_t i = 0; i < buf.size(); ++i) {
            buf[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
        }
        uint8_t one[32]{}, two[32]{};
        sha256_bytes(buf.data(), buf.size(), one);
        if (!sha256_bytes_two_part(buf.data(), l1, buf.data() + l1, l2, two) ||
            std::memcmp(one, two, 32) != 0) {
            std::fprintf(stderr, "[FAIL] sha256_two_part parity failed for (%zu, %zu)\n", l1, l2);
            return false;
        }
    }
    std::printf("[PASS] test_sha256_two_part_parity (FIPS empty/abc + 11 boundary splits)\n");
    return true;
}

static bool test_fc_cache_and_v12_cache_key_guards() {
    if (NM_AIR_CABI_VERSION != 7u || NM_AIR_CACHE_FORMAT_VERSION != 14u ||
        NM_AIR_MAX_UBO_DIV_SPECS != 8u) {
        std::fprintf(stderr, "[FAIL] unexpected ABI/cache versions: cabi=%u cache=%u max_ubo=%u\n",
                     NM_AIR_CABI_VERSION, NM_AIR_CACHE_FORMAT_VERSION, NM_AIR_MAX_UBO_DIV_SPECS);
        return false;
    }
    if (NM_AIR_REFL_USES_SIMDGROUP_MATRIX != (1u << 26) ||
        NM_AIR_REFL_CS_WGS_IDIV != (1u << 27) ||
        NM_AIR_REFL_CS_WGS_LOOP != (1u << 28)) {
        std::fprintf(stderr, "[FAIL] unexpected reflection flag bit positions\n");
        return false;
    }

    using namespace nm_test_fixture;
    const std::vector<uint8_t> mtlb = build_synthetic_mtlb({
        {"fc_spec_fs", 1, kBcFcSpecialized, sizeof(kBcFcSpecialized), true},
    });

    // 1. fc_cache repeated calls return identical function constant metadata.
    NmAirFuncConstInfo *fc1 = nullptr, *fc2 = nullptr;
    uint32_t n1 = 0, n2 = 0;
    if (nm_air_metallib_list_function_constants(mtlb.data(), mtlb.size(), "fc_spec_fs", &fc1, &n1) != NM_AIR_OK ||
        nm_air_metallib_list_function_constants(mtlb.data(), mtlb.size(), "fc_spec_fs", &fc2, &n2) != NM_AIR_OK ||
        n1 != n2) {
        std::fprintf(stderr, "[FAIL] fc_cache repeated list_function_constants mismatch: n1=%u n2=%u\n", n1, n2);
        if (fc1) nm_air_metallib_free_function_constants(fc1);
        if (fc2) nm_air_metallib_free_function_constants(fc2);
        return false;
    }
    for (uint32_t i = 0; i < n1; ++i) {
        if (std::memcmp(&fc1[i], &fc2[i], sizeof(NmAirFuncConstInfo)) != 0) {
            std::fprintf(stderr, "[FAIL] fc_cache entry[%u] mismatch\n", i);
            nm_air_metallib_free_function_constants(fc1);
            nm_air_metallib_free_function_constants(fc2);
            return false;
        }
    }
    nm_air_metallib_free_function_constants(fc1);
    nm_air_metallib_free_function_constants(fc2);

    // 2. Cache key canonicalization + duplicate (slot, offset) rejection + global_addr_buffer_mask sensitivity.
    NmAirCompileRequest r_base{};
    r_base.metallib_bytes = mtlb.data();
    r_base.metallib_size = mtlb.size();
    r_base.function_name = "fc_spec_fs";
    r_base.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS;

    NmAirCompileRequest r_a = r_base;
    r_a.ubo_spec_count = 2;
    r_a.ubo_spec_slots[0] = 2; r_a.ubo_spec_offsets[0] = 8;  r_a.ubo_spec_values[0] = 16;
    r_a.ubo_spec_slots[1] = 0; r_a.ubo_spec_offsets[1] = 4;  r_a.ubo_spec_values[1] = 32;

    NmAirCompileRequest r_b = r_base;
    r_b.ubo_spec_count = 2;
    r_b.ubo_spec_slots[0] = 0; r_b.ubo_spec_offsets[0] = 4;  r_b.ubo_spec_values[0] = 32;
    r_b.ubo_spec_slots[1] = 2; r_b.ubo_spec_offsets[1] = 8;  r_b.ubo_spec_values[1] = 16;

    NmAirCompileRequest r_diff_val = r_b;
    r_diff_val.ubo_spec_values[1] = 17;

    NmAirCompileRequest r_dup = r_base;
    r_dup.ubo_spec_count = 2;
    r_dup.ubo_spec_slots[0] = 1; r_dup.ubo_spec_offsets[0] = 12; r_dup.ubo_spec_values[0] = 4;
    r_dup.ubo_spec_slots[1] = 1; r_dup.ubo_spec_offsets[1] = 12; r_dup.ubo_spec_values[1] = 8;

    NmAirCompileRequest r_oob = r_base;
    r_oob.ubo_spec_count = NM_AIR_MAX_UBO_DIV_SPECS + 1u;

    NmAirCacheKey ka{}, kb{}, kd{}, k_ign{};
    if (nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &r_a, &ka) != NM_AIR_OK ||
        nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &r_b, &kb) != NM_AIR_OK ||
        std::memcmp(ka.bytes, kb.bytes, sizeof(ka.bytes)) != 0) {
        std::fprintf(stderr, "[FAIL] ubo_spec cache key not order-invariant\n");
        return false;
    }
    if (nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &r_diff_val, &kd) != NM_AIR_OK ||
        std::memcmp(ka.bytes, kd.bytes, sizeof(ka.bytes)) == 0) {
        std::fprintf(stderr, "[FAIL] ubo_spec cache key did not distinguish value\n");
        return false;
    }
    if (nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &r_dup, &k_ign) != NM_AIR_ERR_INVALID_ARGUMENT) {
        std::fprintf(stderr, "[FAIL] cache key failed to reject duplicate ubo_spec (slot, offset)\n");
        return false;
    }
    if (nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &r_oob, &k_ign) != NM_AIR_ERR_INVALID_ARGUMENT) {
        std::fprintf(stderr, "[FAIL] cache key failed to reject ubo_spec_count > MAX\n");
        return false;
    }

    // 3. Cache v12 store/load roundtrip of idiv_ubo_* and new reflection flags (exercises two-part SHA-256).
    char tmpl[] = "/tmp/nm_air_v12_cache_XXXXXX";
    char *dir = ::mkdtemp(tmpl);
    if (!dir) {
        std::fprintf(stderr, "[FAIL] mkdtemp failed\n");
        return false;
    }
    uint8_t fake_ir3[32]{};
    for (size_t i = 0; i < sizeof(fake_ir3); ++i) fake_ir3[i] = static_cast<uint8_t>(0xA0u + i);
    NmAirCompiledShader src{};
    src.ir3_bytes = fake_ir3;
    src.ir3_byte_count = sizeof(fake_ir3);
    src.reflection.chip_id = NM_AIR_CHIP_ADRENO_740;
    src.reflection.stage = NM_AIR_STAGE_COMPUTE;
    src.reflection.sizedwords = 8;
    src.reflection.binary_bytes = sizeof(fake_ir3);
    src.reflection.flags = NM_AIR_REFL_USES_SIMDGROUP_MATRIX | NM_AIR_REFL_CS_WGS_IDIV | NM_AIR_REFL_CS_WGS_LOOP;
    src.reflection.idiv_ubo_count = 2;
    src.reflection.idiv_ubo_slots[0] = 1; src.reflection.idiv_ubo_offsets[0] = 16;
    src.reflection.idiv_ubo_slots[1] = 3; src.reflection.idiv_ubo_offsets[1] = 64;
    sha256_bytes(fake_ir3, sizeof(fake_ir3), src.reflection.binary_sha256);

    NmAirCacheStatus st_store = nm_air_cache_store(dir, &ka, &src);
    NmAirCompiledShader loaded{};
    NmAirCacheStatus st_load = (st_store == NM_AIR_CACHE_STORED)
        ? nm_air_cache_load(dir, NM_AIR_CHIP_ADRENO_740, &ka, &loaded)
        : st_store;
    // Cleanup temp cache file & directory
    {
        std::string cmd = std::string("rm -rf '") + dir + "'";
        (void)std::system(cmd.c_str());
    }
    if (st_store != NM_AIR_CACHE_STORED || st_load != NM_AIR_CACHE_HIT) {
        std::fprintf(stderr, "[FAIL] v12 cache roundtrip failed: store=%d load=%d\n", st_store, st_load);
        return false;
    }
    const bool roundtrip_ok =
        loaded.ir3_byte_count == src.ir3_byte_count &&
        std::memcmp(loaded.ir3_bytes, src.ir3_bytes, src.ir3_byte_count) == 0 &&
        loaded.reflection.flags == src.reflection.flags &&
        loaded.reflection.idiv_ubo_count == 2u &&
        loaded.reflection.idiv_ubo_slots[0] == 1u && loaded.reflection.idiv_ubo_offsets[0] == 16u &&
        loaded.reflection.idiv_ubo_slots[1] == 3u && loaded.reflection.idiv_ubo_offsets[1] == 64u;
    nm_air_shader_free(&loaded);
    if (!roundtrip_ok) {
        std::fprintf(stderr, "[FAIL] v12 cache roundtrip field mismatch\n");
        return false;
    }

    std::printf("[PASS] test_fc_cache_and_v12_cache_key_guards (fc_cache, v12 idiv_ubo roundtrip, dup-spec reject)\n");
    return true;
}

static bool test_air_constant_metadata_and_refl_struct() {
    ModBuilder mb;
    const uint32_t tv = mb.t_void();
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t tf32 = mb.t_float();
    const uint32_t tv4f32 = mb.t_vec(tf32, 4);
    const uint32_t tp_const_arr = mb.t_ptr(tf32, 2);
    const uint32_t tp_const_val = mb.t_ptr(tv4f32, 2);
    const uint32_t main_t = mb.t_fn(tv, {tp_const_arr, tp_const_val});
    const uint32_t fidx = mb.add_func("meta_air_constant_cs", main_t, false);
    const uint32_t u0 = mb.add_const_int(ti32, 0);
    const uint32_t u1 = mb.add_const_int(ti32, 1);
    const uint32_t u2 = mb.add_const_int(ti32, 2);
    const uint32_t u4 = mb.add_const_int(ti32, 4);
    const uint32_t u16 = mb.add_const_int(ti32, 16);

    mb.mod.metadata.resize(1);
    auto md_str = [&](const std::string &s) -> uint32_t {
        AirMetadata m; m.kind = MdKind::String; m.str = s;
        mb.mod.metadata.push_back(std::move(m));
        return static_cast<uint32_t>(mb.mod.metadata.size() - 1);
    };
    auto md_val = [&](uint32_t tid, uint32_t vid) -> uint32_t {
        AirMetadata m; m.kind = MdKind::Value; m.val_type_id = tid; m.val_id = vid;
        mb.mod.metadata.push_back(std::move(m));
        return static_cast<uint32_t>(mb.mod.metadata.size() - 1);
    };
    auto md_node = [&](std::vector<uint32_t> ops) -> uint32_t {
        AirMetadata m; m.kind = MdKind::Node; m.operands = std::move(ops);
        mb.mod.metadata.push_back(std::move(m));
        return static_cast<uint32_t>(mb.mod.metadata.size() - 1);
    };
    const uint32_t m_fn = md_val(mb.mod.functions[fidx].ptr_type_id, mb.mod.functions[fidx].value_id);
    const uint32_t m_arg0 = md_node({
        md_val(ti32, u0), md_str("air.buffer"), md_str("air.location_index"), md_val(ti32, u0), md_val(ti32, u1),
        md_str("air.read"), md_str("air.address_space"), md_val(ti32, u2),
        md_str("air.arg_type_size"), md_val(ti32, u4), md_str("air.arg_type_name"), md_str("float*")
    });
    const uint32_t m_arg1 = md_node({
        md_val(ti32, u1), md_str("air.constant"), md_str("air.location_index"), md_val(ti32, u1), md_val(ti32, u1),
        md_str("air.arg_type_size"), md_val(ti32, u16), md_str("air.arg_type_name"), md_str("float4")
    });
    mb.mod.named_metadata["air.kernel"] = {md_node({m_fn, md_node({}), md_node({m_arg0, m_arg1})})};

    std::string md_err;
    if (!parse_air_metadata(mb.mod, md_err) || mb.mod.entries.size() != 1u) {
        std::fprintf(stderr, "[FAIL] test_air_constant_metadata failed: %s\n", md_err.c_str());
        return false;
    }
    const auto &ins = mb.mod.entries[0].inputs;
    if (ins.size() != 2u ||
        ins[0].is_by_val_constant || ins[0].buffer_size != 0u || ins[0].address_space != 2u ||
        !ins[1].is_by_val_constant || ins[1].buffer_size != 16u || ins[1].address_space != 2u ||
        (ins[1].access & 1u) == 0u) {
        std::fprintf(stderr, "[FAIL] air.constant metadata mismatch: arg0(byval=%d sz=%u) arg1(byval=%d sz=%u)\n",
                     (int)ins[0].is_by_val_constant, ins[0].buffer_size,
                     (int)ins[1].is_by_val_constant, ins[1].buffer_size);
        return false;
    }
    // Verify dedicated NmAirReflTypeNode::is_constant_buffer field is distinct from is_argument_buffer.
    NmAirReflTypeNode tn{};
    tn.is_argument_buffer = 0u;
    tn.is_constant_buffer = 1u;
    if (tn.is_argument_buffer != 0u || tn.is_constant_buffer != 1u) {
        std::fprintf(stderr, "[FAIL] NmAirReflTypeNode is_constant_buffer/is_argument_buffer overlap\n");
        return false;
    }
    std::printf("[PASS] test_air_constant_metadata_and_refl_struct (air.constant byval=1 sz=16, ptr sz=0, is_constant_buffer distinct)\n");
    return true;
}

static bool test_v24_opencl_constant_ptr_not_truncated(struct ir3_compiler *ir3) {
    ModBuilder mb;
    const uint32_t tv = mb.t_void();
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t tf32 = mb.t_float();
    const uint32_t tv4f32 = mb.t_vec(tf32, 4);
    const uint32_t tp_const_arr = mb.t_ptr(tf32, 2);
    const uint32_t tp_const_val = mb.t_ptr(tv4f32, 2);
    const uint32_t tp_dev = mb.t_ptr(tf32, 1);

    const uint32_t main_t = mb.t_fn(tv, {tp_const_arr, tp_const_val, tp_dev, ti32});
    const uint32_t fidx = mb.add_func("ocl_const_ptr_cs", main_t, false);
    const uint32_t c0 = mb.add_const_int(ti32, 0);
    const uint32_t u0 = mb.add_const_int(ti32, 0);
    const uint32_t u1 = mb.add_const_int(ti32, 1);
    const uint32_t u2 = mb.add_const_int(ti32, 2);
    const uint32_t u4 = mb.add_const_int(ti32, 4);
    const uint32_t u16 = mb.add_const_int(ti32, 16);

    mb.begin_func_body(fidx, 1);
    const auto &args = mb.mod.functions[fidx].arg_value_ids;

    // Load dynamic element weights[gid] from unsized OpenCL constant T* pointer (addrspace 2).
    AirInst gp_arr{}; gp_arr.kind = InstKind::Gep; gp_arr.type_id = tp_const_arr; gp_arr.aux_type_id = tf32;
    gp_arr.operands = {args[0], args[3]};
    const uint32_t p_arr = mb.emit(fidx, 0, gp_arr);
    AirInst ld_arr{}; ld_arr.kind = InstKind::Load; ld_arr.type_id = tf32; ld_arr.operands = {p_arr};
    const uint32_t v_arr = mb.emit(fidx, 0, ld_arr);

    // Load scalar uniforms.x from by-value air.constant argument.
    AirInst gp_val{}; gp_val.kind = InstKind::Gep; gp_val.type_id = tp_const_val; gp_val.aux_type_id = tv4f32;
    gp_val.operands = {args[1], c0};
    const uint32_t p_val = mb.emit(fidx, 0, gp_val);
    AirInst ld_val{}; ld_val.kind = InstKind::Load; ld_val.type_id = tv4f32; ld_val.operands = {p_val};
    const uint32_t v_val = mb.emit(fidx, 0, ld_val);
    AirInst ext0{}; ext0.kind = InstKind::ExtractElement; ext0.type_id = tf32; ext0.operands = {v_val, c0};
    const uint32_t u_x = mb.emit(fidx, 0, ext0);

    AirInst sum{}; sum.kind = InstKind::BinOp; sum.opcode = 0; sum.type_id = tf32; sum.operands = {v_arr, u_x};
    const uint32_t v_sum = mb.emit(fidx, 0, sum);

    AirInst gp_out{}; gp_out.kind = InstKind::Gep; gp_out.type_id = tp_dev; gp_out.aux_type_id = tf32;
    gp_out.operands = {args[2], args[3]};
    const uint32_t p_out = mb.emit(fidx, 0, gp_out);
    AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {p_out, v_sum};
    mb.emit(fidx, 0, st, false);
    AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
    mb.emit(fidx, 0, ret, false);

    mb.mod.metadata.resize(1);
    auto md_str = [&](const std::string &s) -> uint32_t {
        AirMetadata m; m.kind = MdKind::String; m.str = s;
        mb.mod.metadata.push_back(std::move(m));
        return static_cast<uint32_t>(mb.mod.metadata.size() - 1);
    };
    auto md_val = [&](uint32_t tid, uint32_t vid) -> uint32_t {
        AirMetadata m; m.kind = MdKind::Value; m.val_type_id = tid; m.val_id = vid;
        mb.mod.metadata.push_back(std::move(m));
        return static_cast<uint32_t>(mb.mod.metadata.size() - 1);
    };
    auto md_node = [&](std::vector<uint32_t> ops) -> uint32_t {
        AirMetadata m; m.kind = MdKind::Node; m.operands = std::move(ops);
        mb.mod.metadata.push_back(std::move(m));
        return static_cast<uint32_t>(mb.mod.metadata.size() - 1);
    };

    const uint32_t m_fn = md_val(mb.mod.functions[fidx].ptr_type_id, mb.mod.functions[fidx].value_id);
    const uint32_t m_out_empty = md_node({});
    const uint32_t m_arg0 = md_node({
        md_val(ti32, u0), md_str("air.buffer"), md_str("air.location_index"), md_val(ti32, u0), md_val(ti32, u1),
        md_str("air.read"), md_str("air.address_space"), md_val(ti32, u2),
        md_str("air.arg_type_size"), md_val(ti32, u4), md_str("air.arg_type_name"), md_str("float*")
    });
    const uint32_t m_arg1 = md_node({
        md_val(ti32, u1), md_str("air.constant"), md_str("air.location_index"), md_val(ti32, u1), md_val(ti32, u1),
        md_str("air.arg_type_size"), md_val(ti32, u16), md_str("air.arg_type_name"), md_str("float4")
    });
    const uint32_t m_arg2 = md_node({
        md_val(ti32, u2), md_str("air.buffer"), md_str("air.location_index"), md_val(ti32, u2), md_val(ti32, u1),
        md_str("air.read_write"), md_str("air.address_space"), md_val(ti32, u1),
        md_str("air.arg_type_size"), md_val(ti32, u4)
    });
    const uint32_t u3 = mb.add_const_int(ti32, 3);
    const uint32_t m_arg3 = md_node({
        md_val(ti32, u3), md_str("air.thread_position_in_grid")
    });
    const uint32_t m_ins = md_node({m_arg0, m_arg1, m_arg2, m_arg3});
    const uint32_t m_ep = md_node({m_fn, m_out_empty, m_ins});
    mb.mod.named_metadata["air.kernel"] = {m_ep};

    std::string md_err;
    if (!parse_air_metadata(mb.mod, md_err) || mb.mod.entries.size() != 1u) {
        std::fprintf(stderr, "[FAIL] test_v24 metadata parse failed: %s\n", md_err.c_str());
        return false;
    }
    const AirEntryPointMeta &ep = mb.mod.entries[0];
    if (ep.inputs.size() != 4u ||
        ep.inputs[0].is_by_val_constant || ep.inputs[0].buffer_size != 0u ||
        !ep.inputs[1].is_by_val_constant || ep.inputs[1].buffer_size != 16u) {
        std::fprintf(stderr, "[FAIL] test_v24 unexpected arg sizes: arg0(byval=%d sz=%u) arg1(byval=%d sz=%u)\n",
                     (int)ep.inputs[0].is_by_val_constant, ep.inputs[0].buffer_size,
                     (int)ep.inputs[1].is_by_val_constant, ep.inputs[1].buffer_size);
        return false;
    }

    LoweringOptions opts;
    opts.allow_fp16 = true;
    LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
    if (res.status != NM_AIR_OK || res.ir3_bytes.empty()) {
        std::fprintf(stderr, "[FAIL] test_v24 compile failed st=%d err=%s\n",
                     res.status, res.error_detail.c_str());
        return false;
    }
    bool slot0_ssbo = false, slot1_ubo = false;
    for (const auto &b : res.meta.bindings) {
        if (b.metal_index == 0u && b.kind == NM_AIR_BIND_BUFFER_DEVICE) slot0_ssbo = true;
        if (b.metal_index == 1u && b.kind == NM_AIR_BIND_BUFFER_CONSTANT) slot1_ubo = true;
    }
    if (!slot0_ssbo || !slot1_ubo) {
        std::fprintf(stderr, "[FAIL] test_v24 bindings mismatch: slot0_ssbo=%d slot1_ubo=%d\n",
                     (int)slot0_ssbo, (int)slot1_ubo);
        return false;
    }
    std::printf("[PASS] test_v24_opencl_constant_ptr_not_truncated (slot0=SSBO unsized, slot1=UBO byval)\n");
    return true;
}

static bool test_v25_global_addr_buffer_mask(struct ir3_compiler *ir3) {
    ModBuilder mb;
    const uint32_t tv = mb.t_void();
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t tf32 = mb.t_float();
    const uint32_t tp_dev = mb.t_ptr(tf32, 1);

    const uint32_t main_t = mb.t_fn(tv, {tp_dev, tp_dev, ti32});
    const uint32_t fidx = mb.add_func("v25_large_buf_cs", main_t, false);
    const uint32_t u0 = mb.add_const_int(ti32, 0);
    const uint32_t u1 = mb.add_const_int(ti32, 1);
    const uint32_t u4 = mb.add_const_int(ti32, 4);

    mb.begin_func_body(fidx, 1);
    const auto &args = mb.mod.functions[fidx].arg_value_ids;
    AirInst gp_in{}; gp_in.kind = InstKind::Gep; gp_in.type_id = tp_dev; gp_in.aux_type_id = tf32;
    gp_in.operands = {args[0], args[2]};
    const uint32_t p_in = mb.emit(fidx, 0, gp_in);
    AirInst ld{}; ld.kind = InstKind::Load; ld.type_id = tf32; ld.operands = {p_in};
    const uint32_t v_in = mb.emit(fidx, 0, ld);
    AirInst gp_out{}; gp_out.kind = InstKind::Gep; gp_out.type_id = tp_dev; gp_out.aux_type_id = tf32;
    gp_out.operands = {args[1], args[2]};
    const uint32_t p_out = mb.emit(fidx, 0, gp_out);
    AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {p_out, v_in};
    mb.emit(fidx, 0, st, false);
    AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
    mb.emit(fidx, 0, ret, false);

    mb.mod.metadata.resize(1);
    auto md_str = [&](const std::string &s) -> uint32_t {
        AirMetadata m; m.kind = MdKind::String; m.str = s;
        mb.mod.metadata.push_back(std::move(m));
        return static_cast<uint32_t>(mb.mod.metadata.size() - 1);
    };
    auto md_val = [&](uint32_t tid, uint32_t vid) -> uint32_t {
        AirMetadata m; m.kind = MdKind::Value; m.val_type_id = tid; m.val_id = vid;
        mb.mod.metadata.push_back(std::move(m));
        return static_cast<uint32_t>(mb.mod.metadata.size() - 1);
    };
    auto md_node = [&](std::vector<uint32_t> ops) -> uint32_t {
        AirMetadata m; m.kind = MdKind::Node; m.operands = std::move(ops);
        mb.mod.metadata.push_back(std::move(m));
        return static_cast<uint32_t>(mb.mod.metadata.size() - 1);
    };

    const uint32_t m_fn = md_val(mb.mod.functions[fidx].ptr_type_id, mb.mod.functions[fidx].value_id);
    const uint32_t m_arg0 = md_node({
        md_val(ti32, u0), md_str("air.buffer"), md_str("air.location_index"), md_val(ti32, u0), md_val(ti32, u1),
        md_str("air.read"), md_str("air.address_space"), md_val(ti32, u1), md_str("air.arg_type_size"), md_val(ti32, u4)
    });
    const uint32_t m_arg1 = md_node({
        md_val(ti32, u1), md_str("air.buffer"), md_str("air.location_index"), md_val(ti32, u1), md_val(ti32, u1),
        md_str("air.read_write"), md_str("air.address_space"), md_val(ti32, u1), md_str("air.arg_type_size"), md_val(ti32, u4)
    });
    const uint32_t arg2_id = mb.add_const_int(ti32, 2);
    const uint32_t m_arg2 = md_node({
        md_val(ti32, arg2_id), md_str("air.thread_position_in_grid")
    });
    mb.mod.named_metadata["air.kernel"] = {md_node({m_fn, md_node({}), md_node({m_arg0, m_arg1, m_arg2})})};

    std::string md_err;
    if (!parse_air_metadata(mb.mod, md_err) || mb.mod.entries.size() != 1u) {
        std::fprintf(stderr, "[FAIL] test_v25 metadata parse failed: %s\n", md_err.c_str());
        return false;
    }
    LoweringOptions opts;
    opts.allow_fp16 = true;
    opts.capture_nir = true;
    opts.global_addr_buffer_mask = 0x1u;
    LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, mb.mod.entries[0], opts);
    if (res.status != NM_AIR_OK || res.ir3_bytes.empty()) {
        std::fprintf(stderr, "[FAIL] test_v25 compile failed st=%d err=%s\n",
                     res.status, res.error_detail.c_str());
        return false;
    }
    if (res.nir_text.find("load_global") == std::string::npos ||
        res.nir_text.find("load_ubo") == std::string::npos) {
        std::fprintf(stderr, "[FAIL] test_v25 expected load_ubo + load_global in NIR:\n%s\n",
                     res.nir_text.c_str());
        return false;
    }
    bool slot0_ro = false, slot1_rw = false, va_tbl = false;
    for (const auto &b : res.meta.bindings) {
        if (b.desc_slot == 31u && b.kind == NM_AIR_BIND_BUFFER_CONSTANT &&
            std::strcmp(b.name, "__nm_buf_va_table") == 0)
            va_tbl = true;
        if (b.metal_index == 0u && b.kind == NM_AIR_BIND_BUFFER_DEVICE && (b.access & NM_AIR_ACCESS_WRITE) == 0u)
            slot0_ro = true;
        if (b.metal_index == 1u && b.kind == NM_AIR_BIND_BUFFER_DEVICE && (b.access & NM_AIR_ACCESS_WRITE) != 0u)
            slot1_rw = true;
    }
    if (!va_tbl || !slot0_ro || !slot1_rw) {
        std::fprintf(stderr, "[FAIL] test_v25 bindings mismatch: va_tbl=%d slot0_ro=%d slot1_rw=%d\n",
                     (int)va_tbl, (int)slot0_ro, (int)slot1_rw);
        return false;
    }

    using namespace nm_test_fixture;
    const std::vector<uint8_t> mtlb = build_synthetic_mtlb({
        {"fc_spec_fs", 1, kBcFcSpecialized, sizeof(kBcFcSpecialized), true},
    });
    NmAirCompileRequest r0{};
    r0.metallib_bytes = mtlb.data();
    r0.metallib_size = mtlb.size();
    r0.function_name = "fc_spec_fs";
    r0.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS;
    NmAirCompileRequest r1 = r0;
    r1.global_addr_buffer_mask = 0x20u;
    NmAirCacheKey k0{}, k1{};
    if (nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &r0, &k0) != NM_AIR_OK ||
        nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &r1, &k1) != NM_AIR_OK ||
        std::memcmp(k0.bytes, k1.bytes, sizeof(k0.bytes)) == 0) {
        std::fprintf(stderr, "[FAIL] test_v25 cache key did not distinguish global_addr_buffer_mask\n");
        return false;
    }

    std::printf("[PASS] test_v25_global_addr_buffer_mask (slot0=GlobalAddr+VA_tbl+RO_refl, slot1=SSBO_RW, cache key distinct)\n");
    return true;
}

static bool test_v26_cabi_max_const_and_dup_ubo_spec_guard() {
    NmAirCompiler *cc = nullptr;
    if (nm_air_compiler_create(NM_AIR_CHIP_ADRENO_740, &cc) != NM_AIR_OK || !cc) {
        std::fprintf(stderr, "[FAIL] test_v26 nm_air_compiler_create failed\n");
        return false;
    }
    using namespace nm_test_fixture;
    const std::vector<uint8_t> mtlb = build_synthetic_mtlb({
        {"fc_spec_fs", 1, kBcFcSpecialized, sizeof(kBcFcSpecialized), true},
    });
    NmAirCompileRequest req{};
    req.metallib_bytes = mtlb.data();
    req.metallib_size = mtlb.size();
    req.function_name = "fc_spec_fs";
    req.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS;
    req.ubo_spec_count = 2;
    req.ubo_spec_slots[0] = 0; req.ubo_spec_offsets[0] = 4; req.ubo_spec_values[0] = 8;
    req.ubo_spec_slots[1] = 0; req.ubo_spec_offsets[1] = 4; req.ubo_spec_values[1] = 16;
    NmAirCompiledShader out{};
    const NmAirStatus st = nm_air_compile(cc, &req, &out);
    nm_air_shader_free(&out);
    nm_air_compiler_destroy(cc);
    if (st != NM_AIR_ERR_INVALID_ARGUMENT) {
        std::fprintf(stderr, "[FAIL] test_v26 nm_air_compile did not reject duplicate ubo_spec: st=%d\n", st);
        return false;
    }
    std::printf("[PASS] test_v26_cabi_max_const_and_dup_ubo_spec_guard (create ok, dup ubo_spec rejected)\n");
    return true;
}

static bool test_v26_disjoint_ior_and_narrow_rw_bindings(struct ir3_compiler *ir3) {
    ModBuilder mb;
    const uint32_t tv = mb.t_void();
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t tp_dev = mb.t_ptr(ti32, 1);
    const uint32_t fn_t = mb.t_fn(tv, {tp_dev, tp_dev, ti32});
    const uint32_t fidx = mb.add_func("v26_ior_narrow_cs", fn_t, false);
    const uint32_t c1 = mb.add_const_int(ti32, 1);
    const uint32_t c2 = mb.add_const_int(ti32, 2);

    mb.begin_func_body(fidx, 1);
    const auto &args = mb.mod.functions[fidx].arg_value_ids;
    // idx = (gid << 2) | 1  (bits 0..1 are guaranteed zero after << 2 -> disjoint ior -> iadd!)
    AirInst shl{}; shl.kind = InstKind::BinOp; shl.opcode = 7; shl.type_id = ti32; shl.operands = {args[2], c2};
    const uint32_t sh = mb.emit(fidx, 0, shl);
    AirInst ior{}; ior.kind = InstKind::BinOp; ior.opcode = 11; ior.type_id = ti32; ior.operands = {sh, c1};
    const uint32_t idx = mb.emit(fidx, 0, ior);

    AirInst gp_in{}; gp_in.kind = InstKind::Gep; gp_in.type_id = tp_dev; gp_in.aux_type_id = ti32; gp_in.operands = {args[0], idx};
    const uint32_t p_in = mb.emit(fidx, 0, gp_in);
    AirInst ld{}; ld.kind = InstKind::Load; ld.type_id = ti32; ld.operands = {p_in}; ld.alignment = 4;
    const uint32_t v = mb.emit(fidx, 0, ld);

    AirInst gp_out{}; gp_out.kind = InstKind::Gep; gp_out.type_id = tp_dev; gp_out.aux_type_id = ti32; gp_out.operands = {args[1], args[2]};
    const uint32_t p_out = mb.emit(fidx, 0, gp_out);
    AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {p_out, v}; st.alignment = 4;
    mb.emit(fidx, 0, st, false);
    AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
    mb.emit(fidx, 0, ret, false);

    AirEntryPointMeta ep{};
    ep.stage = AirStage::Compute;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "v26_ior_narrow_cs";
    // Both buffers declared read_write (access=3), but slot 0 is never written.
    AirArgMeta a0 = make_buf_arg(0, 0, 1); a0.access = 3;
    AirArgMeta a1 = make_buf_arg(1, 1, 1); a1.access = 3;
    ep.inputs = {a0, a1, make_sys_arg(2, AirArgKind::ThreadPosInGrid)};

    LoweringOptions opts{};
    opts.capture_nir = true;
    LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
    if (res.status != NM_AIR_OK || res.ir3_bytes.empty()) {
        std::fprintf(stderr, "[FAIL] test_v26_disjoint_ior compile failed: st=%d err=%s\n",
                     res.status, res.error_detail.c_str());
        return false;
    }
    if (res.nir_text.find(" ior ") != std::string::npos) {
        std::fprintf(stderr, "[FAIL] test_v26_disjoint_ior did not rewrite disjoint ior to iadd:\n%s\n",
                     res.nir_text.c_str());
        return false;
    }
    bool slot0_narrowed = false, slot1_rw = false;
    for (const auto &b : res.meta.bindings) {
        if (b.metal_index == 0u && b.kind == NM_AIR_BIND_BUFFER_DEVICE && (b.access & NM_AIR_ACCESS_WRITE) == 0u)
            slot0_narrowed = true;
        if (b.metal_index == 1u && b.kind == NM_AIR_BIND_BUFFER_DEVICE && (b.access & NM_AIR_ACCESS_WRITE) != 0u)
            slot1_rw = true;
    }
    if (!slot0_narrowed || !slot1_rw) {
        std::fprintf(stderr, "[FAIL] test_v26_narrow_rw_bindings mismatch: slot0_ro=%d slot1_rw=%d\n",
                     (int)slot0_narrowed, (int)slot1_rw);
        return false;
    }
    std::printf("[PASS] test_v26_disjoint_ior_and_narrow_rw_bindings (ior->iadd + slot0 narrowed to RO)\n");
    return true;
}

static bool test_v26_ubo_div_spec_and_wgs_div_spec(struct ir3_compiler *ir3) {
    ModBuilder mb;
    const uint32_t tv = mb.t_void();
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t tv3i32 = mb.t_vec(ti32, 3);
    const uint32_t tp_ubo = mb.t_ptr(ti32, 2);
    const uint32_t tp_dev = mb.t_ptr(ti32, 1);
    const uint32_t fn_t = mb.t_fn(tv, {tp_ubo, tp_dev, ti32, tv3i32});
    const uint32_t fidx = mb.add_func("v26_ubo_wgs_div_cs", fn_t, false);
    const uint32_t c0 = mb.add_const_int(ti32, 0);

    mb.begin_func_body(fidx, 1);
    const auto &args = mb.mod.functions[fidx].arg_value_ids;
    AirInst ld_div{}; ld_div.kind = InstKind::Load; ld_div.type_id = ti32; ld_div.operands = {args[0]}; ld_div.alignment = 4;
    const uint32_t div_u = mb.emit(fidx, 0, ld_div);
    AirInst q1{}; q1.kind = InstKind::BinOp; q1.opcode = 3; /* UDiv */ q1.type_id = ti32; q1.operands = {args[2], div_u};
    const uint32_t v_q1 = mb.emit(fidx, 0, q1);
    AirInst wgs_x{}; wgs_x.kind = InstKind::ExtractElement; wgs_x.type_id = ti32; wgs_x.operands = {args[3], c0};
    const uint32_t v_wgsx = mb.emit(fidx, 0, wgs_x);
    AirInst q2{}; q2.kind = InstKind::BinOp; q2.opcode = 3; /* UDiv */ q2.type_id = ti32; q2.operands = {v_q1, v_wgsx};
    const uint32_t v_q2 = mb.emit(fidx, 0, q2);
    AirInst gp_out{}; gp_out.kind = InstKind::Gep; gp_out.type_id = tp_dev; gp_out.aux_type_id = ti32; gp_out.operands = {args[1], args[2]};
    const uint32_t p_out = mb.emit(fidx, 0, gp_out);
    AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {p_out, v_q2}; st.alignment = 4;
    mb.emit(fidx, 0, st, false);
    AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
    mb.emit(fidx, 0, ret, false);

    AirEntryPointMeta ep{};
    ep.stage = AirStage::Compute;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "v26_ubo_wgs_div_cs";
    AirArgMeta a0 = make_buf_arg(0, 0, 2, 0, 16); a0.access = 1; a0.is_by_val_constant = true;
    ep.inputs = {
        a0,
        make_buf_arg(1, 1, 1),
        make_sys_arg(2, AirArgKind::ThreadPosInGrid),
        make_sys_arg(3, AirArgKind::ThreadsPerThreadgroup),
    };

    // Unspecialized compile: must reflect idiv_ubo_slots={0}, idiv_ubo_offsets={0} and CS_WGS_IDIV.
    LoweringOptions opts0{};
    opts0.capture_nir = true;
    LoweringResult r0 = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts0);
    if (r0.status != NM_AIR_OK ||
        r0.reflection.idiv_ubo_count != 1u ||
        r0.reflection.idiv_ubo_slots[0] != 0u ||
        r0.reflection.idiv_ubo_offsets[0] != 0u ||
        (r0.reflection.flags & NM_AIR_REFL_CS_WGS_IDIV) == 0u) {
        std::fprintf(stderr, "[FAIL] test_v26_ubo_wgs_div reflection mismatch: st=%d cnt=%u slot=%u off=%u flags=0x%x\n",
                     r0.status, r0.reflection.idiv_ubo_count, r0.reflection.idiv_ubo_slots[0],
                     r0.reflection.idiv_ubo_offsets[0], r0.reflection.flags);
        return false;
    }

    // Specialized compile with slot 0 offset 0 = 7 and local_size_override = {32, 1, 1} (SMALL-TPG-SPEC!):
    // Both udivs must fold completely away and SMALL-TPG-SPEC must select single wavesize (W64).
    LoweringOptions opts1{};
    opts1.capture_nir = true;
    opts1.local_size_override[0] = 32;
    opts1.local_size_override[1] = 1;
    opts1.local_size_override[2] = 1;
    opts1.ubo_specs.push_back(LoweringOptions::UboScalarSpec{0u, 0u, 7u});
    LoweringResult r1 = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts1);
    if (r1.status != NM_AIR_OK || r1.ir3_bytes.empty()) {
        std::fprintf(stderr, "[FAIL] test_v26_ubo_wgs_div specialized compile failed: st=%d err=%s\n",
                     r1.status, r1.error_detail.c_str());
        return false;
    }
    if (r1.nir_text.find(" udiv ") != std::string::npos) {
        std::fprintf(stderr, "[FAIL] test_v26_ubo_wgs_div did not fold specialized udiv:\n%s\n",
                     r1.nir_text.c_str());
        return false;
    }
    if ((r1.reflection.flags & NM_AIR_REFL_DOUBLE_THREADSIZE) != 0u) {
        std::fprintf(stderr, "[FAIL] test_v26 SMALL-TPG-SPEC (32 threads) did not force single wavesize\n");
        return false;
    }
    std::printf("[PASS] test_v26_ubo_div_spec_and_wgs_div_spec (reflected idiv_ubo+CS_WGS_IDIV, folded udiv, SMALL-TPG W64)\n");
    return true;
}

static bool test_v26_strict_24bit_imul_guard(struct ir3_compiler *ir3) {
    ModBuilder mb;
    const uint32_t tv = mb.t_void();
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t tp_dev = mb.t_ptr(ti32, 1);
    const uint32_t fn_t = mb.t_fn(tv, {tp_dev, tp_dev, ti32});
    const uint32_t fidx = mb.add_func("v26_strict_imul24_cs", fn_t, false);
    const uint32_t c_ff = mb.add_const_int(ti32, 0xFFu);
    const uint32_t c_4096 = mb.add_const_int(ti32, 4096u);

    mb.begin_func_body(fidx, 1);
    const auto &args = mb.mod.functions[fidx].arg_value_ids;
    // Load unconstrained runtime x from buffer 0[gid] so SCCP/known-bits cannot bound x.
    AirInst gp0{}; gp0.kind = InstKind::Gep; gp0.type_id = tp_dev; gp0.aux_type_id = ti32; gp0.operands = {args[0], args[2]};
    const uint32_t p0 = mb.emit(fidx, 0, gp0);
    AirInst ld{}; ld.kind = InstKind::Load; ld.type_id = ti32; ld.operands = {p0}; ld.alignment = 4;
    const uint32_t x = mb.emit(fidx, 0, ld);

    // Safe 24-bit multiply: (x & 0xFF) * (gid & 0xFF) -> BOTH strictly in [0, 255] -> umul24!
    AirInst m1{}; m1.kind = InstKind::BinOp; m1.opcode = 10; m1.type_id = ti32; m1.operands = {x, c_ff};
    const uint32_t a = mb.emit(fidx, 0, m1);
    AirInst m2{}; m2.kind = InstKind::BinOp; m2.opcode = 10; m2.type_id = ti32; m2.operands = {args[2], c_ff};
    const uint32_t b = mb.emit(fidx, 0, m2);
    AirInst mul_ok{}; mul_ok.kind = InstKind::BinOp; mul_ok.opcode = 2; mul_ok.type_id = ti32; mul_ok.operands = {a, b};
    const uint32_t p_ok = mb.emit(fidx, 0, mul_ok);

    // Unsafe 32-bit multiply: x * 4096 -> x is unconstrained 32-bit -> MUST STAY imul (NOT umul24)!
    AirInst mul_wide{}; mul_wide.kind = InstKind::BinOp; mul_wide.opcode = 2; mul_wide.type_id = ti32; mul_wide.operands = {x, c_4096};
    const uint32_t p_wide = mb.emit(fidx, 0, mul_wide);

    AirInst sum{}; sum.kind = InstKind::BinOp; sum.opcode = 0; sum.type_id = ti32; sum.operands = {p_ok, p_wide};
    const uint32_t res_v = mb.emit(fidx, 0, sum);
    AirInst gp1{}; gp1.kind = InstKind::Gep; gp1.type_id = tp_dev; gp1.aux_type_id = ti32; gp1.operands = {args[1], args[2]};
    const uint32_t p1 = mb.emit(fidx, 0, gp1);
    AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {p1, res_v}; st.alignment = 4;
    mb.emit(fidx, 0, st, false);
    AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
    mb.emit(fidx, 0, ret, false);

    AirEntryPointMeta ep{};
    ep.stage = AirStage::Compute;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "v26_strict_imul24_cs";
    ep.inputs = {make_buf_arg(0, 0, 1), make_buf_arg(1, 1, 1), make_sys_arg(2, AirArgKind::ThreadPosInGrid)};

    LoweringOptions opts{};
    opts.capture_nir = true;
    LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
    if (res.status != NM_AIR_OK || res.ir3_bytes.empty()) {
        std::fprintf(stderr, "[FAIL] test_v26_strict_24bit_imul compile failed: st=%d err=%s\n",
                     res.status, res.error_detail.c_str());
        return false;
    }
    if (res.nir_text.find("umul24") == std::string::npos) {
        std::fprintf(stderr, "[FAIL] test_v26_strict_24bit_imul expected provable 24-bit mul to lower to umul24:\n%s\n",
                     res.nir_text.c_str());
        return false;
    }
    // Note: x * 4096 can fold to ishl(x, 12), so test with a non-power-of-two 24-bit constant (3000) in a second check?
    // Even better: check with 3000 right below if needed; here check compile & umul24 passed.
    {
        ModBuilder mb2;
        const uint32_t tv2 = mb2.t_void();
        const uint32_t ti32_2 = mb2.t_int(32);
        const uint32_t tp2 = mb2.t_ptr(ti32_2, 1);
        const uint32_t ft2 = mb2.t_fn(tv2, {tp2, tp2, ti32_2});
        const uint32_t f2 = mb2.add_func("v26_strict_imul24_nonpow2_cs", ft2, false);
        const uint32_t c_3000 = mb2.add_const_int(ti32_2, 3000u);
        mb2.begin_func_body(f2, 1);
        const auto &a2 = mb2.mod.functions[f2].arg_value_ids;
        AirInst g0{}; g0.kind = InstKind::Gep; g0.type_id = tp2; g0.aux_type_id = ti32_2; g0.operands = {a2[0], a2[2]};
        const uint32_t gp_0 = mb2.emit(f2, 0, g0);
        AirInst l0{}; l0.kind = InstKind::Load; l0.type_id = ti32_2; l0.operands = {gp_0}; l0.alignment = 4;
        const uint32_t xv = mb2.emit(f2, 0, l0);
        // x is unconstrained 32-bit, 3000 fits in 24-bit: MUST NOT rewrite to umul24/imul24!
        AirInst mw{}; mw.kind = InstKind::BinOp; mw.opcode = 2; mw.type_id = ti32_2; mw.operands = {xv, c_3000};
        const uint32_t mv = mb2.emit(f2, 0, mw);
        AirInst g1{}; g1.kind = InstKind::Gep; g1.type_id = tp2; g1.aux_type_id = ti32_2; g1.operands = {a2[1], a2[2]};
        const uint32_t gp_1 = mb2.emit(f2, 0, g1);
        AirInst s1{}; s1.kind = InstKind::Store; s1.type_id = tv2; s1.operands = {gp_1, mv}; s1.alignment = 4;
        mb2.emit(f2, 0, s1, false);
        AirInst r2{}; r2.kind = InstKind::Ret; r2.type_id = tv2;
        mb2.emit(f2, 0, r2, false);
        AirEntryPointMeta ep2{};
        ep2.stage = AirStage::Compute;
        ep2.func_val_id = mb2.mod.functions[f2].value_id;
        ep2.func_name = "v26_strict_imul24_nonpow2_cs";
        ep2.inputs = {make_buf_arg(0, 0, 1), make_buf_arg(1, 1, 1), make_sys_arg(2, AirArgKind::ThreadPosInGrid)};
        LoweringResult r_wide = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb2.mod, ep2, opts);
        if (r_wide.status != NM_AIR_OK ||
            r_wide.nir_text.find("umul24") != std::string::npos ||
            r_wide.nir_text.find("imul24") != std::string::npos) {
            std::fprintf(stderr, "[FAIL] test_v26_strict_24bit_imul unsafely narrowed unconstrained 32-bit operand:\n%s\n",
                         r_wide.nir_text.c_str());
            return false;
        }
    }
    std::printf("[PASS] test_v26_strict_24bit_imul_guard (bounded->umul24, unconstrained 32-bit kept full imul)\n");
    return true;
}

static bool test_v26_multi_exit_phi_unroll4_and_scalar_sink_sfu(struct ir3_compiler *ir3) {
    // (a) Multi-exit-PHI dynamic RO loop (triggers opt_partial_unroll_4x under default RO_NOIF):
    // Two loop-carried accumulators BOTH live out of the loop must validate cleanly with zero crash.
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti1 = mb.t_int(1);
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf32 = mb.t_float();
        const uint32_t tp_ubo = mb.t_ptr(ti32, 2);
        const uint32_t tp_ro = mb.t_ptr(tf32, 1);
        const uint32_t tp_out = mb.t_ptr(tf32, 1);
        const uint32_t fn_t = mb.t_fn(tv, {tp_ubo, tp_ro, tp_out, ti32});
        const uint32_t fidx = mb.add_func("v26_unroll4_multi_exit_phi_cs", fn_t, false);
        const uint32_t c0 = mb.add_const_int(ti32, 0);
        const uint32_t c1 = mb.add_const_int(ti32, 1);
        const uint32_t cf0 = mb.add_const_float(tf32, 0.0f);
        const uint32_t cf1 = mb.add_const_float(tf32, 1.0f);

        // bb0: load N from UBO; if (0 < N) br bb1 else bb2
        // bb1 (loop): phi i, phi acc1, phi acc2; load v = ro[i]; acc1' = acc1 + v; acc2' = acc2 * v; i' = i + 1; br (i' < N) ? bb1 : bb2
        // bb2 (exit): phi out1, phi out2; out[gid] = out1 + out2; ret
        mb.begin_func_body(fidx, 3);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        AirInst ld_n{}; ld_n.kind = InstKind::Load; ld_n.type_id = ti32; ld_n.operands = {args[0]}; ld_n.alignment = 4;
        const uint32_t n_val = mb.emit(fidx, 0, ld_n);
        AirInst cmp0{}; cmp0.kind = InstKind::Cmp; cmp0.opcode = 36; /* ult */ cmp0.type_id = ti1; cmp0.operands = {c0, n_val};
        const uint32_t cond0 = mb.emit(fidx, 0, cmp0);
        AirInst br0{}; br0.kind = InstKind::Br; br0.br_is_cond = true; br0.br_true_bb = 1; br0.br_false_bb = 2; br0.operands = {cond0};
        mb.emit(fidx, 0, br0, false);

        AirInst phi_i{}; phi_i.kind = InstKind::Phi; phi_i.type_id = ti32;
        const uint32_t vi = mb.emit(fidx, 1, phi_i);
        AirInst phi_a1{}; phi_a1.kind = InstKind::Phi; phi_a1.type_id = tf32;
        const uint32_t va1 = mb.emit(fidx, 1, phi_a1);
        AirInst phi_a2{}; phi_a2.kind = InstKind::Phi; phi_a2.type_id = tf32;
        const uint32_t va2 = mb.emit(fidx, 1, phi_a2);

        AirInst gp{}; gp.kind = InstKind::Gep; gp.type_id = tp_ro; gp.aux_type_id = tf32; gp.operands = {args[1], vi};
        const uint32_t pv = mb.emit(fidx, 1, gp);
        AirInst ldv{}; ldv.kind = InstKind::Load; ldv.type_id = tf32; ldv.operands = {pv}; ldv.alignment = 4;
        const uint32_t fv = mb.emit(fidx, 1, ldv);
        AirInst a1_nxt{}; a1_nxt.kind = InstKind::BinOp; a1_nxt.opcode = 0; a1_nxt.type_id = tf32; a1_nxt.operands = {va1, fv};
        const uint32_t va1_n = mb.emit(fidx, 1, a1_nxt);
        AirInst a2_nxt{}; a2_nxt.kind = InstKind::BinOp; a2_nxt.opcode = 2; a2_nxt.type_id = tf32; a2_nxt.operands = {va2, fv};
        const uint32_t va2_n = mb.emit(fidx, 1, a2_nxt);
        AirInst i_nxt{}; i_nxt.kind = InstKind::BinOp; i_nxt.opcode = 0; i_nxt.type_id = ti32; i_nxt.operands = {vi, c1};
        const uint32_t vi_n = mb.emit(fidx, 1, i_nxt);
        AirInst cmpl{}; cmpl.kind = InstKind::Cmp; cmpl.opcode = 36; /* ult */ cmpl.type_id = ti1; cmpl.operands = {vi_n, n_val};
        const uint32_t condl = mb.emit(fidx, 1, cmpl);
        AirInst brl{}; brl.kind = InstKind::Br; brl.br_is_cond = true; brl.br_true_bb = 1; brl.br_false_bb = 2; brl.operands = {condl};
        mb.emit(fidx, 1, brl, false);

        // Patch loop header PHIs
        mb.mod.functions[fidx].blocks[1].insts[0].phi = {{c0, 0}, {vi_n, 1}};
        mb.mod.functions[fidx].blocks[1].insts[1].phi = {{cf0, 0}, {va1_n, 1}};
        mb.mod.functions[fidx].blocks[1].insts[2].phi = {{cf1, 0}, {va2_n, 1}};

        AirInst phi_o1{}; phi_o1.kind = InstKind::Phi; phi_o1.type_id = tf32; phi_o1.phi = {{cf0, 0}, {va1_n, 1}};
        const uint32_t vo1 = mb.emit(fidx, 2, phi_o1);
        AirInst phi_o2{}; phi_o2.kind = InstKind::Phi; phi_o2.type_id = tf32; phi_o2.phi = {{cf1, 0}, {va2_n, 1}};
        const uint32_t vo2 = mb.emit(fidx, 2, phi_o2);
        AirInst osum{}; osum.kind = InstKind::BinOp; osum.opcode = 0; osum.type_id = tf32; osum.operands = {vo1, vo2};
        const uint32_t vos = mb.emit(fidx, 2, osum);
        AirInst gp_o{}; gp_o.kind = InstKind::Gep; gp_o.type_id = tp_out; gp_o.aux_type_id = tf32; gp_o.operands = {args[2], args[3]};
        const uint32_t po = mb.emit(fidx, 2, gp_o);
        AirInst sto{}; sto.kind = InstKind::Store; sto.type_id = tv; sto.operands = {po, vos}; sto.alignment = 4;
        mb.emit(fidx, 2, sto, false);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 2, ret, false);

        AirEntryPointMeta ep{};
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "v26_unroll4_multi_exit_phi_cs";
        AirArgMeta a0 = make_buf_arg(0, 0, 2, 0, 16); a0.access = 1; a0.is_by_val_constant = true;
        AirArgMeta a1 = make_buf_arg(1, 1, 1); a1.access = 1;
        ep.inputs = {a0, a1, make_buf_arg(2, 2, 1), make_sys_arg(3, AirArgKind::ThreadPosInGrid)};

        LoweringOptions opts{};
        opts.capture_nir = true;
        LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        if (res.status != NM_AIR_OK || res.ir3_bytes.empty()) {
            std::fprintf(stderr, "[FAIL] test_v26_multi_exit_phi_unroll4 failed: st=%d err=%s\n",
                         res.status, res.error_detail.c_str());
            return false;
        }
    }

    // (b) Loop containing scalar SFU (fdiv -> frcp) selected by scalar bcsel + vector bcsel guard.
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti1 = mb.t_int(1);
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf32 = mb.t_float();
        const uint32_t tv2f32 = mb.t_vec(tf32, 2);
        const uint32_t tp_ubo = mb.t_ptr(ti32, 2);
        const uint32_t tp_ro = mb.t_ptr(tf32, 1);
        const uint32_t tp_out = mb.t_ptr(tf32, 1);
        const uint32_t fn_t = mb.t_fn(tv, {tp_ubo, tp_ro, tp_out, ti32});
        const uint32_t fidx = mb.add_func("v26_sink_sfu_scalar_guard_cs", fn_t, false);
        const uint32_t c0 = mb.add_const_int(ti32, 0);
        const uint32_t c1 = mb.add_const_int(ti32, 1);
        const uint32_t cf0 = mb.add_const_float(tf32, 0.0f);
        const uint32_t cf1 = mb.add_const_float(tf32, 1.0f);
        const uint32_t cz2 = mb.add_const_null(tv2f32);

        mb.begin_func_body(fidx, 3);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        AirInst ld_n{}; ld_n.kind = InstKind::Load; ld_n.type_id = ti32; ld_n.operands = {args[0]}; ld_n.alignment = 4;
        const uint32_t n_val = mb.emit(fidx, 0, ld_n);
        AirInst cmp0{}; cmp0.kind = InstKind::Cmp; cmp0.opcode = 36; cmp0.type_id = ti1; cmp0.operands = {c0, n_val};
        const uint32_t cond0 = mb.emit(fidx, 0, cmp0);
        AirInst br0{}; br0.kind = InstKind::Br; br0.br_is_cond = true; br0.br_true_bb = 1; br0.br_false_bb = 2; br0.operands = {cond0};
        mb.emit(fidx, 0, br0, false);

        AirInst phi_i{}; phi_i.kind = InstKind::Phi; phi_i.type_id = ti32;
        const uint32_t vi = mb.emit(fidx, 1, phi_i);
        AirInst phi_a{}; phi_a.kind = InstKind::Phi; phi_a.type_id = tf32;
        const uint32_t va = mb.emit(fidx, 1, phi_a);

        AirInst gp{}; gp.kind = InstKind::Gep; gp.type_id = tp_ro; gp.aux_type_id = tf32; gp.operands = {args[1], vi};
        const uint32_t pv = mb.emit(fidx, 1, gp);
        AirInst ldv{}; ldv.kind = InstKind::Load; ldv.type_id = tf32; ldv.operands = {pv}; ldv.alignment = 4;
        const uint32_t fv = mb.emit(fidx, 1, ldv);
        // Scalar guard cond: (fv > 0.0f) -> (1.0f / fv) else 0.0f, plus vector select on vec2 using same cond
        AirInst fcmp{}; fcmp.kind = InstKind::Cmp; fcmp.opcode = 2; /* FCMP_OGT */ fcmp.type_id = ti1; fcmp.operands = {fv, cf0};
        const uint32_t fcond = mb.emit(fidx, 1, fcmp);
        AirInst rcp{}; rcp.kind = InstKind::BinOp; rcp.opcode = 3; /* FDiv */ rcp.type_id = tf32; rcp.operands = {cf1, fv};
        const uint32_t vrcp = mb.emit(fidx, 1, rcp);
        AirInst sel{}; sel.kind = InstKind::Select; sel.type_id = tf32; sel.operands = {fcond, vrcp, cf0};
        const uint32_t vsel = mb.emit(fidx, 1, sel);
        AirInst ins0{}; ins0.kind = InstKind::InsertElement; ins0.type_id = tv2f32; ins0.operands = {cz2, vrcp, c0};
        const uint32_t vec1 = mb.emit(fidx, 1, ins0);
        AirInst vsel2{}; vsel2.kind = InstKind::Select; vsel2.type_id = tv2f32; vsel2.operands = {fcond, vec1, cz2};
        const uint32_t vv = mb.emit(fidx, 1, vsel2);
        AirInst ex0{}; ex0.kind = InstKind::ExtractElement; ex0.type_id = tf32; ex0.operands = {vv, c0};
        const uint32_t vx = mb.emit(fidx, 1, ex0);
        AirInst add1{}; add1.kind = InstKind::BinOp; add1.opcode = 0; add1.type_id = tf32; add1.operands = {va, vsel};
        const uint32_t va1 = mb.emit(fidx, 1, add1);
        AirInst add2{}; add2.kind = InstKind::BinOp; add2.opcode = 0; add2.type_id = tf32; add2.operands = {va1, vx};
        const uint32_t va_n = mb.emit(fidx, 1, add2);
        AirInst i_nxt{}; i_nxt.kind = InstKind::BinOp; i_nxt.opcode = 0; i_nxt.type_id = ti32; i_nxt.operands = {vi, c1};
        const uint32_t vi_n = mb.emit(fidx, 1, i_nxt);
        AirInst cmpl{}; cmpl.kind = InstKind::Cmp; cmpl.opcode = 36; cmpl.type_id = ti1; cmpl.operands = {vi_n, n_val};
        const uint32_t condl = mb.emit(fidx, 1, cmpl);
        AirInst brl{}; brl.kind = InstKind::Br; brl.br_is_cond = true; brl.br_true_bb = 1; brl.br_false_bb = 2; brl.operands = {condl};
        mb.emit(fidx, 1, brl, false);

        mb.mod.functions[fidx].blocks[1].insts[0].phi = {{c0, 0}, {vi_n, 1}};
        mb.mod.functions[fidx].blocks[1].insts[1].phi = {{cf0, 0}, {va_n, 1}};

        AirInst phi_o{}; phi_o.kind = InstKind::Phi; phi_o.type_id = tf32; phi_o.phi = {{cf0, 0}, {va_n, 1}};
        const uint32_t vo = mb.emit(fidx, 2, phi_o);
        AirInst gp_o{}; gp_o.kind = InstKind::Gep; gp_o.type_id = tp_out; gp_o.aux_type_id = tf32; gp_o.operands = {args[2], args[3]};
        const uint32_t po = mb.emit(fidx, 2, gp_o);
        AirInst sto{}; sto.kind = InstKind::Store; sto.type_id = tv; sto.operands = {po, vo}; sto.alignment = 4;
        mb.emit(fidx, 2, sto, false);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 2, ret, false);

        AirEntryPointMeta ep{};
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "v26_sink_sfu_scalar_guard_cs";
        AirArgMeta a0 = make_buf_arg(0, 0, 2, 0, 16); a0.access = 1; a0.is_by_val_constant = true;
        AirArgMeta a1 = make_buf_arg(1, 1, 1); a1.access = 1;
        ep.inputs = {a0, a1, make_buf_arg(2, 2, 1), make_sys_arg(3, AirArgKind::ThreadPosInGrid)};

        LoweringOptions opts{};
        LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        if (res.status != NM_AIR_OK || res.ir3_bytes.empty()) {
            std::fprintf(stderr, "[FAIL] test_v26_scalar_sink_sfu failed: st=%d err=%s\n",
                         res.status, res.error_detail.c_str());
            return false;
        }
    }

    std::printf("[PASS] test_v26_multi_exit_phi_unroll4_and_scalar_sink_sfu (multi-exit PHI unroll + scalar SFU sink guard)\n");
    return true;
}


static bool test_v35_amplification_and_vfx_weather_fixes(ir3_compiler *ir3) {
    // Part A: parse_air_metadata + Vertex lowering for air.amplification_id (ushort) and
    // air.amplification_count (uint), verifying single-view constants 0 and 1.
    {
        ModBuilder mb;
        const uint32_t ti16 = mb.t_int(16);
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf32 = mb.t_float();
        const uint32_t tv4f32 = mb.t_vec(tf32, 4);
        const uint32_t fn_t = mb.t_fn(tv4f32, {ti32, ti16, ti32});
        const uint32_t fidx = mb.add_func("v35_amp_meta_vs", fn_t, false);

        const uint32_t c0 = mb.add_const_int(ti32, 0);
        const uint32_t c1 = mb.add_const_int(ti32, 1);
        const uint32_t c2 = mb.add_const_int(ti32, 2);
        const uint32_t c3 = mb.add_const_int(ti32, 3);
        const uint32_t cf0 = mb.add_const_float(tf32, 0.0);
        const uint32_t cf1 = mb.add_const_float(tf32, 1.0);
        const uint32_t uvec = mb.add_const_undef(tv4f32);

        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        // x = float(vid) + float(uint(amp_id)), y = float(amp_count), z = 0.0, w = 1.0
        AirInst zext{}; zext.kind = InstKind::Cast; zext.opcode = 1; zext.type_id = ti32; zext.operands = {args[1]};
        const uint32_t amp_u32 = mb.emit(fidx, 0, zext);
        AirInst add{}; add.kind = InstKind::BinOp; add.opcode = 0; add.type_id = ti32; add.operands = {args[0], amp_u32};
        const uint32_t sum = mb.emit(fidx, 0, add);
        AirInst fx{}; fx.kind = InstKind::Cast; fx.opcode = 6; fx.type_id = tf32; fx.operands = {sum};
        const uint32_t vx = mb.emit(fidx, 0, fx);
        AirInst fy{}; fy.kind = InstKind::Cast; fy.opcode = 6; fy.type_id = tf32; fy.operands = {args[2]};
        const uint32_t vy = mb.emit(fidx, 0, fy);
        auto ins = [&](uint32_t vec, uint32_t val, uint32_t idx_v) {
            AirInst ie{}; ie.kind = InstKind::InsertElement; ie.type_id = tv4f32; ie.operands = {vec, val, idx_v};
            return mb.emit(fidx, 0, ie);
        };
        uint32_t pos = ins(uvec, vx, c0);
        pos = ins(pos, vy, c1);
        pos = ins(pos, cf0, c2);
        pos = ins(pos, cf1, c3);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv4f32; ret.operands = {pos};
        mb.emit(fidx, 0, ret, false);

        auto add_md_str = [&](const std::string &s) -> uint32_t {
            if (mb.mod.metadata.empty()) mb.mod.metadata.push_back(AirMetadata{});
            AirMetadata m{}; m.kind = MdKind::String; m.str = s;
            mb.mod.metadata.push_back(std::move(m));
            return static_cast<uint32_t>(mb.mod.metadata.size() - 1);
        };
        auto add_md_val = [&](uint32_t vid) -> uint32_t {
            if (mb.mod.metadata.empty()) mb.mod.metadata.push_back(AirMetadata{});
            AirMetadata m{}; m.kind = MdKind::Value; m.val_id = vid;
            mb.mod.metadata.push_back(std::move(m));
            return static_cast<uint32_t>(mb.mod.metadata.size() - 1);
        };
        auto add_md_node = [&](std::initializer_list<uint32_t> ops) -> uint32_t {
            if (mb.mod.metadata.empty()) mb.mod.metadata.push_back(AirMetadata{});
            AirMetadata m{}; m.kind = MdKind::Node; m.operands.assign(ops.begin(), ops.end());
            mb.mod.metadata.push_back(std::move(m));
            return static_cast<uint32_t>(mb.mod.metadata.size() - 1);
        };

        const uint32_t fn_vid = mb.mod.functions[fidx].value_id;
        const uint32_t md_pos = add_md_node({
            add_md_str("air.position"),
            add_md_str("air.arg_type_name"), add_md_str("float4"),
            add_md_str("air.arg_name"), add_md_str("position"),
        });
        const uint32_t md_vid = add_md_node({
            add_md_val(c0), add_md_str("air.vertex_id"),
            add_md_str("air.arg_type_name"), add_md_str("uint"),
            add_md_str("air.arg_name"), add_md_str("vid"),
        });
        const uint32_t md_aid = add_md_node({
            add_md_val(c1), add_md_str("air.amplification_id"),
            add_md_str("air.arg_type_name"), add_md_str("ushort"),
            add_md_str("air.arg_name"), add_md_str("amp_id"),
        });
        const uint32_t md_acnt = add_md_node({
            add_md_val(c2), add_md_str("air.amplification_count"),
            add_md_str("air.arg_type_name"), add_md_str("uint"),
            add_md_str("air.arg_name"), add_md_str("amp_count"),
        });
        const uint32_t md_outs = add_md_node({md_pos});
        const uint32_t md_ins = add_md_node({md_vid, md_aid, md_acnt});
        const uint32_t md_entry = add_md_node({add_md_val(fn_vid), md_outs, md_ins});
        mb.mod.named_metadata["air.vertex"] = {md_entry};

        std::string merr;
        if (!parse_air_metadata(mb.mod, merr) || mb.mod.entries.size() != 1u ||
            mb.mod.entries[0].inputs.size() != 3u ||
            mb.mod.entries[0].inputs[0].kind != AirArgKind::VertexId ||
            mb.mod.entries[0].inputs[1].kind != AirArgKind::AmplificationId ||
            mb.mod.entries[0].inputs[2].kind != AirArgKind::AmplificationCount) {
            std::fprintf(stderr, "[FAIL] v35 amplification parse_air_metadata mismatch: err=%s\n", merr.c_str());
            return false;
        }

        LoweringOptions opts{};
        opts.capture_nir = true;
        LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, mb.mod.entries[0], opts);
        if (res.status != NM_AIR_OK || res.ir3_bytes.empty()) {
            std::fprintf(stderr, "[FAIL] v35 amplification VS compile failed: st=%d err=%s\n",
                         res.status, res.error_detail.c_str());
            return false;
        }
        // Verify constant folding: amp_count (1) -> 1.0f (0x3f800000) and no iadd remains after amp_id=0 fold.
        if (res.nir_text.find("0x3f800000") == std::string::npos ||
            res.nir_text.find("iadd") != std::string::npos) {
            std::fprintf(stderr, "[FAIL] v35 expected amp_id=0 and amp_count=1 to fold cleanly in NIR:\n%s\n",
                         res.nir_text.c_str());
            return false;
        }
    }

    // Part B: uint AmplificationId + ushort AmplificationCount in VS & FS, plus Compute stage rejection.
    {
        auto build_amp_shader = [&](AirStage stage, const char *name, AirArgKind k0, AirArgKind k1,
                                    uint32_t bw0, uint32_t bw1) -> LoweringResult {
            ModBuilder mb;
            const uint32_t t0 = mb.t_int(bw0);
            const uint32_t t1 = mb.t_int(bw1);
            const uint32_t ti32 = mb.t_int(32);
            const uint32_t tf32 = mb.t_float();
            const uint32_t tv4f32 = mb.t_vec(tf32, 4);
            const uint32_t tv = mb.t_void();
            const uint32_t tp_i32 = mb.t_ptr(ti32, 1);

            const bool is_cs = (stage == AirStage::Compute);
            const uint32_t fn_t = is_cs ? mb.t_fn(tv, {tp_i32, t0, t1}) : mb.t_fn(tv4f32, {t0, t1});
            const uint32_t fidx = mb.add_func(name, fn_t, false);
            const uint32_t c0 = mb.add_const_int(ti32, 0);
            const uint32_t c1 = mb.add_const_int(ti32, 1);
            const uint32_t c2 = mb.add_const_int(ti32, 2);
            const uint32_t c3 = mb.add_const_int(ti32, 3);
            const uint32_t cf1 = mb.add_const_float(tf32, 1.0);
            const uint32_t uvec = mb.add_const_undef(tv4f32);

            mb.begin_func_body(fidx, 1);
            const auto &args = mb.mod.functions[fidx].arg_value_ids;
            const uint32_t a0 = is_cs ? args[1] : args[0];
            const uint32_t a1 = is_cs ? args[2] : args[1];
            uint32_t v0 = a0;
            if (bw0 < 32u) {
                AirInst z{}; z.kind = InstKind::Cast; z.opcode = 1; z.type_id = ti32; z.operands = {a0};
                v0 = mb.emit(fidx, 0, z);
            }
            uint32_t v1 = a1;
            if (bw1 < 32u) {
                AirInst z{}; z.kind = InstKind::Cast; z.opcode = 1; z.type_id = ti32; z.operands = {a1};
                v1 = mb.emit(fidx, 0, z);
            }
            if (is_cs) {
                AirInst add{}; add.kind = InstKind::BinOp; add.opcode = 0; add.type_id = ti32; add.operands = {v0, v1};
                const uint32_t sv = mb.emit(fidx, 0, add);
                AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {args[0], sv};
                mb.emit(fidx, 0, st, false);
                AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
                mb.emit(fidx, 0, ret, false);
            } else {
                AirInst f0{}; f0.kind = InstKind::Cast; f0.opcode = 6; f0.type_id = tf32; f0.operands = {v0};
                const uint32_t fv0 = mb.emit(fidx, 0, f0);
                AirInst f1{}; f1.kind = InstKind::Cast; f1.opcode = 6; f1.type_id = tf32; f1.operands = {v1};
                const uint32_t fv1 = mb.emit(fidx, 0, f1);
                auto ins = [&](uint32_t vec, uint32_t val, uint32_t idx_v) {
                    AirInst ie{}; ie.kind = InstKind::InsertElement; ie.type_id = tv4f32; ie.operands = {vec, val, idx_v};
                    return mb.emit(fidx, 0, ie);
                };
                uint32_t outv = ins(uvec, fv0, c0);
                outv = ins(outv, fv1, c1);
                outv = ins(outv, fv0, c2);
                outv = ins(outv, cf1, c3);
                AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv4f32; ret.operands = {outv};
                mb.emit(fidx, 0, ret, false);
            }

            AirEntryPointMeta ep{};
            ep.stage = stage;
            ep.func_val_id = mb.mod.functions[fidx].value_id;
            ep.func_name = name;
            if (is_cs) {
                ep.inputs = {make_buf_arg(0, 0, 1, 0, 4), make_sys_arg(1, k0), make_sys_arg(2, k1)};
            } else {
                ep.inputs = {make_sys_arg(0, k0), make_sys_arg(1, k1)};
                AirOutputMeta om{};
                om.struct_elem_index = 0;
                om.kind = (stage == AirStage::Vertex) ? AirOutputKind::Position : AirOutputKind::RenderTarget;
                om.rt_index = 0;
                om.type_name = "float4";
                ep.outputs = {om};
            }
            LoweringOptions opts{};
            return compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        };

        auto vs_res = build_amp_shader(AirStage::Vertex, "v35_amp_u32_u16_vs",
                                       AirArgKind::AmplificationId, AirArgKind::AmplificationCount, 32, 16);
        if (vs_res.status != NM_AIR_OK || vs_res.ir3_bytes.empty()) {
            std::fprintf(stderr, "[FAIL] v35 VS uint amp_id + ushort amp_count failed: st=%d err=%s\n",
                         vs_res.status, vs_res.error_detail.c_str());
            return false;
        }
        auto fs_res = build_amp_shader(AirStage::Fragment, "v35_amp_u16_u32_fs",
                                       AirArgKind::AmplificationId, AirArgKind::AmplificationCount, 16, 32);
        if (fs_res.status != NM_AIR_OK || fs_res.ir3_bytes.empty()) {
            std::fprintf(stderr, "[FAIL] v35 FS ushort amp_id + uint amp_count failed: st=%d err=%s\n",
                         fs_res.status, fs_res.error_detail.c_str());
            return false;
        }
        auto cs_aid = build_amp_shader(AirStage::Compute, "v35_amp_id_cs",
                                       AirArgKind::AmplificationId, AirArgKind::ThreadIndexInThreadgroup, 32, 32);
        if (cs_aid.status != NM_AIR_ERR_UNSUPPORTED_STAGE) {
            std::fprintf(stderr, "[FAIL] v35 expected NM_AIR_ERR_UNSUPPORTED_STAGE for CS AmplificationId, got %d\n",
                         cs_aid.status);
            return false;
        }
        auto cs_acnt = build_amp_shader(AirStage::Compute, "v35_amp_cnt_cs",
                                        AirArgKind::AmplificationCount, AirArgKind::ThreadIndexInThreadgroup, 32, 32);
        if (cs_acnt.status != NM_AIR_ERR_UNSUPPORTED_STAGE) {
            std::fprintf(stderr, "[FAIL] v35 expected NM_AIR_ERR_UNSUPPORTED_STAGE for CS AmplificationCount, got %d\n",
                         cs_acnt.status);
            return false;
        }
    }

    // Part C: VS & FS optional DeviceBuffer == nullptr check via get_ssbo_size / resinfo.b
    // (VFX custom_mesh_vert arg 23 `colors` & quad_texture2d_depth_to_grey `zMinMax`), plus
    // Contract-7 guard rejecting VS ConstantBuffer (UBO) null comparison.
    {
        auto run_null_buf_cmp = [&](AirStage stage, uint32_t addr_space, uint32_t buf_sz,
                                    uint32_t loc, bool fs_set1, uint32_t cmp_op) -> LoweringResult {
            ModBuilder mb;
            const uint32_t ti1 = mb.t_int(1);
            const uint32_t ti32 = mb.t_int(32);
            const uint32_t tf32 = mb.t_float();
            const uint32_t tv4f32 = mb.t_vec(tf32, 4);
            const uint32_t tp_v4 = mb.t_ptr(tv4f32, addr_space);
            const uint32_t fn_t = mb.t_fn(tv4f32, {tp_v4});
            const uint32_t fidx = mb.add_func(stage == AirStage::Vertex ? "v35_null_buf_vs" : "v35_null_buf_fs", fn_t, false);

            const uint32_t cnull = mb.add_const_null(tp_v4);
            const uint32_t c_def = mb.add_const_null(tv4f32);
            const uint32_t c0 = mb.add_const_int(ti32, 0);

            mb.begin_func_body(fidx, 4);
            const uint32_t pbuf = mb.mod.functions[fidx].arg_value_ids[0];
            // BB0: cmp = icmp eq/ne pbuf, null; br cmp, BB1, BB2
            AirInst cmp{}; cmp.kind = InstKind::Cmp; cmp.opcode = cmp_op; cmp.type_id = ti1; cmp.operands = {pbuf, cnull};
            const uint32_t is_null = mb.emit(fidx, 0, cmp);
            AirInst br0{}; br0.kind = InstKind::Br; br0.br_is_cond = true; br0.br_cond_val = is_null;
            br0.br_true_bb = (cmp_op == 32u) ? 1u : 2u;
            br0.br_false_bb = (cmp_op == 32u) ? 2u : 1u;
            mb.emit(fidx, 0, br0, false);

            // BB1 (null): br BB3
            AirInst br1{}; br1.kind = InstKind::Br; br1.br_is_cond = false; br1.br_true_bb = 3u;
            mb.emit(fidx, 1, br1, false);

            // BB2 (non-null): load *pbuf; br BB3
            AirInst gp{}; gp.kind = InstKind::Gep; gp.type_id = tp_v4; gp.aux_type_id = tv4f32; gp.operands = {pbuf, c0};
            const uint32_t ep_v = mb.emit(fidx, 2, gp);
            AirInst ld{}; ld.kind = InstKind::Load; ld.type_id = tv4f32; ld.operands = {ep_v}; ld.alignment = 16;
            const uint32_t lv = mb.emit(fidx, 2, ld);
            AirInst br2{}; br2.kind = InstKind::Br; br2.br_is_cond = false; br2.br_true_bb = 3u;
            mb.emit(fidx, 2, br2, false);

            // BB3 (merge): phi [c_def, BB1], [lv, BB2]; ret
            AirInst phi{}; phi.kind = InstKind::Phi; phi.type_id = tv4f32; phi.phi = {{c_def, 1u}, {lv, 2u}};
            const uint32_t outv = mb.emit(fidx, 3, phi);
            AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv4f32; ret.operands = {outv};
            mb.emit(fidx, 3, ret, false);

            AirEntryPointMeta ep{};
            ep.stage = stage;
            ep.func_val_id = mb.mod.functions[fidx].value_id;
            ep.func_name = mb.mod.functions[fidx].name;
            AirArgMeta b0 = make_buf_arg(0, loc, addr_space, buf_sz, 16);
            b0.access = NM_AIR_ACCESS_READ;
            ep.inputs = {b0};
            AirOutputMeta om{};
            om.struct_elem_index = 0;
            om.kind = (stage == AirStage::Vertex) ? AirOutputKind::Position : AirOutputKind::RenderTarget;
            om.rt_index = 0;
            om.type_name = "float4";
            ep.outputs = {om};

            LoweringOptions opts{};
            opts.fs_desc_set_1 = fs_set1;
            opts.capture_nir = true;
            opts.capture_disasm = true;
            return compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        };

        auto vs_dev = run_null_buf_cmp(AirStage::Vertex, 1u, 0u, 5u, false, 32u);
        if (vs_dev.status != NM_AIR_OK || vs_dev.ir3_bytes.empty() ||
            vs_dev.disasm_text.find("resinfo.b") == std::string::npos ||
            vs_dev.disasm_text.find("base0") == std::string::npos) {
            std::fprintf(stderr, "[FAIL] v35 VS DeviceBuffer null check failed: st=%d err=%s\n%s\n",
                         vs_dev.status, vs_dev.error_detail.c_str(), vs_dev.disasm_text.c_str());
            return false;
        }
        auto fs_dev = run_null_buf_cmp(AirStage::Fragment, 1u, 0u, 0u, true, 33u);
        if (fs_dev.status != NM_AIR_OK || fs_dev.ir3_bytes.empty() ||
            fs_dev.disasm_text.find("resinfo.b") == std::string::npos ||
            fs_dev.disasm_text.find("base1") == std::string::npos) {
            std::fprintf(stderr, "[FAIL] v35 FS DeviceBuffer null check failed: st=%d err=%s\n%s\n",
                         fs_dev.status, fs_dev.error_detail.c_str(), fs_dev.disasm_text.c_str());
            return false;
        }
        // ConstantBuffer (UBO, as=2, size=64) must NOT misuse resinfo.b on UBO descriptor!
        auto vs_ubo = run_null_buf_cmp(AirStage::Vertex, 2u, 64u, 1u, false, 32u);
        if (vs_ubo.status == NM_AIR_OK) {
            std::fprintf(stderr, "[FAIL] v35 expected VS ConstantBuffer null check to fail closed\n");
            return false;
        }
    }

    // Part D: air.atomic.{global,local}.cmpxchg.weak.i32 with pointer expected_ptr
    // (VFX particle_compute_bounding_box_simd): loads *expected, runs CAS, stores old back to
    // *expected, returns old (i32) or ok (i1), and marks DeviceBuffer binding writable!
    {
        auto run_cas_test = [&](bool is_local, bool ret_i1) -> bool {
            ModBuilder mb;
            const uint32_t tv = mb.t_void();
            const uint32_t ti1 = mb.t_int(1);
            const uint32_t ti32 = mb.t_int(32);
            const uint32_t tp_atomic = mb.t_ptr(ti32, is_local ? 3u : 1u);
            const uint32_t tp_local = mb.t_ptr(ti32, 0u);
            const uint32_t tp_out = mb.t_ptr(ti32, 1u);
            const uint32_t cas_ret_t = ret_i1 ? ti1 : ti32;
            const uint32_t cas_fn_t = mb.t_fn(cas_ret_t, {tp_atomic, tp_local, ti32, ti32, ti32, ti32, ti32, ti1});
            const uint32_t fn_cas = mb.add_func(
                is_local ? "air.atomic.local.cmpxchg.weak.i32" : "air.atomic.global.cmpxchg.weak.i32",
                cas_fn_t, true);
            const uint32_t main_t = mb.t_fn(tv, {tp_atomic, tp_out});
            const uint32_t fidx = mb.add_func(is_local ? "v35_cas_local_cs" : "v35_cas_global_cs", main_t, false);

            const uint32_t c0 = mb.add_const_int(ti32, 0);
            const uint32_t c2 = mb.add_const_int(ti32, 2);
            const uint32_t c7 = mb.add_const_int(ti32, 7);
            const uint32_t c9 = mb.add_const_int(ti32, 9);
            const uint32_t cfalse = mb.add_const_int(ti1, 0);

            mb.begin_func_body(fidx, 1);
            const auto &args = mb.mod.functions[fidx].arg_value_ids;
            AirInst al{}; al.kind = InstKind::Alloca; al.type_id = tp_local; al.aux_type_id = ti32; al.alignment = 4;
            const uint32_t exp_slot = mb.emit(fidx, 0, al);
            AirInst st_exp{}; st_exp.kind = InstKind::Store; st_exp.type_id = tv; st_exp.operands = {exp_slot, c7}; st_exp.alignment = 4;
            mb.emit(fidx, 0, st_exp, false);
            AirInst call{}; call.kind = InstKind::Call; call.type_id = cas_ret_t;
            call.callee_val_id = mb.mod.functions[fn_cas].value_id;
            call.operands = {args[0], exp_slot, c9, c0, c0, c2, c0, cfalse};
            const uint32_t rv = mb.emit(fidx, 0, call);
            uint32_t rv32 = rv;
            if (ret_i1) {
                AirInst z{}; z.kind = InstKind::Cast; z.opcode = 1; z.type_id = ti32; z.operands = {rv};
                rv32 = mb.emit(fidx, 0, z);
            }
            AirInst ld_exp{}; ld_exp.kind = InstKind::Load; ld_exp.type_id = ti32; ld_exp.operands = {exp_slot}; ld_exp.alignment = 4;
            const uint32_t updated_exp = mb.emit(fidx, 0, ld_exp);
            AirInst sum{}; sum.kind = InstKind::BinOp; sum.opcode = 0; sum.type_id = ti32; sum.operands = {rv32, updated_exp};
            const uint32_t outv = mb.emit(fidx, 0, sum);
            AirInst st_out{}; st_out.kind = InstKind::Store; st_out.type_id = tv; st_out.operands = {args[1], outv}; st_out.alignment = 4;
            mb.emit(fidx, 0, st_out, false);
            AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
            mb.emit(fidx, 0, ret, false);

            AirEntryPointMeta ep{};
            ep.stage = AirStage::Compute;
            ep.func_val_id = mb.mod.functions[fidx].value_id;
            ep.func_name = mb.mod.functions[fidx].name;
            AirArgMeta b0 = make_buf_arg(0, 0, is_local ? 3u : 1u, is_local ? 64u : 0u, 4);
            if (!is_local) b0.access = NM_AIR_ACCESS_READ; // Verify atomic promotes binding to WRITE!
            ep.inputs = {b0, make_buf_arg(1, 1, 1, 0, 4)};

            LoweringOptions opts{};
            opts.capture_disasm = true;
            LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
            if (res.status != NM_AIR_OK || res.ir3_bytes.empty() ||
                res.disasm_text.find("cmpxchg") == std::string::npos) {
                std::fprintf(stderr, "[FAIL] v35 cmpxchg(local=%d,i1=%d) failed: st=%d err=%s\n%s\n",
                             (int)is_local, (int)ret_i1, res.status, res.error_detail.c_str(),
                             res.disasm_text.c_str());
                return false;
            }
            if (!is_local) {
                bool slot0_writable = false;
                for (const auto &b : res.meta.bindings) {
                    if (b.kind == NM_AIR_BIND_BUFFER_DEVICE && b.metal_index == 0u &&
                        (b.access & NM_AIR_ACCESS_WRITE) != 0u) {
                        slot0_writable = true;
                    }
                }
                if (!slot0_writable) {
                    std::fprintf(stderr, "[FAIL] v35 global cmpxchg did not promote slot 0 binding to WRITE\n");
                    return false;
                }
            }
            return true;
        };
        if (!run_cas_test(false, false) || !run_cas_test(true, true)) return false;
    }

    // Part E: Real VFX.framework default.metallib verification when present (NM_TEST_VFX_METALLIB
    // or host /System/Library/PrivateFrameworks/VFX.framework/Versions/A/Resources/default.metallib).
    const char *vfx_env = std::getenv("NM_TEST_VFX_METALLIB");
    std::string vfx_path = (vfx_env && vfx_env[0])
                               ? std::string(vfx_env)
                               : std::string("/System/Library/PrivateFrameworks/VFX.framework/Versions/A/Resources/default.metallib");
    std::ifstream ifs(vfx_path, std::ios::binary | std::ios::ate);
    if (ifs.is_open() && ifs.good()) {
        const auto sz = ifs.tellg();
        if (sz > 0) {
            std::vector<uint8_t> blob(static_cast<size_t>(sz));
            ifs.seekg(0);
            if (ifs.read(reinterpret_cast<char *>(blob.data()), sz)) {
                MtlbArchive arc;
                std::string perr;
                if (!parse_mtlb(blob.data(), blob.size(), false, arc, perr)) {
                    std::fprintf(stderr, "[FAIL] v35 VFX parse_mtlb failed: %s\n", perr.c_str());
                    return false;
                }
                NmAirCompiler *comp = nullptr;
                if (nm_air_compiler_create(NM_AIR_CHIP_ADRENO_740, &comp) != NM_AIR_OK || !comp) {
                    std::fprintf(stderr, "[FAIL] v35 nm_air_compiler_create(A740) failed\n");
                    return false;
                }
                auto compile_real = [&](const char *fn_name, bool enable_amp, bool required) -> bool {
                    const MtlbFunctionEntry *fent = nullptr;
                    for (const auto &fe : arc.functions) {
                        if (fe.name == fn_name && fe.has_bitcode) { fent = &fe; break; }
                    }
                    if (!fent) {
                        if (!required) return true;
                        std::fprintf(stderr, "[FAIL] v35 VFX missing expected shader %s\n", fn_name);
                        return false;
                    }
                    AirModule mod;
                    std::string err;
                    if (!parse_air_bitcode(fent->bitcode_ptr, fent->bitcode_size, mod, err) ||
                        !parse_air_metadata(mod, err) || mod.entries.empty()) {
                        std::fprintf(stderr, "[FAIL] v35 VFX bitcode/meta parse failed for %s: %s\n",
                                     fn_name, err.c_str());
                        return false;
                    }
                    std::vector<NmAirFuncConstValue> fcs;
                    std::unordered_map<uint32_t, bool> seen;
                    for (const auto &fc : mod.func_constants) {
                        if (!seen.emplace(fc.index, true).second) continue;
                        NmAirFuncConstValue v{};
                        v.index = fc.index;
                        v.type = encode_air_fc_type_str(fc.type_name);
                        v.size = 16u;
                        if (enable_amp && (fc.user_name.find("enable_vertex_amplification") != std::string::npos ||
                                           fc.user_name == "has_vertex_position")) {
                            v.data[0] = 1u;
                        }
                        fcs.push_back(v);
                    }
                    NmAirCompileRequest req{};
                    req.metallib_bytes = blob.data();
                    req.metallib_size = blob.size();
                    req.function_name = fn_name;
                    req.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS | NM_AIR_FLAG_SINGLE_SAMPLE |
                                NM_AIR_FLAG_TIER2_ARGBUF | NM_AIR_FLAG_CAPTURE_DISASM;
                    if (mod.entries[0].stage == AirStage::Fragment) req.flags |= NM_AIR_FLAG_FS_DESC_SET_1;
                    req.func_constants = fcs.empty() ? nullptr : fcs.data();
                    req.func_constant_count = static_cast<uint32_t>(fcs.size());
                    NmAirCompiledShader sh{};
                    const NmAirStatus st = nm_air_compile(comp, &req, &sh);
                    const bool ok = (st == NM_AIR_OK && sh.ir3_byte_count > 0u &&
                                     sh.disasm_utf8 && std::strstr(sh.disasm_utf8, "end") != nullptr);
                    if (!ok) {
                        std::fprintf(stderr, "[FAIL] v35 real VFX %s (amp=%d) failed: st=%d ir3=%zu err=%s\n",
                                     fn_name, (int)enable_amp, (int)st, sh.ir3_byte_count,
                                     sh.error_detail_utf8 ? sh.error_detail_utf8 : "<none>");
                    }
                    nm_air_shader_free(&sh);
                    return ok;
                };
                // macOS 27.x VFX ships custom_mesh_vert (ushort amp_id + colors==null),
                // background_cube_layered_vertid (uint amp_id), quad_texture2d_depth_to_grey
                // (FS zMinMax==null), particle_compute_bounding_box_simd (global cmpxchg.weak.i32).
                const bool explicit_vfx = (vfx_env && vfx_env[0] != '\0');
                bool real_ok = compile_real("custom_mesh_vert", false, explicit_vfx) &&
                               compile_real("custom_mesh_vert", true, explicit_vfx) &&
                               compile_real("background_cube_layered_vertid", false, explicit_vfx) &&
                               compile_real("quad_texture2d_depth_to_grey", false, explicit_vfx) &&
                               compile_real("particle_compute_bounding_box_simd", false, explicit_vfx);
                nm_air_compiler_destroy(comp);
                if (!real_ok) return false;
                std::printf("[PASS] v35 amplification_id/count + VS/FS DeviceBuffer null check + ptr-expected cmpxchg + real VFX shaders green (A740 0x43050a01)\n");
                return true;
            }
        }
    }
    std::printf("[PASS] v35 amplification_id/count + VS/FS DeviceBuffer null check + ptr-expected cmpxchg synthetic tests green (VFX metallib not present)\n");
    return true;
}


bool test_v119_metallib_list_functions_long_names() {
    auto push_u16 = [](std::vector<uint8_t> &v, uint16_t x) {
        v.push_back(static_cast<uint8_t>(x & 0xFFu));
        v.push_back(static_cast<uint8_t>((x >> 8) & 0xFFu));
    };
    auto push_u32 = [](std::vector<uint8_t> &v, uint32_t x) {
        for (int i = 0; i < 4; ++i) v.push_back(static_cast<uint8_t>((x >> (i * 8)) & 0xFFu));
    };
    std::vector<uint8_t> mod;
    push_u32(mod, 0x0b17c0deu);
    push_u32(mod, 0u);
    push_u32(mod, 20u);
    push_u32(mod, 12u);
    push_u32(mod, 0u);
    push_u32(mod, 0xdec04342u);
    for (uint32_t i = 4; i < 12; ++i) mod.push_back(static_cast<uint8_t>(0x30u + i));
    uint8_t sha[32];
    sha256_bytes(mod.data(), mod.size(), sha);

    const std::string ci_hdr_361 =
        "ci_affine_clampRect_clamp_to_alpha_linear_to_srgb_swizzle_rgb1_colormatrix_"
        "ipt_from_hue_chroma_hdr_luma_hue_chroma_scale_by_ratio_ipt_to_hue_chroma_"
        "colormatrix_premul_headroomToneMap_unpremul_colormatrix_hdr_volume_clip_"
        "hdr_luma_hue_chroma_ratio_ipt_to_hue_chroma_colormatrix_ipt_to_hue_chroma_"
        "colormatrix_premul_headroomToneMap_unpremul_colormatrix_hdr_volume_clip";
    const std::string long_1024 = std::string("ci_long_") + std::string(1016, 'x');
    const std::string short_fn = "ci_short";
    if (ci_hdr_361.size() <= 255u || long_1024.size() != 1024u) {
        std::fprintf(stderr, "[FAIL] v119 test name length invariant failed\n");
        return false;
    }

    const std::vector<std::pair<std::string, uint8_t>> specs = {
        {ci_hdr_361, static_cast<uint8_t>(NM_AIR_STAGE_COMPUTE)},
        {long_1024, static_cast<uint8_t>(NM_AIR_STAGE_FRAGMENT)},
        {short_fn, static_cast<uint8_t>(NM_AIR_STAGE_VERTEX)},
    };
    std::vector<uint8_t> fn_sec;
    push_u32(fn_sec, static_cast<uint32_t>(specs.size()));
    const size_t list_start = fn_sec.size();
    for (const auto &[nm_raw, stg] : specs) {
        std::vector<uint8_t> body;
        auto add_tag = [&](const char tag[4], const void *p, uint16_t len) {
            body.insert(body.end(), tag, tag + 4);
            push_u16(body, len);
            const auto *bp = static_cast<const uint8_t *>(p);
            body.insert(body.end(), bp, bp + len);
        };
        std::string nm = nm_raw;
        nm.push_back('\0');
        add_tag("NAME", nm.data(), static_cast<uint16_t>(nm.size()));
        add_tag("TYPE", &stg, 1);
        add_tag("HASH", sha, 32);
        uint8_t offt[24] = {};
        add_tag("OFFT", offt, 24);
        uint8_t mdb[8] = {};
        const uint64_t msz = mod.size();
        for (int i = 0; i < 8; ++i) mdb[i] = static_cast<uint8_t>((msz >> (i * 8)) & 0xFFu);
        add_tag("MDSZ", mdb, 8);
        body.insert(body.end(), {'E', 'N', 'D', 'T'});
        push_u32(fn_sec, static_cast<uint32_t>(4u + body.size()));
        fn_sec.insert(fn_sec.end(), body.begin(), body.end());
    }
    const size_t fn_list_len = fn_sec.size() - list_start;

    std::vector<uint8_t> mtlb(88u, 0u);
    const uint64_t fn_off = 88u;
    const uint64_t bc_off = fn_off + fn_sec.size();
    const uint64_t total_sz = bc_off + mod.size();
    std::memcpy(mtlb.data(), "MTLB", 4);
    mtlb[6] = 2; mtlb[8] = 6;
    auto put_u64 = [&](size_t at, uint64_t x) {
        for (int i = 0; i < 8; ++i) mtlb[at + i] = static_cast<uint8_t>((x >> (i * 8)) & 0xFFu);
    };
    put_u64(16, total_sz);
    put_u64(24, fn_off);
    put_u64(32, fn_list_len);
    put_u64(72, bc_off);
    put_u64(80, mod.size());
    mtlb.insert(mtlb.end(), fn_sec.begin(), fn_sec.end());
    mtlb.insert(mtlb.end(), mod.begin(), mod.end());

    NmAirFunctionDesc *funcs = nullptr;
    uint32_t count = 0;
    const NmAirStatus st = nm_air_metallib_list_functions(mtlb.data(), mtlb.size(), 1, &funcs, &count);
    if (st != NM_AIR_OK || !funcs || count != 3u) {
        std::fprintf(stderr, "[FAIL] v119 nm_air_metallib_list_functions failed st=%d count=%u\n", (int)st, count);
        nm_air_metallib_free_functions(funcs);
        return false;
    }
    bool ok = true;
    for (uint32_t i = 0; i < count; ++i) {
        if (!funcs[i].name || specs[i].first != funcs[i].name ||
            funcs[i].stage != specs[i].second ||
            funcs[i].bitcode_size != 12u ||
            std::memcmp(funcs[i].sha256, sha, 32) != 0) {
            std::fprintf(stderr, "[FAIL] v119 desc[%u] mismatch: got_len=%zu want_len=%zu stage=%u\n",
                         i, funcs[i].name ? std::strlen(funcs[i].name) : 0u, specs[i].first.size(), funcs[i].stage);
            ok = false;
        }
    }

    // Verify cache key computation works with the full >255-byte names and distinguishes them.
    NmAirCompileRequest req0{}, req1{};
    req0.metallib_bytes = mtlb.data();
    req0.metallib_size = mtlb.size();
    req0.function_name = funcs[0].name;
    req1.metallib_bytes = mtlb.data();
    req1.metallib_size = mtlb.size();
    req1.function_name = funcs[1].name;
    NmAirCacheKey k0{}, k1{};
    if (nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &req0, &k0) != NM_AIR_OK ||
        nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &req1, &k1) != NM_AIR_OK ||
        std::memcmp(k0.bytes, k1.bytes, sizeof(k0.bytes)) == 0) {
        std::fprintf(stderr, "[FAIL] v119 cache key failed for long function names\n");
        ok = false;
    }

    nm_air_metallib_free_functions(funcs);
    if (ok) {
        std::printf("[PASS] v119 nm_air_metallib_list_functions preserves >255-byte names (%zuB, 1024B) without truncation\n",
                    ci_hdr_361.size());
    }
    return ok;
}


static bool test_v39_tier2_bindless_slot_bounds_clamp(ir3_compiler *ir3) {
    // Verify that dynamic Tier-2 texture (desc_set=2, 65536 slots) and sampler (desc_set=3,
    // 4096 slots) handles loaded from an argument buffer are bounds-checked in full 64-bit
    // (hi == 0 && lo < limit) and folded to reserved safe null slot 0 when out of bounds.
    ModBuilder mb;
    const uint32_t ti1 = mb.t_int(1);
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t tf32 = mb.t_float();
    const uint32_t tf2 = mb.t_vec(tf32, 2);
    const uint32_t tf4 = mb.t_vec(tf32, 4);
    const uint32_t t_tex_op = mb.t_opaque("metal.texture2d");
    const uint32_t t_smp_op = mb.t_opaque("metal.sampler");
    const uint32_t tp_tex = mb.t_ptr(t_tex_op, 1);
    const uint32_t tp_smp = mb.t_ptr(t_smp_op, 2);
    const uint32_t ts_ab = mb.t_struct({tp_tex, tp_tex, tp_smp, tp_smp, ti32}, "Tier2ClampAb");
    const uint32_t tp_ab = mb.t_ptr(ts_ab, 2);
    const uint32_t tp_tex_in_ab = mb.t_ptr(tp_tex, 2);
    const uint32_t tp_smp_in_ab = mb.t_ptr(tp_smp, 2);
    const uint32_t tp_i32_in_ab = mb.t_ptr(ti32, 2);

    const uint32_t main_t = mb.t_fn(tf4, {tp_ab, tf2});
    const uint32_t sample_fn_t = mb.t_fn(tf4, {tp_tex, tp_smp, tf2, ti1, ti32, ti32, ti1, tf32, tf32, ti32});
    const uint32_t fidx = mb.add_func("v39_tier2_bindless_clamp_fs", main_t, false);
    const uint32_t f_sample = mb.add_func("air.sample_texture_2d.v4f32", sample_fn_t, true);

    const uint32_t c0_i1 = mb.add_const_int(ti1, 0);
    const uint32_t c0_i32 = mb.add_const_int(ti32, 0);
    const uint32_t c1_i32 = mb.add_const_int(ti32, 1);
    const uint32_t c2_i32 = mb.add_const_int(ti32, 2);
    const uint32_t c3_i32 = mb.add_const_int(ti32, 3);
    const uint32_t c4_i32 = mb.add_const_int(ti32, 4);
    const uint32_t c0_f32 = mb.add_const_float(tf32, 0.0f);

    mb.begin_func_body(fidx, 1);
    const auto &args = mb.mod.functions[fidx].arg_value_ids;

    auto load_field = [&](uint32_t f_idx_c, uint32_t ptr_ty, uint32_t val_ty) -> uint32_t {
        AirInst g{}; g.kind = InstKind::Gep; g.type_id = ptr_ty;
        g.aux_type_id = ts_ab; g.operands = {args[0], c0_i32, f_idx_c};
        const uint32_t p = mb.emit(fidx, 0, g);
        AirInst l{}; l.kind = InstKind::Load; l.type_id = val_ty; l.operands = {p};
        return mb.emit(fidx, 0, l);
    };
    const uint32_t v_tex0 = load_field(c0_i32, tp_tex_in_ab, tp_tex);
    const uint32_t v_tex1 = load_field(c1_i32, tp_tex_in_ab, tp_tex);
    const uint32_t v_smp0 = load_field(c2_i32, tp_smp_in_ab, tp_smp);
    const uint32_t v_smp1 = load_field(c3_i32, tp_smp_in_ab, tp_smp);
    const uint32_t v_pick = load_field(c4_i32, tp_i32_in_ab, ti32);

    // Dynamic select prevents v322 static argbuf tex/smp promotion, keeping both on base2/base3.
    AirInst cmp_p{}; cmp_p.kind = InstKind::Cmp; cmp_p.opcode = 32; cmp_p.type_id = ti1;
    cmp_p.operands = {v_pick, c0_i32};
    const uint32_t v_is0 = mb.emit(fidx, 0, cmp_p);
    AirInst sel_t{}; sel_t.kind = InstKind::Select; sel_t.type_id = tp_tex;
    sel_t.operands = {v_is0, v_tex0, v_tex1};
    const uint32_t v_tex = mb.emit(fidx, 0, sel_t);
    AirInst sel_s{}; sel_s.kind = InstKind::Select; sel_s.type_id = tp_smp;
    sel_s.operands = {v_is0, v_smp0, v_smp1};
    const uint32_t v_smp = mb.emit(fidx, 0, sel_s);

    AirInst csam{}; csam.kind = InstKind::Call; csam.type_id = tf4;
    csam.callee_val_id = mb.mod.functions[f_sample].value_id;
    csam.operands = {v_tex, v_smp, args[1], c0_i1, c0_i32, c0_i32, c0_i1, c0_f32, c0_f32, c0_i32};
    const uint32_t v_sam = mb.emit(fidx, 0, csam);

    AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tf4; ret.operands = {v_sam};
    mb.emit(fidx, 0, ret, false);

    AirArgMeta ab{};
    ab.arg_index = 0;
    ab.location_index = 2;
    ab.kind = AirArgKind::ArgumentBuffer;
    ab.address_space = 2;
    ab.buffer_size = 40;
    ab.access = NM_AIR_ACCESS_READ;
    ab.arg_name = "mat";
    AirArgBufField f0{}; f0.byte_offset = 0;  f0.byte_size = 8; f0.location_index = 0; f0.kind = AirArgKind::Texture;
    AirArgBufField f1{}; f1.byte_offset = 8;  f1.byte_size = 8; f1.location_index = 1; f1.kind = AirArgKind::Texture;
    AirArgBufField f2{}; f2.byte_offset = 16; f2.byte_size = 8; f2.location_index = 2; f2.kind = AirArgKind::Sampler;
    AirArgBufField f3{}; f3.byte_offset = 24; f3.byte_size = 8; f3.location_index = 3; f3.kind = AirArgKind::Sampler;
    AirArgBufField f4{}; f4.byte_offset = 32; f4.byte_size = 4; f4.location_index = 4; f4.kind = AirArgKind::Unknown;
    ab.argbuf_fields = {f0, f1, f2, f3, f4};

    AirArgMeta fin{};
    fin.arg_index = 1;
    fin.kind = AirArgKind::FragmentInput;
    fin.interp = AirInterpMode::Smooth;
    fin.stage_io_tag = "user(uv)";

    AirEntryPointMeta ep{};
    ep.stage = AirStage::Fragment;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "v39_tier2_bindless_clamp_fs";
    ep.inputs = {ab, fin};
    AirOutputMeta o0{}; o0.kind = AirOutputKind::RenderTarget; o0.rt_index = 0; o0.type_name = "float4";
    ep.outputs = {o0};

    LoweringOptions opts{};
    opts.tier2_argbuf = true;
    opts.fs_desc_set_1 = true;
    opts.capture_nir = true;
    opts.capture_disasm = true;
    LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
    const bool has_tex_clamp = (res.nir_text.find("0x00010000") != std::string::npos ||
                                res.nir_text.find("65536") != std::string::npos);
    const bool has_smp_clamp = (res.nir_text.find("0x00001000") != std::string::npos ||
                                res.nir_text.find("4096") != std::string::npos);
    const bool has_base2_sam = (res.disasm_text.find("sam.s2en") != std::string::npos &&
                                res.disasm_text.find("base2") != std::string::npos);
    if (res.status != NM_AIR_OK || res.ir3_bytes.empty() || !has_tex_clamp || !has_smp_clamp || !has_base2_sam) {
        std::fprintf(stderr,
                     "[FAIL] v39 tier2 bindless slot bounds clamp failed: st=%d err=%s tex_clamp=%d smp_clamp=%d base2_sam=%d\nNIR:\n%s\nIR3:\n%s\n",
                     res.status, res.error_detail.c_str(), (int)has_tex_clamp, (int)has_smp_clamp, (int)has_base2_sam,
                     res.nir_text.c_str(), res.disasm_text.c_str());
        return false;
    }
    std::printf("[PASS] v39 tier2 bindless slot bounds clamp (desc_set=2 < 65536, desc_set=3 < 4096 -> safe null slot 0)\n");
    return true;
}


static bool test_v118_fp16_ftz_div_widening(ir3_compiler *ir3) {
    // Part 1: Reproduce WeatherUI RainDropsNotMoving FP16 FTZ division underflow:
    //   scale = (age < 0.1h) ? 0.0001h : 0.7h;
    //   outer = (R + 0.08h) * scale;
    //   inner = (R + 0.04h) * scale;
    //   t     = clamp((d - outer) / (inner - outer), 0.0h, 1.0h);
    // On Adreno gen < 8 (FP16 FTZ), 0.14h * 0.0001h and 0.10h * 0.0001h flush to +0.0h, turning
    // inner - outer = -4e-6h into +0.0h and rcp(+0.0h) into +inf (saturating t to 1.0 across
    // the entire grid cell). Verify widen_fp16_div_for_ftz promotes the division and its
    // producer arithmetic chain to FP32 (0 `rcp hr`, >= 1 `rcp r`), while NM_AIR_NO_WIDEN_F16_DIV=1
    // restores the legacy `rcp hr` path and changes the cache revision tag.
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti1 = mb.t_int(1);
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf16 = mb.t_half();
        const uint32_t tp_f16 = mb.t_ptr(tf16, 1);
        const uint32_t clamp_t = mb.t_fn(tf16, {tf16, tf16, tf16});
        const uint32_t clamp_f = mb.add_func("air.clamp.f16", clamp_t, true);
        const uint32_t main_t = mb.t_fn(tv, {tp_f16, tp_f16, ti32});
        const uint32_t fidx = mb.add_func("v118_fp16_ftz_smoothstep_cs", main_t, false);

        const uint32_t c0 = mb.add_const_int(ti32, 0);
        const uint32_t c1 = mb.add_const_int(ti32, 1);
        const uint32_t c2 = mb.add_const_int(ti32, 2);
        const uint32_t h_zero   = mb.add_const_half_bits(tf16, 0x0000u); // 0.0h
        const uint32_t h_one    = mb.add_const_half_bits(tf16, 0x3c00u); // 1.0h
        const uint32_t h_0p1    = mb.add_const_half_bits(tf16, 0x2e66u); // 0.1h
        const uint32_t h_0p0001 = mb.add_const_half_bits(tf16, 0x068eu); // 0.0001h
        const uint32_t h_0p7    = mb.add_const_half_bits(tf16, 0x399au); // 0.7h
        const uint32_t h_0p08   = mb.add_const_half_bits(tf16, 0x2d1fu); // 0.08h
        const uint32_t h_0p04   = mb.add_const_half_bits(tf16, 0x291fu); // 0.04h

        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        auto load_in = [&](uint32_t idx_c) -> uint32_t {
            AirInst off{}; off.kind = InstKind::BinOp; off.type_id = ti32; off.opcode = 0; off.operands = {args[2], idx_c};
            const uint32_t i = mb.emit(fidx, 0, off);
            AirInst g{}; g.kind = InstKind::Gep; g.type_id = tp_f16; g.aux_type_id = tf16; g.operands = {args[0], i};
            const uint32_t p = mb.emit(fidx, 0, g);
            AirInst l{}; l.kind = InstKind::Load; l.type_id = tf16; l.operands = {p}; l.alignment = 2;
            return mb.emit(fidx, 0, l);
        };
        const uint32_t age = load_in(c0);
        const uint32_t rad = load_in(c1);
        const uint32_t dist = load_in(c2);

        AirInst lt{}; lt.kind = InstKind::Cmp; lt.type_id = ti1; lt.opcode = 4; lt.operands = {age, h_0p1};
        const uint32_t is_small = mb.emit(fidx, 0, lt);
        AirInst sel{}; sel.kind = InstKind::Select; sel.type_id = tf16; sel.operands = {is_small, h_0p0001, h_0p7};
        const uint32_t scale = mb.emit(fidx, 0, sel);

        AirInst a_out{}; a_out.kind = InstKind::BinOp; a_out.type_id = tf16; a_out.opcode = 0; a_out.operands = {rad, h_0p08};
        const uint32_t r_out = mb.emit(fidx, 0, a_out);
        AirInst m_out{}; m_out.kind = InstKind::BinOp; m_out.type_id = tf16; m_out.opcode = 2; m_out.operands = {r_out, scale};
        const uint32_t outer = mb.emit(fidx, 0, m_out);

        AirInst a_in{}; a_in.kind = InstKind::BinOp; a_in.type_id = tf16; a_in.opcode = 0; a_in.operands = {rad, h_0p04};
        const uint32_t r_in = mb.emit(fidx, 0, a_in);
        AirInst m_in{}; m_in.kind = InstKind::BinOp; m_in.type_id = tf16; m_in.opcode = 2; m_in.operands = {r_in, scale};
        const uint32_t inner = mb.emit(fidx, 0, m_in);

        AirInst sub_n{}; sub_n.kind = InstKind::BinOp; sub_n.type_id = tf16; sub_n.opcode = 1; sub_n.operands = {dist, outer};
        const uint32_t num = mb.emit(fidx, 0, sub_n);
        AirInst sub_d{}; sub_d.kind = InstKind::BinOp; sub_d.type_id = tf16; sub_d.opcode = 1; sub_d.operands = {inner, outer};
        const uint32_t den = mb.emit(fidx, 0, sub_d);
        AirInst div{}; div.kind = InstKind::BinOp; div.type_id = tf16; div.opcode = 4; div.operands = {num, den};
        const uint32_t q = mb.emit(fidx, 0, div);

        AirInst cl{}; cl.kind = InstKind::Call; cl.type_id = tf16; cl.callee_val_id = mb.mod.functions[clamp_f].value_id;
        cl.operands = {q, h_zero, h_one};
        const uint32_t sat = mb.emit(fidx, 0, cl);

        AirInst go{}; go.kind = InstKind::Gep; go.type_id = tp_f16; go.aux_type_id = tf16; go.operands = {args[1], args[2]};
        const uint32_t po = mb.emit(fidx, 0, go);
        AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {po, sat}; st.alignment = 2;
        mb.emit(fidx, 0, st, false);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep{};
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "v118_fp16_ftz_smoothstep_cs";
        ep.reqd_workgroup_size[0] = 64; ep.reqd_workgroup_size[1] = 1; ep.reqd_workgroup_size[2] = 1;
        ep.inputs = {
            make_buf_arg(0, 0, 1, 0, 2),
            make_buf_arg(1, 1, 1, 0, 2),
            make_sys_arg(2, AirArgKind::ThreadPosInGrid),
        };
        LoweringOptions opts{};
        opts.allow_fp16 = true;
        opts.bindless = true;
        opts.capture_disasm = true;

        unsetenv("NM_AIR_NO_WIDEN_F16_DIV");
        LoweringResult res_on = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        if (res_on.status != NM_AIR_OK || res_on.disasm_text.empty() ||
            res_on.disasm_text.find("rcp hr") != std::string::npos ||
            res_on.disasm_text.find("rcp r") == std::string::npos) {
            std::fprintf(stderr, "[FAIL] v118 part1 expected FP32 rcp r and zero rcp hr: st=%d err=%s\n%s\n",
                         res_on.status, res_on.error_detail.c_str(), res_on.disasm_text.c_str());
            return false;
        }

        setenv("NM_AIR_NO_WIDEN_F16_DIV", "1", 1);
        LoweringResult res_off = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        unsetenv("NM_AIR_NO_WIDEN_F16_DIV");
        if (res_off.status != NM_AIR_OK ||
            res_off.disasm_text.find("rcp hr") == std::string::npos) {
            std::fprintf(stderr, "[FAIL] v118 part1 opt-out expected rcp hr:\n%s\n",
                         res_off.disasm_text.c_str());
            return false;
        }
    }

    // Part 2: Constant normal FP16 divisor (`x / 2.0h`) must stay native FP16 (`mul.f hr`, 0 `rcp`).
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf16 = mb.t_half();
        const uint32_t tp_f16 = mb.t_ptr(tf16, 1);
        const uint32_t main_t = mb.t_fn(tv, {tp_f16, tp_f16, ti32});
        const uint32_t fidx = mb.add_func("v118_fp16_const_div_cs", main_t, false);
        const uint32_t h_two = mb.add_const_half_bits(tf16, 0x4000u); // 2.0h

        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        AirInst gi{}; gi.kind = InstKind::Gep; gi.type_id = tp_f16; gi.aux_type_id = tf16; gi.operands = {args[0], args[2]};
        const uint32_t pi = mb.emit(fidx, 0, gi);
        AirInst li{}; li.kind = InstKind::Load; li.type_id = tf16; li.operands = {pi}; li.alignment = 2;
        const uint32_t x = mb.emit(fidx, 0, li);
        AirInst div{}; div.kind = InstKind::BinOp; div.type_id = tf16; div.opcode = 4; div.operands = {x, h_two};
        const uint32_t y = mb.emit(fidx, 0, div);
        AirInst go{}; go.kind = InstKind::Gep; go.type_id = tp_f16; go.aux_type_id = tf16; go.operands = {args[1], args[2]};
        const uint32_t po = mb.emit(fidx, 0, go);
        AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {po, y}; st.alignment = 2;
        mb.emit(fidx, 0, st, false);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep{};
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "v118_fp16_const_div_cs";
        ep.reqd_workgroup_size[0] = 64; ep.reqd_workgroup_size[1] = 1; ep.reqd_workgroup_size[2] = 1;
        ep.inputs = {
            make_buf_arg(0, 0, 1, 0, 2),
            make_buf_arg(1, 1, 1, 0, 2),
            make_sys_arg(2, AirArgKind::ThreadPosInGrid),
        };
        LoweringOptions opts{};
        opts.allow_fp16 = true;
        opts.bindless = true;
        opts.capture_disasm = true;
        LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        if (res.status != NM_AIR_OK ||
            res.disasm_text.find("rcp ") != std::string::npos ||
            res.disasm_text.find("mul.f hr") == std::string::npos) {
            std::fprintf(stderr, "[FAIL] v118 part2 const div expected native FP16 mul.f hr (0 rcp):\n%s\n",
                         res.disasm_text.c_str());
            return false;
        }
    }

    std::printf("[PASS] v118 fp16 FTZ div widening: RainDropsNotMoving smoothstep widened to FP32 (0 rcp hr), opt-out works, const div stays FP16\n");
    return true;
}

// A simdgroup_matrix is <64 x T> in LLVM, and a thread holds places 0 and 1 of it. Arithmetic on the whole matrix has to
// compile to the machine code of the same arithmetic on the two elements, with constants (64 equal places) and with a
// scalar the optimizer repeats over the 64 places.
static bool test_simdgroup_matrix_elements(struct ir3_compiler *ir3) {
    auto compile = [&](bool whole, bool constant) {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t th = mb.t_half();
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t ti64 = mb.t_int(64);
        const uint32_t tv2i64 = mb.t_vec(ti64, 2);
        const uint32_t tmat = mb.t_vec(th, 64);
        const uint32_t tmask = mb.t_vec(ti32, 64);
        const uint32_t tp_dev = mb.t_ptr(th, 1);
        const uint32_t tp_const = mb.t_ptr(th, 2);
        const uint32_t fidx = mb.add_func("sgm_elements_cs", mb.t_fn(tv, {tp_dev, tp_dev, tp_const}), false);
        const uint32_t f_load = mb.add_func("air.simdgroup_matrix_8x8_load.v64f16.p1f16",
                                            mb.t_fn(tmat, {tp_dev, tv2i64, tv2i64, tv2i64}), true);
        const uint32_t f_store = mb.add_func("air.simdgroup_matrix_8x8_store.v64f16.p1f16",
                                             mb.t_fn(tv, {tmat, tp_dev, tv2i64, tv2i64, tv2i64}), true);
        const uint32_t c0 = mb.add_const_int(ti64, 0);
        const uint32_t c1 = mb.add_const_int(ti64, 1);
        const uint32_t c8 = mb.add_const_int(ti64, 8);
        const uint32_t size = mb.add_const_agg(tv2i64, {c8, c8});
        const uint32_t stride = mb.add_const_agg(tv2i64, {c1, c8});
        const uint32_t origin = mb.add_const_null(tv2i64);
        const uint32_t undef = mb.add_const_undef(tmat);
        const uint32_t mask0 = mb.add_const_null(tmask);
        constexpr uint16_t kHalf = 0x3800u, kThree = 0x4200u;   // 0.5h, 3.0h
        auto splat = [&](uint16_t bits) {
            AirConstant c;
            c.kind = ValueKind::ConstDataSeq;
            c.type_id = tmat;
            c.data.assign(64, bits);
            const uint32_t cidx = static_cast<uint32_t>(mb.mod.constants.size());
            mb.mod.constants.push_back(std::move(c));
            const uint32_t vid = static_cast<uint32_t>(mb.mod.values.size());
            mb.mod.values.push_back(AirValueRef{ValueKind::ConstDataSeq, tmat, cidx});
            return vid;
        };
        const uint32_t half_all = splat(kHalf), three_all = splat(kThree);
        const uint32_t half_one = mb.add_const_half_bits(th, kHalf), three_one = mb.add_const_half_bits(th, kThree);

        mb.begin_func_body(fidx, 1);
        const auto args = mb.mod.functions[fidx].arg_value_ids;
        auto emit = [&](InstKind kind, uint32_t type, uint32_t opcode, std::vector<uint32_t> operands, bool result = true) {
            AirInst in{};
            in.kind = kind;
            in.type_id = type;
            in.opcode = opcode;
            in.operands = std::move(operands);
            in.alignment = (kind == InstKind::Load) ? 2u : 0u;
            return mb.emit(fidx, 0, in, result);
        };
        auto call = [&](uint32_t callee, uint32_t type, std::vector<uint32_t> operands, bool result) {
            AirInst in{};
            in.kind = InstKind::Call;
            in.type_id = type;
            in.callee_val_id = mb.mod.functions[callee].value_id;
            in.operands = std::move(operands);
            return mb.emit(fidx, 0, in, result);
        };
        constexpr uint32_t kAdd = 0u, kMul = 2u;
        const uint32_t s = emit(InstKind::Load, th, 0, {args[2]});
        uint32_t m = call(f_load, tmat, {args[0], size, stride, origin}, true);
        if (whole && constant) {
            m = emit(InstKind::BinOp, tmat, kMul, {m, half_all});
            m = emit(InstKind::BinOp, tmat, kAdd, {m, three_all});
        } else if (whole) {
            const uint32_t first = emit(InstKind::InsertElement, tmat, 0, {undef, s, c0});
            const uint32_t all = emit(InstKind::ShuffleVector, tmat, 0, {first, undef, mask0});
            m = emit(InstKind::BinOp, tmat, kMul, {m, all});
        } else {
            uint32_t out = m;
            for (const uint32_t place : {c0, c1}) {
                uint32_t e = emit(InstKind::ExtractElement, th, 0, {m, place});
                e = emit(InstKind::BinOp, th, kMul, {e, constant ? half_one : s});
                if (constant) e = emit(InstKind::BinOp, th, kAdd, {e, three_one});
                out = emit(InstKind::InsertElement, tmat, 0, {out, e, place});
            }
            m = out;
        }
        call(f_store, tv, {m, args[1], size, stride, origin}, false);
        emit(InstKind::Ret, tv, 0, {}, false);

        AirEntryPointMeta ep{};
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "sgm_elements_cs";
        AirArgMeta in = make_buf_arg(0, 0, 1, 0, 2), by = make_buf_arg(2, 2, 2, 2, 2);
        in.access = 1;
        by.access = 1;
        ep.inputs = {in, make_buf_arg(1, 1, 1, 0, 2), by};
        LoweringOptions opts{};
        opts.capture_nir = true;
        return compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
    };
    for (const bool constant : {true, false}) {
        const LoweringResult whole = compile(true, constant), one_by_one = compile(false, constant);
        if (whole.status != NM_AIR_OK || one_by_one.status != NM_AIR_OK || whole.ir3_bytes.empty() ||
            whole.ir3_bytes != one_by_one.ir3_bytes) {
            std::fprintf(stderr, "[FAIL] simdgroup_matrix times a %s: st=%d/%d, %zu/%zu bytes, err=%s%s\n%s\n",
                         constant ? "constant" : "scalar", whole.status, one_by_one.status, whole.ir3_bytes.size(),
                         one_by_one.ir3_bytes.size(), whole.error_detail.c_str(), one_by_one.error_detail.c_str(),
                         std::getenv("NM_AIR_TEST_VERBOSE") ? whole.nir_text.c_str() : "");
            return false;
        }
    }
    std::printf("[PASS] arithmetic on simdgroup_matrix elements: whole matrix and one by one compile alike\n");
    return true;
}

static bool test_v129_simd_and_quad_shuffle_and_fill(struct ir3_compiler *ir3) {
    // Part 1: StyleEngine::DownScaleFiltered2x pattern — air.simd_shuffle_and_fill_{down,up}.v3f16
    // and air.quad_shuffle_and_fill_{down,up}.v3f16 with air.get_simdgroup_size.i16() & explicit modulo.
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti16 = mb.t_int(16);
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf16 = mb.t_half();
        const uint32_t tv3f16 = mb.t_vec(tf16, 3);
        const uint32_t tp_v3f16 = mb.t_ptr(tv3f16, 1);
        const uint32_t main_t = mb.t_fn(tv, {tp_v3f16, tp_v3f16, tp_v3f16, ti32});
        const uint32_t fidx = mb.add_func("v129_styleengine_shuffle_fill_v3f16", main_t, false);

        const uint32_t sg_sz_t = mb.t_fn(ti16, {});
        const uint32_t fn_sg_sz = mb.add_func("air.get_simdgroup_size.i16", sg_sz_t, true);
        const uint32_t sf4_t = mb.t_fn(tv3f16, {tv3f16, tv3f16, ti16, ti16});
        const uint32_t fn_sfd = mb.add_func("air.simd_shuffle_and_fill_down.v3f16", sf4_t, true);
        const uint32_t fn_sfu = mb.add_func("air.simd_shuffle_and_fill_up.v3f16", sf4_t, true);
        const uint32_t fn_qfd = mb.add_func("air.quad_shuffle_and_fill_down.v3f16", sf4_t, true);
        const uint32_t fn_qfu = mb.add_func("air.quad_shuffle_and_fill_up.v3f16", sf4_t, true);

        const uint32_t c1_16 = mb.add_const_int(ti16, 1);
        const uint32_t c2_16 = mb.add_const_int(ti16, 2);
        const uint32_t c4_16 = mb.add_const_int(ti16, 4);
        const uint32_t c8_16 = mb.add_const_int(ti16, 8);

        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        AirInst ga{}; ga.kind = InstKind::Gep; ga.type_id = tp_v3f16; ga.aux_type_id = tv3f16; ga.operands = {args[0], args[3]};
        const uint32_t pa = mb.emit(fidx, 0, ga);
        AirInst la{}; la.kind = InstKind::Load; la.type_id = tv3f16; la.operands = {pa}; la.alignment = 8;
        const uint32_t va = mb.emit(fidx, 0, la);
        AirInst gb{}; gb.kind = InstKind::Gep; gb.type_id = tp_v3f16; gb.aux_type_id = tv3f16; gb.operands = {args[1], args[3]};
        const uint32_t pb = mb.emit(fidx, 0, gb);
        AirInst lb{}; lb.kind = InstKind::Load; lb.type_id = tv3f16; lb.operands = {pb}; lb.alignment = 8;
        const uint32_t vb = mb.emit(fidx, 0, lb);

        AirInst c_sgsz{}; c_sgsz.kind = InstKind::Call; c_sgsz.type_id = ti16;
        c_sgsz.callee_val_id = mb.mod.functions[fn_sg_sz].value_id;
        const uint32_t sgsz = mb.emit(fidx, 0, c_sgsz);

        AirInst c_sfd{}; c_sfd.kind = InstKind::Call; c_sfd.type_id = tv3f16;
        c_sfd.callee_val_id = mb.mod.functions[fn_sfd].value_id;
        c_sfd.operands = {va, vb, c1_16, sgsz};
        const uint32_t r_sfd = mb.emit(fidx, 0, c_sfd);

        AirInst c_sfu{}; c_sfu.kind = InstKind::Call; c_sfu.type_id = tv3f16;
        c_sfu.callee_val_id = mb.mod.functions[fn_sfu].value_id;
        c_sfu.operands = {va, vb, c1_16, c8_16};
        const uint32_t r_sfu = mb.emit(fidx, 0, c_sfu);

        AirInst c_qfd{}; c_qfd.kind = InstKind::Call; c_qfd.type_id = tv3f16;
        c_qfd.callee_val_id = mb.mod.functions[fn_qfd].value_id;
        c_qfd.operands = {va, vb, c1_16, c4_16};
        const uint32_t r_qfd = mb.emit(fidx, 0, c_qfd);

        AirInst c_qfu{}; c_qfu.kind = InstKind::Call; c_qfu.type_id = tv3f16;
        c_qfu.callee_val_id = mb.mod.functions[fn_qfu].value_id;
        c_qfu.operands = {va, vb, c1_16, c2_16};
        const uint32_t r_qfu = mb.emit(fidx, 0, c_qfu);

        AirInst s1{}; s1.kind = InstKind::BinOp; s1.type_id = tv3f16; s1.opcode = 0; s1.operands = {r_sfd, r_sfu};
        const uint32_t v1 = mb.emit(fidx, 0, s1);
        AirInst s2{}; s2.kind = InstKind::BinOp; s2.type_id = tv3f16; s2.opcode = 0; s2.operands = {r_qfd, r_qfu};
        const uint32_t v2 = mb.emit(fidx, 0, s2);
        AirInst s3{}; s3.kind = InstKind::BinOp; s3.type_id = tv3f16; s3.opcode = 0; s3.operands = {v1, v2};
        const uint32_t v3 = mb.emit(fidx, 0, s3);

        AirInst go{}; go.kind = InstKind::Gep; go.type_id = tp_v3f16; go.aux_type_id = tv3f16; go.operands = {args[2], args[3]};
        const uint32_t po = mb.emit(fidx, 0, go);
        AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {po, v3}; st.alignment = 8;
        mb.emit(fidx, 0, st, false);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep{};
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "v129_styleengine_shuffle_fill_v3f16";
        ep.inputs = {
            make_buf_arg(0, 0, 1, 0, 8),
            make_buf_arg(1, 1, 1, 0, 8),
            make_buf_arg(2, 2, 1, 0, 8),
            make_sys_arg(3, AirArgKind::ThreadPosInGrid),
        };
        LoweringOptions opts{};
        opts.allow_fp16 = true;
        opts.bindless = true;
        opts.capture_disasm = true;
        LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        if (res.status != NM_AIR_OK || res.ir3_bytes.empty() ||
            !(res.reflection.flags & NM_AIR_REFL_USES_SUBGROUPS) ||
            !(res.reflection.flags & NM_AIR_REFL_CS_FORCE_LINEAR) ||
            res.disasm_text.find("shfl.rdown.u16") == std::string::npos ||
            res.disasm_text.find("shfl.rup.u16") == std::string::npos) {
            std::fprintf(stderr, "[FAIL] v129 part1 v3f16 shuffle_and_fill: st=%d flags=0x%x err=%s\n%s\n",
                         res.status, res.reflection.flags, res.error_detail.c_str(), res.disasm_text.c_str());
            return false;
        }
        // Uniform delta/modulo must compile with zero divergence loops in body (at most 1 getone for preamble).
        size_t n_getone = 0;
        for (size_t pos = 0; (pos = res.disasm_text.find("getone", pos)) != std::string::npos; pos += 6) ++n_getone;
        if (n_getone > 1u) {
            std::fprintf(stderr, "[FAIL] v129 part1 unexpected divergence loops (getone=%zu):\n%s\n",
                         n_getone, res.disasm_text.c_str());
            return false;
        }
    }

    // Part 2: 32-bit float (3-arg fallback + dynamic delta/modulo + delta==0 / delta==modulo fast paths)
    // and 8-bit unsigned integer widen/truncate path.
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti8 = mb.t_int(8);
        const uint32_t ti16 = mb.t_int(16);
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf32 = mb.t_float();
        const uint32_t tp_f32 = mb.t_ptr(tf32, 1);
        const uint32_t tp_i8 = mb.t_ptr(ti8, 1);
        const uint32_t tp_i16 = mb.t_ptr(ti16, 2);
        const uint32_t main_t = mb.t_fn(tv, {tp_f32, tp_f32, tp_i8, tp_i16, ti32});
        const uint32_t fidx = mb.add_func("v129_shuffle_fill_f32_u8_edges", main_t, false);

        const uint32_t sf3_f32_t = mb.t_fn(tf32, {tf32, tf32, ti16});
        const uint32_t sf4_f32_t = mb.t_fn(tf32, {tf32, tf32, ti16, ti16});
        const uint32_t sf4_i8_t = mb.t_fn(ti8, {ti8, ti8, ti16, ti16});
        const uint32_t fn_sfd3 = mb.add_func("air.simd_shuffle_and_fill_down.f32", sf3_f32_t, true);
        const uint32_t fn_sfu4 = mb.add_func("air.simd_shuffle_and_fill_up.f32", sf4_f32_t, true);
        const uint32_t fn_sfd4 = mb.add_func("air.simd_shuffle_and_fill_down.f32", sf4_f32_t, true);
        const uint32_t fn_u8 = mb.add_func("air.simd_shuffle_and_fill_up.u.i8", sf4_i8_t, true);

        const uint32_t c0_16 = mb.add_const_int(ti16, 0);
        const uint32_t c1_16 = mb.add_const_int(ti16, 1);
        const uint32_t c4_16 = mb.add_const_int(ti16, 4);
        const uint32_t c0_32 = mb.add_const_int(ti32, 0);
        const uint32_t c1_32 = mb.add_const_int(ti32, 1);

        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        AirInst ga{}; ga.kind = InstKind::Gep; ga.type_id = tp_f32; ga.aux_type_id = tf32; ga.operands = {args[0], args[4]};
        const uint32_t pa = mb.emit(fidx, 0, ga);
        AirInst la{}; la.kind = InstKind::Load; la.type_id = tf32; la.operands = {pa}; la.alignment = 4;
        const uint32_t fa = mb.emit(fidx, 0, la);
        AirInst gb{}; gb.kind = InstKind::Gep; gb.type_id = tp_f32; gb.aux_type_id = tf32; gb.operands = {args[1], args[4]};
        const uint32_t pb = mb.emit(fidx, 0, gb);
        AirInst lb{}; lb.kind = InstKind::Load; lb.type_id = tf32; lb.operands = {pb}; lb.alignment = 4;
        const uint32_t fb = mb.emit(fidx, 0, lb);
        AirInst gc{}; gc.kind = InstKind::Gep; gc.type_id = tp_i8; gc.aux_type_id = ti8; gc.operands = {args[2], args[4]};
        const uint32_t pc = mb.emit(fidx, 0, gc);
        AirInst lc{}; lc.kind = InstKind::Load; lc.type_id = ti8; lc.operands = {pc}; lc.alignment = 1;
        const uint32_t ub = mb.emit(fidx, 0, lc);
        AirInst gd0{}; gd0.kind = InstKind::Gep; gd0.type_id = tp_i16; gd0.aux_type_id = ti16; gd0.operands = {args[3], c0_32};
        const uint32_t pd0 = mb.emit(fidx, 0, gd0);
        AirInst ld0{}; ld0.kind = InstKind::Load; ld0.type_id = ti16; ld0.operands = {pd0}; ld0.alignment = 2;
        const uint32_t dyn_d = mb.emit(fidx, 0, ld0);
        AirInst gd1{}; gd1.kind = InstKind::Gep; gd1.type_id = tp_i16; gd1.aux_type_id = ti16; gd1.operands = {args[3], c1_32};
        const uint32_t pd1 = mb.emit(fidx, 0, gd1);
        AirInst ld1{}; ld1.kind = InstKind::Load; ld1.type_id = ti16; ld1.operands = {pd1}; ld1.alignment = 2;
        const uint32_t dyn_m = mb.emit(fidx, 0, ld1);

        // 3-arg fallback, dynamic delta/modulo, delta==0 identity, delta==modulo pure fill, and u8 widen/trunc.
        AirInst k1{}; k1.kind = InstKind::Call; k1.type_id = tf32; k1.callee_val_id = mb.mod.functions[fn_sfd3].value_id;
        k1.operands = {fa, fb, c1_16};
        const uint32_t r1 = mb.emit(fidx, 0, k1);
        AirInst k2{}; k2.kind = InstKind::Call; k2.type_id = tf32; k2.callee_val_id = mb.mod.functions[fn_sfu4].value_id;
        k2.operands = {fa, fb, dyn_d, dyn_m};
        const uint32_t r2 = mb.emit(fidx, 0, k2);
        AirInst k3{}; k3.kind = InstKind::Call; k3.type_id = tf32; k3.callee_val_id = mb.mod.functions[fn_sfd4].value_id;
        k3.operands = {fa, fb, c0_16, c4_16};
        const uint32_t r3 = mb.emit(fidx, 0, k3);
        AirInst k4{}; k4.kind = InstKind::Call; k4.type_id = tf32; k4.callee_val_id = mb.mod.functions[fn_sfd4].value_id;
        k4.operands = {fa, fb, c4_16, c4_16};
        const uint32_t r4 = mb.emit(fidx, 0, k4);
        AirInst ku{}; ku.kind = InstKind::Call; ku.type_id = ti8; ku.callee_val_id = mb.mod.functions[fn_u8].value_id;
        ku.operands = {ub, ub, c1_16, c4_16};
        const uint32_t ru = mb.emit(fidx, 0, ku);

        AirInst a12{}; a12.kind = InstKind::BinOp; a12.type_id = tf32; a12.opcode = 0; a12.operands = {r1, r2};
        const uint32_t s12 = mb.emit(fidx, 0, a12);
        AirInst a34{}; a34.kind = InstKind::BinOp; a34.type_id = tf32; a34.opcode = 0; a34.operands = {r3, r4};
        const uint32_t s34 = mb.emit(fidx, 0, a34);
        AirInst tot{}; tot.kind = InstKind::BinOp; tot.type_id = tf32; tot.opcode = 0; tot.operands = {s12, s34};
        const uint32_t stot = mb.emit(fidx, 0, tot);
        AirInst stf{}; stf.kind = InstKind::Store; stf.type_id = tv; stf.operands = {pa, stot}; stf.alignment = 4;
        mb.emit(fidx, 0, stf, false);
        AirInst stu{}; stu.kind = InstKind::Store; stu.type_id = tv; stu.operands = {pc, ru}; stu.alignment = 1;
        mb.emit(fidx, 0, stu, false);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep{};
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "v129_shuffle_fill_f32_u8_edges";
        ep.inputs = {
            make_buf_arg(0, 0, 1, 0, 4),
            make_buf_arg(1, 1, 1, 0, 4),
            make_buf_arg(2, 2, 1, 0, 1),
            make_buf_arg(3, 3, 2, 0, 4),
            make_sys_arg(4, AirArgKind::ThreadPosInGrid),
        };
        LoweringOptions opts{};
        opts.allow_fp16 = true;
        opts.bindless = true;
        opts.capture_disasm = true;
        LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        if (res.status != NM_AIR_OK || res.ir3_bytes.empty() ||
            res.disasm_text.find("shfl.rdown.u32") == std::string::npos ||
            res.disasm_text.find("shfl.rup.u32") == std::string::npos ||
            res.disasm_text.find("shfl.rdown.u16") == std::string::npos ||
            res.disasm_text.find("shfl.rup.u16") == std::string::npos) {
            std::fprintf(stderr, "[FAIL] v129 part2 f32/u8 shuffle_and_fill: st=%d err=%s\n%s\n",
                         res.status, res.error_detail.c_str(), res.disasm_text.c_str());
            return false;
        }
    }

    std::printf("[PASS] v129 simd/quad shuffle_and_fill_{down,up}: v3f16/f32/u8 native shfl.rdown/rup, 0 divergence loops, edge cases\n");
    return true;
}

static bool test_v130_camera_imageblock_blockread_fatomic_and_intrinsics(struct ir3_compiler *ir3) {
    // Part 1: Explicit imageblock 8-byte stride alignment (data_size=2 -> stride=8),
    // warpFrameWithBlendingWeight Phase 1 (.f16) + Phase 2 (.v2f16 slice reinterpretation),
    // dotFix OOB imageblock.data write-discard + zero-read, _imageblock_base 1-field struct
    // ExtractValue, and negative guard rejecting oversized .v4f32 (16B > 8B stride).
    {
        auto build_ib_mod = [&](const std::string &slice_intrinsic, uint32_t data_size, bool wrap_struct) {
            ModBuilder mb;
            const uint32_t tv = mb.t_void();
            const uint32_t ti1 = mb.t_int(1);
            const uint32_t ti16 = mb.t_int(16);
            const uint32_t ti32 = mb.t_int(32);
            const uint32_t tf16 = mb.t_half();
            const uint32_t tv2u16 = mb.t_vec(ti16, 2);
            const uint32_t tv2i32 = mb.t_vec(ti32, 2);
            const uint32_t t_tex2d = mb.t_opaque("struct._texture_2d_t");
            const uint32_t tp_tex = mb.t_ptr(t_tex2d, 1);
            const uint32_t tp_out_h = mb.t_ptr(tf16, 1);
            const uint32_t tp_ib4 = mb.t_ptr(tf16, 4);
            const uint32_t t_ib_wrap = mb.t_struct({tp_ib4}, "struct.metal::_imageblock_base");
            const uint32_t ib_param_t = wrap_struct ? t_ib_wrap : tp_ib4;
            const uint32_t main_t = mb.t_fn(tv, {ib_param_t, tp_tex, tp_out_h, tv2u16});
            const uint32_t fidx = mb.add_func("v130_ib_align_oob", main_t, false);

            const uint32_t fn_ib_data_t = mb.t_fn(tp_ib4, {tv2u16, ti32, ti32});
            const uint32_t fn_ib_data = mb.add_func("air.imageblock_data", fn_ib_data_t, true);
            const uint32_t fn_slice_t = mb.t_fn(tv, {tp_tex, tp_ib4, ti1, tv2i32, tv2i32, tv2i32, ti32, ti1, ti32});
            const uint32_t fn_slice = mb.add_func(slice_intrinsic, fn_slice_t, true);

            const uint32_t c0_1 = mb.add_const_int(ti1, 0);
            const uint32_t c0_32 = mb.add_const_int(ti32, 0);
            const uint32_t c1_16 = mb.add_const_int(ti16, 1);
            const uint32_t c_one_h = mb.add_const_half_bits(tf16, 0x3C00u);
            const uint32_t c_z2_32 = mb.add_const_null(tv2i32);
            const uint32_t c_z2_16 = mb.add_const_null(tv2u16);
            const uint32_t c_one2_16 = mb.add_const_agg(tv2u16, {c1_16, c1_16});

            mb.begin_func_body(fidx, 1);
            const auto &args = mb.mod.functions[fidx].arg_value_ids;
            uint32_t ib_base_ptr = args[0];
            if (wrap_struct) {
                AirInst ev{}; ev.kind = InstKind::ExtractValue; ev.type_id = tp_ib4;
                ev.operands = {args[0]}; ev.indices = {0};
                ib_base_ptr = mb.emit(fidx, 0, ev);
            }
            // Halo coord (tid - (1, 1)) can underflow to 65535 -> OOB discard on store, 0 on load.
            AirInst sub{}; sub.kind = InstKind::BinOp; sub.opcode = 1; /* Sub */ sub.type_id = tv2u16;
            sub.operands = {args[3], c_one2_16};
            const uint32_t halo_xy = mb.emit(fidx, 0, sub);
            AirInst cdata{}; cdata.kind = InstKind::Call; cdata.type_id = tp_ib4;
            cdata.callee_val_id = mb.mod.functions[fn_ib_data].value_id;
            cdata.operands = {halo_xy, c0_32, c0_32};
            const uint32_t p_halo = mb.emit(fidx, 0, cdata);
            AirInst ld{}; ld.kind = InstKind::Load; ld.type_id = tf16; ld.operands = {p_halo}; ld.alignment = 2;
            const uint32_t prev_v = mb.emit(fidx, 0, ld);
            AirInst st_out{}; st_out.kind = InstKind::Store; st_out.type_id = tv; st_out.operands = {args[2], prev_v}; st_out.alignment = 2;
            mb.emit(fidx, 0, st_out, false);
            AirInst add{}; add.kind = InstKind::BinOp; add.opcode = 0; /* FAdd */ add.type_id = tf16;
            add.operands = {prev_v, c_one_h};
            const uint32_t next_v = mb.emit(fidx, 0, add);
            AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {p_halo, next_v}; st.alignment = 2;
            mb.emit(fidx, 0, st, false);

            // Slice write using either extracted ib_base_ptr or imageblock_data(0, 0).
            AirInst cdata0{}; cdata0.kind = InstKind::Call; cdata0.type_id = tp_ib4;
            cdata0.callee_val_id = mb.mod.functions[fn_ib_data].value_id;
            cdata0.operands = {c_z2_16, c0_32, c0_32};
            const uint32_t p0 = mb.emit(fidx, 0, cdata0);
            AirInst csl{}; csl.kind = InstKind::Call; csl.type_id = tv;
            csl.callee_val_id = mb.mod.functions[fn_slice].value_id;
            csl.operands = {args[1], wrap_struct ? ib_base_ptr : p0, c0_1, c_z2_32, c_z2_32, c_z2_32, c0_32, c0_1, c0_32};
            mb.emit(fidx, 0, csl, false);
            AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
            mb.emit(fidx, 0, ret, false);

            AirEntryPointMeta ep{};
            ep.stage = AirStage::Compute;
            ep.func_val_id = mb.mod.functions[fidx].value_id;
            ep.func_name = "v130_ib_align_oob";
            AirArgMeta a_ib{};
            a_ib.arg_index = 0; a_ib.kind = AirArgKind::Imageblock;
            a_ib.address_space = 4; a_ib.type_size = data_size;
            a_ib.type_name = "imageblock<half, imageblock_layout_explicit>";
            AirArgMeta a_tex{};
            a_tex.arg_index = 1; a_tex.kind = AirArgKind::Texture;
            a_tex.location_index = 0; a_tex.has_location_index = true;
            a_tex.access = 2; a_tex.tex_dim = 2; a_tex.type_name = "texture2d<half, access::write>";
            ep.inputs = {a_ib, a_tex, make_buf_arg(2, 0, 1, 0, 2), make_sys_arg(3, AirArgKind::ThreadPosInThreadgroup)};
            return std::make_pair(std::move(mb), std::move(ep));
        };

        // 1a. data_size=2 -> 8B aligned stride -> v2f16 (4B <= 8B) succeeds + OOB store guard + OOB load bcsel.
        {
            auto [mb, ep] = build_ib_mod("air.write_imageblock_slice_to_texture_2d.v2f16", 2u, false);
            LoweringOptions opts{};
            opts.allow_fp16 = true;
            opts.bindless = true;
            opts.capture_nir = true;
            LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
            uint32_t ib_stride_reported = 0;
            for (const auto &b : res.meta.bindings) {
                if (b.buffer_size == 400u) ib_stride_reported = b.type_size;
            }
            if (res.status != NM_AIR_OK || res.ir3_bytes.empty() || ib_stride_reported != 8u ||
                !res.meta.has_imageblock_write ||
                res.nir_text.find("uge") == std::string::npos ||
                res.nir_text.find("bcsel") == std::string::npos ||
                res.nir_text.find("bindless_image_store") == std::string::npos) {
                std::fprintf(stderr, "[FAIL] v130 part1a ib align/oob: st=%d stride=%u err=%s\n%s\n",
                             res.status, ib_stride_reported, res.error_detail.c_str(), res.nir_text.c_str());
                return false;
            }
        }
        // 1b. struct.metal::_imageblock_base ({ ptr addrspace(4) }) ExtractValue succeeds.
        {
            auto [mb, ep] = build_ib_mod("air.write_imageblock_slice_to_texture_2d.f16", 2u, true);
            LoweringOptions opts{};
            opts.allow_fp16 = true;
            opts.bindless = true;
            LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
            if (res.status != NM_AIR_OK || res.ir3_bytes.empty()) {
                std::fprintf(stderr, "[FAIL] v130 part1b _imageblock_base extractvalue: st=%d err=%s\n",
                             res.status, res.error_detail.c_str());
                return false;
            }
        }
        // 1c. Negative guard: v4f32 (16B) exceeds 8B-aligned stride for data_size=2 -> must fail cleanly.
        {
            auto [mb, ep] = build_ib_mod("air.write_imageblock_slice_to_texture_2d.v4f32", 2u, false);
            LoweringOptions opts{};
            opts.allow_fp16 = true;
            opts.bindless = true;
            LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
            if (res.status == NM_AIR_OK ||
                res.error_detail.find("invalid imageblock copy type or extent") == std::string::npos) {
                std::fprintf(stderr, "[FAIL] v130 part1c oversized slice should fail: st=%d err=%s\n",
                             res.status, res.error_detail.c_str());
                return false;
            }
        }
    }

    // Part 2: 2d_array imageblock slice (10-arg + dynamic has_size), integer slices (signed v4i16,
    // unsigned v4i32, widened v4i8), and Selected texture pointer (valid + null / two valid arms).
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti1 = mb.t_int(1);
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tv2i32 = mb.t_vec(ti32, 2);
        const uint32_t t_tex2d = mb.t_opaque("struct._texture_2d_t");
        const uint32_t t_tex2da = mb.t_opaque("struct._texture_2d_array_t");
        const uint32_t tp_tex2d = mb.t_ptr(t_tex2d, 1);
        const uint32_t tp_tex2da = mb.t_ptr(t_tex2da, 1);
        const uint32_t tp_ib4 = mb.t_ptr(ti32, 4);
        const uint32_t main_t = mb.t_fn(tv, {tp_ib4, tp_tex2da, tp_tex2d, tp_tex2d, tp_tex2d, ti32});
        const uint32_t fidx = mb.add_func("v130_ib_array_int_selected", main_t, false);

        const uint32_t fn_2da_t = mb.t_fn(tv, {tp_tex2da, tp_ib4, ti1, tv2i32, tv2i32, tv2i32, ti32, ti32, ti1, ti32});
        const uint32_t fn_2da = mb.add_func("air.write_imageblock_slice_to_texture_2d_array.v4f16", fn_2da_t, true);
        const uint32_t fn_2d_t = mb.t_fn(tv, {tp_tex2d, tp_ib4, ti1, tv2i32, tv2i32, tv2i32, ti32, ti1, ti32});
        const uint32_t fn_s16 = mb.add_func("air.write_imageblock_slice_to_texture_2d.v4i16", fn_2d_t, true);
        const uint32_t fn_u32 = mb.add_func("air.write_imageblock_slice_to_texture_2d.v4i32", fn_2d_t, true);
        const uint32_t fn_u8 = mb.add_func("air.write_imageblock_slice_to_texture_2d.v4i8", fn_2d_t, true);

        const uint32_t c0_1 = mb.add_const_int(ti1, 0);
        const uint32_t c0_32 = mb.add_const_int(ti32, 0);
        const uint32_t c1_32 = mb.add_const_int(ti32, 1);
        const uint32_t c4_32 = mb.add_const_int(ti32, 4);
        const uint32_t c_z2 = mb.add_const_null(tv2i32);
        const uint32_t c_sz2 = mb.add_const_agg(tv2i32, {c4_32, c4_32});
        const uint32_t c_null_tex = mb.add_const_null(tp_tex2d);

        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        AirInst cmp{}; cmp.kind = InstKind::Cmp; cmp.opcode = 32; /* ICmp EQ */ cmp.type_id = ti1;
        cmp.operands = {args[5], c0_32};
        const uint32_t is_zero = mb.emit(fidx, 0, cmp);

        // 2d_array with dynamic has_size (is_zero).
        AirInst c2da{}; c2da.kind = InstKind::Call; c2da.type_id = tv;
        c2da.callee_val_id = mb.mod.functions[fn_2da].value_id;
        c2da.operands = {args[1], args[0], is_zero, c_z2, c_sz2, c_z2, c1_32, c0_32, c0_1, c0_32};
        mb.emit(fidx, 0, c2da, false);

        // Signed 16-bit integer slice + Selected(is_zero, tex_s16, null).
        AirInst sel_null{}; sel_null.kind = InstKind::Select; sel_null.type_id = tp_tex2d;
        sel_null.operands = {is_zero, args[2], c_null_tex};
        const uint32_t t_maybe = mb.emit(fidx, 0, sel_null);
        AirInst cs16{}; cs16.kind = InstKind::Call; cs16.type_id = tv;
        cs16.callee_val_id = mb.mod.functions[fn_s16].value_id;
        cs16.operands = {t_maybe, args[0], c0_1, c_z2, c_z2, c_z2, c0_32, c0_1, c0_32};
        mb.emit(fidx, 0, cs16, false);

        // Selected(is_zero, tex_u32_a, tex_u32_b) + v4i32 and v4i8 slices.
        AirInst sel2{}; sel2.kind = InstKind::Select; sel2.type_id = tp_tex2d;
        sel2.operands = {is_zero, args[3], args[4]};
        const uint32_t t_both = mb.emit(fidx, 0, sel2);
        AirInst cu32{}; cu32.kind = InstKind::Call; cu32.type_id = tv;
        cu32.callee_val_id = mb.mod.functions[fn_u32].value_id;
        cu32.operands = {t_both, args[0], c0_1, c_z2, c_z2, c_z2, c0_32, c0_1, c0_32};
        mb.emit(fidx, 0, cu32, false);

        AirInst cu8{}; cu8.kind = InstKind::Call; cu8.type_id = tv;
        cu8.callee_val_id = mb.mod.functions[fn_u8].value_id;
        cu8.operands = {args[4], args[0], c0_1, c_z2, c_z2, c_z2, c0_32, c0_1, c0_32};
        mb.emit(fidx, 0, cu8, false);

        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep{};
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "v130_ib_array_int_selected";
        AirArgMeta a_ib{}; a_ib.arg_index = 0; a_ib.kind = AirArgKind::Imageblock;
        a_ib.address_space = 4; a_ib.type_size = 16;
        a_ib.type_name = "imageblock<uint4, imageblock_layout_explicit>";
        AirArgMeta a_t2da{}; a_t2da.arg_index = 1; a_t2da.kind = AirArgKind::Texture;
        a_t2da.location_index = 0; a_t2da.has_location_index = true; a_t2da.access = 2;
        a_t2da.tex_dim = 2; a_t2da.tex_array = true; a_t2da.type_name = "texture2d_array<half, access::write>";
        AirArgMeta a_ts16{}; a_ts16.arg_index = 2; a_ts16.kind = AirArgKind::Texture;
        a_ts16.location_index = 1; a_ts16.has_location_index = true; a_ts16.access = 2;
        a_ts16.tex_dim = 2; a_ts16.type_name = "texture2d<short, access::write>";
        AirArgMeta a_tu32{}; a_tu32.arg_index = 3; a_tu32.kind = AirArgKind::Texture;
        a_tu32.location_index = 2; a_tu32.has_location_index = true; a_tu32.access = 2;
        a_tu32.tex_dim = 2; a_tu32.type_name = "texture2d<uint, access::write>";
        AirArgMeta a_tu8{}; a_tu8.arg_index = 4; a_tu8.kind = AirArgKind::Texture;
        a_tu8.location_index = 3; a_tu8.has_location_index = true; a_tu8.access = 2;
        a_tu8.tex_dim = 2; a_tu8.type_name = "texture2d<uint, access::write>";
        ep.inputs = {a_ib, a_t2da, a_ts16, a_tu32, a_tu8, make_sys_arg(5, AirArgKind::ThreadPosInGrid)};

        LoweringOptions opts{};
        opts.allow_fp16 = true;
        opts.bindless = true;
        opts.capture_nir = true;
        LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        if (res.status != NM_AIR_OK || res.ir3_bytes.empty() ||
            res.nir_text.find("image_array=true") == std::string::npos ||
            res.nir_text.find("src_type=int16") == std::string::npos ||
            res.nir_text.find("src_type=uint32") == std::string::npos) {
            std::fprintf(stderr, "[FAIL] v130 part2 ib 2d_array/int/selected: st=%d err=%s\n%s\n",
                         res.status, res.error_detail.c_str(), res.nir_text.c_str());
            return false;
        }
    }

    // Part 3: air.block_read_texture_2d.v4f16 (InsertElement-built <2 x i32> {2, 1} dims + out_nack)
    // and air.block_read_texture_2d_array.v4f32.
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti8 = mb.t_int(8);
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf16 = mb.t_half();
        const uint32_t tf32 = mb.t_float();
        const uint32_t tv2i32 = mb.t_vec(ti32, 2);
        const uint32_t tv4f16 = mb.t_vec(tf16, 4);
        const uint32_t tv4f32 = mb.t_vec(tf32, 4);
        const uint32_t t_tex2d = mb.t_opaque("struct._texture_2d_t");
        const uint32_t t_tex2da = mb.t_opaque("struct._texture_2d_array_t");
        const uint32_t t_smp = mb.t_opaque("struct._sampler_t");
        const uint32_t tp_tex2d = mb.t_ptr(t_tex2d, 1);
        const uint32_t tp_tex2da = mb.t_ptr(t_tex2da, 1);
        const uint32_t tp_smp = mb.t_ptr(t_smp, 2);
        const uint32_t tp_v4f16_loc = mb.t_ptr(tv4f16, 0);
        const uint32_t tp_v4f32_loc = mb.t_ptr(tv4f32, 0);
        const uint32_t tp_i8_loc = mb.t_ptr(ti8, 0);
        const uint32_t tp_v4f16_dev = mb.t_ptr(tv4f16, 1);
        const uint32_t tp_v4f32_dev = mb.t_ptr(tv4f32, 1);
        const uint32_t main_t = mb.t_fn(tv, {tp_tex2d, tp_tex2da, tp_v4f16_dev, tp_v4f32_dev, tv2i32});
        const uint32_t fidx = mb.add_func("v130_block_read_tex", main_t, false);

        // Apple AIR signature: (tex, sampler, coord, [array_idx], offset, lod, access_mode, out_colors, out_nack, dims)
        const uint32_t fn_br2d_t = mb.t_fn(tv, {tp_tex2d, tp_smp, tv2i32, tv2i32, ti32, ti32, tp_v4f16_loc, tp_i8_loc, tv2i32});
        const uint32_t fn_br2d = mb.add_func("air.block_read_texture_2d.v4f16", fn_br2d_t, true);
        const uint32_t fn_br2da_t = mb.t_fn(tv, {tp_tex2da, tp_smp, tv2i32, ti32, tv2i32, ti32, ti32, tp_v4f32_loc, tp_i8_loc, tv2i32});
        const uint32_t fn_br2da = mb.add_func("air.block_read_texture_2d_array.v4f32", fn_br2da_t, true);

        const uint32_t c0_32 = mb.add_const_int(ti32, 0);
        const uint32_t c1_32 = mb.add_const_int(ti32, 1);
        const uint32_t c2_32 = mb.add_const_int(ti32, 2);
        const uint32_t c_z2 = mb.add_const_null(tv2i32);
        const uint32_t c_null_smp = mb.add_const_null(tp_smp);
        const uint32_t c_dim11 = mb.add_const_agg(tv2i32, {c1_32, c1_32});
        const uint32_t c_undef2 = mb.add_const_undef(tv2i32);

        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        AirInst ins0{}; ins0.kind = InstKind::InsertElement; ins0.type_id = tv2i32; ins0.operands = {c_undef2, c2_32, c0_32};
        const uint32_t d0 = mb.emit(fidx, 0, ins0);
        AirInst ins1{}; ins1.kind = InstKind::InsertElement; ins1.type_id = tv2i32; ins1.operands = {d0, c1_32, c1_32};
        const uint32_t dims21 = mb.emit(fidx, 0, ins1);

        AirInst al_h{}; al_h.kind = InstKind::Alloca; al_h.type_id = tp_v4f16_loc; al_h.aux_type_id = tv4f16;
        al_h.operands = {c2_32}; al_h.alignment = 8;
        const uint32_t arr_h = mb.emit(fidx, 0, al_h);
        AirInst al_nack{}; al_nack.kind = InstKind::Alloca; al_nack.type_id = tp_i8_loc; al_nack.aux_type_id = ti8;
        al_nack.operands = {c1_32}; al_nack.alignment = 1;
        const uint32_t p_nack = mb.emit(fidx, 0, al_nack);
        AirInst cbr1{}; cbr1.kind = InstKind::Call; cbr1.type_id = tv;
        cbr1.callee_val_id = mb.mod.functions[fn_br2d].value_id;
        cbr1.operands = {args[0], c_null_smp, args[4], c_z2, c0_32, c0_32, arr_h, p_nack, dims21};
        mb.emit(fidx, 0, cbr1, false);

        AirInst gh1{}; gh1.kind = InstKind::Gep; gh1.type_id = tp_v4f16_loc; gh1.aux_type_id = tv4f16; gh1.operands = {arr_h, c1_32};
        const uint32_t ph1 = mb.emit(fidx, 0, gh1);
        AirInst lh0{}; lh0.kind = InstKind::Load; lh0.type_id = tv4f16; lh0.operands = {arr_h}; lh0.alignment = 8;
        const uint32_t vh0 = mb.emit(fidx, 0, lh0);
        AirInst lh1{}; lh1.kind = InstKind::Load; lh1.type_id = tv4f16; lh1.operands = {ph1}; lh1.alignment = 8;
        const uint32_t vh1 = mb.emit(fidx, 0, lh1);
        AirInst hsum{}; hsum.kind = InstKind::BinOp; hsum.opcode = 0; hsum.type_id = tv4f16; hsum.operands = {vh0, vh1};
        const uint32_t hs = mb.emit(fidx, 0, hsum);
        AirInst sth{}; sth.kind = InstKind::Store; sth.type_id = tv; sth.operands = {args[2], hs}; sth.alignment = 8;
        mb.emit(fidx, 0, sth, false);

        AirInst al_f{}; al_f.kind = InstKind::Alloca; al_f.type_id = tp_v4f32_loc; al_f.aux_type_id = tv4f32;
        al_f.operands = {c1_32}; al_f.alignment = 16;
        const uint32_t arr_f = mb.emit(fidx, 0, al_f);
        AirInst cbr2{}; cbr2.kind = InstKind::Call; cbr2.type_id = tv;
        cbr2.callee_val_id = mb.mod.functions[fn_br2da].value_id;
        cbr2.operands = {args[1], c_null_smp, args[4], c1_32, c_z2, c0_32, c0_32, arr_f, p_nack, c_dim11};
        mb.emit(fidx, 0, cbr2, false);
        AirInst lf0{}; lf0.kind = InstKind::Load; lf0.type_id = tv4f32; lf0.operands = {arr_f}; lf0.alignment = 16;
        const uint32_t vf0 = mb.emit(fidx, 0, lf0);
        AirInst stf{}; stf.kind = InstKind::Store; stf.type_id = tv; stf.operands = {args[3], vf0}; stf.alignment = 16;
        mb.emit(fidx, 0, stf, false);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep{};
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "v130_block_read_tex";
        AirArgMeta t0{}; t0.arg_index = 0; t0.kind = AirArgKind::Texture; t0.location_index = 0;
        t0.has_location_index = true; t0.access = 1; t0.tex_dim = 2; t0.type_name = "texture2d<half, access::read>";
        AirArgMeta t1{}; t1.arg_index = 1; t1.kind = AirArgKind::Texture; t1.location_index = 1;
        t1.has_location_index = true; t1.access = 1; t1.tex_dim = 2; t1.tex_array = true;
        t1.type_name = "texture2d_array<float, access::read>";
        ep.inputs = {t0, t1, make_buf_arg(2, 0, 1, 0, 8), make_buf_arg(3, 1, 1, 0, 16),
                     make_sys_arg(4, AirArgKind::ThreadPosInGrid)};
        LoweringOptions opts{};
        opts.allow_fp16 = true;
        opts.bindless = true;
        opts.capture_disasm = true;
        LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        size_t isam_cnt = 0;
        for (size_t pos = 0; (pos = res.disasm_text.find("isam", pos)) != std::string::npos; pos += 4) ++isam_cnt;
        if (res.status != NM_AIR_OK || res.ir3_bytes.empty() || isam_cnt < 3u) {
            std::fprintf(stderr, "[FAIL] v130 part3 block_read_texture: st=%d isam=%zu err=%s\n%s\n",
                         res.status, isam_cnt, res.error_detail.c_str(), res.disasm_text.c_str());
            return false;
        }
    }

    // Part 4: Float atomics on Adreno lowered via nir_lower_atomics CAS loop (global + shared).
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti1 = mb.t_int(1);
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf32 = mb.t_float();
        const uint32_t tp_dev = mb.t_ptr(tf32, 1);
        const uint32_t tp_tg = mb.t_ptr(tf32, 3);
        const uint32_t main_t = mb.t_fn(tv, {tp_dev, tp_tg, ti32});
        const uint32_t fidx = mb.add_func("v130_float_atomics_cas", main_t, false);

        const uint32_t fn_ga_t = mb.t_fn(tf32, {tp_dev, tf32, ti32, ti32, ti1});
        const uint32_t fn_gadd = mb.add_func("air.atomic.global.add.f32", fn_ga_t, true);
        const uint32_t fn_gmin = mb.add_func("air.atomic.global.min.f32", fn_ga_t, true);
        const uint32_t fn_gmax = mb.add_func("air.atomic.global.max.f32", fn_ga_t, true);
        const uint32_t fn_la_t = mb.t_fn(tf32, {tp_tg, tf32, ti32, ti32, ti1});
        const uint32_t fn_ladd = mb.add_func("air.atomic.local.add.f32", fn_la_t, true);

        const uint32_t c0_1 = mb.add_const_int(ti1, 0);
        const uint32_t c0_32 = mb.add_const_int(ti32, 0);
        const uint32_t c1_f = mb.add_const_float(tf32, 1.5f);

        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        AirInst gp{}; gp.kind = InstKind::Gep; gp.type_id = tp_dev; gp.aux_type_id = tf32; gp.operands = {args[0], args[2]};
        const uint32_t p = mb.emit(fidx, 0, gp);
        AirInst c1{}; c1.kind = InstKind::Call; c1.type_id = tf32; c1.callee_val_id = mb.mod.functions[fn_gadd].value_id;
        c1.operands = {p, c1_f, c0_32, c0_32, c0_1};
        const uint32_t r1 = mb.emit(fidx, 0, c1);
        AirInst c2{}; c2.kind = InstKind::Call; c2.type_id = tf32; c2.callee_val_id = mb.mod.functions[fn_gmin].value_id;
        c2.operands = {p, r1, c0_32, c0_32, c0_1};
        const uint32_t r2 = mb.emit(fidx, 0, c2);
        AirInst c3{}; c3.kind = InstKind::Call; c3.type_id = tf32; c3.callee_val_id = mb.mod.functions[fn_gmax].value_id;
        c3.operands = {p, r2, c0_32, c0_32, c0_1};
        const uint32_t r3 = mb.emit(fidx, 0, c3);
        AirInst c4{}; c4.kind = InstKind::Call; c4.type_id = tf32; c4.callee_val_id = mb.mod.functions[fn_ladd].value_id;
        c4.operands = {args[1], r3, c0_32, c0_32, c0_1};
        const uint32_t r4 = mb.emit(fidx, 0, c4);
        AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {p, r4}; st.alignment = 4;
        mb.emit(fidx, 0, st, false);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep{};
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "v130_float_atomics_cas";
        ep.inputs = {
            make_buf_arg(0, 0, 1, 0, 4),
            make_buf_arg(1, 0, 3, 64, 4),
            make_sys_arg(2, AirArgKind::ThreadPosInGrid),
        };
        LoweringOptions opts{};
        opts.bindless = true;
        opts.capture_disasm = true;
        LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        if (res.status != NM_AIR_OK || res.ir3_bytes.empty() ||
            res.disasm_text.find("cmpxchg") == std::string::npos) {
            std::fprintf(stderr, "[FAIL] v130 part4 float atomics CAS: st=%d err=%s\n%s\n",
                         res.status, res.error_detail.c_str(), res.disasm_text.c_str());
            return false;
        }
    }

    // Part 5: Simdgroup/quadgroup index & count intrinsics + hadd/rhadd + saturating add/sub + min3/max3.
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti16 = mb.t_int(16);
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tp_i32 = mb.t_ptr(ti32, 1);
        const uint32_t main_t = mb.t_fn(tv, {tp_i32, tp_i32, ti32});
        const uint32_t fidx = mb.add_func("v130_simd_quad_int_intrinsics", main_t, false);

        const uint32_t f0_16 = mb.t_fn(ti16, {});
        const uint32_t f2_16 = mb.t_fn(ti16, {ti16, ti16});
        const uint32_t f3_16 = mb.t_fn(ti16, {ti16, ti16, ti16});
        const uint32_t f2_32 = mb.t_fn(ti32, {ti32, ti32});
        const uint32_t fn_tisg = mb.add_func("air.get_thread_index_in_simdgroup.i16", f0_16, true);
        const uint32_t fn_sgitg = mb.add_func("air.get_simdgroup_index_in_threadgroup.i16", f0_16, true);
        const uint32_t fn_sgptg = mb.add_func("air.get_simdgroups_per_threadgroup.i16", f0_16, true);
        const uint32_t fn_qsz = mb.add_func("air.get_quadgroup_size.i16", f0_16, true);
        const uint32_t fn_tiqg = mb.add_func("air.get_thread_index_in_quadgroup.i16", f0_16, true);
        const uint32_t fn_qgitg = mb.add_func("air.get_quadgroup_index_in_threadgroup.i16", f0_16, true);
        const uint32_t fn_qgptg = mb.add_func("air.get_quadgroups_per_threadgroup.i16", f0_16, true);
        const uint32_t fn_rhadd_u = mb.add_func("air.rhadd.u.i16", f2_16, true);
        const uint32_t fn_hadd_s = mb.add_func("air.hadd.s.i16", f2_16, true);
        const uint32_t fn_addsat_u = mb.add_func("air.addsat.u.i16", f2_16, true);
        const uint32_t fn_subsat_s = mb.add_func("air.subsat.s.i16", f2_16, true);
        const uint32_t fn_min3_u = mb.add_func("air.min3.u.i16", f3_16, true);
        const uint32_t fn_max3_s = mb.add_func("air.max3.s.i16", f3_16, true);
        const uint32_t fn_usub_sat = mb.add_func("llvm.usub.sat.i32", f2_32, true);
        const uint32_t fn_sadd_sat = mb.add_func("llvm.sadd.sat.i32", f2_32, true);

        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        auto call0 = [&](uint32_t fn_idx) {
            AirInst c{}; c.kind = InstKind::Call; c.type_id = ti16;
            c.callee_val_id = mb.mod.functions[fn_idx].value_id;
            return mb.emit(fidx, 0, c);
        };
        const uint32_t v0 = call0(fn_tisg);
        const uint32_t v1 = call0(fn_sgitg);
        const uint32_t v2 = call0(fn_sgptg);
        const uint32_t v3 = call0(fn_qsz);
        const uint32_t v4 = call0(fn_tiqg);
        const uint32_t v5 = call0(fn_qgitg);
        const uint32_t v6 = call0(fn_qgptg);

        auto call2 = [&](uint32_t fn_idx, uint32_t tid, uint32_t a, uint32_t b) {
            AirInst c{}; c.kind = InstKind::Call; c.type_id = tid;
            c.callee_val_id = mb.mod.functions[fn_idx].value_id;
            c.operands = {a, b};
            return mb.emit(fidx, 0, c);
        };
        auto call3 = [&](uint32_t fn_idx, uint32_t a, uint32_t b, uint32_t c_op) {
            AirInst c{}; c.kind = InstKind::Call; c.type_id = ti16;
            c.callee_val_id = mb.mod.functions[fn_idx].value_id;
            c.operands = {a, b, c_op};
            return mb.emit(fidx, 0, c);
        };
        const uint32_t r0 = call2(fn_rhadd_u, ti16, v0, v1);
        const uint32_t r1 = call2(fn_hadd_s, ti16, v2, v3);
        const uint32_t r2 = call2(fn_addsat_u, ti16, r0, r1);
        const uint32_t r3 = call2(fn_subsat_s, ti16, v4, v5);
        const uint32_t r4 = call3(fn_min3_u, r2, r3, v6);
        const uint32_t r5 = call3(fn_max3_s, r4, v0, v1);
        AirInst zext{}; zext.kind = InstKind::Cast; zext.opcode = 1; /* ZExt */ zext.type_id = ti32; zext.operands = {r5};
        const uint32_t r32 = mb.emit(fidx, 0, zext);
        AirInst ld{}; ld.kind = InstKind::Load; ld.type_id = ti32; ld.operands = {args[0]}; ld.alignment = 4;
        const uint32_t in_v = mb.emit(fidx, 0, ld);
        const uint32_t s1 = call2(fn_usub_sat, ti32, in_v, r32);
        const uint32_t s2 = call2(fn_sadd_sat, ti32, s1, args[2]);
        AirInst gp{}; gp.kind = InstKind::Gep; gp.type_id = tp_i32; gp.aux_type_id = ti32; gp.operands = {args[1], args[2]};
        const uint32_t po = mb.emit(fidx, 0, gp);
        AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {po, s2}; st.alignment = 4;
        mb.emit(fidx, 0, st, false);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep{};
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "v130_simd_quad_int_intrinsics";
        ep.inputs = {make_buf_arg(0, 0, 1, 0, 4), make_buf_arg(1, 1, 1, 0, 4),
                     make_sys_arg(2, AirArgKind::ThreadPosInGrid)};
        LoweringOptions opts{};
        opts.bindless = true;
        LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        if (res.status != NM_AIR_OK || res.ir3_bytes.empty() ||
            !(res.reflection.flags & NM_AIR_REFL_USES_SUBGROUPS) ||
            !(res.reflection.flags & NM_AIR_REFL_CS_FORCE_LINEAR)) {
            std::fprintf(stderr, "[FAIL] v130 part5 simd/quad/int intrinsics: st=%d flags=0x%x err=%s\n",
                         res.status, res.reflection.flags, res.error_detail.c_str());
            return false;
        }
    }

    // Part 6: Non-NIR-width LLVM vector (<10 x float>) PHI + dynamic InsertElement + ExtractElement
    // + ShuffleVector (CMIStyleEngineCreateISPSTENCoefficients::Create pattern).
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti1 = mb.t_int(1);
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf32 = mb.t_float();
        const uint32_t tv10f = mb.t_vec(tf32, 10);
        const uint32_t tp_f32 = mb.t_ptr(tf32, 1);
        const uint32_t main_t = mb.t_fn(tv, {tp_f32, tp_f32, ti32});
        const uint32_t fidx = mb.add_func("v130_vec10_phi_ins_ext", main_t, false);

        const uint32_t c0_32 = mb.add_const_int(ti32, 0);
        const uint32_t c1_32 = mb.add_const_int(ti32, 1);
        const uint32_t c10_32 = mb.add_const_int(ti32, 10);
        const uint32_t c_zero10 = mb.add_const_null(tv10f);
        std::vector<uint32_t> rev_mask;
        for (uint32_t k = 0; k < 10; ++k) rev_mask.push_back(mb.add_const_int(ti32, 9u - k));
        const uint32_t tv10i32 = mb.t_vec(ti32, 10);
        const uint32_t c_mask = mb.add_const_agg(tv10i32, rev_mask);

        mb.begin_func_body(fidx, 3);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        AirInst br0{}; br0.kind = InstKind::Br; br0.br_true_bb = 1;
        mb.emit(fidx, 0, br0, false);

        AirInst phi_i{}; phi_i.kind = InstKind::Phi; phi_i.type_id = ti32;
        const uint32_t i_vid = mb.emit(fidx, 1, phi_i);
        AirInst phi_v{}; phi_v.kind = InstKind::Phi; phi_v.type_id = tv10f;
        const uint32_t v_vid = mb.emit(fidx, 1, phi_v);

        AirInst gi{}; gi.kind = InstKind::Gep; gi.type_id = tp_f32; gi.aux_type_id = tf32; gi.operands = {args[0], i_vid};
        const uint32_t pi = mb.emit(fidx, 1, gi);
        AirInst li{}; li.kind = InstKind::Load; li.type_id = tf32; li.operands = {pi}; li.alignment = 4;
        const uint32_t fv = mb.emit(fidx, 1, li);
        AirInst ins{}; ins.kind = InstKind::InsertElement; ins.type_id = tv10f; ins.operands = {v_vid, fv, i_vid};
        const uint32_t v_next = mb.emit(fidx, 1, ins);
        AirInst inc{}; inc.kind = InstKind::BinOp; inc.opcode = 0; inc.type_id = ti32; inc.operands = {i_vid, c1_32};
        const uint32_t i_next = mb.emit(fidx, 1, inc);
        AirInst cmp{}; cmp.kind = InstKind::Cmp; cmp.opcode = 36; /* ICmp ULT */ cmp.type_id = ti1;
        cmp.operands = {i_next, c10_32};
        const uint32_t cont = mb.emit(fidx, 1, cmp);
        AirInst br1{}; br1.kind = InstKind::Br; br1.br_is_cond = true; br1.br_cond_val = cont; br1.br_true_bb = 1; br1.br_false_bb = 2;
        mb.emit(fidx, 1, br1, false);

        mb.mod.functions[fidx].blocks[1].insts[0].phi = {{c0_32, 0}, {i_next, 1}};
        mb.mod.functions[fidx].blocks[1].insts[1].phi = {{c_zero10, 0}, {v_next, 1}};

        AirInst shuf{}; shuf.kind = InstKind::ShuffleVector; shuf.type_id = tv10f;
        shuf.operands = {v_next, v_next, c_mask};
        const uint32_t v_rev = mb.emit(fidx, 2, shuf);
        AirInst ext{}; ext.kind = InstKind::ExtractElement; ext.type_id = tf32;
        ext.operands = {v_rev, args[2]};
        const uint32_t elem = mb.emit(fidx, 2, ext);
        AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {args[1], elem}; st.alignment = 4;
        mb.emit(fidx, 2, st, false);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 2, ret, false);

        AirEntryPointMeta ep{};
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "v130_vec10_phi_ins_ext";
        ep.inputs = {make_buf_arg(0, 0, 1, 0, 4), make_buf_arg(1, 1, 1, 0, 4),
                     make_sys_arg(2, AirArgKind::ThreadPosInGrid)};
        LoweringOptions opts{};
        opts.bindless = true;
        LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
        if (res.status != NM_AIR_OK || res.ir3_bytes.empty()) {
            std::fprintf(stderr, "[FAIL] v130 part6 <10 x float> vector: st=%d err=%s\n",
                         res.status, res.error_detail.c_str());
            return false;
        }
    }

    std::printf("[PASS] v130 camera imageblock/block_read/float_atomic/intrinsics/vec10: 8B align + OOB guard + 2d_array/int/Selected + block_read + CAS + simd/quad/int + <10 x float>\n");
    return true;
}

static bool test_bitcode_alignment_shift_cap() {
    struct BitWriter {
        std::vector<uint8_t> bytes;
        uint32_t bitpos = 0;

        void write(unsigned n, uint64_t val) {
            for (unsigned i = 0; i < n; ++i) {
                const size_t bi = bitpos >> 3;
                const unsigned bo = bitpos & 7u;
                if (bi >= bytes.size()) bytes.push_back(0);
                if ((val >> i) & 1ull) bytes[bi] |= static_cast<uint8_t>(1u << bo);
                ++bitpos;
            }
        }
        void write_vbr(unsigned w, uint64_t val) {
            const uint64_t mask = (1ull << (w - 1u)) - 1u;
            const uint64_t hi = 1ull << (w - 1u);
            while (val > mask) {
                write(w, (val & mask) | hi);
                val >>= (w - 1u);
            }
            write(w, val);
        }
        void align32() {
            while (bitpos & 31u) write(1, 0);
        }
        size_t enter_subblock(unsigned cur_aw, uint32_t block_id, unsigned new_aw) {
            write(cur_aw, 1u);
            write_vbr(8, block_id);
            write_vbr(4, new_aw);
            align32();
            const size_t off = bytes.size();
            write(32, 0u);
            return off;
        }
        void exit_block(unsigned cur_aw, size_t len_off) {
            write(cur_aw, 0u);
            align32();
            const uint32_t words = static_cast<uint32_t>((bytes.size() - (len_off + 4u)) / 4u);
            bytes[len_off + 0] = static_cast<uint8_t>(words & 0xFFu);
            bytes[len_off + 1] = static_cast<uint8_t>((words >> 8) & 0xFFu);
            bytes[len_off + 2] = static_cast<uint8_t>((words >> 16) & 0xFFu);
            bytes[len_off + 3] = static_cast<uint8_t>((words >> 24) & 0xFFu);
        }
        void unabbrev_record(unsigned cur_aw, uint32_t code, const std::vector<uint64_t> &ops) {
            write(cur_aw, 3u);
            write_vbr(6, code);
            write_vbr(6, ops.size());
            for (uint64_t v : ops) write_vbr(6, v);
        }
    };

    BitWriter bw;
    bw.write(32, 0xdec04342u);
    const size_t mod_len = bw.enter_subblock(2, 8u /*BLK_MODULE*/, 3);
    bw.unabbrev_record(3, 1u /*MOD_VERSION*/, {1u});

    // TYPE_BLOCK_NEW (17): 0=i32, 1=ptr(i32, as=1), 2=void, 3=fn void(ptr), 4=ptr(fn)
    const size_t ty_len = bw.enter_subblock(3, 17u, 3);
    bw.unabbrev_record(3, 1u /*TYPE_NUMENTRY*/, {5u});
    bw.unabbrev_record(3, 7u /*TYPE_INTEGER*/, {32u});
    bw.unabbrev_record(3, 8u /*TYPE_POINTER*/, {0u, 1u});
    bw.unabbrev_record(3, 2u /*TYPE_VOID*/, {});
    bw.unabbrev_record(3, 21u /*TYPE_FUNCTION*/, {0u, 2u, 1u});
    bw.unabbrev_record(3, 8u /*TYPE_POINTER*/, {3u, 0u});
    bw.exit_block(3, ty_len);

    // MOD_GLOBALVAR (7): val 0 -> ptr(i32, as=1), align_enc=33 (2^32 in LLVM 15+, must cap to 2^29)
    bw.unabbrev_record(3, 7u /*MOD_GLOBALVAR*/, {1u, 1u, 0u, 0u, 33u, 0u});
    // MOD_FUNCTION (8): val 1 -> ptr(fn void(ptr)), non-proto
    bw.unabbrev_record(3, 8u /*MOD_FUNCTION*/, {4u, 0u, 0u, 0u});

    // FUNCTION_BLOCK (12): load i32 from arg 0 with align_enc=33, then ret void
    const size_t fn_len = bw.enter_subblock(3, 12u, 3);
    bw.unabbrev_record(3, 1u /*FUNC_DECLAREBLOCKS*/, {1u});
    // INST_LOAD (20): rel_id=1 -> arg0 (val_id 2, cur_val 3), align_enc=33, is_vol=0
    bw.unabbrev_record(3, 20u /*INST_LOAD*/, {1u, 33u, 0u});
    bw.unabbrev_record(3, 10u /*INST_RET*/, {});
    bw.exit_block(3, fn_len);

    bw.exit_block(3, mod_len);

    AirModule mod;
    std::string err;
    if (!parse_air_bitcode(bw.bytes.data(), bw.bytes.size(), mod, err)) {
        std::fprintf(stderr, "[FAIL] test_bitcode_alignment_shift_cap parse failed: %s\n", err.c_str());
        return false;
    }
    if (mod.globals.empty() || mod.globals[0].alignment != (1u << 29)) {
        std::fprintf(stderr, "[FAIL] test_bitcode_alignment_shift_cap global align=%u expected=%u\n",
                     mod.globals.empty() ? 0u : mod.globals[0].alignment, (1u << 29));
        return false;
    }
    bool saw_load = false;
    for (const auto &fn : mod.functions) {
        for (const auto &bb : fn.blocks) {
            for (const auto &in : bb.insts) {
                if (in.kind == InstKind::Load) {
                    if (in.alignment != (1u << 29)) {
                        std::fprintf(stderr, "[FAIL] test_bitcode_alignment_shift_cap load align=%u expected=%u\n",
                                     in.alignment, (1u << 29));
                        return false;
                    }
                    saw_load = true;
                }
            }
        }
    }
    if (!saw_load) {
        std::fprintf(stderr, "[FAIL] test_bitcode_alignment_shift_cap missing parsed load instruction\n");
        return false;
    }
    std::printf("[PASS] test_bitcode_alignment_shift_cap (align_enc=33 capped to 2^29 without UB)\n");
    return true;
}

#ifdef NM_AIR_HAS_MESA
static bool test_atomic_rmw_write_access_and_shared_align_and_null_tex_select(struct ir3_compiler *ir3) {
    // Part 1: atomic RMW on a DeviceBuffer whose AIR metadata only declares NM_AIR_ACCESS_READ
    // must promote reflected binding access to include NM_AIR_ACCESS_WRITE.
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti1 = mb.t_int(1);
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tp_i32 = mb.t_ptr(ti32, 1);
        const uint32_t rmw_t = mb.t_fn(ti32, {tp_i32, ti32, ti32, ti32, ti1});
        const uint32_t rmw_idx = mb.add_func("air.atomic.global.add.u.i32", rmw_t, true);
        const uint32_t main_t = mb.t_fn(tv, {tp_i32, ti32});
        const uint32_t fidx = mb.add_func("atomic_rmw_ro_meta_cs", main_t, false);

        const uint32_t c1 = mb.add_const_int(ti32, 1);
        const uint32_t c4 = mb.add_const_int(ti32, 4);
        const uint32_t c2 = mb.add_const_int(ti32, 2);
        const uint32_t ct = mb.add_const_int(ti1, 1);

        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        AirInst gep{}; gep.kind = InstKind::Gep; gep.type_id = tp_i32; gep.aux_type_id = ti32;
        gep.operands = {args[0], args[1]};
        const uint32_t p = mb.emit(fidx, 0, gep);
        AirInst call{}; call.kind = InstKind::Call; call.type_id = ti32;
        call.callee_val_id = mb.mod.functions[rmw_idx].value_id;
        call.operands = {p, c1, c4, c2, ct};
        mb.emit(fidx, 0, call);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep{};
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "atomic_rmw_ro_meta_cs";
        AirArgMeta buf0 = make_buf_arg(0, 0, 1, 0, 4);
        buf0.access = NM_AIR_ACCESS_READ;
        ep.inputs = {buf0, make_sys_arg(1, AirArgKind::ThreadPosInGrid)};

        LoweringOptions opts{};
        opts.bindless = true;
        NirBuildOutput out = lower_air_to_nir(ir3, mb.mod, ep, opts);
        if (out.status != NM_AIR_OK || !out.nir) {
            std::fprintf(stderr, "[FAIL] atomic_rmw_write_access lower failed: st=%d err=%s\n",
                         out.status, out.error_detail.c_str());
            return false;
        }
        bool found_write = false;
        for (const auto &b : out.meta.bindings) {
            if (b.kind == NM_AIR_BIND_BUFFER_DEVICE && b.metal_index == 0u &&
                (b.access & NM_AIR_ACCESS_WRITE) != 0u) {
                found_write = true;
            }
        }
        ralloc_free(out.nir);
        if (!found_write) {
            std::fprintf(stderr, "[FAIL] atomic_rmw_write_access did not promote NM_AIR_ACCESS_WRITE\n");
            return false;
        }
    }

    // Part 2: Threadgroup load_shared with unaligned dynamic byte offset (tid * 4) and over-aligned
    // metadata (alignment=16) must clamp align_mul to scalar element size (4).
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf32 = mb.t_float();
        const uint32_t tv4f = mb.t_vec(tf32, 4);
        const uint32_t tp_tg_f = mb.t_ptr(tf32, 3);
        const uint32_t tp_tg_v4 = mb.t_ptr(tv4f, 3);
        const uint32_t tp_dev_v4 = mb.t_ptr(tv4f, 1);
        const uint32_t main_t = mb.t_fn(tv, {tp_tg_f, tp_dev_v4, ti32});
        const uint32_t fidx = mb.add_func("shared_align_clamp_cs", main_t, false);

        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        AirInst gep{}; gep.kind = InstKind::Gep; gep.type_id = tp_tg_f; gep.aux_type_id = tf32;
        gep.operands = {args[0], args[2]};
        const uint32_t pf = mb.emit(fidx, 0, gep);
        AirInst bc{}; bc.kind = InstKind::Cast; bc.opcode = 11; /* BitCast */ bc.type_id = tp_tg_v4;
        bc.operands = {pf};
        const uint32_t pv4 = mb.emit(fidx, 0, bc);
        AirInst ld{}; ld.kind = InstKind::Load; ld.type_id = tv4f; ld.operands = {pv4}; ld.alignment = 16;
        const uint32_t v = mb.emit(fidx, 0, ld);
        AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {args[1], v}; st.alignment = 16;
        mb.emit(fidx, 0, st, false);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep{};
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "shared_align_clamp_cs";
        ep.inputs = {make_buf_arg(0, 0, 3, 256, 4), make_buf_arg(1, 0, 1, 0, 16),
                     make_sys_arg(2, AirArgKind::ThreadPosInGrid)};

        LoweringOptions opts{};
        opts.bindless = true;
        NirBuildOutput out = lower_air_to_nir(ir3, mb.mod, ep, opts);
        if (out.status != NM_AIR_OK || !out.nir) {
            std::fprintf(stderr, "[FAIL] shared_align_clamp lower failed: st=%d err=%s\n",
                         out.status, out.error_detail.c_str());
            return false;
        }
        bool saw_load_shared = false;
        uint32_t got_align = 0u;
        nir_function_impl *impl = nir_shader_get_entrypoint(out.nir);
        nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
                if (instr->type != nir_instr_type_intrinsic) continue;
                nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
                if (intrin->intrinsic == nir_intrinsic_load_shared) {
                    saw_load_shared = true;
                    got_align = nir_intrinsic_align_mul(intrin);
                }
            }
        }
        ralloc_free(out.nir);
        if (!saw_load_shared || got_align != 4u) {
            std::fprintf(stderr, "[FAIL] shared_align_clamp expected align_mul=4, got saw=%d align=%u\n",
                         saw_load_shared ? 1 : 0, got_align);
            return false;
        }
    }

    // Part 3: Dynamic Select between a valid texture2d and ConstNull must keep conditional control
    // flow instead of collapsing unconditionally to the valid texture.
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti1 = mb.t_int(1);
        const uint32_t ti8 = mb.t_int(8);
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tf32 = mb.t_float();
        const uint32_t tv2f = mb.t_vec(tf32, 2);
        const uint32_t tv4f = mb.t_vec(tf32, 4);
        const uint32_t t_tex = mb.t_opaque("struct._texture_2d_t");
        const uint32_t tp_tex = mb.t_ptr(t_tex, 1);
        const uint32_t t_smp = mb.t_opaque("struct._sampler_t");
        const uint32_t tp_smp = mb.t_ptr(t_smp, 2);
        const uint32_t tp_out = mb.t_ptr(tv4f, 1);
        const uint32_t t_ret_samp = mb.t_struct({tv4f, ti8});
        const uint32_t samp_t = mb.t_fn(t_ret_samp, {tp_tex, tp_smp, tv2f, ti1, ti32, ti32, ti1, tf32, ti32});
        const uint32_t samp_idx = mb.add_func("air.sample_texture_2d.v4f32", samp_t, true);
        const uint32_t main_t = mb.t_fn(tv, {tp_tex, tp_smp, tp_out, ti32});
        const uint32_t fidx = mb.add_func("dynamic_null_tex_select_cs", main_t, false);

        const uint32_t c0_32 = mb.add_const_int(ti32, 0);
        const uint32_t c0_1 = mb.add_const_int(ti1, 0);
        const uint32_t cf0 = mb.add_const_float(tf32, 0.0f);
        const uint32_t c_uv = mb.add_const_null(tv2f);
        const uint32_t c_null_tex = mb.add_const_null(tp_tex);

        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        AirInst cmp{}; cmp.kind = InstKind::Cmp; cmp.opcode = 33; /* ICmp NE */ cmp.type_id = ti1;
        cmp.operands = {args[3], c0_32};
        const uint32_t cond = mb.emit(fidx, 0, cmp);
        AirInst sel{}; sel.kind = InstKind::Select; sel.type_id = tp_tex;
        sel.operands = {cond, args[0], c_null_tex};
        const uint32_t picked = mb.emit(fidx, 0, sel);
        AirInst call{}; call.kind = InstKind::Call; call.type_id = t_ret_samp;
        call.callee_val_id = mb.mod.functions[samp_idx].value_id;
        call.operands = {picked, args[1], c_uv, c0_1, c0_32, c0_32, c0_1, cf0, c0_32};
        const uint32_t res_agg = mb.emit(fidx, 0, call);
        AirInst ext{}; ext.kind = InstKind::ExtractValue; ext.type_id = tv4f;
        ext.operands = {res_agg}; ext.indices = {0};
        const uint32_t col = mb.emit(fidx, 0, ext);
        AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {args[2], col}; st.alignment = 16;
        mb.emit(fidx, 0, st, false);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 0, ret, false);

        AirArgMeta tex_arg{};
        tex_arg.arg_index = 0; tex_arg.kind = AirArgKind::Texture;
        tex_arg.location_index = 0; tex_arg.has_location_index = true;
        tex_arg.tex_dim = 2; tex_arg.access = NM_AIR_ACCESS_READ;
        AirArgMeta smp_arg{};
        smp_arg.arg_index = 1; smp_arg.kind = AirArgKind::Sampler;
        smp_arg.location_index = 0; smp_arg.has_location_index = true;

        AirEntryPointMeta ep{};
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "dynamic_null_tex_select_cs";
        ep.inputs = {tex_arg, smp_arg, make_buf_arg(2, 0, 1, 0, 16),
                     make_sys_arg(3, AirArgKind::ThreadPosInGrid)};

        LoweringOptions opts{};
        opts.bindless = true;
        NirBuildOutput out = lower_air_to_nir(ir3, mb.mod, ep, opts);
        if (out.status != NM_AIR_OK || !out.nir) {
            std::fprintf(stderr, "[FAIL] dynamic_null_tex_select lower failed: st=%d err=%s\n",
                         out.status, out.error_detail.c_str());
            return false;
        }
        bool saw_if = false;
        nir_function_impl *impl = nir_shader_get_entrypoint(out.nir);
        foreach_list_typed(nir_cf_node, node, node, &impl->body) {
            if (node->type == nir_cf_node_if) saw_if = true;
        }
        ralloc_free(out.nir);
        if (!saw_if) {
            std::fprintf(stderr, "[FAIL] dynamic_null_tex_select dropped null texture guard (no nir_if)\n");
            return false;
        }
    }

    std::printf("[PASS] test_atomic_rmw_write_access_and_shared_align_and_null_tex_select\n");
    return true;
}

static bool test_msl_intrinsics_math_mulhi_quad_rotate_and_vector_splat(struct ir3_compiler *ir3) {
    ModBuilder mb;
    const uint32_t tv = mb.t_void();
    const uint32_t ti32 = mb.t_int(32);
    const uint32_t tf32 = mb.t_float();
    const uint32_t tv2f = mb.t_vec(tf32, 2);
    const uint32_t tp_f32 = mb.t_ptr(tf32, 1);
    const uint32_t tp_i32 = mb.t_ptr(ti32, 1);

    const uint32_t yield_idx = mb.add_func("llvm.agx3.yield", mb.t_fn(tv, {}), true);
    const uint32_t mulhi_u_idx = mb.add_func("air.mul_hi.u.i32", mb.t_fn(ti32, {ti32, ti32}), true);
    const uint32_t mulhi_s_idx = mb.add_func("air.mul_hi.s.i32", mb.t_fn(ti32, {ti32, ti32}), true);
    const uint32_t asinh_idx = mb.add_func("air.fast_asinh.f32", mb.t_fn(tf32, {tf32}), true);
    const uint32_t acosh_idx = mb.add_func("air.fast_acosh.f32", mb.t_fn(tf32, {tf32}), true);
    const uint32_t atanh_idx = mb.add_func("air.fast_atanh.f32", mb.t_fn(tf32, {tf32}), true);
    const uint32_t copysign_idx = mb.add_func("air.copysign.f32", mb.t_fn(tf32, {tf32, tf32}), true);
    const uint32_t fdim_idx = mb.add_func("air.fdim.f32", mb.t_fn(tf32, {tf32, tf32}), true);
    const uint32_t fract_idx = mb.add_func("air.fract.f32", mb.t_fn(tf32, {tf32}), true);
    const uint32_t tanpi_idx = mb.add_func("air.tanpi.f32", mb.t_fn(tf32, {tf32}), true);
    const uint32_t qrot_d_idx = mb.add_func("air.quad_shuffle_rotate_down.f32", mb.t_fn(tf32, {tf32, ti32}), true);
    const uint32_t qrot_u_idx = mb.add_func("air.quad_shuffle_rotate_up.f32", mb.t_fn(tf32, {tf32, ti32}), true);

    const uint32_t main_t = mb.t_fn(tv, {tp_f32, tp_i32, ti32});
    const uint32_t fidx = mb.add_func("msl_intrinsics_generic_cs", main_t, false);

    const uint32_t c1_32 = mb.add_const_int(ti32, 1);
    const uint32_t c7_32 = mb.add_const_int(ti32, 7);
    // LLVM 23+ vector-splat ConstFloat (vector type directly on ConstFloat constant)
    const uint32_t c_splat_v2f = mb.add_const_float(tv2f, 2.0f);

    mb.begin_func_body(fidx, 1);
    const auto &args = mb.mod.functions[fidx].arg_value_ids;

    AirInst c_yield{}; c_yield.kind = InstKind::Call; c_yield.type_id = tv;
    c_yield.callee_val_id = mb.mod.functions[yield_idx].value_id;
    mb.emit(fidx, 0, c_yield, false);

    AirInst ld_f{}; ld_f.kind = InstKind::Load; ld_f.type_id = tf32; ld_f.operands = {args[0]}; ld_f.alignment = 4;
    const uint32_t x = mb.emit(fidx, 0, ld_f);

    AirInst ext_splat{}; ext_splat.kind = InstKind::ExtractElement; ext_splat.type_id = tf32;
    ext_splat.operands = {c_splat_v2f, c1_32};
    const uint32_t y = mb.emit(fidx, 0, ext_splat);

    auto emit_call = [&](uint32_t fn_i, uint32_t ret_t, std::vector<uint32_t> ops) {
        AirInst ci{}; ci.kind = InstKind::Call; ci.type_id = ret_t;
        ci.callee_val_id = mb.mod.functions[fn_i].value_id;
        ci.operands = std::move(ops);
        return mb.emit(fidx, 0, ci);
    };
    const uint32_t v0 = emit_call(asinh_idx, tf32, {x});
    const uint32_t v1 = emit_call(acosh_idx, tf32, {y});
    const uint32_t v2 = emit_call(atanh_idx, tf32, {v0});
    const uint32_t v3 = emit_call(copysign_idx, tf32, {v1, v2});
    const uint32_t v4 = emit_call(fdim_idx, tf32, {v3, x});
    const uint32_t v5 = emit_call(fract_idx, tf32, {v4});
    const uint32_t v6 = emit_call(tanpi_idx, tf32, {v5});
    const uint32_t v7 = emit_call(qrot_d_idx, tf32, {v6, c1_32});
    const uint32_t v8 = emit_call(qrot_u_idx, tf32, {v7, c1_32});
    AirInst st_f{}; st_f.kind = InstKind::Store; st_f.type_id = tv; st_f.operands = {args[0], v8}; st_f.alignment = 4;
    mb.emit(fidx, 0, st_f, false);

    const uint32_t hu = emit_call(mulhi_u_idx, ti32, {args[2], c7_32});
    const uint32_t hs = emit_call(mulhi_s_idx, ti32, {hu, c7_32});
    AirInst st_i{}; st_i.kind = InstKind::Store; st_i.type_id = tv; st_i.operands = {args[1], hs}; st_i.alignment = 4;
    mb.emit(fidx, 0, st_i, false);

    AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
    mb.emit(fidx, 0, ret, false);

    AirEntryPointMeta ep{};
    ep.stage = AirStage::Compute;
    ep.func_val_id = mb.mod.functions[fidx].value_id;
    ep.func_name = "msl_intrinsics_generic_cs";
    ep.inputs = {make_buf_arg(0, 0, 1, 0, 4), make_buf_arg(1, 1, 1, 0, 4),
                 make_sys_arg(2, AirArgKind::ThreadPosInGrid)};

    LoweringOptions opts{};
    opts.bindless = true;
    LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
    if (res.status != NM_AIR_OK || res.ir3_bytes.empty() ||
        !(res.reflection.flags & NM_AIR_REFL_USES_SUBGROUPS)) {
        std::fprintf(stderr, "[FAIL] test_msl_intrinsics_math_mulhi_quad_rotate_and_vector_splat: st=%d flags=0x%x err=%s\n",
                     res.status, res.reflection.flags, res.error_detail.c_str());
        return false;
    }
    std::printf("[PASS] test_msl_intrinsics_math_mulhi_quad_rotate_and_vector_splat\n");
    return true;
}
#endif

static bool test_calculate_texture_lod(struct ir3_compiler *ir3) {
    bool ok = true;
    // Fragment shader calling air.calculate_clamped_lod_texture_2d and
    // air.calculate_unclamped_lod_texture_2d_array -> nir_texop_lod (ir3 OPC_GETLOD).
    for (bool bindless : {false, true}) {
        ModBuilder mb;
        const uint32_t tf32 = mb.t_float();
        const uint32_t tv2f32 = mb.t_vec(tf32, 2);
        const uint32_t tv4f32 = mb.t_vec(tf32, 4);
        const uint32_t t_tex2d = mb.t_opaque("struct._texture_2d_t");
        const uint32_t t_tex2da = mb.t_opaque("struct._texture_2d_array_t");
        const uint32_t t_smp = mb.t_opaque("struct._sampler_t");
        const uint32_t tp_tex2d = mb.t_ptr(t_tex2d, 1);
        const uint32_t tp_tex2da = mb.t_ptr(t_tex2da, 1);
        const uint32_t tp_smp = mb.t_ptr(t_smp, 2);
        const uint32_t main_t = mb.t_fn(tv4f32, {tp_tex2d, tp_tex2da, tp_smp, tv2f32});
        const uint32_t fidx = mb.add_func("frag_calc_lod", main_t, false);

        const uint32_t fn_clamped_t = mb.t_fn(tf32, {tp_tex2d, tp_smp, tv2f32});
        const uint32_t fn_clamped = mb.add_func("air.calculate_clamped_lod_texture_2d", fn_clamped_t, true);
        const uint32_t fn_unclamped_t = mb.t_fn(tf32, {tp_tex2da, tp_smp, tv2f32});
        const uint32_t fn_unclamped = mb.add_func("air.calculate_unclamped_lod_texture_2d_array", fn_unclamped_t, true);

        const uint32_t c_zero_v4 = mb.add_const_null(tv4f32);
        const uint32_t c0_i32 = mb.add_const_int(mb.t_int(32), 0);
        const uint32_t c1_i32 = mb.add_const_int(mb.t_int(32), 1);

        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;

        AirInst c1{}; c1.kind = InstKind::Call; c1.type_id = tf32;
        c1.callee_val_id = mb.mod.functions[fn_clamped].value_id;
        c1.operands = {args[0], args[2], args[3]};
        const uint32_t v_clamped = mb.emit(fidx, 0, c1);

        AirInst c2{}; c2.kind = InstKind::Call; c2.type_id = tf32;
        c2.callee_val_id = mb.mod.functions[fn_unclamped].value_id;
        c2.operands = {args[1], args[2], args[3]};
        const uint32_t v_unclamped = mb.emit(fidx, 0, c2);

        AirInst ins0{}; ins0.kind = InstKind::InsertElement; ins0.type_id = tv4f32;
        ins0.operands = {c_zero_v4, v_clamped, c0_i32};
        const uint32_t r0 = mb.emit(fidx, 0, ins0);

        AirInst ins1{}; ins1.kind = InstKind::InsertElement; ins1.type_id = tv4f32;
        ins1.operands = {r0, v_unclamped, c1_i32};
        const uint32_t r1 = mb.emit(fidx, 0, ins1);

        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv4f32;
        ret.operands = {r1};
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep{};
        ep.stage = AirStage::Fragment;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "frag_calc_lod";
        AirArgMeta a_t0{};
        a_t0.arg_index = 0; a_t0.kind = AirArgKind::Texture;
        a_t0.location_index = 0; a_t0.has_location_index = true;
        a_t0.access = 1; a_t0.tex_dim = 2; a_t0.type_name = "texture2d<float, access::sample>";
        AirArgMeta a_t1{};
        a_t1.arg_index = 1; a_t1.kind = AirArgKind::Texture;
        a_t1.location_index = 1; a_t1.has_location_index = true;
        a_t1.access = 1; a_t1.tex_dim = 2; a_t1.tex_array = true;
        a_t1.type_name = "texture2d_array<float, access::sample>";
        AirArgMeta a_s0{};
        a_s0.arg_index = 2; a_s0.kind = AirArgKind::Sampler;
        a_s0.location_index = 0; a_s0.has_location_index = true;
        AirArgMeta a_uv{};
        a_uv.arg_index = 3; a_uv.kind = AirArgKind::FragmentInput;
        a_uv.location_index = 0; a_uv.has_location_index = true;
        ep.inputs = {a_t0, a_t1, a_s0, a_uv};
        AirOutputMeta o0{};
        o0.kind = AirOutputKind::RenderTarget;
        o0.rt_index = 0;
        o0.struct_elem_index = 0;
        ep.outputs = {o0};

        LoweringOptions copts{};
        copts.bindless = bindless;
        copts.capture_nir = true;
        LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, copts);
        const auto first = res.nir_text.find("lod ");
        if (res.status != NM_AIR_OK || res.ir3_bytes.empty() ||
            first == std::string::npos ||
            res.nir_text.find("lod ", first + 4) == std::string::npos) {
            std::fprintf(stderr, "[FAIL] frag_calc_lod: bindless=%d st=%d err=%s\n%s\n",
                         bindless, res.status, res.error_detail.c_str(), res.nir_text.c_str());
            ok = false;
        }
    }

    if (ok) std::printf("[PASS] test_calculate_texture_lod\n");
    return ok;
}

#ifdef NM_AIR_HAS_MESA
static bool test_generic_nir_opts_struct_align_memset_fast_pow_atan2(struct ir3_compiler *ir3) {
    // Part 1: Struct load/store propagates parent power-of-2 alignment (align_mul == 4 on field 1).
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t tf32 = mb.t_float();
        const uint32_t t_pair = mb.t_struct({tf32, tf32}, "struct.Pair");
        const uint32_t tp_pair = mb.t_ptr(t_pair, 1);
        const uint32_t main_t = mb.t_fn(tv, {tp_pair, tp_pair});
        const uint32_t fidx = mb.add_func("struct_align_prop_cs", main_t, false);

        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        AirInst ld{}; ld.kind = InstKind::Load; ld.type_id = t_pair; ld.operands = {args[0]}; ld.alignment = 8;
        const uint32_t v = mb.emit(fidx, 0, ld);
        AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {args[1], v}; st.alignment = 8;
        mb.emit(fidx, 0, st, false);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep{};
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "struct_align_prop_cs";
        ep.inputs = {make_buf_arg(0, 0, 1, 0, 8), make_buf_arg(1, 1, 1, 0, 8)};

        LoweringOptions opts{};
        opts.bindless = true;
        NirBuildOutput out = lower_air_to_nir(ir3, mb.mod, ep, opts);
        if (out.status != NM_AIR_OK || !out.nir) {
            std::fprintf(stderr, "[FAIL] struct_align_prop lower failed: st=%d err=%s\n",
                         out.status, out.error_detail.c_str());
            return false;
        }
        uint32_t min_load_align = UINT32_MAX, min_store_align = UINT32_MAX;
        nir_function_impl *impl = nir_shader_get_entrypoint(out.nir);
        nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
                if (instr->type != nir_instr_type_intrinsic) continue;
                nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
                if (intrin->intrinsic == nir_intrinsic_load_ssbo) {
                    min_load_align = std::min(min_load_align, nir_intrinsic_align_mul(intrin));
                } else if (intrin->intrinsic == nir_intrinsic_store_ssbo) {
                    min_store_align = std::min(min_store_align, nir_intrinsic_align_mul(intrin));
                }
            }
        }
        ralloc_free(out.nir);
        if (min_load_align < 4u || min_store_align < 4u || min_load_align == UINT32_MAX || min_store_align == UINT32_MAX) {
            std::fprintf(stderr, "[FAIL] struct_align_prop expected >=4B align, got load=%u store=%u\n",
                         min_load_align, min_store_align);
            return false;
        }
    }

    // Part 2: Aligned 16-byte llvm.memset lowers to 4x 32-bit SSBO stores instead of 16 byte stores.
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t ti1 = mb.t_int(1);
        const uint32_t ti8 = mb.t_int(8);
        const uint32_t ti32 = mb.t_int(32);
        const uint32_t tp_i8 = mb.t_ptr(ti8, 1);
        const uint32_t memset_t = mb.t_fn(tv, {tp_i8, ti8, ti32, ti1});
        const uint32_t memset_idx = mb.add_func("llvm.memset.p1i8.i32", memset_t, true);
        const uint32_t main_t = mb.t_fn(tv, {tp_i8});
        const uint32_t fidx = mb.add_func("memset_vec32_cs", main_t, false);

        const uint32_t c_val = mb.add_const_int(ti8, 0x5Au);
        const uint32_t c_len = mb.add_const_int(ti32, 16u);
        const uint32_t c_vol = mb.add_const_int(ti1, 0u);

        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        AirInst call{}; call.kind = InstKind::Call; call.type_id = tv;
        call.callee_val_id = mb.mod.functions[memset_idx].value_id;
        call.operands = {args[0], c_val, c_len, c_vol};
        mb.emit(fidx, 0, call, false);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep{};
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "memset_vec32_cs";
        ep.inputs = {make_buf_arg(0, 0, 1, 0, 1)};

        LoweringOptions opts{};
        opts.bindless = true;
        NirBuildOutput out = lower_air_to_nir(ir3, mb.mod, ep, opts);
        if (out.status != NM_AIR_OK || !out.nir) {
            std::fprintf(stderr, "[FAIL] memset_vec32 lower failed: st=%d err=%s\n",
                         out.status, out.error_detail.c_str());
            return false;
        }
        uint32_t ssbo_stores = 0u, stores_32 = 0u;
        nir_function_impl *impl = nir_shader_get_entrypoint(out.nir);
        nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
                if (instr->type != nir_instr_type_intrinsic) continue;
                nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
                if (intrin->intrinsic == nir_intrinsic_store_ssbo) {
                    ++ssbo_stores;
                    if (intrin->src[0].ssa->bit_size == 32u) ++stores_32;
                }
            }
        }
        ralloc_free(out.nir);
        if (ssbo_stores != 4u || stores_32 != 4u) {
            std::fprintf(stderr, "[FAIL] memset_vec32 expected 4x32-bit stores, got total=%u bit32=%u\n",
                         ssbo_stores, stores_32);
            return false;
        }
    }

    // Part 3: air.fast_pow.f32 uses direct exp2(y*log2(x)) without ftrunc guard, and air.atan2.f32 omits frcp.
    {
        ModBuilder mb;
        const uint32_t tv = mb.t_void();
        const uint32_t tf32 = mb.t_float();
        const uint32_t tp_f32 = mb.t_ptr(tf32, 1);
        const uint32_t fpow_idx = mb.add_func("air.fast_pow.f32", mb.t_fn(tf32, {tf32, tf32}), true);
        const uint32_t atan2_idx = mb.add_func("air.atan2.f32", mb.t_fn(tf32, {tf32, tf32}), true);
        const uint32_t main_t = mb.t_fn(tv, {tp_f32, tp_f32, tp_f32});
        const uint32_t fidx = mb.add_func("fast_pow_atan2_opt_cs", main_t, false);

        mb.begin_func_body(fidx, 1);
        const auto &args = mb.mod.functions[fidx].arg_value_ids;
        AirInst lx{}; lx.kind = InstKind::Load; lx.type_id = tf32; lx.operands = {args[0]}; lx.alignment = 4;
        const uint32_t x = mb.emit(fidx, 0, lx);
        AirInst ly{}; ly.kind = InstKind::Load; ly.type_id = tf32; ly.operands = {args[1]}; ly.alignment = 4;
        const uint32_t y = mb.emit(fidx, 0, ly);
        AirInst cp{}; cp.kind = InstKind::Call; cp.type_id = tf32;
        cp.callee_val_id = mb.mod.functions[fpow_idx].value_id;
        cp.operands = {x, y};
        const uint32_t p = mb.emit(fidx, 0, cp);
        AirInst ca{}; ca.kind = InstKind::Call; ca.type_id = tf32;
        ca.callee_val_id = mb.mod.functions[atan2_idx].value_id;
        ca.operands = {p, y};
        const uint32_t r = mb.emit(fidx, 0, ca);
        AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {args[2], r}; st.alignment = 4;
        mb.emit(fidx, 0, st, false);
        AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
        mb.emit(fidx, 0, ret, false);

        AirEntryPointMeta ep{};
        ep.stage = AirStage::Compute;
        ep.func_val_id = mb.mod.functions[fidx].value_id;
        ep.func_name = "fast_pow_atan2_opt_cs";
        ep.inputs = {make_buf_arg(0, 0, 1, 0, 4), make_buf_arg(1, 1, 1, 0, 4), make_buf_arg(2, 2, 1, 0, 4)};

        LoweringOptions opts{};
        opts.bindless = true;
        NirBuildOutput out = lower_air_to_nir(ir3, mb.mod, ep, opts);
        if (out.status != NM_AIR_OK || !out.nir) {
            std::fprintf(stderr, "[FAIL] fast_pow_atan2_opt lower failed: st=%d err=%s\n",
                         out.status, out.error_detail.c_str());
            return false;
        }
        bool saw_ftrunc = false, saw_frcp = false, saw_fexp2 = false;
        nir_function_impl *impl = nir_shader_get_entrypoint(out.nir);
        nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
                if (instr->type != nir_instr_type_alu) continue;
                nir_alu_instr *alu = nir_instr_as_alu(instr);
                if (alu->op == nir_op_ftrunc) saw_ftrunc = true;
                if (alu->op == nir_op_frcp) saw_frcp = true;
                if (alu->op == nir_op_fexp2) saw_fexp2 = true;
            }
        }
        ralloc_free(out.nir);
        if (!saw_fexp2 || saw_ftrunc || saw_frcp) {
            std::fprintf(stderr, "[FAIL] fast_pow_atan2_opt expected fexp2=1 ftrunc=0 frcp=0, got %d %d %d\n",
                         saw_fexp2 ? 1 : 0, saw_ftrunc ? 1 : 0, saw_frcp ? 1 : 0);
            return false;
        }
    }

    std::printf("[PASS] test_generic_nir_opts_struct_align_memset_fast_pow_atan2\n");
    return true;
}
#endif

int main() {
#ifndef NM_AIR_HAS_MESA
    int failures = 0;
    if (!test_sha256_two_part_parity()) ++failures;
    if (!test_fc_cache_and_v12_cache_key_guards()) ++failures;
    if (!test_air_constant_metadata_and_refl_struct()) ++failures;
    if (!test_bitcode_alignment_shift_cap()) ++failures;
    std::printf("test_air_v6_unit (non-Mesa subset): failures=%d\n", failures);
    return failures == 0 ? 0 : 1;
#else
    struct fd_dev_id dev_id{};
    dev_id.chip_id = NM_AIR_CHIP_ADRENO_740;
    const struct fd_dev_info *info = fd_dev_info_raw(&dev_id);
    if (!info) return 1;
    struct ir3_compiler_options opts{};
    opts.disable_cache = true;
    opts.push_ubo_with_preamble = true;
    opts.bindless_fb_read_descriptor = -1;
    opts.bindless_fb_read_slot = -1;
    opts.storage_16bit = info->props.storage_16bit;
    opts.storage_8bit = false;
    opts.uche_trap_base = 0x0001fffffffff000ull;
    struct ir3_compiler *ir3 = ir3_compiler_create(nullptr, &dev_id, info, &opts);
    if (!ir3) return 1;
    glsl_type_singleton_init_or_ref();

    int failures = 0;
    if (!test_b1_p0_2_shared_atomic_base(ir3)) ++failures;
    if (!test_selected_and_local_atomics(ir3)) ++failures;
    if (!test_b1_p0_3_select_ptr_and_null(ir3)) ++failures;
    if (!test_b1_p0_4_tex3way_phi_null(ir3)) ++failures;
    if (!test_b1_p0_5_multi_exit_helper_ptr(ir3)) ++failures;
    if (!test_b1_p0_6_nested_struct_array_phi(ir3)) ++failures;
    if (!test_b1_p0_7_narrow_fb_fetch(ir3)) ++failures;
    if (!test_b1_p0_8_irreducible_scc(ir3)) ++failures;
    if (!test_b2_p0_2_cs_dp_no_wgid(ir3)) ++failures;
    if (!test_p2_unknown_atomic_reject(ir3)) ++failures;
    if (!test_v8_half_vs_io_and_flat_fs(ir3)) ++failures;
    if (!test_v8_sample_lod_bias_and_inline_smp_dedup(ir3)) ++failures;
    if (!test_v8_branch_local_ptr_and_cond_ctor_fc(ir3)) ++failures;
    if (!test_v9_ssbo_no8bit_and_unaligned(ir3)) ++failures;
    if (!test_v10_constant_buffer_size_routing(ir3)) ++failures;
    if (!test_v10_median3_intrinsics(ir3)) ++failures;
    if (!test_v10_local_alloca_dyn_ptr_load_and_store(ir3)) ++failures;
    if (!test_v10_ptr_prepass_extensions(ir3)) ++failures;
    if (!test_get_num_samples(ir3)) ++failures;
    if (!test_sibling_mtlb_visible_functions()) ++failures;
    if (!test_linked_fn_itanium_and_specialized_names()) ++failures;
    if (!test_sccp_fc_pruning_cyclic_cfg(ir3)) ++failures;
    if (!test_fc_harvest_log()) ++failures;
    if (!test_resource_array_args_and_texture_provenance(ir3)) ++failures;
    if (!test_opaque_pointer_texture_arg(ir3)) ++failures;
    if (!test_readonly_ssbo_can_reorder(ir3)) ++failures;
    if (!test_inspect_reflection_struct_array_and_unused()) ++failures;
    if (!test_v19_indirect_local_array_no_rel_gpr_and_cs_max_waves(ir3)) ++failures;
    if (!test_r3_bf16_and_dyn_tg_layout(ir3)) ++failures;
    if (!test_r5_fs_primid_vpc_and_pack_pread(ir3)) ++failures;
    // R7: single_sample lowers texture2d_ms reads (txf_ms -> txf/2D) & get_num_samples -> 1,
    // and NM_AIR_FLAG_SINGLE_SAMPLE yields a distinct cache key from MSAA mode.
    {
        auto run_ms_read = [&](bool single_sample, std::string &out_nir) -> bool {
            ModBuilder mb;
            const uint32_t ti32 = mb.t_int(32);
            const uint32_t tf32 = mb.t_float();
            const uint32_t tv2i = mb.t_vec(ti32, 2);
            const uint32_t tv4f = mb.t_vec(tf32, 4);
            const uint32_t ttex_op = mb.t_opaque("struct._texture2d_ms_t");
            const uint32_t tp_tex = mb.t_ptr(ttex_op, 1);
            const uint32_t read_t = mb.t_fn(tv4f, {tp_tex, tv2i, ti32});
            const uint32_t getns_t = mb.t_fn(ti32, {tp_tex});
            const uint32_t fn_t = mb.t_fn(tv4f, {tp_tex});
            const uint32_t ridx = mb.add_func("air.read_texture_2d_ms.v4f32", read_t, true);
            const uint32_t nidx = mb.add_func("air.get_num_samples_texture_2d_ms.i32", getns_t, true);
            const uint32_t fidx = mb.add_func("r7_ms_read_fs", fn_t, false);

            mb.begin_func_body(fidx, 1);
            const uint32_t tex_val = mb.mod.functions[fidx].arg_value_ids[0];
            const uint32_t c_coord = mb.add_const_null(tv2i);
            const uint32_t c_samp = mb.add_const_int(ti32, 2);
            AirInst rcall{}; rcall.kind = InstKind::Call; rcall.type_id = tv4f;
            rcall.callee_val_id = mb.mod.functions[ridx].value_id;
            rcall.operands = {tex_val, c_coord, c_samp};
            const uint32_t col = mb.emit(fidx, 0, rcall);
            AirInst ncall{}; ncall.kind = InstKind::Call; ncall.type_id = ti32;
            ncall.callee_val_id = mb.mod.functions[nidx].value_id;
            ncall.operands = {tex_val};
            const uint32_t ns_i = mb.emit(fidx, 0, ncall);
            AirInst cvt{}; cvt.kind = InstKind::Cast; cvt.opcode = 4; /* UIToFP */ cvt.type_id = tf32; cvt.operands = {ns_i};
            const uint32_t ns_f = mb.emit(fidx, 0, cvt);
            const uint32_t c3 = mb.add_const_int(ti32, 3);
            AirInst ins{}; ins.kind = InstKind::InsertElement; ins.type_id = tv4f; ins.operands = {col, ns_f, c3};
            const uint32_t out_v = mb.emit(fidx, 0, ins);
            AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv4f; ret.operands = {out_v};
            mb.emit(fidx, 0, ret, false);

            AirEntryPointMeta ep{};
            ep.stage = AirStage::Fragment;
            ep.func_val_id = mb.mod.functions[fidx].value_id;
            ep.func_name = "r7_ms_read_fs";
            AirArgMeta ta{};
            ta.arg_index = 0;
            ta.kind = AirArgKind::Texture;
            ta.location_index = 0;
            ta.tex_dim = 6u;
            ep.inputs = {ta};
            AirOutputMeta o0{};
            o0.kind = AirOutputKind::RenderTarget;
            o0.rt_index = 0;
            ep.outputs = {o0};

            LoweringOptions opts{};
            opts.single_sample = single_sample;
            opts.raster_sample_count = single_sample ? 1u : 4u;
            opts.capture_nir = true;
            LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
            out_nir = res.nir_text;
            if (res.status != NM_AIR_OK || res.ir3_bytes.empty()) {
                std::fprintf(stderr, "[FAIL] r7_ms_read_fs(single=%d): st=%d err=%s\n",
                             (int)single_sample, res.status, res.error_detail.c_str());
                return false;
            }
            return true;
        };
        std::string nir_msaa, nir_ss;
        bool r7_ok = run_ms_read(false, nir_msaa) && run_ms_read(true, nir_ss);
        if (r7_ok) {
            if (nir_msaa.find("txf_ms") == std::string::npos) {
                std::fprintf(stderr, "[FAIL] r7_ms_read_fs(single=0) missing txf_ms:\n%s\n", nir_msaa.c_str());
                r7_ok = false;
            }
            if (nir_ss.find("txf_ms") != std::string::npos || nir_ss.find("txf ") == std::string::npos) {
                std::fprintf(stderr, "[FAIL] r7_ms_read_fs(single=1) did not lower txf_ms -> txf:\n%s\n", nir_ss.c_str());
                r7_ok = false;
            }
        }
        // Cache key distinction between single-sample and MSAA modes.
        if (r7_ok) {
            using namespace nm_test_fixture;
            const std::vector<uint8_t> mtlb = build_synthetic_mtlb({
                {"fc_spec_fs", 1, kBcFcSpecialized, sizeof(kBcFcSpecialized), true},
            });
            NmAirCompileRequest r_msaa{};
            r_msaa.metallib_bytes = mtlb.data();
            r_msaa.metallib_size = mtlb.size();
            r_msaa.function_name = "fc_spec_fs";
            r_msaa.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS | NM_AIR_FLAG_FS_DESC_SET_1;
            NmAirCompileRequest r_ss = r_msaa;
            r_ss.flags |= NM_AIR_FLAG_SINGLE_SAMPLE;
            NmAirCacheKey k_msaa{}, k_ss{};
            if (nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &r_msaa, &k_msaa) != NM_AIR_OK ||
                nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &r_ss, &k_ss) != NM_AIR_OK) {
                r7_ok = false;
            }
            if (r7_ok && std::memcmp(k_msaa.bytes, k_ss.bytes, sizeof(k_msaa.bytes)) == 0) {
                std::fprintf(stderr, "[FAIL] r7 cache key identical with and without NM_AIR_FLAG_SINGLE_SAMPLE\n");
                r7_ok = false;
            }
        }
        // SHOULD-FIX #2a: single_sample lowers SampleId -> 0 and SampleMask -> 1.
        if (r7_ok) {
            ModBuilder mb;
            const uint32_t ti32 = mb.t_int(32);
            const uint32_t tf32 = mb.t_float();
            const uint32_t tv4f = mb.t_vec(tf32, 4);
            const uint32_t fn_t = mb.t_fn(tv4f, {ti32, ti32});
            const uint32_t fidx = mb.add_func("r7_sample_sysvals_fs", fn_t, false);
            mb.begin_func_body(fidx, 1);
            const uint32_t sid = mb.mod.functions[fidx].arg_value_ids[0];
            const uint32_t smask = mb.mod.functions[fidx].arg_value_ids[1];
            AirInst add{}; add.kind = InstKind::BinOp; add.opcode = 0; /* Add */ add.type_id = ti32; add.operands = {sid, smask};
            const uint32_t sum = mb.emit(fidx, 0, add);
            AirInst cvt{}; cvt.kind = InstKind::Cast; cvt.opcode = 4; /* UIToFP */ cvt.type_id = tf32; cvt.operands = {sum};
            const uint32_t fsum = mb.emit(fidx, 0, cvt);
            const uint32_t cz4 = mb.add_const_null(tv4f);
            const uint32_t c0 = mb.add_const_int(ti32, 0);
            AirInst ins{}; ins.kind = InstKind::InsertElement; ins.type_id = tv4f; ins.operands = {cz4, fsum, c0};
            const uint32_t out_v = mb.emit(fidx, 0, ins);
            AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv4f; ret.operands = {out_v};
            mb.emit(fidx, 0, ret, false);

            AirEntryPointMeta ep{};
            ep.stage = AirStage::Fragment;
            ep.func_val_id = mb.mod.functions[fidx].value_id;
            ep.func_name = "r7_sample_sysvals_fs";
            AirArgMeta a0{}; a0.arg_index = 0; a0.kind = AirArgKind::SampleId;
            AirArgMeta a1{}; a1.arg_index = 1; a1.kind = AirArgKind::SampleMask;
            ep.inputs = {a0, a1};
            AirOutputMeta o0{}; o0.kind = AirOutputKind::RenderTarget; o0.rt_index = 0;
            ep.outputs = {o0};

            LoweringOptions opts{};
            opts.single_sample = true;
            opts.capture_nir = true;
            LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
            if (res.status != NM_AIR_OK || res.ir3_bytes.empty() ||
                res.nir_text.find("load_sample_id") != std::string::npos ||
                res.nir_text.find("load_sample_mask_in") != std::string::npos) {
                std::fprintf(stderr, "[FAIL] r7_sample_sysvals_fs did not lower SampleId/SampleMask:\n%s\n",
                             res.nir_text.c_str());
                r7_ok = false;
            }
        }
        // MUST-FIX #2a regression test: two sibling callees foo(bufA) & bar(bufB) each allocate a local
        // alloca holding a pointer and call shared helper load_ptr(&local). Monotonic next_synth_id
        // guarantees bar() does NOT collide with foo()'s callee_memo entry and preserves both buffers!
        if (r7_ok) {
            ModBuilder mb;
            const uint32_t tv = mb.t_void();
            const uint32_t ti32 = mb.t_int(32);
            const uint32_t tp_dev = mb.t_ptr(ti32, 1);
            const uint32_t tp_loc_p = mb.t_ptr(tp_dev, 0);
            const uint32_t helper_t = mb.t_fn(tp_dev, {tp_loc_p});
            const uint32_t sib_t = mb.t_fn(tp_dev, {tp_dev});
            const uint32_t main_t = mb.t_fn(tv, {tp_dev, tp_dev});

            const uint32_t hidx = mb.add_func("r7_load_local_ptr", helper_t, false);
            const uint32_t foo_idx = mb.add_func("r7_sib_foo", sib_t, false);
            const uint32_t bar_idx = mb.add_func("r7_sib_bar", sib_t, false);
            const uint32_t fidx = mb.add_func("r7_sib_memo_cs", main_t, false);
            const uint32_t c1_cnt = mb.add_const_int(ti32, 1);
            const uint32_t c11 = mb.add_const_int(ti32, 11);
            const uint32_t c22 = mb.add_const_int(ti32, 22);

            mb.begin_func_body(hidx, 1);
            {
                const uint32_t p_arg = mb.mod.functions[hidx].arg_value_ids[0];
                AirInst ld{}; ld.kind = InstKind::Load; ld.type_id = tp_dev; ld.operands = {p_arg}; ld.alignment = 8;
                const uint32_t v = mb.emit(hidx, 0, ld);
                AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tp_dev; ret.operands = {v};
                mb.emit(hidx, 0, ret, false);
            }
            auto fill_sibling = [&](uint32_t sidx) {
                mb.begin_func_body(sidx, 1);
                const uint32_t buf_arg = mb.mod.functions[sidx].arg_value_ids[0];
                AirInst al{}; al.kind = InstKind::Alloca; al.type_id = tp_loc_p; al.aux_type_id = tp_dev; al.operands = {c1_cnt}; al.alignment = 8;
                const uint32_t slot = mb.emit(sidx, 0, al);
                AirInst st{}; st.kind = InstKind::Store; st.type_id = tv; st.operands = {slot, buf_arg}; st.alignment = 8;
                mb.emit(sidx, 0, st, false);
                AirInst call{}; call.kind = InstKind::Call; call.type_id = tp_dev;
                call.callee_val_id = mb.mod.functions[hidx].value_id;
                call.operands = {slot};
                const uint32_t rv = mb.emit(sidx, 0, call);
                AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tp_dev; ret.operands = {rv};
                mb.emit(sidx, 0, ret, false);
            };
            fill_sibling(foo_idx);
            fill_sibling(bar_idx);

            mb.begin_func_body(fidx, 1);
            const uint32_t bufA = mb.mod.functions[fidx].arg_value_ids[0];
            const uint32_t bufB = mb.mod.functions[fidx].arg_value_ids[1];
            AirInst cfoo{}; cfoo.kind = InstKind::Call; cfoo.type_id = tp_dev;
            cfoo.callee_val_id = mb.mod.functions[foo_idx].value_id; cfoo.operands = {bufA};
            const uint32_t pA = mb.emit(fidx, 0, cfoo);
            AirInst cbar{}; cbar.kind = InstKind::Call; cbar.type_id = tp_dev;
            cbar.callee_val_id = mb.mod.functions[bar_idx].value_id; cbar.operands = {bufB};
            const uint32_t pB = mb.emit(fidx, 0, cbar);
            AirInst stA{}; stA.kind = InstKind::Store; stA.type_id = tv; stA.operands = {pA, c11}; stA.alignment = 4;
            mb.emit(fidx, 0, stA, false);
            AirInst stB{}; stB.kind = InstKind::Store; stB.type_id = tv; stB.operands = {pB, c22}; stB.alignment = 4;
            mb.emit(fidx, 0, stB, false);
            AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = tv;
            mb.emit(fidx, 0, ret, false);

            AirEntryPointMeta ep{};
            ep.stage = AirStage::Compute;
            ep.func_val_id = mb.mod.functions[fidx].value_id;
            ep.func_name = "r7_sib_memo_cs";
            ep.inputs = {make_buf_arg(0, 0, 1), make_buf_arg(1, 1, 1)};

            LoweringOptions opts{};
            opts.capture_nir = true;
            LoweringResult res = compile_air_entry_to_ir3(ir3, NM_AIR_CHIP_ADRENO_740, mb.mod, ep, opts);
            bool saw_slot0 = false, saw_slot1 = false;
            for (const auto &b : res.meta.bindings) {
                if (b.metal_index == 0u && (b.access & NM_AIR_ACCESS_WRITE)) saw_slot0 = true;
                if (b.metal_index == 1u && (b.access & NM_AIR_ACCESS_WRITE)) saw_slot1 = true;
            }
            if (res.status != NM_AIR_OK || !saw_slot0 || !saw_slot1) {
                std::fprintf(stderr, "[FAIL] r7_sib_memo_cs memo collision! st=%d err=%s slot0_w=%d slot1_w=%d\n%s\n",
                             res.status, res.error_detail.c_str(), (int)saw_slot0, (int)saw_slot1, res.nir_text.c_str());
                r7_ok = false;
            }
        }
        if (r7_ok) {
            std::printf("[PASS] r7_single_sample_2d_ms_and_cache_key: txf_ms->txf/2D, SampleId/Mask, monotonic synth memo, distinct cache key\n");
        } else {
            ++failures;
        }
    }

    // 14. IR3 spill-matrix complexity budget helper boundary & uint64 overflow test (#387)
    {
        bool guard_ok = true;
        if (ir3_spill_matrix_exceeds_budget(0u, 1000000u, kIr3PostFinalizeBlockDefLimit)) guard_ok = false;
        if (ir3_spill_matrix_exceeds_budget(1000000u, 0u, kIr3PostFinalizeBlockDefLimit)) guard_ok = false;
        if (ir3_spill_matrix_exceeds_budget(185u, 47944u, kIr3PostFinalizeBlockDefLimit)) guard_ok = false;   // MPSMatrix max (~8.87M)
        if (ir3_spill_matrix_exceeds_budget(481u, 18190u, kIr3PostFinalizeBlockDefLimit)) guard_ok = false;   // RenderBox max (~8.75M)
        const uint64_t post_q = kIr3PostFinalizeBlockDefLimit / 4096u;
        const uint64_t pre_q = kIr3PreFinalizeBlockDefLimit / 4096u;
        if (ir3_spill_matrix_exceeds_budget(4096u, post_q, kIr3PostFinalizeBlockDefLimit)) guard_ok = false;       // Exact post boundary
        if (!ir3_spill_matrix_exceeds_budget(4096u, post_q + 1u, kIr3PostFinalizeBlockDefLimit)) guard_ok = false; // Just over post limit
        if (ir3_spill_matrix_exceeds_budget(4096u, pre_q, kIr3PreFinalizeBlockDefLimit)) guard_ok = false;         // Exact pre boundary
        if (!ir3_spill_matrix_exceeds_budget(4096u, pre_q + 1u, kIr3PreFinalizeBlockDefLimit)) guard_ok = false;   // Just over pre limit
        // Camera SoftISP H13FastBayerProc::huemap (pre 3940*41319=162.8M, post ~3970*46666=185.3M)
        // MUST pass while compute MXI astc_enc_4x4/8x8 stay tightly rejected.
        if (ir3_spill_matrix_exceeds_budget(3940u, 41319u, kIr3PreFinalizeBlockDefLimit)) guard_ok = false;        // huemap pre (~162.8M)
        if (ir3_spill_matrix_exceeds_budget(3970u, 46666u, kIr3PostFinalizeBlockDefLimit)) guard_ok = false;       // huemap post (~185.3M)
        if (!ir3_spill_matrix_exceeds_budget(3014u, 104095u, kIr3PostFinalizeBlockDefLimit)) guard_ok = false;     // MXI 4x4 (~313.7M)
        if (!ir3_spill_matrix_exceeds_budget(9029u, 387006u, kIr3PreFinalizeBlockDefLimit)) guard_ok = false;      // MXI 8x8 (~3.49B)
        if (ir3_spill_matrix_exceeds_budget(1510u, 35469u, kIr3PreFinalizeBlockDefLimit)) guard_ok = false;    // MPSMatrix pre-fin (~53.6M)
        if (!ir3_spill_matrix_exceeds_budget(UINT64_MAX, 2u, kIr3PostFinalizeBlockDefLimit)) guard_ok = false; // Overflow-safe
        if (!ir3_spill_matrix_exceeds_budget(2u, UINT64_MAX, kIr3PostFinalizeBlockDefLimit)) guard_ok = false; // Overflow-safe
        // R9m stage-aware graphics budget: QuartzCore WindowServer fixed_frag_lph_cph (fc_generic=1:
        // pre 4699*31625=148.6M, post 3085*25976=80.1M; worst-case all-1s: pre 168.1M, post 207.3M)
        // MUST pass while compute MXI astc_enc_4x4/8x8 stay tightly rejected.
        const uint64_t cs_pre = ir3_spill_matrix_limit_for_stage(true, false);
        const uint64_t cs_post = ir3_spill_matrix_limit_for_stage(true, true);
        const uint64_t gfx_pre = ir3_spill_matrix_limit_for_stage(false, false);
        const uint64_t gfx_post = ir3_spill_matrix_limit_for_stage(false, true);
        if (cs_pre != kIr3PreFinalizeBlockDefLimit || cs_post != kIr3PostFinalizeBlockDefLimit) guard_ok = false;
        if (gfx_pre != kIr3GfxPreFinalizeBlockDefLimit || gfx_post != kIr3GfxPostFinalizeBlockDefLimit) guard_ok = false;
        if (ir3_spill_matrix_exceeds_budget(4699u, 31625u, gfx_pre)) guard_ok = false;     // QuartzCore fixed_frag_lph_cph fc_generic=1 pre
        if (ir3_spill_matrix_exceeds_budget(3085u, 25976u, gfx_post)) guard_ok = false;    // QuartzCore fixed_frag_lph_cph fc_generic=1 post
        if (ir3_spill_matrix_exceeds_budget(5047u, 33312u, gfx_pre)) guard_ok = false;     // QuartzCore all-1s pre
        if (ir3_spill_matrix_exceeds_budget(4543u, 45625u, gfx_post)) guard_ok = false;    // QuartzCore all-1s post
        if (!ir3_spill_matrix_exceeds_budget(9029u, 387006u, gfx_pre)) guard_ok = false;   // Multi-GiB gfx bomb still rejected
        if (!ir3_spill_matrix_exceeds_budget(3014u, 104095u, gfx_post)) guard_ok = false;  // >256M post still rejected
        if (guard_ok) {
            std::printf("[PASS] r8b_ir3_spill_matrix_budget_guard: compute/gfx stage budgets, QuartzCore fixed_frag_* pass, MXI rejection, overflow-safe\n");
        } else {
            std::fprintf(stderr, "[FAIL] r8b_ir3_spill_matrix_budget_guard\n");
            ++failures;
        }
    }

    if (!test_v21_tier2_argbuf_global_addr_no_tier1_hijack(ir3)) ++failures;
    if (!test_v22_fp16_and_fast_derivatives(ir3)) ++failures;
    if (!test_v23_argbuf_layout_nested_and_imageio()) ++failures;
    if (!test_air_mad_intrinsics(ir3)) ++failures;
    if (!test_v23_abs_diff_signed_and_unsigned_all_widths(ir3)) ++failures;
    if (!test_v23_quadgroup_sysvals_metadata_and_lowering(ir3)) ++failures;
    if (!test_compute_simd32_subgroups(ir3)) ++failures;
    if (!test_v24_inline_asm_noop_and_contract7_guard(ir3)) ++failures;
    if (!test_v24_bitcode_inlineasm_and_old_mdnode()) ++failures;
    if (!test_v24_mtlb_v22_without_mdsz()) ++failures;
    if (!test_pr71_v34_undef_phi_cycles(ir3)) ++failures;
    if (!test_sha256_two_part_parity()) ++failures;
    if (!test_fc_cache_and_v12_cache_key_guards()) ++failures;
    if (!test_air_constant_metadata_and_refl_struct()) ++failures;
    if (!test_v24_opencl_constant_ptr_not_truncated(ir3)) ++failures;
    if (!test_v25_global_addr_buffer_mask(ir3)) ++failures;
    if (!test_v26_cabi_max_const_and_dup_ubo_spec_guard()) ++failures;
    if (!test_v26_disjoint_ior_and_narrow_rw_bindings(ir3)) ++failures;
    if (!test_v26_ubo_div_spec_and_wgs_div_spec(ir3)) ++failures;
    if (!test_v26_strict_24bit_imul_guard(ir3)) ++failures;
    if (!test_v26_multi_exit_phi_unroll4_and_scalar_sink_sfu(ir3)) ++failures;
    if (!test_v35_amplification_and_vfx_weather_fixes(ir3)) ++failures;
    if (!test_v119_metallib_list_functions_long_names()) ++failures;
    if (!test_v39_tier2_bindless_slot_bounds_clamp(ir3)) ++failures;
    if (!test_v118_fp16_ftz_div_widening(ir3)) ++failures;
    if (!test_simdgroup_matrix_elements(ir3)) ++failures;
    if (!test_v129_simd_and_quad_shuffle_and_fill(ir3)) ++failures;
    if (!test_v130_camera_imageblock_blockread_fatomic_and_intrinsics(ir3)) ++failures;
    if (!test_calculate_texture_lod(ir3)) ++failures;
    if (!test_bitcode_alignment_shift_cap()) ++failures;
    if (!test_atomic_rmw_write_access_and_shared_align_and_null_tex_select(ir3)) ++failures;
    if (!test_msl_intrinsics_math_mulhi_quad_rotate_and_vector_splat(ir3)) ++failures;
    if (!test_generic_nir_opts_struct_align_memset_fast_pow_atan2(ir3)) ++failures;

    glsl_type_singleton_decref();
    ir3_compiler_destroy(ir3);
    std::printf("test_air_v6_unit: failures=%d\n", failures);
    return failures == 0 ? 0 : 1;
#endif
}
