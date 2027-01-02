// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace nm::air {

enum class TypeKind : uint8_t {
    Void,
    Half,
    BFloat16,
    Float,
    Double,
    Label,
    Metadata,
    Integer,
    Pointer,
    Array,
    Vector,
    Struct,
    Function,
    Opaque,
};

struct AirType {
    TypeKind kind = TypeKind::Void;
    uint32_t bit_width = 0;        // Integer width (1, 8, 16, 32, 64)
    uint32_t elem_type = 0;        // Pointer pointee / Array elem / Vector elem / Func return
    uint64_t count = 0;            // Array/Vector element count
    uint32_t addr_space = 0;       // Pointer address space (0=func, 1=device, 2=const, 3=tg)
    bool is_packed = false;        // Struct packed flag
    bool is_vararg = false;        // Function vararg flag
    bool is_opaque_ptr = false;    // LLVM 15+ opaque pointer (TYPE_OPAQUE_POINTER; elem_type is unset)
    std::string name;              // Named struct / opaque name
    std::vector<uint32_t> fields;  // Struct fields / Function param types
};

enum class ValueKind : uint8_t {
    Invalid,
    GlobalVar,
    Function,
    Argument,
    ConstNull,
    ConstUndef,
    ConstPoison,
    ConstInt,
    ConstFloat,
    ConstAggregate,
    ConstDataSeq,
    ConstExprCast,
    ConstExprBinOp,
    ConstExprGep,
    ConstInlineAsm,
    Instruction,
};

struct AirConstant {
    ValueKind kind = ValueKind::Invalid;
    uint32_t type_id = 0;
    uint64_t int_val = 0;          // Also raw IEEE bits for half (16b) / float (32b) / double (64b) or inline-asm flags
    std::vector<uint32_t> elems;   // Aggregate member value IDs, or ConstExpr operands
    std::vector<uint64_t> data;    // ConstDataSeq raw elements
    uint32_t opcode = 0;           // ConstExpr cast/binop opcode, or explicit CST_INLINEASM fn type ID
    uint32_t gep_src_type = 0;     // ConstExpr GEP source element type
    bool gep_inbounds = false;
    bool has_explicit_fnty = false;   // ConstInlineAsm (30): opcode holds explicit fn type ID
    std::string inline_asm;           // ConstInlineAsm assembly template string
    std::string inline_asm_constraints; // ConstInlineAsm constraint string
};

struct AirGlobalVar {
    std::string name;
    uint32_t value_id = 0;
    uint32_t ptr_type_id = 0;      // Type of the global (pointer to value_type)
    uint32_t value_type_id = 0;
    uint32_t addr_space = 0;
    bool is_const = false;
    uint32_t init_val_id = 0;      // 0 = no initializer; otherwise 1-based value ID (val_id = init_val_id - 1)
    uint32_t alignment = 0;
    std::string section;
};

enum class InstKind : uint8_t {
    Invalid,
    BinOp,
    UnOp,
    Cast,
    Cmp,
    Select,
    ExtractElement,
    InsertElement,
    ShuffleVector,
    ExtractValue,
    InsertValue,
    Alloca,
    Load,
    Store,
    Gep,
    AtomicRmw,
    CmpXchg,
    Fence,
    Call,
    Phi,
    Ret,
    Br,
    Switch,
    Unreachable,
};

struct AirPhiIncoming {
    uint32_t val_id = 0;
    uint32_t bb_idx = 0;
};

struct AirSwitchCase {
    uint64_t val = 0;
    uint32_t bb_idx = 0;
};

struct AirInst {
    InstKind kind = InstKind::Invalid;
    uint32_t value_id = 0;         // 0 if void instruction
    uint32_t type_id = 0;          // Result type (or void)
    uint32_t opcode = 0;           // LLVM binop / unop / cast / cmp pred / atomic op
    uint32_t flags = 0;            // Fast-math flags or nuw/nsw/exact
    uint32_t aux_type_id = 0;      // GEP source elem type / Alloca alloc type / Call fn type
    uint32_t alignment = 0;
    bool is_volatile = false;
    bool inbounds = false;

    std::vector<uint32_t> operands;     // Resolved global/local value IDs
    std::vector<uint32_t> indices;      // ExtractValue / InsertValue literal indices
    std::vector<AirPhiIncoming> phi;    // Phi incoming pairs
    std::vector<AirSwitchCase> sw_cases;// Switch cases
    uint32_t callee_val_id = 0;         // Call callee value ID
    uint32_t br_true_bb = 0;            // Unconditional target OR conditional true target
    uint32_t br_false_bb = 0;           // Conditional false target (or switch default)
    bool br_is_cond = false;
    uint32_t br_cond_val = 0;
};

struct AirBasicBlock {
    uint32_t index = 0;
    std::vector<AirInst> insts;
};

struct AirValueRef {
    ValueKind kind = ValueKind::Invalid;
    uint32_t type_id = 0;
    uint32_t index = 0; // Index into globals / functions / args / constants / inst_map
};

struct AirFunction {
    std::string name;
    uint32_t value_id = 0;
    uint32_t func_type_id = 0;
    uint32_t ptr_type_id = 0;
    bool is_declaration = true;
    std::string section;

    std::vector<uint32_t> arg_value_ids;
    std::vector<uint32_t> arg_type_ids;
    std::vector<AirBasicBlock> blocks;

    // Per-function value table (starts at module_value_count; includes args, local constants, insts).
    uint32_t local_value_base = 0;
    std::vector<AirValueRef> local_values;
    std::vector<AirConstant> local_constants;
    // Maps local_values index -> (bb_idx, inst_idx) for ValueKind::Instruction
    std::vector<std::pair<uint32_t, uint32_t>> inst_locs;

    const AirInst *get_inst(uint32_t val_id) const;
};

enum class MdKind : uint8_t {
    Null,
    String,
    Value,
    Node,
};

struct AirMetadata {
    MdKind kind = MdKind::Null;
    bool is_distinct = false;
    std::string str;
    uint32_t val_type_id = 0;
    uint32_t val_id = 0;
    std::vector<uint32_t> operands; // 1-based metadata IDs (0 = null)
};

// Parsed Apple AIR high-level metadata structures
enum class AirStage : uint8_t {
    Unknown = 0,
    Vertex,
    Fragment,
    Compute,
    Visible,
};

enum class AirArgKind : uint8_t {
    Unknown = 0,
    Buffer,
    Texture,
    Sampler,
    VertexId,
    InstanceId,
    BaseVertex,
    BaseInstance,
    AmplificationId,
    AmplificationCount,
    Position,
    VertexInput,
    FragmentInput,
    FrontFacing,
    SampleId,
    SampleMask,
    PointCoord,
    ThreadPosInGrid,
    ThreadPosInThreadgroup,
    ThreadgroupPosInGrid,
    ThreadsPerThreadgroup,
    DispatchThreadsPerThreadgroup,
    ThreadgroupsPerGrid,
    ThreadIndexInThreadgroup,
    ThreadIndexInSimdgroup,
    SimdgroupIndexInThreadgroup,
    ThreadsPerSimdgroup,
    SimdgroupsPerThreadgroup,
    ThreadIndexInQuadgroup,
    QuadgroupIndexInThreadgroup,
    ThreadsPerQuadgroup,
    QuadgroupsPerThreadgroup,
    GridSize,
    StageInOrigin,
    StageInSize,
    LayerId,
    ViewportIndex,
    PrimitiveId,
    RenderTargetInput,
    ArgumentBuffer,
    VisibleFunctionTable,
    Imageblock,
    BarycentricCoord,
    PatchControlPoints,
    PatchInput,
    PositionInPatch,
    PatchId,
};

enum class AirInterpMode : uint8_t {
    Smooth = 0,
    Flat = 1,
    NoPerspective = 2,
};

struct AirArgBufField {
    uint32_t byte_offset = 0;
    uint32_t byte_size = 0;
    std::string field_name;
    std::string type_name;
    AirArgKind kind = AirArgKind::Unknown; // Buffer, Texture, Sampler, VisibleFunctionTable, Unknown (POD)
    uint32_t location_index = 0;           // Metal [[id(N)]]
    uint32_t array_length = 1;
    uint32_t address_space = 0;
    uint32_t access = 0;
    uint32_t type_size = 0;
    uint32_t buffer_size = 0;
    uint32_t tex_dim = 2;
    bool tex_array = false;
    bool tex_depth = false;
};

struct AirArgMeta {
    uint32_t arg_index = 0;
    AirArgKind kind = AirArgKind::Unknown;
    uint32_t location_index = 0;
    bool has_location_index = false;
    uint32_t array_length = 1;
    // Dynamic FC-computed attributes & predicates (UINT32_MAX = none; val_id == 0 is valid!)
    uint32_t location_index_global_val_id = UINT32_MAX;
    uint32_t array_length_global_val_id = UINT32_MAX;
    uint32_t fc_pred_global_val_id = UINT32_MAX;
    uint32_t address_space = 0;
    uint32_t access = 0;         // 1=read, 2=write, 3=read_write
    uint32_t type_size = 0;
    uint32_t type_align = 0;
    uint32_t buffer_size = 0;
    bool unused = false;
    bool is_by_val_constant = false;
    AirInterpMode interp = AirInterpMode::Smooth;
    bool sample_interp = false;
    bool interpolant = false;    // read through interpolate_at_*() only
    bool centroid_interp = false;
    std::string stage_io_tag;    // e.g. "generated(2uvDv2_f)" or "user(locn0)"
    std::string type_name;
    std::string arg_name;
    // Texture details parsed from type_name
    uint32_t tex_dim = 2;        // 1=1D, 2=2D, 3=3D, 4=Cube, 5=Buffer, 6=2DMS
    bool tex_array = false;
    bool tex_depth = false;
    // Argument buffer / buffer struct_type_info metadata (raw MD IDs preserved for full reflection)
    uint32_t struct_type_info_md_id = 0;
    uint32_t array_type_info_md_id = 0;
    std::vector<AirArgBufField> argbuf_fields;
    // air.patch_control_point_input: the function fetching a control point, its members' attributes
    std::string control_point_fn;
    std::vector<AirArgMeta> control_point_fields;
};

enum class AirOutputKind : uint8_t {
    Unknown = 0,
    Position,
    VertexOutput,
    RenderTarget,
    Depth,
    Stencil,
    SampleMask,
    PointSize,
    Layer,
    ViewportIndex,
    ClipDistance,
};

struct AirOutputMeta {
    uint32_t struct_elem_index = 0;
    AirOutputKind kind = AirOutputKind::Unknown;
    uint32_t rt_index = 0;       // render_target color index
    uint32_t rt_color_idx = 0;   // dual-source blend index
    // Dynamic FC-computed render target indices & predicates (UINT32_MAX = none; val_id == 0 is valid!)
    uint32_t rt_index_global_val_id = UINT32_MAX;
    uint32_t rt_color_idx_global_val_id = UINT32_MAX;
    uint32_t fc_pred_global_val_id = UINT32_MAX;
    std::string stage_io_tag;
    std::string type_name;
    std::string arg_name;
};

struct AirFuncConstMeta {
    uint32_t global_val_id = 0;  // The .MTL_FC_INIT_* global value ID
    std::string global_name;
    std::string type_name;
    std::string user_name;
    uint32_t index = 0;
    bool required = false;
};

struct AirInlineSamplerMeta {
    uint32_t global_val_id = 0;
    uint64_t encoded_state = 0;
};

struct AirEntryPointMeta {
    AirStage stage = AirStage::Unknown;
    uint32_t func_val_id = 0;
    std::string func_name;
    std::vector<AirOutputMeta> outputs;
    std::vector<AirArgMeta> inputs;
    uint32_t reqd_workgroup_size[3] = {0, 0, 0};
    uint32_t max_total_threads_per_threadgroup = 0;
    uint32_t patch_domain = 0;         // NmAirPatchDomain of a post-tessellation vertex function
    uint32_t patch_control_points = 0;
};

struct AirModule {
    std::string target_triple;
    std::string data_layout;
    std::string source_filename;
    std::string strtab;
    std::vector<std::string> sections;

    std::vector<AirType> types;
    std::vector<AirGlobalVar> globals;
    std::vector<AirFunction> functions;
    std::vector<AirConstant> constants;

    // Module-level value table (globals, functions, module constants)
    std::vector<AirValueRef> values;

    // Metadata table (1-based indexing in LLVM MDNodes; index 0 is null)
    std::vector<AirMetadata> metadata;
    std::map<std::string, std::vector<uint32_t>> named_metadata;

    // Parsed Apple AIR metadata
    uint32_t air_version[3] = {0, 0, 0};
    uint32_t lang_version[3] = {0, 0, 0};
    bool fast_math_enabled = false;
    bool denorms_disabled = false;
    std::vector<AirEntryPointMeta> entries;
    std::vector<AirFuncConstMeta> func_constants;
    // Maps runtime global var (e.g. @_ZL5kMode) -> function constant index (traced via air.static_init)
    std::unordered_map<uint32_t, uint32_t> global_to_fc_index;
    // Inline constexpr sampler global val_ids from !air.sampler_states (e.g. @__air_sampler_state)
    std::unordered_map<uint32_t, uint32_t> inline_sampler_global_idx;

    // Eagerly populated per-type-ID caches (immutable after parse_air_bitcode).
    std::vector<uint32_t> type_size_cache_;
    std::vector<uint32_t> type_align_cache_;

    // Helpers
    const AirType &type(uint32_t id) const { return types[id]; }
    void precompute_type_layouts();
    uint32_t type_size_bytes(uint32_t id) const;
    uint32_t type_align_bytes(uint32_t id) const;
    uint32_t struct_field_offset(uint32_t struct_tid, uint32_t field_idx) const;

    const AirValueRef *lookup_value(const AirFunction *fn, uint32_t val_id) const;
    const AirConstant *lookup_constant(const AirFunction *fn, uint32_t val_id) const;
    const AirGlobalVar *lookup_global(uint32_t val_id) const;
    const AirFunction *lookup_function(uint32_t val_id) const;
    const AirFunction *find_function_by_name(const std::string &name) const;
};

} // namespace nm::air
