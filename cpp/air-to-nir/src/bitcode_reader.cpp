// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "air_to_nir/bitcode_reader.hpp"
#include "air_to_nir/mtlb_parser.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <unordered_map>

namespace nm::air {

namespace {

// Standard LLVM Bitstream / Bitcode block & record IDs.
enum BlockId : uint32_t {
    BLK_BLOCKINFO = 0,
    BLK_MODULE = 8,
    BLK_PARAMATTR = 9,
    BLK_PARAMATTR_GROUP = 10,
    BLK_CONSTANTS = 11,
    BLK_FUNCTION = 12,
    BLK_IDENTIFICATION = 13,
    BLK_VALUE_SYMTAB = 14,
    BLK_METADATA = 15,
    BLK_METADATA_ATTACHMENT = 16,
    BLK_TYPE_NEW = 17,
    BLK_USELIST = 18,
    BLK_STRTAB = 23,
    BLK_SYMTAB = 25,
};

enum TypeCode : uint32_t {
    TYPE_NUMENTRY = 1,
    TYPE_VOID = 2,
    TYPE_FLOAT = 3,
    TYPE_DOUBLE = 4,
    TYPE_LABEL = 5,
    TYPE_OPAQUE = 6,
    TYPE_INTEGER = 7,
    TYPE_POINTER = 8,
    TYPE_FUNCTION_OLD = 9,
    TYPE_HALF = 10,
    TYPE_ARRAY = 11,
    TYPE_VECTOR = 12,
    TYPE_METADATA = 16,
    TYPE_STRUCT_ANON = 18,
    TYPE_STRUCT_NAME = 19,
    TYPE_STRUCT_NAMED = 20,
    TYPE_FUNCTION = 21,
    TYPE_TOKEN = 22,
    TYPE_BFLOAT = 23,
    TYPE_OPAQUE_POINTER = 25,
};

enum ModuleCode : uint32_t {
    MOD_VERSION = 1,
    MOD_TRIPLE = 2,
    MOD_DATALAYOUT = 3,
    MOD_SECTIONNAME = 5,
    MOD_GLOBALVAR = 7,
    MOD_FUNCTION = 8,
    MOD_ALIAS_OLD = 9,
    MOD_SOURCE_FILENAME = 16,
};

// Decode LLVM bitcode alignment encoding (0 = unspecified, k > 0 = 2^(k-1)).
// LLVM 15+ allows MaxAlignmentExponent=32 (align_enc=33); cap at 2^29 so uint32_t
// shifts never overflow and signed NIR align_mul stays positive.
static inline uint32_t decode_bitcode_alignment(uint32_t align_enc) {
    if (align_enc == 0u) return 0u;
    const uint32_t exp = align_enc - 1u;
    return (exp >= 29u) ? (1u << 29) : (1u << exp);
}

enum ConstantsCode : uint32_t {
    CST_SETTYPE = 1,
    CST_NULL = 2,
    CST_UNDEF = 3,
    CST_INTEGER = 4,
    CST_WIDE_INTEGER = 5,
    CST_FLOAT = 6,
    CST_AGGREGATE = 7,
    CST_STRING = 8,
    CST_CSTRING = 9,
    CST_CE_BINOP = 10,
    CST_CE_CAST = 11,
    CST_CE_GEP_OLD = 12,
    CST_CE_SELECT = 13,
    CST_CE_EXTRACTELT = 14,
    CST_CE_INSERTELT = 15,
    CST_CE_SHUFFLEVEC = 16,
    CST_CE_CMP = 17,
    CST_INLINEASM_OLD = 18,
    CST_CE_INBOUNDS_GEP = 20,
    CST_DATA = 22,
    CST_INLINEASM_OLD2 = 23,
    CST_CE_GEP_WITH_INRANGE_INDEX_OLD = 24,
    CST_CE_UNOP = 25,
    CST_POISON = 26,
    CST_CE_GEP = 27,
    CST_INLINEASM_OLD3 = 28,
    CST_INLINEASM = 30,
};

enum FunctionCode : uint32_t {
    FN_DECLAREBLOCKS = 1,
    FN_INST_BINOP = 2,
    FN_INST_CAST = 3,
    FN_INST_GEP_OLD = 4,
    FN_INST_SELECT = 5,
    FN_INST_EXTRACTELT = 6,
    FN_INST_INSERTELT = 7,
    FN_INST_SHUFFLEVEC = 8,
    FN_INST_CMP = 9,
    FN_INST_RET = 10,
    FN_INST_BR = 11,
    FN_INST_SWITCH = 12,
    FN_INST_UNREACHABLE = 15,
    FN_INST_PHI = 16,
    FN_INST_ALLOCA = 19,
    FN_INST_LOAD = 20,
    FN_INST_STORE_OLD = 24,
    FN_INST_EXTRACTVAL = 26,
    FN_INST_INSERTVAL = 27,
    FN_INST_CMP2 = 28,
    FN_INST_VSELECT = 29,
    FN_INST_INBOUNDS_GEP_OLD = 30,
    FN_INST_CALL = 34,
    FN_INST_FENCE = 36,
    FN_INST_CMPXCHG_OLD = 37,
    FN_INST_ATOMICRMW_OLD = 38,
    FN_INST_LOADATOMIC = 41,
    FN_INST_STOREATOMIC = 42,
    FN_INST_GEP = 43,
    FN_INST_STORE = 44,
    FN_INST_CMPXCHG = 46,
    FN_INST_UNOP = 56,
    FN_INST_FREEZE = 58,
    FN_INST_ATOMICRMW = 59,
};

enum MetadataCode : uint32_t {
    MD_STRING_OLD = 1,
    MD_VALUE = 2,
    MD_NODE = 3,
    MD_NAME = 4,
    MD_DISTINCT_NODE = 5,
    MD_KIND = 6,
    MD_OLD_NODE = 8,
    MD_OLD_FN_NODE = 9,
    MD_NAMED_NODE = 10,
    MD_ATTACHMENT = 11,
    MD_STRINGS = 35,
    MD_GLOBAL_DECL_ATTACHMENT = 36,
    MD_INDEX_OFFSET = 38,
    MD_INDEX = 39,
};

enum ValueSymtabCode : uint32_t {
    VST_ENTRY = 1,
    VST_BBENTRY = 2,
    VST_FNENTRY = 3,
    VST_COMBINED_ENTRY = 5,
};

int64_t decode_svbr(uint64_t v) {
    if (v & 1u) {
        const uint64_t mag = v >> 1;
        if (mag == 0) return std::numeric_limits<int64_t>::min();
        return -static_cast<int64_t>(mag);
    }
    return static_cast<int64_t>(v >> 1);
}

struct AbbrevOp {
    enum Kind : uint8_t { Literal, Fixed, Vbr, Array, Char6, Blob } kind = Literal;
    uint64_t val = 0;
};

struct AbbrevDef {
    std::vector<AbbrevOp> ops;
};

struct Record {
    uint32_t code = 0;
    std::vector<uint64_t> vals;
    const uint8_t *blob_ptr = nullptr;
    size_t blob_len = 0;
};

class BitReader {
public:
    BitReader(const uint8_t *data, size_t size)
        : data_(data), size_(size), bitpos_(0), nbits_(size * 8) {}

    size_t bitpos() const { return bitpos_; }
    size_t nbits() const { return nbits_; }
    void seek_bits(size_t pos) { bitpos_ = pos; }

    bool read(unsigned n, uint64_t &out) {
        if (n > 64 || nbits_ - bitpos_ < n) return false;
        if (n == 0) { out = 0; return true; }
        uint64_t val = 0;
        unsigned shift = 0;
        while (n > 0) {
            const size_t byte_idx = bitpos_ >> 3;
            const unsigned bit_off = static_cast<unsigned>(bitpos_ & 7);
            const unsigned avail = 8 - bit_off;
            const unsigned take = std::min(n, avail);
            const uint64_t chunk = (static_cast<uint64_t>(data_[byte_idx]) >> bit_off) &
                                   ((uint64_t(1) << take) - 1u);
            val |= (chunk << shift);
            bitpos_ += take;
            shift += take;
            n -= take;
        }
        out = val;
        return true;
    }

    bool read_vbr(unsigned width, uint64_t &out) {
        if (width < 2 || width > 32) return false;
        uint64_t res = 0;
        unsigned shift = 0;
        const uint64_t mask = (uint64_t(1) << (width - 1)) - 1u;
        const uint64_t cont = uint64_t(1) << (width - 1);
        for (int iter = 0; iter < 16; ++iter) {
            uint64_t piece = 0;
            if (!read(width, piece)) return false;
            if (shift < 64) {
                res |= (piece & mask) << shift;
            }
            if ((piece & cont) == 0) {
                out = res;
                return true;
            }
            shift += (width - 1);
        }
        return false;
    }

    bool align32() {
        const size_t rem = bitpos_ & 31u;
        if (rem) {
            if (nbits_ - bitpos_ < 32u - rem) return false;
            bitpos_ += (32u - rem);
        }
        return true;
    }

    bool read_char6(uint64_t &out) {
        uint64_t v = 0;
        if (!read(6, v)) return false;
        if (v < 26) out = static_cast<uint64_t>('a' + v);
        else if (v < 52) out = static_cast<uint64_t>('A' + (v - 26));
        else if (v < 62) out = static_cast<uint64_t>('0' + (v - 52));
        else out = (v == 62) ? static_cast<uint64_t>('.') : static_cast<uint64_t>('_');
        return true;
    }

    bool read_blob(size_t len, const uint8_t *&ptr) {
        if (!align32()) return false;
        const size_t byte_off = bitpos_ >> 3;
        if (len > size_ - byte_off) return false;
        ptr = data_ + byte_off;
        bitpos_ += len * 8;
        return align32();
    }

private:
    const uint8_t *data_;
    size_t size_;
    size_t bitpos_;
    size_t nbits_;
};

class BitcodeParser {
public:
    BitcodeParser(const uint8_t *data, size_t size, AirModule &mod)
        : br_(data, size), mod_(mod) {}

    bool run(std::string &err) {
        uint64_t magic = 0;
        if (!br_.read(32, magic) || magic != 0xdec04342u) {
            err = "invalid LLVM bitstream magic";
            return false;
        }

        // Pass 1: locate STRTAB_BLOCK(23) at top-level so module global/function names resolve immediately.
        const size_t start_pos = br_.bitpos();
        while (br_.nbits() - br_.bitpos() >= 32) {
            uint64_t aid = 0;
            if (!br_.read(2, aid)) break;
            if (aid != 1) break; // ENTER_SUBBLOCK
            uint64_t sid = 0, saw = 0, slen = 0;
            if (!br_.read_vbr(8, sid) || !br_.read_vbr(4, saw) || !br_.align32() || !br_.read(32, slen)) {
                err = "truncated top-level subblock header";
                return false;
            }
            const size_t end_pos = br_.bitpos() + static_cast<size_t>(slen) * 32u;
            if (end_pos > br_.nbits()) {
                err = "top-level subblock exceeds bitstream size";
                return false;
            }
            if (sid == BLK_STRTAB) {
                if (!parse_strtab_block(static_cast<unsigned>(saw), end_pos, err)) return false;
            }
            br_.seek_bits(end_pos);
        }

        // Pass 2: parse top-level blocks in order (IDENTIFICATION, MODULE, etc.).
        br_.seek_bits(start_pos);
        // Reserve metadata slot 0 as null.
        mod_.metadata.clear();
        mod_.metadata.push_back(AirMetadata{});

        while (br_.nbits() - br_.bitpos() >= 32) {
            uint64_t aid = 0;
            if (!br_.read(2, aid)) break;
            if (aid != 1) break;
            uint64_t sid = 0, saw = 0, slen = 0;
            if (!br_.read_vbr(8, sid) || !br_.read_vbr(4, saw) || !br_.align32() || !br_.read(32, slen)) {
                err = "truncated subblock header";
                return false;
            }
            const size_t end_pos = br_.bitpos() + static_cast<size_t>(slen) * 32u;
            if (end_pos > br_.nbits()) {
                err = "subblock exceeds bitstream size";
                return false;
            }
            if (sid == BLK_MODULE) {
                if (!parse_module_block(static_cast<unsigned>(saw), end_pos, err)) return false;
            } else {
                br_.seek_bits(end_pos);
            }
        }

        // Materialize deferred ValueAsMetadata operands from LLVM 3.x MD_OLD_NODE records
        // after all metadata blocks have finished so 0-based MD indices stay exact.
        for (const auto &pv : pending_old_md_values_) {
            if (pv.node_md_idx < mod_.metadata.size() &&
                pv.op_slot < mod_.metadata[pv.node_md_idx].operands.size()) {
                AirMetadata val_md;
                val_md.kind = MdKind::Value;
                val_md.val_type_id = pv.val_type_id;
                val_md.val_id = pv.val_id;
                const uint32_t synthetic_id = static_cast<uint32_t>(mod_.metadata.size());
                mod_.metadata.push_back(std::move(val_md));
                mod_.metadata[pv.node_md_idx].operands[pv.op_slot] = synthetic_id;
            }
        }
        pending_old_md_values_.clear();

        return true;
    }

private:
    struct PendingOldMdValue {
        uint32_t node_md_idx;
        uint32_t op_slot;
        uint32_t val_type_id;
        uint32_t val_id;
    };
    BitReader br_;
    AirModule &mod_;
    std::unordered_map<uint32_t, std::vector<AbbrevDef>> blockinfo_abbrevs_;
    std::vector<PendingOldMdValue> pending_old_md_values_;
    uint32_t mod_version_ = 0;
    size_t next_fn_body_idx_ = 0;

    bool parse_abbrev_def(AbbrevDef &def, std::string &err) {
        uint64_t num_ops = 0;
        if (!br_.read_vbr(5, num_ops) || num_ops > 1024) {
            err = "invalid abbrev op count";
            return false;
        }
        def.ops.reserve(static_cast<size_t>(num_ops));
        for (uint64_t i = 0; i < num_ops; ++i) {
            uint64_t is_lit = 0;
            if (!br_.read(1, is_lit)) { err = "truncated abbrev op"; return false; }
            if (is_lit) {
                uint64_t v = 0;
                if (!br_.read_vbr(8, v)) { err = "truncated abbrev literal"; return false; }
                def.ops.push_back({AbbrevOp::Literal, v});
            } else {
                uint64_t enc = 0;
                if (!br_.read(3, enc)) { err = "truncated abbrev encoding"; return false; }
                if (enc == 1 || enc == 2) {
                    uint64_t data = 0;
                    if (!br_.read_vbr(5, data)) { err = "truncated abbrev width"; return false; }
                    def.ops.push_back({enc == 1 ? AbbrevOp::Fixed : AbbrevOp::Vbr, data});
                } else if (enc == 3) {
                    def.ops.push_back({AbbrevOp::Array, 0});
                } else if (enc == 4) {
                    def.ops.push_back({AbbrevOp::Char6, 0});
                } else if (enc == 5) {
                    def.ops.push_back({AbbrevOp::Blob, 0});
                } else {
                    err = "unknown abbrev operand encoding";
                    return false;
                }
            }
        }
        return true;
    }

    bool read_abbrev_scalar(const AbbrevOp &op, uint64_t &out) {
        switch (op.kind) {
            case AbbrevOp::Literal: out = op.val; return true;
            case AbbrevOp::Fixed:   return br_.read(static_cast<unsigned>(op.val), out);
            case AbbrevOp::Vbr:     return br_.read_vbr(static_cast<unsigned>(op.val), out);
            case AbbrevOp::Char6:   return br_.read_char6(out);
            default:                return false;
        }
    }

    bool read_abbrev_record(const AbbrevDef &def, Record &rec, std::string &err) {
        rec.vals.clear();
        rec.blob_ptr = nullptr;
        rec.blob_len = 0;
        bool got_code = false;
        for (size_t i = 0; i < def.ops.size();) {
            const AbbrevOp &op = def.ops[i];
            if (op.kind == AbbrevOp::Array) {
                if (i + 1 >= def.ops.size()) { err = "malformed Array abbrev"; return false; }
                uint64_t n = 0;
                if (!br_.read_vbr(6, n)) { err = "truncated Array len"; return false; }
                const AbbrevOp &el = def.ops[i + 1];
                rec.vals.reserve(rec.vals.size() + static_cast<size_t>(n));
                for (uint64_t k = 0; k < n; ++k) {
                    uint64_t v = 0;
                    if (!read_abbrev_scalar(el, v)) { err = "truncated Array elem"; return false; }
                    if (!got_code) { rec.code = static_cast<uint32_t>(v); got_code = true; }
                    else rec.vals.push_back(v);
                }
                i += 2;
            } else if (op.kind == AbbrevOp::Blob) {
                uint64_t n = 0;
                if (!br_.read_vbr(6, n)) { err = "truncated Blob len"; return false; }
                if (!br_.read_blob(static_cast<size_t>(n), rec.blob_ptr)) {
                    err = "truncated Blob payload";
                    return false;
                }
                rec.blob_len = static_cast<size_t>(n);
                i += 1;
            } else {
                uint64_t v = 0;
                if (!read_abbrev_scalar(op, v)) { err = "truncated abbrev scalar"; return false; }
                if (!got_code) { rec.code = static_cast<uint32_t>(v); got_code = true; }
                else rec.vals.push_back(v);
                i += 1;
            }
        }
        return got_code;
    }

    bool read_unabbrev_record(Record &rec, std::string &err) {
        uint64_t code = 0, nops = 0;
        if (!br_.read_vbr(6, code) || !br_.read_vbr(6, nops)) {
            err = "truncated unabbrev record";
            return false;
        }
        rec.code = static_cast<uint32_t>(code);
        rec.vals.resize(static_cast<size_t>(nops));
        rec.blob_ptr = nullptr;
        rec.blob_len = 0;
        for (uint64_t i = 0; i < nops; ++i) {
            if (!br_.read_vbr(6, rec.vals[static_cast<size_t>(i)])) {
                err = "truncated unabbrev operand";
                return false;
            }
        }
        return true;
    }

    template <typename SubblockFn, typename RecordFn>
    bool walk_block(uint32_t bid, unsigned abbrev_w, size_t end_pos,
                    SubblockFn &&on_subblock, RecordFn &&on_record, std::string &err) {
        std::vector<AbbrevDef> local_abbrevs;
        auto it = blockinfo_abbrevs_.find(bid);
        if (it != blockinfo_abbrevs_.end()) local_abbrevs = it->second;

        Record rec;
        while (br_.bitpos() < end_pos) {
            uint64_t aid = 0;
            if (!br_.read(abbrev_w, aid)) { err = "truncated abbrev ID"; return false; }
            if (aid == 0) {
                if (!br_.align32()) { err = "END_BLOCK align failed"; return false; }
                return true;
            } else if (aid == 1) {
                uint64_t sid = 0, saw = 0, slen = 0;
                if (!br_.read_vbr(8, sid) || !br_.read_vbr(4, saw) || !br_.align32() || !br_.read(32, slen)) {
                    err = "truncated nested subblock header";
                    return false;
                }
                const size_t sub_end = br_.bitpos() + static_cast<size_t>(slen) * 32u;
                if (sub_end > end_pos) {
                    err = "nested subblock overflows parent block";
                    return false;
                }
                if (!on_subblock(static_cast<uint32_t>(sid), static_cast<unsigned>(saw), sub_end, err)) {
                    return false;
                }
                br_.seek_bits(sub_end);
            } else if (aid == 2) {
                AbbrevDef def;
                if (!parse_abbrev_def(def, err)) return false;
                if (bid == BLK_BLOCKINFO) {
                    // Caller handles BLOCKINFO separately
                    local_abbrevs.push_back(std::move(def));
                } else {
                    local_abbrevs.push_back(std::move(def));
                }
            } else if (aid == 3) {
                if (!read_unabbrev_record(rec, err)) return false;
                if (!on_record(rec, err)) return false;
            } else {
                const size_t idx = static_cast<size_t>(aid - 4);
                if (idx >= local_abbrevs.size()) {
                    err = "out-of-range abbrev ID";
                    return false;
                }
                if (!read_abbrev_record(local_abbrevs[idx], rec, err)) return false;
                if (!on_record(rec, err)) return false;
            }
        }
        return true;
    }

    bool parse_blockinfo_block(unsigned abbrev_w, size_t end_pos, std::string &err) {
        uint32_t cur_bid = 0;
        Record rec;
        while (br_.bitpos() < end_pos) {
            uint64_t aid = 0;
            if (!br_.read(abbrev_w, aid)) { err = "truncated BLOCKINFO"; return false; }
            if (aid == 0) {
                if (!br_.align32()) return false;
                return true;
            } else if (aid == 2) {
                AbbrevDef def;
                if (!parse_abbrev_def(def, err)) return false;
                blockinfo_abbrevs_[cur_bid].push_back(std::move(def));
            } else if (aid == 3) {
                if (!read_unabbrev_record(rec, err)) return false;
                if (rec.code == 1 && !rec.vals.empty()) {
                    cur_bid = static_cast<uint32_t>(rec.vals[0]);
                }
            } else {
                err = "unexpected abbrev in BLOCKINFO";
                return false;
            }
        }
        return true;
    }

    bool parse_strtab_block(unsigned abbrev_w, size_t end_pos, std::string &err) {
        return walk_block(
            BLK_STRTAB, abbrev_w, end_pos,
            [&](uint32_t, unsigned, size_t, std::string &) { return true; },
            [&](const Record &rec, std::string &) {
                if (rec.code == 1 && rec.blob_ptr) {
                    mod_.strtab.assign(reinterpret_cast<const char *>(rec.blob_ptr), rec.blob_len);
                }
                return true;
            },
            err);
    }

    static std::string vals_to_string(const std::vector<uint64_t> &vals) {
        std::string s;
        s.reserve(vals.size());
        for (uint64_t v : vals) s.push_back(static_cast<char>(v & 0xFFu));
        return s;
    }

    std::string strtab_slice(uint64_t off, uint64_t len) const {
        if (off > mod_.strtab.size() || len > mod_.strtab.size() - off) return {};
        return mod_.strtab.substr(static_cast<size_t>(off), static_cast<size_t>(len));
    }

    uint32_t ensure_pointer_type(uint32_t pointee_tid, uint32_t addr_space) {
        for (uint32_t i = 0; i < mod_.types.size(); ++i) {
            if (mod_.types[i].kind == TypeKind::Pointer &&
                !mod_.types[i].is_opaque_ptr &&
                mod_.types[i].elem_type == pointee_tid &&
                mod_.types[i].addr_space == addr_space) {
                return i;
            }
        }
        AirType pt;
        pt.kind = TypeKind::Pointer;
        pt.elem_type = pointee_tid;
        pt.addr_space = addr_space;
        const uint32_t id = static_cast<uint32_t>(mod_.types.size());
        mod_.types.push_back(std::move(pt));
        return id;
    }

    static AirType make_type(TypeKind kind, uint32_t bit_width = 0) {
        AirType t;
        t.kind = kind;
        t.bit_width = bit_width;
        return t;
    }

    bool parse_type_block(unsigned abbrev_w, size_t end_pos, std::string &err) {
        std::string pending_struct_name;
        return walk_block(
            BLK_TYPE_NEW, abbrev_w, end_pos,
            [&](uint32_t, unsigned, size_t, std::string &) { return true; },
            [&](const Record &rec, std::string &e) {
                switch (rec.code) {
                    case TYPE_NUMENTRY:
                        if (!rec.vals.empty()) mod_.types.reserve(static_cast<size_t>(rec.vals[0]) + 16);
                        return true;
                    case TYPE_VOID:
                        mod_.types.push_back(make_type(TypeKind::Void));
                        return true;
                    case TYPE_HALF:
                        mod_.types.push_back(make_type(TypeKind::Half, 16));
                        return true;
                    case TYPE_BFLOAT:
                        // Parse distinctly so mixed-precision libraries with unused BF16 siblings
                        // still load; air_to_nir fails closed if the selected entrypoint uses BF16.
                        mod_.types.push_back(make_type(TypeKind::BFloat16, 16));
                        return true;
                    case TYPE_FLOAT:
                        mod_.types.push_back(make_type(TypeKind::Float, 32));
                        return true;
                    case TYPE_DOUBLE:
                        mod_.types.push_back(make_type(TypeKind::Double, 64));
                        return true;
                    case TYPE_LABEL:
                        mod_.types.push_back(make_type(TypeKind::Label));
                        return true;
                    case TYPE_METADATA:
                    case TYPE_TOKEN:
                        mod_.types.push_back(make_type(TypeKind::Metadata));
                        return true;
                    case TYPE_OPAQUE: {
                        AirType t;
                        t.kind = TypeKind::Opaque;
                        t.name = pending_struct_name;
                        pending_struct_name.clear();
                        mod_.types.push_back(std::move(t));
                        return true;
                    }
                    case TYPE_INTEGER: {
                        if (rec.vals.empty()) { e = "TYPE_INTEGER missing width"; return false; }
                        AirType t;
                        t.kind = TypeKind::Integer;
                        t.bit_width = static_cast<uint32_t>(rec.vals[0]);
                        mod_.types.push_back(std::move(t));
                        return true;
                    }
                    case TYPE_POINTER: {
                        if (rec.vals.empty()) { e = "TYPE_POINTER missing pointee"; return false; }
                        AirType t;
                        t.kind = TypeKind::Pointer;
                        t.elem_type = static_cast<uint32_t>(rec.vals[0]);
                        t.addr_space = rec.vals.size() >= 2 ? static_cast<uint32_t>(rec.vals[1]) : 0;
                        mod_.types.push_back(std::move(t));
                        return true;
                    }
                    case TYPE_OPAQUE_POINTER: {
                        AirType t;
                        t.kind = TypeKind::Pointer;
                        t.elem_type = 0;
                        t.addr_space = rec.vals.empty() ? 0 : static_cast<uint32_t>(rec.vals[0]);
                        t.is_opaque_ptr = true;
                        mod_.types.push_back(std::move(t));
                        return true;
                    }
                    case TYPE_ARRAY: {
                        if (rec.vals.size() < 2) { e = "TYPE_ARRAY malformed"; return false; }
                        AirType t;
                        t.kind = TypeKind::Array;
                        t.count = rec.vals[0];
                        t.elem_type = static_cast<uint32_t>(rec.vals[1]);
                        mod_.types.push_back(std::move(t));
                        return true;
                    }
                    case TYPE_VECTOR: {
                        if (rec.vals.size() < 2) { e = "TYPE_VECTOR malformed"; return false; }
                        AirType t;
                        t.kind = TypeKind::Vector;
                        t.count = rec.vals[0];
                        t.elem_type = static_cast<uint32_t>(rec.vals[1]);
                        mod_.types.push_back(std::move(t));
                        return true;
                    }
                    case TYPE_STRUCT_NAME:
                        pending_struct_name = vals_to_string(rec.vals);
                        return true;
                    case TYPE_STRUCT_ANON:
                    case TYPE_STRUCT_NAMED: {
                        if (rec.vals.empty()) { e = "TYPE_STRUCT missing packed flag"; return false; }
                        AirType t;
                        t.kind = TypeKind::Struct;
                        t.is_packed = (rec.vals[0] != 0);
                        if (rec.code == TYPE_STRUCT_NAMED) {
                            t.name = pending_struct_name;
                            pending_struct_name.clear();
                        }
                        for (size_t i = 1; i < rec.vals.size(); ++i) {
                            t.fields.push_back(static_cast<uint32_t>(rec.vals[i]));
                        }
                        mod_.types.push_back(std::move(t));
                        return true;
                    }
                    case TYPE_FUNCTION:
                    case TYPE_FUNCTION_OLD: {
                        if (rec.vals.size() < 2) { e = "TYPE_FUNCTION malformed"; return false; }
                        AirType t;
                        t.kind = TypeKind::Function;
                        t.is_vararg = (rec.vals[0] != 0);
                        const size_t ret_idx = (rec.code == TYPE_FUNCTION_OLD) ? 2 : 1;
                        if (ret_idx >= rec.vals.size()) { e = "TYPE_FUNCTION missing ret"; return false; }
                        t.elem_type = static_cast<uint32_t>(rec.vals[ret_idx]);
                        for (size_t i = ret_idx + 1; i < rec.vals.size(); ++i) {
                            t.fields.push_back(static_cast<uint32_t>(rec.vals[i]));
                        }
                        mod_.types.push_back(std::move(t));
                        return true;
                    }
                    default:
                        e = "unsupported LLVM TYPE_BLOCK record code " + std::to_string(rec.code);
                        return false;
                }
            },
            err);
    }

    bool parse_constants_block(unsigned abbrev_w, size_t end_pos, AirFunction *fn, std::string &err) {
        uint32_t cur_tid = 0;
        auto push_const = [&](AirConstant c) {
            c.type_id = cur_tid;
            if (fn) {
                const uint32_t cidx = static_cast<uint32_t>(fn->local_constants.size());
                fn->local_constants.push_back(std::move(c));
                fn->local_values.push_back({fn->local_constants.back().kind, cur_tid, cidx});
            } else {
                const uint32_t cidx = static_cast<uint32_t>(mod_.constants.size());
                mod_.constants.push_back(std::move(c));
                mod_.values.push_back({mod_.constants.back().kind, cur_tid, cidx});
            }
        };

        return walk_block(
            BLK_CONSTANTS, abbrev_w, end_pos,
            [&](uint32_t, unsigned, size_t, std::string &) { return true; },
            [&](const Record &rec, std::string &e) {
                switch (rec.code) {
                    case CST_SETTYPE:
                        if (rec.vals.empty() || rec.vals[0] >= mod_.types.size()) {
                            e = "CST_SETTYPE invalid type ID";
                            return false;
                        }
                        cur_tid = static_cast<uint32_t>(rec.vals[0]);
                        return true;
                    case CST_NULL: {
                        AirConstant c;
                        c.kind = ValueKind::ConstNull;
                        push_const(std::move(c));
                        return true;
                    }
                    case CST_UNDEF: {
                        AirConstant c;
                        c.kind = ValueKind::ConstUndef;
                        push_const(std::move(c));
                        return true;
                    }
                    case CST_POISON: {
                        AirConstant c;
                        c.kind = ValueKind::ConstPoison;
                        push_const(std::move(c));
                        return true;
                    }
                    case CST_INTEGER: {
                        if (rec.vals.empty()) { e = "CST_INTEGER empty"; return false; }
                        AirConstant c;
                        c.kind = ValueKind::ConstInt;
                        c.int_val = static_cast<uint64_t>(decode_svbr(rec.vals[0]));
                        push_const(std::move(c));
                        return true;
                    }
                    case CST_WIDE_INTEGER: {
                        AirConstant c;
                        c.kind = ValueKind::ConstInt;
                        c.int_val = rec.vals.empty() ? 0 : static_cast<uint64_t>(decode_svbr(rec.vals[0]));
                        push_const(std::move(c));
                        return true;
                    }
                    case CST_FLOAT: {
                        if (rec.vals.empty()) { e = "CST_FLOAT empty"; return false; }
                        AirConstant c;
                        c.kind = ValueKind::ConstFloat;
                        c.int_val = rec.vals[0];
                        push_const(std::move(c));
                        return true;
                    }
                    case CST_AGGREGATE: {
                        AirConstant c;
                        c.kind = ValueKind::ConstAggregate;
                        for (uint64_t v : rec.vals) c.elems.push_back(static_cast<uint32_t>(v));
                        push_const(std::move(c));
                        return true;
                    }
                    case CST_STRING:
                    case CST_CSTRING:
                    case CST_DATA: {
                        AirConstant c;
                        c.kind = ValueKind::ConstDataSeq;
                        c.data = rec.vals;
                        if (rec.code == CST_CSTRING) c.data.push_back(0);
                        push_const(std::move(c));
                        return true;
                    }
                    case CST_CE_CAST: {
                        if (rec.vals.size() < 3) { e = "CST_CE_CAST malformed"; return false; }
                        AirConstant c;
                        c.kind = ValueKind::ConstExprCast;
                        c.opcode = static_cast<uint32_t>(rec.vals[0]);
                        // rec.vals[1] = src_type_id, rec.vals[2] = src_val_id
                        c.elems.push_back(static_cast<uint32_t>(rec.vals[2]));
                        push_const(std::move(c));
                        return true;
                    }
                    case CST_CE_BINOP: {
                        if (rec.vals.size() < 3) { e = "CST_CE_BINOP malformed"; return false; }
                        AirConstant c;
                        c.kind = ValueKind::ConstExprBinOp;
                        c.opcode = static_cast<uint32_t>(rec.vals[0]);
                        c.elems.push_back(static_cast<uint32_t>(rec.vals[1]));
                        c.elems.push_back(static_cast<uint32_t>(rec.vals[2]));
                        push_const(std::move(c));
                        return true;
                    }
                    case CST_CE_GEP_OLD:
                    case CST_CE_INBOUNDS_GEP:
                    case CST_CE_GEP: {
                        AirConstant c;
                        c.kind = ValueKind::ConstExprGep;
                        c.gep_inbounds = (rec.code == CST_CE_INBOUNDS_GEP);
                        size_t idx = 0;
                        if (rec.code == CST_CE_GEP && !rec.vals.empty()) {
                            c.gep_inbounds = (rec.vals[0] & 1u) != 0;
                            idx = 1;
                        }
                        // Odd number of remaining operands => first operand is explicit source elem type.
                        if (((rec.vals.size() - idx) & 1u) == 1u && idx < rec.vals.size()) {
                            c.gep_src_type = static_cast<uint32_t>(rec.vals[idx++]);
                        }
                        // Remaining pairs: (op_type_id, op_val_id)
                        while (idx + 1 < rec.vals.size()) {
                            c.elems.push_back(static_cast<uint32_t>(rec.vals[idx + 1]));
                            idx += 2;
                        }
                        push_const(std::move(c));
                        return true;
                    }
                    case CST_INLINEASM_OLD:
                    case CST_INLINEASM_OLD2:
                    case CST_INLINEASM_OLD3:
                    case CST_INLINEASM: {
                        // CST_INLINEASM_OLD/OLD2/OLD3: [flags, asm_len, asm_chars..., constr_len, constr_chars...]
                        // CST_INLINEASM (30):          [fnty, flags, asm_len, asm_chars..., constr_len, constr_chars...]
                        const bool has_fnty = (rec.code == CST_INLINEASM);
                        const size_t min_vals = has_fnty ? 4u : 3u;
                        if (rec.vals.size() < min_vals) {
                            e = "CST_INLINEASM malformed";
                            return false;
                        }
                        size_t idx = 0;
                        uint32_t explicit_fnty = UINT32_MAX;
                        if (has_fnty) {
                            const uint64_t fnty = rec.vals[idx++];
                            if (fnty >= mod_.types.size()) {
                                e = "CST_INLINEASM invalid function type ID";
                                return false;
                            }
                            explicit_fnty = static_cast<uint32_t>(fnty);
                        }
                        const uint64_t flags = rec.vals[idx++];
                        const uint64_t asm_len = rec.vals[idx++];
                        if (asm_len > rec.vals.size() - idx) {
                            e = "CST_INLINEASM asm string out of bounds";
                            return false;
                        }
                        AirConstant c;
                        c.kind = ValueKind::ConstInlineAsm;
                        c.int_val = flags;
                        c.opcode = explicit_fnty;
                        c.has_explicit_fnty = has_fnty;
                        c.inline_asm.reserve(static_cast<size_t>(asm_len));
                        for (uint64_t i = 0; i < asm_len; ++i) {
                            c.inline_asm.push_back(static_cast<char>(rec.vals[idx++] & 0xFFu));
                        }
                        if (idx >= rec.vals.size()) {
                            e = "CST_INLINEASM missing constraint string length";
                            return false;
                        }
                        const uint64_t constr_len = rec.vals[idx++];
                        if (constr_len > rec.vals.size() - idx) {
                            e = "CST_INLINEASM constraint string out of bounds";
                            return false;
                        }
                        c.inline_asm_constraints.reserve(static_cast<size_t>(constr_len));
                        for (uint64_t i = 0; i < constr_len; ++i) {
                            c.inline_asm_constraints.push_back(static_cast<char>(rec.vals[idx++] & 0xFFu));
                        }
                        push_const(std::move(c));
                        return true;
                    }
                    default: {
                        // Preserve value table numbering even for rare const exprs; lowering will flag if used.
                        AirConstant c;
                        c.kind = ValueKind::Invalid;
                        c.opcode = rec.code;
                        push_const(std::move(c));
                        return true;
                    }
                }
            },
            err);
    }

    bool parse_metadata_block(unsigned abbrev_w, size_t end_pos, std::string &err) {
        std::string pending_md_name;
        return walk_block(
            BLK_METADATA, abbrev_w, end_pos,
            [&](uint32_t, unsigned, size_t, std::string &) { return true; },
            [&](const Record &rec, std::string &e) {
                switch (rec.code) {
                    case MD_STRINGS: {
                        if (rec.vals.size() < 2 || !rec.blob_ptr) {
                            e = "MD_STRINGS missing count/offset/blob";
                            return false;
                        }
                        const uint64_t num_strings = rec.vals[0];
                        const uint64_t str_data_off = rec.vals[1];
                        if (str_data_off > rec.blob_len) {
                            e = "MD_STRINGS offset exceeds blob length";
                            return false;
                        }
                        BitReader lbr(rec.blob_ptr, static_cast<size_t>(str_data_off));
                        size_t cur_off = static_cast<size_t>(str_data_off);
                        for (uint64_t i = 0; i < num_strings; ++i) {
                            uint64_t slen = 0;
                            if (!lbr.read_vbr(6, slen)) {
                                e = "MD_STRINGS truncated length VBR6";
                                return false;
                            }
                            if (slen > rec.blob_len - cur_off) {
                                e = "MD_STRINGS string length exceeds blob";
                                return false;
                            }
                            AirMetadata md;
                            md.kind = MdKind::String;
                            md.str.assign(reinterpret_cast<const char *>(rec.blob_ptr + cur_off),
                                          static_cast<size_t>(slen));
                            mod_.metadata.push_back(std::move(md));
                            cur_off += static_cast<size_t>(slen);
                        }
                        return true;
                    }
                    case MD_STRING_OLD: {
                        AirMetadata md;
                        md.kind = MdKind::String;
                        md.str = vals_to_string(rec.vals);
                        mod_.metadata.push_back(std::move(md));
                        return true;
                    }
                    case MD_VALUE: {
                        if (rec.vals.size() < 2) { e = "MD_VALUE malformed"; return false; }
                        AirMetadata md;
                        md.kind = MdKind::Value;
                        md.val_type_id = static_cast<uint32_t>(rec.vals[0]);
                        md.val_id = static_cast<uint32_t>(rec.vals[1]);
                        mod_.metadata.push_back(std::move(md));
                        return true;
                    }
                    case MD_NODE:
                    case MD_DISTINCT_NODE: {
                        AirMetadata md;
                        md.kind = MdKind::Node;
                        md.is_distinct = (rec.code == MD_DISTINCT_NODE);
                        for (uint64_t v : rec.vals) md.operands.push_back(static_cast<uint32_t>(v));
                        mod_.metadata.push_back(std::move(md));
                        return true;
                    }
                    case MD_OLD_NODE:
                    case MD_OLD_FN_NODE: {
                        // LLVM 3.x (Metal 1.x/2.0 e.g. libSDL3.dylib) metadata nodes store
                        // pairs of (type_id, value_id): Metadata type -> 0-based MD slot (+1),
                        // Void type -> null (0), other IR types -> inline ValueAsMetadata.
                        if ((rec.vals.size() & 1u) != 0u) {
                            e = "MD_OLD_NODE odd operand count";
                            return false;
                        }
                        AirMetadata md;
                        md.kind = MdKind::Node;
                        const uint32_t node_idx = static_cast<uint32_t>(mod_.metadata.size());
                        md.operands.reserve(rec.vals.size() / 2u);
                        for (size_t i = 0; i + 1 < rec.vals.size(); i += 2) {
                            const uint64_t raw_tid = rec.vals[i];
                            const uint64_t raw_vid = rec.vals[i + 1];
                            if (raw_tid >= mod_.types.size()) {
                                e = "MD_OLD_NODE invalid type ID";
                                return false;
                            }
                            const uint32_t tid = static_cast<uint32_t>(raw_tid);
                            const uint32_t vid = static_cast<uint32_t>(raw_vid);
                            const TypeKind tk = mod_.types[tid].kind;
                            if (tk == TypeKind::Void) {
                                md.operands.push_back(0u);
                            } else if (tk == TypeKind::Metadata) {
                                md.operands.push_back(vid + 1u);
                            } else {
                                const uint32_t slot = static_cast<uint32_t>(md.operands.size());
                                md.operands.push_back(0u);
                                pending_old_md_values_.push_back({node_idx, slot, tid, vid});
                            }
                        }
                        mod_.metadata.push_back(std::move(md));
                        return true;
                    }
                    case MD_NAME:
                        pending_md_name = vals_to_string(rec.vals);
                        return true;
                    case MD_NAMED_NODE: {
                        std::vector<uint32_t> nodes;
                        for (uint64_t v : rec.vals) {
                            // Named metadata operands are 0-based indices into metadata list (excluding slot 0).
                            nodes.push_back(static_cast<uint32_t>(v) + 1u);
                        }
                        mod_.named_metadata[pending_md_name] = std::move(nodes);
                        pending_md_name.clear();
                        return true;
                    }
                    case MD_KIND:
                    case MD_ATTACHMENT:
                    case MD_GLOBAL_DECL_ATTACHMENT:
                    case MD_INDEX_OFFSET:
                    case MD_INDEX:
                        return true;
                    default:
                        // Other debug-info metadata records (DILocation, etc.) still occupy a metadata slot!
                        mod_.metadata.push_back(AirMetadata{});
                        return true;
                }
            },
            err);
    }

    uint32_t resolve_rel_val(uint32_t cur_vid, uint64_t raw_op, bool &is_fwd) {
        const uint32_t vid = static_cast<uint32_t>(cur_vid - static_cast<uint32_t>(raw_op));
        is_fwd = (raw_op == 0 || vid >= cur_vid);
        return vid;
    }

    uint32_t get_value_type(const AirFunction &fn, uint32_t val_id) const {
        const AirValueRef *ref = mod_.lookup_value(&fn, val_id);
        return ref ? ref->type_id : 0;
    }

    bool parse_function_block(unsigned abbrev_w, size_t end_pos, std::string &err) {
        // Find next non-declaration function in module order.
        AirFunction *fn = nullptr;
        while (next_fn_body_idx_ < mod_.functions.size()) {
            if (!mod_.functions[next_fn_body_idx_].is_declaration) {
                fn = &mod_.functions[next_fn_body_idx_++];
                break;
            }
            next_fn_body_idx_++;
        }
        if (!fn) {
            err = "FUNCTION_BLOCK without matching defined function";
            return false;
        }

        fn->local_value_base = static_cast<uint32_t>(mod_.values.size());
        fn->local_values.clear();
        fn->local_constants.clear();
        fn->inst_locs.clear();
        fn->arg_value_ids.clear();
        fn->arg_type_ids.clear();

        // Populate formal arguments at start of function's local value table.
        if (fn->func_type_id < mod_.types.size()) {
            const AirType &ft = mod_.types[fn->func_type_id];
            for (uint32_t i = 0; i < ft.fields.size(); ++i) {
                const uint32_t vid = fn->local_value_base + static_cast<uint32_t>(fn->local_values.size());
                fn->arg_value_ids.push_back(vid);
                fn->arg_type_ids.push_back(ft.fields[i]);
                fn->local_values.push_back({ValueKind::Argument, ft.fields[i], i});
            }
        }

        uint32_t cur_bb = 0;

        auto cur_next_vid = [&]() -> uint32_t {
            return fn->local_value_base + static_cast<uint32_t>(fn->local_values.size());
        };

        auto pop_val_and_type = [&](const std::vector<uint64_t> &vals, size_t &idx,
                                    uint32_t cur_vid, uint32_t &out_vid, uint32_t &out_tid) -> bool {
            if (idx >= vals.size()) return false;
            const uint64_t raw = vals[idx++];
            bool is_fwd = false;
            out_vid = resolve_rel_val(cur_vid, raw, is_fwd);
            if (is_fwd) {
                if (idx >= vals.size()) return false;
                out_tid = static_cast<uint32_t>(vals[idx++]);
            } else {
                out_tid = get_value_type(*fn, out_vid);
            }
            return true;
        };

        auto emit_inst = [&](AirInst inst, bool has_value, bool is_terminator) -> bool {
            if (cur_bb >= fn->blocks.size()) {
                err = "instruction outside declared basic blocks in " + fn->name;
                return false;
            }
            const uint32_t inst_idx = static_cast<uint32_t>(fn->blocks[cur_bb].insts.size());
            if (has_value) {
                inst.value_id = cur_next_vid();
                const uint32_t loc_idx = static_cast<uint32_t>(fn->inst_locs.size());
                fn->inst_locs.push_back({cur_bb, inst_idx});
                fn->local_values.push_back({ValueKind::Instruction, inst.type_id, loc_idx});
            }
            fn->blocks[cur_bb].insts.push_back(std::move(inst));
            if (is_terminator) {
                ++cur_bb;
            }
            return true;
        };

        return walk_block(
            BLK_FUNCTION, abbrev_w, end_pos,
            [&](uint32_t sid, unsigned saw, size_t sub_end, std::string &e) {
                if (sid == BLK_CONSTANTS) {
                    return parse_constants_block(saw, sub_end, fn, e);
                }
                if (sid == BLK_METADATA) {
                    // Function-local metadata blocks share the module metadata ID sequence!
                    return parse_metadata_block(saw, sub_end, e);
                }
                // Skip VALUE_SYMTAB, METADATA_ATTACHMENT, USELIST inside functions.
                return true;
            },
            [&](const Record &rec, std::string &e) {
                const uint32_t cur_vid = cur_next_vid();
                switch (rec.code) {
                    case FN_DECLAREBLOCKS: {
                        if (rec.vals.empty() || rec.vals[0] > 65536) {
                            e = "invalid FN_DECLAREBLOCKS count";
                            return false;
                        }
                        const size_t n = static_cast<size_t>(rec.vals[0]);
                        fn->blocks.resize(n);
                        for (size_t i = 0; i < n; ++i) fn->blocks[i].index = static_cast<uint32_t>(i);
                        return true;
                    }
                    case FN_INST_BINOP: {
                        size_t idx = 0;
                        uint32_t lhs = 0, lhs_tid = 0, rhs = 0, rhs_tid = 0;
                        if (!pop_val_and_type(rec.vals, idx, cur_vid, lhs, lhs_tid)) {
                            e = "INST_BINOP missing lhs"; return false;
                        }
                        if (idx >= rec.vals.size()) { e = "INST_BINOP missing rhs"; return false; }
                        bool fwd = false;
                        rhs = resolve_rel_val(cur_vid, rec.vals[idx++], fwd);
                        (void)rhs_tid;
                        if (idx >= rec.vals.size()) { e = "INST_BINOP missing opcode"; return false; }
                        AirInst inst;
                        inst.kind = InstKind::BinOp;
                        inst.type_id = lhs_tid;
                        inst.opcode = static_cast<uint32_t>(rec.vals[idx++]);
                        if (idx < rec.vals.size()) inst.flags = static_cast<uint32_t>(rec.vals[idx++]);
                        inst.operands = {lhs, rhs};
                        return emit_inst(std::move(inst), true, false);
                    }
                    case FN_INST_UNOP: {
                        size_t idx = 0;
                        uint32_t op = 0, op_tid = 0;
                        if (!pop_val_and_type(rec.vals, idx, cur_vid, op, op_tid) || idx >= rec.vals.size()) {
                            e = "INST_UNOP malformed"; return false;
                        }
                        AirInst inst;
                        inst.kind = InstKind::UnOp;
                        inst.type_id = op_tid;
                        inst.opcode = static_cast<uint32_t>(rec.vals[idx++]);
                        if (idx < rec.vals.size()) inst.flags = static_cast<uint32_t>(rec.vals[idx++]);
                        inst.operands = {op};
                        return emit_inst(std::move(inst), true, false);
                    }
                    case FN_INST_CAST: {
                        size_t idx = 0;
                        uint32_t src = 0, src_tid = 0;
                        if (!pop_val_and_type(rec.vals, idx, cur_vid, src, src_tid) || idx + 1 >= rec.vals.size()) {
                            e = "INST_CAST malformed"; return false;
                        }
                        AirInst inst;
                        inst.kind = InstKind::Cast;
                        inst.type_id = static_cast<uint32_t>(rec.vals[idx++]);
                        inst.opcode = static_cast<uint32_t>(rec.vals[idx++]);
                        inst.operands = {src};
                        return emit_inst(std::move(inst), true, false);
                    }
                    case FN_INST_CMP:
                    case FN_INST_CMP2: {
                        size_t idx = 0;
                        uint32_t lhs = 0, lhs_tid = 0;
                        if (!pop_val_and_type(rec.vals, idx, cur_vid, lhs, lhs_tid) || idx + 1 >= rec.vals.size()) {
                            e = "INST_CMP malformed"; return false;
                        }
                        bool fwd = false;
                        const uint32_t rhs = resolve_rel_val(cur_vid, rec.vals[idx++], fwd);
                        const uint32_t pred = static_cast<uint32_t>(rec.vals[idx++]);
                        AirInst inst;
                        inst.kind = InstKind::Cmp;
                        inst.opcode = pred;
                        if (idx < rec.vals.size()) inst.flags = static_cast<uint32_t>(rec.vals[idx++]);
                        // Result type is i1 (or <N x i1> if vector operand).
                        uint32_t i1_tid = 0;
                        for (uint32_t t = 0; t < mod_.types.size(); ++t) {
                            if (mod_.types[t].kind == TypeKind::Integer && mod_.types[t].bit_width == 1) {
                                i1_tid = t; break;
                            }
                        }
                        if (i1_tid == 0 && (mod_.types.empty() || mod_.types[0].kind != TypeKind::Integer || mod_.types[0].bit_width != 1)) {
                            i1_tid = static_cast<uint32_t>(mod_.types.size());
                            mod_.types.push_back(make_type(TypeKind::Integer, 1));
                        }
                        if (lhs_tid < mod_.types.size() && mod_.types[lhs_tid].kind == TypeKind::Vector) {
                            const uint64_t cnt = mod_.types[lhs_tid].count;
                            uint32_t vec_i1 = 0;
                            bool found = false;
                            for (uint32_t t = 0; t < mod_.types.size(); ++t) {
                                if (mod_.types[t].kind == TypeKind::Vector &&
                                    mod_.types[t].count == cnt &&
                                    mod_.types[t].elem_type == i1_tid) {
                                    vec_i1 = t; found = true; break;
                                }
                            }
                            if (!found) {
                                vec_i1 = static_cast<uint32_t>(mod_.types.size());
                                AirType vt; vt.kind = TypeKind::Vector; vt.count = cnt; vt.elem_type = i1_tid;
                                mod_.types.push_back(std::move(vt));
                            }
                            inst.type_id = vec_i1;
                        } else {
                            inst.type_id = i1_tid;
                        }
                        inst.operands = {lhs, rhs};
                        return emit_inst(std::move(inst), true, false);
                    }
                    case FN_INST_SELECT:
                    case FN_INST_VSELECT: {
                        size_t idx = 0;
                        uint32_t tv = 0, t_tid = 0;
                        if (!pop_val_and_type(rec.vals, idx, cur_vid, tv, t_tid) || idx >= rec.vals.size()) {
                            e = "INST_SELECT missing false val"; return false;
                        }
                        bool fwd = false;
                        const uint32_t fv = resolve_rel_val(cur_vid, rec.vals[idx++], fwd);
                        uint32_t cv = 0, c_tid = 0;
                        if (rec.code == FN_INST_VSELECT) {
                            if (!pop_val_and_type(rec.vals, idx, cur_vid, cv, c_tid)) {
                                e = "INST_VSELECT missing cond"; return false;
                            }
                        } else {
                            if (idx >= rec.vals.size()) { e = "INST_SELECT missing cond"; return false; }
                            cv = resolve_rel_val(cur_vid, rec.vals[idx++], fwd);
                        }
                        AirInst inst;
                        inst.kind = InstKind::Select;
                        inst.type_id = t_tid;
                        if (idx < rec.vals.size()) inst.flags = static_cast<uint32_t>(rec.vals[idx++]);
                        inst.operands = {cv, tv, fv};
                        return emit_inst(std::move(inst), true, false);
                    }
                    case FN_INST_EXTRACTELT: {
                        size_t idx = 0;
                        uint32_t vec = 0, vec_tid = 0, elt = 0, elt_tid = 0;
                        if (!pop_val_and_type(rec.vals, idx, cur_vid, vec, vec_tid) ||
                            !pop_val_and_type(rec.vals, idx, cur_vid, elt, elt_tid)) {
                            e = "INST_EXTRACTELT malformed"; return false;
                        }
                        AirInst inst;
                        inst.kind = InstKind::ExtractElement;
                        inst.type_id = (vec_tid < mod_.types.size()) ? mod_.types[vec_tid].elem_type : 0;
                        inst.operands = {vec, elt};
                        return emit_inst(std::move(inst), true, false);
                    }
                    case FN_INST_INSERTELT: {
                        size_t idx = 0;
                        uint32_t vec = 0, vec_tid = 0, elt_idx = 0, elt_idx_tid = 0;
                        if (!pop_val_and_type(rec.vals, idx, cur_vid, vec, vec_tid) || idx >= rec.vals.size()) {
                            e = "INST_INSERTELT malformed"; return false;
                        }
                        bool fwd = false;
                        const uint32_t val = resolve_rel_val(cur_vid, rec.vals[idx++], fwd);
                        if (!pop_val_and_type(rec.vals, idx, cur_vid, elt_idx, elt_idx_tid)) {
                            e = "INST_INSERTELT missing index"; return false;
                        }
                        AirInst inst;
                        inst.kind = InstKind::InsertElement;
                        inst.type_id = vec_tid;
                        inst.operands = {vec, val, elt_idx};
                        return emit_inst(std::move(inst), true, false);
                    }
                    case FN_INST_SHUFFLEVEC: {
                        size_t idx = 0;
                        uint32_t v1 = 0, v1_tid = 0, mask = 0, mask_tid = 0;
                        if (!pop_val_and_type(rec.vals, idx, cur_vid, v1, v1_tid) || idx >= rec.vals.size()) {
                            e = "INST_SHUFFLEVEC malformed"; return false;
                        }
                        bool fwd = false;
                        const uint32_t v2 = resolve_rel_val(cur_vid, rec.vals[idx++], fwd);
                        if (!pop_val_and_type(rec.vals, idx, cur_vid, mask, mask_tid)) {
                            e = "INST_SHUFFLEVEC missing mask"; return false;
                        }
                        AirInst inst;
                        inst.kind = InstKind::ShuffleVector;
                        // Result vector has element type of v1 and count of mask.
                        const uint32_t elem_tid = (v1_tid < mod_.types.size()) ? mod_.types[v1_tid].elem_type : 0;
                        const uint64_t res_cnt = (mask_tid < mod_.types.size()) ? mod_.types[mask_tid].count : 0;
                        uint32_t res_tid = v1_tid;
                        if (res_cnt > 0) {
                            bool found = false;
                            for (uint32_t t = 0; t < mod_.types.size(); ++t) {
                                if (mod_.types[t].kind == TypeKind::Vector &&
                                    mod_.types[t].elem_type == elem_tid &&
                                    mod_.types[t].count == res_cnt) {
                                    res_tid = t; found = true; break;
                                }
                            }
                            if (!found) {
                                res_tid = static_cast<uint32_t>(mod_.types.size());
                                AirType vt; vt.kind = TypeKind::Vector; vt.elem_type = elem_tid; vt.count = res_cnt;
                                mod_.types.push_back(std::move(vt));
                            }
                        }
                        inst.type_id = res_tid;
                        inst.operands = {v1, v2, mask};
                        return emit_inst(std::move(inst), true, false);
                    }
                    case FN_INST_EXTRACTVAL: {
                        size_t idx = 0;
                        uint32_t agg = 0, agg_tid = 0;
                        if (!pop_val_and_type(rec.vals, idx, cur_vid, agg, agg_tid) || idx >= rec.vals.size()) {
                            e = "INST_EXTRACTVAL malformed"; return false;
                        }
                        AirInst inst;
                        inst.kind = InstKind::ExtractValue;
                        inst.operands = {agg};
                        uint32_t t = agg_tid;
                        while (idx < rec.vals.size()) {
                            const uint32_t fi = static_cast<uint32_t>(rec.vals[idx++]);
                            inst.indices.push_back(fi);
                            if (t < mod_.types.size()) {
                                if (mod_.types[t].kind == TypeKind::Struct && fi < mod_.types[t].fields.size())
                                    t = mod_.types[t].fields[fi];
                                else if (mod_.types[t].kind == TypeKind::Array)
                                    t = mod_.types[t].elem_type;
                            }
                        }
                        inst.type_id = t;
                        return emit_inst(std::move(inst), true, false);
                    }
                    case FN_INST_INSERTVAL: {
                        size_t idx = 0;
                        uint32_t agg = 0, agg_tid = 0, val = 0, val_tid = 0;
                        if (!pop_val_and_type(rec.vals, idx, cur_vid, agg, agg_tid) ||
                            !pop_val_and_type(rec.vals, idx, cur_vid, val, val_tid) || idx >= rec.vals.size()) {
                            e = "INST_INSERTVAL malformed"; return false;
                        }
                        AirInst inst;
                        inst.kind = InstKind::InsertValue;
                        inst.type_id = agg_tid;
                        inst.operands = {agg, val};
                        while (idx < rec.vals.size()) {
                            inst.indices.push_back(static_cast<uint32_t>(rec.vals[idx++]));
                        }
                        return emit_inst(std::move(inst), true, false);
                    }
                    case FN_INST_ALLOCA: {
                        if (rec.vals.size() < 4) { e = "INST_ALLOCA malformed"; return false; }
                        const uint32_t op0_tid = static_cast<uint32_t>(rec.vals[0]);
                        const uint32_t size_val = static_cast<uint32_t>(rec.vals[2]);
                        const uint64_t align_flags = rec.vals[3];
                        const bool explicit_type = (align_flags & (1u << 6)) != 0;
                        uint32_t alloc_tid = op0_tid;
                        uint32_t ptr_tid = op0_tid;
                        if (explicit_type) {
                            alloc_tid = op0_tid;
                            ptr_tid = ensure_pointer_type(alloc_tid, 0);
                        } else if (op0_tid < mod_.types.size() && mod_.types[op0_tid].kind == TypeKind::Pointer) {
                            alloc_tid = mod_.types[op0_tid].elem_type;
                            ptr_tid = op0_tid;
                        }
                        const uint32_t align_enc = static_cast<uint32_t>((align_flags & 0x1Fu) | ((align_flags >> 3) & 0xFFE0u));
                        AirInst inst;
                        inst.kind = InstKind::Alloca;
                        inst.type_id = ptr_tid;
                        inst.aux_type_id = alloc_tid;
                        inst.alignment = decode_bitcode_alignment(align_enc);
                        inst.operands = {size_val};
                        return emit_inst(std::move(inst), true, false);
                    }
                    case FN_INST_LOAD: {
                        size_t idx = 0;
                        uint32_t ptr = 0, ptr_tid = 0;
                        if (!pop_val_and_type(rec.vals, idx, cur_vid, ptr, ptr_tid)) {
                            e = "INST_LOAD malformed"; return false;
                        }
                        uint32_t res_tid = 0;
                        // Modern LLVM bitcode (AIR 2.x) includes explicit result type when 3+ operands remain.
                        if (idx + 2 < rec.vals.size()) {
                            res_tid = static_cast<uint32_t>(rec.vals[idx++]);
                        } else if (ptr_tid < mod_.types.size() && mod_.types[ptr_tid].kind == TypeKind::Pointer) {
                            res_tid = mod_.types[ptr_tid].elem_type;
                        }
                        const uint32_t align_enc = idx < rec.vals.size() ? static_cast<uint32_t>(rec.vals[idx++]) : 0;
                        const bool is_vol = idx < rec.vals.size() ? (rec.vals[idx++] != 0) : false;
                        AirInst inst;
                        inst.kind = InstKind::Load;
                        inst.type_id = res_tid;
                        inst.alignment = decode_bitcode_alignment(align_enc);
                        inst.is_volatile = is_vol;
                        inst.operands = {ptr};
                        return emit_inst(std::move(inst), true, false);
                    }
                    case FN_INST_STORE:
                    case FN_INST_STORE_OLD: {
                        size_t idx = 0;
                        uint32_t ptr = 0, ptr_tid = 0, val = 0, val_tid = 0;
                        if (!pop_val_and_type(rec.vals, idx, cur_vid, ptr, ptr_tid)) {
                            e = "INST_STORE malformed"; return false;
                        }
                        if (rec.code == FN_INST_STORE_OLD) {
                            // LLVM before 3.7: the value never carries a type, it is the pointer's element type.
                            if (idx >= rec.vals.size()) { e = "INST_STORE malformed"; return false; }
                            bool fwd = false;
                            val = resolve_rel_val(cur_vid, rec.vals[idx++], fwd);
                        } else if (!pop_val_and_type(rec.vals, idx, cur_vid, val, val_tid)) {
                            e = "INST_STORE malformed"; return false;
                        }
                        const uint32_t align_enc = idx < rec.vals.size() ? static_cast<uint32_t>(rec.vals[idx++]) : 0;
                        const bool is_vol = idx < rec.vals.size() ? (rec.vals[idx++] != 0) : false;
                        AirInst inst;
                        inst.kind = InstKind::Store;
                        inst.type_id = 0;
                        inst.alignment = decode_bitcode_alignment(align_enc);
                        inst.is_volatile = is_vol;
                        inst.operands = {ptr, val};
                        return emit_inst(std::move(inst), false, false);
                    }
                    case FN_INST_GEP:
                    case FN_INST_GEP_OLD:
                    case FN_INST_INBOUNDS_GEP_OLD: {
                        size_t idx = 0;
                        bool inbounds = (rec.code == FN_INST_INBOUNDS_GEP_OLD);
                        uint32_t src_elem_tid = 0;
                        if (rec.code == FN_INST_GEP) {
                            if (rec.vals.size() < 3) { e = "INST_GEP malformed"; return false; }
                            inbounds = (rec.vals[idx++] & 1u) != 0;
                            src_elem_tid = static_cast<uint32_t>(rec.vals[idx++]);
                        }
                        uint32_t base_ptr = 0, base_ptr_tid = 0;
                        if (!pop_val_and_type(rec.vals, idx, cur_vid, base_ptr, base_ptr_tid)) {
                            e = "INST_GEP missing base pointer"; return false;
                        }
                        if (src_elem_tid == 0 && base_ptr_tid < mod_.types.size() &&
                            mod_.types[base_ptr_tid].kind == TypeKind::Pointer) {
                            src_elem_tid = mod_.types[base_ptr_tid].elem_type;
                        }
                        AirInst inst;
                        inst.kind = InstKind::Gep;
                        inst.inbounds = inbounds;
                        inst.aux_type_id = src_elem_tid;
                        inst.operands.push_back(base_ptr);
                        uint32_t cur_elem_tid = src_elem_tid;
                        bool first_idx = true;
                        while (idx < rec.vals.size()) {
                            uint32_t iv = 0, iv_tid = 0;
                            if (!pop_val_and_type(rec.vals, idx, cur_vid, iv, iv_tid)) {
                                e = "INST_GEP malformed index"; return false;
                            }
                            inst.operands.push_back(iv);
                            if (first_idx) {
                                first_idx = false;
                            } else if (cur_elem_tid < mod_.types.size()) {
                                const AirType &et = mod_.types[cur_elem_tid];
                                if (et.kind == TypeKind::Array || et.kind == TypeKind::Vector) {
                                    cur_elem_tid = et.elem_type;
                                } else if (et.kind == TypeKind::Struct) {
                                    const AirConstant *c = mod_.lookup_constant(fn, iv);
                                    uint32_t fi = (c && c->kind == ValueKind::ConstInt)
                                                      ? static_cast<uint32_t>(c->int_val)
                                                      : 0;
                                    if (fi < et.fields.size()) cur_elem_tid = et.fields[fi];
                                }
                            }
                        }
                        const uint32_t as = (base_ptr_tid < mod_.types.size() &&
                                             mod_.types[base_ptr_tid].kind == TypeKind::Pointer)
                                                ? mod_.types[base_ptr_tid].addr_space
                                                : 0;
                        inst.type_id = ensure_pointer_type(cur_elem_tid, as);
                        return emit_inst(std::move(inst), true, false);
                    }
                    case FN_INST_CALL: {
                        if (rec.vals.size() < 3) { e = "INST_CALL malformed"; return false; }
                        size_t idx = 0;
                        (void)rec.vals[idx++]; // param_attr_id
                        const uint64_t ccinfo = rec.vals[idx++];
                        uint32_t fmf = 0;
                        if (ccinfo & (1ull << 17)) {
                            if (idx >= rec.vals.size()) { e = "INST_CALL missing FMF"; return false; }
                            fmf = static_cast<uint32_t>(rec.vals[idx++]);
                        }
                        uint32_t explicit_ftid = 0;
                        if (ccinfo & (1ull << 15)) {
                            if (idx >= rec.vals.size()) { e = "INST_CALL missing explicit fn type"; return false; }
                            explicit_ftid = static_cast<uint32_t>(rec.vals[idx++]);
                        }
                        uint32_t callee = 0, callee_tid = 0;
                        if (!pop_val_and_type(rec.vals, idx, cur_vid, callee, callee_tid)) {
                            e = "INST_CALL missing callee"; return false;
                        }
                        uint32_t ftid = explicit_ftid;
                        if (ftid == 0 && callee_tid < mod_.types.size()) {
                            if (mod_.types[callee_tid].kind == TypeKind::Pointer && !mod_.types[callee_tid].is_opaque_ptr)
                                ftid = mod_.types[callee_tid].elem_type;
                            else if (mod_.types[callee_tid].kind == TypeKind::Function)
                                ftid = callee_tid;
                        }
                        if (ftid == 0) {
                            if (const AirConstant *cc = mod_.lookup_constant(fn, callee);
                                cc && cc->kind == ValueKind::ConstInlineAsm && cc->has_explicit_fnty &&
                                cc->opcode < mod_.types.size() &&
                                mod_.types[cc->opcode].kind == TypeKind::Function) {
                                ftid = cc->opcode;
                            }
                        }
                        const AirType *ft = (ftid < mod_.types.size() && mod_.types[ftid].kind == TypeKind::Function)
                                                ? &mod_.types[ftid]
                                                : nullptr;
                        AirInst inst;
                        inst.kind = InstKind::Call;
                        inst.flags = fmf;
                        inst.aux_type_id = ftid;
                        inst.callee_val_id = callee;
                        inst.type_id = ft ? ft->elem_type : 0;

                        size_t param_i = 0;
                        while (idx < rec.vals.size()) {
                            const bool is_vararg_extra = ft && param_i >= ft->fields.size();
                            if (is_vararg_extra) {
                                uint32_t av = 0, at = 0;
                                if (!pop_val_and_type(rec.vals, idx, cur_vid, av, at)) break;
                                inst.operands.push_back(av);
                            } else {
                                bool fwd = false;
                                const uint32_t av = resolve_rel_val(cur_vid, rec.vals[idx++], fwd);
                                inst.operands.push_back(av);
                            }
                            ++param_i;
                        }
                        const bool is_void = !ft || (ft->elem_type < mod_.types.size() &&
                                                     mod_.types[ft->elem_type].kind == TypeKind::Void);
                        return emit_inst(std::move(inst), !is_void, false);
                    }
                    case FN_INST_PHI: {
                        if (rec.vals.empty()) { e = "INST_PHI empty"; return false; }
                        AirInst inst;
                        inst.kind = InstKind::Phi;
                        inst.type_id = static_cast<uint32_t>(rec.vals[0]);
                        for (size_t i = 1; i + 1 < rec.vals.size(); i += 2) {
                            const int64_t rel = decode_svbr(rec.vals[i]);
                            const uint32_t val_id = static_cast<uint32_t>(static_cast<int64_t>(cur_vid) - rel);
                            const uint32_t bb_idx = static_cast<uint32_t>(rec.vals[i + 1]);
                            inst.phi.push_back({val_id, bb_idx});
                        }
                        return emit_inst(std::move(inst), true, false);
                    }
                    case FN_INST_RET: {
                        AirInst inst;
                        inst.kind = InstKind::Ret;
                        if (!rec.vals.empty()) {
                            size_t idx = 0;
                            uint32_t rv = 0, rt = 0;
                            if (!pop_val_and_type(rec.vals, idx, cur_vid, rv, rt)) {
                                e = "INST_RET malformed"; return false;
                            }
                            inst.operands = {rv};
                        }
                        return emit_inst(std::move(inst), false, true);
                    }
                    case FN_INST_BR: {
                        if (rec.vals.empty()) { e = "INST_BR empty"; return false; }
                        AirInst inst;
                        inst.kind = InstKind::Br;
                        if (rec.vals.size() == 1) {
                            inst.br_is_cond = false;
                            inst.br_true_bb = static_cast<uint32_t>(rec.vals[0]);
                        } else if (rec.vals.size() >= 3) {
                            inst.br_is_cond = true;
                            inst.br_true_bb = static_cast<uint32_t>(rec.vals[0]);
                            inst.br_false_bb = static_cast<uint32_t>(rec.vals[1]);
                            bool fwd = false;
                            inst.br_cond_val = resolve_rel_val(cur_vid, rec.vals[2], fwd);
                        } else {
                            e = "INST_BR invalid operand count"; return false;
                        }
                        return emit_inst(std::move(inst), false, true);
                    }
                    case FN_INST_SWITCH: {
                        if (rec.vals.size() < 3) { e = "INST_SWITCH malformed"; return false; }
                        AirInst inst;
                        inst.kind = InstKind::Switch;
                        // Standard LLVM SWITCH: [type_id, cond_rel, default_bb, (case_val_id, case_bb)...]
                        // or new format if (type_id >> 16) == 1.
                        const uint64_t f0 = rec.vals[0];
                        if ((f0 >> 16) == 1) {
                            // Old packed range format (rare in AIR 2.x)
                            e = "unsupported legacy packed INST_SWITCH format";
                            return false;
                        }
                        bool fwd = false;
                        inst.operands = {resolve_rel_val(cur_vid, rec.vals[1], fwd)};
                        inst.br_false_bb = static_cast<uint32_t>(rec.vals[2]);
                        for (size_t i = 3; i + 1 < rec.vals.size(); i += 2) {
                            const uint32_t c_vid = static_cast<uint32_t>(rec.vals[i]);
                            const uint32_t c_bb = static_cast<uint32_t>(rec.vals[i + 1]);
                            const AirConstant *c = mod_.lookup_constant(fn, c_vid);
                            const uint64_t cv = (c && c->kind == ValueKind::ConstInt) ? c->int_val : 0;
                            inst.sw_cases.push_back({cv, c_bb});
                        }
                        return emit_inst(std::move(inst), false, true);
                    }
                    case FN_INST_UNREACHABLE: {
                        AirInst inst;
                        inst.kind = InstKind::Unreachable;
                        return emit_inst(std::move(inst), false, true);
                    }
                    case FN_INST_FREEZE: {
                        size_t idx = 0;
                        uint32_t v = 0, tid = 0;
                        if (!pop_val_and_type(rec.vals, idx, cur_vid, v, tid)) {
                            e = "INST_FREEZE malformed"; return false;
                        }
                        // Represent freeze as identity Cast (opcode = 0xFFFF) so value IDs match 1:1.
                        AirInst inst;
                        inst.kind = InstKind::Cast;
                        inst.type_id = tid;
                        inst.opcode = 0xFFFFu; // Freeze / identity
                        inst.operands = {v};
                        return emit_inst(std::move(inst), true, false);
                    }
                    case FN_INST_FENCE: {
                        AirInst inst;
                        inst.kind = InstKind::Fence;
                        // LLVM bitcode FUNC_CODE_INST_FENCE: [ordering, synchscope]
                        // ordering: 0=NotAtomic, 1=Unordered, 2=Monotonic(Relaxed), 3=Acquire,
                        //           4=Release, 5=AcqRel, 6=SeqCst
                        // synchscope: 0=singlethread, 1=cross-thread (system/device)
                        inst.opcode = rec.vals.size() > 0 ? static_cast<uint32_t>(rec.vals[0]) : 6u;
                        inst.flags  = rec.vals.size() > 1 ? static_cast<uint32_t>(rec.vals[1]) : 1u;
                        return emit_inst(std::move(inst), false, false);
                    }
                    case FN_INST_ATOMICRMW_OLD:
                    case FN_INST_ATOMICRMW: {
                        size_t idx = 0;
                        uint32_t ptr = 0, ptr_tid = 0, val = 0, val_tid = 0;
                        if (!pop_val_and_type(rec.vals, idx, cur_vid, ptr, ptr_tid)) {
                            e = "INST_ATOMICRMW missing ptr"; return false;
                        }
                        if (rec.code == FN_INST_ATOMICRMW) {
                            if (!pop_val_and_type(rec.vals, idx, cur_vid, val, val_tid)) {
                                e = "INST_ATOMICRMW missing val"; return false;
                            }
                        } else {
                            if (idx >= rec.vals.size()) { e = "INST_ATOMICRMW_OLD missing val"; return false; }
                            bool fwd = false;
                            val = resolve_rel_val(cur_vid, rec.vals[idx++], fwd);
                            val_tid = get_value_type(*fn, val);
                        }
                        AirInst inst;
                        inst.kind = InstKind::AtomicRmw;
                        inst.type_id = val_tid;
                        inst.opcode = idx < rec.vals.size() ? static_cast<uint32_t>(rec.vals[idx++]) : 0;
                        inst.operands = {ptr, val};
                        return emit_inst(std::move(inst), true, false);
                    }
                    case FN_INST_CMPXCHG_OLD:
                    case FN_INST_CMPXCHG: {
                        size_t idx = 0;
                        uint32_t ptr = 0, ptr_tid = 0, cmp = 0, cmp_tid = 0;
                        if (!pop_val_and_type(rec.vals, idx, cur_vid, ptr, ptr_tid) ||
                            !pop_val_and_type(rec.vals, idx, cur_vid, cmp, cmp_tid) || idx >= rec.vals.size()) {
                            e = "INST_CMPXCHG malformed"; return false;
                        }
                        bool fwd = false;
                        const uint32_t nw = resolve_rel_val(cur_vid, rec.vals[idx++], fwd);
                        // Result is { val_type, i1 }
                        uint32_t i1_tid = 0;
                        for (uint32_t t = 0; t < mod_.types.size(); ++t) {
                            if (mod_.types[t].kind == TypeKind::Integer && mod_.types[t].bit_width == 1) {
                                i1_tid = t; break;
                            }
                        }
                        AirType st;
                        st.kind = TypeKind::Struct;
                        st.fields = {cmp_tid, i1_tid};
                        const uint32_t res_tid = static_cast<uint32_t>(mod_.types.size());
                        mod_.types.push_back(std::move(st));
                        AirInst inst;
                        inst.kind = InstKind::CmpXchg;
                        inst.type_id = res_tid;
                        inst.operands = {ptr, cmp, nw};
                        return emit_inst(std::move(inst), true, false);
                    }
                    default:
                        // Debug / annotation records inside FUNCTION_BLOCK (e.g. DEBUG_LOC=32, DEBUG_LOC_AGAIN=33)
                        if (rec.code == 32 || rec.code == 33 || rec.code == 45 || rec.code == 55) {
                            return true;
                        }
                        e = "unsupported LLVM FUNCTION_BLOCK record code " + std::to_string(rec.code) +
                            " in function " + fn->name;
                        return false;
                }
            },
            err);
    }

    bool parse_value_symtab_block(unsigned abbrev_w, size_t end_pos, std::string &err) {
        return walk_block(
            BLK_VALUE_SYMTAB, abbrev_w, end_pos,
            [&](uint32_t, unsigned, size_t, std::string &) { return true; },
            [&](const Record &rec, std::string &) {
                uint32_t vid = 0;
                size_t name_start = 0;
                if (rec.code == VST_ENTRY) {
                    if (rec.vals.size() < 2) return true;
                    vid = static_cast<uint32_t>(rec.vals[0]);
                    name_start = 1;
                } else if (rec.code == VST_FNENTRY) {
                    // LLVM bitcode v1 FNENTRY: [valueid, func_bitcode_offset, namechar x N]
                    if (rec.vals.size() < 3) return true;
                    vid = static_cast<uint32_t>(rec.vals[0]);
                    name_start = 2;
                } else {
                    return true;
                }
                if (vid >= mod_.values.size()) return true;
                std::string name;
                name.reserve(rec.vals.size() - name_start);
                for (size_t i = name_start; i < rec.vals.size(); ++i) {
                    name.push_back(static_cast<char>(rec.vals[i] & 0xFFu));
                }
                const AirValueRef &ref = mod_.values[vid];
                if (ref.kind == ValueKind::Function && ref.index < mod_.functions.size()) {
                    if (mod_.functions[ref.index].name.empty()) {
                        mod_.functions[ref.index].name = std::move(name);
                    }
                } else if (ref.kind == ValueKind::GlobalVar && ref.index < mod_.globals.size()) {
                    if (mod_.globals[ref.index].name.empty()) {
                        mod_.globals[ref.index].name = std::move(name);
                    }
                }
                return true;
            },
            err);
    }

    bool parse_module_block(unsigned abbrev_w, size_t end_pos, std::string &err) {
        return walk_block(
            BLK_MODULE, abbrev_w, end_pos,
            [&](uint32_t sid, unsigned saw, size_t sub_end, std::string &e) {
                switch (sid) {
                    case BLK_BLOCKINFO:
                        return parse_blockinfo_block(saw, sub_end, e);
                    case BLK_TYPE_NEW:
                        return parse_type_block(saw, sub_end, e);
                    case BLK_CONSTANTS:
                        return parse_constants_block(saw, sub_end, nullptr, e);
                    case BLK_VALUE_SYMTAB:
                        return parse_value_symtab_block(saw, sub_end, e);
                    case BLK_METADATA:
                        return parse_metadata_block(saw, sub_end, e);
                    case BLK_FUNCTION:
                        return parse_function_block(saw, sub_end, e);
                    default:
                        // PARAMATTR, PARAMATTR_GROUP, METADATA_ATTACHMENT, USELIST
                        return true;
                }
            },
            [&](const Record &rec, std::string &e) {
                switch (rec.code) {
                    case MOD_VERSION:
                        if (!rec.vals.empty()) mod_version_ = static_cast<uint32_t>(rec.vals[0]);
                        return true;
                    case MOD_TRIPLE:
                        mod_.target_triple = vals_to_string(rec.vals);
                        return true;
                    case MOD_DATALAYOUT:
                        mod_.data_layout = vals_to_string(rec.vals);
                        return true;
                    case MOD_SOURCE_FILENAME:
                        mod_.source_filename = vals_to_string(rec.vals);
                        return true;
                    case MOD_SECTIONNAME:
                        mod_.sections.push_back(vals_to_string(rec.vals));
                        return true;
                    case MOD_GLOBALVAR: {
                        size_t idx = 0;
                        std::string name;
                        if (mod_version_ >= 2) {
                            if (rec.vals.size() < 4) { e = "GLOBALVAR v2 malformed"; return false; }
                            name = strtab_slice(rec.vals[0], rec.vals[1]);
                            idx = 2;
                        } else if (rec.vals.size() < 2) {
                            e = "GLOBALVAR v1 malformed"; return false;
                        }
                        const uint32_t raw_tid = static_cast<uint32_t>(rec.vals[idx++]);
                        const uint64_t flags = rec.vals[idx++];
                        const bool is_const = (flags & 1u) != 0;
                        const bool explicit_type = (flags & 2u) != 0;
                        const uint32_t addr_space = static_cast<uint32_t>(flags >> 2);
                        const uint32_t init_id = idx < rec.vals.size() ? static_cast<uint32_t>(rec.vals[idx++]) : 0;
                        (void)(idx < rec.vals.size() ? rec.vals[idx++] : 0); // linkage
                        const uint32_t align_enc = idx < rec.vals.size() ? static_cast<uint32_t>(rec.vals[idx++]) : 0;
                        const uint32_t sec_idx = idx < rec.vals.size() ? static_cast<uint32_t>(rec.vals[idx++]) : 0;

                        uint32_t val_tid = raw_tid;
                        uint32_t ptr_tid = raw_tid;
                        if (explicit_type) {
                            val_tid = raw_tid;
                            ptr_tid = ensure_pointer_type(val_tid, addr_space);
                        } else if (raw_tid < mod_.types.size() && mod_.types[raw_tid].kind == TypeKind::Pointer) {
                            val_tid = mod_.types[raw_tid].elem_type;
                            ptr_tid = raw_tid;
                        }

                        AirGlobalVar gv;
                        gv.name = std::move(name);
                        gv.value_id = static_cast<uint32_t>(mod_.values.size());
                        gv.ptr_type_id = ptr_tid;
                        gv.value_type_id = val_tid;
                        gv.addr_space = addr_space;
                        gv.is_const = is_const;
                        gv.init_val_id = init_id;
                        gv.alignment = decode_bitcode_alignment(align_enc);
                        if (sec_idx > 0 && sec_idx <= mod_.sections.size()) {
                            gv.section = mod_.sections[sec_idx - 1];
                        }
                        const uint32_t gidx = static_cast<uint32_t>(mod_.globals.size());
                        mod_.globals.push_back(std::move(gv));
                        mod_.values.push_back({ValueKind::GlobalVar, ptr_tid, gidx});
                        return true;
                    }
                    case MOD_FUNCTION: {
                        size_t idx = 0;
                        std::string name;
                        if (mod_version_ >= 2) {
                            if (rec.vals.size() < 5) { e = "FUNCTION v2 malformed"; return false; }
                            name = strtab_slice(rec.vals[0], rec.vals[1]);
                            idx = 2;
                        } else if (rec.vals.size() < 3) {
                            e = "FUNCTION v1 malformed"; return false;
                        }
                        const uint32_t raw_tid = static_cast<uint32_t>(rec.vals[idx++]);
                        (void)(idx < rec.vals.size() ? rec.vals[idx++] : 0); // cc
                        const bool is_proto = (idx < rec.vals.size()) && (rec.vals[idx++] != 0);
                        (void)(idx < rec.vals.size() ? rec.vals[idx++] : 0); // linkage
                        (void)(idx < rec.vals.size() ? rec.vals[idx++] : 0); // paramattr
                        (void)(idx < rec.vals.size() ? rec.vals[idx++] : 0); // align
                        const uint32_t sec_idx = idx < rec.vals.size() ? static_cast<uint32_t>(rec.vals[idx++]) : 0;

                        uint32_t fn_tid = raw_tid;
                        uint32_t ptr_tid = raw_tid;
                        if (raw_tid < mod_.types.size() && mod_.types[raw_tid].kind == TypeKind::Pointer) {
                            fn_tid = mod_.types[raw_tid].elem_type;
                            ptr_tid = raw_tid;
                        } else {
                            ptr_tid = ensure_pointer_type(fn_tid, 0);
                        }

                        AirFunction fn;
                        fn.name = std::move(name);
                        fn.value_id = static_cast<uint32_t>(mod_.values.size());
                        fn.func_type_id = fn_tid;
                        fn.ptr_type_id = ptr_tid;
                        fn.is_declaration = is_proto;
                        if (sec_idx > 0 && sec_idx <= mod_.sections.size()) {
                            fn.section = mod_.sections[sec_idx - 1];
                        }
                        const uint32_t fidx = static_cast<uint32_t>(mod_.functions.size());
                        mod_.functions.push_back(std::move(fn));
                        mod_.values.push_back({ValueKind::Function, ptr_tid, fidx});
                        return true;
                    }
                    default:
                        return true;
                }
            },
            err);
    }
};

} // namespace

// AirModule helper implementations
const AirInst *AirFunction::get_inst(uint32_t val_id) const {
    if (val_id < local_value_base) return nullptr;
    const uint32_t lidx = val_id - local_value_base;
    if (lidx >= local_values.size()) return nullptr;
    const auto &ref = local_values[lidx];
    if (ref.kind != ValueKind::Instruction || ref.index >= inst_locs.size()) return nullptr;
    const auto [bb, ii] = inst_locs[ref.index];
    return &blocks[bb].insts[ii];
}

const AirValueRef *AirModule::lookup_value(const AirFunction *fn, uint32_t val_id) const {
    if (val_id < values.size()) return &values[val_id];
    if (fn && val_id >= fn->local_value_base) {
        const uint32_t lidx = val_id - fn->local_value_base;
        if (lidx < fn->local_values.size()) return &fn->local_values[lidx];
    }
    return nullptr;
}

const AirConstant *AirModule::lookup_constant(const AirFunction *fn, uint32_t val_id) const {
    const AirValueRef *ref = lookup_value(fn, val_id);
    if (!ref) return nullptr;
    if (ref->kind < ValueKind::ConstNull || ref->kind > ValueKind::ConstInlineAsm) return nullptr;
    if (val_id < values.size()) {
        return ref->index < constants.size() ? &constants[ref->index] : nullptr;
    }
    if (fn) {
        return ref->index < fn->local_constants.size() ? &fn->local_constants[ref->index] : nullptr;
    }
    return nullptr;
}

const AirGlobalVar *AirModule::lookup_global(uint32_t val_id) const {
    if (val_id >= values.size()) return nullptr;
    const auto &ref = values[val_id];
    if (ref.kind != ValueKind::GlobalVar || ref.index >= globals.size()) return nullptr;
    return &globals[ref.index];
}

const AirFunction *AirModule::lookup_function(uint32_t val_id) const {
    if (val_id >= values.size()) return nullptr;
    const auto &ref = values[val_id];
    if (ref.kind != ValueKind::Function || ref.index >= functions.size()) return nullptr;
    return &functions[ref.index];
}

const AirFunction *AirModule::find_function_by_name(const std::string &name) const {
    for (const auto &fn : functions) {
        if (fn.name == name) return &fn;
    }
    return nullptr;
}

static uint32_t align_up(uint32_t v, uint32_t a) {
    return a <= 1 ? v : (v + a - 1u) & ~(a - 1u);
}

static uint32_t compute_type_size_memo(const std::vector<AirType> &types, uint32_t id,
                                       std::vector<uint32_t> *size_cache,
                                       std::vector<uint32_t> *align_cache,
                                       uint32_t depth);

static uint32_t compute_type_align_memo(const std::vector<AirType> &types, uint32_t id,
                                        std::vector<uint32_t> *size_cache,
                                        std::vector<uint32_t> *align_cache,
                                        uint32_t depth) {
    if (id >= types.size() || depth > 256u) return 4u;
    if (align_cache && (*align_cache)[id] != 0u) return (*align_cache)[id];
    if (align_cache) (*align_cache)[id] = 4u;
    const AirType &t = types[id];
    uint32_t res = 4u;
    switch (t.kind) {
        case TypeKind::Void:
        case TypeKind::Label:
        case TypeKind::Metadata:
        case TypeKind::Opaque:
            res = 1u;
            break;
        case TypeKind::Half:
        case TypeKind::BFloat16:
            res = 2u;
            break;
        case TypeKind::Float:
            res = 4u;
            break;
        case TypeKind::Double:
            res = 8u;
            break;
        case TypeKind::Pointer:
        case TypeKind::Function:
            res = 8u;
            break;
        case TypeKind::Integer:
            if (t.bit_width <= 8) res = 1u;
            else if (t.bit_width <= 16) res = 2u;
            else if (t.bit_width <= 32) res = 4u;
            else res = 8u;
            break;
        case TypeKind::Array:
            res = compute_type_align_memo(types, t.elem_type, size_cache, align_cache, depth + 1u);
            break;
        case TypeKind::Vector: {
            // simdgroup_matrix_8x8 storage (<64 x f16/bf16/f32>) holds 2 elements per lane.
            const bool is_sgm = (t.count == 64u && t.elem_type < types.size() &&
                                 (types[t.elem_type].kind == TypeKind::Half ||
                                  types[t.elem_type].kind == TypeKind::BFloat16 ||
                                  types[t.elem_type].kind == TypeKind::Float));
            const uint32_t eff_cnt = is_sgm ? 2u : static_cast<uint32_t>(t.count);
            // Metal/AIR datalayout: v16:16, v24:32, v32:32, v48:64, v64:64, v96:128, v128:128
            const uint32_t raw = compute_type_size_memo(types, t.elem_type, size_cache, align_cache, depth + 1u) *
                                 eff_cnt;
            if (raw <= 2) res = 2u;
            else if (raw <= 4) res = 4u;
            else if (raw <= 8) res = 8u;
            else if (raw <= 16) res = 16u;
            else res = 32u;
            break;
        }
        case TypeKind::Struct: {
            if (t.is_packed) {
                res = 1u;
            } else {
                uint32_t a = 1u;
                for (uint32_t fid : t.fields) {
                    a = std::max(a, compute_type_align_memo(types, fid, size_cache, align_cache, depth + 1u));
                }
                res = a;
            }
            break;
        }
    }
    if (align_cache) (*align_cache)[id] = res;
    return res;
}

static uint32_t compute_type_size_memo(const std::vector<AirType> &types, uint32_t id,
                                       std::vector<uint32_t> *size_cache,
                                       std::vector<uint32_t> *align_cache,
                                       uint32_t depth) {
    if (id >= types.size() || depth > 256u) return 0u;
    if (size_cache && (*size_cache)[id] != UINT32_MAX) return (*size_cache)[id];
    if (size_cache) (*size_cache)[id] = 0u;
    const AirType &t = types[id];
    uint32_t res = 0u;
    switch (t.kind) {
        case TypeKind::Void:
        case TypeKind::Label:
        case TypeKind::Metadata:
        case TypeKind::Opaque:
        case TypeKind::Function:
            res = 0u;
            break;
        case TypeKind::Half:
        case TypeKind::BFloat16:
            res = 2u;
            break;
        case TypeKind::Float:
            res = 4u;
            break;
        case TypeKind::Double:
            res = 8u;
            break;
        case TypeKind::Pointer:
            res = 8u;
            break;
        case TypeKind::Integer:
            res = (t.bit_width + 7u) / 8u;
            break;
        case TypeKind::Array: {
            const uint32_t esz = compute_type_size_memo(types, t.elem_type, size_cache, align_cache, depth + 1u);
            const uint32_t eal = compute_type_align_memo(types, t.elem_type, size_cache, align_cache, depth + 1u);
            const uint32_t stride = align_up(esz, eal);
            res = stride * static_cast<uint32_t>(t.count);
            break;
        }
        case TypeKind::Vector: {
            const bool is_sgm = (t.count == 64u && t.elem_type < types.size() &&
                                 (types[t.elem_type].kind == TypeKind::Half ||
                                  types[t.elem_type].kind == TypeKind::BFloat16 ||
                                  types[t.elem_type].kind == TypeKind::Float));
            const uint32_t eff_cnt = is_sgm ? 2u : static_cast<uint32_t>(t.count);
            const uint32_t raw = compute_type_size_memo(types, t.elem_type, size_cache, align_cache, depth + 1u) *
                                 eff_cnt;
            res = align_up(raw, compute_type_align_memo(types, id, size_cache, align_cache, depth + 1u));
            break;
        }
        case TypeKind::Struct: {
            uint32_t off = 0u;
            uint32_t max_a = 1u;
            for (uint32_t fid : t.fields) {
                const uint32_t fa = t.is_packed ? 1u : compute_type_align_memo(types, fid, size_cache, align_cache, depth + 1u);
                max_a = std::max(max_a, fa);
                off = align_up(off, fa);
                off += compute_type_size_memo(types, fid, size_cache, align_cache, depth + 1u);
            }
            res = t.is_packed ? off : align_up(off, max_a);
            break;
        }
    }
    if (size_cache) (*size_cache)[id] = res;
    return res;
}

void AirModule::precompute_type_layouts() {
    const size_t n = types.size();
    type_size_cache_.assign(n, UINT32_MAX);
    type_align_cache_.assign(n, 0u);
    for (size_t i = 0; i < n; ++i) {
        (void)compute_type_align_memo(types, static_cast<uint32_t>(i), &type_size_cache_, &type_align_cache_, 0u);
        (void)compute_type_size_memo(types, static_cast<uint32_t>(i), &type_size_cache_, &type_align_cache_, 0u);
    }
}

uint32_t AirModule::type_align_bytes(uint32_t id) const {
    if (id >= types.size()) return 4u;
    if (type_align_cache_.size() == types.size() && type_align_cache_[id] != 0u) {
        return type_align_cache_[id];
    }
    return compute_type_align_memo(types, id, nullptr, nullptr, 0u);
}

uint32_t AirModule::type_size_bytes(uint32_t id) const {
    if (id >= types.size()) return 0u;
    if (type_size_cache_.size() == types.size() && type_size_cache_[id] != UINT32_MAX) {
        return type_size_cache_[id];
    }
    return compute_type_size_memo(types, id, nullptr, nullptr, 0u);
}

uint32_t AirModule::struct_field_offset(uint32_t struct_tid, uint32_t field_idx) const {
    if (struct_tid >= types.size() || types[struct_tid].kind != TypeKind::Struct) return 0;
    const AirType &t = types[struct_tid];
    uint32_t off = 0;
    for (uint32_t i = 0; i < field_idx && i < t.fields.size(); ++i) {
        const uint32_t fa = t.is_packed ? 1 : type_align_bytes(t.fields[i]);
        off = align_up(off, fa);
        off += type_size_bytes(t.fields[i]);
    }
    if (field_idx < t.fields.size()) {
        const uint32_t fa = t.is_packed ? 1 : type_align_bytes(t.fields[field_idx]);
        off = align_up(off, fa);
    }
    return off;
}

bool parse_air_bitcode(const uint8_t *data, size_t size, AirModule &out, std::string &err) {
    out = AirModule{};
    const uint8_t *bc_ptr = nullptr;
    size_t bc_size = 0;
    if (!unwrap_bitcode(data, size, bc_ptr, bc_size, err)) {
        return false;
    }
    BitcodeParser parser(bc_ptr, bc_size, out);
    if (!parser.run(err)) return false;
    out.precompute_type_layouts();
    return true;
}

} // namespace nm::air
