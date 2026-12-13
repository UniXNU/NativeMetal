// SPDX-License-Identifier: MIT
//
// Emit failure diagnostics: where (source file:line) an emit first failed and which command was
// being emitted. Read back through nm_pm4_a740_take_last_failure() so a hardware log line names the
// exact check that dropped a command buffer instead of only its status code.
#pragma once

#include <cstdint>
#include <cstring>

namespace nm::pm4 {

struct EmitFailSite {
    const char *file = nullptr;
    int line = 0;
    uint32_t cmd_index = UINT32_MAX;
    uint32_t opcode = 0;
    uint32_t cur_cmd_index = UINT32_MAX;
    uint32_t cur_opcode = 0;
    // Optional: the refusing check by name, the value it refused and its limit ("what=val>lim").
    const char *what = nullptr;
    uint64_t what_val = 0;
    uint64_t what_lim = 0;
};

inline thread_local EmitFailSite g_emit_fail_site{};

inline void emit_fail_reset() { g_emit_fail_site = EmitFailSite{}; }

inline void emit_set_current_command(uint32_t cmd_index, uint32_t opcode) {
    g_emit_fail_site.cur_cmd_index = cmd_index;
    g_emit_fail_site.cur_opcode = opcode;
}

// Records the first failure since the last reset; later returns only propagate it.
inline void emit_note_fail(const char *file, int line) {
    if (g_emit_fail_site.file != nullptr || file == nullptr) return;
    const char *base = std::strrchr(file, '/');
    g_emit_fail_site.file = base ? base + 1 : file;
    g_emit_fail_site.line = line;
    g_emit_fail_site.cmd_index = g_emit_fail_site.cur_cmd_index;
    g_emit_fail_site.opcode = g_emit_fail_site.cur_opcode;
}

// As emit_note_fail, and names the check with the value it refused and the limit it compared against.
inline void emit_note_fail_check(const char *file, int line, const char *what, uint64_t val, uint64_t lim) {
    if (g_emit_fail_site.file != nullptr || file == nullptr) return;
    emit_note_fail(file, line);
    g_emit_fail_site.what = what;
    g_emit_fail_site.what_val = val;
    g_emit_fail_site.what_lim = lim;
}

// Runs fn() with `cmd_index` / `opcode` as the current command (a render-pass inner command that the pass
// records or replays while the outer loop still stands on BEGIN_PASS), then restores the outer command.
template <typename Fn>
inline auto emit_with_current_command(uint32_t cmd_index, uint32_t opcode, Fn &&fn) -> decltype(fn()) {
    const uint32_t outer_ci = g_emit_fail_site.cur_cmd_index;
    const uint32_t outer_op = g_emit_fail_site.cur_opcode;
    emit_set_current_command(cmd_index, opcode);
    auto rs = fn();
    emit_set_current_command(outer_ci, outer_op);
    return rs;
}

}  // namespace nm::pm4

#define NM_EMIT_FAIL(status) (::nm::pm4::emit_note_fail(__FILE__, __LINE__), (status))
// A refusal that names its check: NM_EMIT_FAIL_CHECK(status, "fs_branchstack", value, limit).
#define NM_EMIT_FAIL_CHECK(status, what, val, lim)                                              \
    (::nm::pm4::emit_note_fail_check(__FILE__, __LINE__, (what), static_cast<uint64_t>(val),   \
                                     static_cast<uint64_t>(lim)),                              \
     (status))
