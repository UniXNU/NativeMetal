// SPDX-License-Identifier: BSD-2-Clause-Patent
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

}  // namespace nm::pm4

#define NM_EMIT_FAIL(status) (::nm::pm4::emit_note_fail(__FILE__, __LINE__), (status))
