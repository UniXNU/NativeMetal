// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#include <stdint.h>

/*
 * Indirect command buffer: a header followed by one fixed-size record per command. A record is PM4 that
 * the CP runs straight out of the buffer (CP_INDIRECT_BUFFER over a range of records). The CPU writes the
 * packets once; encoding a command, on either side, only patches their payload words.
 *
 * Render record, in dwords:
 *   0             CP_NOP: skips the whole record while the command is empty, nothing once it is encoded
 *   NM_ICB_R_*    pipeline and parameter draw states, buffer table base, registers
 *   vfd_off       4 per vertex buffer (VFD_VERTEX_BUFFER_BASE, SIZE)
 *   draw_off      the draw
 *   ...           CP_NOP over the rest: the buffer address tables
 * Its descriptors are outside, desc_stride bytes per command, for the CP not to fetch them: UBOs of the two
 * tables, then the buffers at NM_ICB_BUFFER_SLOT for reads through the texture cache.
 *
 * Compute record: the same CP_NOP, a CP_WAIT_FOR_IDLE if the command has a barrier, the state of the pipeline
 * (NM_ICB_C_PSO_WORDS, unless the encoder's is used), the rest at compute_off + NM_ICB_C_*, the table.
 */
#define NM_ICB_DESC_SET 4u /* bindless set of the address tables: slot 0 vertex or kernel, slot 1 fragment */
/* Dwords 2 to 5 of a buffer descriptor hold its address: these are the low bits, in 16 bit elements. */
#define NM_ICB_D2 0x80000010u
#define NM_ICB_D2_OFFSET(va) (((va) & 62u) << 15)
#define NM_ICB_BUFFER_SLOT(i, fragment) (2u + 2u * (i) + ((fragment) ? 1u : 0u))
#define NM_ICB_GLOBAL_ADDR_MODE 0x80000000u /* global_addr_buffer_mask: compile for indirect commands */
#define NM_ICB_STRIDE 64u /* stride of an indirect draw that is a range of records, 64 bytes each unit */
#define NM_ICB_PRIM_KEEP_STATE 0u /* its primitive type: a record that sets state for the range after it */

enum {
    NM_ICB_R_PSO = 2,    /* draw state group 0: count | flags, address */
    NM_ICB_R_PARAMS = 5, /* draw state group 1 */
    NM_ICB_R_RESTART_INDEX = 17,
    NM_ICB_R_PC_CNTL = 19,
    NM_ICB_R_INDEX_OFFSET = 21,
    NM_ICB_R_INSTANCE_OFFSET = 23,
    NM_ICB_R_VS_PARAMS = 29, /* draw id, base vertex, base instance, 0 */
    NM_ICB_R_VFD = 33
};

enum {
    NM_ICB_C_BARRIER = 1, /* these two from the start of the record */
    NM_ICB_C_PSO = 2,
    NM_ICB_C_PARAMS = 12, /* 16 driver parameters */
    NM_ICB_C_NDRANGE = 29,
    NM_ICB_C_GROUPS = 38,
    NM_ICB_C_END = 41,
    NM_ICB_C_PSO_WORDS = 96
};
#define NM_ICB_WFI 0x70268000u /* CP_WAIT_FOR_IDLE */

#define NM_ICB_NOP(n) (0x70100000u | (n) | (nm_icb_parity(n) << 15)) /* CP_NOP with n payload dwords */
static inline uint32_t nm_icb_parity(uint32_t v) {
    v ^= v >> 16; v ^= v >> 8; v ^= v >> 4;
    return (0x9669u >> (v & 15u)) & 1u;
}

/* pkt7 headers and first dwords of the draw, checked against the register headers by the emitter. */
#define NM_ICB_DRAW_HDR3 0x70388003u
#define NM_ICB_DRAW_HDR7 0x70380007u

#define NM_ICB_PRIM_TYPES 0x64329u /* hardware primitive types by MTLPrimitiveType, 4 bits each */
#define NM_ICB_PSO_GROUP 0x710000u /* CP_SET_DRAW_STATE flags of draw state group 0 */

typedef struct NmIcbHeader {
    uint32_t records_lo, records_hi;
    uint32_t stride;   /* bytes per record */
    uint32_t vfd_off;  /* dword offsets inside a record */
    uint32_t draw_off;
    uint32_t vs_table_off, fs_table_off;
    uint32_t vs_count, fs_count;
    uint32_t desc_stride; /* bytes of descriptors per render command */
    uint32_t desc_lo, desc_hi;
    uint32_t compute_off; /* of a compute record, else 0 */
    uint32_t reserved[3];
} NmIcbHeader;
