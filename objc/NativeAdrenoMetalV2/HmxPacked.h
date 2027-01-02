// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#include <stdint.h>
#include <string.h>
// Caller owns both buffers and serializes updates with the RPC. Compare
// bytes, not resource IDs: a Metal tensor view can change in place.
typedef struct {
    uint32_t n,k;
    const void *destination;
} NMHmxKey;

static inline int nm_hmx_pack(NMHmxKey *key, uint16_t *snapshot,
        uint16_t *packed,const uint16_t *src,uint32_t n,uint32_t k) {
    size_t bytes=(size_t)n*k*2;
    if(key->n==n && key->k==k && key->destination==packed &&
       !memcmp(snapshot,src,bytes)) return 1;
    memcpy(snapshot,src,bytes);
    // Metal B is [K,N]. Consecutive K row pairs form interleaved halfs
    // in a 32x32 tile. Tiles are contiguous along the reduction axis.
    for(uint32_t col=0;col<n;col+=32)
        for(uint32_t row=0;row<k;row+=2) {
            const uint16_t *low=snapshot+(size_t)row*n+col;
            uint16_t *dst=packed+(size_t)col*k+row*32;
            for(unsigned j=0;j<32;++j) {
                dst[2*j]=low[j];
                dst[2*j+1]=low[n+j];
            }
        }
    key->n=n; key->k=k; key->destination=packed;
    return 0;
}
