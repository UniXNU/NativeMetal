// SPDX-License-Identifier: MIT
// iceland CACHEKEY: the AIR compiler revision, the one string in the disk cache's key (air_cache.cpp, the key) and in
// every cache file's header (the load refuses another revision: NM_AIR_CACHE_ERR_MISMATCH). Upstream and every fork bump
// a hand-written revision when the compiler changes; ours names the Mesa pin and, since patch 0032, the build tag
// NM_ICELAND_BUILD_TAG: sha256-12 over the whole patch series that can change compiled output (gpu-userland
// scripts/nm-build-tag.py: patches/nativemetal-nm/*.patch, patches/mesa-iceland-nm/*.patch, the Mesa pin and the
// NativeMetal base commit). A new series therefore gives a new revision, old cache entries miss and are compiled again;
// nothing is deleted. A build without the tag does not compile: no silent default.
#ifndef AIR_TO_NIR_COMPILER_REVISION_H
#define AIR_TO_NIR_COMPILER_REVISION_H

#ifndef NM_ICELAND_BUILD_TAG
#error "NM_ICELAND_BUILD_TAG is not defined: pass -DNM_ICELAND_BUILD_TAG=\"<12 hex>\" (gpu-userland scripts/nm-build-tag.py)"
#endif

// Upstream (NativeMetal pull request 69) names four revisions by NM_AIR_DISABLE_ALIAS_RT and
// NM_AIR_DISABLE_PREAMBLE_CONSTS; each ends with the suffix below. NM_AIR_COMPILER_REVISION is the default one (both
// switches unset).
#define NM_AIR_ICELAND_REVISION_SUFFIX "+iceland-" NM_ICELAND_BUILD_TAG
#define NM_AIR_COMPILER_REVISION_BASE "air-to-nir-v33-a750r3-up66-aliasrt-preimm+mesa-8f28923772f1f1909f2c84eb42feb0889d95392d"
#define NM_AIR_COMPILER_REVISION NM_AIR_COMPILER_REVISION_BASE NM_AIR_ICELAND_REVISION_SUFFIX

#ifdef __cplusplus
namespace nm_air_build_tag_check {
constexpr bool lower_hex12(const char *s) {
    int n = 0;
    for (; s[n] != '\0'; ++n) {
        const char c = s[n];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return n == 12;
}
static_assert(lower_hex12(NM_ICELAND_BUILD_TAG), "NM_ICELAND_BUILD_TAG must be 12 lower-case hex digits (sha256-12)");
} // namespace nm_air_build_tag_check
#endif

#endif
