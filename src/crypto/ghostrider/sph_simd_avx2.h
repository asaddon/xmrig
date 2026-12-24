/*
 * 4-way AVX2 Keccak-f1600 (SHA3-512 / SHA3-256 with Flex 0x06 domain byte)
 * for batched flex_hash_octa on x86-64 CPUs with AVX2.
 */

#ifndef XMRIG_SPH_SIMD_AVX2_H
#define XMRIG_SPH_SIMD_AVX2_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64)
#define XMRIG_GHOSTRIDER_AVX2 1

void xmrig_flex_keccak512_x4_avx2(
    const uint8_t *in0, const uint8_t *in1, const uint8_t *in2, const uint8_t *in3,
    size_t size,
    uint8_t *out0, uint8_t *out1, uint8_t *out2, uint8_t *out3);

void xmrig_flex_keccak256_x4_avx2(
    const uint8_t *in0, const uint8_t *in1, const uint8_t *in2, const uint8_t *in3,
    size_t size,
    uint8_t *out0, uint8_t *out1, uint8_t *out2, uint8_t *out3);
#endif

#ifdef __cplusplus
}
#endif

#endif /* XMRIG_SPH_SIMD_AVX2_H */
