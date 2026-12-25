/*
 * Multi-way AVX2 SIMD hash kernels for GhostRider and Flex on x86-64 CPUs:
 * - 4-way AVX2: Keccak-512 (0x01 & Flex 0x06), Flex Keccak-256 (0x06),
 *               Blake-512, BMW-512, Skein-512
 * - 8-way / 4-way AVX2: Shabal-512
 * - 2-way AVX2: JH-512, CubeHash-512, Luffa-512, Hamsi-512
 *
 * Compiled in its own translation unit with -O3 -mavx2 (/O2 /arch:AVX2) and
 * strictly runtime-dispatched via Cpu::info()->hasAVX2().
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

void xmrig_keccak512_x4_avx2(
    const uint8_t *in0, const uint8_t *in1, const uint8_t *in2, const uint8_t *in3,
    size_t size,
    uint8_t *out0, uint8_t *out1, uint8_t *out2, uint8_t *out3);

void xmrig_blake512_x4_avx2(
    const uint8_t *in0, const uint8_t *in1, const uint8_t *in2, const uint8_t *in3,
    size_t size,
    uint8_t *out0, uint8_t *out1, uint8_t *out2, uint8_t *out3);

void xmrig_bmw512_x4_avx2(
    const uint8_t *in0, const uint8_t *in1, const uint8_t *in2, const uint8_t *in3,
    size_t size,
    uint8_t *out0, uint8_t *out1, uint8_t *out2, uint8_t *out3);

void xmrig_skein512_x4_avx2(
    const uint8_t *in0, const uint8_t *in1, const uint8_t *in2, const uint8_t *in3,
    size_t size,
    uint8_t *out0, uint8_t *out1, uint8_t *out2, uint8_t *out3);

void xmrig_shabal512_x8_avx2(
    const uint8_t *const in[8], size_t size, uint8_t *const out[8]);

void xmrig_shabal512_x4_avx2(
    const uint8_t *in0, const uint8_t *in1, const uint8_t *in2, const uint8_t *in3,
    size_t size,
    uint8_t *out0, uint8_t *out1, uint8_t *out2, uint8_t *out3);

void xmrig_jh512_x2_avx2(
    const uint8_t *in0, const uint8_t *in1, size_t size,
    uint8_t *out0, uint8_t *out1);

void xmrig_cubehash512_x2_avx2(
    const uint8_t *in0, const uint8_t *in1, size_t size,
    uint8_t *out0, uint8_t *out1);

void xmrig_luffa512_x2_avx2(
    const uint8_t *in0, const uint8_t *in1, size_t size,
    uint8_t *out0, uint8_t *out1);

void xmrig_hamsi512_x2_avx2(
    const uint8_t *in0, const uint8_t *in1, size_t size,
    uint8_t *out0, uint8_t *out1);

void xmrig_simd512_x2_avx2(
    const uint8_t *in0, const uint8_t *in1, size_t size,
    uint8_t *out0, uint8_t *out1);
#endif

#ifdef __cplusplus
}
#endif

#endif /* XMRIG_SPH_SIMD_AVX2_H */
