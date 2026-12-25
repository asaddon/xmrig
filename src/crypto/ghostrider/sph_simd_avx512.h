/*
 * Multi-way AVX-512 + VAES-512 SIMD hash kernels for GhostRider and Flex
 * targeting AMD Zen 4 / Zen 5 CPUs (zero AVX-512 downclocking):
 * - 8-way AVX-512: Keccak-512 (0x01 & Flex 0x06), Flex Keccak-256 (0x06),
 *                  Blake-512, BMW-512, Skein-512, Shabal-512 (AVX-512VL)
 * - 4-way VAES-512: ECHO-512, SHAvite-3-512, Groestl-512, Fugue-512
 * - 4-way AVX-512:  JH-512, CubeHash-512, Luffa-512, Hamsi-512, SIMD-512
 *
 * Compiled in its own translation unit with
 *   -O3 -mavx512f -mavx512bw -mavx512dq -mavx512vl -mvaes  (GCC/Clang)
 *   /O2 /arch:AVX512                                      (MSVC)
 * and strictly runtime-dispatched on Zen 4/5 with AVX512F + VAES.
 */

#ifndef XMRIG_SPH_SIMD_AVX512_H
#define XMRIG_SPH_SIMD_AVX512_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(XMRIG_VAES) && (defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64))
#define XMRIG_GHOSTRIDER_AVX512 1

void xmrig_keccak512_x8_avx512(
    const uint8_t *const in[8], size_t size, uint8_t *const out[8]);

void xmrig_flex_keccak512_x8_avx512(
    const uint8_t *const in[8], size_t size, uint8_t *const out[8]);

void xmrig_flex_keccak256_x8_avx512(
    const uint8_t *const in[8], size_t size, uint8_t *const out[8]);

void xmrig_blake512_x8_avx512(
    const uint8_t *const in[8], size_t size, uint8_t *const out[8]);

void xmrig_bmw512_x8_avx512(
    const uint8_t *const in[8], size_t size, uint8_t *const out[8]);

void xmrig_skein512_x8_avx512(
    const uint8_t *const in[8], size_t size, uint8_t *const out[8]);

void xmrig_shabal512_x8_avx512(
    const uint8_t *const in[8], size_t size, uint8_t *const out[8]);

void xmrig_echo512_x4_vaes512(
    const uint8_t *in0, const uint8_t *in1, const uint8_t *in2, const uint8_t *in3,
    size_t size,
    uint8_t *out0, uint8_t *out1, uint8_t *out2, uint8_t *out3);

void xmrig_shavite512_x4_vaes512(
    const uint8_t *in0, const uint8_t *in1, const uint8_t *in2, const uint8_t *in3,
    size_t size,
    uint8_t *out0, uint8_t *out1, uint8_t *out2, uint8_t *out3);

void xmrig_groestl512_x4_vaes512(
    const uint8_t *in0, const uint8_t *in1, const uint8_t *in2, const uint8_t *in3,
    size_t size,
    uint8_t *out0, uint8_t *out1, uint8_t *out2, uint8_t *out3);

void xmrig_fugue512_x4_vaes512(
    const uint8_t *in0, const uint8_t *in1, const uint8_t *in2, const uint8_t *in3,
    size_t size,
    uint8_t *out0, uint8_t *out1, uint8_t *out2, uint8_t *out3);

void xmrig_jh512_x4_avx512(
    const uint8_t *in0, const uint8_t *in1, const uint8_t *in2, const uint8_t *in3,
    size_t size,
    uint8_t *out0, uint8_t *out1, uint8_t *out2, uint8_t *out3);

void xmrig_cubehash512_x4_avx512(
    const uint8_t *in0, const uint8_t *in1, const uint8_t *in2, const uint8_t *in3,
    size_t size,
    uint8_t *out0, uint8_t *out1, uint8_t *out2, uint8_t *out3);

void xmrig_luffa512_x4_avx512(
    const uint8_t *in0, const uint8_t *in1, const uint8_t *in2, const uint8_t *in3,
    size_t size,
    uint8_t *out0, uint8_t *out1, uint8_t *out2, uint8_t *out3);

void xmrig_hamsi512_x4_avx512(
    const uint8_t *in0, const uint8_t *in1, const uint8_t *in2, const uint8_t *in3,
    size_t size,
    uint8_t *out0, uint8_t *out1, uint8_t *out2, uint8_t *out3);

void xmrig_simd512_x4_avx512(
    const uint8_t *in0, const uint8_t *in1, const uint8_t *in2, const uint8_t *in3,
    size_t size,
    uint8_t *out0, uint8_t *out1, uint8_t *out2, uint8_t *out3);
#endif

#ifdef __cplusplus
}
#endif

#endif /* XMRIG_SPH_SIMD_AVX512_H */
