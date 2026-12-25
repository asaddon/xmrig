/*
 * Hardware-accelerated ARM64 NEON / ARMv8 Crypto implementations of
 * Luffa-512, CubeHash-512, SIMD-512 (pure NEON) and
 * ECHO-512, SHAvite-3-512, Groestl-512 (ARMv8 AES + NEON)
 * for GhostRider and Flex.
 */

#ifndef XMRIG_SPH_SIMD_ARM_H
#define XMRIG_SPH_SIMD_ARM_H

#include <stddef.h>
#include <stdint.h>

#if defined(__aarch64__) || defined(_M_ARM64)
#define XMRIG_GHOSTRIDER_SIMD_ARM64 1

#if defined(__ARM_FEATURE_AES) || defined(__ARM_FEATURE_CRYPTO) || defined(_M_ARM64)
#define XMRIG_GHOSTRIDER_AES_ARM64 1
#endif

#ifdef __cplusplus
extern "C" {
#endif

void xmrig_luffa512_neon(const uint8_t *data, size_t size, uint8_t *output);
void xmrig_cubehash512_neon(const uint8_t *data, size_t size, uint8_t *output);
void xmrig_simd512_neon(const uint8_t *data, size_t size, uint8_t *output);
void xmrig_hamsi512_neon(const uint8_t *data, size_t size, uint8_t *output);
void xmrig_jh512_neon(const uint8_t *data, size_t size, uint8_t *output);

void xmrig_blake512_x2_neon(
    const uint8_t *in0, const uint8_t *in1, size_t size,
    uint8_t *out0, uint8_t *out1);
void xmrig_bmw512_x2_neon(
    const uint8_t *in0, const uint8_t *in1, size_t size,
    uint8_t *out0, uint8_t *out1);
void xmrig_skein512_x2_neon(
    const uint8_t *in0, const uint8_t *in1, size_t size,
    uint8_t *out0, uint8_t *out1);
void xmrig_shabal512_x4_neon(
    const uint8_t *in0, const uint8_t *in1, const uint8_t *in2, const uint8_t *in3,
    size_t size,
    uint8_t *out0, uint8_t *out1, uint8_t *out2, uint8_t *out3);

#ifdef XMRIG_GHOSTRIDER_AES_ARM64
void xmrig_echo512_arm(const uint8_t *data, size_t size, uint8_t *output);
void xmrig_shavite512_arm(const uint8_t *data, size_t size, uint8_t *output);
void xmrig_groestl512_arm(const uint8_t *data, size_t size, uint8_t *output);
void xmrig_fugue512_arm(const uint8_t *data, size_t size, uint8_t *output);
#endif

#ifdef __cplusplus
}
#endif

#endif /* __aarch64__ || _M_ARM64 */

#endif /* XMRIG_SPH_SIMD_ARM_H */
