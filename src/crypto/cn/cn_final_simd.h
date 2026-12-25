/*
 * Hardware-accelerated CryptoNight finalizer hashes:
 * - Groestl-256: fused dual P512+Q512 AES-NI+SSSE3 (x86-64) & ARMv8-AES+NEON (ARM64)
 * - JH-256: 8x128-bit bit-sliced SSE2+SSSE3 (x86-64) & pure NEON (ARM64)
 *
 * Strictly runtime-dispatched via Cpu::info() flags.
 */

#ifndef XMRIG_CN_FINAL_SIMD_H
#define XMRIG_CN_FINAL_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64)
#define XMRIG_CN_FINAL_SIMD_X86 1

void xmrig_groestl256_aesni(const uint8_t *input, size_t len, uint8_t *output);
void xmrig_jh256_sse2(const uint8_t *input, size_t len, uint8_t *output);
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#define XMRIG_CN_FINAL_SIMD_ARM64 1

void xmrig_jh256_neon(const uint8_t *input, size_t len, uint8_t *output);

#if defined(__ARM_FEATURE_AES) || defined(__ARM_FEATURE_CRYPTO) || defined(_M_ARM64)
#define XMRIG_CN_FINAL_AES_ARM64 1
void xmrig_groestl256_arm(const uint8_t *input, size_t len, uint8_t *output);
#endif
#endif

#ifdef __cplusplus
}
#endif

#endif /* XMRIG_CN_FINAL_SIMD_H */
