/*
 * 2-way VAES-256 + AVX2 SIMD hash kernels for GhostRider and Flex on x86-64 CPUs:
 * - ECHO-512, SHAvite-3-512, Groestl-512, Fugue-512
 *
 * Compiled in its own translation unit with -O3 -mavx2 -mvaes (/O2 /arch:AVX2)
 * and strictly runtime-dispatched via Cpu::info()->hasVAES().
 */

#ifndef XMRIG_SPH_SIMD_VAES_H
#define XMRIG_SPH_SIMD_VAES_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(XMRIG_VAES) && (defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64))
#define XMRIG_GHOSTRIDER_VAES 1

void xmrig_echo512_x2_vaes(
    const uint8_t *in0, const uint8_t *in1, size_t size,
    uint8_t *out0, uint8_t *out1);

void xmrig_shavite512_x2_vaes(
    const uint8_t *in0, const uint8_t *in1, size_t size,
    uint8_t *out0, uint8_t *out1);

void xmrig_groestl512_x2_vaes(
    const uint8_t *in0, const uint8_t *in1, size_t size,
    uint8_t *out0, uint8_t *out1);

void xmrig_fugue512_x2_vaes(
    const uint8_t *in0, const uint8_t *in1, size_t size,
    uint8_t *out0, uint8_t *out1);
#endif

#ifdef __cplusplus
}
#endif

#endif /* XMRIG_SPH_SIMD_VAES_H */
