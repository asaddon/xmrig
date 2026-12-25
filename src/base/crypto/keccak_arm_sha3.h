/*
 * ARMv8.2-SHA3 (EOR3 / RAX1 / XAR / BCAX) Keccak-p[1600] acceleration
 * for Apple Silicon (M1-M4) and ARMv8.2+ servers (Neoverse N2/V2, Graviton 3/4, etc.).
 * Compiled in its own translation unit with -march=armv8.2-a+sha3 and
 * strictly runtime-gated on ICpuInfo::FLAG_SHA3.
 */

#ifndef XMRIG_KECCAK_ARM_SHA3_H
#define XMRIG_KECCAK_ARM_SHA3_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if (defined(__aarch64__) || defined(_M_ARM64))
#define XMRIG_KECCAK_ARM64 1

int xmrig_arm_sha3_compiled(void);
int xmrig_has_arm_sha3(void);

void xmrig_keccakf_arm_sha3(uint64_t st[25], int rounds);
void xmrig_keccakp1600_arm_sha3_12(void *state);
void xmrig_keccakp1600_arm_sha3_24(void *state);

void xmrig_keccak512_arm_sha3(const uint8_t *data, size_t size, uint8_t *output);
void xmrig_flex_keccak512_arm_sha3(const uint8_t *data, size_t size, uint8_t *output);
void xmrig_flex_keccak256_arm_sha3(const uint8_t *data, size_t size, uint8_t *output);

void xmrig_keccak512_x2_arm_sha3(
    const uint8_t *in0, const uint8_t *in1, size_t size,
    uint8_t *out0, uint8_t *out1);
void xmrig_flex_keccak512_x2_arm_sha3(
    const uint8_t *in0, const uint8_t *in1, size_t size,
    uint8_t *out0, uint8_t *out1);
void xmrig_flex_keccak256_x2_arm_sha3(
    const uint8_t *in0, const uint8_t *in1, size_t size,
    uint8_t *out0, uint8_t *out1);
#endif

#ifdef __cplusplus
}
#endif

#endif /* XMRIG_KECCAK_ARM_SHA3_H */
