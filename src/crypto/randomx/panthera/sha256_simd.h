/*
 * Hardware SHA-256 single-block transform for Panthera (Yespower PBKDF2/HMAC):
 * - x86-64: SHA-NI (runtime-gated via CPUID)
 * - ARM64:  ARMv8 SHA2 crypto extension (runtime-gated via auxval/sysctl/OS API)
 */

#ifndef XMRIG_PANTHERA_SHA256_SIMD_H
#define XMRIG_PANTHERA_SHA256_SIMD_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int  xmrig_sha256_hw_available(void);
void xmrig_sha256_transform_hw(uint32_t state[8], const uint8_t block[64]);

#ifdef __cplusplus
}
#endif

#endif /* XMRIG_PANTHERA_SHA256_SIMD_H */
