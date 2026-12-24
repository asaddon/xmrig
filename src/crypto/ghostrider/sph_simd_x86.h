#ifndef XMRIG_SPH_SIMD_X86_H
#define XMRIG_SPH_SIMD_X86_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64)
#define XMRIG_GHOSTRIDER_SIMD_X86 1

void xmrig_echo512_aesni(const uint8_t *data, size_t size, uint8_t *output);
void xmrig_shavite512_aesni(const uint8_t *data, size_t size, uint8_t *output);
void xmrig_cubehash512_sse2(const uint8_t *data, size_t size, uint8_t *output);
void xmrig_luffa512_sse2(const uint8_t *data, size_t size, uint8_t *output);
void xmrig_groestl512_aesni(const uint8_t *data, size_t size, uint8_t *output);
void xmrig_simd512_sse2(const uint8_t *data, size_t size, uint8_t *output);
void xmrig_hamsi512_sse2(const uint8_t *data, size_t size, uint8_t *output);
void xmrig_fugue512_aesni(const uint8_t *data, size_t size, uint8_t *output);
void xmrig_jh512_sse2(const uint8_t *data, size_t size, uint8_t *output);
#endif

#ifdef __cplusplus
}
#endif

#endif /* XMRIG_SPH_SIMD_X86_H */
