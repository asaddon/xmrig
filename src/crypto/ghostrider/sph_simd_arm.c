/*
 * Hardware-accelerated ARM64 NEON / ARMv8 Crypto implementations of
 * CubeHash-512, Luffa-512, SIMD-512 (pure NEON) and
 * ECHO-512, SHAvite-3-512, Groestl-512 (ARMv8 AES + NEON)
 * for GhostRider and Flex.
 */

#include "sph_simd_arm.h"

#ifdef XMRIG_GHOSTRIDER_SIMD_ARM64

#include <string.h>
#include <arm_neon.h>

#include "sph_echo.h"
#include "sph_shavite.h"
#include "sph_hamsi_t4.h"

static inline uint32_t load_be32_arm(const uint8_t *p)
{
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static inline void store_be32_arm(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v >> 24);
    p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);
    p[3] = (uint8_t)v;
}

static inline void store_be64_arm(uint8_t *p, uint64_t v)
{
    p[0] = (uint8_t)(v >> 56);
    p[1] = (uint8_t)(v >> 48);
    p[2] = (uint8_t)(v >> 40);
    p[3] = (uint8_t)(v >> 32);
    p[4] = (uint8_t)(v >> 24);
    p[5] = (uint8_t)(v >> 16);
    p[6] = (uint8_t)(v >> 8);
    p[7] = (uint8_t)v;
}

static inline void store_le64_arm(uint8_t *p, uint64_t v)
{
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
    p[4] = (uint8_t)(v >> 32);
    p[5] = (uint8_t)(v >> 40);
    p[6] = (uint8_t)(v >> 48);
    p[7] = (uint8_t)(v >> 56);
}

static inline uint32_t rotl32_scalar_arm(uint32_t v, int s)
{
    return (v << s) | (v >> (32 - s));
}

#define ROTL32_NEON(v, s) vsriq_n_u32(vshlq_n_u32((v), (s)), (v), 32 - (s))

/* =========================================================================
 * 1. CubeHash-512 (NEON)
 * ========================================================================= */

static const uint32_t CUBEHASH_IV512_ARM[32] = {
    0x2AEA2A61U, 0x50F494D4U, 0x2D538B8BU, 0x4167D83EU,
    0x3FEE2313U, 0xC701CF8CU, 0xCC39968EU, 0x50AC5695U,
    0x4D42C787U, 0xA647A8B3U, 0x97CF0BEFU, 0x825B4537U,
    0xEEF864D2U, 0xF22090C4U, 0xD0E5CD33U, 0xA23911AEU,
    0xFCD398D9U, 0x148FE485U, 0x1B017BEFU, 0xB6444532U,
    0x6A536159U, 0x2FF5781CU, 0x91FA7934U, 0x0DBADEA9U,
    0xD65C8A2BU, 0xA5A70E75U, 0xB1C62456U, 0xBC796576U,
    0x1921C8F7U, 0xE7989AF1U, 0x7795D246U, 0xD43E3B44U
};

#define CUBE_ROUND_NEON do { \
    y0 = vaddq_u32(y0, x0); \
    y1 = vaddq_u32(y1, x1); \
    y2 = vaddq_u32(y2, x2); \
    y3 = vaddq_u32(y3, x3); \
    x0 = ROTL32_NEON(x0, 7); \
    x1 = ROTL32_NEON(x1, 7); \
    x2 = ROTL32_NEON(x2, 7); \
    x3 = ROTL32_NEON(x3, 7); \
    uint32x4_t t0 = x0; x0 = veorq_u32(x2, y0); x2 = veorq_u32(t0, y2); \
    uint32x4_t t1 = x1; x1 = veorq_u32(x3, y1); x3 = veorq_u32(t1, y3); \
    y0 = vextq_u32(y0, y0, 2); \
    y1 = vextq_u32(y1, y1, 2); \
    y2 = vextq_u32(y2, y2, 2); \
    y3 = vextq_u32(y3, y3, 2); \
    y0 = vaddq_u32(y0, x0); \
    y1 = vaddq_u32(y1, x1); \
    y2 = vaddq_u32(y2, x2); \
    y3 = vaddq_u32(y3, x3); \
    x0 = ROTL32_NEON(x0, 11); \
    x1 = ROTL32_NEON(x1, 11); \
    x2 = ROTL32_NEON(x2, 11); \
    x3 = ROTL32_NEON(x3, 11); \
    t0 = x0; x0 = veorq_u32(x1, y0); x1 = veorq_u32(t0, y1); \
    t1 = x2; x2 = veorq_u32(x3, y2); x3 = veorq_u32(t1, y3); \
    y0 = vrev64q_u32(y0); \
    y1 = vrev64q_u32(y1); \
    y2 = vrev64q_u32(y2); \
    y3 = vrev64q_u32(y3); \
} while (0)

#define CUBE_16_ROUNDS_NEON do { \
    for (int _r = 0; _r < 16; ++_r) { \
        CUBE_ROUND_NEON; \
    } \
} while (0)

void xmrig_cubehash512_neon(const uint8_t *data, size_t size, uint8_t *output)
{
    uint32x4_t x0 = vld1q_u32(CUBEHASH_IV512_ARM +  0);
    uint32x4_t x1 = vld1q_u32(CUBEHASH_IV512_ARM +  4);
    uint32x4_t x2 = vld1q_u32(CUBEHASH_IV512_ARM +  8);
    uint32x4_t x3 = vld1q_u32(CUBEHASH_IV512_ARM + 12);
    uint32x4_t y0 = vld1q_u32(CUBEHASH_IV512_ARM + 16);
    uint32x4_t y1 = vld1q_u32(CUBEHASH_IV512_ARM + 20);
    uint32x4_t y2 = vld1q_u32(CUBEHASH_IV512_ARM + 24);
    uint32x4_t y3 = vld1q_u32(CUBEHASH_IV512_ARM + 28);

    while (size >= 32) {
        x0 = veorq_u32(x0, vreinterpretq_u32_u8(vld1q_u8(data)));
        x1 = veorq_u32(x1, vreinterpretq_u32_u8(vld1q_u8(data + 16)));
        data += 32;
        size -= 32;
        CUBE_16_ROUNDS_NEON;
    }

    uint8_t last[32];
    memset(last, 0, sizeof(last));
    if (size > 0) {
        memcpy(last, data, size);
    }
    last[size] = 0x80;
    x0 = veorq_u32(x0, vreinterpretq_u32_u8(vld1q_u8(last)));
    x1 = veorq_u32(x1, vreinterpretq_u32_u8(vld1q_u8(last + 16)));
    CUBE_16_ROUNDS_NEON;

    static const uint32_t FIN_MASK[4] = { 0, 0, 0, 1 };
    y3 = veorq_u32(y3, vld1q_u32(FIN_MASK));
    for (int i = 0; i < 160; ++i) {
        CUBE_ROUND_NEON;
    }

    vst1q_u8(output +  0, vreinterpretq_u8_u32(x0));
    vst1q_u8(output + 16, vreinterpretq_u8_u32(x1));
    vst1q_u8(output + 32, vreinterpretq_u8_u32(x2));
    vst1q_u8(output + 48, vreinterpretq_u8_u32(x3));
}

/* =========================================================================
 * 2. Luffa-512 (NEON: 4-way SIMD for chains V0..V3 + scalar V4)
 * ========================================================================= */

static const uint32_t LUFFA_IV_ARM[5][8] = {
    { 0x6d251e69U, 0x44b051e0U, 0x4eaa6fb4U, 0xdbf78465U, 0x6e292011U, 0x90152df4U, 0xee058139U, 0xdef610bbU },
    { 0xc3b44b95U, 0xd9d2f256U, 0x70eee9a0U, 0xde099fa3U, 0x5d9b0557U, 0x8fc944b3U, 0xcf1ccf0eU, 0x746cd581U },
    { 0xf7efc89dU, 0x5dba5781U, 0x04016ce5U, 0xad659c05U, 0x0306194fU, 0x666d1836U, 0x24aa230aU, 0x8b264ae7U },
    { 0x858075d5U, 0x36d79cceU, 0xe571f7d7U, 0x204b1f67U, 0x35870c6aU, 0x57e9e923U, 0x14bcb808U, 0x7cde72ceU },
    { 0x6c68e9beU, 0x5ec41e22U, 0xc825b7c7U, 0xaffb4363U, 0xf5df3999U, 0x0fc688f1U, 0xb07224ccU, 0x03e86ceaU }
};

static const uint32_t LUFFA_RC0_0123_ARM[8][4] = {
    { 0x303994a6U, 0xb6de10edU, 0xfc20d9d2U, 0xb213afa5U },
    { 0xc0e65299U, 0x70f47aaeU, 0x34552e25U, 0xc84ebe95U },
    { 0x6cc33a12U, 0x0707a3d4U, 0x7ad8818fU, 0x4e608a22U },
    { 0xdc56983eU, 0x1c1e8f51U, 0x8438764aU, 0x56d858feU },
    { 0x1e00108fU, 0x707a3d45U, 0xbb6de032U, 0x343b138fU },
    { 0x7800423dU, 0xaeb28562U, 0xedb780c8U, 0xd0ec4e3dU },
    { 0x8f5b7882U, 0xbaca1589U, 0xd9847356U, 0x2ceb4882U },
    { 0x96e1db12U, 0x40a46f3eU, 0xa2c78434U, 0xb3ad2208U }
};

static const uint32_t LUFFA_RC4_0123_ARM[8][4] = {
    { 0xe0337818U, 0x01685f3dU, 0xe25e72c1U, 0xe028c9bfU },
    { 0x441ba90dU, 0x05a17cf4U, 0xe623bb72U, 0x44756f91U },
    { 0x7f34d442U, 0xbd09cacaU, 0x5c58a4a4U, 0x7e8fce32U },
    { 0x9389217fU, 0xf4272b28U, 0x1e38e2e7U, 0x956548beU },
    { 0xe5a8bce6U, 0x144ae5ccU, 0x78e38b9dU, 0xfe191be2U },
    { 0x5274baf4U, 0xfaa7ae2bU, 0x27586719U, 0x3cb226e5U },
    { 0x26889ba7U, 0x2e48f1c1U, 0x36eda57fU, 0x5944a28eU },
    { 0x9a226e9dU, 0xb923c704U, 0x703aace7U, 0xa1c4c355U }
};

static const uint32_t LUFFA_RC40_ARM[8] = {
    0xf0d2e9e3U, 0xac11d7faU, 0x1bcb66f2U, 0x6f2d9bc9U,
    0x78602649U, 0x8edae952U, 0x3b6ba548U, 0xedae9520U
};

static const uint32_t LUFFA_RC44_ARM[8] = {
    0x5090d577U, 0x2d1925abU, 0xb46496acU, 0xd1925ab0U,
    0x29131ab6U, 0x0fc053c3U, 0x3f014f0cU, 0xfc053c31U
};

#define LUFFA_M2_NEON(dlo, dhi, slo, shi) do { \
    const uint32_t _w7 = vgetq_lane_u32((shi), 3); \
    uint32x4_t _fb = vdupq_n_u32(_w7); \
    _fb = vsetq_lane_u32(0U, _fb, 2); \
    const uint32x4_t _s37 = vsetq_lane_u32(vgetq_lane_u32((slo), 3) ^ _w7, zero32, 0); \
    const uint32x4_t _nlo = veorq_u32(vextq_u32(zero32, (slo), 3), _fb); \
    const uint32x4_t _nhi = veorq_u32(vextq_u32(zero32, (shi), 3), _s37); \
    (dlo) = _nlo; \
    (dhi) = _nhi; \
} while (0)

#define LUFFA_TRANSPOSE4_NEON(r0, r1, r2, r3) do { \
    uint32x4_t _t0 = vzip1q_u32((r0), (r1)); \
    uint32x4_t _t1 = vzip1q_u32((r2), (r3)); \
    uint32x4_t _t2 = vzip2q_u32((r0), (r1)); \
    uint32x4_t _t3 = vzip2q_u32((r2), (r3)); \
    (r0) = vreinterpretq_u32_u64(vzip1q_u64(vreinterpretq_u64_u32(_t0), vreinterpretq_u64_u32(_t1))); \
    (r1) = vreinterpretq_u32_u64(vzip2q_u64(vreinterpretq_u64_u32(_t0), vreinterpretq_u64_u32(_t1))); \
    (r2) = vreinterpretq_u32_u64(vzip1q_u64(vreinterpretq_u64_u32(_t2), vreinterpretq_u64_u32(_t3))); \
    (r3) = vreinterpretq_u32_u64(vzip2q_u64(vreinterpretq_u64_u32(_t2), vreinterpretq_u64_u32(_t3))); \
} while (0)

#define LUFFA_SUB_CRUMB_NEON(a0, a1, a2, a3) do { \
    uint32x4_t _tmp = (a0); \
    (a0) = vorrq_u32((a0), (a1)); \
    (a2) = veorq_u32((a2), (a3)); \
    (a1) = vmvnq_u32((a1)); \
    (a0) = veorq_u32((a0), (a3)); \
    (a3) = vandq_u32((a3), _tmp); \
    (a1) = veorq_u32((a1), (a3)); \
    (a3) = veorq_u32((a3), (a2)); \
    (a2) = vandq_u32((a2), (a0)); \
    (a0) = vmvnq_u32((a0)); \
    (a2) = veorq_u32((a2), (a1)); \
    (a1) = vorrq_u32((a1), (a3)); \
    _tmp = veorq_u32(_tmp, (a1)); \
    (a3) = veorq_u32((a3), (a2)); \
    (a2) = vandq_u32((a2), (a1)); \
    (a1) = veorq_u32((a1), (a0)); \
    (a0) = _tmp; \
} while (0)

#define LUFFA_MIX_WORD_NEON(u, v) do { \
    (v) = veorq_u32((v), (u)); \
    (u) = veorq_u32(ROTL32_NEON((u), 2), (v)); \
    (v) = veorq_u32(ROTL32_NEON((v), 14), (u)); \
    (u) = veorq_u32(ROTL32_NEON((u), 10), (v)); \
    (v) = ROTL32_NEON((v), 1); \
} while (0)

#define LUFFA_SUB_CRUMB_SCALAR_ARM(a0, a1, a2, a3) do { \
    uint32_t _tmp = (a0); \
    (a0) |= (a1); \
    (a2) ^= (a3); \
    (a1) = ~(a1); \
    (a0) ^= (a3); \
    (a3) &= _tmp; \
    (a1) ^= (a3); \
    (a3) ^= (a2); \
    (a2) &= (a0); \
    (a0) = ~(a0); \
    (a2) ^= (a1); \
    (a1) |= (a3); \
    _tmp ^= (a1); \
    (a3) ^= (a2); \
    (a2) &= (a1); \
    (a1) ^= (a0); \
    (a0) = _tmp; \
} while (0)

#define LUFFA_MIX_WORD_SCALAR_ARM(u, v) do { \
    (v) ^= (u); \
    (u) = rotl32_scalar_arm((u), 2) ^ (v); \
    (v) = rotl32_scalar_arm((v), 14) ^ (u); \
    (u) = rotl32_scalar_arm((u), 10) ^ (v); \
    (v) = rotl32_scalar_arm((v), 1); \
} while (0)

static inline void luffa5_step_neon(uint32x4_t *vlo, uint32x4_t *vhi, uint32x4_t mlo, uint32x4_t mhi, int has_msg)
{
    const uint32x4_t zero32 = vdupq_n_u32(0);

    /* MI5 */
    uint32x4_t alo = veorq_u32(veorq_u32(veorq_u32(vlo[0], vlo[1]), veorq_u32(vlo[2], vlo[3])), vlo[4]);
    uint32x4_t ahi = veorq_u32(veorq_u32(veorq_u32(vhi[0], vhi[1]), veorq_u32(vhi[2], vhi[3])), vhi[4]);
    LUFFA_M2_NEON(alo, ahi, alo, ahi);

    for (int i = 0; i < 5; ++i) {
        vlo[i] = veorq_u32(vlo[i], alo);
        vhi[i] = veorq_u32(vhi[i], ahi);
    }

    uint32x4_t blo, bhi;
    LUFFA_M2_NEON(blo, bhi, vlo[0], vhi[0]);
    blo = veorq_u32(blo, vlo[1]);
    bhi = veorq_u32(bhi, vhi[1]);

    LUFFA_M2_NEON(vlo[1], vhi[1], vlo[1], vhi[1]);
    vlo[1] = veorq_u32(vlo[1], vlo[2]);
    vhi[1] = veorq_u32(vhi[1], vhi[2]);

    LUFFA_M2_NEON(vlo[2], vhi[2], vlo[2], vhi[2]);
    vlo[2] = veorq_u32(vlo[2], vlo[3]);
    vhi[2] = veorq_u32(vhi[2], vhi[3]);

    LUFFA_M2_NEON(vlo[3], vhi[3], vlo[3], vhi[3]);
    vlo[3] = veorq_u32(vlo[3], vlo[4]);
    vhi[3] = veorq_u32(vhi[3], vhi[4]);

    LUFFA_M2_NEON(vlo[4], vhi[4], vlo[4], vhi[4]);
    vlo[4] = veorq_u32(vlo[4], vlo[0]);
    vhi[4] = veorq_u32(vhi[4], vhi[0]);

    LUFFA_M2_NEON(vlo[0], vhi[0], blo, bhi);
    vlo[0] = veorq_u32(vlo[0], vlo[4]);
    vhi[0] = veorq_u32(vhi[0], vhi[4]);

    LUFFA_M2_NEON(vlo[4], vhi[4], vlo[4], vhi[4]);
    vlo[4] = veorq_u32(vlo[4], vlo[3]);
    vhi[4] = veorq_u32(vhi[4], vhi[3]);

    LUFFA_M2_NEON(vlo[3], vhi[3], vlo[3], vhi[3]);
    vlo[3] = veorq_u32(vlo[3], vlo[2]);
    vhi[3] = veorq_u32(vhi[3], vhi[2]);

    LUFFA_M2_NEON(vlo[2], vhi[2], vlo[2], vhi[2]);
    vlo[2] = veorq_u32(vlo[2], vlo[1]);
    vhi[2] = veorq_u32(vhi[2], vhi[1]);

    LUFFA_M2_NEON(vlo[1], vhi[1], vlo[1], vhi[1]);
    vlo[1] = veorq_u32(vlo[1], blo);
    vhi[1] = veorq_u32(vhi[1], bhi);

    if (has_msg) {
        vlo[0] = veorq_u32(vlo[0], mlo); vhi[0] = veorq_u32(vhi[0], mhi);
        LUFFA_M2_NEON(mlo, mhi, mlo, mhi);
        vlo[1] = veorq_u32(vlo[1], mlo); vhi[1] = veorq_u32(vhi[1], mhi);
        LUFFA_M2_NEON(mlo, mhi, mlo, mhi);
        vlo[2] = veorq_u32(vlo[2], mlo); vhi[2] = veorq_u32(vhi[2], mhi);
        LUFFA_M2_NEON(mlo, mhi, mlo, mhi);
        vlo[3] = veorq_u32(vlo[3], mlo); vhi[3] = veorq_u32(vhi[3], mhi);
        LUFFA_M2_NEON(mlo, mhi, mlo, mhi);
        vlo[4] = veorq_u32(vlo[4], mlo); vhi[4] = veorq_u32(vhi[4], mhi);
    }

    /* TWEAK5 */
    vhi[1] = ROTL32_NEON(vhi[1], 1);
    vhi[2] = ROTL32_NEON(vhi[2], 2);
    vhi[3] = ROTL32_NEON(vhi[3], 3);
    vhi[4] = ROTL32_NEON(vhi[4], 4);

    /* P5: 4-way NEON for V0..V3 */
    uint32x4_t w0 = vlo[0], w1 = vlo[1], w2 = vlo[2], w3 = vlo[3];
    uint32x4_t w4 = vhi[0], w5 = vhi[1], w6 = vhi[2], w7 = vhi[3];
    LUFFA_TRANSPOSE4_NEON(w0, w1, w2, w3);
    LUFFA_TRANSPOSE4_NEON(w4, w5, w6, w7);

    for (int r = 0; r < 8; ++r) {
        LUFFA_SUB_CRUMB_NEON(w0, w1, w2, w3);
        LUFFA_SUB_CRUMB_NEON(w5, w6, w7, w4);
        LUFFA_MIX_WORD_NEON(w0, w4);
        LUFFA_MIX_WORD_NEON(w1, w5);
        LUFFA_MIX_WORD_NEON(w2, w6);
        LUFFA_MIX_WORD_NEON(w3, w7);
        w0 = veorq_u32(w0, vld1q_u32(LUFFA_RC0_0123_ARM[r]));
        w4 = veorq_u32(w4, vld1q_u32(LUFFA_RC4_0123_ARM[r]));
    }

    LUFFA_TRANSPOSE4_NEON(w0, w1, w2, w3);
    LUFFA_TRANSPOSE4_NEON(w4, w5, w6, w7);
    vlo[0] = w0; vlo[1] = w1; vlo[2] = w2; vlo[3] = w3;
    vhi[0] = w4; vhi[1] = w5; vhi[2] = w6; vhi[3] = w7;

    /* P5: scalar V4 */
    uint32_t v4[8];
    vst1q_u32(v4 + 0, vlo[4]);
    vst1q_u32(v4 + 4, vhi[4]);
    uint32_t s0 = v4[0], s1 = v4[1], s2 = v4[2], s3 = v4[3];
    uint32_t s4 = v4[4], s5 = v4[5], s6 = v4[6], s7 = v4[7];
    for (int r = 0; r < 8; ++r) {
        LUFFA_SUB_CRUMB_SCALAR_ARM(s0, s1, s2, s3);
        LUFFA_SUB_CRUMB_SCALAR_ARM(s5, s6, s7, s4);
        LUFFA_MIX_WORD_SCALAR_ARM(s0, s4);
        LUFFA_MIX_WORD_SCALAR_ARM(s1, s5);
        LUFFA_MIX_WORD_SCALAR_ARM(s2, s6);
        LUFFA_MIX_WORD_SCALAR_ARM(s3, s7);
        s0 ^= LUFFA_RC40_ARM[r];
        s4 ^= LUFFA_RC44_ARM[r];
    }
    v4[0] = s0; v4[1] = s1; v4[2] = s2; v4[3] = s3;
    v4[4] = s4; v4[5] = s5; v4[6] = s6; v4[7] = s7;
    vlo[4] = vld1q_u32(v4 + 0);
    vhi[4] = vld1q_u32(v4 + 4);
}

static inline void luffa5_extract_be32_neon(const uint32x4_t *vlo, const uint32x4_t *vhi, uint8_t *out)
{
    uint32x4_t rlo = veorq_u32(veorq_u32(veorq_u32(vlo[0], vlo[1]), veorq_u32(vlo[2], vlo[3])), vlo[4]);
    uint32x4_t rhi = veorq_u32(veorq_u32(veorq_u32(vhi[0], vhi[1]), veorq_u32(vhi[2], vhi[3])), vhi[4]);
    uint32_t words[8];
    vst1q_u32(words + 0, rlo);
    vst1q_u32(words + 4, rhi);
    for (int i = 0; i < 8; ++i) {
        store_be32_arm(out + i * 4, words[i]);
    }
}

void xmrig_luffa512_neon(const uint8_t *data, size_t size, uint8_t *output)
{
    uint32x4_t vlo[5], vhi[5];
    for (int i = 0; i < 5; ++i) {
        vlo[i] = vld1q_u32(LUFFA_IV_ARM[i] + 0);
        vhi[i] = vld1q_u32(LUFFA_IV_ARM[i] + 4);
    }

    while (size >= 32) {
        uint32_t mw[8];
        for (int i = 0; i < 8; ++i) {
            mw[i] = load_be32_arm(data + i * 4);
        }
        luffa5_step_neon(vlo, vhi, vld1q_u32(mw + 0), vld1q_u32(mw + 4), 1);
        data += 32;
        size -= 32;
    }

    uint8_t last[32];
    memset(last, 0, sizeof(last));
    if (size > 0) {
        memcpy(last, data, size);
    }
    last[size] = 0x80;
    uint32_t mw[8];
    for (int i = 0; i < 8; ++i) {
        mw[i] = load_be32_arm(last + i * 4);
    }
    luffa5_step_neon(vlo, vhi, vld1q_u32(mw + 0), vld1q_u32(mw + 4), 1);

    const uint32x4_t zero = vdupq_n_u32(0);
    luffa5_step_neon(vlo, vhi, zero, zero, 0);
    luffa5_extract_be32_neon(vlo, vhi, output + 0);

    luffa5_step_neon(vlo, vhi, zero, zero, 0);
    luffa5_extract_be32_neon(vlo, vhi, output + 32);
}

/* =========================================================================
 * 3. SIMD-512 (NEON vectorized 256-point NTT mod 257 + 128-bit Feistel)
 * ========================================================================= */

static const int16_t SIMD_TW16_ARM[16] = {
       1,   60,    2,  120,    4,  -17,    8,  -34,
      16,  -68,   32,  121,   64,  -15,  128,  -30
};

static const int16_t SIMD_TW32_ARM[32] = {
       1,   46,   60,  -67,    2,   92,  120,  123,
       4,  -73,  -17,  -11,    8,  111,  -34,  -22,
      16,  -35,  -68,  -44,   32,  -70,  121,  -88,
      64,  117,  -15,   81,  128,  -23,  -30,  -95
};

static const int16_t SIMD_TW64_ARM[64] = {
       1, -118,   46,  -31,   60,  116,  -67,  -61,
       2,   21,   92,  -62,  120,  -25,  123, -122,
       4,   42,  -73, -124,  -17,  -50,  -11,   13,
       8,   84,  111,    9,  -34, -100,  -22,   26,
      16,  -89,  -35,   18,  -68,   57,  -44,   52,
      32,   79,  -70,   36,  121,  114,  -88,  104,
      64,  -99,  117,   72,  -15,  -29,   81,  -49,
     128,   59,  -23, -113,  -30,  -58,  -95,  -98
};

static const int16_t SIMD_TW128_ARM[128] = {
       1,   41, -118,   45,   46,   87,  -31,   14,
      60, -110,  116, -127,  -67,   80,  -61,   69,
       2,   82,   21,   90,   92,  -83,  -62,   28,
     120,   37,  -25,    3,  123,  -97, -122, -119,
       4,  -93,   42,  -77,  -73,   91, -124,   56,
     -17,   74,  -50,    6,  -11,   63,   13,   19,
       8,   71,   84,  103,  111,  -75,    9,  112,
     -34, -109, -100,   12,  -22,  126,   26,   38,
      16, -115,  -89,  -51,  -35,  107,   18,  -33,
     -68,   39,   57,   24,  -44,   -5,   52,   76,
      32,   27,   79, -102,  -70,  -43,   36,  -66,
     121,   78,  114,   48,  -88,  -10,  104, -105,
      64,   54,  -99,   53,  117,  -86,   72,  125,
     -15, -101,  -29,   96,   81,  -20,  -49,   47,
     128,  108,   59,  106,  -23,   85, -113,   -7,
     -30,   55,  -58,  -65,  -95,  -40,  -98,   94
};

static const int16_t SIMD_YOFF_N_ARM[256] = {
       1,  -94,   98,   40,   95,   65,   58,  -55,   30,    7,  113,  -85,   23, -106,  -59, -108,
    -128,  -47,   49,   20,  -81,  -96,   29,  101,   15, -125,  -72,   86, -117,  -53,   99,  -54,
     -64,  105, -104,   10,   88,  -48, -114,  -78, -121,   66,  -36,   43,   70,  102,  -79,  -27,
     -32,  -76,  -52,    5,   44,  -24,  -57,  -39,   68,   33,  -18, -107,   35,   51,   89,  115,
     -16,  -38,  -26, -126,   22,  -12,  100,  109,   34, -112,   -9,   75, -111, -103,  -84,  -71,
      -8,  -19,  -13,  -63,   11,   -6,   50,  -74,   17,  -56,  124,  -91,   73,   77,  -42,   93,
      -4,  119,  122,   97, -123,   -3,   25,  -37, -120,  -28,   62,   83,  -92,  -90,  -21,  -82,
      -2,  -69,   61,  -80,   67,  127, -116,  110,  -60,  -14,   31,  -87,  -46,  -45,  118,  -41,
      -1,   94,  -98,  -40,  -95,  -65,  -58,   55,  -30,   -7, -113,   85,  -23,  106,   59,  108,
     128,   47,  -49,  -20,   81,   96,  -29, -101,  -15,  125,   72,  -86,  117,   53,  -99,   54,
      64, -105,  104,  -10,  -88,   48,  114,   78,  121,  -66,   36,  -43,  -70, -102,   79,   27,
      32,   76,   52,   -5,  -44,   24,   57,   39,  -68,  -33,   18,  107,  -35,  -51,  -89, -115,
      16,   38,   26,  126,  -22,   12, -100, -109,  -34,  112,    9,  -75,  111,  103,   84,   71,
       8,   19,   13,   63,  -11,    6,  -50,   74,  -17,   56, -124,   91,  -73,  -77,   42,  -93,
       4, -119, -122,  -97,  123,    3,  -25,   37,  120,   28,  -62,  -83,   92,   90,   21,   82,
       2,   69,  -61,   80,  -67, -127,  116, -110,   60,   14,  -31,   87,   46,   45, -118,   41
};

static const int16_t SIMD_YOFF_F_ARM[256] = {
       2,  -54, -101,   47,  118,  -43,  107,  106,   45,   93,  -45,   20,  111,   73,  -95,   -6,
      97,  -42,   -8,   53,  -46,   19,    3,   89,   49,  -50,  101,   67, -106, -127,  -34,   23,
     -68,  -55,  -79,  -18,   -4,  127,  -53,   49,   76,  -21,   82, -120,  -25, -100,   65,   79,
      96,  -96,  -81, -127,  -96,   30,   47,    9,  -68,  -10,   61,  -31,   -9,   90,  107,   64,
       0,   88, -126,  -14, -124,   59,  113,  115,   17,  -21,   33,  -44,   12,  -66,  111,   19,
      -6,   61,  103,  -49,   57,   35, -109,   -9,   47,  116,   65,  119,   -8,  -79, -114,   40,
     -68, -128,    8,  -94,  -53,  -30,  -27,  -61,  -52,  122, -106,   45,  -70,   19,  -30,   72,
     -10,  125,  111,  121, -117,  -37,    6,  107,   77,   69,   10,  101,   21,   65, -108,  -86,
      -2,   54,  101,  -47, -118,   43, -107, -106,  -45,  -93,   45,  -20, -111,  -73,   95,    6,
     -97,   42,    8,  -53,   46,  -19,   -3,  -89,  -49,   50, -101,  -67,  106,  127,   34,  -23,
      68,   55,   79,   18,    4, -127,   53,  -49,  -76,   21,  -82,  120,   25,  100,  -65,  -79,
     -96,   96,   81,  127,   96,  -30,  -47,   -9,   68,   10,  -61,   31,    9,  -90, -107,  -64,
       0,  -88,  126,   14,  124,  -59, -113, -115,  -17,   21,  -33,   44,  -12,   66, -111,  -19,
       6,  -61, -103,   49,  -57,  -35,  109,    9,  -47, -116,  -65, -119,    8,   79,  114,  -40,
      68,  128,   -8,   94,   53,   30,   27,   61,   52, -122,  106,  -45,   70,  -19,   30,  -72,
      10, -125, -111, -121,  117,   37,   -6, -107,  -77,  -69,  -10, -101,  -21,  -65,  108,   86
};

static const uint32_t SIMD_IV512_ARM[32] = {
    0x0BA16B95U, 0x72F999ADU, 0x9FECC2AEU, 0xBA3264FCU,
    0x5E894929U, 0x8E9F30E5U, 0x2F1DAA37U, 0xF0F2C558U,
    0xAC506643U, 0xA90635A5U, 0xE25B878BU, 0xAAB7878FU,
    0x88817F7AU, 0x0A02892BU, 0x559A7550U, 0x598F657EU,
    0x7EEF60A1U, 0x6B70E3E8U, 0x9C1714D1U, 0xB958E2A8U,
    0xAB02675EU, 0xED1C014FU, 0xCD8D65BBU, 0xFDB7A257U,
    0x09254899U, 0xD699C7BCU, 0x9019B6DCU, 0x2B9022E4U,
    0x8FA14956U, 0x21BF9BD3U, 0xB94D0943U, 0x6FFDDC22U
};

static inline int16x8_t simd_red257_s16_neon(int16x8_t x)
{
    const int16x8_t lo  = vandq_s16(x, vdupq_n_s16(0x00FF));
    const int16x8_t hi  = vshrq_n_s16(x, 8);
    const int16x8_t y   = vsubq_s16(lo, hi);
    const uint16x8_t gt = vcgtq_s16(y, vdupq_n_s16(128));
    return vsubq_s16(y, vandq_s16(vreinterpretq_s16_u16(gt), vdupq_n_s16(257)));
}

static inline int16x8_t simd_fft8_neon(const uint8_t *x, size_t xb, size_t xs)
{
    const int32_t x0 = x[xb];
    const int32_t x1 = x[xb + xs];
    const int32_t x2 = x[xb + 2 * xs];
    const int32_t x3 = x[xb + 3 * xs];
    const int32_t a0 = x0 + x2;
    const int32_t a1 = x0 + (x2 << 4);
    const int32_t a2 = x0 - x2;
    const int32_t a3 = x0 - (x2 << 4);
    const int32_t b0 = x1 + x3;
    const int32_t t1 = (x1 << 2) + (x3 << 6);
    const int32_t b1 = (t1 & 0xFF) - (t1 >> 8);
    const int32_t b2 = (x1 << 4) - (x3 << 4);
    const int32_t t3 = (x1 << 6) + (x3 << 2);
    const int32_t b3 = (t3 & 0xFF) - (t3 >> 8);
    const int16_t tmp[8] = {
        (int16_t)(a0 + b0), (int16_t)(a1 + b1), (int16_t)(a2 + b2), (int16_t)(a3 + b3),
        (int16_t)(a0 - b0), (int16_t)(a1 - b1), (int16_t)(a2 - b2), (int16_t)(a3 - b3)
    };
    return simd_red257_s16_neon(vld1q_s16(tmp));
}

static inline void simd_fft16_neon(const uint8_t *x, size_t xb, size_t xs, int16x8_t *qv)
{
    static const int16_t POW2[8] = { 1, 2, 4, 8, 16, 32, 64, 128 };
    const int16x8_t pow2 = vld1q_s16(POW2);
    const int16x8_t d1 = simd_fft8_neon(x, xb, xs << 1);
    const int16x8_t d2 = simd_fft8_neon(x, xb + xs, xs << 1);
    const int16x8_t t  = simd_red257_s16_neon(vmulq_s16(d2, pow2));
    qv[0] = simd_red257_s16_neon(vaddq_s16(d1, t));
    qv[1] = simd_red257_s16_neon(vsubq_s16(d1, t));
}

static inline void simd_fft_stage_neon(int16x8_t *qv, size_t base, size_t half_vecs, const int16_t *tw)
{
    for (size_t u = 0; u < half_vecs; ++u) {
        const int16x8_t m = qv[base + u];
        const int16x8_t n = qv[base + u + half_vecs];
        const int16x8_t w = vld1q_s16(tw + u * 8);
        const int16x8_t t = simd_red257_s16_neon(vmulq_s16(n, w));
        qv[base + u]             = simd_red257_s16_neon(vaddq_s16(m, t));
        qv[base + u + half_vecs] = simd_red257_s16_neon(vsubq_s16(m, t));
    }
}

static void simd_fft256_neon(const uint8_t *x, int last, int16x8_t qv[32])
{
    static const uint8_t LEAF_OFF[16] = {
        0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15
    };
    for (size_t i = 0; i < 16; ++i) {
        simd_fft16_neon(x, LEAF_OFF[i], 16, qv + i * 2);
    }
    for (size_t b = 0; b < 32; b += 4) {
        simd_fft_stage_neon(qv, b, 2, SIMD_TW16_ARM);
    }
    for (size_t b = 0; b < 32; b += 8) {
        simd_fft_stage_neon(qv, b, 4, SIMD_TW32_ARM);
    }
    simd_fft_stage_neon(qv,  0, 8, SIMD_TW64_ARM);
    simd_fft_stage_neon(qv, 16, 8, SIMD_TW64_ARM);
    simd_fft_stage_neon(qv,  0, 16, SIMD_TW128_ARM);

    const int16_t *yoff = last ? SIMD_YOFF_F_ARM : SIMD_YOFF_N_ARM;
    for (size_t i = 0; i < 32; ++i) {
        qv[i] = simd_red257_s16_neon(vaddq_s16(qv[i], vld1q_s16(yoff + i * 8)));
    }
}

static inline uint32x4_t simd_if_neon(uint32x4_t a, uint32x4_t b, uint32x4_t c)
{
    return vbslq_u32(a, b, c);
}

static inline uint32x4_t simd_maj_neon(uint32x4_t a, uint32x4_t b, uint32x4_t c)
{
    return vbslq_u32(veorq_u32(b, c), a, b);
}

static inline void simd_perm_pp8_neon(int pp8, uint32x4_t t0, uint32x4_t t1, uint32x4_t *o0, uint32x4_t *o1)
{
    if (pp8 & 4) {
        uint32x4_t tmp = t0; t0 = t1; t1 = tmp;
    }
    switch (pp8 & 3) {
    case 1:
        *o0 = vrev64q_u32(t0);
        *o1 = vrev64q_u32(t1);
        break;
    case 2:
        *o0 = vextq_u32(t0, t0, 2);
        *o1 = vextq_u32(t1, t1, 2);
        break;
    case 3: {
        uint32x4_t r0 = vrev64q_u32(t0);
        uint32x4_t r1 = vrev64q_u32(t1);
        *o0 = vextq_u32(r0, r0, 2);
        *o1 = vextq_u32(r1, r1, 2);
        break;
    }
    default:
        *o0 = t0;
        *o1 = t1;
        break;
    }
}

#define SIMD_STEP_IF_NEON(w0, w1, r, s, pp8) do { \
    const uint32x4_t tA0 = ROTL32_NEON(A0, (r)); \
    const uint32x4_t tA1 = ROTL32_NEON(A1, (r)); \
    uint32x4_t pA0, pA1; \
    simd_perm_pp8_neon((pp8), tA0, tA1, &pA0, &pA1); \
    const uint32x4_t tt0 = vaddq_u32(vaddq_u32(D0, (w0)), simd_if_neon(A0, B0, C0)); \
    const uint32x4_t tt1 = vaddq_u32(vaddq_u32(D1, (w1)), simd_if_neon(A1, B1, C1)); \
    A0 = vaddq_u32(ROTL32_NEON(tt0, (s)), pA0); \
    A1 = vaddq_u32(ROTL32_NEON(tt1, (s)), pA1); \
    D0 = C0; D1 = C1; C0 = B0; C1 = B1; B0 = tA0; B1 = tA1; \
} while (0)

#define SIMD_STEP_MAJ_NEON(w0, w1, r, s, pp8) do { \
    const uint32x4_t tA0 = ROTL32_NEON(A0, (r)); \
    const uint32x4_t tA1 = ROTL32_NEON(A1, (r)); \
    uint32x4_t pA0, pA1; \
    simd_perm_pp8_neon((pp8), tA0, tA1, &pA0, &pA1); \
    const uint32x4_t tt0 = vaddq_u32(vaddq_u32(D0, (w0)), simd_maj_neon(A0, B0, C0)); \
    const uint32x4_t tt1 = vaddq_u32(vaddq_u32(D1, (w1)), simd_maj_neon(A1, B1, C1)); \
    A0 = vaddq_u32(ROTL32_NEON(tt0, (s)), pA0); \
    A1 = vaddq_u32(ROTL32_NEON(tt1, (s)), pA1); \
    D0 = C0; D1 = C1; C0 = B0; C1 = B1; B0 = tA0; B1 = tA1; \
} while (0)

static void simd_compress_big_neon(uint32_t state_mem[32], const uint8_t *block, int last)
{
    int16x8_t qv[32];
    simd_fft256_neon(block, last, qv);

    const uint32x4_t S0 = vld1q_u32(state_mem +  0);
    const uint32x4_t S1 = vld1q_u32(state_mem +  4);
    const uint32x4_t S2 = vld1q_u32(state_mem +  8);
    const uint32x4_t S3 = vld1q_u32(state_mem + 12);
    const uint32x4_t S4 = vld1q_u32(state_mem + 16);
    const uint32x4_t S5 = vld1q_u32(state_mem + 20);
    const uint32x4_t S6 = vld1q_u32(state_mem + 24);
    const uint32x4_t S7 = vld1q_u32(state_mem + 28);

    uint32x4_t A0 = veorq_u32(S0, vreinterpretq_u32_u8(vld1q_u8(block +   0)));
    uint32x4_t A1 = veorq_u32(S1, vreinterpretq_u32_u8(vld1q_u8(block +  16)));
    uint32x4_t B0 = veorq_u32(S2, vreinterpretq_u32_u8(vld1q_u8(block +  32)));
    uint32x4_t B1 = veorq_u32(S3, vreinterpretq_u32_u8(vld1q_u8(block +  48)));
    uint32x4_t C0 = veorq_u32(S4, vreinterpretq_u32_u8(vld1q_u8(block +  64)));
    uint32x4_t C1 = veorq_u32(S5, vreinterpretq_u32_u8(vld1q_u8(block +  80)));
    uint32x4_t D0 = veorq_u32(S6, vreinterpretq_u32_u8(vld1q_u8(block +  96)));
    uint32x4_t D1 = veorq_u32(S7, vreinterpretq_u32_u8(vld1q_u8(block + 112)));

    const int16x8_t m185 = vdupq_n_s16(185);
    const int16x8_t m233 = vdupq_n_s16(233);
    uint32x4_t q185[32];
    int16x8_t  q233[32];
    for (size_t i = 0; i < 32; ++i) {
        q185[i] = vreinterpretq_u32_s16(vmulq_s16(qv[i], m185));
        q233[i] = vmulq_s16(qv[i], m233);
    }

    /* Round 0 */
    SIMD_STEP_IF_NEON (q185[ 8], q185[ 9],  3, 23, 1);
    SIMD_STEP_IF_NEON (q185[12], q185[13], 23, 17, 6);
    SIMD_STEP_IF_NEON (q185[ 0], q185[ 1], 17, 27, 2);
    SIMD_STEP_IF_NEON (q185[ 4], q185[ 5], 27,  3, 3);
    SIMD_STEP_MAJ_NEON(q185[14], q185[15],  3, 23, 5);
    SIMD_STEP_MAJ_NEON(q185[10], q185[11], 23, 17, 7);
    SIMD_STEP_MAJ_NEON(q185[ 6], q185[ 7], 17, 27, 4);
    SIMD_STEP_MAJ_NEON(q185[ 2], q185[ 3], 27,  3, 1);

    /* Round 1 */
    SIMD_STEP_IF_NEON (q185[30], q185[31], 28, 19, 6);
    SIMD_STEP_IF_NEON (q185[22], q185[23], 19, 22, 2);
    SIMD_STEP_IF_NEON (q185[24], q185[25], 22,  7, 3);
    SIMD_STEP_IF_NEON (q185[16], q185[17],  7, 28, 5);
    SIMD_STEP_MAJ_NEON(q185[18], q185[19], 28, 19, 7);
    SIMD_STEP_MAJ_NEON(q185[26], q185[27], 19, 22, 4);
    SIMD_STEP_MAJ_NEON(q185[20], q185[21], 22,  7, 1);
    SIMD_STEP_MAJ_NEON(q185[28], q185[29],  7, 28, 6);

    /* De-interleave q233 into even and odd halves via single-instruction UZP1/UZP2 */
    int16x8_t q233_ev[16], q233_od[16];
    for (size_t k = 0; k < 16; ++k) {
        q233_ev[k] = vuzp1q_s16(q233[2 * k + 0], q233[2 * k + 1]);
        q233_od[k] = vuzp2q_s16(q233[2 * k + 0], q233[2 * k + 1]);
    }

    /* Round 2 */
    SIMD_STEP_IF_NEON (vreinterpretq_u32_s16(vzip1q_s16(q233_ev[1], q233_ev[ 9])), vreinterpretq_u32_s16(vzip2q_s16(q233_ev[1], q233_ev[ 9])), 29,  9, 2);
    SIMD_STEP_IF_NEON (vreinterpretq_u32_s16(vzip1q_s16(q233_ev[2], q233_ev[10])), vreinterpretq_u32_s16(vzip2q_s16(q233_ev[2], q233_ev[10])),  9, 15, 3);
    SIMD_STEP_IF_NEON (vreinterpretq_u32_s16(vzip1q_s16(q233_ev[7], q233_ev[15])), vreinterpretq_u32_s16(vzip2q_s16(q233_ev[7], q233_ev[15])), 15,  5, 5);
    SIMD_STEP_IF_NEON (vreinterpretq_u32_s16(vzip1q_s16(q233_ev[4], q233_ev[12])), vreinterpretq_u32_s16(vzip2q_s16(q233_ev[4], q233_ev[12])),  5, 29, 7);
    SIMD_STEP_MAJ_NEON(vreinterpretq_u32_s16(vzip1q_s16(q233_ev[6], q233_ev[14])), vreinterpretq_u32_s16(vzip2q_s16(q233_ev[6], q233_ev[14])), 29,  9, 4);
    SIMD_STEP_MAJ_NEON(vreinterpretq_u32_s16(vzip1q_s16(q233_ev[5], q233_ev[13])), vreinterpretq_u32_s16(vzip2q_s16(q233_ev[5], q233_ev[13])),  9, 15, 1);
    SIMD_STEP_MAJ_NEON(vreinterpretq_u32_s16(vzip1q_s16(q233_ev[0], q233_ev[ 8])), vreinterpretq_u32_s16(vzip2q_s16(q233_ev[0], q233_ev[ 8])), 15,  5, 6);
    SIMD_STEP_MAJ_NEON(vreinterpretq_u32_s16(vzip1q_s16(q233_ev[3], q233_ev[11])), vreinterpretq_u32_s16(vzip2q_s16(q233_ev[3], q233_ev[11])),  5, 29, 2);

    /* Round 3 */
    SIMD_STEP_IF_NEON (vreinterpretq_u32_s16(vzip1q_s16(q233_od[6], q233_od[14])), vreinterpretq_u32_s16(vzip2q_s16(q233_od[6], q233_od[14])),  4, 13, 3);
    SIMD_STEP_IF_NEON (vreinterpretq_u32_s16(vzip1q_s16(q233_od[0], q233_od[ 8])), vreinterpretq_u32_s16(vzip2q_s16(q233_od[0], q233_od[ 8])), 13, 10, 5);
    SIMD_STEP_IF_NEON (vreinterpretq_u32_s16(vzip1q_s16(q233_od[1], q233_od[ 9])), vreinterpretq_u32_s16(vzip2q_s16(q233_od[1], q233_od[ 9])), 10, 25, 7);
    SIMD_STEP_IF_NEON (vreinterpretq_u32_s16(vzip1q_s16(q233_od[7], q233_od[15])), vreinterpretq_u32_s16(vzip2q_s16(q233_od[7], q233_od[15])), 25,  4, 4);
    SIMD_STEP_MAJ_NEON(vreinterpretq_u32_s16(vzip1q_s16(q233_od[3], q233_od[11])), vreinterpretq_u32_s16(vzip2q_s16(q233_od[3], q233_od[11])),  4, 13, 1);
    SIMD_STEP_MAJ_NEON(vreinterpretq_u32_s16(vzip1q_s16(q233_od[5], q233_od[13])), vreinterpretq_u32_s16(vzip2q_s16(q233_od[5], q233_od[13])), 13, 10, 6);
    SIMD_STEP_MAJ_NEON(vreinterpretq_u32_s16(vzip1q_s16(q233_od[4], q233_od[12])), vreinterpretq_u32_s16(vzip2q_s16(q233_od[4], q233_od[12])), 10, 25, 2);
    SIMD_STEP_MAJ_NEON(vreinterpretq_u32_s16(vzip1q_s16(q233_od[2], q233_od[10])), vreinterpretq_u32_s16(vzip2q_s16(q233_od[2], q233_od[10])), 25,  4, 3);

    /* Final 4 feed-forward steps */
    SIMD_STEP_IF_NEON(S0, S1,  4, 13, 5);
    SIMD_STEP_IF_NEON(S2, S3, 13, 10, 7);
    SIMD_STEP_IF_NEON(S4, S5, 10, 25, 4);
    SIMD_STEP_IF_NEON(S6, S7, 25,  4, 1);

    vst1q_u32(state_mem +  0, A0);
    vst1q_u32(state_mem +  4, A1);
    vst1q_u32(state_mem +  8, B0);
    vst1q_u32(state_mem + 12, B1);
    vst1q_u32(state_mem + 16, C0);
    vst1q_u32(state_mem + 20, C1);
    vst1q_u32(state_mem + 24, D0);
    vst1q_u32(state_mem + 28, D1);
}

#undef SIMD_STEP_IF_NEON
#undef SIMD_STEP_MAJ_NEON

void xmrig_simd512_neon(const uint8_t *data, size_t size, uint8_t *output)
{
    uint32_t state[32];
    memcpy(state, SIMD_IV512_ARM, sizeof(state));

    const uint64_t total_bits = (uint64_t)size * 8ULL;
    while (size >= 128) {
        simd_compress_big_neon(state, data, 0);
        data += 128;
        size -= 128;
    }

    uint8_t buf[128];
    if (size > 0) {
        memset(buf, 0, sizeof(buf));
        memcpy(buf, data, size);
        simd_compress_big_neon(state, buf, 0);
    }

    memset(buf, 0, sizeof(buf));
    store_le64_arm(buf, total_bits);
    simd_compress_big_neon(state, buf, 1);

    memcpy(output, state, 64);
}

/* =========================================================================
 * 4. Hamsi-512 (Pure NEON + 16 KB L1-resident nibble expansion table)
 * ========================================================================= */

#define HAMSI_SBOX_NEON(a, b, c, d) do { \
    uint32x4_t _t = (a); \
    (a) = vandq_u32((a), (c)); \
    (a) = veorq_u32((a), (d)); \
    (c) = veorq_u32((c), (b)); \
    (c) = veorq_u32((c), (a)); \
    (d) = vorrq_u32((d), _t); \
    (d) = veorq_u32((d), (b)); \
    _t  = veorq_u32(_t, (c)); \
    (b) = (d); \
    (d) = vorrq_u32((d), _t); \
    (d) = veorq_u32((d), (a)); \
    (a) = vandq_u32((a), (b)); \
    _t  = veorq_u32(_t, (a)); \
    (b) = veorq_u32((b), (d)); \
    (b) = veorq_u32((b), _t); \
    (a) = (c); \
    (c) = (b); \
    (b) = (d); \
    (d) = vmvnq_u32(_t); \
} while (0)

#define HAMSI_L_NEON(a, b, c, d) do { \
    (a) = ROTL32_NEON((a), 13); \
    (c) = ROTL32_NEON((c), 3); \
    (b) = veorq_u32((b), veorq_u32((a), (c))); \
    (d) = veorq_u32((d), veorq_u32((c), vshlq_n_u32((a), 3))); \
    (b) = ROTL32_NEON((b), 1); \
    (d) = ROTL32_NEON((d), 7); \
    (a) = veorq_u32((a), veorq_u32((b), (d))); \
    (c) = veorq_u32((c), veorq_u32((d), vshlq_n_u32((b), 7))); \
    (a) = ROTL32_NEON((a), 5); \
    (c) = ROTL32_NEON((c), 22); \
} while (0)

#define HAMSI_TRANSPOSE4_NEON(r0, r1, r2, r3, o0, o1, o2, o3) do { \
    uint32x4_t _u0 = vzip1q_u32((r0), (r1)); \
    uint32x4_t _u1 = vzip2q_u32((r0), (r1)); \
    uint32x4_t _u2 = vzip1q_u32((r2), (r3)); \
    uint32x4_t _u3 = vzip2q_u32((r2), (r3)); \
    (o0) = vreinterpretq_u32_u64(vzip1q_u64(vreinterpretq_u64_u32(_u0), vreinterpretq_u64_u32(_u2))); \
    (o1) = vreinterpretq_u32_u64(vzip2q_u64(vreinterpretq_u64_u32(_u0), vreinterpretq_u64_u32(_u2))); \
    (o2) = vreinterpretq_u32_u64(vzip1q_u64(vreinterpretq_u64_u32(_u1), vreinterpretq_u64_u32(_u3))); \
    (o3) = vreinterpretq_u32_u64(vzip2q_u64(vreinterpretq_u64_u32(_u1), vreinterpretq_u64_u32(_u3))); \
} while (0)

static const uint32_t HAMSI_IV512_ARM[16] = {
    0x73746565U, 0x6c706172U, 0x6b204172U, 0x656e6265U,
    0x72672031U, 0x302c2062U, 0x75732032U, 0x3434362cU,
    0x20422d33U, 0x30303120U, 0x4c657576U, 0x656e2d48U,
    0x65766572U, 0x6c65652cU, 0x2042656cU, 0x6769756dU
};

static const uint32_t HAMSI_ALPHA_N_ARM[32] = {
    0xff00f0f0U, 0xccccaaaaU, 0xf0f0ccccU, 0xff00aaaaU, 0xccccaaaaU, 0xf0f0ff00U, 0xaaaaccccU, 0xf0f0ff00U,
    0xf0f0ccccU, 0xaaaaff00U, 0xccccff00U, 0xaaaaf0f0U, 0xaaaaf0f0U, 0xff00ccccU, 0xccccf0f0U, 0xff00aaaaU,
    0xccccaaaaU, 0xff00f0f0U, 0xff00aaaaU, 0xf0f0ccccU, 0xf0f0ff00U, 0xccccaaaaU, 0xf0f0ff00U, 0xaaaaccccU,
    0xaaaaff00U, 0xf0f0ccccU, 0xaaaaf0f0U, 0xccccff00U, 0xff00ccccU, 0xaaaaf0f0U, 0xff00aaaaU, 0xccccf0f0U
};

static const uint32_t HAMSI_ALPHA_F_ARM[32] = {
    0xcaf9639cU, 0x0ff0f9c0U, 0x639c0ff0U, 0xcaf9f9c0U, 0x0ff0f9c0U, 0x639ccaf9U, 0xf9c00ff0U, 0x639ccaf9U,
    0x639c0ff0U, 0xf9c0caf9U, 0x0ff0caf9U, 0xf9c0639cU, 0xf9c0639cU, 0xcaf90ff0U, 0x0ff0639cU, 0xcaf9f9c0U,
    0x0ff0f9c0U, 0xcaf9639cU, 0xcaf9f9c0U, 0x639c0ff0U, 0x639ccaf9U, 0x0ff0f9c0U, 0x639ccaf9U, 0xf9c00ff0U,
    0xf9c0caf9U, 0x639c0ff0U, 0xf9c0639cU, 0x0ff0caf9U, 0xcaf90ff0U, 0xf9c0639cU, 0xcaf9f9c0U, 0x0ff0639cU
};

static inline void hamsi512_block_neon(uint32x4_t *cv, const uint8_t *buf, const uint32_t *alpha, int rounds)
{
    const uint32_t *p = HAMSI512_T4[0][buf[0] >> 4];
    uint32x4_t mv0 = vld1q_u32(p +  0);
    uint32x4_t mv1 = vld1q_u32(p +  4);
    uint32x4_t mv2 = vld1q_u32(p +  8);
    uint32x4_t mv3 = vld1q_u32(p + 12);

    p = HAMSI512_T4[1][buf[0] & 0x0F];
    mv0 = veorq_u32(mv0, vld1q_u32(p +  0));
    mv1 = veorq_u32(mv1, vld1q_u32(p +  4));
    mv2 = veorq_u32(mv2, vld1q_u32(p +  8));
    mv3 = veorq_u32(mv3, vld1q_u32(p + 12));

    for (int i = 1; i < 8; ++i) {
        unsigned b = buf[i];
        const uint32_t *hi = HAMSI512_T4[i * 2][b >> 4];
        const uint32_t *lo = HAMSI512_T4[i * 2 + 1][b & 0x0F];
        mv0 = veorq_u32(mv0, veorq_u32(vld1q_u32(hi +  0), vld1q_u32(lo +  0)));
        mv1 = veorq_u32(mv1, veorq_u32(vld1q_u32(hi +  4), vld1q_u32(lo +  4)));
        mv2 = veorq_u32(mv2, veorq_u32(vld1q_u32(hi +  8), vld1q_u32(lo +  8)));
        mv3 = veorq_u32(mv3, veorq_u32(vld1q_u32(hi + 12), vld1q_u32(lo + 12)));
    }

    uint32x4_t r0a = vreinterpretq_u32_u64(vzip1q_u64(vreinterpretq_u64_u32(mv0),   vreinterpretq_u64_u32(cv[0])));
    uint32x4_t r0b = vreinterpretq_u32_u64(vzip2q_u64(vreinterpretq_u64_u32(mv0),   vreinterpretq_u64_u32(cv[0])));
    uint32x4_t r1a = vreinterpretq_u32_u64(vzip1q_u64(vreinterpretq_u64_u32(cv[1]), vreinterpretq_u64_u32(mv1)));
    uint32x4_t r1b = vreinterpretq_u32_u64(vzip2q_u64(vreinterpretq_u64_u32(cv[1]), vreinterpretq_u64_u32(mv1)));
    uint32x4_t r2a = vreinterpretq_u32_u64(vzip1q_u64(vreinterpretq_u64_u32(mv2),   vreinterpretq_u64_u32(cv[2])));
    uint32x4_t r2b = vreinterpretq_u32_u64(vzip2q_u64(vreinterpretq_u64_u32(mv2),   vreinterpretq_u64_u32(cv[2])));
    uint32x4_t r3a = vreinterpretq_u32_u64(vzip1q_u64(vreinterpretq_u64_u32(cv[3]), vreinterpretq_u64_u32(mv3)));
    uint32x4_t r3b = vreinterpretq_u32_u64(vzip2q_u64(vreinterpretq_u64_u32(cv[3]), vreinterpretq_u64_u32(mv3)));

    const uint32x4_t a0 = vld1q_u32(alpha +  0);
    const uint32x4_t a1 = vld1q_u32(alpha +  4);
    const uint32x4_t a2 = vld1q_u32(alpha +  8);
    const uint32x4_t a3 = vld1q_u32(alpha + 12);
    const uint32x4_t a4 = vld1q_u32(alpha + 16);
    const uint32x4_t a5 = vld1q_u32(alpha + 20);
    const uint32x4_t a6 = vld1q_u32(alpha + 24);
    const uint32x4_t a7 = vld1q_u32(alpha + 28);
    static const uint32_t RC_STEP_ARR[4] = { 0U, 1U, 0U, 0U };
    const uint32x4_t rc_step = vld1q_u32(RC_STEP_ARR);
    uint32x4_t rc_vec = vdupq_n_u32(0);

    for (int r = 0; r < rounds; ++r) {
        r0a = veorq_u32(r0a, veorq_u32(a0, rc_vec));
        r0b = veorq_u32(r0b, a1);
        r1a = veorq_u32(r1a, a2);
        r1b = veorq_u32(r1b, a3);
        r2a = veorq_u32(r2a, a4);
        r2b = veorq_u32(r2b, a5);
        r3a = veorq_u32(r3a, a6);
        r3b = veorq_u32(r3b, a7);
        rc_vec = vaddq_u32(rc_vec, rc_step);

        HAMSI_SBOX_NEON(r0a, r1a, r2a, r3a);
        HAMSI_SBOX_NEON(r0b, r1b, r2b, r3b);

        uint32x4_t t1a = vextq_u32(r1a, r1b, 1);
        uint32x4_t t1b = vextq_u32(r1b, r1a, 1);
        uint32x4_t t2a = vextq_u32(r2a, r2b, 2);
        uint32x4_t t2b = vextq_u32(r2b, r2a, 2);
        uint32x4_t t3a = vextq_u32(r3a, r3b, 3);
        uint32x4_t t3b = vextq_u32(r3b, r3a, 3);

        HAMSI_L_NEON(r0a, t1a, t2a, t3a);
        HAMSI_L_NEON(r0b, t1b, t2b, t3b);

        r1a = vextq_u32(t1b, t1a, 3);
        r1b = vextq_u32(t1a, t1b, 3);
        r2a = vextq_u32(t2b, t2a, 2);
        r2b = vextq_u32(t2a, t2b, 2);
        r3a = vextq_u32(t3b, t3a, 1);
        r3b = vextq_u32(t3a, t3b, 1);

        /* Pack 4 intra-row L calls into one 4-lane NEON L */
        /* p0 = [s00, s02, s05, s07], p1 = [s09, s0B, s0C, s0E] */
        /* p2 = [s10, s13, s15, s16], p3 = [s19, s1A, s1C, s1F] */
        uint32x4_t p0 = vcombine_u32(vget_low_u32(vuzp1q_u32(r0a, r0a)), vget_low_u32(vuzp2q_u32(r0b, r0b)));
        uint32x4_t p1 = vcombine_u32(vget_low_u32(vuzp2q_u32(r1a, r1a)), vget_low_u32(vuzp1q_u32(r1b, r1b)));
        uint32x4_t p2 = vdupq_n_u32(0);
        p2 = vcopyq_laneq_u32(p2, 0, r2a, 0);
        p2 = vcopyq_laneq_u32(p2, 1, r2a, 3);
        p2 = vcopyq_laneq_u32(p2, 2, r2b, 1);
        p2 = vcopyq_laneq_u32(p2, 3, r2b, 2);
        uint32x4_t p3 = vextq_u32(r3a, r3a, 1);
        p3 = vcopyq_laneq_u32(p3, 2, r3b, 0);
        p3 = vcopyq_laneq_u32(p3, 3, r3b, 3);

        uint32x4_t qa, qb, qc, qd;
        HAMSI_TRANSPOSE4_NEON(p0, p1, p2, p3, qa, qb, qc, qd);
        HAMSI_L_NEON(qa, qb, qc, qd);
        HAMSI_TRANSPOSE4_NEON(qa, qb, qc, qd, p0, p1, p2, p3);

        r0a = vcopyq_laneq_u32(r0a, 0, p0, 0);
        r0a = vcopyq_laneq_u32(r0a, 2, p0, 1);
        r0b = vcopyq_laneq_u32(r0b, 1, p0, 2);
        r0b = vcopyq_laneq_u32(r0b, 3, p0, 3);

        r1a = vcopyq_laneq_u32(r1a, 1, p1, 0);
        r1a = vcopyq_laneq_u32(r1a, 3, p1, 1);
        r1b = vcopyq_laneq_u32(r1b, 0, p1, 2);
        r1b = vcopyq_laneq_u32(r1b, 2, p1, 3);

        r2a = vcopyq_laneq_u32(r2a, 0, p2, 0);
        r2a = vcopyq_laneq_u32(r2a, 3, p2, 1);
        r2b = vcopyq_laneq_u32(r2b, 1, p2, 2);
        r2b = vcopyq_laneq_u32(r2b, 2, p2, 3);

        r3a = vcopyq_laneq_u32(r3a, 1, p3, 0);
        r3a = vcopyq_laneq_u32(r3a, 2, p3, 1);
        r3b = vcopyq_laneq_u32(r3b, 0, p3, 2);
        r3b = vcopyq_laneq_u32(r3b, 3, p3, 3);
    }

    cv[0] = veorq_u32(cv[0], r0a);
    cv[1] = veorq_u32(cv[1], r0b);
    cv[2] = veorq_u32(cv[2], r2a);
    cv[3] = veorq_u32(cv[3], r2b);
}

#undef HAMSI_SBOX_NEON
#undef HAMSI_L_NEON
#undef HAMSI_TRANSPOSE4_NEON

void xmrig_hamsi512_neon(const uint8_t *data, size_t size, uint8_t *output)
{
    uint32x4_t cv[4];
    cv[0] = vld1q_u32(HAMSI_IV512_ARM +  0);
    cv[1] = vld1q_u32(HAMSI_IV512_ARM +  4);
    cv[2] = vld1q_u32(HAMSI_IV512_ARM +  8);
    cv[3] = vld1q_u32(HAMSI_IV512_ARM + 12);

    size_t rem = size;
    const uint8_t *p = data;
    while (rem >= 8) {
        hamsi512_block_neon(cv, p, HAMSI_ALPHA_N_ARM, 6);
        p += 8;
        rem -= 8;
    }

    uint8_t partial[8] = { 0 };
    if (rem > 0) {
        memcpy(partial, p, rem);
    }
    partial[rem] = 0x80;
    hamsi512_block_neon(cv, partial, HAMSI_ALPHA_N_ARM, 6);

    uint8_t pad[8];
    store_be64_arm(pad, (uint64_t)size * 8ULL);
    hamsi512_block_neon(cv, pad, HAMSI_ALPHA_F_ARM, 12);

    vst1q_u8(output +  0, vrev32q_u8(vreinterpretq_u8_u32(cv[0])));
    vst1q_u8(output + 16, vrev32q_u8(vreinterpretq_u8_u32(cv[1])));
    vst1q_u8(output + 32, vrev32q_u8(vreinterpretq_u8_u32(cv[2])));
    vst1q_u8(output + 48, vrev32q_u8(vreinterpretq_u8_u32(cv[3])));
}

/* =========================================================================
 * 5. JH-512 (Pure NEON 8x128-bit bit-sliced)
 * ========================================================================= */

#define JH_C64_ARM(x) ( \
    (((uint64_t)(x) >> 56) & 0x00000000000000FFULL) | \
    (((uint64_t)(x) >> 40) & 0x000000000000FF00ULL) | \
    (((uint64_t)(x) >> 24) & 0x0000000000FF0000ULL) | \
    (((uint64_t)(x) >>  8) & 0x00000000FF000000ULL) | \
    (((uint64_t)(x) <<  8) & 0x000000FF00000000ULL) | \
    (((uint64_t)(x) << 24) & 0x0000FF0000000000ULL) | \
    (((uint64_t)(x) << 40) & 0x00FF000000000000ULL) | \
    (((uint64_t)(x) << 56) & 0xFF00000000000000ULL) )

static const uint64_t JH_C_ARM[168] = {
    JH_C64_ARM(0x72d5dea2df15f867ULL), JH_C64_ARM(0x7b84150ab7231557ULL), JH_C64_ARM(0x81abd6904d5a87f6ULL), JH_C64_ARM(0x4e9f4fc5c3d12b40ULL),
    JH_C64_ARM(0xea983ae05c45fa9cULL), JH_C64_ARM(0x03c5d29966b2999aULL), JH_C64_ARM(0x660296b4f2bb538aULL), JH_C64_ARM(0xb556141a88dba231ULL),
    JH_C64_ARM(0x03a35a5c9a190edbULL), JH_C64_ARM(0x403fb20a87c14410ULL), JH_C64_ARM(0x1c051980849e951dULL), JH_C64_ARM(0x6f33ebad5ee7cddcULL),
    JH_C64_ARM(0x10ba139202bf6b41ULL), JH_C64_ARM(0xdc786515f7bb27d0ULL), JH_C64_ARM(0x0a2c813937aa7850ULL), JH_C64_ARM(0x3f1abfd2410091d3ULL),
    JH_C64_ARM(0x422d5a0df6cc7e90ULL), JH_C64_ARM(0xdd629f9c92c097ceULL), JH_C64_ARM(0x185ca70bc72b44acULL), JH_C64_ARM(0xd1df65d663c6fc23ULL),
    JH_C64_ARM(0x976e6c039ee0b81aULL), JH_C64_ARM(0x2105457e446ceca8ULL), JH_C64_ARM(0xeef103bb5d8e61faULL), JH_C64_ARM(0xfd9697b294838197ULL),
    JH_C64_ARM(0x4a8e8537db03302fULL), JH_C64_ARM(0x2a678d2dfb9f6a95ULL), JH_C64_ARM(0x8afe7381f8b8696cULL), JH_C64_ARM(0x8ac77246c07f4214ULL),
    JH_C64_ARM(0xc5f4158fbdc75ec4ULL), JH_C64_ARM(0x75446fa78f11bb80ULL), JH_C64_ARM(0x52de75b7aee488bcULL), JH_C64_ARM(0x82b8001e98a6a3f4ULL),
    JH_C64_ARM(0x8ef48f33a9a36315ULL), JH_C64_ARM(0xaa5f5624d5b7f989ULL), JH_C64_ARM(0xb6f1ed207c5ae0fdULL), JH_C64_ARM(0x36cae95a06422c36ULL),
    JH_C64_ARM(0xce2935434efe983dULL), JH_C64_ARM(0x533af974739a4ba7ULL), JH_C64_ARM(0xd0f51f596f4e8186ULL), JH_C64_ARM(0x0e9dad81afd85a9fULL),
    JH_C64_ARM(0xa7050667ee34626aULL), JH_C64_ARM(0x8b0b28be6eb91727ULL), JH_C64_ARM(0x47740726c680103fULL), JH_C64_ARM(0xe0a07e6fc67e487bULL),
    JH_C64_ARM(0x0d550aa54af8a4c0ULL), JH_C64_ARM(0x91e3e79f978ef19eULL), JH_C64_ARM(0x8676728150608dd4ULL), JH_C64_ARM(0x7e9e5a41f3e5b062ULL),
    JH_C64_ARM(0xfc9f1fec4054207aULL), JH_C64_ARM(0xe3e41a00cef4c984ULL), JH_C64_ARM(0x4fd794f59dfa95d8ULL), JH_C64_ARM(0x552e7e1124c354a5ULL),
    JH_C64_ARM(0x5bdf7228bdfe6e28ULL), JH_C64_ARM(0x78f57fe20fa5c4b2ULL), JH_C64_ARM(0x05897cefee49d32eULL), JH_C64_ARM(0x447e9385eb28597fULL),
    JH_C64_ARM(0x705f6937b324314aULL), JH_C64_ARM(0x5e8628f11dd6e465ULL), JH_C64_ARM(0xc71b770451b920e7ULL), JH_C64_ARM(0x74fe43e823d4878aULL),
    JH_C64_ARM(0x7d29e8a3927694f2ULL), JH_C64_ARM(0xddcb7a099b30d9c1ULL), JH_C64_ARM(0x1d1b30fb5bdc1be0ULL), JH_C64_ARM(0xda24494ff29c82bfULL),
    JH_C64_ARM(0xa4e7ba31b470bfffULL), JH_C64_ARM(0x0d324405def8bc48ULL), JH_C64_ARM(0x3baefc3253bbd339ULL), JH_C64_ARM(0x459fc3c1e0298ba0ULL),
    JH_C64_ARM(0xe5c905fdf7ae090fULL), JH_C64_ARM(0x947034124290f134ULL), JH_C64_ARM(0xa271b701e344ed95ULL), JH_C64_ARM(0xe93b8e364f2f984aULL),
    JH_C64_ARM(0x88401d63a06cf615ULL), JH_C64_ARM(0x47c1444b8752afffULL), JH_C64_ARM(0x7ebb4af1e20ac630ULL), JH_C64_ARM(0x4670b6c5cc6e8ce6ULL),
    JH_C64_ARM(0xa4d5a456bd4fca00ULL), JH_C64_ARM(0xda9d844bc83e18aeULL), JH_C64_ARM(0x7357ce453064d1adULL), JH_C64_ARM(0xe8a6ce68145c2567ULL),
    JH_C64_ARM(0xa3da8cf2cb0ee116ULL), JH_C64_ARM(0x33e906589a94999aULL), JH_C64_ARM(0x1f60b220c26f847bULL), JH_C64_ARM(0xd1ceac7fa0d18518ULL),
    JH_C64_ARM(0x32595ba18ddd19d3ULL), JH_C64_ARM(0x509a1cc0aaa5b446ULL), JH_C64_ARM(0x9f3d6367e4046bbaULL), JH_C64_ARM(0xf6ca19ab0b56ee7eULL),
    JH_C64_ARM(0x1fb179eaa9282174ULL), JH_C64_ARM(0xe9bdf7353b3651eeULL), JH_C64_ARM(0x1d57ac5a7550d376ULL), JH_C64_ARM(0x3a46c2fea37d7001ULL),
    JH_C64_ARM(0xf735c1af98a4d842ULL), JH_C64_ARM(0x78edec209e6b6779ULL), JH_C64_ARM(0x41836315ea3adba8ULL), JH_C64_ARM(0xfac33b4d32832c83ULL),
    JH_C64_ARM(0xa7403b1f1c2747f3ULL), JH_C64_ARM(0x5940f034b72d769aULL), JH_C64_ARM(0xe73e4e6cd2214ffdULL), JH_C64_ARM(0xb8fd8d39dc5759efULL),
    JH_C64_ARM(0x8d9b0c492b49ebdaULL), JH_C64_ARM(0x5ba2d74968f3700dULL), JH_C64_ARM(0x7d3baed07a8d5584ULL), JH_C64_ARM(0xf5a5e9f0e4f88e65ULL),
    JH_C64_ARM(0xa0b8a2f436103b53ULL), JH_C64_ARM(0x0ca8079e753eec5aULL), JH_C64_ARM(0x9168949256e8884fULL), JH_C64_ARM(0x5bb05c55f8babc4cULL),
    JH_C64_ARM(0xe3bb3b99f387947bULL), JH_C64_ARM(0x75daf4d6726b1c5dULL), JH_C64_ARM(0x64aeac28dc34b36dULL), JH_C64_ARM(0x6c34a550b828db71ULL),
    JH_C64_ARM(0xf861e2f2108d512aULL), JH_C64_ARM(0xe3db643359dd75fcULL), JH_C64_ARM(0x1cacbcf143ce3fa2ULL), JH_C64_ARM(0x67bbd13c02e843b0ULL),
    JH_C64_ARM(0x330a5bca8829a175ULL), JH_C64_ARM(0x7f34194db416535cULL), JH_C64_ARM(0x923b94c30e794d1eULL), JH_C64_ARM(0x797475d7b6eeaf3fULL),
    JH_C64_ARM(0xeaa8d4f7be1a3921ULL), JH_C64_ARM(0x5cf47e094c232751ULL), JH_C64_ARM(0x26a32453ba323cd2ULL), JH_C64_ARM(0x44a3174a6da6d5adULL),
    JH_C64_ARM(0xb51d3ea6aff2c908ULL), JH_C64_ARM(0x83593d98916b3c56ULL), JH_C64_ARM(0x4cf87ca17286604dULL), JH_C64_ARM(0x46e23ecc086ec7f6ULL),
    JH_C64_ARM(0x2f9833b3b1bc765eULL), JH_C64_ARM(0x2bd666a5efc4e62aULL), JH_C64_ARM(0x06f4b6e8bec1d436ULL), JH_C64_ARM(0x74ee8215bcef2163ULL),
    JH_C64_ARM(0xfdc14e0df453c969ULL), JH_C64_ARM(0xa77d5ac406585826ULL), JH_C64_ARM(0x7ec1141606e0fa16ULL), JH_C64_ARM(0x7e90af3d28639d3fULL),
    JH_C64_ARM(0xd2c9f2e3009bd20cULL), JH_C64_ARM(0x5faace30b7d40c30ULL), JH_C64_ARM(0x742a5116f2e03298ULL), JH_C64_ARM(0x0deb30d8e3cef89aULL),
    JH_C64_ARM(0x4bc59e7bb5f17992ULL), JH_C64_ARM(0xff51e66e048668d3ULL), JH_C64_ARM(0x9b234d57e6966731ULL), JH_C64_ARM(0xcce6a6f3170a7505ULL),
    JH_C64_ARM(0xb17681d913326cceULL), JH_C64_ARM(0x3c175284f805a262ULL), JH_C64_ARM(0xf42bcbb378471547ULL), JH_C64_ARM(0xff46548223936a48ULL),
    JH_C64_ARM(0x38df58074e5e6565ULL), JH_C64_ARM(0xf2fc7c89fc86508eULL), JH_C64_ARM(0x31702e44d00bca86ULL), JH_C64_ARM(0xf04009a23078474eULL),
    JH_C64_ARM(0x65a0ee39d1f73883ULL), JH_C64_ARM(0xf75ee937e42c3abdULL), JH_C64_ARM(0x2197b2260113f86fULL), JH_C64_ARM(0xa344edd1ef9fdee7ULL),
    JH_C64_ARM(0x8ba0df15762592d9ULL), JH_C64_ARM(0x3c85f7f612dc42beULL), JH_C64_ARM(0xd8a7ec7cab27b07eULL), JH_C64_ARM(0x538d7ddaaa3ea8deULL),
    JH_C64_ARM(0xaa25ce93bd0269d8ULL), JH_C64_ARM(0x5af643fd1a7308f9ULL), JH_C64_ARM(0xc05fefda174a19a5ULL), JH_C64_ARM(0x974d66334cfd216aULL),
    JH_C64_ARM(0x35b49831db411570ULL), JH_C64_ARM(0xea1e0fbbedcd549bULL), JH_C64_ARM(0x9ad063a151974072ULL), JH_C64_ARM(0xf6759dbf91476fe2ULL)
};

static const uint64_t JH_IV512_ARM[16] = {
    JH_C64_ARM(0x6fd14b963e00aa17ULL), JH_C64_ARM(0x636a2e057a15d543ULL),
    JH_C64_ARM(0x8a225e8d0c97ef0bULL), JH_C64_ARM(0xe9341259f2b3c361ULL),
    JH_C64_ARM(0x891da0c1536f801eULL), JH_C64_ARM(0x2aa9056bea2b6d80ULL),
    JH_C64_ARM(0x588eccdb2075baa6ULL), JH_C64_ARM(0xa90f3a76baf83bf7ULL),
    JH_C64_ARM(0x0169e60541e34a69ULL), JH_C64_ARM(0x46b58a8e2e6fe65aULL),
    JH_C64_ARM(0x1047a7d0c1843c24ULL), JH_C64_ARM(0x3b6e71b12d5ac199ULL),
    JH_C64_ARM(0xcf57f6ec9db1f856ULL), JH_C64_ARM(0xa706887c5716b156ULL),
    JH_C64_ARM(0xe3c2fcdfe68517fbULL), JH_C64_ARM(0x545a4678cc8cdd4bULL)
};

#undef JH_C64_ARM

#define JH_NOT_U64(x) vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(x)))

#define JH_S_NEON(x0, x1, x2, x3, cv) do { \
    uint64x2_t _c = (cv); \
    (x3) = JH_NOT_U64((x3)); \
    (x0) = veorq_u64((x0), vbicq_u64(_c, (x2))); \
    uint64x2_t _tmp = veorq_u64(_c, vandq_u64((x0), (x1))); \
    (x0) = veorq_u64((x0), vandq_u64((x2), (x3))); \
    (x3) = veorq_u64((x3), vbicq_u64((x2), (x1))); \
    (x1) = veorq_u64((x1), vandq_u64((x0), (x2))); \
    (x2) = veorq_u64((x2), vbicq_u64((x0), (x3))); \
    (x0) = veorq_u64((x0), vorrq_u64((x1), (x3))); \
    (x3) = veorq_u64((x3), vandq_u64((x1), (x2))); \
    (x1) = veorq_u64((x1), vandq_u64(_tmp, (x0))); \
    (x2) = veorq_u64((x2), _tmp); \
} while (0)

#define JH_L_NEON(x0, x1, x2, x3, x4, x5, x6, x7) do { \
    (x4) = veorq_u64((x4), (x1)); \
    (x5) = veorq_u64((x5), (x2)); \
    (x6) = veorq_u64((x6), veorq_u64((x3), (x0))); \
    (x7) = veorq_u64((x7), (x0)); \
    (x0) = veorq_u64((x0), (x5)); \
    (x1) = veorq_u64((x1), (x6)); \
    (x2) = veorq_u64((x2), veorq_u64((x7), (x4))); \
    (x3) = veorq_u64((x3), (x4)); \
} while (0)

#define JH_WZ_NEON(x, mask, n) do { \
    uint64x2_t _m = (mask); \
    uint64x2_t _t = vshlq_n_u64(vandq_u64((x), _m), (n)); \
    (x) = vorrq_u64(vandq_u64(vshrq_n_u64((x), (n)), _m), _t); \
} while (0)

#define JH_W0_NEON(x) JH_WZ_NEON(x, m55, 1)
#define JH_W1_NEON(x) JH_WZ_NEON(x, m33, 2)
#define JH_W2_NEON(x) JH_WZ_NEON(x, m0f, 4)
#define JH_W3_NEON(x) (x) = vreinterpretq_u64_u8(vrev16q_u8(vreinterpretq_u8_u64(x)))
#define JH_W4_NEON(x) (x) = vreinterpretq_u64_u16(vrev32q_u16(vreinterpretq_u16_u64(x)))
#define JH_W5_NEON(x) (x) = vreinterpretq_u64_u32(vrev64q_u32(vreinterpretq_u32_u64(x)))
#define JH_W6_NEON(x) (x) = vextq_u64((x), (x), 1)

#define JH_ROUND_NEON(r, wn) do { \
    JH_S_NEON(h0, h2, h4, h6, vld1q_u64(JH_C_ARM + (r) * 4)); \
    JH_S_NEON(h1, h3, h5, h7, vld1q_u64(JH_C_ARM + (r) * 4 + 2)); \
    JH_L_NEON(h0, h2, h4, h6, h1, h3, h5, h7); \
    JH_W##wn##_NEON(h1); \
    JH_W##wn##_NEON(h3); \
    JH_W##wn##_NEON(h5); \
    JH_W##wn##_NEON(h7); \
} while (0)

static inline void jh512_block_neon(uint64x2_t *H, const uint8_t *buf)
{
    uint64x2_t m0 = vreinterpretq_u64_u8(vld1q_u8(buf +  0));
    uint64x2_t m1 = vreinterpretq_u64_u8(vld1q_u8(buf + 16));
    uint64x2_t m2 = vreinterpretq_u64_u8(vld1q_u8(buf + 32));
    uint64x2_t m3 = vreinterpretq_u64_u8(vld1q_u8(buf + 48));

    uint64x2_t h0 = veorq_u64(H[0], m0);
    uint64x2_t h1 = veorq_u64(H[1], m1);
    uint64x2_t h2 = veorq_u64(H[2], m2);
    uint64x2_t h3 = veorq_u64(H[3], m3);
    uint64x2_t h4 = H[4], h5 = H[5], h6 = H[6], h7 = H[7];

    const uint64x2_t m55 = vdupq_n_u64(0x5555555555555555ULL);
    const uint64x2_t m33 = vdupq_n_u64(0x3333333333333333ULL);
    const uint64x2_t m0f = vdupq_n_u64(0x0F0F0F0F0F0F0F0FULL);

    for (unsigned r = 0; r < 42; r += 7) {
        JH_ROUND_NEON(r + 0, 0);
        JH_ROUND_NEON(r + 1, 1);
        JH_ROUND_NEON(r + 2, 2);
        JH_ROUND_NEON(r + 3, 3);
        JH_ROUND_NEON(r + 4, 4);
        JH_ROUND_NEON(r + 5, 5);
        JH_ROUND_NEON(r + 6, 6);
    }

    H[0] = h0;
    H[1] = h1;
    H[2] = h2;
    H[3] = h3;
    H[4] = veorq_u64(h4, m0);
    H[5] = veorq_u64(h5, m1);
    H[6] = veorq_u64(h6, m2);
    H[7] = veorq_u64(h7, m3);
}

#undef JH_NOT_U64
#undef JH_S_NEON
#undef JH_L_NEON
#undef JH_WZ_NEON
#undef JH_W0_NEON
#undef JH_W1_NEON
#undef JH_W2_NEON
#undef JH_W3_NEON
#undef JH_W4_NEON
#undef JH_W5_NEON
#undef JH_W6_NEON
#undef JH_ROUND_NEON

void xmrig_jh512_neon(const uint8_t *data, size_t size, uint8_t *output)
{
    uint64x2_t H[8];
    for (int i = 0; i < 8; ++i) {
        H[i] = vld1q_u64(JH_IV512_ARM + i * 2);
    }

    size_t rem = size;
    const uint8_t *p = data;
    while (rem >= 64) {
        jh512_block_neon(H, p);
        p += 64;
        rem -= 64;
    }

    uint8_t pad[128];
    if (rem == 0) {
        memset(pad, 0, 64);
        pad[0] = 0x80;
        store_be64_arm(pad + 56, (uint64_t)size * 8ULL);
        jh512_block_neon(H, pad);
    } else {
        memset(pad, 0, 128);
        memcpy(pad, p, rem);
        pad[rem] = 0x80;
        store_be64_arm(pad + 120, (uint64_t)size * 8ULL);
        jh512_block_neon(H, pad);
        jh512_block_neon(H, pad + 64);
    }

    vst1q_u8(output +  0, vreinterpretq_u8_u64(H[4]));
    vst1q_u8(output + 16, vreinterpretq_u8_u64(H[5]));
    vst1q_u8(output + 32, vreinterpretq_u8_u64(H[6]));
    vst1q_u8(output + 48, vreinterpretq_u8_u64(H[7]));
}

#ifdef XMRIG_GHOSTRIDER_AES_ARM64

/* =========================================================================
 * 4. ECHO-512 (ARMv8 Crypto AES + NEON BigMixColumns)
 * ========================================================================= */

static inline uint8x16_t gf2_xtime_arm(uint8x16_t v, uint8x16_t poly)
{
    uint8x16_t hi = vreinterpretq_u8_s8(vshrq_n_s8(vreinterpretq_s8_u8(v), 7));
    return veorq_u8(vaddq_u8(v, v), vandq_u8(hi, poly));
}

#define ECHO_MIX_COL_ARM(a, b, c, d) do { \
    uint8x16_t ab  = veorq_u8((a), (b)); \
    uint8x16_t bc  = veorq_u8((b), (c)); \
    uint8x16_t cd  = veorq_u8((c), (d)); \
    uint8x16_t abx = gf2_xtime_arm(ab, poly); \
    uint8x16_t bcx = gf2_xtime_arm(bc, poly); \
    uint8x16_t cdx = gf2_xtime_arm(cd, poly); \
    uint8x16_t na  = veorq_u8(abx, veorq_u8(bc, (d))); \
    uint8x16_t nb  = veorq_u8(bcx, veorq_u8((a), cd)); \
    uint8x16_t nc  = veorq_u8(cdx, veorq_u8(ab, (d))); \
    uint8x16_t nd  = veorq_u8(veorq_u8(abx, bcx), veorq_u8(cdx, veorq_u8(ab, (c)))); \
    (a) = na; (b) = nb; (c) = nc; (d) = nd; \
} while (0)

#define ECHO_SUB_ARM(x) do { \
    (x) = vaesmcq_u8(vaeseq_u8((x), zero)); \
    (x) = vaesmcq_u8(vaeseq_u8((x), vreinterpretq_u8_u32(k))); \
    k = vaddq_u32(k, k_inc); \
} while (0)

void xmrig_echo512_arm(const uint8_t *data, size_t size, uint8_t *output)
{
    if (size > 109) {
        sph_echo512_context ctx;
        sph_echo512_init(&ctx);
        sph_echo512(&ctx, data, size);
        sph_echo512_close(&ctx, output);
        return;
    }

    uint8_t buf[128];
    memset(buf, 0, sizeof(buf));
    if (size > 0) {
        memcpy(buf, data, size);
    }
    buf[size] = 0x80;
    buf[110] = 0x00;
    buf[111] = 0x02; /* 512 bits (LE 16-bit) */
    uint32_t bitlen = (uint32_t)(size << 3);
    memcpy(buf + 112, &bitlen, 4);

    static const uint32_t IV_ARR[4]   = { 512, 0, 0, 0 };
    static const uint32_t KINC_ARR[4] = { 1, 0, 0, 0 };
    const uint32_t K0_ARR[4]          = { bitlen, 0, 0, 0 };

    const uint8x16_t zero  = vdupq_n_u8(0);
    const uint8x16_t poly  = vdupq_n_u8(0x1B);
    const uint8x16_t iv    = vreinterpretq_u8_u32(vld1q_u32(IV_ARR));
    const uint32x4_t k_inc = vld1q_u32(KINC_ARR);

    uint8x16_t m0 = vld1q_u8(buf +   0);
    uint8x16_t m1 = vld1q_u8(buf +  16);
    uint8x16_t m2 = vld1q_u8(buf +  32);
    uint8x16_t m3 = vld1q_u8(buf +  48);
    uint8x16_t m4 = vld1q_u8(buf +  64);
    uint8x16_t m5 = vld1q_u8(buf +  80);
    uint8x16_t m6 = vld1q_u8(buf +  96);
    uint8x16_t m7 = vld1q_u8(buf + 112);

    uint8x16_t w0 = iv, w1 = iv, w2 = iv, w3 = iv;
    uint8x16_t w4 = iv, w5 = iv, w6 = iv, w7 = iv;
    uint8x16_t w8 = m0, w9 = m1, w10 = m2, w11 = m3;
    uint8x16_t w12 = m4, w13 = m5, w14 = m6, w15 = m7;

    uint32x4_t k = vld1q_u32(K0_ARR);

    for (int r = 0; r < 10; ++r) {
        ECHO_SUB_ARM(w0);  ECHO_SUB_ARM(w1);  ECHO_SUB_ARM(w2);  ECHO_SUB_ARM(w3);
        ECHO_SUB_ARM(w4);  ECHO_SUB_ARM(w5);  ECHO_SUB_ARM(w6);  ECHO_SUB_ARM(w7);
        ECHO_SUB_ARM(w8);  ECHO_SUB_ARM(w9);  ECHO_SUB_ARM(w10); ECHO_SUB_ARM(w11);
        ECHO_SUB_ARM(w12); ECHO_SUB_ARM(w13); ECHO_SUB_ARM(w14); ECHO_SUB_ARM(w15);

        uint8x16_t t;
        t = w1;  w1 = w5;  w5 = w9;  w9 = w13; w13 = t;
        t = w2;  w2 = w10; w10 = t;
        t = w6;  w6 = w14; w14 = t;
        t = w15; w15 = w11; w11 = w7; w7 = w3; w3 = t;

        ECHO_MIX_COL_ARM(w0,  w1,  w2,  w3);
        ECHO_MIX_COL_ARM(w4,  w5,  w6,  w7);
        ECHO_MIX_COL_ARM(w8,  w9,  w10, w11);
        ECHO_MIX_COL_ARM(w12, w13, w14, w15);
    }

    vst1q_u8(output +  0, veorq_u8(veorq_u8(iv, m0), veorq_u8(w0, w8)));
    vst1q_u8(output + 16, veorq_u8(veorq_u8(iv, m1), veorq_u8(w1, w9)));
    vst1q_u8(output + 32, veorq_u8(veorq_u8(iv, m2), veorq_u8(w2, w10)));
    vst1q_u8(output + 48, veorq_u8(veorq_u8(iv, m3), veorq_u8(w3, w11)));
}

/* =========================================================================
 * 5. SHAvite-3-512 (ARMv8 Crypto AES)
 * ========================================================================= */

static const uint32_t SHAVITE_IV512_ARM[16] = {
    0x72FCCDD8U, 0x79CA4727U, 0x128A077BU, 0x40D55AECU,
    0xD1901A06U, 0x430AE307U, 0xB29F5CD1U, 0xDF07FBFCU,
    0x8E45D73DU, 0x681AB538U, 0xBDE86578U, 0xDD577E47U,
    0xE275EADEU, 0x502D9FCDU, 0xB9357178U, 0x022A4B9AU
};

void xmrig_shavite512_arm(const uint8_t *data, size_t size, uint8_t *output)
{
    if (size >= 110) {
        sph_shavite512_context ctx;
        sph_shavite512_init(&ctx);
        sph_shavite512(&ctx, data, size);
        sph_shavite512_close(&ctx, output);
        return;
    }

    uint8_t buf[128];
    memset(buf, 0, sizeof(buf));
    if (size > 0) {
        memcpy(buf, data, size);
    }
    buf[size] = 0x80;
    uint32_t count0 = (uint32_t)(size << 3);
    memcpy(buf + 110, &count0, 4);
    buf[126] = 0x00;
    buf[127] = 0x02; /* 512 bits (LE 16-bit) */

    const uint8x16_t zero = vdupq_n_u8(0);
    uint32_t rk32[112 * 4];
    memcpy(rk32, buf, 128);

    const uint32_t c32_a[4]  = { count0, 0, 0, ~0U };
    const uint32_t c164_a[4] = { 0, 0, 0, ~count0 };
    const uint32_t c316_a[4] = { 0, 0, count0, ~0U };
    const uint32_t c440_a[4] = { 0, count0, 0, ~0U };
    const uint8x16_t cnt_u32  = vreinterpretq_u8_u32(vld1q_u32(c32_a));
    const uint8x16_t cnt_u164 = vreinterpretq_u8_u32(vld1q_u32(c164_a));
    const uint8x16_t cnt_u316 = vreinterpretq_u8_u32(vld1q_u32(c316_a));
    const uint8x16_t cnt_u440 = vreinterpretq_u8_u32(vld1q_u32(c440_a));

    int v = 8;
    for (;;) {
        for (int s = 0; s < 4; ++s) {
            uint32x4_t w8 = vld1q_u32(rk32 + (v - 8) * 4);
            uint8x16_t rot = vreinterpretq_u8_u32(vextq_u32(w8, w8, 1));
            uint8x16_t t = vaesmcq_u8(vaeseq_u8(rot, zero));
            t = veorq_u8(t, vreinterpretq_u8_u32(vld1q_u32(rk32 + (v - 1) * 4)));
            if (v == 8) {
                t = veorq_u8(t, cnt_u32);
            } else if (v == 110) {
                t = veorq_u8(t, cnt_u440);
            }
            vst1q_u32(rk32 + v * 4, vreinterpretq_u32_u8(t));
            ++v;

            w8 = vld1q_u32(rk32 + (v - 8) * 4);
            rot = vreinterpretq_u8_u32(vextq_u32(w8, w8, 1));
            t = vaesmcq_u8(vaeseq_u8(rot, zero));
            t = veorq_u8(t, vreinterpretq_u8_u32(vld1q_u32(rk32 + (v - 1) * 4)));
            if (v == 41) {
                t = veorq_u8(t, cnt_u164);
            } else if (v == 79) {
                t = veorq_u8(t, cnt_u316);
            }
            vst1q_u32(rk32 + v * 4, vreinterpretq_u32_u8(t));
            ++v;
        }
        if (v == 112) {
            break;
        }
        for (int s = 0; s < 8; ++s) {
            uint32x4_t a = vld1q_u32(rk32 + (v - 8) * 4);
            uint32x4_t b = vld1q_u32(rk32 + (v * 4) - 7);
            vst1q_u32(rk32 + v * 4, veorq_u32(a, b));
            ++v;
        }
    }

    const uint8x16_t iv0 = vreinterpretq_u8_u32(vld1q_u32(SHAVITE_IV512_ARM +  0));
    const uint8x16_t iv1 = vreinterpretq_u8_u32(vld1q_u32(SHAVITE_IV512_ARM +  4));
    const uint8x16_t iv2 = vreinterpretq_u8_u32(vld1q_u32(SHAVITE_IV512_ARM +  8));
    const uint8x16_t iv3 = vreinterpretq_u8_u32(vld1q_u32(SHAVITE_IV512_ARM + 12));

    uint8x16_t p0 = iv0, p1 = iv1, p2 = iv2, p3 = iv3;

    v = 0;
    for (int r = 0; r < 14; ++r) {
        uint8x16_t x0 = vaesmcq_u8(vaeseq_u8(p1, vreinterpretq_u8_u32(vld1q_u32(rk32 + (v + 0) * 4))));
        uint8x16_t x1 = vaesmcq_u8(vaeseq_u8(p3, vreinterpretq_u8_u32(vld1q_u32(rk32 + (v + 4) * 4))));
        x0 = vaesmcq_u8(vaeseq_u8(x0, vreinterpretq_u8_u32(vld1q_u32(rk32 + (v + 1) * 4))));
        x1 = vaesmcq_u8(vaeseq_u8(x1, vreinterpretq_u8_u32(vld1q_u32(rk32 + (v + 5) * 4))));
        x0 = vaesmcq_u8(vaeseq_u8(x0, vreinterpretq_u8_u32(vld1q_u32(rk32 + (v + 2) * 4))));
        x1 = vaesmcq_u8(vaeseq_u8(x1, vreinterpretq_u8_u32(vld1q_u32(rk32 + (v + 6) * 4))));
        x0 = vaesmcq_u8(vaeseq_u8(x0, vreinterpretq_u8_u32(vld1q_u32(rk32 + (v + 3) * 4))));
        x1 = vaesmcq_u8(vaeseq_u8(x1, vreinterpretq_u8_u32(vld1q_u32(rk32 + (v + 7) * 4))));
        v += 8;

        p0 = veorq_u8(p0, x0);
        p2 = veorq_u8(p2, x1);

        uint8x16_t t = p3;
        p3 = p2;
        p2 = p1;
        p1 = p0;
        p0 = t;
    }

    vst1q_u8(output +  0, veorq_u8(iv0, p0));
    vst1q_u8(output + 16, veorq_u8(iv1, p1));
    vst1q_u8(output + 32, veorq_u8(iv2, p2));
    vst1q_u8(output + 48, veorq_u8(iv3, p3));
}

/* =========================================================================
 * 6. Groestl-512 (ARMv8 Crypto AES + NEON row-major)
 * ========================================================================= */

static const uint8_t GROESTL_SHUF_ARM[8][16] = {
    /* shift 0  */ {  0, 13, 10,  7,  4,  1, 14, 11,  8,  5,  2, 15, 12,  9,  6,  3 },
    /* shift 1  */ {  1, 14, 11,  8,  5,  2, 15, 12,  9,  6,  3,  0, 13, 10,  7,  4 },
    /* shift 2  */ {  2, 15, 12,  9,  6,  3,  0, 13, 10,  7,  4,  1, 14, 11,  8,  5 },
    /* shift 3  */ {  3,  0, 13, 10,  7,  4,  1, 14, 11,  8,  5,  2, 15, 12,  9,  6 },
    /* shift 4  */ {  4,  1, 14, 11,  8,  5,  2, 15, 12,  9,  6,  3,  0, 13, 10,  7 },
    /* shift 5  */ {  5,  2, 15, 12,  9,  6,  3,  0, 13, 10,  7,  4,  1, 14, 11,  8 },
    /* shift 6  */ {  6,  3,  0, 13, 10,  7,  4,  1, 14, 11,  8,  5,  2, 15, 12,  9 },
    /* shift 11 */ { 11,  8,  5,  2, 15, 12,  9,  6,  3,  0, 13, 10,  7,  4,  1, 14 },
};

static inline void groestl_load_block_arm(const uint8_t *src, uint8x16_t r[8])
{
    const uint8x16_t c0 = vld1q_u8(src +   0);
    const uint8x16_t c1 = vld1q_u8(src +  16);
    const uint8x16_t c2 = vld1q_u8(src +  32);
    const uint8x16_t c3 = vld1q_u8(src +  48);
    const uint8x16_t c4 = vld1q_u8(src +  64);
    const uint8x16_t c5 = vld1q_u8(src +  80);
    const uint8x16_t c6 = vld1q_u8(src +  96);
    const uint8x16_t c7 = vld1q_u8(src + 112);

    const uint8x16_t p0 = vzip1q_u8(c0, c1);
    const uint8x16_t p1 = vzip2q_u8(c0, c1);
    const uint8x16_t p2 = vzip1q_u8(c2, c3);
    const uint8x16_t p3 = vzip2q_u8(c2, c3);
    const uint8x16_t p4 = vzip1q_u8(c4, c5);
    const uint8x16_t p5 = vzip2q_u8(c4, c5);
    const uint8x16_t p6 = vzip1q_u8(c6, c7);
    const uint8x16_t p7 = vzip2q_u8(c6, c7);

    const uint32x4_t u0 = vreinterpretq_u32_u8(vzip1q_u8(p0, p1));
    const uint32x4_t u1 = vreinterpretq_u32_u8(vzip2q_u8(p0, p1));
    const uint32x4_t u2 = vreinterpretq_u32_u8(vzip1q_u8(p2, p3));
    const uint32x4_t u3 = vreinterpretq_u32_u8(vzip2q_u8(p2, p3));
    const uint32x4_t u4 = vreinterpretq_u32_u8(vzip1q_u8(p4, p5));
    const uint32x4_t u5 = vreinterpretq_u32_u8(vzip2q_u8(p4, p5));
    const uint32x4_t u6 = vreinterpretq_u32_u8(vzip1q_u8(p6, p7));
    const uint32x4_t u7 = vreinterpretq_u32_u8(vzip2q_u8(p6, p7));

    const uint64x2_t q0 = vreinterpretq_u64_u32(vzip1q_u32(u0, u2));
    const uint64x2_t q1 = vreinterpretq_u64_u32(vzip2q_u32(u0, u2));
    const uint64x2_t q2 = vreinterpretq_u64_u32(vzip1q_u32(u4, u6));
    const uint64x2_t q3 = vreinterpretq_u64_u32(vzip2q_u32(u4, u6));

    r[0] = vreinterpretq_u8_u64(vzip1q_u64(q0, q2));
    r[1] = vreinterpretq_u8_u64(vzip2q_u64(q0, q2));
    r[2] = vreinterpretq_u8_u64(vzip1q_u64(q1, q3));
    r[3] = vreinterpretq_u8_u64(vzip2q_u64(q1, q3));

    const uint64x2_t q4 = vreinterpretq_u64_u32(vzip1q_u32(u1, u3));
    const uint64x2_t q5 = vreinterpretq_u64_u32(vzip2q_u32(u1, u3));
    const uint64x2_t q6 = vreinterpretq_u64_u32(vzip1q_u32(u5, u7));
    const uint64x2_t q7 = vreinterpretq_u64_u32(vzip2q_u32(u5, u7));

    r[4] = vreinterpretq_u8_u64(vzip1q_u64(q4, q6));
    r[5] = vreinterpretq_u8_u64(vzip2q_u64(q4, q6));
    r[6] = vreinterpretq_u8_u64(vzip1q_u64(q5, q7));
    r[7] = vreinterpretq_u8_u64(vzip2q_u64(q5, q7));
}

static inline void groestl_store_tail_arm(const uint8x16_t r[8], uint8_t *dst)
{
    const uint16x8_t a0 = vreinterpretq_u16_u8(vzip2q_u8(r[0], r[1]));
    const uint16x8_t a1 = vreinterpretq_u16_u8(vzip2q_u8(r[2], r[3]));
    const uint16x8_t a2 = vreinterpretq_u16_u8(vzip2q_u8(r[4], r[5]));
    const uint16x8_t a3 = vreinterpretq_u16_u8(vzip2q_u8(r[6], r[7]));

    const uint32x4_t b0 = vreinterpretq_u32_u16(vzip1q_u16(a0, a1));
    const uint32x4_t b1 = vreinterpretq_u32_u16(vzip2q_u16(a0, a1));
    const uint32x4_t b2 = vreinterpretq_u32_u16(vzip1q_u16(a2, a3));
    const uint32x4_t b3 = vreinterpretq_u32_u16(vzip2q_u16(a2, a3));

    vst1q_u8(dst +  0, vreinterpretq_u8_u32(vzip1q_u32(b0, b2)));
    vst1q_u8(dst + 16, vreinterpretq_u8_u32(vzip2q_u32(b0, b2)));
    vst1q_u8(dst + 32, vreinterpretq_u8_u32(vzip1q_u32(b1, b3)));
    vst1q_u8(dst + 48, vreinterpretq_u8_u32(vzip2q_u32(b1, b3)));
}

static inline void groestl_mix_bytes_arm(uint8x16_t r[8], uint8x16_t poly)
{
    uint8x16_t t[8], a[8];
    for (int i = 0; i < 8; ++i) {
        t[i] = veorq_u8(r[i], r[(i + 1) & 7]);
        a[i] = veorq_u8(r[i], r[(i + 2) & 7]);
    }

    uint8x16_t out[8];
    for (int i = 0; i < 8; ++i) {
        const uint8x16_t c0 = veorq_u8(veorq_u8(r[(i + 2) & 7], t[(i + 4) & 7]), t[(i + 6) & 7]);
        const uint8x16_t c1 = veorq_u8(veorq_u8(t[i], r[(i + 2) & 7]), a[(i + 5) & 7]);
        const uint8x16_t c2 = veorq_u8(t[(i + 3) & 7], t[(i + 6) & 7]);
        out[i] = veorq_u8(c0, gf2_xtime_arm(veorq_u8(c1, gf2_xtime_arm(c2, poly)), poly));
    }

    for (int i = 0; i < 8; ++i) {
        r[i] = out[i];
    }
}

static void groestl_perm_p_arm(uint8x16_t r[8])
{
    static const uint8_t BASE_C[16] = {
        0x00, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70,
        0x80, 0x90, 0xA0, 0xB0, 0xC0, 0xD0, 0xE0, 0xF0
    };
    const uint8x16_t zero   = vdupq_n_u8(0);
    const uint8x16_t poly   = vdupq_n_u8(0x1B);
    const uint8x16_t base_c = vld1q_u8(BASE_C);
    const uint8x16_t s0 = vld1q_u8(GROESTL_SHUF_ARM[0]);
    const uint8x16_t s1 = vld1q_u8(GROESTL_SHUF_ARM[1]);
    const uint8x16_t s2 = vld1q_u8(GROESTL_SHUF_ARM[2]);
    const uint8x16_t s3 = vld1q_u8(GROESTL_SHUF_ARM[3]);
    const uint8x16_t s4 = vld1q_u8(GROESTL_SHUF_ARM[4]);
    const uint8x16_t s5 = vld1q_u8(GROESTL_SHUF_ARM[5]);
    const uint8x16_t s6 = vld1q_u8(GROESTL_SHUF_ARM[6]);
    const uint8x16_t s7 = vld1q_u8(GROESTL_SHUF_ARM[7]);

    for (int round = 0; round < 14; ++round) {
        r[0] = veorq_u8(r[0], veorq_u8(base_c, vdupq_n_u8((uint8_t)round)));
        r[0] = vaeseq_u8(vqtbl1q_u8(r[0], s0), zero);
        r[1] = vaeseq_u8(vqtbl1q_u8(r[1], s1), zero);
        r[2] = vaeseq_u8(vqtbl1q_u8(r[2], s2), zero);
        r[3] = vaeseq_u8(vqtbl1q_u8(r[3], s3), zero);
        r[4] = vaeseq_u8(vqtbl1q_u8(r[4], s4), zero);
        r[5] = vaeseq_u8(vqtbl1q_u8(r[5], s5), zero);
        r[6] = vaeseq_u8(vqtbl1q_u8(r[6], s6), zero);
        r[7] = vaeseq_u8(vqtbl1q_u8(r[7], s7), zero);
        groestl_mix_bytes_arm(r, poly);
    }
}

static void groestl_perm_q_arm(uint8x16_t r[8])
{
    static const uint8_t BASE_C[16] = {
        0xFF, 0xEF, 0xDF, 0xCF, 0xBF, 0xAF, 0x9F, 0x8F,
        0x7F, 0x6F, 0x5F, 0x4F, 0x3F, 0x2F, 0x1F, 0x0F
    };
    const uint8x16_t zero   = vdupq_n_u8(0);
    const uint8x16_t poly   = vdupq_n_u8(0x1B);
    const uint8x16_t ff     = vdupq_n_u8(0xFF);
    const uint8x16_t base_c = vld1q_u8(BASE_C);
    const uint8x16_t s0 = vld1q_u8(GROESTL_SHUF_ARM[1]);
    const uint8x16_t s1 = vld1q_u8(GROESTL_SHUF_ARM[3]);
    const uint8x16_t s2 = vld1q_u8(GROESTL_SHUF_ARM[5]);
    const uint8x16_t s3 = vld1q_u8(GROESTL_SHUF_ARM[7]);
    const uint8x16_t s4 = vld1q_u8(GROESTL_SHUF_ARM[0]);
    const uint8x16_t s5 = vld1q_u8(GROESTL_SHUF_ARM[2]);
    const uint8x16_t s6 = vld1q_u8(GROESTL_SHUF_ARM[4]);
    const uint8x16_t s7 = vld1q_u8(GROESTL_SHUF_ARM[6]);

    for (int round = 0; round < 14; ++round) {
        r[0] = veorq_u8(r[0], ff);
        r[1] = veorq_u8(r[1], ff);
        r[2] = veorq_u8(r[2], ff);
        r[3] = veorq_u8(r[3], ff);
        r[4] = veorq_u8(r[4], ff);
        r[5] = veorq_u8(r[5], ff);
        r[6] = veorq_u8(r[6], ff);
        r[7] = veorq_u8(r[7], veorq_u8(base_c, vdupq_n_u8((uint8_t)round)));

        r[0] = vaeseq_u8(vqtbl1q_u8(r[0], s0), zero);
        r[1] = vaeseq_u8(vqtbl1q_u8(r[1], s1), zero);
        r[2] = vaeseq_u8(vqtbl1q_u8(r[2], s2), zero);
        r[3] = vaeseq_u8(vqtbl1q_u8(r[3], s3), zero);
        r[4] = vaeseq_u8(vqtbl1q_u8(r[4], s4), zero);
        r[5] = vaeseq_u8(vqtbl1q_u8(r[5], s5), zero);
        r[6] = vaeseq_u8(vqtbl1q_u8(r[6], s6), zero);
        r[7] = vaeseq_u8(vqtbl1q_u8(r[7], s7), zero);
        groestl_mix_bytes_arm(r, poly);
    }
}

static inline void groestl_compress_block_arm(uint8x16_t h[8], const uint8_t *block)
{
    uint8x16_t m[8], p[8];
    groestl_load_block_arm(block, m);
    for (int i = 0; i < 8; ++i) {
        p[i] = veorq_u8(h[i], m[i]);
    }
    groestl_perm_p_arm(p);
    groestl_perm_q_arm(m);
    for (int i = 0; i < 8; ++i) {
        h[i] = veorq_u8(veorq_u8(h[i], p[i]), m[i]);
    }
}

void xmrig_groestl512_arm(const uint8_t *data, size_t size, uint8_t *output)
{
    static const uint8_t IV6[16] = { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2 };
    uint8x16_t h[8];
    for (int i = 0; i < 8; ++i) {
        h[i] = vdupq_n_u8(0);
    }
    h[6] = vld1q_u8(IV6);

    uint64_t blocks = 0;
    while (size >= 128) {
        groestl_compress_block_arm(h, data);
        data += 128;
        size -= 128;
        ++blocks;
    }

    uint8_t pad[256];
    memset(pad, 0, sizeof(pad));
    if (size > 0) {
        memcpy(pad, data, size);
    }
    pad[size] = 0x80;

    if (size < 120) {
        ++blocks;
        store_be64_arm(pad + 120, blocks);
        groestl_compress_block_arm(h, pad);
    } else {
        blocks += 2;
        store_be64_arm(pad + 248, blocks);
        groestl_compress_block_arm(h, pad);
        groestl_compress_block_arm(h, pad + 128);
    }

    uint8x16_t p[8];
    for (int i = 0; i < 8; ++i) {
        p[i] = h[i];
    }
    groestl_perm_p_arm(p);
    for (int i = 0; i < 8; ++i) {
        h[i] = veorq_u8(h[i], p[i]);
    }
    groestl_store_tail_arm(h, output);
}

/* =========================================================================
 * 7. Fugue-512 (ARMv8 Crypto AES + NEON GF(2^8) Super-Mix + ring buffer)
 * ========================================================================= */

static inline uint32_t bswap32_arm(uint32_t x)
{
    return ((x & 0x000000FFU) << 24)
         | ((x & 0x0000FF00U) <<  8)
         | ((x & 0x00FF0000U) >>  8)
         | ((x & 0xFF000000U) >> 24);
}

static const uint32_t FUGUE_IV512_BE_ARM[16] = {
    0x7ea50788U, 0x75af16e6U, 0xdbe4d3c5U, 0x27b09aacU,
    0x17f115d9U, 0x54cceeb6U, 0x0b02e806U, 0xd1ef924aU,
    0xc9e2c6aaU, 0x9813b2ddU, 0x3858e6caU, 0x3f207f43U,
    0xe778ea25U, 0xd6dd1f95U, 0x1dd16edaU, 0x67353ee1U
};

static const uint8_t FUGUE_MOD36_ARM[72] = {
     0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,
    18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,
     0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,
    18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35
};

static inline uint8x16_t fugue_smix_vec_arm(uint8x16_t x)
{
    static const uint8_t INV_SR[16]    = {  0, 13, 10,  7,  4,  1, 14, 11,  8,  5,  2, 15, 12,  9,  6,  3 };
    static const uint8_t ROT1[16]      = {  1,  2,  3,  0,  5,  6,  7,  4,  9, 10, 11,  8, 13, 14, 15, 12 };
    static const uint8_t ROT2[16]      = {  2,  3,  0,  1,  6,  7,  4,  5, 10, 11,  8,  9, 14, 15, 12, 13 };
    static const uint8_t ROT3[16]      = {  3,  0,  1,  2,  7,  4,  5,  6, 11,  8,  9, 10, 15, 12, 13, 14 };
    static const uint8_t SHUF_DIAG[16] = {  0,  5, 10, 15,  4,  9, 14,  3,  8, 13,  2,  7, 12,  1,  6, 11 };
    static const uint8_t SHUF_YD[16]   = {  0,  5, 10, 15,  0,  5, 10, 15,  0,  5, 10, 15,  0,  5, 10, 15 };

    const uint8x16_t zero = vdupq_n_u8(0);
    const uint8x16_t poly = vdupq_n_u8(0x1b);

    uint8x16_t y1 = vaeseq_u8(vqtbl1q_u8(x, vld1q_u8(INV_SR)), zero);
    uint8x16_t y2 = gf2_xtime_arm(y1, poly);
    uint8x16_t y4 = gf2_xtime_arm(y2, poly);
    uint8x16_t y7 = veorq_u8(veorq_u8(y4, y2), y1);

    uint8x16_t C = veorq_u8(
        veorq_u8(y1, vqtbl1q_u8(y4, vld1q_u8(ROT1))),
        veorq_u8(vqtbl1q_u8(y7, vld1q_u8(ROT2)), vqtbl1q_u8(y1, vld1q_u8(ROT3)))
    );
    uint8x16_t C_diag = vqtbl1q_u8(C, vld1q_u8(SHUF_DIAG));

    uint32x4_t y1_32 = vreinterpretq_u32_u8(y1);
    uint32x4_t c1    = veorq_u32(y1_32, vextq_u32(y1_32, y1_32, 2));
    c1               = veorq_u32(c1, vrev64q_u32(c1));
    uint8x16_t s1    = veorq_u8(vreinterpretq_u8_u32(c1), vqtbl1q_u8(y1, vld1q_u8(SHUF_YD)));
    uint8x16_t s2    = gf2_xtime_arm(s1, poly);
    uint8x16_t s4    = gf2_xtime_arm(s2, poly);
    uint8x16_t s7    = veorq_u8(veorq_u8(s4, s2), s1);

    uint32x4_t s74 = vzip1q_u32(vreinterpretq_u32_u8(s7), vreinterpretq_u32_u8(s4));
    uint8x16_t R   = vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(s1), vreinterpretq_u64_u32(s74)));

    return veorq_u8(C_diag, R);
}

#define FUGUE_S_ARM(off) S[FUGUE_MOD36_ARM[b + (off)]]

static inline void fugue_smix_at_arm(uint32_t *S, unsigned b)
{
    uint32_t tmp[4] = { FUGUE_S_ARM(0), FUGUE_S_ARM(1), FUGUE_S_ARM(2), FUGUE_S_ARM(3) };
    uint8x16_t v = fugue_smix_vec_arm(vreinterpretq_u8_u32(vld1q_u32(tmp)));
    vst1q_u32(tmp, vreinterpretq_u32_u8(v));
    FUGUE_S_ARM(0) = tmp[0];
    FUGUE_S_ARM(1) = tmp[1];
    FUGUE_S_ARM(2) = tmp[2];
    FUGUE_S_ARM(3) = tmp[3];
}

static inline void fugue512_round_word_arm(uint32_t *S, unsigned *bp, uint32_t q)
{
    unsigned b = *bp;
    FUGUE_S_ARM(22) ^= FUGUE_S_ARM(0);
    FUGUE_S_ARM(0)   = q;
    FUGUE_S_ARM(8)  ^= q;
    FUGUE_S_ARM(1)  ^= FUGUE_S_ARM(24);
    FUGUE_S_ARM(4)  ^= FUGUE_S_ARM(27);
    FUGUE_S_ARM(7)  ^= FUGUE_S_ARM(30);

    for (int sub = 0; sub < 4; ++sub) {
        b = (b >= 3) ? (b - 3) : (b + 33);
        FUGUE_S_ARM(0)  ^= FUGUE_S_ARM(4);  FUGUE_S_ARM(1)  ^= FUGUE_S_ARM(5);  FUGUE_S_ARM(2)  ^= FUGUE_S_ARM(6);
        FUGUE_S_ARM(18) ^= FUGUE_S_ARM(4);  FUGUE_S_ARM(19) ^= FUGUE_S_ARM(5);  FUGUE_S_ARM(20) ^= FUGUE_S_ARM(6);
        fugue_smix_at_arm(S, b);
    }
    *bp = b;
}

void xmrig_fugue512_arm(const uint8_t *data, size_t size, uint8_t *output)
{
    uint32_t S[36];
    memset(S, 0, 20 * sizeof(uint32_t));
    memcpy(S + 20, FUGUE_IV512_BE_ARM, 16 * sizeof(uint32_t));
    unsigned b = 0;

    size_t i = 0;
    for (; i + 4 <= size; i += 4) {
        uint32_t q;
        memcpy(&q, data + i, 4);
        fugue512_round_word_arm(S, &b, q);
    }
    if (i < size) {
        uint8_t tail[4] = { 0, 0, 0, 0 };
        memcpy(tail, data + i, size - i);
        uint32_t q;
        memcpy(&q, tail, 4);
        fugue512_round_word_arm(S, &b, q);
    }
    uint64_t bitlen = (uint64_t)size * 8ULL;
    fugue512_round_word_arm(S, &b, bswap32_arm((uint32_t)(bitlen >> 32)));
    fugue512_round_word_arm(S, &b, bswap32_arm((uint32_t)(bitlen)));

    for (int r = 0; r < 32; ++r) {
        b = (b >= 3) ? (b - 3) : (b + 33);
        FUGUE_S_ARM(0)  ^= FUGUE_S_ARM(4);  FUGUE_S_ARM(1)  ^= FUGUE_S_ARM(5);  FUGUE_S_ARM(2)  ^= FUGUE_S_ARM(6);
        FUGUE_S_ARM(18) ^= FUGUE_S_ARM(4);  FUGUE_S_ARM(19) ^= FUGUE_S_ARM(5);  FUGUE_S_ARM(20) ^= FUGUE_S_ARM(6);
        fugue_smix_at_arm(S, b);
    }

    for (int r = 0; r < 13; ++r) {
        uint32_t s0 = FUGUE_S_ARM(0);
        FUGUE_S_ARM(4) ^= s0; FUGUE_S_ARM(9) ^= s0; FUGUE_S_ARM(18) ^= s0; FUGUE_S_ARM(27) ^= s0;
        b = (b >= 9) ? (b - 9) : (b + 27);
        fugue_smix_at_arm(S, b);

        s0 = FUGUE_S_ARM(0);
        FUGUE_S_ARM(4) ^= s0; FUGUE_S_ARM(10) ^= s0; FUGUE_S_ARM(18) ^= s0; FUGUE_S_ARM(27) ^= s0;
        b = (b >= 9) ? (b - 9) : (b + 27);
        fugue_smix_at_arm(S, b);

        s0 = FUGUE_S_ARM(0);
        FUGUE_S_ARM(4) ^= s0; FUGUE_S_ARM(10) ^= s0; FUGUE_S_ARM(19) ^= s0; FUGUE_S_ARM(27) ^= s0;
        b = (b >= 9) ? (b - 9) : (b + 27);
        fugue_smix_at_arm(S, b);

        s0 = FUGUE_S_ARM(0);
        FUGUE_S_ARM(4) ^= s0; FUGUE_S_ARM(10) ^= s0; FUGUE_S_ARM(19) ^= s0; FUGUE_S_ARM(28) ^= s0;
        b = (b >= 8) ? (b - 8) : (b + 28);
        fugue_smix_at_arm(S, b);
    }

    uint32_t s0 = FUGUE_S_ARM(0);
    FUGUE_S_ARM(4) ^= s0; FUGUE_S_ARM(9) ^= s0; FUGUE_S_ARM(18) ^= s0; FUGUE_S_ARM(27) ^= s0;

    uint32_t out_w[16] = {
        FUGUE_S_ARM( 1), FUGUE_S_ARM( 2), FUGUE_S_ARM( 3), FUGUE_S_ARM( 4),
        FUGUE_S_ARM( 9), FUGUE_S_ARM(10), FUGUE_S_ARM(11), FUGUE_S_ARM(12),
        FUGUE_S_ARM(18), FUGUE_S_ARM(19), FUGUE_S_ARM(20), FUGUE_S_ARM(21),
        FUGUE_S_ARM(27), FUGUE_S_ARM(28), FUGUE_S_ARM(29), FUGUE_S_ARM(30)
    };
    memcpy(output, out_w, 64);
}

#undef FUGUE_S_ARM

#endif /* XMRIG_GHOSTRIDER_AES_ARM64 */

/* =========================================================================
 * Multi-way Pure-NEON Kernels: Blake-512 x2, BMW-512 x2, Skein-512 x2, Shabal-512 x4
 * ========================================================================= */

static inline uint32_t load_le32_arm(const uint8_t *p)
{
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint64_t load_le64_arm(const uint8_t *p)
{
    uint64_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint64_t load_be64_arm(const uint8_t *p)
{
    return ((uint64_t)p[0] << 56) | ((uint64_t)p[1] << 48)
         | ((uint64_t)p[2] << 40) | ((uint64_t)p[3] << 32)
         | ((uint64_t)p[4] << 24) | ((uint64_t)p[5] << 16)
         | ((uint64_t)p[6] <<  8) |  (uint64_t)p[7];
}

static inline uint64x2_t make_u64x2(uint64_t lo, uint64_t hi)
{
    uint64_t tmp[2] = { lo, hi };
    return vld1q_u64(tmp);
}

#define ROTL64_NEON(x, n) vsriq_n_u64(vshlq_n_u64((x), (n)), (x), 64 - (n))
#define ROTR64_NEON(x, n) vsriq_n_u64(vshlq_n_u64((x), 64 - (n)), (x), (n))

/* --- 2-Way NEON Blake-512 --- */

static const uint64_t BLAKE_IV512_ARM[8] = {
    0x6A09E667F3BCC908ULL, 0xBB67AE8584CAA73BULL,
    0x3C6EF372FE94F82BULL, 0xA54FF53A5F1D36F1ULL,
    0x510E527FADE682D1ULL, 0x9B05688C2B3E6C1FULL,
    0x1F83D9ABFB41BD6BULL, 0x5BE0CD19137E2179ULL
};

static const uint64_t BLAKE_C512_ARM[16] = {
    0x243F6A8885A308D3ULL, 0x13198A2E03707344ULL,
    0xA4093822299F31D0ULL, 0x082EFA98EC4E6C89ULL,
    0x452821E638D01377ULL, 0xBE5466CF34E90C6CULL,
    0xC0AC29B7C97C50DDULL, 0x3F84D5B5B5470917ULL,
    0x9216D5D98979FB1BULL, 0xD1310BA698DFB5ACULL,
    0x2FFD72DBD01ADFB7ULL, 0xB8E1AFED6A267E96ULL,
    0xBA7C9045F12C7F99ULL, 0x24A19947B3916CF7ULL,
    0x0801F2E2858EFC16ULL, 0x636920D871574E69ULL
};

static const uint8_t BLAKE_SIGMA_ARM[16][16] = {
    {  0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15 },
    { 14, 10,  4,  8,  9, 15, 13,  6,  1, 12,  0,  2, 11,  7,  5,  3 },
    { 11,  8, 12,  0,  5,  2, 15, 13, 10, 14,  3,  6,  7,  1,  9,  4 },
    {  7,  9,  3,  1, 13, 12, 11, 14,  2,  6,  5, 10,  4,  0, 15,  8 },
    {  9,  0,  5,  7,  2,  4, 10, 15, 14,  1, 11, 12,  6,  8,  3, 13 },
    {  2, 12,  6, 10,  0, 11,  8,  3,  4, 13,  7,  5, 15, 14,  1,  9 },
    { 12,  5,  1, 15, 14, 13,  4, 10,  0,  7,  6,  3,  9,  2,  8, 11 },
    { 13, 11,  7, 14, 12,  1,  3,  9,  5,  0, 15,  4,  8,  6,  2, 10 },
    {  6, 15, 14,  9, 11,  3,  0,  8, 12,  2, 13,  7,  1,  4, 10,  5 },
    { 10,  2,  8,  4,  7,  6,  1,  5, 15, 11,  9, 14,  3, 12, 13,  0 },
    {  0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15 },
    { 14, 10,  4,  8,  9, 15, 13,  6,  1, 12,  0,  2, 11,  7,  5,  3 },
    { 11,  8, 12,  0,  5,  2, 15, 13, 10, 14,  3,  6,  7,  1,  9,  4 },
    {  7,  9,  3,  1, 13, 12, 11, 14,  2,  6,  5, 10,  4,  0, 15,  8 },
    {  9,  0,  5,  7,  2,  4, 10, 15, 14,  1, 11, 12,  6,  8,  3, 13 },
    {  2, 12,  6, 10,  0, 11,  8,  3,  4, 13,  7,  5, 15, 14,  1,  9 }
};

#define BLAKE_G_NEON(a, b, c, d, i0, i1) do { \
    uint64x2_t _mc0 = veorq_u64(M[i0], vdupq_n_u64(BLAKE_C512_ARM[i1])); \
    (a) = vaddq_u64(vaddq_u64((a), (b)), _mc0); \
    (d) = vreinterpretq_u64_u32(vrev64q_u32(vreinterpretq_u32_u64(veorq_u64((d), (a))))); \
    (c) = vaddq_u64((c), (d)); \
    (b) = ROTR64_NEON(veorq_u64((b), (c)), 25); \
    uint64x2_t _mc1 = veorq_u64(M[i1], vdupq_n_u64(BLAKE_C512_ARM[i0])); \
    (a) = vaddq_u64(vaddq_u64((a), (b)), _mc1); \
    (d) = ROTR64_NEON(veorq_u64((d), (a)), 16); \
    (c) = vaddq_u64((c), (d)); \
    (b) = ROTR64_NEON(veorq_u64((b), (c)), 11); \
} while (0)

static void blake512_compress_x2_neon(
    uint64x2_t H[8],
    const uint8_t *b0, const uint8_t *b1,
    uint64_t t0, uint64_t t1)
{
    uint64x2_t M[16];
    for (int i = 0; i < 16; ++i) {
        const size_t off = (size_t)i * 8;
        M[i] = make_u64x2(load_be64_arm(b0 + off), load_be64_arm(b1 + off));
    }

    uint64x2_t v0  = H[0], v1  = H[1], v2  = H[2], v3  = H[3];
    uint64x2_t v4  = H[4], v5  = H[5], v6  = H[6], v7  = H[7];
    uint64x2_t v8  = vdupq_n_u64(BLAKE_C512_ARM[0]);
    uint64x2_t v9  = vdupq_n_u64(BLAKE_C512_ARM[1]);
    uint64x2_t v10 = vdupq_n_u64(BLAKE_C512_ARM[2]);
    uint64x2_t v11 = vdupq_n_u64(BLAKE_C512_ARM[3]);
    uint64x2_t v12 = vdupq_n_u64(t0 ^ BLAKE_C512_ARM[4]);
    uint64x2_t v13 = vdupq_n_u64(t0 ^ BLAKE_C512_ARM[5]);
    uint64x2_t v14 = vdupq_n_u64(t1 ^ BLAKE_C512_ARM[6]);
    uint64x2_t v15 = vdupq_n_u64(t1 ^ BLAKE_C512_ARM[7]);

    for (int r = 0; r < 16; ++r) {
        const uint8_t *s = BLAKE_SIGMA_ARM[r];
        BLAKE_G_NEON(v0, v4, v8,  v12, s[ 0], s[ 1]);
        BLAKE_G_NEON(v1, v5, v9,  v13, s[ 2], s[ 3]);
        BLAKE_G_NEON(v2, v6, v10, v14, s[ 4], s[ 5]);
        BLAKE_G_NEON(v3, v7, v11, v15, s[ 6], s[ 7]);
        BLAKE_G_NEON(v0, v5, v10, v15, s[ 8], s[ 9]);
        BLAKE_G_NEON(v1, v6, v11, v12, s[10], s[11]);
        BLAKE_G_NEON(v2, v7, v8,  v13, s[12], s[13]);
        BLAKE_G_NEON(v3, v4, v9,  v14, s[14], s[15]);
    }

    H[0] = veorq_u64(H[0], veorq_u64(v0, v8));
    H[1] = veorq_u64(H[1], veorq_u64(v1, v9));
    H[2] = veorq_u64(H[2], veorq_u64(v2, v10));
    H[3] = veorq_u64(H[3], veorq_u64(v3, v11));
    H[4] = veorq_u64(H[4], veorq_u64(v4, v12));
    H[5] = veorq_u64(H[5], veorq_u64(v5, v13));
    H[6] = veorq_u64(H[6], veorq_u64(v6, v14));
    H[7] = veorq_u64(H[7], veorq_u64(v7, v15));
}

#undef BLAKE_G_NEON

void xmrig_blake512_x2_neon(
    const uint8_t *in0, const uint8_t *in1, size_t size,
    uint8_t *out0, uint8_t *out1)
{
    uint64x2_t H[8];
    for (int i = 0; i < 8; ++i) {
        H[i] = vdupq_n_u64(BLAKE_IV512_ARM[i]);
    }

    size_t off = 0;
    uint64_t t0 = 0, t1 = 0;
    while (size - off >= 128) {
        t0 += 1024;
        if (t0 < 1024) {
            ++t1;
        }
        blake512_compress_x2_neon(H, in0 + off, in1 + off, t0, t1);
        off += 128;
    }

    const size_t rem = size - off;
    const uint64_t total_bits = (uint64_t)size * 8ULL;
    uint8_t b0[128], b1[128];
    memset(b0, 0, 128);
    memset(b1, 0, 128);
    if (rem > 0) {
        memcpy(b0, in0 + off, rem);
        memcpy(b1, in1 + off, rem);
    }
    b0[rem] = 0x80;
    b1[rem] = 0x80;

    if (rem <= 111) {
        b0[111] |= 0x01; store_be64_arm(b0 + 120, total_bits);
        b1[111] |= 0x01; store_be64_arm(b1 + 120, total_bits);
        const uint64_t ft0 = (rem == 0) ? 0ULL : total_bits;
        blake512_compress_x2_neon(H, b0, b1, ft0, 0);
    } else {
        blake512_compress_x2_neon(H, b0, b1, total_bits, 0);
        memset(b0, 0, 128);
        b0[111] = 0x01;
        store_be64_arm(b0 + 120, total_bits);
        blake512_compress_x2_neon(H, b0, b0, 0, 0);
    }

    for (int i = 0; i < 8; ++i) {
        store_be64_arm(out0 + i * 8, vgetq_lane_u64(H[i], 0));
        store_be64_arm(out1 + i * 8, vgetq_lane_u64(H[i], 1));
    }
}

/* --- 2-Way NEON BMW-512 --- */

static const uint64_t BMW_IV512_ARM[16] = {
    0x8081828384858687ULL, 0x88898A8B8C8D8E8FULL,
    0x9091929394959697ULL, 0x98999A9B9C9D9E9FULL,
    0xA0A1A2A3A4A5A6A7ULL, 0xA8A9AAABACADAEAFULL,
    0xB0B1B2B3B4B5B6B7ULL, 0xB8B9BABBBCBDBEBFULL,
    0xC0C1C2C3C4C5C6C7ULL, 0xC8C9CACBCCCDCECFULL,
    0xD0D1D2D3D4D5D6D7ULL, 0xD8D9DADBDCDDDEDFULL,
    0xE0E1E2E3E4E5E6E7ULL, 0xE8E9EAEBECEDEEEFULL,
    0xF0F1F2F3F4F5F6F7ULL, 0xF8F9FAFBFCFDFEFFULL
};

static const uint64_t BMW_FINAL512_ARM[16] = {
    0xAAAAAAAAAAAAAAA0ULL, 0xAAAAAAAAAAAAAAA1ULL,
    0xAAAAAAAAAAAAAAA2ULL, 0xAAAAAAAAAAAAAAA3ULL,
    0xAAAAAAAAAAAAAAA4ULL, 0xAAAAAAAAAAAAAAA5ULL,
    0xAAAAAAAAAAAAAAA6ULL, 0xAAAAAAAAAAAAAAA7ULL,
    0xAAAAAAAAAAAAAAA8ULL, 0xAAAAAAAAAAAAAAA9ULL,
    0xAAAAAAAAAAAAAAAAULL, 0xAAAAAAAAAAAAAAABULL,
    0xAAAAAAAAAAAAAAACULL, 0xAAAAAAAAAAAAAAADULL,
    0xAAAAAAAAAAAAAAAEULL, 0xAAAAAAAAAAAAAAAFULL
};

static inline uint64x2_t bmw_sb0_neon(uint64x2_t x)
{
    return veorq_u64(
        veorq_u64(vshrq_n_u64(x, 1), vshlq_n_u64(x, 3)),
        veorq_u64(ROTL64_NEON(x, 4), ROTL64_NEON(x, 37)));
}

static inline uint64x2_t bmw_sb1_neon(uint64x2_t x)
{
    return veorq_u64(
        veorq_u64(vshrq_n_u64(x, 1), vshlq_n_u64(x, 2)),
        veorq_u64(ROTL64_NEON(x, 13), ROTL64_NEON(x, 43)));
}

static inline uint64x2_t bmw_sb2_neon(uint64x2_t x)
{
    return veorq_u64(
        veorq_u64(vshrq_n_u64(x, 2), vshlq_n_u64(x, 1)),
        veorq_u64(ROTL64_NEON(x, 19), ROTL64_NEON(x, 53)));
}

static inline uint64x2_t bmw_sb3_neon(uint64x2_t x)
{
    return veorq_u64(
        veorq_u64(vshrq_n_u64(x, 2), vshlq_n_u64(x, 2)),
        veorq_u64(ROTL64_NEON(x, 28), ROTL64_NEON(x, 59)));
}

static inline uint64x2_t bmw_sb4_neon(uint64x2_t x) { return veorq_u64(vshrq_n_u64(x, 1), x); }
static inline uint64x2_t bmw_sb5_neon(uint64x2_t x) { return veorq_u64(vshrq_n_u64(x, 2), x); }

static inline uint64x2_t rotl64_var_neon(uint64x2_t x, int n)
{
    int64x2_t shl = vdupq_n_s64(n);
    int64x2_t shr = vdupq_n_s64(-(64 - n));
    return vorrq_u64(vshlq_u64(x, shl), vshlq_u64(x, shr));
}

#define BMW_ADD_N(a, b) vaddq_u64((a), (b))
#define BMW_SUB_N(a, b) vsubq_u64((a), (b))
#define BMW_XOR_N(a, b) veorq_u64((a), (b))

static inline uint64x2_t bmw_add_elt_neon(const uint64x2_t M[16], const uint64x2_t H[16], int j)
{
    const int i0  = j & 15;
    const int i3  = (j + 3) & 15;
    const int i7  = (j + 7) & 15;
    const int i10 = (j + 10) & 15;
    const uint64x2_t k = vdupq_n_u64((uint64_t)(j + 16) * 0x0555555555555555ULL);
    uint64x2_t t = BMW_ADD_N(rotl64_var_neon(M[i0], i0 + 1), rotl64_var_neon(M[i3], i3 + 1));
    t = BMW_ADD_N(BMW_SUB_N(t, rotl64_var_neon(M[i10], i10 + 1)), k);
    return BMW_XOR_N(t, H[i7]);
}

static void bmw512_compress_x2_neon(const uint64x2_t M[16], const uint64x2_t H[16], uint64x2_t dH[16])
{
    uint64x2_t X[16];
    for (int i = 0; i < 16; ++i) {
        X[i] = BMW_XOR_N(M[i], H[i]);
    }

    uint64x2_t W[16];
    W[ 0] = BMW_ADD_N(BMW_ADD_N(BMW_ADD_N(BMW_SUB_N(X[ 5], X[ 7]), X[10]), X[13]), X[14]);
    W[ 1] = BMW_SUB_N(BMW_ADD_N(BMW_ADD_N(BMW_SUB_N(X[ 6], X[ 8]), X[11]), X[14]), X[15]);
    W[ 2] = BMW_ADD_N(BMW_SUB_N(BMW_ADD_N(BMW_ADD_N(X[ 0], X[ 7]), X[ 9]), X[12]), X[15]);
    W[ 3] = BMW_ADD_N(BMW_SUB_N(BMW_ADD_N(BMW_SUB_N(X[ 0], X[ 1]), X[ 8]), X[10]), X[13]);
    W[ 4] = BMW_SUB_N(BMW_SUB_N(BMW_ADD_N(BMW_ADD_N(X[ 1], X[ 2]), X[ 9]), X[11]), X[14]);
    W[ 5] = BMW_ADD_N(BMW_SUB_N(BMW_ADD_N(BMW_SUB_N(X[ 3], X[ 2]), X[10]), X[12]), X[15]);
    W[ 6] = BMW_ADD_N(BMW_SUB_N(BMW_SUB_N(BMW_SUB_N(X[ 4], X[ 0]), X[ 3]), X[11]), X[13]);
    W[ 7] = BMW_SUB_N(BMW_SUB_N(BMW_SUB_N(BMW_SUB_N(X[ 1], X[ 4]), X[ 5]), X[12]), X[14]);
    W[ 8] = BMW_SUB_N(BMW_ADD_N(BMW_SUB_N(BMW_SUB_N(X[ 2], X[ 5]), X[ 6]), X[13]), X[15]);
    W[ 9] = BMW_ADD_N(BMW_SUB_N(BMW_ADD_N(BMW_SUB_N(X[ 0], X[ 3]), X[ 6]), X[ 7]), X[14]);
    W[10] = BMW_ADD_N(BMW_SUB_N(BMW_SUB_N(BMW_SUB_N(X[ 8], X[ 1]), X[ 4]), X[ 7]), X[15]);
    W[11] = BMW_ADD_N(BMW_SUB_N(BMW_SUB_N(BMW_SUB_N(X[ 8], X[ 0]), X[ 2]), X[ 5]), X[ 9]);
    W[12] = BMW_ADD_N(BMW_SUB_N(BMW_SUB_N(BMW_ADD_N(X[ 1], X[ 3]), X[ 6]), X[ 9]), X[10]);
    W[13] = BMW_ADD_N(BMW_ADD_N(BMW_ADD_N(BMW_ADD_N(X[ 2], X[ 4]), X[ 7]), X[10]), X[11]);
    W[14] = BMW_SUB_N(BMW_SUB_N(BMW_ADD_N(BMW_SUB_N(X[ 3], X[ 5]), X[ 8]), X[11]), X[12]);
    W[15] = BMW_ADD_N(BMW_SUB_N(BMW_SUB_N(BMW_SUB_N(X[12], X[ 4]), X[ 6]), X[ 9]), X[13]);

    uint64x2_t Q[32];
    for (int u = 0; u < 15; u += 5) {
        Q[u + 0] = BMW_ADD_N(bmw_sb0_neon(W[u + 0]), H[u + 1]);
        Q[u + 1] = BMW_ADD_N(bmw_sb1_neon(W[u + 1]), H[u + 2]);
        Q[u + 2] = BMW_ADD_N(bmw_sb2_neon(W[u + 2]), H[u + 3]);
        Q[u + 3] = BMW_ADD_N(bmw_sb3_neon(W[u + 3]), H[u + 4]);
        Q[u + 4] = BMW_ADD_N(bmw_sb4_neon(W[u + 4]), H[u + 5]);
    }
    Q[15] = BMW_ADD_N(bmw_sb0_neon(W[15]), H[0]);

    for (int i = 16; i < 18; ++i) {
        uint64x2_t acc = bmw_add_elt_neon(M, H, i - 16);
        acc = BMW_ADD_N(acc, BMW_ADD_N(BMW_ADD_N(bmw_sb1_neon(Q[i - 16]), bmw_sb2_neon(Q[i - 15])),
                                       BMW_ADD_N(bmw_sb3_neon(Q[i - 14]), bmw_sb0_neon(Q[i - 13]))));
        acc = BMW_ADD_N(acc, BMW_ADD_N(BMW_ADD_N(bmw_sb1_neon(Q[i - 12]), bmw_sb2_neon(Q[i - 11])),
                                       BMW_ADD_N(bmw_sb3_neon(Q[i - 10]), bmw_sb0_neon(Q[i -  9]))));
        acc = BMW_ADD_N(acc, BMW_ADD_N(BMW_ADD_N(bmw_sb1_neon(Q[i -  8]), bmw_sb2_neon(Q[i -  7])),
                                       BMW_ADD_N(bmw_sb3_neon(Q[i -  6]), bmw_sb0_neon(Q[i -  5]))));
        acc = BMW_ADD_N(acc, BMW_ADD_N(BMW_ADD_N(bmw_sb1_neon(Q[i -  4]), bmw_sb2_neon(Q[i -  3])),
                                       BMW_ADD_N(bmw_sb3_neon(Q[i -  2]), bmw_sb0_neon(Q[i -  1]))));
        Q[i] = acc;
    }

    for (int i = 18; i < 32; ++i) {
        uint64x2_t acc = bmw_add_elt_neon(M, H, i - 16);
        acc = BMW_ADD_N(acc, BMW_ADD_N(BMW_ADD_N(Q[i - 16], ROTL64_NEON(Q[i - 15],  5)),
                                       BMW_ADD_N(Q[i - 14], ROTL64_NEON(Q[i - 13], 11))));
        acc = BMW_ADD_N(acc, BMW_ADD_N(BMW_ADD_N(Q[i - 12], ROTL64_NEON(Q[i - 11], 27)),
                                       BMW_ADD_N(Q[i - 10], ROTL64_NEON(Q[i -  9], 32))));
        acc = BMW_ADD_N(acc, BMW_ADD_N(BMW_ADD_N(Q[i -  8], ROTL64_NEON(Q[i -  7], 37)),
                                       BMW_ADD_N(Q[i -  6], ROTL64_NEON(Q[i -  5], 43))));
        acc = BMW_ADD_N(acc, BMW_ADD_N(BMW_ADD_N(Q[i -  4], ROTL64_NEON(Q[i -  3], 53)),
                                       BMW_ADD_N(bmw_sb4_neon(Q[i - 2]), bmw_sb5_neon(Q[i - 1]))));
        Q[i] = acc;
    }

    uint64x2_t xl = BMW_XOR_N(BMW_XOR_N(BMW_XOR_N(Q[16], Q[17]), BMW_XOR_N(Q[18], Q[19])),
                              BMW_XOR_N(BMW_XOR_N(Q[20], Q[21]), BMW_XOR_N(Q[22], Q[23])));
    uint64x2_t xh = BMW_XOR_N(xl,
                    BMW_XOR_N(BMW_XOR_N(BMW_XOR_N(Q[24], Q[25]), BMW_XOR_N(Q[26], Q[27])),
                              BMW_XOR_N(BMW_XOR_N(Q[28], Q[29]), BMW_XOR_N(Q[30], Q[31]))));

    dH[ 0] = BMW_ADD_N(BMW_XOR_N(BMW_XOR_N(vshlq_n_u64(xh,  5), vshrq_n_u64(Q[16], 5)), M[ 0]), BMW_XOR_N(BMW_XOR_N(xl, Q[24]), Q[ 0]));
    dH[ 1] = BMW_ADD_N(BMW_XOR_N(BMW_XOR_N(vshrq_n_u64(xh,  7), vshlq_n_u64(Q[17], 8)), M[ 1]), BMW_XOR_N(BMW_XOR_N(xl, Q[25]), Q[ 1]));
    dH[ 2] = BMW_ADD_N(BMW_XOR_N(BMW_XOR_N(vshrq_n_u64(xh,  5), vshlq_n_u64(Q[18], 5)), M[ 2]), BMW_XOR_N(BMW_XOR_N(xl, Q[26]), Q[ 2]));
    dH[ 3] = BMW_ADD_N(BMW_XOR_N(BMW_XOR_N(vshrq_n_u64(xh,  1), vshlq_n_u64(Q[19], 5)), M[ 3]), BMW_XOR_N(BMW_XOR_N(xl, Q[27]), Q[ 3]));
    dH[ 4] = BMW_ADD_N(BMW_XOR_N(BMW_XOR_N(vshrq_n_u64(xh,  3), Q[20]),                 M[ 4]), BMW_XOR_N(BMW_XOR_N(xl, Q[28]), Q[ 4]));
    dH[ 5] = BMW_ADD_N(BMW_XOR_N(BMW_XOR_N(vshlq_n_u64(xh,  6), vshrq_n_u64(Q[21], 6)), M[ 5]), BMW_XOR_N(BMW_XOR_N(xl, Q[29]), Q[ 5]));
    dH[ 6] = BMW_ADD_N(BMW_XOR_N(BMW_XOR_N(vshrq_n_u64(xh,  4), vshlq_n_u64(Q[22], 6)), M[ 6]), BMW_XOR_N(BMW_XOR_N(xl, Q[30]), Q[ 6]));
    dH[ 7] = BMW_ADD_N(BMW_XOR_N(BMW_XOR_N(vshrq_n_u64(xh, 11), vshlq_n_u64(Q[23], 2)), M[ 7]), BMW_XOR_N(BMW_XOR_N(xl, Q[31]), Q[ 7]));

    dH[ 8] = BMW_ADD_N(BMW_ADD_N(ROTL64_NEON(dH[4],  9), BMW_XOR_N(BMW_XOR_N(xh, Q[24]), M[ 8])), BMW_XOR_N(BMW_XOR_N(vshlq_n_u64(xl, 8), Q[23]), Q[ 8]));
    dH[ 9] = BMW_ADD_N(BMW_ADD_N(ROTL64_NEON(dH[5], 10), BMW_XOR_N(BMW_XOR_N(xh, Q[25]), M[ 9])), BMW_XOR_N(BMW_XOR_N(vshrq_n_u64(xl, 6), Q[16]), Q[ 9]));
    dH[10] = BMW_ADD_N(BMW_ADD_N(ROTL64_NEON(dH[6], 11), BMW_XOR_N(BMW_XOR_N(xh, Q[26]), M[10])), BMW_XOR_N(BMW_XOR_N(vshlq_n_u64(xl, 6), Q[17]), Q[10]));
    dH[11] = BMW_ADD_N(BMW_ADD_N(ROTL64_NEON(dH[7], 12), BMW_XOR_N(BMW_XOR_N(xh, Q[27]), M[11])), BMW_XOR_N(BMW_XOR_N(vshlq_n_u64(xl, 4), Q[18]), Q[11]));
    dH[12] = BMW_ADD_N(BMW_ADD_N(ROTL64_NEON(dH[0], 13), BMW_XOR_N(BMW_XOR_N(xh, Q[28]), M[12])), BMW_XOR_N(BMW_XOR_N(vshrq_n_u64(xl, 3), Q[19]), Q[12]));
    dH[13] = BMW_ADD_N(BMW_ADD_N(ROTL64_NEON(dH[1], 14), BMW_XOR_N(BMW_XOR_N(xh, Q[29]), M[13])), BMW_XOR_N(BMW_XOR_N(vshrq_n_u64(xl, 4), Q[20]), Q[13]));
    dH[14] = BMW_ADD_N(BMW_ADD_N(ROTL64_NEON(dH[2], 15), BMW_XOR_N(BMW_XOR_N(xh, Q[30]), M[14])), BMW_XOR_N(BMW_XOR_N(vshrq_n_u64(xl, 7), Q[21]), Q[14]));
    dH[15] = BMW_ADD_N(BMW_ADD_N(ROTL64_NEON(dH[3], 16), BMW_XOR_N(BMW_XOR_N(xh, Q[31]), M[15])), BMW_XOR_N(BMW_XOR_N(vshrq_n_u64(xl, 2), Q[22]), Q[15]));
}

#undef BMW_ADD_N
#undef BMW_SUB_N
#undef BMW_XOR_N

static inline void bmw_load_block_x2_neon(uint64x2_t M[16], const uint8_t *b0, const uint8_t *b1)
{
    for (int i = 0; i < 16; ++i) {
        const size_t off = (size_t)i * 8;
        M[i] = make_u64x2(load_le64_arm(b0 + off), load_le64_arm(b1 + off));
    }
}

void xmrig_bmw512_x2_neon(
    const uint8_t *in0, const uint8_t *in1, size_t size,
    uint8_t *out0, uint8_t *out1)
{
    uint64x2_t H[16], Htmp[16], M[16];
    for (int i = 0; i < 16; ++i) {
        H[i] = vdupq_n_u64(BMW_IV512_ARM[i]);
    }

    size_t off = 0;
    while (size - off >= 128) {
        bmw_load_block_x2_neon(M, in0 + off, in1 + off);
        bmw512_compress_x2_neon(M, H, Htmp);
        memcpy(H, Htmp, sizeof(H));
        off += 128;
    }

    const size_t rem = size - off;
    uint8_t b0[128], b1[128];
    memset(b0, 0, 128);
    memset(b1, 0, 128);
    if (rem > 0) {
        memcpy(b0, in0 + off, rem);
        memcpy(b1, in1 + off, rem);
    }
    b0[rem] = 0x80;
    b1[rem] = 0x80;

    if (rem + 1 > 120) {
        bmw_load_block_x2_neon(M, b0, b1);
        bmw512_compress_x2_neon(M, H, Htmp);
        memcpy(H, Htmp, sizeof(H));
        memset(b0, 0, 128);
        memset(b1, 0, 128);
    }

    const uint64_t bitlen = (uint64_t)size * 8ULL;
    store_le64_arm(b0 + 120, bitlen);
    store_le64_arm(b1 + 120, bitlen);

    bmw_load_block_x2_neon(M, b0, b1);
    bmw512_compress_x2_neon(M, H, Htmp);

    uint64x2_t finalH[16];
    for (int i = 0; i < 16; ++i) {
        finalH[i] = vdupq_n_u64(BMW_FINAL512_ARM[i]);
    }
    bmw512_compress_x2_neon(Htmp, finalH, H);

    for (int i = 0; i < 8; ++i) {
        store_le64_arm(out0 + i * 8, vgetq_lane_u64(H[8 + i], 0));
        store_le64_arm(out1 + i * 8, vgetq_lane_u64(H[8 + i], 1));
    }
}

/* --- 2-Way NEON Skein-512 (Threefish-512) --- */

static const uint64_t SKEIN_IV512_ARM[8] = {
    0x4903ADFF749C51CEULL, 0x0D95DE399746DF03ULL,
    0x8FD1934127C79BCEULL, 0x9A255629FF352CB1ULL,
    0x5DB62599DF6CA7B0ULL, 0xEABE394CA9D5C3F4ULL,
    0x991112C71A75B523ULL, 0xAE18A40B660FCC33ULL
};

#define TF_MIX_N(a, b, r) do { \
    (a) = vaddq_u64((a), (b)); \
    (b) = veorq_u64(ROTL64_NEON((b), (r)), (a)); \
} while (0)

#define TF_MIX8_N(a0, a1, a2, a3, a4, a5, a6, a7, r0, r1, r2, r3) do { \
    TF_MIX_N(a0, a1, r0); \
    TF_MIX_N(a2, a3, r1); \
    TF_MIX_N(a4, a5, r2); \
    TF_MIX_N(a6, a7, r3); \
} while (0)

#define TF_ADDKEY_N(s, tt0, tt1) do { \
    p0 = vaddq_u64(p0, K[(s) + 0]); \
    p1 = vaddq_u64(p1, K[(s) + 1]); \
    p2 = vaddq_u64(p2, K[(s) + 2]); \
    p3 = vaddq_u64(p3, K[(s) + 3]); \
    p4 = vaddq_u64(p4, K[(s) + 4]); \
    p5 = vaddq_u64(p5, vaddq_u64(K[(s) + 5], (tt0))); \
    p6 = vaddq_u64(p6, vaddq_u64(K[(s) + 6], (tt1))); \
    p7 = vaddq_u64(p7, vaddq_u64(K[(s) + 7], vdupq_n_u64((uint64_t)(s)))); \
} while (0)

static void skein512_ubi_x2_neon(uint64x2_t H[8], const uint64x2_t M[8], uint64_t t0_val, uint64_t t1_val)
{
    uint64x2_t K[27];
    uint64x2_t parity = vdupq_n_u64(0x1BD11BDAA9FC1A22ULL);
    for (int i = 0; i < 8; ++i) {
        K[i] = H[i];
        parity = veorq_u64(parity, H[i]);
    }
    K[8] = parity;
    for (int i = 0; i < 18; ++i) {
        K[i + 9] = K[i];
    }

    uint64x2_t t0 = vdupq_n_u64(t0_val);
    uint64x2_t t1 = vdupq_n_u64(t1_val);
    uint64x2_t t2 = veorq_u64(t0, t1);

    uint64x2_t p0 = M[0], p1 = M[1], p2 = M[2], p3 = M[3];
    uint64x2_t p4 = M[4], p5 = M[5], p6 = M[6], p7 = M[7];

    for (int u = 0; u < 9; ++u) {
        const int s = u * 2;
        TF_ADDKEY_N(s, t0, t1);
        TF_MIX8_N(p0, p1, p2, p3, p4, p5, p6, p7, 46, 36, 19, 37);
        TF_MIX8_N(p2, p1, p4, p7, p6, p5, p0, p3, 33, 27, 14, 42);
        TF_MIX8_N(p4, p1, p6, p3, p0, p5, p2, p7, 17, 49, 36, 39);
        TF_MIX8_N(p6, p1, p0, p7, p2, p5, p4, p3, 44,  9, 54, 56);

        TF_ADDKEY_N(s + 1, t1, t2);
        TF_MIX8_N(p0, p1, p2, p3, p4, p5, p6, p7, 39, 30, 34, 24);
        TF_MIX8_N(p2, p1, p4, p7, p6, p5, p0, p3, 13, 50, 10, 17);
        TF_MIX8_N(p4, p1, p6, p3, p0, p5, p2, p7, 25, 29, 39, 43);
        TF_MIX8_N(p6, p1, p0, p7, p2, p5, p4, p3,  8, 35, 56, 22);

        uint64x2_t tmp = t2;
        t2 = t1;
        t1 = t0;
        t0 = tmp;
    }

    TF_ADDKEY_N(18, t0, t1);

    H[0] = veorq_u64(M[0], p0);
    H[1] = veorq_u64(M[1], p1);
    H[2] = veorq_u64(M[2], p2);
    H[3] = veorq_u64(M[3], p3);
    H[4] = veorq_u64(M[4], p4);
    H[5] = veorq_u64(M[5], p5);
    H[6] = veorq_u64(M[6], p6);
    H[7] = veorq_u64(M[7], p7);
}

#undef TF_MIX_N
#undef TF_MIX8_N
#undef TF_ADDKEY_N

static inline void skein_load_block_x2_neon(uint64x2_t M[8], const uint8_t *b0, const uint8_t *b1)
{
    for (int i = 0; i < 8; ++i) {
        const size_t off = (size_t)i * 8;
        M[i] = make_u64x2(load_le64_arm(b0 + off), load_le64_arm(b1 + off));
    }
}

void xmrig_skein512_x2_neon(
    const uint8_t *in0, const uint8_t *in1, size_t size,
    uint8_t *out0, uint8_t *out1)
{
    uint64x2_t H[8], M[8];
    for (int i = 0; i < 8; ++i) {
        H[i] = vdupq_n_u64(SKEIN_IV512_ARM[i]);
    }

    size_t off = 0;
    uint64_t bcount = 0;
    while (size - off > 64) {
        const uint64_t first = (bcount == 0) ? 128ULL : 0ULL;
        ++bcount;
        skein_load_block_x2_neon(M, in0 + off, in1 + off);
        skein512_ubi_x2_neon(H, M, bcount << 6, (bcount >> 58) + ((96ULL + first) << 55));
        off += 64;
    }

    const size_t rem = size - off;
    uint8_t b0[64], b1[64];
    memset(b0, 0, 64);
    memset(b1, 0, 64);
    if (rem > 0) {
        memcpy(b0, in0 + off, rem);
        memcpy(b1, in1 + off, rem);
    }
    const uint64_t et = 352ULL + ((bcount == 0) ? 128ULL : 0ULL);
    skein_load_block_x2_neon(M, b0, b1);
    skein512_ubi_x2_neon(H, M, (bcount << 6) + (uint64_t)rem, (bcount >> 58) + (et << 55));

    const uint64x2_t zero = vdupq_n_u64(0);
    for (int i = 0; i < 8; ++i) {
        M[i] = zero;
    }
    skein512_ubi_x2_neon(H, M, 8ULL, 510ULL << 55);

    for (int i = 0; i < 8; ++i) {
        store_le64_arm(out0 + i * 8, vgetq_lane_u64(H[i], 0));
        store_le64_arm(out1 + i * 8, vgetq_lane_u64(H[i], 1));
    }
}

/* --- 4-Way NEON Shabal-512 --- */

static const uint32_t SHABAL_A_INIT_512_ARM[12] = {
    0x20728DFDU, 0x46C0BD53U, 0xE782B699U, 0x55304632U,
    0x71B4EF90U, 0x0EA9E82CU, 0xDBB930F1U, 0xFAD06B8BU,
    0xBE0CAE40U, 0x8BD14410U, 0x76D2ADACU, 0x28ACAB7FU
};

static const uint32_t SHABAL_B_INIT_512_ARM[16] = {
    0xC1099CB7U, 0x07B385F3U, 0xE7442C26U, 0xCC8AD640U,
    0xEB6F56C7U, 0x1EA81AA9U, 0x73B9D314U, 0x1DE85D08U,
    0x48910A5AU, 0x893B22DBU, 0xC5A0DF44U, 0xBBC4324EU,
    0x72D2F240U, 0x75941D99U, 0x6D8BDE82U, 0xA1A7502BU
};

static const uint32_t SHABAL_C_INIT_512_ARM[16] = {
    0xD9BF68D1U, 0x58BAD750U, 0x56028CB2U, 0x8134F359U,
    0xB5D469D8U, 0x941A8CC2U, 0x418B2A6EU, 0x04052780U,
    0x7F07D787U, 0x5194358FU, 0x3C60D665U, 0xBE97D79AU,
    0x950C3434U, 0xAED9A06DU, 0x2537DC8DU, 0x7CDB5969U
};

static inline uint32x4_t shabal_mul3_neon(uint32x4_t x)
{
    return vaddq_u32(x, vshlq_n_u32(x, 1));
}

static inline uint32x4_t shabal_mul5_neon(uint32x4_t x)
{
    return vaddq_u32(x, vshlq_n_u32(x, 2));
}

static void shabal_apply_p_x4_neon(uint32x4_t A[12], uint32x4_t B[16], const uint32x4_t C[16], const uint32x4_t M[16])
{
    for (int i = 0; i < 16; ++i) {
        B[i] = ROTL32_NEON(B[i], 17);
    }

    for (int step = 0; step < 3; ++step) {
        for (int i = 0; i < 16; ++i) {
            const int ai  = (step * 4 + i) % 12;
            const int ai1 = (ai + 11) % 12;
            const int ci  = (8 - i + 16) & 15;
            uint32x4_t u = shabal_mul5_neon(ROTL32_NEON(A[ai1], 15));
            uint32x4_t v = shabal_mul3_neon(veorq_u32(veorq_u32(A[ai], u), C[ci]));
            uint32x4_t b2_not_b3 = vbicq_u32(B[(i + 9) & 15], B[(i + 6) & 15]);
            A[ai] = veorq_u32(veorq_u32(veorq_u32(v, B[(i + 13) & 15]), b2_not_b3), M[i]);
            B[i]  = vmvnq_u32(veorq_u32(ROTL32_NEON(B[i], 1), A[ai]));
        }
    }

    for (int k = 0; k < 36; ++k) {
        const int ai = (11 - (k % 12));
        const int ci = (6 - k + 48) & 15;
        A[ai] = vaddq_u32(A[ai], C[ci]);
    }
}

static inline void shabal_load_block_x4_neon(
    uint32x4_t M[16],
    const uint8_t *b0, const uint8_t *b1, const uint8_t *b2, const uint8_t *b3)
{
    for (int i = 0; i < 16; ++i) {
        const size_t off = (size_t)i * 4;
        uint32_t tmp[4] = {
            load_le32_arm(b0 + off),
            load_le32_arm(b1 + off),
            load_le32_arm(b2 + off),
            load_le32_arm(b3 + off)
        };
        M[i] = vld1q_u32(tmp);
    }
}

void xmrig_shabal512_x4_neon(
    const uint8_t *in0, const uint8_t *in1, const uint8_t *in2, const uint8_t *in3,
    size_t size,
    uint8_t *out0, uint8_t *out1, uint8_t *out2, uint8_t *out3)
{
    uint32x4_t A[12], B[16], C[16], M[16];
    for (int i = 0; i < 12; ++i) {
        A[i] = vdupq_n_u32(SHABAL_A_INIT_512_ARM[i]);
    }
    for (int i = 0; i < 16; ++i) {
        B[i] = vdupq_n_u32(SHABAL_B_INIT_512_ARM[i]);
        C[i] = vdupq_n_u32(SHABAL_C_INIT_512_ARM[i]);
    }

    uint32_t wlow = 1, whigh = 0;
    size_t off = 0;
    while (size - off >= 64) {
        shabal_load_block_x4_neon(M, in0 + off, in1 + off, in2 + off, in3 + off);
        for (int i = 0; i < 16; ++i) {
            B[i] = vaddq_u32(B[i], M[i]);
        }
        A[0] = veorq_u32(A[0], vdupq_n_u32(wlow));
        A[1] = veorq_u32(A[1], vdupq_n_u32(whigh));
        shabal_apply_p_x4_neon(A, B, C, M);
        for (int i = 0; i < 16; ++i) {
            C[i] = vsubq_u32(C[i], M[i]);
            uint32x4_t tmp = B[i]; B[i] = C[i]; C[i] = tmp;
        }
        if (++wlow == 0) {
            ++whigh;
        }
        off += 64;
    }

    const size_t rem = size - off;
    uint8_t b0[64], b1[64], b2[64], b3[64];
    memset(b0, 0, 64); memset(b1, 0, 64); memset(b2, 0, 64); memset(b3, 0, 64);
    if (rem > 0) {
        memcpy(b0, in0 + off, rem);
        memcpy(b1, in1 + off, rem);
        memcpy(b2, in2 + off, rem);
        memcpy(b3, in3 + off, rem);
    }
    b0[rem] = 0x80; b1[rem] = 0x80; b2[rem] = 0x80; b3[rem] = 0x80;

    shabal_load_block_x4_neon(M, b0, b1, b2, b3);
    for (int i = 0; i < 16; ++i) {
        B[i] = vaddq_u32(B[i], M[i]);
    }
    const uint32x4_t wlv = vdupq_n_u32(wlow);
    const uint32x4_t whv = vdupq_n_u32(whigh);
    A[0] = veorq_u32(A[0], wlv);
    A[1] = veorq_u32(A[1], whv);
    shabal_apply_p_x4_neon(A, B, C, M);

    for (int r = 0; r < 3; ++r) {
        for (int i = 0; i < 16; ++i) {
            uint32x4_t tmp = B[i]; B[i] = C[i]; C[i] = tmp;
        }
        A[0] = veorq_u32(A[0], wlv);
        A[1] = veorq_u32(A[1], whv);
        shabal_apply_p_x4_neon(A, B, C, M);
    }

    for (int i = 0; i < 16; ++i) {
        uint32_t lanes[4];
        vst1q_u32(lanes, B[i]);
        memcpy(out0 + i * 4, &lanes[0], 4);
        memcpy(out1 + i * 4, &lanes[1], 4);
        memcpy(out2 + i * 4, &lanes[2], 4);
        memcpy(out3 + i * 4, &lanes[3], 4);
    }
}

#undef ROTL64_NEON
#undef ROTR64_NEON

#else

typedef int xmrig_sph_simd_arm_unused;

#endif /* XMRIG_GHOSTRIDER_SIMD_ARM64 */
