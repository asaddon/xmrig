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

#endif /* XMRIG_GHOSTRIDER_AES_ARM64 */

#else

typedef int xmrig_sph_simd_arm_unused;

#endif /* XMRIG_GHOSTRIDER_SIMD_ARM64 */
