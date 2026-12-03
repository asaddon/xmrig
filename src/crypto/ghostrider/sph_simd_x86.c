/*
 * Hardware-accelerated AES-NI / SSE2 single-block & short-message implementations
 * of ECHO-512, SHAvite-3-512, and CubeHash-512 for GhostRider and Flex.
 * Falls back cleanly to sph_* for inputs >= 110 bytes (ECHO/SHAvite).
 */

#include "sph_simd_x86.h"

#ifdef XMRIG_GHOSTRIDER_SIMD_X86

#include <string.h>
#include <wmmintrin.h>
#include <emmintrin.h>

#include "sph_echo.h"
#include "sph_shavite.h"
#include "sph_cubehash.h"

/* =========================================================================
 * ECHO-512 (AES-NI + SSE2 BigMixColumns)
 * ========================================================================= */

static inline __m128i gf2_xtime(__m128i v, __m128i zero, __m128i poly)
{
    __m128i mask = _mm_cmpgt_epi8(zero, v);
    return _mm_xor_si128(_mm_add_epi8(v, v), _mm_and_si128(mask, poly));
}

#define ECHO_MIX_COL(a, b, c, d) do { \
    __m128i ab = _mm_xor_si128((a), (b)); \
    __m128i bc = _mm_xor_si128((b), (c)); \
    __m128i cd = _mm_xor_si128((c), (d)); \
    __m128i abx = gf2_xtime(ab, zero, poly); \
    __m128i bcx = gf2_xtime(bc, zero, poly); \
    __m128i cdx = gf2_xtime(cd, zero, poly); \
    __m128i na = _mm_xor_si128(abx, _mm_xor_si128(bc, (d))); \
    __m128i nb = _mm_xor_si128(bcx, _mm_xor_si128((a), cd)); \
    __m128i nc = _mm_xor_si128(cdx, _mm_xor_si128(ab, (d))); \
    __m128i nd = _mm_xor_si128(_mm_xor_si128(abx, bcx), _mm_xor_si128(cdx, _mm_xor_si128(ab, (c)))); \
    (a) = na; (b) = nb; (c) = nc; (d) = nd; \
} while (0)

#define ECHO_SUB(x) do { \
    (x) = _mm_aesenc_si128((x), k); \
    (x) = _mm_aesenc_si128((x), zero); \
    k = _mm_add_epi32(k, k_inc); \
} while (0)

void xmrig_echo512_aesni(const uint8_t *data, size_t size, uint8_t *output)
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

    const __m128i zero  = _mm_setzero_si128();
    const __m128i poly  = _mm_set1_epi8(0x1B);
    const __m128i iv    = _mm_set_epi32(0, 0, 0, 512);
    const __m128i k_inc = _mm_set_epi32(0, 0, 0, 1);

    __m128i m0 = _mm_loadu_si128((const __m128i *)(buf +   0));
    __m128i m1 = _mm_loadu_si128((const __m128i *)(buf +  16));
    __m128i m2 = _mm_loadu_si128((const __m128i *)(buf +  32));
    __m128i m3 = _mm_loadu_si128((const __m128i *)(buf +  48));
    __m128i m4 = _mm_loadu_si128((const __m128i *)(buf +  64));
    __m128i m5 = _mm_loadu_si128((const __m128i *)(buf +  80));
    __m128i m6 = _mm_loadu_si128((const __m128i *)(buf +  96));
    __m128i m7 = _mm_loadu_si128((const __m128i *)(buf + 112));

    __m128i w0 = iv, w1 = iv, w2 = iv, w3 = iv;
    __m128i w4 = iv, w5 = iv, w6 = iv, w7 = iv;
    __m128i w8 = m0, w9 = m1, w10 = m2, w11 = m3;
    __m128i w12 = m4, w13 = m5, w14 = m6, w15 = m7;

    __m128i k = _mm_set_epi32(0, 0, 0, (int)bitlen);

    for (int r = 0; r < 10; ++r) {
        ECHO_SUB(w0);  ECHO_SUB(w1);  ECHO_SUB(w2);  ECHO_SUB(w3);
        ECHO_SUB(w4);  ECHO_SUB(w5);  ECHO_SUB(w6);  ECHO_SUB(w7);
        ECHO_SUB(w8);  ECHO_SUB(w9);  ECHO_SUB(w10); ECHO_SUB(w11);
        ECHO_SUB(w12); ECHO_SUB(w13); ECHO_SUB(w14); ECHO_SUB(w15);

        /* BigShiftRows */
        __m128i t;
        t = w1;  w1 = w5;  w5 = w9;  w9 = w13; w13 = t;
        t = w2;  w2 = w10; w10 = t;
        t = w6;  w6 = w14; w14 = t;
        t = w15; w15 = w11; w11 = w7; w7 = w3; w3 = t;

        /* BigMixColumns */
        ECHO_MIX_COL(w0,  w1,  w2,  w3);
        ECHO_MIX_COL(w4,  w5,  w6,  w7);
        ECHO_MIX_COL(w8,  w9,  w10, w11);
        ECHO_MIX_COL(w12, w13, w14, w15);
    }

    /* Finalize: only first 64 bytes (4 x 128-bit) needed for ECHO-512 */
    _mm_storeu_si128((__m128i *)(output +  0), _mm_xor_si128(_mm_xor_si128(iv, m0), _mm_xor_si128(w0, w8)));
    _mm_storeu_si128((__m128i *)(output + 16), _mm_xor_si128(_mm_xor_si128(iv, m1), _mm_xor_si128(w1, w9)));
    _mm_storeu_si128((__m128i *)(output + 32), _mm_xor_si128(_mm_xor_si128(iv, m2), _mm_xor_si128(w2, w10)));
    _mm_storeu_si128((__m128i *)(output + 48), _mm_xor_si128(_mm_xor_si128(iv, m3), _mm_xor_si128(w3, w11)));
}

/* =========================================================================
 * SHAvite-3-512 (AES-NI)
 * ========================================================================= */

static const uint32_t SHAVITE_IV512[16] = {
    0x72FCCDD8U, 0x79CA4727U, 0x128A077BU, 0x40D55AECU,
    0xD1901A06U, 0x430AE307U, 0xB29F5CD1U, 0xDF07FBFCU,
    0x8E45D73DU, 0x681AB538U, 0xBDE86578U, 0xDD577E47U,
    0xE275EADEU, 0x502D9FCDU, 0xB9357178U, 0x022A4B9AU
};

void xmrig_shavite512_aesni(const uint8_t *data, size_t size, uint8_t *output)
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

    const __m128i zero = _mm_setzero_si128();
    __m128i rk[112];
    uint32_t *rk32 = (uint32_t *)rk;

    for (int i = 0; i < 8; ++i) {
        rk[i] = _mm_loadu_si128((const __m128i *)(buf + i * 16));
    }

    const __m128i cnt_u32  = _mm_set_epi32((int)(~0U), 0, 0, (int)count0);
    const __m128i cnt_u164 = _mm_set_epi32((int)(~count0), 0, 0, 0);
    const __m128i cnt_u316 = _mm_set_epi32((int)(~0U), (int)count0, 0, 0);
    const __m128i cnt_u440 = _mm_set_epi32((int)(~0U), 0, (int)count0, 0);

    int v = 8;
    for (;;) {
        for (int s = 0; s < 4; ++s) {
            __m128i t = _mm_aesenc_si128(_mm_shuffle_epi32(rk[v - 8], 0x39), zero);
            t = _mm_xor_si128(t, rk[v - 1]);
            if (v == 8) {
                t = _mm_xor_si128(t, cnt_u32);
            } else if (v == 110) {
                t = _mm_xor_si128(t, cnt_u440);
            }
            rk[v++] = t;

            t = _mm_aesenc_si128(_mm_shuffle_epi32(rk[v - 8], 0x39), zero);
            t = _mm_xor_si128(t, rk[v - 1]);
            if (v == 41) {
                t = _mm_xor_si128(t, cnt_u164);
            } else if (v == 79) {
                t = _mm_xor_si128(t, cnt_u316);
            }
            rk[v++] = t;
        }
        if (v == 112) {
            break;
        }
        for (int s = 0; s < 8; ++s) {
            __m128i unaligned = _mm_loadu_si128((const __m128i *)(rk32 + (v * 4) - 7));
            rk[v] = _mm_xor_si128(rk[v - 8], unaligned);
            ++v;
        }
    }

    const __m128i iv0 = _mm_loadu_si128((const __m128i *)(SHAVITE_IV512 +  0));
    const __m128i iv1 = _mm_loadu_si128((const __m128i *)(SHAVITE_IV512 +  4));
    const __m128i iv2 = _mm_loadu_si128((const __m128i *)(SHAVITE_IV512 +  8));
    const __m128i iv3 = _mm_loadu_si128((const __m128i *)(SHAVITE_IV512 + 12));

    __m128i p0 = iv0, p1 = iv1, p2 = iv2, p3 = iv3;

    v = 0;
    for (int r = 0; r < 14; ++r) {
        __m128i x0 = _mm_xor_si128(p1, rk[v + 0]);
        __m128i x1 = _mm_xor_si128(p3, rk[v + 4]);
        x0 = _mm_aesenc_si128(x0, rk[v + 1]);
        x1 = _mm_aesenc_si128(x1, rk[v + 5]);
        x0 = _mm_aesenc_si128(x0, rk[v + 2]);
        x1 = _mm_aesenc_si128(x1, rk[v + 6]);
        x0 = _mm_aesenc_si128(x0, rk[v + 3]);
        x1 = _mm_aesenc_si128(x1, rk[v + 7]);
        x0 = _mm_aesenc_si128(x0, zero);
        x1 = _mm_aesenc_si128(x1, zero);
        v += 8;

        p0 = _mm_xor_si128(p0, x0);
        p2 = _mm_xor_si128(p2, x1);

        __m128i t = p3;
        p3 = p2;
        p2 = p1;
        p1 = p0;
        p0 = t;
    }

    _mm_storeu_si128((__m128i *)(output +  0), _mm_xor_si128(iv0, p0));
    _mm_storeu_si128((__m128i *)(output + 16), _mm_xor_si128(iv1, p1));
    _mm_storeu_si128((__m128i *)(output + 32), _mm_xor_si128(iv2, p2));
    _mm_storeu_si128((__m128i *)(output + 48), _mm_xor_si128(iv3, p3));
}

/* =========================================================================
 * CubeHash-512 (SSE2)
 * ========================================================================= */

static const uint32_t CUBEHASH_IV512[32] = {
    0x2AEA2A61U, 0x50F494D4U, 0x2D538B8BU, 0x4167D83EU,
    0x3FEE2313U, 0xC701CF8CU, 0xCC39968EU, 0x50AC5695U,
    0x4D42C787U, 0xA647A8B3U, 0x97CF0BEFU, 0x825B4537U,
    0xEEF864D2U, 0xF22090C4U, 0xD0E5CD33U, 0xA23911AEU,
    0xFCD398D9U, 0x148FE485U, 0x1B017BEFU, 0xB6444532U,
    0x6A536159U, 0x2FF5781CU, 0x91FA7934U, 0x0DBADEA9U,
    0xD65C8A2BU, 0xA5A70E75U, 0xB1C62456U, 0xBC796576U,
    0x1921C8F7U, 0xE7989AF1U, 0x7795D246U, 0xD43E3B44U
};

static inline __m128i rotl32_sse2(__m128i v, int s)
{
    return _mm_or_si128(_mm_slli_epi32(v, s), _mm_srli_epi32(v, 32 - s));
}

#define CUBE_ROUND do { \
    y0 = _mm_add_epi32(y0, x0); \
    y1 = _mm_add_epi32(y1, x1); \
    y2 = _mm_add_epi32(y2, x2); \
    y3 = _mm_add_epi32(y3, x3); \
    x0 = rotl32_sse2(x0, 7); \
    x1 = rotl32_sse2(x1, 7); \
    x2 = rotl32_sse2(x2, 7); \
    x3 = rotl32_sse2(x3, 7); \
    __m128i t0 = x0; x0 = _mm_xor_si128(x2, y0); x2 = _mm_xor_si128(t0, y2); \
    __m128i t1 = x1; x1 = _mm_xor_si128(x3, y1); x3 = _mm_xor_si128(t1, y3); \
    y0 = _mm_shuffle_epi32(y0, 0x4E); \
    y1 = _mm_shuffle_epi32(y1, 0x4E); \
    y2 = _mm_shuffle_epi32(y2, 0x4E); \
    y3 = _mm_shuffle_epi32(y3, 0x4E); \
    y0 = _mm_add_epi32(y0, x0); \
    y1 = _mm_add_epi32(y1, x1); \
    y2 = _mm_add_epi32(y2, x2); \
    y3 = _mm_add_epi32(y3, x3); \
    x0 = rotl32_sse2(x0, 11); \
    x1 = rotl32_sse2(x1, 11); \
    x2 = rotl32_sse2(x2, 11); \
    x3 = rotl32_sse2(x3, 11); \
    t0 = x0; x0 = _mm_xor_si128(x1, y0); x1 = _mm_xor_si128(t0, y1); \
    t1 = x2; x2 = _mm_xor_si128(x3, y2); x3 = _mm_xor_si128(t1, y3); \
    y0 = _mm_shuffle_epi32(y0, 0xB1); \
    y1 = _mm_shuffle_epi32(y1, 0xB1); \
    y2 = _mm_shuffle_epi32(y2, 0xB1); \
    y3 = _mm_shuffle_epi32(y3, 0xB1); \
} while (0)

#define CUBE_16_ROUNDS do { \
    for (int _r = 0; _r < 16; ++_r) { \
        CUBE_ROUND; \
    } \
} while (0)

void xmrig_cubehash512_sse2(const uint8_t *data, size_t size, uint8_t *output)
{
    __m128i x0 = _mm_loadu_si128((const __m128i *)(CUBEHASH_IV512 +  0));
    __m128i x1 = _mm_loadu_si128((const __m128i *)(CUBEHASH_IV512 +  4));
    __m128i x2 = _mm_loadu_si128((const __m128i *)(CUBEHASH_IV512 +  8));
    __m128i x3 = _mm_loadu_si128((const __m128i *)(CUBEHASH_IV512 + 12));
    __m128i y0 = _mm_loadu_si128((const __m128i *)(CUBEHASH_IV512 + 16));
    __m128i y1 = _mm_loadu_si128((const __m128i *)(CUBEHASH_IV512 + 20));
    __m128i y2 = _mm_loadu_si128((const __m128i *)(CUBEHASH_IV512 + 24));
    __m128i y3 = _mm_loadu_si128((const __m128i *)(CUBEHASH_IV512 + 28));

    while (size >= 32) {
        x0 = _mm_xor_si128(x0, _mm_loadu_si128((const __m128i *)(data)));
        x1 = _mm_xor_si128(x1, _mm_loadu_si128((const __m128i *)(data + 16)));
        data += 32;
        size -= 32;
        CUBE_16_ROUNDS;
    }

    uint8_t last[32];
    memset(last, 0, sizeof(last));
    if (size > 0) {
        memcpy(last, data, size);
    }
    last[size] = 0x80;
    x0 = _mm_xor_si128(x0, _mm_loadu_si128((const __m128i *)(last)));
    x1 = _mm_xor_si128(x1, _mm_loadu_si128((const __m128i *)(last + 16)));
    CUBE_16_ROUNDS;

    y3 = _mm_xor_si128(y3, _mm_set_epi32(1, 0, 0, 0));
    for (int i = 0; i < 160; ++i) {
        CUBE_ROUND;
    }

    _mm_storeu_si128((__m128i *)(output +  0), x0);
    _mm_storeu_si128((__m128i *)(output + 16), x1);
    _mm_storeu_si128((__m128i *)(output + 32), x2);
    _mm_storeu_si128((__m128i *)(output + 48), x3);
}

/* =========================================================================
 * Luffa-512 (SSE2: 4-way SIMD for chains V0..V3 + scalar V4)
 * ========================================================================= */

static const uint32_t LUFFA_IV[5][8] = {
    { 0x6d251e69U, 0x44b051e0U, 0x4eaa6fb4U, 0xdbf78465U, 0x6e292011U, 0x90152df4U, 0xee058139U, 0xdef610bbU },
    { 0xc3b44b95U, 0xd9d2f256U, 0x70eee9a0U, 0xde099fa3U, 0x5d9b0557U, 0x8fc944b3U, 0xcf1ccf0eU, 0x746cd581U },
    { 0xf7efc89dU, 0x5dba5781U, 0x04016ce5U, 0xad659c05U, 0x0306194fU, 0x666d1836U, 0x24aa230aU, 0x8b264ae7U },
    { 0x858075d5U, 0x36d79cceU, 0xe571f7d7U, 0x204b1f67U, 0x35870c6aU, 0x57e9e923U, 0x14bcb808U, 0x7cde72ceU },
    { 0x6c68e9beU, 0x5ec41e22U, 0xc825b7c7U, 0xaffb4363U, 0xf5df3999U, 0x0fc688f1U, 0xb07224ccU, 0x03e86ceaU }
};

static const uint32_t LUFFA_RC0_0123[8][4] = {
    { 0x303994a6U, 0xb6de10edU, 0xfc20d9d2U, 0xb213afa5U },
    { 0xc0e65299U, 0x70f47aaeU, 0x34552e25U, 0xc84ebe95U },
    { 0x6cc33a12U, 0x0707a3d4U, 0x7ad8818fU, 0x4e608a22U },
    { 0xdc56983eU, 0x1c1e8f51U, 0x8438764aU, 0x56d858feU },
    { 0x1e00108fU, 0x707a3d45U, 0xbb6de032U, 0x343b138fU },
    { 0x7800423dU, 0xaeb28562U, 0xedb780c8U, 0xd0ec4e3dU },
    { 0x8f5b7882U, 0xbaca1589U, 0xd9847356U, 0x2ceb4882U },
    { 0x96e1db12U, 0x40a46f3eU, 0xa2c78434U, 0xb3ad2208U }
};

static const uint32_t LUFFA_RC4_0123[8][4] = {
    { 0xe0337818U, 0x01685f3dU, 0xe25e72c1U, 0xe028c9bfU },
    { 0x441ba90dU, 0x05a17cf4U, 0xe623bb72U, 0x44756f91U },
    { 0x7f34d442U, 0xbd09cacaU, 0x5c58a4a4U, 0x7e8fce32U },
    { 0x9389217fU, 0xf4272b28U, 0x1e38e2e7U, 0x956548beU },
    { 0xe5a8bce6U, 0x144ae5ccU, 0x78e38b9dU, 0xfe191be2U },
    { 0x5274baf4U, 0xfaa7ae2bU, 0x27586719U, 0x3cb226e5U },
    { 0x26889ba7U, 0x2e48f1c1U, 0x36eda57fU, 0x5944a28eU },
    { 0x9a226e9dU, 0xb923c704U, 0x703aace7U, 0xa1c4c355U }
};

static const uint32_t LUFFA_RC40[8] = {
    0xf0d2e9e3U, 0xac11d7faU, 0x1bcb66f2U, 0x6f2d9bc9U,
    0x78602649U, 0x8edae952U, 0x3b6ba548U, 0xedae9520U
};

static const uint32_t LUFFA_RC44[8] = {
    0x5090d577U, 0x2d1925abU, 0xb46496acU, 0xd1925ab0U,
    0x29131ab6U, 0x0fc053c3U, 0x3f014f0cU, 0xfc053c31U
};

static inline uint32_t load_be32(const uint8_t *p)
{
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static inline void store_be32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v >> 24);
    p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);
    p[3] = (uint8_t)v;
}

static inline uint32_t rotl32_scalar(uint32_t v, int s)
{
    return (v << s) | (v >> (32 - s));
}

#define LUFFA_M2_SSE2(dlo, dhi, slo, shi) do { \
    __m128i _s3 = _mm_srli_si128((slo), 12); \
    __m128i _s7 = _mm_srli_si128((shi), 12); \
    __m128i _nlo = _mm_xor_si128(_mm_slli_si128((slo), 4), _mm_shuffle_epi32(_s7, 0x10)); \
    __m128i _nhi = _mm_xor_si128(_mm_slli_si128((shi), 4), _mm_xor_si128(_s3, _s7)); \
    (dlo) = _nlo; \
    (dhi) = _nhi; \
} while (0)

#define LUFFA_TRANSPOSE4_EPI32(r0, r1, r2, r3) do { \
    __m128i _t0 = _mm_unpacklo_epi32((r0), (r1)); \
    __m128i _t1 = _mm_unpacklo_epi32((r2), (r3)); \
    __m128i _t2 = _mm_unpackhi_epi32((r0), (r1)); \
    __m128i _t3 = _mm_unpackhi_epi32((r2), (r3)); \
    (r0) = _mm_unpacklo_epi64(_t0, _t1); \
    (r1) = _mm_unpackhi_epi64(_t0, _t1); \
    (r2) = _mm_unpacklo_epi64(_t2, _t3); \
    (r3) = _mm_unpackhi_epi64(_t2, _t3); \
} while (0)

#define LUFFA_SUB_CRUMB_SSE2(a0, a1, a2, a3) do { \
    __m128i _tmp = (a0); \
    (a0) = _mm_or_si128((a0), (a1)); \
    (a2) = _mm_xor_si128((a2), (a3)); \
    (a1) = _mm_xor_si128((a1), ones); \
    (a0) = _mm_xor_si128((a0), (a3)); \
    (a3) = _mm_and_si128((a3), _tmp); \
    (a1) = _mm_xor_si128((a1), (a3)); \
    (a3) = _mm_xor_si128((a3), (a2)); \
    (a2) = _mm_and_si128((a2), (a0)); \
    (a0) = _mm_xor_si128((a0), ones); \
    (a2) = _mm_xor_si128((a2), (a1)); \
    (a1) = _mm_or_si128((a1), (a3)); \
    _tmp = _mm_xor_si128(_tmp, (a1)); \
    (a3) = _mm_xor_si128((a3), (a2)); \
    (a2) = _mm_and_si128((a2), (a1)); \
    (a1) = _mm_xor_si128((a1), (a0)); \
    (a0) = _tmp; \
} while (0)

#define LUFFA_MIX_WORD_SSE2(u, v) do { \
    (v) = _mm_xor_si128((v), (u)); \
    (u) = _mm_xor_si128(rotl32_sse2((u), 2), (v)); \
    (v) = _mm_xor_si128(rotl32_sse2((v), 14), (u)); \
    (u) = _mm_xor_si128(rotl32_sse2((u), 10), (v)); \
    (v) = rotl32_sse2((v), 1); \
} while (0)

#define LUFFA_SUB_CRUMB_SCALAR(a0, a1, a2, a3) do { \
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

#define LUFFA_MIX_WORD_SCALAR(u, v) do { \
    (v) ^= (u); \
    (u) = rotl32_scalar((u), 2) ^ (v); \
    (v) = rotl32_scalar((v), 14) ^ (u); \
    (u) = rotl32_scalar((u), 10) ^ (v); \
    (v) = rotl32_scalar((v), 1); \
} while (0)

static inline void luffa5_step(__m128i *vlo, __m128i *vhi, __m128i mlo, __m128i mhi, int has_msg)
{
    /* MI5 */
    __m128i alo = _mm_xor_si128(_mm_xor_si128(_mm_xor_si128(vlo[0], vlo[1]), _mm_xor_si128(vlo[2], vlo[3])), vlo[4]);
    __m128i ahi = _mm_xor_si128(_mm_xor_si128(_mm_xor_si128(vhi[0], vhi[1]), _mm_xor_si128(vhi[2], vhi[3])), vhi[4]);
    LUFFA_M2_SSE2(alo, ahi, alo, ahi);

    for (int i = 0; i < 5; ++i) {
        vlo[i] = _mm_xor_si128(vlo[i], alo);
        vhi[i] = _mm_xor_si128(vhi[i], ahi);
    }

    __m128i blo, bhi;
    LUFFA_M2_SSE2(blo, bhi, vlo[0], vhi[0]);
    blo = _mm_xor_si128(blo, vlo[1]);
    bhi = _mm_xor_si128(bhi, vhi[1]);

    LUFFA_M2_SSE2(vlo[1], vhi[1], vlo[1], vhi[1]);
    vlo[1] = _mm_xor_si128(vlo[1], vlo[2]);
    vhi[1] = _mm_xor_si128(vhi[1], vhi[2]);

    LUFFA_M2_SSE2(vlo[2], vhi[2], vlo[2], vhi[2]);
    vlo[2] = _mm_xor_si128(vlo[2], vlo[3]);
    vhi[2] = _mm_xor_si128(vhi[2], vhi[3]);

    LUFFA_M2_SSE2(vlo[3], vhi[3], vlo[3], vhi[3]);
    vlo[3] = _mm_xor_si128(vlo[3], vlo[4]);
    vhi[3] = _mm_xor_si128(vhi[3], vhi[4]);

    LUFFA_M2_SSE2(vlo[4], vhi[4], vlo[4], vhi[4]);
    vlo[4] = _mm_xor_si128(vlo[4], vlo[0]);
    vhi[4] = _mm_xor_si128(vhi[4], vhi[0]);

    LUFFA_M2_SSE2(vlo[0], vhi[0], blo, bhi);
    vlo[0] = _mm_xor_si128(vlo[0], vlo[4]);
    vhi[0] = _mm_xor_si128(vhi[0], vhi[4]);

    LUFFA_M2_SSE2(vlo[4], vhi[4], vlo[4], vhi[4]);
    vlo[4] = _mm_xor_si128(vlo[4], vlo[3]);
    vhi[4] = _mm_xor_si128(vhi[4], vhi[3]);

    LUFFA_M2_SSE2(vlo[3], vhi[3], vlo[3], vhi[3]);
    vlo[3] = _mm_xor_si128(vlo[3], vlo[2]);
    vhi[3] = _mm_xor_si128(vhi[3], vhi[2]);

    LUFFA_M2_SSE2(vlo[2], vhi[2], vlo[2], vhi[2]);
    vlo[2] = _mm_xor_si128(vlo[2], vlo[1]);
    vhi[2] = _mm_xor_si128(vhi[2], vhi[1]);

    LUFFA_M2_SSE2(vlo[1], vhi[1], vlo[1], vhi[1]);
    vlo[1] = _mm_xor_si128(vlo[1], blo);
    vhi[1] = _mm_xor_si128(vhi[1], bhi);

    if (has_msg) {
        vlo[0] = _mm_xor_si128(vlo[0], mlo); vhi[0] = _mm_xor_si128(vhi[0], mhi);
        LUFFA_M2_SSE2(mlo, mhi, mlo, mhi);
        vlo[1] = _mm_xor_si128(vlo[1], mlo); vhi[1] = _mm_xor_si128(vhi[1], mhi);
        LUFFA_M2_SSE2(mlo, mhi, mlo, mhi);
        vlo[2] = _mm_xor_si128(vlo[2], mlo); vhi[2] = _mm_xor_si128(vhi[2], mhi);
        LUFFA_M2_SSE2(mlo, mhi, mlo, mhi);
        vlo[3] = _mm_xor_si128(vlo[3], mlo); vhi[3] = _mm_xor_si128(vhi[3], mhi);
        LUFFA_M2_SSE2(mlo, mhi, mlo, mhi);
        vlo[4] = _mm_xor_si128(vlo[4], mlo); vhi[4] = _mm_xor_si128(vhi[4], mhi);
    }

    /* TWEAK5 */
    vhi[1] = rotl32_sse2(vhi[1], 1);
    vhi[2] = rotl32_sse2(vhi[2], 2);
    vhi[3] = rotl32_sse2(vhi[3], 3);
    vhi[4] = rotl32_sse2(vhi[4], 4);

    /* P5: 4-way SIMD for V0..V3 */
    __m128i w0 = vlo[0], w1 = vlo[1], w2 = vlo[2], w3 = vlo[3];
    __m128i w4 = vhi[0], w5 = vhi[1], w6 = vhi[2], w7 = vhi[3];
    LUFFA_TRANSPOSE4_EPI32(w0, w1, w2, w3);
    LUFFA_TRANSPOSE4_EPI32(w4, w5, w6, w7);

    const __m128i ones = _mm_set1_epi32(-1);
    for (int r = 0; r < 8; ++r) {
        LUFFA_SUB_CRUMB_SSE2(w0, w1, w2, w3);
        LUFFA_SUB_CRUMB_SSE2(w5, w6, w7, w4);
        LUFFA_MIX_WORD_SSE2(w0, w4);
        LUFFA_MIX_WORD_SSE2(w1, w5);
        LUFFA_MIX_WORD_SSE2(w2, w6);
        LUFFA_MIX_WORD_SSE2(w3, w7);
        w0 = _mm_xor_si128(w0, _mm_loadu_si128((const __m128i *)LUFFA_RC0_0123[r]));
        w4 = _mm_xor_si128(w4, _mm_loadu_si128((const __m128i *)LUFFA_RC4_0123[r]));
    }

    LUFFA_TRANSPOSE4_EPI32(w0, w1, w2, w3);
    LUFFA_TRANSPOSE4_EPI32(w4, w5, w6, w7);
    vlo[0] = w0; vlo[1] = w1; vlo[2] = w2; vlo[3] = w3;
    vhi[0] = w4; vhi[1] = w5; vhi[2] = w6; vhi[3] = w7;

    /* P5: scalar V4 */
    uint32_t v4[8];
    _mm_storeu_si128((__m128i *)(v4 + 0), vlo[4]);
    _mm_storeu_si128((__m128i *)(v4 + 4), vhi[4]);
    uint32_t s0 = v4[0], s1 = v4[1], s2 = v4[2], s3 = v4[3];
    uint32_t s4 = v4[4], s5 = v4[5], s6 = v4[6], s7 = v4[7];
    for (int r = 0; r < 8; ++r) {
        LUFFA_SUB_CRUMB_SCALAR(s0, s1, s2, s3);
        LUFFA_SUB_CRUMB_SCALAR(s5, s6, s7, s4);
        LUFFA_MIX_WORD_SCALAR(s0, s4);
        LUFFA_MIX_WORD_SCALAR(s1, s5);
        LUFFA_MIX_WORD_SCALAR(s2, s6);
        LUFFA_MIX_WORD_SCALAR(s3, s7);
        s0 ^= LUFFA_RC40[r];
        s4 ^= LUFFA_RC44[r];
    }
    v4[0] = s0; v4[1] = s1; v4[2] = s2; v4[3] = s3;
    v4[4] = s4; v4[5] = s5; v4[6] = s6; v4[7] = s7;
    vlo[4] = _mm_loadu_si128((const __m128i *)(v4 + 0));
    vhi[4] = _mm_loadu_si128((const __m128i *)(v4 + 4));
}

static inline void luffa5_extract_be32(const __m128i *vlo, const __m128i *vhi, uint8_t *out)
{
    __m128i rlo = _mm_xor_si128(_mm_xor_si128(_mm_xor_si128(vlo[0], vlo[1]), _mm_xor_si128(vlo[2], vlo[3])), vlo[4]);
    __m128i rhi = _mm_xor_si128(_mm_xor_si128(_mm_xor_si128(vhi[0], vhi[1]), _mm_xor_si128(vhi[2], vhi[3])), vhi[4]);
    uint32_t words[8];
    _mm_storeu_si128((__m128i *)(words + 0), rlo);
    _mm_storeu_si128((__m128i *)(words + 4), rhi);
    for (int i = 0; i < 8; ++i) {
        store_be32(out + i * 4, words[i]);
    }
}

void xmrig_luffa512_sse2(const uint8_t *data, size_t size, uint8_t *output)
{
    __m128i vlo[5], vhi[5];
    for (int i = 0; i < 5; ++i) {
        vlo[i] = _mm_loadu_si128((const __m128i *)(LUFFA_IV[i] + 0));
        vhi[i] = _mm_loadu_si128((const __m128i *)(LUFFA_IV[i] + 4));
    }

    while (size >= 32) {
        __m128i mlo = _mm_set_epi32((int)load_be32(data + 12), (int)load_be32(data + 8),
                                    (int)load_be32(data + 4),  (int)load_be32(data + 0));
        __m128i mhi = _mm_set_epi32((int)load_be32(data + 28), (int)load_be32(data + 24),
                                    (int)load_be32(data + 20), (int)load_be32(data + 16));
        luffa5_step(vlo, vhi, mlo, mhi, 1);
        data += 32;
        size -= 32;
    }

    uint8_t last[32];
    memset(last, 0, sizeof(last));
    if (size > 0) {
        memcpy(last, data, size);
    }
    last[size] = 0x80;
    __m128i mlo = _mm_set_epi32((int)load_be32(last + 12), (int)load_be32(last + 8),
                                (int)load_be32(last + 4),  (int)load_be32(last + 0));
    __m128i mhi = _mm_set_epi32((int)load_be32(last + 28), (int)load_be32(last + 24),
                                (int)load_be32(last + 20), (int)load_be32(last + 16));
    luffa5_step(vlo, vhi, mlo, mhi, 1);

    const __m128i zero = _mm_setzero_si128();
    luffa5_step(vlo, vhi, zero, zero, 0);
    luffa5_extract_be32(vlo, vhi, output + 0);

    luffa5_step(vlo, vhi, zero, zero, 0);
    luffa5_extract_be32(vlo, vhi, output + 32);
}

#else

typedef int xmrig_sph_simd_x86_unused;

#endif /* XMRIG_GHOSTRIDER_SIMD_X86 */
