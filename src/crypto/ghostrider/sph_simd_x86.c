/*
 * Hardware-accelerated AES-NI / SSSE3 / SSE2 implementations of
 * ECHO-512, SHAvite-3-512, CubeHash-512, Luffa-512, Groestl-512, and SIMD-512
 * for GhostRider and Flex.
 * Falls back cleanly to sph_* for inputs >= 110 bytes (ECHO/SHAvite).
 */

#include "sph_simd_x86.h"

#ifdef XMRIG_GHOSTRIDER_SIMD_X86

#include <string.h>
#include <wmmintrin.h>
#include <tmmintrin.h>
#include <emmintrin.h>

#include "sph_echo.h"
#include "sph_shavite.h"
#include "sph_cubehash.h"
#include "sph_hamsi_t4.h"

#if defined(_MSC_VER)
#define XMRIG_SIMD_ALIGN16 __declspec(align(16))
#else
#define XMRIG_SIMD_ALIGN16 __attribute__((aligned(16)))
#endif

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

static inline void store_be64(uint8_t *p, uint64_t v)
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

static inline void store_le64(uint8_t *p, uint64_t v)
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

/* ============================================================================
 * 5. Groestl-512 (AES-NI + SSSE3 row-major)
 * ============================================================================
 * Stores the 8x16 byte Groestl-512 state as 8 rows of 16 bytes (__m128i r[8]).
 * ShiftBytes + SubBytes is fused into 1 PSHUFB + 1 AESENCLAST per row, and
 * MixBytes circ(2,2,3,4,5,3,5,7) runs across all 16 columns in parallel.
 */

static inline __m128i groestl_gf_mul2(__m128i x)
{
    const __m128i hi = _mm_cmpgt_epi8(_mm_setzero_si128(), x);
    const __m128i sh = _mm_add_epi8(x, x);
    return _mm_xor_si128(sh, _mm_and_si128(hi, _mm_set1_epi8(0x1B)));
}

/* Transpose 16 columns x 8 rows (column-major bytes) into 8 rows x 16 bytes. */
static inline void groestl_load_block(const uint8_t *src, __m128i r[8])
{
    const __m128i c0 = _mm_loadu_si128((const __m128i *)(src +   0));
    const __m128i c1 = _mm_loadu_si128((const __m128i *)(src +  16));
    const __m128i c2 = _mm_loadu_si128((const __m128i *)(src +  32));
    const __m128i c3 = _mm_loadu_si128((const __m128i *)(src +  48));
    const __m128i c4 = _mm_loadu_si128((const __m128i *)(src +  64));
    const __m128i c5 = _mm_loadu_si128((const __m128i *)(src +  80));
    const __m128i c6 = _mm_loadu_si128((const __m128i *)(src +  96));
    const __m128i c7 = _mm_loadu_si128((const __m128i *)(src + 112));

    const __m128i p0 = _mm_unpacklo_epi8(c0, c1);
    const __m128i p1 = _mm_unpackhi_epi8(c0, c1);
    const __m128i p2 = _mm_unpacklo_epi8(c2, c3);
    const __m128i p3 = _mm_unpackhi_epi8(c2, c3);
    const __m128i p4 = _mm_unpacklo_epi8(c4, c5);
    const __m128i p5 = _mm_unpackhi_epi8(c4, c5);
    const __m128i p6 = _mm_unpacklo_epi8(c6, c7);
    const __m128i p7 = _mm_unpackhi_epi8(c6, c7);

    const __m128i u0 = _mm_unpacklo_epi8(p0, p1);
    const __m128i u1 = _mm_unpackhi_epi8(p0, p1);
    const __m128i u2 = _mm_unpacklo_epi8(p2, p3);
    const __m128i u3 = _mm_unpackhi_epi8(p2, p3);
    const __m128i u4 = _mm_unpacklo_epi8(p4, p5);
    const __m128i u5 = _mm_unpackhi_epi8(p4, p5);
    const __m128i u6 = _mm_unpacklo_epi8(p6, p7);
    const __m128i u7 = _mm_unpackhi_epi8(p6, p7);

    const __m128i q0 = _mm_unpacklo_epi32(u0, u2);
    const __m128i q1 = _mm_unpackhi_epi32(u0, u2);
    const __m128i q2 = _mm_unpacklo_epi32(u4, u6);
    const __m128i q3 = _mm_unpackhi_epi32(u4, u6);

    r[0] = _mm_unpacklo_epi64(q0, q2);
    r[1] = _mm_unpackhi_epi64(q0, q2);
    r[2] = _mm_unpacklo_epi64(q1, q3);
    r[3] = _mm_unpackhi_epi64(q1, q3);

    const __m128i q4 = _mm_unpacklo_epi32(u1, u3);
    const __m128i q5 = _mm_unpackhi_epi32(u1, u3);
    const __m128i q6 = _mm_unpacklo_epi32(u5, u7);
    const __m128i q7 = _mm_unpackhi_epi32(u5, u7);

    r[4] = _mm_unpacklo_epi64(q4, q6);
    r[5] = _mm_unpackhi_epi64(q4, q6);
    r[6] = _mm_unpacklo_epi64(q5, q7);
    r[7] = _mm_unpackhi_epi64(q5, q7);
}

/* Store high 8 columns (columns 8..15) of row-major r[0..7] into 64 column-major bytes. */
static inline void groestl_store_tail(const __m128i r[8], uint8_t *dst)
{
    const __m128i a0 = _mm_unpackhi_epi8(r[0], r[1]);
    const __m128i a1 = _mm_unpackhi_epi8(r[2], r[3]);
    const __m128i a2 = _mm_unpackhi_epi8(r[4], r[5]);
    const __m128i a3 = _mm_unpackhi_epi8(r[6], r[7]);

    const __m128i b0 = _mm_unpacklo_epi16(a0, a1);
    const __m128i b1 = _mm_unpackhi_epi16(a0, a1);
    const __m128i b2 = _mm_unpacklo_epi16(a2, a3);
    const __m128i b3 = _mm_unpackhi_epi16(a2, a3);

    _mm_storeu_si128((__m128i *)(dst +  0), _mm_unpacklo_epi32(b0, b2));
    _mm_storeu_si128((__m128i *)(dst + 16), _mm_unpackhi_epi32(b0, b2));
    _mm_storeu_si128((__m128i *)(dst + 32), _mm_unpacklo_epi32(b1, b3));
    _mm_storeu_si128((__m128i *)(dst + 48), _mm_unpackhi_epi32(b1, b3));
}

/*
 * Pre-shuffle masks combining Groestl row shifts with inverse AES ShiftRows:
 * AESENCLAST output byte k = Sbox(input[AES_SR[k]]), where
 * AES_SR = {0, 5, 10, 15, 4, 9, 14, 3, 8, 13, 2, 7, 12, 1, 6, 11}.
 * Setting shuf[AES_SR[k]] = (k + shift) & 15 yields output[k] = Sbox(r[(k + shift) & 15]).
 */
static const uint8_t GROESTL_SHUF[8][16] = {
    /* shift 0  */ {  0, 13, 10,  7,  4,  1, 14, 11,  8,  5,  2, 15, 12,  9,  6,  3 },
    /* shift 1  */ {  1, 14, 11,  8,  5,  2, 15, 12,  9,  6,  3,  0, 13, 10,  7,  4 },
    /* shift 2  */ {  2, 15, 12,  9,  6,  3,  0, 13, 10,  7,  4,  1, 14, 11,  8,  5 },
    /* shift 3  */ {  3,  0, 13, 10,  7,  4,  1, 14, 11,  8,  5,  2, 15, 12,  9,  6 },
    /* shift 4  */ {  4,  1, 14, 11,  8,  5,  2, 15, 12,  9,  6,  3,  0, 13, 10,  7 },
    /* shift 5  */ {  5,  2, 15, 12,  9,  6,  3,  0, 13, 10,  7,  4,  1, 14, 11,  8 },
    /* shift 6  */ {  6,  3,  0, 13, 10,  7,  4,  1, 14, 11,  8,  5,  2, 15, 12,  9 },
    /* shift 11 */ { 11,  8,  5,  2, 15, 12,  9,  6,  3,  0, 13, 10,  7,  4,  1, 14 },
};

static inline void groestl_mix_bytes(__m128i r[8])
{
    __m128i t[8], a[8];
    for (int i = 0; i < 8; ++i) {
        t[i] = _mm_xor_si128(r[i], r[(i + 1) & 7]);
        a[i] = _mm_xor_si128(r[i], r[(i + 2) & 7]);
    }

    __m128i out[8];
    for (int i = 0; i < 8; ++i) {
        const __m128i c0 = _mm_xor_si128(_mm_xor_si128(r[(i + 2) & 7], t[(i + 4) & 7]), t[(i + 6) & 7]);
        const __m128i c1 = _mm_xor_si128(_mm_xor_si128(t[i], r[(i + 2) & 7]), a[(i + 5) & 7]);
        const __m128i c2 = _mm_xor_si128(t[(i + 3) & 7], t[(i + 6) & 7]);
        out[i] = _mm_xor_si128(c0, groestl_gf_mul2(_mm_xor_si128(c1, groestl_gf_mul2(c2))));
    }

    for (int i = 0; i < 8; ++i) {
        r[i] = out[i];
    }
}

static void groestl_perm_p(__m128i r[8])
{
    const __m128i zero = _mm_setzero_si128();
    const __m128i base_c = _mm_setr_epi8(
        0x00, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70,
        (char)0x80, (char)0x90, (char)0xA0, (char)0xB0,
        (char)0xC0, (char)0xD0, (char)0xE0, (char)0xF0);
    const __m128i s0 = _mm_loadu_si128((const __m128i *)GROESTL_SHUF[0]);
    const __m128i s1 = _mm_loadu_si128((const __m128i *)GROESTL_SHUF[1]);
    const __m128i s2 = _mm_loadu_si128((const __m128i *)GROESTL_SHUF[2]);
    const __m128i s3 = _mm_loadu_si128((const __m128i *)GROESTL_SHUF[3]);
    const __m128i s4 = _mm_loadu_si128((const __m128i *)GROESTL_SHUF[4]);
    const __m128i s5 = _mm_loadu_si128((const __m128i *)GROESTL_SHUF[5]);
    const __m128i s6 = _mm_loadu_si128((const __m128i *)GROESTL_SHUF[6]);
    const __m128i s7 = _mm_loadu_si128((const __m128i *)GROESTL_SHUF[7]);

    for (int round = 0; round < 14; ++round) {
        r[0] = _mm_xor_si128(r[0], _mm_xor_si128(base_c, _mm_set1_epi8((char)round)));
        r[0] = _mm_aesenclast_si128(_mm_shuffle_epi8(r[0], s0), zero);
        r[1] = _mm_aesenclast_si128(_mm_shuffle_epi8(r[1], s1), zero);
        r[2] = _mm_aesenclast_si128(_mm_shuffle_epi8(r[2], s2), zero);
        r[3] = _mm_aesenclast_si128(_mm_shuffle_epi8(r[3], s3), zero);
        r[4] = _mm_aesenclast_si128(_mm_shuffle_epi8(r[4], s4), zero);
        r[5] = _mm_aesenclast_si128(_mm_shuffle_epi8(r[5], s5), zero);
        r[6] = _mm_aesenclast_si128(_mm_shuffle_epi8(r[6], s6), zero);
        r[7] = _mm_aesenclast_si128(_mm_shuffle_epi8(r[7], s7), zero);
        groestl_mix_bytes(r);
    }
}

static void groestl_perm_q(__m128i r[8])
{
    const __m128i zero = _mm_setzero_si128();
    const __m128i ff   = _mm_set1_epi8((char)0xFF);
    const __m128i base_c = _mm_setr_epi8(
        (char)0xFF, (char)0xEF, (char)0xDF, (char)0xCF,
        (char)0xBF, (char)0xAF, (char)0x9F, (char)0x8F,
        0x7F, 0x6F, 0x5F, 0x4F, 0x3F, 0x2F, 0x1F, 0x0F);
    /* Q shifts: {1, 3, 5, 11, 0, 2, 4, 6} -> indices {1, 3, 5, 7, 0, 2, 4, 6} */
    const __m128i s0 = _mm_loadu_si128((const __m128i *)GROESTL_SHUF[1]);
    const __m128i s1 = _mm_loadu_si128((const __m128i *)GROESTL_SHUF[3]);
    const __m128i s2 = _mm_loadu_si128((const __m128i *)GROESTL_SHUF[5]);
    const __m128i s3 = _mm_loadu_si128((const __m128i *)GROESTL_SHUF[7]);
    const __m128i s4 = _mm_loadu_si128((const __m128i *)GROESTL_SHUF[0]);
    const __m128i s5 = _mm_loadu_si128((const __m128i *)GROESTL_SHUF[2]);
    const __m128i s6 = _mm_loadu_si128((const __m128i *)GROESTL_SHUF[4]);
    const __m128i s7 = _mm_loadu_si128((const __m128i *)GROESTL_SHUF[6]);

    for (int round = 0; round < 14; ++round) {
        r[0] = _mm_xor_si128(r[0], ff);
        r[1] = _mm_xor_si128(r[1], ff);
        r[2] = _mm_xor_si128(r[2], ff);
        r[3] = _mm_xor_si128(r[3], ff);
        r[4] = _mm_xor_si128(r[4], ff);
        r[5] = _mm_xor_si128(r[5], ff);
        r[6] = _mm_xor_si128(r[6], ff);
        r[7] = _mm_xor_si128(r[7], _mm_xor_si128(base_c, _mm_set1_epi8((char)round)));

        r[0] = _mm_aesenclast_si128(_mm_shuffle_epi8(r[0], s0), zero);
        r[1] = _mm_aesenclast_si128(_mm_shuffle_epi8(r[1], s1), zero);
        r[2] = _mm_aesenclast_si128(_mm_shuffle_epi8(r[2], s2), zero);
        r[3] = _mm_aesenclast_si128(_mm_shuffle_epi8(r[3], s3), zero);
        r[4] = _mm_aesenclast_si128(_mm_shuffle_epi8(r[4], s4), zero);
        r[5] = _mm_aesenclast_si128(_mm_shuffle_epi8(r[5], s5), zero);
        r[6] = _mm_aesenclast_si128(_mm_shuffle_epi8(r[6], s6), zero);
        r[7] = _mm_aesenclast_si128(_mm_shuffle_epi8(r[7], s7), zero);
        groestl_mix_bytes(r);
    }
}

static inline void groestl_compress_block(__m128i h[8], const uint8_t *block)
{
    __m128i m[8], p[8];
    groestl_load_block(block, m);
    for (int i = 0; i < 8; ++i) {
        p[i] = _mm_xor_si128(h[i], m[i]);
    }
    groestl_perm_p(p);
    groestl_perm_q(m);
    for (int i = 0; i < 8; ++i) {
        h[i] = _mm_xor_si128(_mm_xor_si128(h[i], p[i]), m[i]);
    }
}

void xmrig_groestl512_aesni(const uint8_t *data, size_t size, uint8_t *output)
{
    __m128i h[8];
    for (int i = 0; i < 8; ++i) {
        h[i] = _mm_setzero_si128();
    }
    /* IV for Groestl-512: byte at (row=6, col=15) = 0x02 */
    h[6] = _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2);

    uint64_t blocks = 0;
    while (size >= 128) {
        groestl_compress_block(h, data);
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
        store_be64(pad + 120, blocks);
        groestl_compress_block(h, pad);
    } else {
        blocks += 2;
        store_be64(pad + 248, blocks);
        groestl_compress_block(h, pad);
        groestl_compress_block(h, pad + 128);
    }

    __m128i p[8];
    for (int i = 0; i < 8; ++i) {
        p[i] = h[i];
    }
    groestl_perm_p(p);
    for (int i = 0; i < 8; ++i) {
        h[i] = _mm_xor_si128(h[i], p[i]);
    }
    groestl_store_tail(h, output);
}

/* ============================================================================
 * 6. SIMD-512 (SSE2 vectorized 256-point NTT mod 257 + 128-bit Feistel)
 * ============================================================================ */

static const int16_t SIMD_TW16[16] = {
       1,   60,    2,  120,    4,  -17,    8,  -34,
      16,  -68,   32,  121,   64,  -15,  128,  -30
};

static const int16_t SIMD_TW32[32] = {
       1,   46,   60,  -67,    2,   92,  120,  123,
       4,  -73,  -17,  -11,    8,  111,  -34,  -22,
      16,  -35,  -68,  -44,   32,  -70,  121,  -88,
      64,  117,  -15,   81,  128,  -23,  -30,  -95
};

static const int16_t SIMD_TW64[64] = {
       1, -118,   46,  -31,   60,  116,  -67,  -61,
       2,   21,   92,  -62,  120,  -25,  123, -122,
       4,   42,  -73, -124,  -17,  -50,  -11,   13,
       8,   84,  111,    9,  -34, -100,  -22,   26,
      16,  -89,  -35,   18,  -68,   57,  -44,   52,
      32,   79,  -70,   36,  121,  114,  -88,  104,
      64,  -99,  117,   72,  -15,  -29,   81,  -49,
     128,   59,  -23, -113,  -30,  -58,  -95,  -98
};

static const int16_t SIMD_TW128[128] = {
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

static const int16_t SIMD_YOFF_N[256] = {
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

static const int16_t SIMD_YOFF_F[256] = {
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

static const uint32_t SIMD_IV512[32] = {
    0x0BA16B95U, 0x72F999ADU, 0x9FECC2AEU, 0xBA3264FCU,
    0x5E894929U, 0x8E9F30E5U, 0x2F1DAA37U, 0xF0F2C558U,
    0xAC506643U, 0xA90635A5U, 0xE25B878BU, 0xAAB7878FU,
    0x88817F7AU, 0x0A02892BU, 0x559A7550U, 0x598F657EU,
    0x7EEF60A1U, 0x6B70E3E8U, 0x9C1714D1U, 0xB958E2A8U,
    0xAB02675EU, 0xED1C014FU, 0xCD8D65BBU, 0xFDB7A257U,
    0x09254899U, 0xD699C7BCU, 0x9019B6DCU, 0x2B9022E4U,
    0x8FA14956U, 0x21BF9BD3U, 0xB94D0943U, 0x6FFDDC22U
};

/* Reduce signed int16 in [-16384, 16384] mod 257 strictly into [-128, 128]. */
static inline __m128i simd_red257_s16(__m128i x)
{
    const __m128i lo = _mm_and_si128(x, _mm_set1_epi16(0x00FF));
    const __m128i hi = _mm_srai_epi16(x, 8);
    const __m128i y  = _mm_sub_epi16(lo, hi);
    const __m128i gt = _mm_cmpgt_epi16(y, _mm_set1_epi16(128));
    return _mm_sub_epi16(y, _mm_and_si128(gt, _mm_set1_epi16(257)));
}

static inline __m128i simd_fft8_vec(const uint8_t *x, size_t xb, size_t xs)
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
    const __m128i v = _mm_setr_epi16(
        (int16_t)(a0 + b0), (int16_t)(a1 + b1), (int16_t)(a2 + b2), (int16_t)(a3 + b3),
        (int16_t)(a0 - b0), (int16_t)(a1 - b1), (int16_t)(a2 - b2), (int16_t)(a3 - b3));
    return simd_red257_s16(v);
}

static inline void simd_fft16_vec(const uint8_t *x, size_t xb, size_t xs, __m128i *qv)
{
    const __m128i pow2 = _mm_setr_epi16(1, 2, 4, 8, 16, 32, 64, 128);
    const __m128i d1 = simd_fft8_vec(x, xb, xs << 1);
    const __m128i d2 = simd_fft8_vec(x, xb + xs, xs << 1);
    const __m128i t  = simd_red257_s16(_mm_mullo_epi16(d2, pow2));
    qv[0] = simd_red257_s16(_mm_add_epi16(d1, t));
    qv[1] = simd_red257_s16(_mm_sub_epi16(d1, t));
}

static inline void simd_fft_stage(__m128i *qv, size_t base, size_t half_vecs, const int16_t *tw)
{
    for (size_t u = 0; u < half_vecs; ++u) {
        const __m128i m = qv[base + u];
        const __m128i n = qv[base + u + half_vecs];
        const __m128i w = _mm_loadu_si128((const __m128i *)(tw + u * 8));
        const __m128i t = simd_red257_s16(_mm_mullo_epi16(n, w));
        qv[base + u]             = simd_red257_s16(_mm_add_epi16(m, t));
        qv[base + u + half_vecs] = simd_red257_s16(_mm_sub_epi16(m, t));
    }
}

static void simd_fft256_sse2(const uint8_t *x, int last, __m128i qv[32])
{
    /* 16 base FFT16s in the exact bit-reversed leaf order of sph_simd.c FFT256 */
    static const uint8_t LEAF_OFF[16] = {
        0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15
    };
    for (size_t i = 0; i < 16; ++i) {
        simd_fft16_vec(x, LEAF_OFF[i], 16, qv + i * 2);
    }
    /* hk = 16 (2 vecs), 8 butterflies */
    for (size_t b = 0; b < 32; b += 4) {
        simd_fft_stage(qv, b, 2, SIMD_TW16);
    }
    /* hk = 32 (4 vecs), 4 butterflies */
    for (size_t b = 0; b < 32; b += 8) {
        simd_fft_stage(qv, b, 4, SIMD_TW32);
    }
    /* hk = 64 (8 vecs), 2 butterflies */
    simd_fft_stage(qv,  0, 8, SIMD_TW64);
    simd_fft_stage(qv, 16, 8, SIMD_TW64);
    /* hk = 128 (16 vecs), 1 butterfly */
    simd_fft_stage(qv,  0, 16, SIMD_TW128);

    const int16_t *yoff = last ? SIMD_YOFF_F : SIMD_YOFF_N;
    for (size_t i = 0; i < 32; ++i) {
        const __m128i y = _mm_loadu_si128((const __m128i *)(yoff + i * 8));
        qv[i] = simd_red257_s16(_mm_add_epi16(qv[i], y));
    }
}

static inline __m128i simd_if_sse2(__m128i a, __m128i b, __m128i c)
{
    return _mm_xor_si128(_mm_and_si128(_mm_xor_si128(b, c), a), c);
}

static inline __m128i simd_maj_sse2(__m128i a, __m128i b, __m128i c)
{
    return _mm_or_si128(_mm_and_si128(a, b), _mm_and_si128(_mm_or_si128(a, b), c));
}

static inline void simd_perm_pp8(int pp8, __m128i t0, __m128i t1, __m128i *o0, __m128i *o1)
{
    if (pp8 & 4) {
        __m128i tmp = t0; t0 = t1; t1 = tmp;
    }
    switch (pp8 & 3) {
    case 1:
        *o0 = _mm_shuffle_epi32(t0, _MM_SHUFFLE(2, 3, 0, 1));
        *o1 = _mm_shuffle_epi32(t1, _MM_SHUFFLE(2, 3, 0, 1));
        break;
    case 2:
        *o0 = _mm_shuffle_epi32(t0, _MM_SHUFFLE(1, 0, 3, 2));
        *o1 = _mm_shuffle_epi32(t1, _MM_SHUFFLE(1, 0, 3, 2));
        break;
    case 3:
        *o0 = _mm_shuffle_epi32(t0, _MM_SHUFFLE(0, 1, 2, 3));
        *o1 = _mm_shuffle_epi32(t1, _MM_SHUFFLE(0, 1, 2, 3));
        break;
    default:
        *o0 = t0;
        *o1 = t1;
        break;
    }
}

#define SIMD_STEP_IF(w0, w1, r, s, pp8) do { \
    const __m128i tA0 = rotl32_sse2(A0, (r)); \
    const __m128i tA1 = rotl32_sse2(A1, (r)); \
    __m128i pA0, pA1; \
    simd_perm_pp8((pp8), tA0, tA1, &pA0, &pA1); \
    const __m128i tt0 = _mm_add_epi32(_mm_add_epi32(D0, (w0)), simd_if_sse2(A0, B0, C0)); \
    const __m128i tt1 = _mm_add_epi32(_mm_add_epi32(D1, (w1)), simd_if_sse2(A1, B1, C1)); \
    A0 = _mm_add_epi32(rotl32_sse2(tt0, (s)), pA0); \
    A1 = _mm_add_epi32(rotl32_sse2(tt1, (s)), pA1); \
    D0 = C0; D1 = C1; C0 = B0; C1 = B1; B0 = tA0; B1 = tA1; \
} while (0)

#define SIMD_STEP_MAJ(w0, w1, r, s, pp8) do { \
    const __m128i tA0 = rotl32_sse2(A0, (r)); \
    const __m128i tA1 = rotl32_sse2(A1, (r)); \
    __m128i pA0, pA1; \
    simd_perm_pp8((pp8), tA0, tA1, &pA0, &pA1); \
    const __m128i tt0 = _mm_add_epi32(_mm_add_epi32(D0, (w0)), simd_maj_sse2(A0, B0, C0)); \
    const __m128i tt1 = _mm_add_epi32(_mm_add_epi32(D1, (w1)), simd_maj_sse2(A1, B1, C1)); \
    A0 = _mm_add_epi32(rotl32_sse2(tt0, (s)), pA0); \
    A1 = _mm_add_epi32(rotl32_sse2(tt1, (s)), pA1); \
    D0 = C0; D1 = C1; C0 = B0; C1 = B1; B0 = tA0; B1 = tA1; \
} while (0)

static void simd_compress_big_sse2(uint32_t state_mem[32], const uint8_t *block, int last)
{
    __m128i qv[32];
    simd_fft256_sse2(block, last, qv);

    __m128i S0 = _mm_loadu_si128((const __m128i *)(state_mem +  0));
    __m128i S1 = _mm_loadu_si128((const __m128i *)(state_mem +  4));
    __m128i S2 = _mm_loadu_si128((const __m128i *)(state_mem +  8));
    __m128i S3 = _mm_loadu_si128((const __m128i *)(state_mem + 12));
    __m128i S4 = _mm_loadu_si128((const __m128i *)(state_mem + 16));
    __m128i S5 = _mm_loadu_si128((const __m128i *)(state_mem + 20));
    __m128i S6 = _mm_loadu_si128((const __m128i *)(state_mem + 24));
    __m128i S7 = _mm_loadu_si128((const __m128i *)(state_mem + 28));

    __m128i A0 = _mm_xor_si128(S0, _mm_loadu_si128((const __m128i *)(block +   0)));
    __m128i A1 = _mm_xor_si128(S1, _mm_loadu_si128((const __m128i *)(block +  16)));
    __m128i B0 = _mm_xor_si128(S2, _mm_loadu_si128((const __m128i *)(block +  32)));
    __m128i B1 = _mm_xor_si128(S3, _mm_loadu_si128((const __m128i *)(block +  48)));
    __m128i C0 = _mm_xor_si128(S4, _mm_loadu_si128((const __m128i *)(block +  64)));
    __m128i C1 = _mm_xor_si128(S5, _mm_loadu_si128((const __m128i *)(block +  80)));
    __m128i D0 = _mm_xor_si128(S6, _mm_loadu_si128((const __m128i *)(block +  96)));
    __m128i D1 = _mm_xor_si128(S7, _mm_loadu_si128((const __m128i *)(block + 112)));

    const __m128i m185 = _mm_set1_epi16(185);
    const __m128i m233 = _mm_set1_epi16(233);
    __m128i q185[32], q233[32];
    for (size_t i = 0; i < 32; ++i) {
        q185[i] = _mm_mullo_epi16(qv[i], m185);
        q233[i] = _mm_mullo_epi16(qv[i], m233);
    }

    /* Round 0: sb = {4,6,0,2, 7,5,3,1}, mm=185, pp8 = {1,6,2,3, 5,7,4,1}, rot = {3,23,17,27} */
    SIMD_STEP_IF (q185[ 8], q185[ 9],  3, 23, 1);
    SIMD_STEP_IF (q185[12], q185[13], 23, 17, 6);
    SIMD_STEP_IF (q185[ 0], q185[ 1], 17, 27, 2);
    SIMD_STEP_IF (q185[ 4], q185[ 5], 27,  3, 3);
    SIMD_STEP_MAJ(q185[14], q185[15],  3, 23, 5);
    SIMD_STEP_MAJ(q185[10], q185[11], 23, 17, 7);
    SIMD_STEP_MAJ(q185[ 6], q185[ 7], 17, 27, 4);
    SIMD_STEP_MAJ(q185[ 2], q185[ 3], 27,  3, 1);

    /* Round 1: sb = {15,11,12,8, 9,13,10,14}, mm=185, pp8 = {6,2,3,5, 7,4,1,6}, rot = {28,19,22,7} */
    SIMD_STEP_IF (q185[30], q185[31], 28, 19, 6);
    SIMD_STEP_IF (q185[22], q185[23], 19, 22, 2);
    SIMD_STEP_IF (q185[24], q185[25], 22,  7, 3);
    SIMD_STEP_IF (q185[16], q185[17],  7, 28, 5);
    SIMD_STEP_MAJ(q185[18], q185[19], 28, 19, 7);
    SIMD_STEP_MAJ(q185[26], q185[27], 19, 22, 4);
    SIMD_STEP_MAJ(q185[20], q185[21], 22,  7, 1);
    SIMD_STEP_MAJ(q185[28], q185[29],  7, 28, 6);

    /* De-interleave q233 into even and odd halves for Rounds 2 & 3 */
    const __m128i shuf_evod = _mm_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15);
    __m128i q233_ev[16], q233_od[16];
    for (size_t k = 0; k < 16; ++k) {
        const __m128i t0 = _mm_shuffle_epi8(q233[2 * k + 0], shuf_evod);
        const __m128i t1 = _mm_shuffle_epi8(q233[2 * k + 1], shuf_evod);
        q233_ev[k] = _mm_unpacklo_epi64(t0, t1);
        q233_od[k] = _mm_unpackhi_epi64(t0, t1);
    }

    /* Round 2: pairs (ev[idx], ev[idx+8]), idx = {1,2,7,4, 6,5,0,3}, pp8 = {2,3,5,7, 4,1,6,2}, rot = {29,9,15,5} */
    SIMD_STEP_IF (_mm_unpacklo_epi16(q233_ev[1], q233_ev[ 9]), _mm_unpackhi_epi16(q233_ev[1], q233_ev[ 9]), 29,  9, 2);
    SIMD_STEP_IF (_mm_unpacklo_epi16(q233_ev[2], q233_ev[10]), _mm_unpackhi_epi16(q233_ev[2], q233_ev[10]),  9, 15, 3);
    SIMD_STEP_IF (_mm_unpacklo_epi16(q233_ev[7], q233_ev[15]), _mm_unpackhi_epi16(q233_ev[7], q233_ev[15]), 15,  5, 5);
    SIMD_STEP_IF (_mm_unpacklo_epi16(q233_ev[4], q233_ev[12]), _mm_unpackhi_epi16(q233_ev[4], q233_ev[12]),  5, 29, 7);
    SIMD_STEP_MAJ(_mm_unpacklo_epi16(q233_ev[6], q233_ev[14]), _mm_unpackhi_epi16(q233_ev[6], q233_ev[14]), 29,  9, 4);
    SIMD_STEP_MAJ(_mm_unpacklo_epi16(q233_ev[5], q233_ev[13]), _mm_unpackhi_epi16(q233_ev[5], q233_ev[13]),  9, 15, 1);
    SIMD_STEP_MAJ(_mm_unpacklo_epi16(q233_ev[0], q233_ev[ 8]), _mm_unpackhi_epi16(q233_ev[0], q233_ev[ 8]), 15,  5, 6);
    SIMD_STEP_MAJ(_mm_unpacklo_epi16(q233_ev[3], q233_ev[11]), _mm_unpackhi_epi16(q233_ev[3], q233_ev[11]),  5, 29, 2);

    /* Round 3: pairs (od[idx], od[idx+8]), idx = {6,0,1,7, 3,5,4,2}, pp8 = {3,5,7,4, 1,6,2,3}, rot = {4,13,10,25} */
    SIMD_STEP_IF (_mm_unpacklo_epi16(q233_od[6], q233_od[14]), _mm_unpackhi_epi16(q233_od[6], q233_od[14]),  4, 13, 3);
    SIMD_STEP_IF (_mm_unpacklo_epi16(q233_od[0], q233_od[ 8]), _mm_unpackhi_epi16(q233_od[0], q233_od[ 8]), 13, 10, 5);
    SIMD_STEP_IF (_mm_unpacklo_epi16(q233_od[1], q233_od[ 9]), _mm_unpackhi_epi16(q233_od[1], q233_od[ 9]), 10, 25, 7);
    SIMD_STEP_IF (_mm_unpacklo_epi16(q233_od[7], q233_od[15]), _mm_unpackhi_epi16(q233_od[7], q233_od[15]), 25,  4, 4);
    SIMD_STEP_MAJ(_mm_unpacklo_epi16(q233_od[3], q233_od[11]), _mm_unpackhi_epi16(q233_od[3], q233_od[11]),  4, 13, 1);
    SIMD_STEP_MAJ(_mm_unpacklo_epi16(q233_od[5], q233_od[13]), _mm_unpackhi_epi16(q233_od[5], q233_od[13]), 13, 10, 6);
    SIMD_STEP_MAJ(_mm_unpacklo_epi16(q233_od[4], q233_od[12]), _mm_unpackhi_epi16(q233_od[4], q233_od[12]), 10, 25, 2);
    SIMD_STEP_MAJ(_mm_unpacklo_epi16(q233_od[2], q233_od[10]), _mm_unpackhi_epi16(q233_od[2], q233_od[10]), 25,  4, 3);

    /* Final 4 feed-forward steps with saved state (PP8_4=5, PP8_5=7, PP8_6=4, PP8_0=1) */
    SIMD_STEP_IF(S0, S1,  4, 13, 5);
    SIMD_STEP_IF(S2, S3, 13, 10, 7);
    SIMD_STEP_IF(S4, S5, 10, 25, 4);
    SIMD_STEP_IF(S6, S7, 25,  4, 1);

    _mm_storeu_si128((__m128i *)(state_mem +  0), A0);
    _mm_storeu_si128((__m128i *)(state_mem +  4), A1);
    _mm_storeu_si128((__m128i *)(state_mem +  8), B0);
    _mm_storeu_si128((__m128i *)(state_mem + 12), B1);
    _mm_storeu_si128((__m128i *)(state_mem + 16), C0);
    _mm_storeu_si128((__m128i *)(state_mem + 20), C1);
    _mm_storeu_si128((__m128i *)(state_mem + 24), D0);
    _mm_storeu_si128((__m128i *)(state_mem + 28), D1);
}

#undef SIMD_STEP_IF
#undef SIMD_STEP_MAJ

void xmrig_simd512_sse2(const uint8_t *data, size_t size, uint8_t *output)
{
    uint32_t state[32];
    memcpy(state, SIMD_IV512, sizeof(state));

    const uint64_t total_bits = (uint64_t)size * 8ULL;
    while (size >= 128) {
        simd_compress_big_sse2(state, data, 0);
        data += 128;
        size -= 128;
    }

    uint8_t buf[128];
    if (size > 0) {
        memset(buf, 0, sizeof(buf));
        memcpy(buf, data, size);
        simd_compress_big_sse2(state, buf, 0);
    }

    memset(buf, 0, sizeof(buf));
    store_le64(buf, total_bits);
    simd_compress_big_sse2(state, buf, 1);

    memcpy(output, state, 64);
}

/* =========================================================================
 * Hamsi-512 (SSE2 + SSSE3 + 16 KB L1-resident nibble expansion table)
 * ========================================================================= */

#define HAMSI_ROTL32_SSE2(x, n) _mm_or_si128(_mm_slli_epi32((x), (n)), _mm_srli_epi32((x), 32 - (n)))

#define HAMSI_SBOX_SSE2(a, b, c, d, ones) do { \
    __m128i _t = (a); \
    (a) = _mm_and_si128((a), (c)); \
    (a) = _mm_xor_si128((a), (d)); \
    (c) = _mm_xor_si128((c), (b)); \
    (c) = _mm_xor_si128((c), (a)); \
    (d) = _mm_or_si128((d), _t); \
    (d) = _mm_xor_si128((d), (b)); \
    _t  = _mm_xor_si128(_t, (c)); \
    (b) = (d); \
    (d) = _mm_or_si128((d), _t); \
    (d) = _mm_xor_si128((d), (a)); \
    (a) = _mm_and_si128((a), (b)); \
    _t  = _mm_xor_si128(_t, (a)); \
    (b) = _mm_xor_si128((b), (d)); \
    (b) = _mm_xor_si128((b), _t); \
    (a) = (c); \
    (c) = (b); \
    (b) = (d); \
    (d) = _mm_xor_si128(_t, (ones)); \
} while (0)

#define HAMSI_L_SSE2(a, b, c, d) do { \
    (a) = HAMSI_ROTL32_SSE2((a), 13); \
    (c) = HAMSI_ROTL32_SSE2((c), 3); \
    (b) = _mm_xor_si128((b), _mm_xor_si128((a), (c))); \
    (d) = _mm_xor_si128((d), _mm_xor_si128((c), _mm_slli_epi32((a), 3))); \
    (b) = _mm_or_si128(_mm_add_epi32((b), (b)), _mm_srli_epi32((b), 31)); \
    (d) = HAMSI_ROTL32_SSE2((d), 7); \
    (a) = _mm_xor_si128((a), _mm_xor_si128((b), (d))); \
    (c) = _mm_xor_si128((c), _mm_xor_si128((d), _mm_slli_epi32((b), 7))); \
    (a) = HAMSI_ROTL32_SSE2((a), 5); \
    (c) = HAMSI_ROTL32_SSE2((c), 22); \
} while (0)

#define HAMSI_SHUF_PS(a, b, imm) _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(a), _mm_castsi128_ps(b), (imm)))

#define HAMSI_TRANSPOSE4_SSE2(r0, r1, r2, r3, o0, o1, o2, o3) do { \
    __m128i _u0 = _mm_unpacklo_epi32((r0), (r1)); \
    __m128i _u1 = _mm_unpackhi_epi32((r0), (r1)); \
    __m128i _u2 = _mm_unpacklo_epi32((r2), (r3)); \
    __m128i _u3 = _mm_unpackhi_epi32((r2), (r3)); \
    (o0) = _mm_unpacklo_epi64(_u0, _u2); \
    (o1) = _mm_unpackhi_epi64(_u0, _u2); \
    (o2) = _mm_unpacklo_epi64(_u1, _u3); \
    (o3) = _mm_unpackhi_epi64(_u1, _u3); \
} while (0)

XMRIG_SIMD_ALIGN16 static const uint32_t HAMSI_IV512_X86[16] = {
    0x73746565U, 0x6c706172U, 0x6b204172U, 0x656e6265U,
    0x72672031U, 0x302c2062U, 0x75732032U, 0x3434362cU,
    0x20422d33U, 0x30303120U, 0x4c657576U, 0x656e2d48U,
    0x65766572U, 0x6c65652cU, 0x2042656cU, 0x6769756dU
};

XMRIG_SIMD_ALIGN16 static const uint32_t HAMSI_ALPHA_N_X86[32] = {
    0xff00f0f0U, 0xccccaaaaU, 0xf0f0ccccU, 0xff00aaaaU, 0xccccaaaaU, 0xf0f0ff00U, 0xaaaaccccU, 0xf0f0ff00U,
    0xf0f0ccccU, 0xaaaaff00U, 0xccccff00U, 0xaaaaf0f0U, 0xaaaaf0f0U, 0xff00ccccU, 0xccccf0f0U, 0xff00aaaaU,
    0xccccaaaaU, 0xff00f0f0U, 0xff00aaaaU, 0xf0f0ccccU, 0xf0f0ff00U, 0xccccaaaaU, 0xf0f0ff00U, 0xaaaaccccU,
    0xaaaaff00U, 0xf0f0ccccU, 0xaaaaf0f0U, 0xccccff00U, 0xff00ccccU, 0xaaaaf0f0U, 0xff00aaaaU, 0xccccf0f0U
};

XMRIG_SIMD_ALIGN16 static const uint32_t HAMSI_ALPHA_F_X86[32] = {
    0xcaf9639cU, 0x0ff0f9c0U, 0x639c0ff0U, 0xcaf9f9c0U, 0x0ff0f9c0U, 0x639ccaf9U, 0xf9c00ff0U, 0x639ccaf9U,
    0x639c0ff0U, 0xf9c0caf9U, 0x0ff0caf9U, 0xf9c0639cU, 0xf9c0639cU, 0xcaf90ff0U, 0x0ff0639cU, 0xcaf9f9c0U,
    0x0ff0f9c0U, 0xcaf9639cU, 0xcaf9f9c0U, 0x639c0ff0U, 0x639ccaf9U, 0x0ff0f9c0U, 0x639ccaf9U, 0xf9c00ff0U,
    0xf9c0caf9U, 0x639c0ff0U, 0xf9c0639cU, 0x0ff0caf9U, 0xcaf90ff0U, 0xf9c0639cU, 0xcaf9f9c0U, 0x0ff0639cU
};

static inline void hamsi512_block_sse2(__m128i *cv, const uint8_t *buf, const uint32_t *alpha, int rounds)
{
    const uint32_t *p = HAMSI512_T4[0][buf[0] >> 4];
    __m128i mv0 = _mm_loadu_si128((const __m128i *)(p +  0));
    __m128i mv1 = _mm_loadu_si128((const __m128i *)(p +  4));
    __m128i mv2 = _mm_loadu_si128((const __m128i *)(p +  8));
    __m128i mv3 = _mm_loadu_si128((const __m128i *)(p + 12));

    p = HAMSI512_T4[1][buf[0] & 0x0F];
    mv0 = _mm_xor_si128(mv0, _mm_loadu_si128((const __m128i *)(p +  0)));
    mv1 = _mm_xor_si128(mv1, _mm_loadu_si128((const __m128i *)(p +  4)));
    mv2 = _mm_xor_si128(mv2, _mm_loadu_si128((const __m128i *)(p +  8)));
    mv3 = _mm_xor_si128(mv3, _mm_loadu_si128((const __m128i *)(p + 12)));

    for (int i = 1; i < 8; ++i) {
        unsigned b = buf[i];
        const uint32_t *hi = HAMSI512_T4[i * 2][b >> 4];
        const uint32_t *lo = HAMSI512_T4[i * 2 + 1][b & 0x0F];
        mv0 = _mm_xor_si128(mv0, _mm_xor_si128(_mm_loadu_si128((const __m128i *)(hi +  0)), _mm_loadu_si128((const __m128i *)(lo +  0))));
        mv1 = _mm_xor_si128(mv1, _mm_xor_si128(_mm_loadu_si128((const __m128i *)(hi +  4)), _mm_loadu_si128((const __m128i *)(lo +  4))));
        mv2 = _mm_xor_si128(mv2, _mm_xor_si128(_mm_loadu_si128((const __m128i *)(hi +  8)), _mm_loadu_si128((const __m128i *)(lo +  8))));
        mv3 = _mm_xor_si128(mv3, _mm_xor_si128(_mm_loadu_si128((const __m128i *)(hi + 12)), _mm_loadu_si128((const __m128i *)(lo + 12))));
    }

    __m128i r0a = _mm_unpacklo_epi64(mv0, cv[0]);
    __m128i r0b = _mm_unpackhi_epi64(mv0, cv[0]);
    __m128i r1a = _mm_unpacklo_epi64(cv[1], mv1);
    __m128i r1b = _mm_unpackhi_epi64(cv[1], mv1);
    __m128i r2a = _mm_unpacklo_epi64(mv2, cv[2]);
    __m128i r2b = _mm_unpackhi_epi64(mv2, cv[2]);
    __m128i r3a = _mm_unpacklo_epi64(cv[3], mv3);
    __m128i r3b = _mm_unpackhi_epi64(cv[3], mv3);
    const __m128i ones = _mm_set1_epi32(-1);

    for (int r = 0; r < rounds; ++r) {
        r0a = _mm_xor_si128(r0a, _mm_xor_si128(_mm_loadu_si128((const __m128i *)(alpha +  0)), _mm_set_epi32(0, 0, r, 0)));
        r0b = _mm_xor_si128(r0b, _mm_loadu_si128((const __m128i *)(alpha +  4)));
        r1a = _mm_xor_si128(r1a, _mm_loadu_si128((const __m128i *)(alpha +  8)));
        r1b = _mm_xor_si128(r1b, _mm_loadu_si128((const __m128i *)(alpha + 12)));
        r2a = _mm_xor_si128(r2a, _mm_loadu_si128((const __m128i *)(alpha + 16)));
        r2b = _mm_xor_si128(r2b, _mm_loadu_si128((const __m128i *)(alpha + 20)));
        r3a = _mm_xor_si128(r3a, _mm_loadu_si128((const __m128i *)(alpha + 24)));
        r3b = _mm_xor_si128(r3b, _mm_loadu_si128((const __m128i *)(alpha + 28)));

        HAMSI_SBOX_SSE2(r0a, r1a, r2a, r3a, ones);
        HAMSI_SBOX_SSE2(r0b, r1b, r2b, r3b, ones);

        __m128i t1a = _mm_alignr_epi8(r1b, r1a, 4);
        __m128i t1b = _mm_alignr_epi8(r1a, r1b, 4);
        __m128i t2a = _mm_alignr_epi8(r2b, r2a, 8);
        __m128i t2b = _mm_alignr_epi8(r2a, r2b, 8);
        __m128i t3a = _mm_alignr_epi8(r3b, r3a, 12);
        __m128i t3b = _mm_alignr_epi8(r3a, r3b, 12);

        HAMSI_L_SSE2(r0a, t1a, t2a, t3a);
        HAMSI_L_SSE2(r0b, t1b, t2b, t3b);

        r1a = _mm_alignr_epi8(t1a, t1b, 12);
        r1b = _mm_alignr_epi8(t1b, t1a, 12);
        r2a = _mm_alignr_epi8(t2a, t2b, 8);
        r2b = _mm_alignr_epi8(t2b, t2a, 8);
        r3a = _mm_alignr_epi8(t3a, t3b, 4);
        r3b = _mm_alignr_epi8(t3b, t3a, 4);

        __m128i p0 = HAMSI_SHUF_PS(r0a, r0b, _MM_SHUFFLE(3, 1, 2, 0));
        __m128i p1 = HAMSI_SHUF_PS(r1a, r1b, _MM_SHUFFLE(2, 0, 3, 1));
        __m128i p2 = HAMSI_SHUF_PS(r2a, r2b, _MM_SHUFFLE(2, 1, 3, 0));
        __m128i p3 = HAMSI_SHUF_PS(r3a, r3b, _MM_SHUFFLE(3, 0, 2, 1));

        __m128i qa, qb, qc, qd;
        HAMSI_TRANSPOSE4_SSE2(p0, p1, p2, p3, qa, qb, qc, qd);
        HAMSI_L_SSE2(qa, qb, qc, qd);
        HAMSI_TRANSPOSE4_SSE2(qa, qb, qc, qd, p0, p1, p2, p3);

        r0a = _mm_shuffle_epi32(HAMSI_SHUF_PS(p0, r0a, _MM_SHUFFLE(3, 1, 1, 0)), _MM_SHUFFLE(3, 1, 2, 0));
        r0b = _mm_shuffle_epi32(HAMSI_SHUF_PS(p0, r0b, _MM_SHUFFLE(2, 0, 3, 2)), _MM_SHUFFLE(1, 3, 0, 2));
        r1a = _mm_shuffle_epi32(HAMSI_SHUF_PS(p1, r1a, _MM_SHUFFLE(2, 0, 1, 0)), _MM_SHUFFLE(1, 3, 0, 2));
        r1b = _mm_shuffle_epi32(HAMSI_SHUF_PS(p1, r1b, _MM_SHUFFLE(3, 1, 3, 2)), _MM_SHUFFLE(3, 1, 2, 0));
        r2a = _mm_shuffle_epi32(HAMSI_SHUF_PS(p2, r2a, _MM_SHUFFLE(2, 1, 1, 0)), _MM_SHUFFLE(1, 3, 2, 0));
        r2b = _mm_shuffle_epi32(HAMSI_SHUF_PS(p2, r2b, _MM_SHUFFLE(3, 0, 3, 2)), _MM_SHUFFLE(3, 1, 0, 2));
        r3a = _mm_shuffle_epi32(HAMSI_SHUF_PS(p3, r3a, _MM_SHUFFLE(3, 0, 1, 0)), _MM_SHUFFLE(3, 1, 0, 2));
        r3b = _mm_shuffle_epi32(HAMSI_SHUF_PS(p3, r3b, _MM_SHUFFLE(2, 1, 3, 2)), _MM_SHUFFLE(1, 3, 2, 0));
    }

    cv[0] = _mm_xor_si128(cv[0], r0a);
    cv[1] = _mm_xor_si128(cv[1], r0b);
    cv[2] = _mm_xor_si128(cv[2], r2a);
    cv[3] = _mm_xor_si128(cv[3], r2b);
}

#undef HAMSI_ROTL32_SSE2
#undef HAMSI_SBOX_SSE2
#undef HAMSI_L_SSE2
#undef HAMSI_SHUF_PS
#undef HAMSI_TRANSPOSE4_SSE2

void xmrig_hamsi512_sse2(const uint8_t *data, size_t size, uint8_t *output)
{
    __m128i cv[4];
    cv[0] = _mm_loadu_si128((const __m128i *)(HAMSI_IV512_X86 +  0));
    cv[1] = _mm_loadu_si128((const __m128i *)(HAMSI_IV512_X86 +  4));
    cv[2] = _mm_loadu_si128((const __m128i *)(HAMSI_IV512_X86 +  8));
    cv[3] = _mm_loadu_si128((const __m128i *)(HAMSI_IV512_X86 + 12));

    size_t rem = size;
    const uint8_t *p = data;
    while (rem >= 8) {
        hamsi512_block_sse2(cv, p, HAMSI_ALPHA_N_X86, 6);
        p += 8;
        rem -= 8;
    }

    uint8_t partial[8] = { 0 };
    if (rem > 0) {
        memcpy(partial, p, rem);
    }
    partial[rem] = 0x80;
    hamsi512_block_sse2(cv, partial, HAMSI_ALPHA_N_X86, 6);

    uint8_t pad[8];
    store_be64(pad, (uint64_t)size * 8ULL);
    hamsi512_block_sse2(cv, pad, HAMSI_ALPHA_F_X86, 12);

    const __m128i bswap = _mm_set_epi8(12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3);
    _mm_storeu_si128((__m128i *)(output +  0), _mm_shuffle_epi8(cv[0], bswap));
    _mm_storeu_si128((__m128i *)(output + 16), _mm_shuffle_epi8(cv[1], bswap));
    _mm_storeu_si128((__m128i *)(output + 32), _mm_shuffle_epi8(cv[2], bswap));
    _mm_storeu_si128((__m128i *)(output + 48), _mm_shuffle_epi8(cv[3], bswap));
}

/* =========================================================================
 * Fugue-512 (AES-NI + SSSE3 GF(2^8) Super-Mix + zero-memmove ring buffer)
 * ========================================================================= */

static inline uint32_t bswap32_u32(uint32_t x)
{
    return ((x & 0x000000FFU) << 24)
         | ((x & 0x0000FF00U) <<  8)
         | ((x & 0x00FF0000U) >>  8)
         | ((x & 0xFF000000U) >> 24);
}

/* Fugue-512 IV pre-encoded in big-endian byte order to match raw input bytes */
static const uint32_t FUGUE_IV512_BE_X86[16] = {
    0x7ea50788U, 0x75af16e6U, 0xdbe4d3c5U, 0x27b09aacU,
    0x17f115d9U, 0x54cceeb6U, 0x0b02e806U, 0xd1ef924aU,
    0xc9e2c6aaU, 0x9813b2ddU, 0x3858e6caU, 0x3f207f43U,
    0xe778ea25U, 0xd6dd1f95U, 0x1dd16edaU, 0x67353ee1U
};

static const uint8_t FUGUE_MOD36_X86[72] = {
     0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,
    18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,
     0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,
    18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35
};

static inline __m128i fugue_smix_vec_aesni(__m128i x)
{
    const __m128i zero = _mm_setzero_si128();
    const __m128i poly = _mm_set1_epi8(0x1b);
    const __m128i inv_sr = _mm_setr_epi8(
         0, 13, 10,  7,
         4,  1, 14, 11,
         8,  5,  2, 15,
        12,  9,  6,  3
    );
    __m128i y1 = _mm_aesenclast_si128(_mm_shuffle_epi8(x, inv_sr), zero);
    __m128i y2 = gf2_xtime(y1, zero, poly);
    __m128i y4 = gf2_xtime(y2, zero, poly);
    __m128i y7 = _mm_xor_si128(_mm_xor_si128(y4, y2), y1);

    const __m128i rot1 = _mm_setr_epi8( 1, 2, 3, 0,  5, 6, 7, 4,  9,10,11, 8, 13,14,15,12);
    const __m128i rot2 = _mm_setr_epi8( 2, 3, 0, 1,  6, 7, 4, 5, 10,11, 8, 9, 14,15,12,13);
    const __m128i rot3 = _mm_setr_epi8( 3, 0, 1, 2,  7, 4, 5, 6, 11, 8, 9,10, 15,12,13,14);

    __m128i C = _mm_xor_si128(
        _mm_xor_si128(y1, _mm_shuffle_epi8(y4, rot1)),
        _mm_xor_si128(_mm_shuffle_epi8(y7, rot2), _mm_shuffle_epi8(y1, rot3))
    );

    const __m128i shuf_diag = _mm_setr_epi8(
         0,  5, 10, 15,
         4,  9, 14,  3,
         8, 13,  2,  7,
        12,  1,  6, 11
    );
    __m128i C_diag = _mm_shuffle_epi8(C, shuf_diag);

    const __m128i shuf_y_diag = _mm_setr_epi8(
        0, 5, 10, 15,  0, 5, 10, 15,  0, 5, 10, 15,  0, 5, 10, 15
    );
    __m128i c1 = _mm_xor_si128(y1, _mm_shuffle_epi32(y1, _MM_SHUFFLE(1, 0, 3, 2)));
    c1 = _mm_xor_si128(c1, _mm_shuffle_epi32(c1, _MM_SHUFFLE(2, 3, 0, 1)));
    __m128i s1 = _mm_xor_si128(c1, _mm_shuffle_epi8(y1, shuf_y_diag));
    __m128i s2 = gf2_xtime(s1, zero, poly);
    __m128i s4 = gf2_xtime(s2, zero, poly);
    __m128i s7 = _mm_xor_si128(_mm_xor_si128(s4, s2), s1);

    __m128i s74 = _mm_unpacklo_epi32(s7, s4);
    __m128i R   = _mm_unpacklo_epi64(s1, s74);

    return _mm_xor_si128(C_diag, R);
}

#define FUGUE_S(off) S[FUGUE_MOD36_X86[b + (off)]]

static inline void fugue_smix_at_aesni(uint32_t *S, unsigned b)
{
    uint32_t tmp[4] = { FUGUE_S(0), FUGUE_S(1), FUGUE_S(2), FUGUE_S(3) };
    __m128i v = fugue_smix_vec_aesni(_mm_loadu_si128((const __m128i *)tmp));
    _mm_storeu_si128((__m128i *)tmp, v);
    FUGUE_S(0) = tmp[0];
    FUGUE_S(1) = tmp[1];
    FUGUE_S(2) = tmp[2];
    FUGUE_S(3) = tmp[3];
}

static inline void fugue512_round_word_aesni(uint32_t *S, unsigned *bp, uint32_t q)
{
    unsigned b = *bp;
    FUGUE_S(22) ^= FUGUE_S(0);
    FUGUE_S(0)   = q;
    FUGUE_S(8)  ^= q;
    FUGUE_S(1)  ^= FUGUE_S(24);
    FUGUE_S(4)  ^= FUGUE_S(27);
    FUGUE_S(7)  ^= FUGUE_S(30);

    for (int sub = 0; sub < 4; ++sub) {
        b = (b >= 3) ? (b - 3) : (b + 33);
        FUGUE_S(0)  ^= FUGUE_S(4);  FUGUE_S(1)  ^= FUGUE_S(5);  FUGUE_S(2)  ^= FUGUE_S(6);
        FUGUE_S(18) ^= FUGUE_S(4);  FUGUE_S(19) ^= FUGUE_S(5);  FUGUE_S(20) ^= FUGUE_S(6);
        fugue_smix_at_aesni(S, b);
    }
    *bp = b;
}

void xmrig_fugue512_aesni(const uint8_t *data, size_t size, uint8_t *output)
{
    uint32_t S[36];
    memset(S, 0, 20 * sizeof(uint32_t));
    memcpy(S + 20, FUGUE_IV512_BE_X86, 16 * sizeof(uint32_t));
    unsigned b = 0;

    size_t i = 0;
    for (; i + 4 <= size; i += 4) {
        uint32_t q;
        memcpy(&q, data + i, 4);
        fugue512_round_word_aesni(S, &b, q);
    }
    if (i < size) {
        uint8_t tail[4] = { 0, 0, 0, 0 };
        memcpy(tail, data + i, size - i);
        uint32_t q;
        memcpy(&q, tail, 4);
        fugue512_round_word_aesni(S, &b, q);
    }
    uint64_t bitlen = (uint64_t)size * 8ULL;
    fugue512_round_word_aesni(S, &b, bswap32_u32((uint32_t)(bitlen >> 32)));
    fugue512_round_word_aesni(S, &b, bswap32_u32((uint32_t)(bitlen)));

    for (int r = 0; r < 32; ++r) {
        b = (b >= 3) ? (b - 3) : (b + 33);
        FUGUE_S(0)  ^= FUGUE_S(4);  FUGUE_S(1)  ^= FUGUE_S(5);  FUGUE_S(2)  ^= FUGUE_S(6);
        FUGUE_S(18) ^= FUGUE_S(4);  FUGUE_S(19) ^= FUGUE_S(5);  FUGUE_S(20) ^= FUGUE_S(6);
        fugue_smix_at_aesni(S, b);
    }

    for (int r = 0; r < 13; ++r) {
        uint32_t s0 = FUGUE_S(0);
        FUGUE_S(4) ^= s0; FUGUE_S(9) ^= s0; FUGUE_S(18) ^= s0; FUGUE_S(27) ^= s0;
        b = (b >= 9) ? (b - 9) : (b + 27);
        fugue_smix_at_aesni(S, b);

        s0 = FUGUE_S(0);
        FUGUE_S(4) ^= s0; FUGUE_S(10) ^= s0; FUGUE_S(18) ^= s0; FUGUE_S(27) ^= s0;
        b = (b >= 9) ? (b - 9) : (b + 27);
        fugue_smix_at_aesni(S, b);

        s0 = FUGUE_S(0);
        FUGUE_S(4) ^= s0; FUGUE_S(10) ^= s0; FUGUE_S(19) ^= s0; FUGUE_S(27) ^= s0;
        b = (b >= 9) ? (b - 9) : (b + 27);
        fugue_smix_at_aesni(S, b);

        s0 = FUGUE_S(0);
        FUGUE_S(4) ^= s0; FUGUE_S(10) ^= s0; FUGUE_S(19) ^= s0; FUGUE_S(28) ^= s0;
        b = (b >= 8) ? (b - 8) : (b + 28);
        fugue_smix_at_aesni(S, b);
    }

    uint32_t s0 = FUGUE_S(0);
    FUGUE_S(4) ^= s0; FUGUE_S(9) ^= s0; FUGUE_S(18) ^= s0; FUGUE_S(27) ^= s0;

    uint32_t out_w[16] = {
        FUGUE_S( 1), FUGUE_S( 2), FUGUE_S( 3), FUGUE_S( 4),
        FUGUE_S( 9), FUGUE_S(10), FUGUE_S(11), FUGUE_S(12),
        FUGUE_S(18), FUGUE_S(19), FUGUE_S(20), FUGUE_S(21),
        FUGUE_S(27), FUGUE_S(28), FUGUE_S(29), FUGUE_S(30)
    };
    memcpy(output, out_w, 64);
}

#undef FUGUE_S

/* =========================================================================
 * JH-512 (8x128-bit bit-sliced SSE2 + SSSE3)
 * ========================================================================= */

#define JH_C64_X86(x) ( \
    (((uint64_t)(x) >> 56) & 0x00000000000000FFULL) | \
    (((uint64_t)(x) >> 40) & 0x000000000000FF00ULL) | \
    (((uint64_t)(x) >> 24) & 0x0000000000FF0000ULL) | \
    (((uint64_t)(x) >>  8) & 0x00000000FF000000ULL) | \
    (((uint64_t)(x) <<  8) & 0x000000FF00000000ULL) | \
    (((uint64_t)(x) << 24) & 0x0000FF0000000000ULL) | \
    (((uint64_t)(x) << 40) & 0x00FF000000000000ULL) | \
    (((uint64_t)(x) << 56) & 0xFF00000000000000ULL) )

XMRIG_SIMD_ALIGN16 static const uint64_t JH_C_X86[168] = {
    JH_C64_X86(0x72d5dea2df15f867ULL), JH_C64_X86(0x7b84150ab7231557ULL), JH_C64_X86(0x81abd6904d5a87f6ULL), JH_C64_X86(0x4e9f4fc5c3d12b40ULL),
    JH_C64_X86(0xea983ae05c45fa9cULL), JH_C64_X86(0x03c5d29966b2999aULL), JH_C64_X86(0x660296b4f2bb538aULL), JH_C64_X86(0xb556141a88dba231ULL),
    JH_C64_X86(0x03a35a5c9a190edbULL), JH_C64_X86(0x403fb20a87c14410ULL), JH_C64_X86(0x1c051980849e951dULL), JH_C64_X86(0x6f33ebad5ee7cddcULL),
    JH_C64_X86(0x10ba139202bf6b41ULL), JH_C64_X86(0xdc786515f7bb27d0ULL), JH_C64_X86(0x0a2c813937aa7850ULL), JH_C64_X86(0x3f1abfd2410091d3ULL),
    JH_C64_X86(0x422d5a0df6cc7e90ULL), JH_C64_X86(0xdd629f9c92c097ceULL), JH_C64_X86(0x185ca70bc72b44acULL), JH_C64_X86(0xd1df65d663c6fc23ULL),
    JH_C64_X86(0x976e6c039ee0b81aULL), JH_C64_X86(0x2105457e446ceca8ULL), JH_C64_X86(0xeef103bb5d8e61faULL), JH_C64_X86(0xfd9697b294838197ULL),
    JH_C64_X86(0x4a8e8537db03302fULL), JH_C64_X86(0x2a678d2dfb9f6a95ULL), JH_C64_X86(0x8afe7381f8b8696cULL), JH_C64_X86(0x8ac77246c07f4214ULL),
    JH_C64_X86(0xc5f4158fbdc75ec4ULL), JH_C64_X86(0x75446fa78f11bb80ULL), JH_C64_X86(0x52de75b7aee488bcULL), JH_C64_X86(0x82b8001e98a6a3f4ULL),
    JH_C64_X86(0x8ef48f33a9a36315ULL), JH_C64_X86(0xaa5f5624d5b7f989ULL), JH_C64_X86(0xb6f1ed207c5ae0fdULL), JH_C64_X86(0x36cae95a06422c36ULL),
    JH_C64_X86(0xce2935434efe983dULL), JH_C64_X86(0x533af974739a4ba7ULL), JH_C64_X86(0xd0f51f596f4e8186ULL), JH_C64_X86(0x0e9dad81afd85a9fULL),
    JH_C64_X86(0xa7050667ee34626aULL), JH_C64_X86(0x8b0b28be6eb91727ULL), JH_C64_X86(0x47740726c680103fULL), JH_C64_X86(0xe0a07e6fc67e487bULL),
    JH_C64_X86(0x0d550aa54af8a4c0ULL), JH_C64_X86(0x91e3e79f978ef19eULL), JH_C64_X86(0x8676728150608dd4ULL), JH_C64_X86(0x7e9e5a41f3e5b062ULL),
    JH_C64_X86(0xfc9f1fec4054207aULL), JH_C64_X86(0xe3e41a00cef4c984ULL), JH_C64_X86(0x4fd794f59dfa95d8ULL), JH_C64_X86(0x552e7e1124c354a5ULL),
    JH_C64_X86(0x5bdf7228bdfe6e28ULL), JH_C64_X86(0x78f57fe20fa5c4b2ULL), JH_C64_X86(0x05897cefee49d32eULL), JH_C64_X86(0x447e9385eb28597fULL),
    JH_C64_X86(0x705f6937b324314aULL), JH_C64_X86(0x5e8628f11dd6e465ULL), JH_C64_X86(0xc71b770451b920e7ULL), JH_C64_X86(0x74fe43e823d4878aULL),
    JH_C64_X86(0x7d29e8a3927694f2ULL), JH_C64_X86(0xddcb7a099b30d9c1ULL), JH_C64_X86(0x1d1b30fb5bdc1be0ULL), JH_C64_X86(0xda24494ff29c82bfULL),
    JH_C64_X86(0xa4e7ba31b470bfffULL), JH_C64_X86(0x0d324405def8bc48ULL), JH_C64_X86(0x3baefc3253bbd339ULL), JH_C64_X86(0x459fc3c1e0298ba0ULL),
    JH_C64_X86(0xe5c905fdf7ae090fULL), JH_C64_X86(0x947034124290f134ULL), JH_C64_X86(0xa271b701e344ed95ULL), JH_C64_X86(0xe93b8e364f2f984aULL),
    JH_C64_X86(0x88401d63a06cf615ULL), JH_C64_X86(0x47c1444b8752afffULL), JH_C64_X86(0x7ebb4af1e20ac630ULL), JH_C64_X86(0x4670b6c5cc6e8ce6ULL),
    JH_C64_X86(0xa4d5a456bd4fca00ULL), JH_C64_X86(0xda9d844bc83e18aeULL), JH_C64_X86(0x7357ce453064d1adULL), JH_C64_X86(0xe8a6ce68145c2567ULL),
    JH_C64_X86(0xa3da8cf2cb0ee116ULL), JH_C64_X86(0x33e906589a94999aULL), JH_C64_X86(0x1f60b220c26f847bULL), JH_C64_X86(0xd1ceac7fa0d18518ULL),
    JH_C64_X86(0x32595ba18ddd19d3ULL), JH_C64_X86(0x509a1cc0aaa5b446ULL), JH_C64_X86(0x9f3d6367e4046bbaULL), JH_C64_X86(0xf6ca19ab0b56ee7eULL),
    JH_C64_X86(0x1fb179eaa9282174ULL), JH_C64_X86(0xe9bdf7353b3651eeULL), JH_C64_X86(0x1d57ac5a7550d376ULL), JH_C64_X86(0x3a46c2fea37d7001ULL),
    JH_C64_X86(0xf735c1af98a4d842ULL), JH_C64_X86(0x78edec209e6b6779ULL), JH_C64_X86(0x41836315ea3adba8ULL), JH_C64_X86(0xfac33b4d32832c83ULL),
    JH_C64_X86(0xa7403b1f1c2747f3ULL), JH_C64_X86(0x5940f034b72d769aULL), JH_C64_X86(0xe73e4e6cd2214ffdULL), JH_C64_X86(0xb8fd8d39dc5759efULL),
    JH_C64_X86(0x8d9b0c492b49ebdaULL), JH_C64_X86(0x5ba2d74968f3700dULL), JH_C64_X86(0x7d3baed07a8d5584ULL), JH_C64_X86(0xf5a5e9f0e4f88e65ULL),
    JH_C64_X86(0xa0b8a2f436103b53ULL), JH_C64_X86(0x0ca8079e753eec5aULL), JH_C64_X86(0x9168949256e8884fULL), JH_C64_X86(0x5bb05c55f8babc4cULL),
    JH_C64_X86(0xe3bb3b99f387947bULL), JH_C64_X86(0x75daf4d6726b1c5dULL), JH_C64_X86(0x64aeac28dc34b36dULL), JH_C64_X86(0x6c34a550b828db71ULL),
    JH_C64_X86(0xf861e2f2108d512aULL), JH_C64_X86(0xe3db643359dd75fcULL), JH_C64_X86(0x1cacbcf143ce3fa2ULL), JH_C64_X86(0x67bbd13c02e843b0ULL),
    JH_C64_X86(0x330a5bca8829a175ULL), JH_C64_X86(0x7f34194db416535cULL), JH_C64_X86(0x923b94c30e794d1eULL), JH_C64_X86(0x797475d7b6eeaf3fULL),
    JH_C64_X86(0xeaa8d4f7be1a3921ULL), JH_C64_X86(0x5cf47e094c232751ULL), JH_C64_X86(0x26a32453ba323cd2ULL), JH_C64_X86(0x44a3174a6da6d5adULL),
    JH_C64_X86(0xb51d3ea6aff2c908ULL), JH_C64_X86(0x83593d98916b3c56ULL), JH_C64_X86(0x4cf87ca17286604dULL), JH_C64_X86(0x46e23ecc086ec7f6ULL),
    JH_C64_X86(0x2f9833b3b1bc765eULL), JH_C64_X86(0x2bd666a5efc4e62aULL), JH_C64_X86(0x06f4b6e8bec1d436ULL), JH_C64_X86(0x74ee8215bcef2163ULL),
    JH_C64_X86(0xfdc14e0df453c969ULL), JH_C64_X86(0xa77d5ac406585826ULL), JH_C64_X86(0x7ec1141606e0fa16ULL), JH_C64_X86(0x7e90af3d28639d3fULL),
    JH_C64_X86(0xd2c9f2e3009bd20cULL), JH_C64_X86(0x5faace30b7d40c30ULL), JH_C64_X86(0x742a5116f2e03298ULL), JH_C64_X86(0x0deb30d8e3cef89aULL),
    JH_C64_X86(0x4bc59e7bb5f17992ULL), JH_C64_X86(0xff51e66e048668d3ULL), JH_C64_X86(0x9b234d57e6966731ULL), JH_C64_X86(0xcce6a6f3170a7505ULL),
    JH_C64_X86(0xb17681d913326cceULL), JH_C64_X86(0x3c175284f805a262ULL), JH_C64_X86(0xf42bcbb378471547ULL), JH_C64_X86(0xff46548223936a48ULL),
    JH_C64_X86(0x38df58074e5e6565ULL), JH_C64_X86(0xf2fc7c89fc86508eULL), JH_C64_X86(0x31702e44d00bca86ULL), JH_C64_X86(0xf04009a23078474eULL),
    JH_C64_X86(0x65a0ee39d1f73883ULL), JH_C64_X86(0xf75ee937e42c3abdULL), JH_C64_X86(0x2197b2260113f86fULL), JH_C64_X86(0xa344edd1ef9fdee7ULL),
    JH_C64_X86(0x8ba0df15762592d9ULL), JH_C64_X86(0x3c85f7f612dc42beULL), JH_C64_X86(0xd8a7ec7cab27b07eULL), JH_C64_X86(0x538d7ddaaa3ea8deULL),
    JH_C64_X86(0xaa25ce93bd0269d8ULL), JH_C64_X86(0x5af643fd1a7308f9ULL), JH_C64_X86(0xc05fefda174a19a5ULL), JH_C64_X86(0x974d66334cfd216aULL),
    JH_C64_X86(0x35b49831db411570ULL), JH_C64_X86(0xea1e0fbbedcd549bULL), JH_C64_X86(0x9ad063a151974072ULL), JH_C64_X86(0xf6759dbf91476fe2ULL)
};

XMRIG_SIMD_ALIGN16 static const uint64_t JH_IV512_X86[16] = {
    JH_C64_X86(0x6fd14b963e00aa17ULL), JH_C64_X86(0x636a2e057a15d543ULL),
    JH_C64_X86(0x8a225e8d0c97ef0bULL), JH_C64_X86(0xe9341259f2b3c361ULL),
    JH_C64_X86(0x891da0c1536f801eULL), JH_C64_X86(0x2aa9056bea2b6d80ULL),
    JH_C64_X86(0x588eccdb2075baa6ULL), JH_C64_X86(0xa90f3a76baf83bf7ULL),
    JH_C64_X86(0x0169e60541e34a69ULL), JH_C64_X86(0x46b58a8e2e6fe65aULL),
    JH_C64_X86(0x1047a7d0c1843c24ULL), JH_C64_X86(0x3b6e71b12d5ac199ULL),
    JH_C64_X86(0xcf57f6ec9db1f856ULL), JH_C64_X86(0xa706887c5716b156ULL),
    JH_C64_X86(0xe3c2fcdfe68517fbULL), JH_C64_X86(0x545a4678cc8cdd4bULL)
};

#undef JH_C64_X86

#define JH_S_SSE2(x0, x1, x2, x3, cv, ones) do { \
    __m128i _c = (cv); \
    (x3) = _mm_xor_si128((x3), (ones)); \
    (x0) = _mm_xor_si128((x0), _mm_andnot_si128((x2), _c)); \
    __m128i _tmp = _mm_xor_si128(_c, _mm_and_si128((x0), (x1))); \
    (x0) = _mm_xor_si128((x0), _mm_and_si128((x2), (x3))); \
    (x3) = _mm_xor_si128((x3), _mm_andnot_si128((x1), (x2))); \
    (x1) = _mm_xor_si128((x1), _mm_and_si128((x0), (x2))); \
    (x2) = _mm_xor_si128((x2), _mm_andnot_si128((x3), (x0))); \
    (x0) = _mm_xor_si128((x0), _mm_or_si128((x1), (x3))); \
    (x3) = _mm_xor_si128((x3), _mm_and_si128((x1), (x2))); \
    (x1) = _mm_xor_si128((x1), _mm_and_si128(_tmp, (x0))); \
    (x2) = _mm_xor_si128((x2), _tmp); \
} while (0)

#define JH_L_SSE2(x0, x1, x2, x3, x4, x5, x6, x7) do { \
    (x4) = _mm_xor_si128((x4), (x1)); \
    (x5) = _mm_xor_si128((x5), (x2)); \
    (x6) = _mm_xor_si128((x6), _mm_xor_si128((x3), (x0))); \
    (x7) = _mm_xor_si128((x7), (x0)); \
    (x0) = _mm_xor_si128((x0), (x5)); \
    (x1) = _mm_xor_si128((x1), (x6)); \
    (x2) = _mm_xor_si128((x2), _mm_xor_si128((x7), (x4))); \
    (x3) = _mm_xor_si128((x3), (x4)); \
} while (0)

#define JH_WZ_SSE2(x, mask, n) do { \
    __m128i _m = (mask); \
    __m128i _t = _mm_slli_epi64(_mm_and_si128((x), _m), (n)); \
    (x) = _mm_or_si128(_mm_and_si128(_mm_srli_epi64((x), (n)), _m), _t); \
} while (0)

#define JH_W0_SSE2(x) JH_WZ_SSE2(x, m55, 1)
#define JH_W1_SSE2(x) JH_WZ_SSE2(x, m33, 2)
#define JH_W2_SSE2(x) JH_WZ_SSE2(x, m0f, 4)
#define JH_W3_SSE2(x) (x) = _mm_shuffle_epi8((x), shuf_w3)
#define JH_W4_SSE2(x) (x) = _mm_shuffle_epi8((x), shuf_w4)
#define JH_W5_SSE2(x) (x) = _mm_shuffle_epi32((x), _MM_SHUFFLE(2, 3, 0, 1))
#define JH_W6_SSE2(x) (x) = _mm_shuffle_epi32((x), _MM_SHUFFLE(1, 0, 3, 2))

#define JH_ROUND_SSE2(r, wn) do { \
    JH_S_SSE2(h0, h2, h4, h6, _mm_loadu_si128((const __m128i *)(JH_C_X86 + (r) * 4)), ones); \
    JH_S_SSE2(h1, h3, h5, h7, _mm_loadu_si128((const __m128i *)(JH_C_X86 + (r) * 4 + 2)), ones); \
    JH_L_SSE2(h0, h2, h4, h6, h1, h3, h5, h7); \
    JH_W##wn##_SSE2(h1); \
    JH_W##wn##_SSE2(h3); \
    JH_W##wn##_SSE2(h5); \
    JH_W##wn##_SSE2(h7); \
} while (0)

static inline void jh512_block_sse2(__m128i *H, const uint8_t *buf)
{
    __m128i m0 = _mm_loadu_si128((const __m128i *)(buf +  0));
    __m128i m1 = _mm_loadu_si128((const __m128i *)(buf + 16));
    __m128i m2 = _mm_loadu_si128((const __m128i *)(buf + 32));
    __m128i m3 = _mm_loadu_si128((const __m128i *)(buf + 48));

    __m128i h0 = _mm_xor_si128(H[0], m0);
    __m128i h1 = _mm_xor_si128(H[1], m1);
    __m128i h2 = _mm_xor_si128(H[2], m2);
    __m128i h3 = _mm_xor_si128(H[3], m3);
    __m128i h4 = H[4], h5 = H[5], h6 = H[6], h7 = H[7];

    const __m128i ones    = _mm_set1_epi32(-1);
    const __m128i m55     = _mm_set1_epi8(0x55);
    const __m128i m33     = _mm_set1_epi8(0x33);
    const __m128i m0f     = _mm_set1_epi8(0x0F);
    const __m128i shuf_w3 = _mm_set_epi8(14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1);
    const __m128i shuf_w4 = _mm_set_epi8(13, 12, 15, 14, 9, 8, 11, 10, 5, 4, 7, 6, 1, 0, 3, 2);

    for (unsigned r = 0; r < 42; r += 7) {
        JH_ROUND_SSE2(r + 0, 0);
        JH_ROUND_SSE2(r + 1, 1);
        JH_ROUND_SSE2(r + 2, 2);
        JH_ROUND_SSE2(r + 3, 3);
        JH_ROUND_SSE2(r + 4, 4);
        JH_ROUND_SSE2(r + 5, 5);
        JH_ROUND_SSE2(r + 6, 6);
    }

    H[0] = h0;
    H[1] = h1;
    H[2] = h2;
    H[3] = h3;
    H[4] = _mm_xor_si128(h4, m0);
    H[5] = _mm_xor_si128(h5, m1);
    H[6] = _mm_xor_si128(h6, m2);
    H[7] = _mm_xor_si128(h7, m3);
}

#undef JH_S_SSE2
#undef JH_L_SSE2
#undef JH_WZ_SSE2
#undef JH_W0_SSE2
#undef JH_W1_SSE2
#undef JH_W2_SSE2
#undef JH_W3_SSE2
#undef JH_W4_SSE2
#undef JH_W5_SSE2
#undef JH_W6_SSE2
#undef JH_ROUND_SSE2

void xmrig_jh512_sse2(const uint8_t *data, size_t size, uint8_t *output)
{
    __m128i H[8];
    for (int i = 0; i < 8; ++i) {
        H[i] = _mm_loadu_si128((const __m128i *)(JH_IV512_X86 + i * 2));
    }

    size_t rem = size;
    const uint8_t *p = data;
    while (rem >= 64) {
        jh512_block_sse2(H, p);
        p += 64;
        rem -= 64;
    }

    uint8_t pad[128];
    if (rem == 0) {
        memset(pad, 0, 64);
        pad[0] = 0x80;
        store_be64(pad + 56, (uint64_t)size * 8ULL);
        jh512_block_sse2(H, pad);
    } else {
        memset(pad, 0, 128);
        memcpy(pad, p, rem);
        pad[rem] = 0x80;
        store_be64(pad + 120, (uint64_t)size * 8ULL);
        jh512_block_sse2(H, pad);
        jh512_block_sse2(H, pad + 64);
    }

    _mm_storeu_si128((__m128i *)(output +  0), H[4]);
    _mm_storeu_si128((__m128i *)(output + 16), H[5]);
    _mm_storeu_si128((__m128i *)(output + 32), H[6]);
    _mm_storeu_si128((__m128i *)(output + 48), H[7]);
}

#else

typedef int xmrig_sph_simd_x86_unused;

#endif /* XMRIG_GHOSTRIDER_SIMD_X86 */
