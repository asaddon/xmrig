/*
 * 2-way VAES-256 + AVX2 SIMD hash kernels for GhostRider and Flex on x86-64 CPUs:
 * - ECHO-512, SHAvite-3-512, Groestl-512, Fugue-512
 *
 * Compiled in its own translation unit with -O3 -mavx2 -mvaes (/O2 /arch:AVX2)
 * and strictly runtime-dispatched via Cpu::info()->hasVAES().
 */

#include "sph_simd_vaes.h"

#ifdef XMRIG_GHOSTRIDER_VAES

#include <string.h>
#include <immintrin.h>

#include "sph_simd_x86.h"

static inline __m256i vaes_pack128(__m128i lo, __m128i hi)
{
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

static inline __m256i vaes_bcast128(const void *p)
{
    __m128i v = _mm_loadu_si128((const __m128i *)p);
    return vaes_pack128(v, v);
}

static inline __m256i vaes_load_pair128(const void *p0, const void *p1)
{
    return vaes_pack128(_mm_loadu_si128((const __m128i *)p0),
                        _mm_loadu_si128((const __m128i *)p1));
}

static inline void vaes_store_pair128(void *p0, void *p1, __m256i v)
{
    _mm_storeu_si128((__m128i *)p0, _mm256_castsi256_si128(v));
    _mm_storeu_si128((__m128i *)p1, _mm256_extracti128_si256(v, 1));
}

static inline void vaes_store_be64(uint8_t *p, uint64_t v)
{
    p[0] = (uint8_t)(v >> 56);
    p[1] = (uint8_t)(v >> 48);
    p[2] = (uint8_t)(v >> 40);
    p[3] = (uint8_t)(v >> 32);
    p[4] = (uint8_t)(v >> 24);
    p[5] = (uint8_t)(v >> 16);
    p[6] = (uint8_t)(v >>  8);
    p[7] = (uint8_t)v;
}

static inline uint32_t vaes_bswap32(uint32_t x)
{
    return ((x & 0x000000FFU) << 24)
         | ((x & 0x0000FF00U) <<  8)
         | ((x & 0x00FF0000U) >>  8)
         | ((x & 0xFF000000U) >> 24);
}

static inline __m256i gf2_xtime_avx2(__m256i v, __m256i zero, __m256i poly)
{
    __m256i mask = _mm256_cmpgt_epi8(zero, v);
    return _mm256_xor_si256(_mm256_add_epi8(v, v), _mm256_and_si256(mask, poly));
}

/* =========================================================================
 * 1. 2-Way VAES-256 ECHO-512
 * ========================================================================= */

#define ECHO_MIX_COL_VAES(a, b, c, d) do { \
    __m256i ab = _mm256_xor_si256((a), (b)); \
    __m256i bc = _mm256_xor_si256((b), (c)); \
    __m256i cd = _mm256_xor_si256((c), (d)); \
    __m256i abx = gf2_xtime_avx2(ab, zero, poly); \
    __m256i bcx = gf2_xtime_avx2(bc, zero, poly); \
    __m256i cdx = gf2_xtime_avx2(cd, zero, poly); \
    __m256i na = _mm256_xor_si256(abx, _mm256_xor_si256(bc, (d))); \
    __m256i nb = _mm256_xor_si256(bcx, _mm256_xor_si256((a), cd)); \
    __m256i nc = _mm256_xor_si256(cdx, _mm256_xor_si256(ab, (d))); \
    __m256i nd = _mm256_xor_si256(_mm256_xor_si256(abx, bcx), _mm256_xor_si256(cdx, _mm256_xor_si256(ab, (c)))); \
    (a) = na; (b) = nb; (c) = nc; (d) = nd; \
} while (0)

#define ECHO_SUB_VAES(x) do { \
    (x) = _mm256_aesenc_epi128((x), k); \
    (x) = _mm256_aesenc_epi128((x), zero); \
    k = _mm256_add_epi32(k, k_inc); \
} while (0)

void xmrig_echo512_x2_vaes(
    const uint8_t *in0, const uint8_t *in1, size_t size,
    uint8_t *out0, uint8_t *out1)
{
    if (size > 109) {
        xmrig_echo512_aesni(in0, size, out0);
        xmrig_echo512_aesni(in1, size, out1);
        return;
    }

    uint8_t buf0[128], buf1[128];
    memset(buf0, 0, sizeof(buf0));
    memset(buf1, 0, sizeof(buf1));
    if (size > 0) {
        memcpy(buf0, in0, size);
        memcpy(buf1, in1, size);
    }
    buf0[size] = 0x80; buf1[size] = 0x80;
    buf0[110] = 0x00;  buf1[110] = 0x00;
    buf0[111] = 0x02;  buf1[111] = 0x02;
    uint32_t bitlen = (uint32_t)(size << 3);
    memcpy(buf0 + 112, &bitlen, 4);
    memcpy(buf1 + 112, &bitlen, 4);

    const __m256i zero  = _mm256_setzero_si256();
    const __m256i poly  = _mm256_set1_epi8(0x1B);
    const __m256i iv    = _mm256_set_epi32(0, 0, 0, 512, 0, 0, 0, 512);
    const __m256i k_inc = _mm256_set_epi32(0, 0, 0, 1,   0, 0, 0, 1);

    __m256i m0 = vaes_load_pair128(buf0 +   0, buf1 +   0);
    __m256i m1 = vaes_load_pair128(buf0 +  16, buf1 +  16);
    __m256i m2 = vaes_load_pair128(buf0 +  32, buf1 +  32);
    __m256i m3 = vaes_load_pair128(buf0 +  48, buf1 +  48);
    __m256i m4 = vaes_load_pair128(buf0 +  64, buf1 +  64);
    __m256i m5 = vaes_load_pair128(buf0 +  80, buf1 +  80);
    __m256i m6 = vaes_load_pair128(buf0 +  96, buf1 +  96);
    __m256i m7 = vaes_load_pair128(buf0 + 112, buf1 + 112);

    __m256i w0 = iv, w1 = iv, w2 = iv, w3 = iv;
    __m256i w4 = iv, w5 = iv, w6 = iv, w7 = iv;
    __m256i w8 = m0, w9 = m1, w10 = m2, w11 = m3;
    __m256i w12 = m4, w13 = m5, w14 = m6, w15 = m7;

    __m256i k = _mm256_set_epi32(0, 0, 0, (int)bitlen, 0, 0, 0, (int)bitlen);

    for (int r = 0; r < 10; ++r) {
        ECHO_SUB_VAES(w0);  ECHO_SUB_VAES(w1);  ECHO_SUB_VAES(w2);  ECHO_SUB_VAES(w3);
        ECHO_SUB_VAES(w4);  ECHO_SUB_VAES(w5);  ECHO_SUB_VAES(w6);  ECHO_SUB_VAES(w7);
        ECHO_SUB_VAES(w8);  ECHO_SUB_VAES(w9);  ECHO_SUB_VAES(w10); ECHO_SUB_VAES(w11);
        ECHO_SUB_VAES(w12); ECHO_SUB_VAES(w13); ECHO_SUB_VAES(w14); ECHO_SUB_VAES(w15);

        __m256i t;
        t = w1;  w1 = w5;  w5 = w9;  w9 = w13; w13 = t;
        t = w2;  w2 = w10; w10 = t;
        t = w6;  w6 = w14; w14 = t;
        t = w15; w15 = w11; w11 = w7; w7 = w3; w3 = t;

        ECHO_MIX_COL_VAES(w0,  w1,  w2,  w3);
        ECHO_MIX_COL_VAES(w4,  w5,  w6,  w7);
        ECHO_MIX_COL_VAES(w8,  w9,  w10, w11);
        ECHO_MIX_COL_VAES(w12, w13, w14, w15);
    }

    vaes_store_pair128(out0 +  0, out1 +  0, _mm256_xor_si256(_mm256_xor_si256(iv, m0), _mm256_xor_si256(w0, w8)));
    vaes_store_pair128(out0 + 16, out1 + 16, _mm256_xor_si256(_mm256_xor_si256(iv, m1), _mm256_xor_si256(w1, w9)));
    vaes_store_pair128(out0 + 32, out1 + 32, _mm256_xor_si256(_mm256_xor_si256(iv, m2), _mm256_xor_si256(w2, w10)));
    vaes_store_pair128(out0 + 48, out1 + 48, _mm256_xor_si256(_mm256_xor_si256(iv, m3), _mm256_xor_si256(w3, w11)));
}

#undef ECHO_MIX_COL_VAES
#undef ECHO_SUB_VAES

/* =========================================================================
 * 2. 2-Way VAES-256 SHAvite-3-512
 * ========================================================================= */

static const uint32_t SHAVITE_IV512_VAES[16] = {
    0x72FCCDD8U, 0x79CA4727U, 0x128A077BU, 0x40D55AECU,
    0xD1901A06U, 0x430AE307U, 0xB29F5CD1U, 0xDF07FBFCU,
    0x8E45D73DU, 0x681AB538U, 0xBDE86578U, 0xDD577E47U,
    0xE275EADEU, 0x502D9FCDU, 0xB9357178U, 0x022A4B9AU
};

void xmrig_shavite512_x2_vaes(
    const uint8_t *in0, const uint8_t *in1, size_t size,
    uint8_t *out0, uint8_t *out1)
{
    if (size >= 110) {
        xmrig_shavite512_aesni(in0, size, out0);
        xmrig_shavite512_aesni(in1, size, out1);
        return;
    }

    uint8_t buf0[128], buf1[128];
    memset(buf0, 0, sizeof(buf0));
    memset(buf1, 0, sizeof(buf1));
    if (size > 0) {
        memcpy(buf0, in0, size);
        memcpy(buf1, in1, size);
    }
    buf0[size] = 0x80; buf1[size] = 0x80;
    uint32_t count0 = (uint32_t)(size << 3);
    memcpy(buf0 + 110, &count0, 4);
    memcpy(buf1 + 110, &count0, 4);
    buf0[126] = 0x00; buf1[126] = 0x00;
    buf0[127] = 0x02; buf1[127] = 0x02;

    const __m256i zero = _mm256_setzero_si256();
    __m256i rk[112];

    for (int i = 0; i < 8; ++i) {
        rk[i] = vaes_load_pair128(buf0 + i * 16, buf1 + i * 16);
    }

    const __m256i cnt_u32  = _mm256_set_epi32((int)(~0U), 0, 0, (int)count0, (int)(~0U), 0, 0, (int)count0);
    const __m256i cnt_u164 = _mm256_set_epi32((int)(~count0), 0, 0, 0,       (int)(~count0), 0, 0, 0);
    const __m256i cnt_u316 = _mm256_set_epi32((int)(~0U), (int)count0, 0, 0, (int)(~0U), (int)count0, 0, 0);
    const __m256i cnt_u440 = _mm256_set_epi32((int)(~0U), 0, (int)count0, 0, (int)(~0U), 0, (int)count0, 0);

    int v = 8;
    for (;;) {
        for (int s = 0; s < 4; ++s) {
            __m256i t = _mm256_aesenc_epi128(_mm256_shuffle_epi32(rk[v - 8], 0x39), zero);
            t = _mm256_xor_si256(t, rk[v - 1]);
            if (v == 8) {
                t = _mm256_xor_si256(t, cnt_u32);
            } else if (v == 110) {
                t = _mm256_xor_si256(t, cnt_u440);
            }
            rk[v++] = t;

            t = _mm256_aesenc_epi128(_mm256_shuffle_epi32(rk[v - 8], 0x39), zero);
            t = _mm256_xor_si256(t, rk[v - 1]);
            if (v == 41) {
                t = _mm256_xor_si256(t, cnt_u164);
            } else if (v == 79) {
                t = _mm256_xor_si256(t, cnt_u316);
            }
            rk[v++] = t;
        }
        if (v == 112) {
            break;
        }
        for (int s = 0; s < 8; ++s) {
            __m256i shifted = _mm256_alignr_epi8(rk[v - 1], rk[v - 2], 4);
            rk[v] = _mm256_xor_si256(rk[v - 8], shifted);
            ++v;
        }
    }

    const __m256i iv0 = vaes_bcast128(SHAVITE_IV512_VAES +  0);
    const __m256i iv1 = vaes_bcast128(SHAVITE_IV512_VAES +  4);
    const __m256i iv2 = vaes_bcast128(SHAVITE_IV512_VAES +  8);
    const __m256i iv3 = vaes_bcast128(SHAVITE_IV512_VAES + 12);

    __m256i p0 = iv0, p1 = iv1, p2 = iv2, p3 = iv3;

    v = 0;
    for (int r = 0; r < 14; ++r) {
        __m256i x0 = _mm256_xor_si256(p1, rk[v + 0]);
        __m256i x1 = _mm256_xor_si256(p3, rk[v + 4]);
        x0 = _mm256_aesenc_epi128(x0, rk[v + 1]);
        x1 = _mm256_aesenc_epi128(x1, rk[v + 5]);
        x0 = _mm256_aesenc_epi128(x0, rk[v + 2]);
        x1 = _mm256_aesenc_epi128(x1, rk[v + 6]);
        x0 = _mm256_aesenc_epi128(x0, rk[v + 3]);
        x1 = _mm256_aesenc_epi128(x1, rk[v + 7]);
        x0 = _mm256_aesenc_epi128(x0, zero);
        x1 = _mm256_aesenc_epi128(x1, zero);
        v += 8;

        p0 = _mm256_xor_si256(p0, x0);
        p2 = _mm256_xor_si256(p2, x1);

        __m256i t = p3;
        p3 = p2;
        p2 = p1;
        p1 = p0;
        p0 = t;
    }

    vaes_store_pair128(out0 +  0, out1 +  0, _mm256_xor_si256(iv0, p0));
    vaes_store_pair128(out0 + 16, out1 + 16, _mm256_xor_si256(iv1, p1));
    vaes_store_pair128(out0 + 32, out1 + 32, _mm256_xor_si256(iv2, p2));
    vaes_store_pair128(out0 + 48, out1 + 48, _mm256_xor_si256(iv3, p3));
}

/* =========================================================================
 * 3. 2-Way VAES-256 Groestl-512 (row-major P1024 / Q1024)
 * ========================================================================= */

static const uint8_t GROESTL_SHUF_VAES[8][16] = {
    /* shift 0  */ {  0, 13, 10,  7,  4,  1, 14, 11,  8,  5,  2, 15, 12,  9,  6,  3 },
    /* shift 1  */ {  1, 14, 11,  8,  5,  2, 15, 12,  9,  6,  3,  0, 13, 10,  7,  4 },
    /* shift 2  */ {  2, 15, 12,  9,  6,  3,  0, 13, 10,  7,  4,  1, 14, 11,  8,  5 },
    /* shift 3  */ {  3,  0, 13, 10,  7,  4,  1, 14, 11,  8,  5,  2, 15, 12,  9,  6 },
    /* shift 4  */ {  4,  1, 14, 11,  8,  5,  2, 15, 12,  9,  6,  3,  0, 13, 10,  7 },
    /* shift 5  */ {  5,  2, 15, 12,  9,  6,  3,  0, 13, 10,  7,  4,  1, 14, 11,  8 },
    /* shift 6  */ {  6,  3,  0, 13, 10,  7,  4,  1, 14, 11,  8,  5,  2, 15, 12,  9 },
    /* shift 11 */ { 11,  8,  5,  2, 15, 12,  9,  6,  3,  0, 13, 10,  7,  4,  1, 14 },
};

static inline void groestl_load_block_x2(const uint8_t *src0, const uint8_t *src1, __m256i r[8])
{
    const __m256i c0 = vaes_load_pair128(src0 +   0, src1 +   0);
    const __m256i c1 = vaes_load_pair128(src0 +  16, src1 +  16);
    const __m256i c2 = vaes_load_pair128(src0 +  32, src1 +  32);
    const __m256i c3 = vaes_load_pair128(src0 +  48, src1 +  48);
    const __m256i c4 = vaes_load_pair128(src0 +  64, src1 +  64);
    const __m256i c5 = vaes_load_pair128(src0 +  80, src1 +  80);
    const __m256i c6 = vaes_load_pair128(src0 +  96, src1 +  96);
    const __m256i c7 = vaes_load_pair128(src0 + 112, src1 + 112);

    const __m256i p0 = _mm256_unpacklo_epi8(c0, c1);
    const __m256i p1 = _mm256_unpackhi_epi8(c0, c1);
    const __m256i p2 = _mm256_unpacklo_epi8(c2, c3);
    const __m256i p3 = _mm256_unpackhi_epi8(c2, c3);
    const __m256i p4 = _mm256_unpacklo_epi8(c4, c5);
    const __m256i p5 = _mm256_unpackhi_epi8(c4, c5);
    const __m256i p6 = _mm256_unpacklo_epi8(c6, c7);
    const __m256i p7 = _mm256_unpackhi_epi8(c6, c7);

    const __m256i u0 = _mm256_unpacklo_epi8(p0, p1);
    const __m256i u1 = _mm256_unpackhi_epi8(p0, p1);
    const __m256i u2 = _mm256_unpacklo_epi8(p2, p3);
    const __m256i u3 = _mm256_unpackhi_epi8(p2, p3);
    const __m256i u4 = _mm256_unpacklo_epi8(p4, p5);
    const __m256i u5 = _mm256_unpackhi_epi8(p4, p5);
    const __m256i u6 = _mm256_unpacklo_epi8(p6, p7);
    const __m256i u7 = _mm256_unpackhi_epi8(p6, p7);

    const __m256i q0 = _mm256_unpacklo_epi32(u0, u2);
    const __m256i q1 = _mm256_unpackhi_epi32(u0, u2);
    const __m256i q2 = _mm256_unpacklo_epi32(u4, u6);
    const __m256i q3 = _mm256_unpackhi_epi32(u4, u6);

    r[0] = _mm256_unpacklo_epi64(q0, q2);
    r[1] = _mm256_unpackhi_epi64(q0, q2);
    r[2] = _mm256_unpacklo_epi64(q1, q3);
    r[3] = _mm256_unpackhi_epi64(q1, q3);

    const __m256i q4 = _mm256_unpacklo_epi32(u1, u3);
    const __m256i q5 = _mm256_unpackhi_epi32(u1, u3);
    const __m256i q6 = _mm256_unpacklo_epi32(u5, u7);
    const __m256i q7 = _mm256_unpackhi_epi32(u5, u7);

    r[4] = _mm256_unpacklo_epi64(q4, q6);
    r[5] = _mm256_unpackhi_epi64(q4, q6);
    r[6] = _mm256_unpacklo_epi64(q5, q7);
    r[7] = _mm256_unpackhi_epi64(q5, q7);
}

static inline void groestl_store_tail_x2(const __m256i r[8], uint8_t *dst0, uint8_t *dst1)
{
    const __m256i a0 = _mm256_unpackhi_epi8(r[0], r[1]);
    const __m256i a1 = _mm256_unpackhi_epi8(r[2], r[3]);
    const __m256i a2 = _mm256_unpackhi_epi8(r[4], r[5]);
    const __m256i a3 = _mm256_unpackhi_epi8(r[6], r[7]);

    const __m256i b0 = _mm256_unpacklo_epi16(a0, a1);
    const __m256i b1 = _mm256_unpackhi_epi16(a0, a1);
    const __m256i b2 = _mm256_unpacklo_epi16(a2, a3);
    const __m256i b3 = _mm256_unpackhi_epi16(a2, a3);

    vaes_store_pair128(dst0 +  0, dst1 +  0, _mm256_unpacklo_epi32(b0, b2));
    vaes_store_pair128(dst0 + 16, dst1 + 16, _mm256_unpackhi_epi32(b0, b2));
    vaes_store_pair128(dst0 + 32, dst1 + 32, _mm256_unpacklo_epi32(b1, b3));
    vaes_store_pair128(dst0 + 48, dst1 + 48, _mm256_unpackhi_epi32(b1, b3));
}

static inline void groestl_mix_bytes_x2(__m256i r[8], __m256i zero, __m256i poly)
{
    __m256i t[8], a[8];
    for (int i = 0; i < 8; ++i) {
        t[i] = _mm256_xor_si256(r[i], r[(i + 1) & 7]);
        a[i] = _mm256_xor_si256(r[i], r[(i + 2) & 7]);
    }

    __m256i out[8];
    for (int i = 0; i < 8; ++i) {
        const __m256i c0 = _mm256_xor_si256(_mm256_xor_si256(r[(i + 2) & 7], t[(i + 4) & 7]), t[(i + 6) & 7]);
        const __m256i c1 = _mm256_xor_si256(_mm256_xor_si256(t[i], r[(i + 2) & 7]), a[(i + 5) & 7]);
        const __m256i c2 = _mm256_xor_si256(t[(i + 3) & 7], t[(i + 6) & 7]);
        out[i] = _mm256_xor_si256(c0, gf2_xtime_avx2(_mm256_xor_si256(c1, gf2_xtime_avx2(c2, zero, poly)), zero, poly));
    }

    for (int i = 0; i < 8; ++i) {
        r[i] = out[i];
    }
}

static void groestl_perm_p_x2(__m256i r[8])
{
    const __m256i zero = _mm256_setzero_si256();
    const __m256i poly = _mm256_set1_epi8(0x1B);
    const __m128i base_c128 = _mm_setr_epi8(
        0x00, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70,
        (char)0x80, (char)0x90, (char)0xA0, (char)0xB0,
        (char)0xC0, (char)0xD0, (char)0xE0, (char)0xF0);
    const __m256i base_c = vaes_pack128(base_c128, base_c128);

    const __m256i s0 = vaes_bcast128(GROESTL_SHUF_VAES[0]);
    const __m256i s1 = vaes_bcast128(GROESTL_SHUF_VAES[1]);
    const __m256i s2 = vaes_bcast128(GROESTL_SHUF_VAES[2]);
    const __m256i s3 = vaes_bcast128(GROESTL_SHUF_VAES[3]);
    const __m256i s4 = vaes_bcast128(GROESTL_SHUF_VAES[4]);
    const __m256i s5 = vaes_bcast128(GROESTL_SHUF_VAES[5]);
    const __m256i s6 = vaes_bcast128(GROESTL_SHUF_VAES[6]);
    const __m256i s7 = vaes_bcast128(GROESTL_SHUF_VAES[7]);

    for (int round = 0; round < 14; ++round) {
        r[0] = _mm256_xor_si256(r[0], _mm256_xor_si256(base_c, _mm256_set1_epi8((char)round)));
        r[0] = _mm256_aesenclast_epi128(_mm256_shuffle_epi8(r[0], s0), zero);
        r[1] = _mm256_aesenclast_epi128(_mm256_shuffle_epi8(r[1], s1), zero);
        r[2] = _mm256_aesenclast_epi128(_mm256_shuffle_epi8(r[2], s2), zero);
        r[3] = _mm256_aesenclast_epi128(_mm256_shuffle_epi8(r[3], s3), zero);
        r[4] = _mm256_aesenclast_epi128(_mm256_shuffle_epi8(r[4], s4), zero);
        r[5] = _mm256_aesenclast_epi128(_mm256_shuffle_epi8(r[5], s5), zero);
        r[6] = _mm256_aesenclast_epi128(_mm256_shuffle_epi8(r[6], s6), zero);
        r[7] = _mm256_aesenclast_epi128(_mm256_shuffle_epi8(r[7], s7), zero);
        groestl_mix_bytes_x2(r, zero, poly);
    }
}

static void groestl_perm_q_x2(__m256i r[8])
{
    const __m256i zero = _mm256_setzero_si256();
    const __m256i poly = _mm256_set1_epi8(0x1B);
    const __m256i ff   = _mm256_set1_epi8((char)0xFF);
    const __m128i base_c128 = _mm_setr_epi8(
        (char)0xFF, (char)0xEF, (char)0xDF, (char)0xCF,
        (char)0xBF, (char)0xAF, (char)0x9F, (char)0x8F,
        0x7F, 0x6F, 0x5F, 0x4F, 0x3F, 0x2F, 0x1F, 0x0F);
    const __m256i base_c = vaes_pack128(base_c128, base_c128);

    const __m256i s0 = vaes_bcast128(GROESTL_SHUF_VAES[1]);
    const __m256i s1 = vaes_bcast128(GROESTL_SHUF_VAES[3]);
    const __m256i s2 = vaes_bcast128(GROESTL_SHUF_VAES[5]);
    const __m256i s3 = vaes_bcast128(GROESTL_SHUF_VAES[7]);
    const __m256i s4 = vaes_bcast128(GROESTL_SHUF_VAES[0]);
    const __m256i s5 = vaes_bcast128(GROESTL_SHUF_VAES[2]);
    const __m256i s6 = vaes_bcast128(GROESTL_SHUF_VAES[4]);
    const __m256i s7 = vaes_bcast128(GROESTL_SHUF_VAES[6]);

    for (int round = 0; round < 14; ++round) {
        r[0] = _mm256_xor_si256(r[0], ff);
        r[1] = _mm256_xor_si256(r[1], ff);
        r[2] = _mm256_xor_si256(r[2], ff);
        r[3] = _mm256_xor_si256(r[3], ff);
        r[4] = _mm256_xor_si256(r[4], ff);
        r[5] = _mm256_xor_si256(r[5], ff);
        r[6] = _mm256_xor_si256(r[6], ff);
        r[7] = _mm256_xor_si256(r[7], _mm256_xor_si256(base_c, _mm256_set1_epi8((char)round)));

        r[0] = _mm256_aesenclast_epi128(_mm256_shuffle_epi8(r[0], s0), zero);
        r[1] = _mm256_aesenclast_epi128(_mm256_shuffle_epi8(r[1], s1), zero);
        r[2] = _mm256_aesenclast_epi128(_mm256_shuffle_epi8(r[2], s2), zero);
        r[3] = _mm256_aesenclast_epi128(_mm256_shuffle_epi8(r[3], s3), zero);
        r[4] = _mm256_aesenclast_epi128(_mm256_shuffle_epi8(r[4], s4), zero);
        r[5] = _mm256_aesenclast_epi128(_mm256_shuffle_epi8(r[5], s5), zero);
        r[6] = _mm256_aesenclast_epi128(_mm256_shuffle_epi8(r[6], s6), zero);
        r[7] = _mm256_aesenclast_epi128(_mm256_shuffle_epi8(r[7], s7), zero);
        groestl_mix_bytes_x2(r, zero, poly);
    }
}

static inline void groestl_compress_block_x2(__m256i h[8], const uint8_t *blk0, const uint8_t *blk1)
{
    __m256i m[8], p[8];
    groestl_load_block_x2(blk0, blk1, m);
    for (int i = 0; i < 8; ++i) {
        p[i] = _mm256_xor_si256(h[i], m[i]);
    }
    groestl_perm_p_x2(p);
    groestl_perm_q_x2(m);
    for (int i = 0; i < 8; ++i) {
        h[i] = _mm256_xor_si256(_mm256_xor_si256(h[i], p[i]), m[i]);
    }
}

void xmrig_groestl512_x2_vaes(
    const uint8_t *in0, const uint8_t *in1, size_t size,
    uint8_t *out0, uint8_t *out1)
{
    __m256i h[8];
    for (int i = 0; i < 8; ++i) {
        h[i] = _mm256_setzero_si256();
    }
    const __m128i iv6 = _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2);
    h[6] = vaes_pack128(iv6, iv6);

    uint64_t blocks = 0;
    size_t off = 0;
    while (size - off >= 128) {
        groestl_compress_block_x2(h, in0 + off, in1 + off);
        off += 128;
        ++blocks;
    }

    const size_t rem = size - off;
    uint8_t pad0[256], pad1[256];
    memset(pad0, 0, sizeof(pad0));
    memset(pad1, 0, sizeof(pad1));
    if (rem > 0) {
        memcpy(pad0, in0 + off, rem);
        memcpy(pad1, in1 + off, rem);
    }
    pad0[rem] = 0x80;
    pad1[rem] = 0x80;

    if (rem < 120) {
        ++blocks;
        vaes_store_be64(pad0 + 120, blocks);
        vaes_store_be64(pad1 + 120, blocks);
        groestl_compress_block_x2(h, pad0, pad1);
    } else {
        blocks += 2;
        vaes_store_be64(pad0 + 248, blocks);
        vaes_store_be64(pad1 + 248, blocks);
        groestl_compress_block_x2(h, pad0, pad1);
        groestl_compress_block_x2(h, pad0 + 128, pad1 + 128);
    }

    __m256i p[8];
    for (int i = 0; i < 8; ++i) {
        p[i] = h[i];
    }
    groestl_perm_p_x2(p);
    for (int i = 0; i < 8; ++i) {
        h[i] = _mm256_xor_si256(h[i], p[i]);
    }
    groestl_store_tail_x2(h, out0, out1);
}

/* =========================================================================
 * 4. 2-Way VAES-256 Fugue-512 (dual GF(2^8) Super-Mix + synchronized ring)
 * ========================================================================= */

static const uint32_t FUGUE_IV512_BE_VAES[16] = {
    0x7ea50788U, 0x75af16e6U, 0xdbe4d3c5U, 0x27b09aacU,
    0x17f115d9U, 0x54cceeb6U, 0x0b02e806U, 0xd1ef924aU,
    0xc9e2c6aaU, 0x9813b2ddU, 0x3858e6caU, 0x3f207f43U,
    0xe778ea25U, 0xd6dd1f95U, 0x1dd16edaU, 0x67353ee1U
};

static const uint8_t FUGUE_MOD36_VAES[72] = {
     0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,
    18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,
     0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,
    18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35
};

static inline __m256i fugue_smix_vec_x2_vaes(__m256i x)
{
    const __m256i zero = _mm256_setzero_si256();
    const __m256i poly = _mm256_set1_epi8(0x1b);
    const __m256i inv_sr = _mm256_setr_epi8(
         0, 13, 10,  7,  4,  1, 14, 11,  8,  5,  2, 15, 12,  9,  6,  3,
         0, 13, 10,  7,  4,  1, 14, 11,  8,  5,  2, 15, 12,  9,  6,  3
    );
    __m256i y1 = _mm256_aesenclast_epi128(_mm256_shuffle_epi8(x, inv_sr), zero);
    __m256i y2 = gf2_xtime_avx2(y1, zero, poly);
    __m256i y4 = gf2_xtime_avx2(y2, zero, poly);
    __m256i y7 = _mm256_xor_si256(_mm256_xor_si256(y4, y2), y1);

    const __m256i rot1 = _mm256_setr_epi8(
        1, 2, 3, 0,  5, 6, 7, 4,  9,10,11, 8, 13,14,15,12,
        1, 2, 3, 0,  5, 6, 7, 4,  9,10,11, 8, 13,14,15,12);
    const __m256i rot2 = _mm256_setr_epi8(
        2, 3, 0, 1,  6, 7, 4, 5, 10,11, 8, 9, 14,15,12,13,
        2, 3, 0, 1,  6, 7, 4, 5, 10,11, 8, 9, 14,15,12,13);
    const __m256i rot3 = _mm256_setr_epi8(
        3, 0, 1, 2,  7, 4, 5, 6, 11, 8, 9,10, 15,12,13,14,
        3, 0, 1, 2,  7, 4, 5, 6, 11, 8, 9,10, 15,12,13,14);

    __m256i C = _mm256_xor_si256(
        _mm256_xor_si256(y1, _mm256_shuffle_epi8(y4, rot1)),
        _mm256_xor_si256(_mm256_shuffle_epi8(y7, rot2), _mm256_shuffle_epi8(y1, rot3))
    );

    const __m256i shuf_diag = _mm256_setr_epi8(
         0,  5, 10, 15,  4,  9, 14,  3,  8, 13,  2,  7, 12,  1,  6, 11,
         0,  5, 10, 15,  4,  9, 14,  3,  8, 13,  2,  7, 12,  1,  6, 11
    );
    __m256i C_diag = _mm256_shuffle_epi8(C, shuf_diag);

    const __m256i shuf_y_diag = _mm256_setr_epi8(
        0, 5, 10, 15,  0, 5, 10, 15,  0, 5, 10, 15,  0, 5, 10, 15,
        0, 5, 10, 15,  0, 5, 10, 15,  0, 5, 10, 15,  0, 5, 10, 15
    );
    __m256i c1 = _mm256_xor_si256(y1, _mm256_shuffle_epi32(y1, _MM_SHUFFLE(1, 0, 3, 2)));
    c1 = _mm256_xor_si256(c1, _mm256_shuffle_epi32(c1, _MM_SHUFFLE(2, 3, 0, 1)));
    __m256i s1 = _mm256_xor_si256(c1, _mm256_shuffle_epi8(y1, shuf_y_diag));
    __m256i s2 = gf2_xtime_avx2(s1, zero, poly);
    __m256i s4 = gf2_xtime_avx2(s2, zero, poly);
    __m256i s7 = _mm256_xor_si256(_mm256_xor_si256(s4, s2), s1);

    __m256i s74 = _mm256_unpacklo_epi32(s7, s4);
    __m256i R   = _mm256_unpacklo_epi64(s1, s74);

    return _mm256_xor_si256(C_diag, R);
}

#define FUGUE_S0(off) S0[FUGUE_MOD36_VAES[b + (off)]]
#define FUGUE_S1(off) S1[FUGUE_MOD36_VAES[b + (off)]]

static inline void fugue_smix_at_x2_vaes(uint32_t *S0, uint32_t *S1, unsigned b)
{
    uint32_t t0[4] = { FUGUE_S0(0), FUGUE_S0(1), FUGUE_S0(2), FUGUE_S0(3) };
    uint32_t t1[4] = { FUGUE_S1(0), FUGUE_S1(1), FUGUE_S1(2), FUGUE_S1(3) };
    __m256i v = fugue_smix_vec_x2_vaes(vaes_load_pair128(t0, t1));
    vaes_store_pair128(t0, t1, v);
    FUGUE_S0(0) = t0[0]; FUGUE_S0(1) = t0[1]; FUGUE_S0(2) = t0[2]; FUGUE_S0(3) = t0[3];
    FUGUE_S1(0) = t1[0]; FUGUE_S1(1) = t1[1]; FUGUE_S1(2) = t1[2]; FUGUE_S1(3) = t1[3];
}

static inline void fugue512_round_word_x2_vaes(uint32_t *S0, uint32_t *S1, unsigned *bp, uint32_t q0, uint32_t q1)
{
    unsigned b = *bp;
    FUGUE_S0(22) ^= FUGUE_S0(0); FUGUE_S1(22) ^= FUGUE_S1(0);
    FUGUE_S0(0)   = q0;          FUGUE_S1(0)   = q1;
    FUGUE_S0(8)  ^= q0;          FUGUE_S1(8)  ^= q1;
    FUGUE_S0(1)  ^= FUGUE_S0(24); FUGUE_S1(1) ^= FUGUE_S1(24);
    FUGUE_S0(4)  ^= FUGUE_S0(27); FUGUE_S1(4) ^= FUGUE_S1(27);
    FUGUE_S0(7)  ^= FUGUE_S0(30); FUGUE_S1(7) ^= FUGUE_S1(30);

    for (int sub = 0; sub < 4; ++sub) {
        b = (b >= 3) ? (b - 3) : (b + 33);
        FUGUE_S0(0)  ^= FUGUE_S0(4);  FUGUE_S0(1)  ^= FUGUE_S0(5);  FUGUE_S0(2)  ^= FUGUE_S0(6);
        FUGUE_S0(18) ^= FUGUE_S0(4);  FUGUE_S0(19) ^= FUGUE_S0(5);  FUGUE_S0(20) ^= FUGUE_S0(6);
        FUGUE_S1(0)  ^= FUGUE_S1(4);  FUGUE_S1(1)  ^= FUGUE_S1(5);  FUGUE_S1(2)  ^= FUGUE_S1(6);
        FUGUE_S1(18) ^= FUGUE_S1(4);  FUGUE_S1(19) ^= FUGUE_S1(5);  FUGUE_S1(20) ^= FUGUE_S1(6);
        fugue_smix_at_x2_vaes(S0, S1, b);
    }
    *bp = b;
}

void xmrig_fugue512_x2_vaes(
    const uint8_t *in0, const uint8_t *in1, size_t size,
    uint8_t *out0, uint8_t *out1)
{
    uint32_t S0[36], S1[36];
    memset(S0, 0, 20 * sizeof(uint32_t));
    memset(S1, 0, 20 * sizeof(uint32_t));
    memcpy(S0 + 20, FUGUE_IV512_BE_VAES, 16 * sizeof(uint32_t));
    memcpy(S1 + 20, FUGUE_IV512_BE_VAES, 16 * sizeof(uint32_t));
    unsigned b = 0;

    size_t i = 0;
    for (; i + 4 <= size; i += 4) {
        uint32_t q0, q1;
        memcpy(&q0, in0 + i, 4);
        memcpy(&q1, in1 + i, 4);
        fugue512_round_word_x2_vaes(S0, S1, &b, q0, q1);
    }
    if (i < size) {
        uint8_t tail0[4] = { 0, 0, 0, 0 }, tail1[4] = { 0, 0, 0, 0 };
        memcpy(tail0, in0 + i, size - i);
        memcpy(tail1, in1 + i, size - i);
        uint32_t q0, q1;
        memcpy(&q0, tail0, 4);
        memcpy(&q1, tail1, 4);
        fugue512_round_word_x2_vaes(S0, S1, &b, q0, q1);
    }
    const uint64_t bitlen = (uint64_t)size * 8ULL;
    const uint32_t bhi = vaes_bswap32((uint32_t)(bitlen >> 32));
    const uint32_t blo = vaes_bswap32((uint32_t)(bitlen));
    fugue512_round_word_x2_vaes(S0, S1, &b, bhi, bhi);
    fugue512_round_word_x2_vaes(S0, S1, &b, blo, blo);

    for (int r = 0; r < 32; ++r) {
        b = (b >= 3) ? (b - 3) : (b + 33);
        FUGUE_S0(0)  ^= FUGUE_S0(4);  FUGUE_S0(1)  ^= FUGUE_S0(5);  FUGUE_S0(2)  ^= FUGUE_S0(6);
        FUGUE_S0(18) ^= FUGUE_S0(4);  FUGUE_S0(19) ^= FUGUE_S0(5);  FUGUE_S0(20) ^= FUGUE_S0(6);
        FUGUE_S1(0)  ^= FUGUE_S1(4);  FUGUE_S1(1)  ^= FUGUE_S1(5);  FUGUE_S1(2)  ^= FUGUE_S1(6);
        FUGUE_S1(18) ^= FUGUE_S1(4);  FUGUE_S1(19) ^= FUGUE_S1(5);  FUGUE_S1(20) ^= FUGUE_S1(6);
        fugue_smix_at_x2_vaes(S0, S1, b);
    }

    for (int r = 0; r < 13; ++r) {
        uint32_t a0 = FUGUE_S0(0), a1 = FUGUE_S1(0);
        FUGUE_S0(4) ^= a0; FUGUE_S0(9)  ^= a0; FUGUE_S0(18) ^= a0; FUGUE_S0(27) ^= a0;
        FUGUE_S1(4) ^= a1; FUGUE_S1(9)  ^= a1; FUGUE_S1(18) ^= a1; FUGUE_S1(27) ^= a1;
        b = (b >= 9) ? (b - 9) : (b + 27);
        fugue_smix_at_x2_vaes(S0, S1, b);

        a0 = FUGUE_S0(0); a1 = FUGUE_S1(0);
        FUGUE_S0(4) ^= a0; FUGUE_S0(10) ^= a0; FUGUE_S0(18) ^= a0; FUGUE_S0(27) ^= a0;
        FUGUE_S1(4) ^= a1; FUGUE_S1(10) ^= a1; FUGUE_S1(18) ^= a1; FUGUE_S1(27) ^= a1;
        b = (b >= 9) ? (b - 9) : (b + 27);
        fugue_smix_at_x2_vaes(S0, S1, b);

        a0 = FUGUE_S0(0); a1 = FUGUE_S1(0);
        FUGUE_S0(4) ^= a0; FUGUE_S0(10) ^= a0; FUGUE_S0(19) ^= a0; FUGUE_S0(27) ^= a0;
        FUGUE_S1(4) ^= a1; FUGUE_S1(10) ^= a1; FUGUE_S1(19) ^= a1; FUGUE_S1(27) ^= a1;
        b = (b >= 9) ? (b - 9) : (b + 27);
        fugue_smix_at_x2_vaes(S0, S1, b);

        a0 = FUGUE_S0(0); a1 = FUGUE_S1(0);
        FUGUE_S0(4) ^= a0; FUGUE_S0(10) ^= a0; FUGUE_S0(19) ^= a0; FUGUE_S0(28) ^= a0;
        FUGUE_S1(4) ^= a1; FUGUE_S1(10) ^= a1; FUGUE_S1(19) ^= a1; FUGUE_S1(28) ^= a1;
        b = (b >= 8) ? (b - 8) : (b + 28);
        fugue_smix_at_x2_vaes(S0, S1, b);
    }

    uint32_t a0 = FUGUE_S0(0), a1 = FUGUE_S1(0);
    FUGUE_S0(4) ^= a0; FUGUE_S0(9) ^= a0; FUGUE_S0(18) ^= a0; FUGUE_S0(27) ^= a0;
    FUGUE_S1(4) ^= a1; FUGUE_S1(9) ^= a1; FUGUE_S1(18) ^= a1; FUGUE_S1(27) ^= a1;

    uint32_t out_w0[16] = {
        FUGUE_S0( 1), FUGUE_S0( 2), FUGUE_S0( 3), FUGUE_S0( 4),
        FUGUE_S0( 9), FUGUE_S0(10), FUGUE_S0(11), FUGUE_S0(12),
        FUGUE_S0(18), FUGUE_S0(19), FUGUE_S0(20), FUGUE_S0(21),
        FUGUE_S0(27), FUGUE_S0(28), FUGUE_S0(29), FUGUE_S0(30)
    };
    uint32_t out_w1[16] = {
        FUGUE_S1( 1), FUGUE_S1( 2), FUGUE_S1( 3), FUGUE_S1( 4),
        FUGUE_S1( 9), FUGUE_S1(10), FUGUE_S1(11), FUGUE_S1(12),
        FUGUE_S1(18), FUGUE_S1(19), FUGUE_S1(20), FUGUE_S1(21),
        FUGUE_S1(27), FUGUE_S1(28), FUGUE_S1(29), FUGUE_S1(30)
    };
    memcpy(out0, out_w0, 64);
    memcpy(out1, out_w1, 64);
}

#undef FUGUE_S0
#undef FUGUE_S1

#else

typedef int xmrig_sph_simd_vaes_unused;

#endif /* XMRIG_GHOSTRIDER_VAES */
