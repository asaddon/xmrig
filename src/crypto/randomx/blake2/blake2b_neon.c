/*
 * ARM64 NEON vectorized Blake2b compression for RandomX.
 * Mirrors rx_blake2b_compress_sse41 using standard AArch64 AdvSIMD (NEON).
 */

#if defined(__aarch64__) || defined(_M_ARM64)

#include <stdint.h>
#include <string.h>
#include <arm_neon.h>

#include "crypto/randomx/blake2/blake2.h"

extern const uint64_t blake2b_IV[8];

static const uint8_t blake2b_sigma_neon[12][16] = {
    {  0,  2,  4,  6,  1,  3,  5,  7,  8, 10, 12, 14,  9, 11, 13, 15 },
    { 14,  4,  9, 13, 10,  8, 15,  6,  1,  0, 11,  5, 12,  2,  7,  3 },
    { 11, 12,  5, 15,  8,  0,  2, 13, 10,  3,  7,  9, 14,  6,  1,  4 },
    {  7,  3, 13, 11,  9,  1, 12, 14,  2,  5,  4, 15,  6, 10,  0,  8 },
    {  9,  5,  2, 10,  0,  7,  4, 15, 14, 11,  6,  3,  1, 12,  8, 13 },
    {  2,  6,  0,  8, 12, 10, 11,  3,  4,  7, 15,  1, 13,  5, 14,  9 },
    { 12,  1, 14,  4,  5, 15, 13, 10,  0,  6,  9,  8,  7,  3,  2, 11 },
    { 13,  7, 12,  3, 11, 14,  1,  9,  5, 15,  8,  2,  0,  4,  6, 10 },
    {  6, 14, 11,  0, 15,  9,  3,  8, 12, 13,  1, 10,  2,  7,  4,  5 },
    { 10,  8,  7,  1,  2,  4,  6,  5, 15,  9,  3, 13, 11, 14, 12,  0 },
    {  0,  2,  4,  6,  1,  3,  5,  7,  8, 10, 12, 14,  9, 11, 13, 15 },
    { 14,  4,  9, 13, 10,  8, 15,  6,  1,  0, 11,  5, 12,  2,  7,  3 }
};

static inline uint64x2_t blake2b_rotr32(uint64x2_t x)
{
    return vreinterpretq_u64_u32(vrev64q_u32(vreinterpretq_u32_u64(x)));
}

static inline uint64x2_t blake2b_rotr24(uint64x2_t x, uint8x16_t tbl)
{
    return vreinterpretq_u64_u8(vqtbl1q_u8(vreinterpretq_u8_u64(x), tbl));
}

static inline uint64x2_t blake2b_rotr16(uint64x2_t x, uint8x16_t tbl)
{
    return vreinterpretq_u64_u8(vqtbl1q_u8(vreinterpretq_u8_u64(x), tbl));
}

static inline uint64x2_t blake2b_rotr63(uint64x2_t x)
{
    return vsriq_n_u64(vaddq_u64(x, x), x, 63);
}

static inline uint64x2_t blake2b_pair(uint64_t a, uint64_t b)
{
    uint64_t tmp[2] = { a, b };
    return vld1q_u64(tmp);
}

#define BLAKE2B_G1_NEON(r1l, r2l, r3l, r4l, r1h, r2h, r3h, r4h, b0, b1) do { \
    (r1l) = vaddq_u64(vaddq_u64((r1l), (b0)), (r2l)); \
    (r1h) = vaddq_u64(vaddq_u64((r1h), (b1)), (r2h)); \
    (r4l) = blake2b_rotr32(veorq_u64((r4l), (r1l))); \
    (r4h) = blake2b_rotr32(veorq_u64((r4h), (r1h))); \
    (r3l) = vaddq_u64((r3l), (r4l)); \
    (r3h) = vaddq_u64((r3h), (r4h)); \
    (r2l) = blake2b_rotr24(veorq_u64((r2l), (r3l)), r24); \
    (r2h) = blake2b_rotr24(veorq_u64((r2h), (r3h)), r24); \
} while (0)

#define BLAKE2B_G2_NEON(r1l, r2l, r3l, r4l, r1h, r2h, r3h, r4h, b0, b1) do { \
    (r1l) = vaddq_u64(vaddq_u64((r1l), (b0)), (r2l)); \
    (r1h) = vaddq_u64(vaddq_u64((r1h), (b1)), (r2h)); \
    (r4l) = blake2b_rotr16(veorq_u64((r4l), (r1l)), r16); \
    (r4h) = blake2b_rotr16(veorq_u64((r4h), (r1h)), r16); \
    (r3l) = vaddq_u64((r3l), (r4l)); \
    (r3h) = vaddq_u64((r3h), (r4h)); \
    (r2l) = blake2b_rotr63(veorq_u64((r2l), (r3l))); \
    (r2h) = blake2b_rotr63(veorq_u64((r2h), (r3h))); \
} while (0)

#define BLAKE2B_DIAGONALIZE_NEON(r2l, r3l, r4l, r2h, r3h, r4h) do { \
    uint64x2_t _t0 = vextq_u64((r2l), (r2h), 1); \
    uint64x2_t _t1 = vextq_u64((r2h), (r2l), 1); \
    (r2l) = _t0; (r2h) = _t1; \
    _t0 = (r3l); (r3l) = (r3h); (r3h) = _t0; \
    _t0 = vextq_u64((r4h), (r4l), 1); \
    _t1 = vextq_u64((r4l), (r4h), 1); \
    (r4l) = _t0; (r4h) = _t1; \
} while (0)

#define BLAKE2B_UNDIAGONALIZE_NEON(r2l, r3l, r4l, r2h, r3h, r4h) do { \
    uint64x2_t _t0 = vextq_u64((r2h), (r2l), 1); \
    uint64x2_t _t1 = vextq_u64((r2l), (r2h), 1); \
    (r2l) = _t0; (r2h) = _t1; \
    _t0 = (r3l); (r3l) = (r3h); (r3h) = _t0; \
    _t0 = vextq_u64((r4l), (r4h), 1); \
    _t1 = vextq_u64((r4h), (r4l), 1); \
    (r4l) = _t0; (r4h) = _t1; \
} while (0)

void rx_blake2b_compress_neon(blake2b_state *S, const uint8_t *block)
{
    static const uint8_t R16_TBL[16] = {
        2, 3, 4, 5, 6, 7, 0, 1, 10, 11, 12, 13, 14, 15, 8, 9
    };
    static const uint8_t R24_TBL[16] = {
        3, 4, 5, 6, 7, 0, 1, 2, 11, 12, 13, 14, 15, 8, 9, 10
    };

    const uint8x16_t r16 = vld1q_u8(R16_TBL);
    const uint8x16_t r24 = vld1q_u8(R24_TBL);

    uint64_t m[16];
    memcpy(m, block, sizeof(m));

    uint64x2_t row1l = vld1q_u64(&S->h[0]);
    uint64x2_t row1h = vld1q_u64(&S->h[2]);
    uint64x2_t row2l = vld1q_u64(&S->h[4]);
    uint64x2_t row2h = vld1q_u64(&S->h[6]);
    uint64x2_t row3l = vld1q_u64(&blake2b_IV[0]);
    uint64x2_t row3h = vld1q_u64(&blake2b_IV[2]);
    uint64x2_t row4l = veorq_u64(vld1q_u64(&blake2b_IV[4]), vld1q_u64(&S->t[0]));
    uint64x2_t row4h = veorq_u64(vld1q_u64(&blake2b_IV[6]), vld1q_u64(&S->f[0]));

    for (uint32_t r = 0; r < 12; ++r) {
        const uint8_t *s = blake2b_sigma_neon[r];
        uint64x2_t b0 = blake2b_pair(m[s[0]], m[s[1]]);
        uint64x2_t b1 = blake2b_pair(m[s[2]], m[s[3]]);
        BLAKE2B_G1_NEON(row1l, row2l, row3l, row4l, row1h, row2h, row3h, row4h, b0, b1);

        b0 = blake2b_pair(m[s[4]], m[s[5]]);
        b1 = blake2b_pair(m[s[6]], m[s[7]]);
        BLAKE2B_G2_NEON(row1l, row2l, row3l, row4l, row1h, row2h, row3h, row4h, b0, b1);

        BLAKE2B_DIAGONALIZE_NEON(row2l, row3l, row4l, row2h, row3h, row4h);

        b0 = blake2b_pair(m[s[ 8]], m[s[ 9]]);
        b1 = blake2b_pair(m[s[10]], m[s[11]]);
        BLAKE2B_G1_NEON(row1l, row2l, row3l, row4l, row1h, row2h, row3h, row4h, b0, b1);

        b0 = blake2b_pair(m[s[12]], m[s[13]]);
        b1 = blake2b_pair(m[s[14]], m[s[15]]);
        BLAKE2B_G2_NEON(row1l, row2l, row3l, row4l, row1h, row2h, row3h, row4h, b0, b1);

        BLAKE2B_UNDIAGONALIZE_NEON(row2l, row3l, row4l, row2h, row3h, row4h);
    }

    vst1q_u64(&S->h[0], veorq_u64(vld1q_u64(&S->h[0]), veorq_u64(row1l, row3l)));
    vst1q_u64(&S->h[2], veorq_u64(vld1q_u64(&S->h[2]), veorq_u64(row1h, row3h)));
    vst1q_u64(&S->h[4], veorq_u64(vld1q_u64(&S->h[4]), veorq_u64(row2l, row4l)));
    vst1q_u64(&S->h[6], veorq_u64(vld1q_u64(&S->h[6]), veorq_u64(row2h, row4h)));
}

#else

typedef int xmrig_blake2b_neon_unused;

#endif /* __aarch64__ || _M_ARM64 */
