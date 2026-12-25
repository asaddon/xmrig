/*
 * Hardware-accelerated CryptoNight finalizer hashes:
 * - Groestl-256: fused dual P512+Q512 AES-NI+SSSE3 (x86-64) & ARMv8-AES+NEON (ARM64)
 * - JH-256: 8x128-bit bit-sliced SSE2+SSSE3 (x86-64) & pure NEON (ARM64)
 */

#include "cn_final_simd.h"

#if defined(XMRIG_CN_FINAL_SIMD_X86) || defined(XMRIG_CN_FINAL_SIMD_ARM64)

#include <string.h>

static inline void cn_store_be64(uint8_t *p, uint64_t v)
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

#if defined(XMRIG_CN_FINAL_SIMD_X86) || defined(XMRIG_CN_FINAL_AES_ARM64)
/*
 * Pre-shuffle masks fusing Groestl-256 P512 (bytes 0..7, shifts 0..7) and
 * Q512 (bytes 8..15, shifts 1,3,5,7,0,2,4,6) with inverse AES ShiftRows.
 */
static const uint8_t GROESTL256_PQ_SHUF[8][16] = {
    {  0, 14, 11,  7,  4,  1, 15, 12,  9,  5,  2,  8, 13, 10,  6,  3 },
    {  1,  8, 13,  0,  5,  2,  9, 14, 11,  6,  3, 10, 15, 12,  7,  4 },
    {  2, 10, 15,  1,  6,  3, 11,  8, 13,  7,  4, 12,  9, 14,  0,  5 },
    {  3, 12,  9,  2,  7,  4, 13, 10, 15,  0,  5, 14, 11,  8,  1,  6 },
    {  4, 13, 10,  3,  0,  5, 14, 11,  8,  1,  6, 15, 12,  9,  2,  7 },
    {  5, 15, 12,  4,  1,  6,  8, 13, 10,  2,  7,  9, 14, 11,  3,  0 },
    {  6,  9, 14,  5,  2,  7, 10, 15, 12,  3,  0, 11,  8, 13,  4,  1 },
    {  7, 11,  8,  6,  3,  0, 12,  9, 14,  4,  1, 13, 10, 15,  5,  2 },
};
#endif

#define JH256_C64(x) ( \
    (((uint64_t)(x) >> 56) & 0x00000000000000FFULL) | \
    (((uint64_t)(x) >> 40) & 0x000000000000FF00ULL) | \
    (((uint64_t)(x) >> 24) & 0x0000000000FF0000ULL) | \
    (((uint64_t)(x) >>  8) & 0x00000000FF000000ULL) | \
    (((uint64_t)(x) <<  8) & 0x000000FF00000000ULL) | \
    (((uint64_t)(x) << 24) & 0x0000FF0000000000ULL) | \
    (((uint64_t)(x) << 40) & 0x00FF000000000000ULL) | \
    (((uint64_t)(x) << 56) & 0xFF00000000000000ULL) )

static const uint64_t CN_JH_C[168] = {
    JH256_C64(0x72d5dea2df15f867ULL), JH256_C64(0x7b84150ab7231557ULL), JH256_C64(0x81abd6904d5a87f6ULL), JH256_C64(0x4e9f4fc5c3d12b40ULL),
    JH256_C64(0xea983ae05c45fa9cULL), JH256_C64(0x03c5d29966b2999aULL), JH256_C64(0x660296b4f2bb538aULL), JH256_C64(0xb556141a88dba231ULL),
    JH256_C64(0x03a35a5c9a190edbULL), JH256_C64(0x403fb20a87c14410ULL), JH256_C64(0x1c051980849e951dULL), JH256_C64(0x6f33ebad5ee7cddcULL),
    JH256_C64(0x10ba139202bf6b41ULL), JH256_C64(0xdc786515f7bb27d0ULL), JH256_C64(0x0a2c813937aa7850ULL), JH256_C64(0x3f1abfd2410091d3ULL),
    JH256_C64(0x422d5a0df6cc7e90ULL), JH256_C64(0xdd629f9c92c097ceULL), JH256_C64(0x185ca70bc72b44acULL), JH256_C64(0xd1df65d663c6fc23ULL),
    JH256_C64(0x976e6c039ee0b81aULL), JH256_C64(0x2105457e446ceca8ULL), JH256_C64(0xeef103bb5d8e61faULL), JH256_C64(0xfd9697b294838197ULL),
    JH256_C64(0x4a8e8537db03302fULL), JH256_C64(0x2a678d2dfb9f6a95ULL), JH256_C64(0x8afe7381f8b8696cULL), JH256_C64(0x8ac77246c07f4214ULL),
    JH256_C64(0xc5f4158fbdc75ec4ULL), JH256_C64(0x75446fa78f11bb80ULL), JH256_C64(0x52de75b7aee488bcULL), JH256_C64(0x82b8001e98a6a3f4ULL),
    JH256_C64(0x8ef48f33a9a36315ULL), JH256_C64(0xaa5f5624d5b7f989ULL), JH256_C64(0xb6f1ed207c5ae0fdULL), JH256_C64(0x36cae95a06422c36ULL),
    JH256_C64(0xce2935434efe983dULL), JH256_C64(0x533af974739a4ba7ULL), JH256_C64(0xd0f51f596f4e8186ULL), JH256_C64(0x0e9dad81afd85a9fULL),
    JH256_C64(0xa7050667ee34626aULL), JH256_C64(0x8b0b28be6eb91727ULL), JH256_C64(0x47740726c680103fULL), JH256_C64(0xe0a07e6fc67e487bULL),
    JH256_C64(0x0d550aa54af8a4c0ULL), JH256_C64(0x91e3e79f978ef19eULL), JH256_C64(0x8676728150608dd4ULL), JH256_C64(0x7e9e5a41f3e5b062ULL),
    JH256_C64(0xfc9f1fec4054207aULL), JH256_C64(0xe3e41a00cef4c984ULL), JH256_C64(0x4fd794f59dfa95d8ULL), JH256_C64(0x552e7e1124c354a5ULL),
    JH256_C64(0x5bdf7228bdfe6e28ULL), JH256_C64(0x78f57fe20fa5c4b2ULL), JH256_C64(0x05897cefee49d32eULL), JH256_C64(0x447e9385eb28597fULL),
    JH256_C64(0x705f6937b324314aULL), JH256_C64(0x5e8628f11dd6e465ULL), JH256_C64(0xc71b770451b920e7ULL), JH256_C64(0x74fe43e823d4878aULL),
    JH256_C64(0x7d29e8a3927694f2ULL), JH256_C64(0xddcb7a099b30d9c1ULL), JH256_C64(0x1d1b30fb5bdc1be0ULL), JH256_C64(0xda24494ff29c82bfULL),
    JH256_C64(0xa4e7ba31b470bfffULL), JH256_C64(0x0d324405def8bc48ULL), JH256_C64(0x3baefc3253bbd339ULL), JH256_C64(0x459fc3c1e0298ba0ULL),
    JH256_C64(0xe5c905fdf7ae090fULL), JH256_C64(0x947034124290f134ULL), JH256_C64(0xa271b701e344ed95ULL), JH256_C64(0xe93b8e364f2f984aULL),
    JH256_C64(0x88401d63a06cf615ULL), JH256_C64(0x47c1444b8752afffULL), JH256_C64(0x7ebb4af1e20ac630ULL), JH256_C64(0x4670b6c5cc6e8ce6ULL),
    JH256_C64(0xa4d5a456bd4fca00ULL), JH256_C64(0xda9d844bc83e18aeULL), JH256_C64(0x7357ce453064d1adULL), JH256_C64(0xe8a6ce68145c2567ULL),
    JH256_C64(0xa3da8cf2cb0ee116ULL), JH256_C64(0x33e906589a94999aULL), JH256_C64(0x1f60b220c26f847bULL), JH256_C64(0xd1ceac7fa0d18518ULL),
    JH256_C64(0x32595ba18ddd19d3ULL), JH256_C64(0x509a1cc0aaa5b446ULL), JH256_C64(0x9f3d6367e4046bbaULL), JH256_C64(0xf6ca19ab0b56ee7eULL),
    JH256_C64(0x1fb179eaa9282174ULL), JH256_C64(0xe9bdf7353b3651eeULL), JH256_C64(0x1d57ac5a7550d376ULL), JH256_C64(0x3a46c2fea37d7001ULL),
    JH256_C64(0xf735c1af98a4d842ULL), JH256_C64(0x78edec209e6b6779ULL), JH256_C64(0x41836315ea3adba8ULL), JH256_C64(0xfac33b4d32832c83ULL),
    JH256_C64(0xa7403b1f1c2747f3ULL), JH256_C64(0x5940f034b72d769aULL), JH256_C64(0xe73e4e6cd2214ffdULL), JH256_C64(0xb8fd8d39dc5759efULL),
    JH256_C64(0x8d9b0c492b49ebdaULL), JH256_C64(0x5ba2d74968f3700dULL), JH256_C64(0x7d3baed07a8d5584ULL), JH256_C64(0xf5a5e9f0e4f88e65ULL),
    JH256_C64(0xa0b8a2f436103b53ULL), JH256_C64(0x0ca8079e753eec5aULL), JH256_C64(0x9168949256e8884fULL), JH256_C64(0x5bb05c55f8babc4cULL),
    JH256_C64(0xe3bb3b99f387947bULL), JH256_C64(0x75daf4d6726b1c5dULL), JH256_C64(0x64aeac28dc34b36dULL), JH256_C64(0x6c34a550b828db71ULL),
    JH256_C64(0xf861e2f2108d512aULL), JH256_C64(0xe3db643359dd75fcULL), JH256_C64(0x1cacbcf143ce3fa2ULL), JH256_C64(0x67bbd13c02e843b0ULL),
    JH256_C64(0x330a5bca8829a175ULL), JH256_C64(0x7f34194db416535cULL), JH256_C64(0x923b94c30e794d1eULL), JH256_C64(0x797475d7b6eeaf3fULL),
    JH256_C64(0xeaa8d4f7be1a3921ULL), JH256_C64(0x5cf47e094c232751ULL), JH256_C64(0x26a32453ba323cd2ULL), JH256_C64(0x44a3174a6da6d5adULL),
    JH256_C64(0xb51d3ea6aff2c908ULL), JH256_C64(0x83593d98916b3c56ULL), JH256_C64(0x4cf87ca17286604dULL), JH256_C64(0x46e23ecc086ec7f6ULL),
    JH256_C64(0x2f9833b3b1bc765eULL), JH256_C64(0x2bd666a5efc4e62aULL), JH256_C64(0x06f4b6e8bec1d436ULL), JH256_C64(0x74ee8215bcef2163ULL),
    JH256_C64(0xfdc14e0df453c969ULL), JH256_C64(0xa77d5ac406585826ULL), JH256_C64(0x7ec1141606e0fa16ULL), JH256_C64(0x7e90af3d28639d3fULL),
    JH256_C64(0xd2c9f2e3009bd20cULL), JH256_C64(0x5faace30b7d40c30ULL), JH256_C64(0x742a5116f2e03298ULL), JH256_C64(0x0deb30d8e3cef89aULL),
    JH256_C64(0x4bc59e7bb5f17992ULL), JH256_C64(0xff51e66e048668d3ULL), JH256_C64(0x9b234d57e6966731ULL), JH256_C64(0xcce6a6f3170a7505ULL),
    JH256_C64(0xb17681d913326cceULL), JH256_C64(0x3c175284f805a262ULL), JH256_C64(0xf42bcbb378471547ULL), JH256_C64(0xff46548223936a48ULL),
    JH256_C64(0x38df58074e5e6565ULL), JH256_C64(0xf2fc7c89fc86508eULL), JH256_C64(0x31702e44d00bca86ULL), JH256_C64(0xf04009a23078474eULL),
    JH256_C64(0x65a0ee39d1f73883ULL), JH256_C64(0xf75ee937e42c3abdULL), JH256_C64(0x2197b2260113f86fULL), JH256_C64(0xa344edd1ef9fdee7ULL),
    JH256_C64(0x8ba0df15762592d9ULL), JH256_C64(0x3c85f7f612dc42beULL), JH256_C64(0xd8a7ec7cab27b07eULL), JH256_C64(0x538d7ddaaa3ea8deULL),
    JH256_C64(0xaa25ce93bd0269d8ULL), JH256_C64(0x5af643fd1a7308f9ULL), JH256_C64(0xc05fefda174a19a5ULL), JH256_C64(0x974d66334cfd216aULL),
    JH256_C64(0x35b49831db411570ULL), JH256_C64(0xea1e0fbbedcd549bULL), JH256_C64(0x9ad063a151974072ULL), JH256_C64(0xf6759dbf91476fe2ULL)
};

static const uint8_t CN_JH256_H0[128] = {
    0xeb,0x98,0xa3,0x41,0x2c,0x20,0xd3,0xeb,0x92,0xcd,0xbe,0x7b,0x9c,0xb2,0x45,0xc1,
    0x1c,0x93,0x51,0x91,0x60,0xd4,0xc7,0xfa,0x26,0x00,0x82,0xd6,0x7e,0x50,0x8a,0x03,
    0xa4,0x23,0x9e,0x26,0x77,0x26,0xb9,0x45,0xe0,0xfb,0x1a,0x48,0xd4,0x1a,0x94,0x77,
    0xcd,0xb5,0xab,0x26,0x02,0x6b,0x17,0x7a,0x56,0xf0,0x24,0x42,0x0f,0xff,0x2f,0xa8,
    0x71,0xa3,0x96,0x89,0x7f,0x2e,0x4d,0x75,0x1d,0x14,0x49,0x08,0xf7,0x7d,0xe2,0x62,
    0x27,0x76,0x95,0xf7,0x76,0x24,0x8f,0x94,0x87,0xd5,0xb6,0x57,0x47,0x80,0x29,0x6c,
    0x5c,0x5e,0x27,0x2d,0xac,0x8e,0x0d,0x6c,0x51,0x84,0x50,0xc6,0x57,0x05,0x7a,0x0f,
    0x7b,0xe4,0xd3,0x67,0x70,0x24,0x12,0xea,0x89,0xe3,0xab,0x13,0xd3,0x1c,0xd7,0x69
};

#undef JH256_C64

#ifdef XMRIG_CN_FINAL_SIMD_X86

#include <tmmintrin.h>
#include <wmmintrin.h>

static inline __m128i cn_groestl_gf_mul2(__m128i x)
{
    const __m128i hi = _mm_cmpgt_epi8(_mm_setzero_si128(), x);
    const __m128i sh = _mm_add_epi8(x, x);
    return _mm_xor_si128(sh, _mm_and_si128(hi, _mm_set1_epi8(0x1B)));
}

static inline void cn_groestl_mix_bytes(__m128i r[8])
{
    __m128i t[8], a[8], out[8];
    for (int i = 0; i < 8; ++i) {
        t[i] = _mm_xor_si128(r[i], r[(i + 1) & 7]);
        a[i] = _mm_xor_si128(r[i], r[(i + 2) & 7]);
    }
    for (int i = 0; i < 8; ++i) {
        const __m128i c0 = _mm_xor_si128(_mm_xor_si128(r[(i + 2) & 7], t[(i + 4) & 7]), t[(i + 6) & 7]);
        const __m128i c1 = _mm_xor_si128(_mm_xor_si128(t[i], r[(i + 2) & 7]), a[(i + 5) & 7]);
        const __m128i c2 = _mm_xor_si128(t[(i + 3) & 7], t[(i + 6) & 7]);
        out[i] = _mm_xor_si128(c0, cn_groestl_gf_mul2(_mm_xor_si128(c1, cn_groestl_gf_mul2(c2))));
    }
    for (int i = 0; i < 8; ++i) {
        r[i] = out[i];
    }
}

/* Transpose 8 columns x 8 rows (64 bytes) into low 8 bytes of r[0..7] (high 8 bytes zero). */
static inline void cn_groestl256_load_block(const uint8_t *src, __m128i r[8])
{
    const __m128i c01 = _mm_loadu_si128((const __m128i *)(src +  0));
    const __m128i c23 = _mm_loadu_si128((const __m128i *)(src + 16));
    const __m128i c45 = _mm_loadu_si128((const __m128i *)(src + 32));
    const __m128i c67 = _mm_loadu_si128((const __m128i *)(src + 48));

    const __m128i a0 = _mm_unpacklo_epi8(c01, c23); /* col0,col2 rows 0..7 */
    const __m128i a1 = _mm_unpackhi_epi8(c01, c23); /* col1,col3 rows 0..7 */
    const __m128i a2 = _mm_unpacklo_epi8(c45, c67); /* col4,col6 rows 0..7 */
    const __m128i a3 = _mm_unpackhi_epi8(c45, c67); /* col5,col7 rows 0..7 */

    const __m128i b0 = _mm_unpacklo_epi8(a0, a1); /* cols 0..3 rows 0..3 */
    const __m128i b1 = _mm_unpackhi_epi8(a0, a1); /* cols 0..3 rows 4..7 */
    const __m128i b2 = _mm_unpacklo_epi8(a2, a3); /* cols 4..7 rows 0..3 */
    const __m128i b3 = _mm_unpackhi_epi8(a2, a3); /* cols 4..7 rows 4..7 */

    const __m128i zero = _mm_setzero_si128();
    const __m128i r01 = _mm_unpacklo_epi32(b0, b2);
    const __m128i r23 = _mm_unpackhi_epi32(b0, b2);
    const __m128i r45 = _mm_unpacklo_epi32(b1, b3);
    const __m128i r67 = _mm_unpackhi_epi32(b1, b3);

    r[0] = _mm_unpacklo_epi64(r01, zero);
    r[1] = _mm_unpackhi_epi64(r01, zero);
    r[2] = _mm_unpacklo_epi64(r23, zero);
    r[3] = _mm_unpackhi_epi64(r23, zero);
    r[4] = _mm_unpacklo_epi64(r45, zero);
    r[5] = _mm_unpackhi_epi64(r45, zero);
    r[6] = _mm_unpacklo_epi64(r67, zero);
    r[7] = _mm_unpackhi_epi64(r67, zero);
}

/* Run P512 (low 8 bytes) and Q512 (high 8 bytes) simultaneously for 10 rounds. */
static void cn_groestl256_perm_pq(__m128i r[8])
{
    const __m128i zero   = _mm_setzero_si128();
    const __m128i ff_hi  = _mm_set_epi64x(-1LL, 0LL);
    const __m128i base_p = _mm_setr_epi8(
        0x00, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70,
        (char)0xFF, (char)0xFF, (char)0xFF, (char)0xFF,
        (char)0xFF, (char)0xFF, (char)0xFF, (char)0xFF);
    const __m128i base_q = _mm_setr_epi8(
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        (char)0xFF, (char)0xEF, (char)0xDF, (char)0xCF,
        (char)0xBF, (char)0xAF, (char)0x9F, (char)0x8F);

    const __m128i s0 = _mm_loadu_si128((const __m128i *)GROESTL256_PQ_SHUF[0]);
    const __m128i s1 = _mm_loadu_si128((const __m128i *)GROESTL256_PQ_SHUF[1]);
    const __m128i s2 = _mm_loadu_si128((const __m128i *)GROESTL256_PQ_SHUF[2]);
    const __m128i s3 = _mm_loadu_si128((const __m128i *)GROESTL256_PQ_SHUF[3]);
    const __m128i s4 = _mm_loadu_si128((const __m128i *)GROESTL256_PQ_SHUF[4]);
    const __m128i s5 = _mm_loadu_si128((const __m128i *)GROESTL256_PQ_SHUF[5]);
    const __m128i s6 = _mm_loadu_si128((const __m128i *)GROESTL256_PQ_SHUF[6]);
    const __m128i s7 = _mm_loadu_si128((const __m128i *)GROESTL256_PQ_SHUF[7]);

    for (int round = 0; round < 10; ++round) {
        const __m128i rv = _mm_set1_epi8((char)round);
        const __m128i rv_lo = _mm_andnot_si128(ff_hi, rv);
        const __m128i rv_hi = _mm_and_si128(ff_hi, rv);

        r[0] = _mm_xor_si128(r[0], _mm_xor_si128(base_p, rv_lo));
        r[1] = _mm_xor_si128(r[1], ff_hi);
        r[2] = _mm_xor_si128(r[2], ff_hi);
        r[3] = _mm_xor_si128(r[3], ff_hi);
        r[4] = _mm_xor_si128(r[4], ff_hi);
        r[5] = _mm_xor_si128(r[5], ff_hi);
        r[6] = _mm_xor_si128(r[6], ff_hi);
        r[7] = _mm_xor_si128(r[7], _mm_xor_si128(base_q, rv_hi));

        r[0] = _mm_aesenclast_si128(_mm_shuffle_epi8(r[0], s0), zero);
        r[1] = _mm_aesenclast_si128(_mm_shuffle_epi8(r[1], s1), zero);
        r[2] = _mm_aesenclast_si128(_mm_shuffle_epi8(r[2], s2), zero);
        r[3] = _mm_aesenclast_si128(_mm_shuffle_epi8(r[3], s3), zero);
        r[4] = _mm_aesenclast_si128(_mm_shuffle_epi8(r[4], s4), zero);
        r[5] = _mm_aesenclast_si128(_mm_shuffle_epi8(r[5], s5), zero);
        r[6] = _mm_aesenclast_si128(_mm_shuffle_epi8(r[6], s6), zero);
        r[7] = _mm_aesenclast_si128(_mm_shuffle_epi8(r[7], s7), zero);

        cn_groestl_mix_bytes(r);
    }
}

static inline void cn_groestl256_compress(__m128i h[8], const uint8_t *blk)
{
    __m128i m[8], pq[8];
    cn_groestl256_load_block(blk, m);
    for (int i = 0; i < 8; ++i) {
        pq[i] = _mm_unpacklo_epi64(_mm_xor_si128(h[i], m[i]), m[i]);
    }
    cn_groestl256_perm_pq(pq);
    const __m128i zero = _mm_setzero_si128();
    for (int i = 0; i < 8; ++i) {
        __m128i p_out = _mm_unpacklo_epi64(pq[i], zero);
        __m128i q_out = _mm_unpackhi_epi64(pq[i], zero);
        h[i] = _mm_xor_si128(h[i], _mm_xor_si128(p_out, q_out));
    }
}

void xmrig_groestl256_aesni(const uint8_t *input, size_t len, uint8_t *output)
{
    __m128i h[8];
    const __m128i zero = _mm_setzero_si128();
    for (int i = 0; i < 8; ++i) {
        h[i] = zero;
    }
    /* IV[62] = 0x01 (row 6, col 7) */
    h[6] = _mm_set_epi64x(0LL, 0x0100000000000000LL);

    uint64_t blocks = 0;
    size_t off = 0;
    while (len - off >= 64) {
        cn_groestl256_compress(h, input + off);
        off += 64;
        ++blocks;
    }

    const size_t rem = len - off;
    uint8_t buf[64];
    memset(buf, 0, sizeof(buf));
    if (rem > 0) {
        memcpy(buf, input + off, rem);
    }
    buf[rem] = 0x80;
    if (rem >= 56) {
        cn_groestl256_compress(h, buf);
        ++blocks;
        memset(buf, 0, sizeof(buf));
    }
    ++blocks;
    cn_store_be64(buf + 56, blocks);
    cn_groestl256_compress(h, buf);

    /* Output transformation: H = P512(H) ^ H */
    __m128i pq[8];
    for (int i = 0; i < 8; ++i) {
        pq[i] = h[i];
    }
    cn_groestl256_perm_pq(pq);
    for (int i = 0; i < 8; ++i) {
        h[i] = _mm_xor_si128(h[i], pq[i]);
    }

    /* Extract columns 4..7 (bytes 4..7 of low 64 bits of each row) into 32 column-major bytes */
    const __m128i a0 = _mm_unpacklo_epi8(h[0], h[1]);
    const __m128i a1 = _mm_unpacklo_epi8(h[2], h[3]);
    const __m128i a2 = _mm_unpacklo_epi8(h[4], h[5]);
    const __m128i a3 = _mm_unpacklo_epi8(h[6], h[7]);

    const __m128i b0 = _mm_unpackhi_epi16(a0, a1); /* cols 4..7 rows 0..3 */
    const __m128i b1 = _mm_unpackhi_epi16(a2, a3); /* cols 4..7 rows 4..7 */

    _mm_storeu_si128((__m128i *)(output +  0), _mm_unpacklo_epi32(b0, b1));
    _mm_storeu_si128((__m128i *)(output + 16), _mm_unpackhi_epi32(b0, b1));
}

/* JH-256 SSE2+SSSE3 (exact same 42-round E8 permutation as JH-512) */
#define CN_JH_S_SSE2(x0, x1, x2, x3, cv, ones) do { \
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

#define CN_JH_L_SSE2(x0, x1, x2, x3, x4, x5, x6, x7) do { \
    (x4) = _mm_xor_si128((x4), (x1)); \
    (x5) = _mm_xor_si128((x5), (x2)); \
    (x6) = _mm_xor_si128((x6), _mm_xor_si128((x3), (x0))); \
    (x7) = _mm_xor_si128((x7), (x0)); \
    (x0) = _mm_xor_si128((x0), (x5)); \
    (x1) = _mm_xor_si128((x1), (x6)); \
    (x2) = _mm_xor_si128((x2), _mm_xor_si128((x7), (x4))); \
    (x3) = _mm_xor_si128((x3), (x4)); \
} while (0)

#define CN_JH_WZ_SSE2(x, mask, n) do { \
    __m128i _m = (mask); \
    __m128i _t = _mm_slli_epi64(_mm_and_si128((x), _m), (n)); \
    (x) = _mm_or_si128(_mm_and_si128(_mm_srli_epi64((x), (n)), _m), _t); \
} while (0)

#define CN_JH_W0_SSE2(x) CN_JH_WZ_SSE2(x, m55, 1)
#define CN_JH_W1_SSE2(x) CN_JH_WZ_SSE2(x, m33, 2)
#define CN_JH_W2_SSE2(x) CN_JH_WZ_SSE2(x, m0f, 4)
#define CN_JH_W3_SSE2(x) (x) = _mm_shuffle_epi8((x), shuf_w3)
#define CN_JH_W4_SSE2(x) (x) = _mm_shuffle_epi8((x), shuf_w4)
#define CN_JH_W5_SSE2(x) (x) = _mm_shuffle_epi32((x), _MM_SHUFFLE(2, 3, 0, 1))
#define CN_JH_W6_SSE2(x) (x) = _mm_shuffle_epi32((x), _MM_SHUFFLE(1, 0, 3, 2))

#define CN_JH_ROUND_SSE2(r, wn) do { \
    CN_JH_S_SSE2(h0, h2, h4, h6, _mm_loadu_si128((const __m128i *)(CN_JH_C + (r) * 4)), ones); \
    CN_JH_S_SSE2(h1, h3, h5, h7, _mm_loadu_si128((const __m128i *)(CN_JH_C + (r) * 4 + 2)), ones); \
    CN_JH_L_SSE2(h0, h2, h4, h6, h1, h3, h5, h7); \
    CN_JH_W##wn##_SSE2(h1); \
    CN_JH_W##wn##_SSE2(h3); \
    CN_JH_W##wn##_SSE2(h5); \
    CN_JH_W##wn##_SSE2(h7); \
} while (0)

static void cn_jh_block_sse2(__m128i H[8], const uint8_t *buf)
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
        CN_JH_ROUND_SSE2(r + 0, 0);
        CN_JH_ROUND_SSE2(r + 1, 1);
        CN_JH_ROUND_SSE2(r + 2, 2);
        CN_JH_ROUND_SSE2(r + 3, 3);
        CN_JH_ROUND_SSE2(r + 4, 4);
        CN_JH_ROUND_SSE2(r + 5, 5);
        CN_JH_ROUND_SSE2(r + 6, 6);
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

#undef CN_JH_S_SSE2
#undef CN_JH_L_SSE2
#undef CN_JH_WZ_SSE2
#undef CN_JH_W0_SSE2
#undef CN_JH_W1_SSE2
#undef CN_JH_W2_SSE2
#undef CN_JH_W3_SSE2
#undef CN_JH_W4_SSE2
#undef CN_JH_W5_SSE2
#undef CN_JH_W6_SSE2
#undef CN_JH_ROUND_SSE2

void xmrig_jh256_sse2(const uint8_t *input, size_t len, uint8_t *output)
{
    __m128i H[8];
    for (int i = 0; i < 8; ++i) {
        H[i] = _mm_loadu_si128((const __m128i *)(CN_JH256_H0 + i * 16));
    }

    size_t rem = len;
    const uint8_t *p = input;
    while (rem >= 64) {
        cn_jh_block_sse2(H, p);
        p += 64;
        rem -= 64;
    }

    uint8_t pad[128];
    if (rem == 0) {
        memset(pad, 0, 64);
        pad[0] = 0x80;
        cn_store_be64(pad + 56, (uint64_t)len * 8ULL);
        cn_jh_block_sse2(H, pad);
    } else {
        memset(pad, 0, 128);
        memcpy(pad, p, rem);
        pad[rem] = 0x80;
        cn_store_be64(pad + 120, (uint64_t)len * 8ULL);
        cn_jh_block_sse2(H, pad);
        cn_jh_block_sse2(H, pad + 64);
    }

    _mm_storeu_si128((__m128i *)(output +  0), H[6]);
    _mm_storeu_si128((__m128i *)(output + 16), H[7]);
}

#endif /* XMRIG_CN_FINAL_SIMD_X86 */

#ifdef XMRIG_CN_FINAL_SIMD_ARM64

#include <arm_neon.h>

#define CN_JH_S_NEON(x0, x1, x2, x3, cv) do { \
    uint64x2_t _c = (cv); \
    (x3) = vmvnq_u64_cn(x3); \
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

static inline uint64x2_t vmvnq_u64_cn(uint64x2_t x)
{
    return vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(x)));
}

#define CN_JH_L_NEON(x0, x1, x2, x3, x4, x5, x6, x7) do { \
    (x4) = veorq_u64((x4), (x1)); \
    (x5) = veorq_u64((x5), (x2)); \
    (x6) = veorq_u64((x6), veorq_u64((x3), (x0))); \
    (x7) = veorq_u64((x7), (x0)); \
    (x0) = veorq_u64((x0), (x5)); \
    (x1) = veorq_u64((x1), (x6)); \
    (x2) = veorq_u64((x2), veorq_u64((x7), (x4))); \
    (x3) = veorq_u64((x3), (x4)); \
} while (0)

#define CN_JH_WZ_NEON(x, mask, n) do { \
    uint64x2_t _m = (mask); \
    uint64x2_t _t = vshlq_n_u64(vandq_u64((x), _m), (n)); \
    (x) = vorrq_u64(vandq_u64(vshrq_n_u64((x), (n)), _m), _t); \
} while (0)

#define CN_JH_W0_NEON(x) CN_JH_WZ_NEON(x, m55, 1)
#define CN_JH_W1_NEON(x) CN_JH_WZ_NEON(x, m33, 2)
#define CN_JH_W2_NEON(x) CN_JH_WZ_NEON(x, m0f, 4)
#define CN_JH_W3_NEON(x) (x) = vreinterpretq_u64_u8(vrev16q_u8(vreinterpretq_u8_u64(x)))
#define CN_JH_W4_NEON(x) (x) = vreinterpretq_u64_u16(vrev32q_u16(vreinterpretq_u16_u64(x)))
#define CN_JH_W5_NEON(x) (x) = vreinterpretq_u64_u32(vrev64q_u32(vreinterpretq_u32_u64(x)))
#define CN_JH_W6_NEON(x) (x) = vextq_u64((x), (x), 1)

#define CN_JH_ROUND_NEON(r, wn) do { \
    CN_JH_S_NEON(h0, h2, h4, h6, vld1q_u64(CN_JH_C + (r) * 4)); \
    CN_JH_S_NEON(h1, h3, h5, h7, vld1q_u64(CN_JH_C + (r) * 4 + 2)); \
    CN_JH_L_NEON(h0, h2, h4, h6, h1, h3, h5, h7); \
    CN_JH_W##wn##_NEON(h1); \
    CN_JH_W##wn##_NEON(h3); \
    CN_JH_W##wn##_NEON(h5); \
    CN_JH_W##wn##_NEON(h7); \
} while (0)

static void cn_jh_block_neon(uint64x2_t H[8], const uint8_t *buf)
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

    const uint64x2_t m55 = vreinterpretq_u64_u8(vdupq_n_u8(0x55));
    const uint64x2_t m33 = vreinterpretq_u64_u8(vdupq_n_u8(0x33));
    const uint64x2_t m0f = vreinterpretq_u64_u8(vdupq_n_u8(0x0F));

    for (unsigned r = 0; r < 42; r += 7) {
        CN_JH_ROUND_NEON(r + 0, 0);
        CN_JH_ROUND_NEON(r + 1, 1);
        CN_JH_ROUND_NEON(r + 2, 2);
        CN_JH_ROUND_NEON(r + 3, 3);
        CN_JH_ROUND_NEON(r + 4, 4);
        CN_JH_ROUND_NEON(r + 5, 5);
        CN_JH_ROUND_NEON(r + 6, 6);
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

#undef CN_JH_S_NEON
#undef CN_JH_L_NEON
#undef CN_JH_WZ_NEON
#undef CN_JH_W0_NEON
#undef CN_JH_W1_NEON
#undef CN_JH_W2_NEON
#undef CN_JH_W3_NEON
#undef CN_JH_W4_NEON
#undef CN_JH_W5_NEON
#undef CN_JH_W6_NEON
#undef CN_JH_ROUND_NEON

void xmrig_jh256_neon(const uint8_t *input, size_t len, uint8_t *output)
{
    uint64x2_t H[8];
    for (int i = 0; i < 8; ++i) {
        H[i] = vreinterpretq_u64_u8(vld1q_u8(CN_JH256_H0 + i * 16));
    }

    size_t rem = len;
    const uint8_t *p = input;
    while (rem >= 64) {
        cn_jh_block_neon(H, p);
        p += 64;
        rem -= 64;
    }

    uint8_t pad[128];
    if (rem == 0) {
        memset(pad, 0, 64);
        pad[0] = 0x80;
        cn_store_be64(pad + 56, (uint64_t)len * 8ULL);
        cn_jh_block_neon(H, pad);
    } else {
        memset(pad, 0, 128);
        memcpy(pad, p, rem);
        pad[rem] = 0x80;
        cn_store_be64(pad + 120, (uint64_t)len * 8ULL);
        cn_jh_block_neon(H, pad);
        cn_jh_block_neon(H, pad + 64);
    }

    vst1q_u8(output +  0, vreinterpretq_u8_u64(H[6]));
    vst1q_u8(output + 16, vreinterpretq_u8_u64(H[7]));
}

#ifdef XMRIG_CN_FINAL_AES_ARM64

static inline uint8x16_t cn_groestl_gf_mul2_arm(uint8x16_t x)
{
    const uint8x16_t hi = vreinterpretq_u8_s8(vshrq_n_s8(vreinterpretq_s8_u8(x), 7));
    const uint8x16_t sh = vaddq_u8(x, x);
    return veorq_u8(sh, vandq_u8(hi, vdupq_n_u8(0x1B)));
}

static inline void cn_groestl_mix_bytes_arm(uint8x16_t r[8])
{
    uint8x16_t t[8], a[8], out[8];
    for (int i = 0; i < 8; ++i) {
        t[i] = veorq_u8(r[i], r[(i + 1) & 7]);
        a[i] = veorq_u8(r[i], r[(i + 2) & 7]);
    }
    for (int i = 0; i < 8; ++i) {
        const uint8x16_t c0 = veorq_u8(veorq_u8(r[(i + 2) & 7], t[(i + 4) & 7]), t[(i + 6) & 7]);
        const uint8x16_t c1 = veorq_u8(veorq_u8(t[i], r[(i + 2) & 7]), a[(i + 5) & 7]);
        const uint8x16_t c2 = veorq_u8(t[(i + 3) & 7], t[(i + 6) & 7]);
        out[i] = veorq_u8(c0, cn_groestl_gf_mul2_arm(veorq_u8(c1, cn_groestl_gf_mul2_arm(c2))));
    }
    for (int i = 0; i < 8; ++i) {
        r[i] = out[i];
    }
}

static inline void cn_groestl256_load_block_arm(const uint8_t *src, uint8x16_t r[8])
{
    const uint8x16_t c01 = vld1q_u8(src +  0);
    const uint8x16_t c23 = vld1q_u8(src + 16);
    const uint8x16_t c45 = vld1q_u8(src + 32);
    const uint8x16_t c67 = vld1q_u8(src + 48);

    const uint8x16_t a0 = vzip1q_u8(c01, c23);
    const uint8x16_t a1 = vzip2q_u8(c01, c23);
    const uint8x16_t a2 = vzip1q_u8(c45, c67);
    const uint8x16_t a3 = vzip2q_u8(c45, c67);

    const uint8x16_t b0 = vzip1q_u8(a0, a1);
    const uint8x16_t b1 = vzip2q_u8(a0, a1);
    const uint8x16_t b2 = vzip1q_u8(a2, a3);
    const uint8x16_t b3 = vzip2q_u8(a2, a3);

    const uint64x2_t zero = vdupq_n_u64(0);
    const uint64x2_t r01 = vreinterpretq_u64_u32(vzip1q_u32(vreinterpretq_u32_u8(b0), vreinterpretq_u32_u8(b2)));
    const uint64x2_t r23 = vreinterpretq_u64_u32(vzip2q_u32(vreinterpretq_u32_u8(b0), vreinterpretq_u32_u8(b2)));
    const uint64x2_t r45 = vreinterpretq_u64_u32(vzip1q_u32(vreinterpretq_u32_u8(b1), vreinterpretq_u32_u8(b3)));
    const uint64x2_t r67 = vreinterpretq_u64_u32(vzip2q_u32(vreinterpretq_u32_u8(b1), vreinterpretq_u32_u8(b3)));

    r[0] = vreinterpretq_u8_u64(vzip1q_u64(r01, zero));
    r[1] = vreinterpretq_u8_u64(vzip2q_u64(r01, zero));
    r[2] = vreinterpretq_u8_u64(vzip1q_u64(r23, zero));
    r[3] = vreinterpretq_u8_u64(vzip2q_u64(r23, zero));
    r[4] = vreinterpretq_u8_u64(vzip1q_u64(r45, zero));
    r[5] = vreinterpretq_u8_u64(vzip2q_u64(r45, zero));
    r[6] = vreinterpretq_u8_u64(vzip1q_u64(r67, zero));
    r[7] = vreinterpretq_u8_u64(vzip2q_u64(r67, zero));
}

static void cn_groestl256_perm_pq_arm(uint8x16_t r[8])
{
    static const uint8_t BASE_P[16] = {
        0x00, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70,
        0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF
    };
    static const uint8_t BASE_Q[16] = {
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0xFF, 0xEF, 0xDF, 0xCF, 0xBF, 0xAF, 0x9F, 0x8F
    };
    static const uint8_t FF_HI[16] = {
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF
    };

    const uint8x16_t zero   = vdupq_n_u8(0);
    const uint8x16_t ff_hi  = vld1q_u8(FF_HI);
    const uint8x16_t base_p = vld1q_u8(BASE_P);
    const uint8x16_t base_q = vld1q_u8(BASE_Q);

    const uint8x16_t s0 = vld1q_u8(GROESTL256_PQ_SHUF[0]);
    const uint8x16_t s1 = vld1q_u8(GROESTL256_PQ_SHUF[1]);
    const uint8x16_t s2 = vld1q_u8(GROESTL256_PQ_SHUF[2]);
    const uint8x16_t s3 = vld1q_u8(GROESTL256_PQ_SHUF[3]);
    const uint8x16_t s4 = vld1q_u8(GROESTL256_PQ_SHUF[4]);
    const uint8x16_t s5 = vld1q_u8(GROESTL256_PQ_SHUF[5]);
    const uint8x16_t s6 = vld1q_u8(GROESTL256_PQ_SHUF[6]);
    const uint8x16_t s7 = vld1q_u8(GROESTL256_PQ_SHUF[7]);

    for (int round = 0; round < 10; ++round) {
        const uint8x16_t rv    = vdupq_n_u8((uint8_t)round);
        const uint8x16_t rv_lo = vbicq_u8(rv, ff_hi);
        const uint8x16_t rv_hi = vandq_u8(rv, ff_hi);

        r[0] = veorq_u8(r[0], veorq_u8(base_p, rv_lo));
        r[1] = veorq_u8(r[1], ff_hi);
        r[2] = veorq_u8(r[2], ff_hi);
        r[3] = veorq_u8(r[3], ff_hi);
        r[4] = veorq_u8(r[4], ff_hi);
        r[5] = veorq_u8(r[5], ff_hi);
        r[6] = veorq_u8(r[6], ff_hi);
        r[7] = veorq_u8(r[7], veorq_u8(base_q, rv_hi));

        r[0] = vaeseq_u8(vqtbl1q_u8(r[0], s0), zero);
        r[1] = vaeseq_u8(vqtbl1q_u8(r[1], s1), zero);
        r[2] = vaeseq_u8(vqtbl1q_u8(r[2], s2), zero);
        r[3] = vaeseq_u8(vqtbl1q_u8(r[3], s3), zero);
        r[4] = vaeseq_u8(vqtbl1q_u8(r[4], s4), zero);
        r[5] = vaeseq_u8(vqtbl1q_u8(r[5], s5), zero);
        r[6] = vaeseq_u8(vqtbl1q_u8(r[6], s6), zero);
        r[7] = vaeseq_u8(vqtbl1q_u8(r[7], s7), zero);

        cn_groestl_mix_bytes_arm(r);
    }
}

static inline void cn_groestl256_compress_arm(uint8x16_t h[8], const uint8_t *blk)
{
    uint8x16_t m[8], pq[8];
    cn_groestl256_load_block_arm(blk, m);
    for (int i = 0; i < 8; ++i) {
        pq[i] = vreinterpretq_u8_u64(vzip1q_u64(
            vreinterpretq_u64_u8(veorq_u8(h[i], m[i])),
            vreinterpretq_u64_u8(m[i])));
    }
    cn_groestl256_perm_pq_arm(pq);
    const uint64x2_t zero = vdupq_n_u64(0);
    for (int i = 0; i < 8; ++i) {
        uint8x16_t p_out = vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(pq[i]), zero));
        uint8x16_t q_out = vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(pq[i]), zero));
        h[i] = veorq_u8(h[i], veorq_u8(p_out, q_out));
    }
}

void xmrig_groestl256_arm(const uint8_t *input, size_t len, uint8_t *output)
{
    uint8x16_t h[8];
    const uint8x16_t zero = vdupq_n_u8(0);
    for (int i = 0; i < 8; ++i) {
        h[i] = zero;
    }
    static const uint8_t IV_R6[16] = { 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0 };
    h[6] = vld1q_u8(IV_R6);

    uint64_t blocks = 0;
    size_t off = 0;
    while (len - off >= 64) {
        cn_groestl256_compress_arm(h, input + off);
        off += 64;
        ++blocks;
    }

    const size_t rem = len - off;
    uint8_t buf[64];
    memset(buf, 0, sizeof(buf));
    if (rem > 0) {
        memcpy(buf, input + off, rem);
    }
    buf[rem] = 0x80;
    if (rem >= 56) {
        cn_groestl256_compress_arm(h, buf);
        ++blocks;
        memset(buf, 0, sizeof(buf));
    }
    ++blocks;
    cn_store_be64(buf + 56, blocks);
    cn_groestl256_compress_arm(h, buf);

    uint8x16_t pq[8];
    for (int i = 0; i < 8; ++i) {
        pq[i] = h[i];
    }
    cn_groestl256_perm_pq_arm(pq);
    for (int i = 0; i < 8; ++i) {
        h[i] = veorq_u8(h[i], pq[i]);
    }

    const uint8x16_t a0 = vzip1q_u8(h[0], h[1]);
    const uint8x16_t a1 = vzip1q_u8(h[2], h[3]);
    const uint8x16_t a2 = vzip1q_u8(h[4], h[5]);
    const uint8x16_t a3 = vzip1q_u8(h[6], h[7]);

    const uint16x8_t b0 = vzip2q_u16(vreinterpretq_u16_u8(a0), vreinterpretq_u16_u8(a1));
    const uint16x8_t b1 = vzip2q_u16(vreinterpretq_u16_u8(a2), vreinterpretq_u16_u8(a3));

    vst1q_u8(output +  0, vreinterpretq_u8_u32(vzip1q_u32(vreinterpretq_u32_u16(b0), vreinterpretq_u32_u16(b1))));
    vst1q_u8(output + 16, vreinterpretq_u8_u32(vzip2q_u32(vreinterpretq_u32_u16(b0), vreinterpretq_u32_u16(b1))));
}

#endif /* XMRIG_CN_FINAL_AES_ARM64 */

#endif /* XMRIG_CN_FINAL_SIMD_ARM64 */

#else

typedef int xmrig_cn_final_simd_unused;

#endif
