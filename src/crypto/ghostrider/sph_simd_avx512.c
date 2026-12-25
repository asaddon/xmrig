/*
 * Multi-way AVX-512 + VAES-512 SIMD hash kernels for GhostRider and Flex
 * targeting AMD Zen 4 / Zen 5 CPUs:
 * - 8-way AVX-512: Keccak-512 (0x01 & Flex 0x06), Flex Keccak-256 (0x06),
 *                  Blake-512, BMW-512, Skein-512, Shabal-512 (AVX-512VL)
 * - 4-way VAES-512: ECHO-512, SHAvite-3-512, Groestl-512, Fugue-512
 * - 4-way AVX-512:  JH-512, CubeHash-512, Luffa-512, Hamsi-512, SIMD-512
 */

#include "sph_simd_avx512.h"

#ifdef XMRIG_GHOSTRIDER_AVX512

#include <string.h>
#include <immintrin.h>

#include "sph_hamsi_t4.h"
#include "sph_simd_x86.h"

static inline uint32_t load_le32_512(const uint8_t *p)
{
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint64_t load_le64_512(const uint8_t *p)
{
    uint64_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint64_t load_be64_512(const uint8_t *p)
{
    return ((uint64_t)p[0] << 56) | ((uint64_t)p[1] << 48)
         | ((uint64_t)p[2] << 40) | ((uint64_t)p[3] << 32)
         | ((uint64_t)p[4] << 24) | ((uint64_t)p[5] << 16)
         | ((uint64_t)p[6] <<  8) |  (uint64_t)p[7];
}

static inline void store_be64_512(uint8_t *p, uint64_t v)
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

static inline void store_le64_512(uint8_t *p, uint64_t v)
{
    memcpy(p, &v, sizeof(v));
}

static inline uint32_t bswap32_512(uint32_t x)
{
    return ((x & 0x000000FFU) << 24)
         | ((x & 0x0000FF00U) <<  8)
         | ((x & 0x00FF0000U) >>  8)
         | ((x & 0xFF000000U) >> 24);
}

static inline __m512i zmm_pack4_128(__m128i v0, __m128i v1, __m128i v2, __m128i v3)
{
    __m512i z = _mm512_castsi128_si512(v0);
    z = _mm512_inserti32x4(z, v1, 1);
    z = _mm512_inserti32x4(z, v2, 2);
    z = _mm512_inserti32x4(z, v3, 3);
    return z;
}

static inline __m512i zmm_bcast128(const void *p)
{
    return _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)p));
}

static inline __m512i zmm_load4_128(const void *p0, const void *p1, const void *p2, const void *p3)
{
    return zmm_pack4_128(
        _mm_loadu_si128((const __m128i *)p0),
        _mm_loadu_si128((const __m128i *)p1),
        _mm_loadu_si128((const __m128i *)p2),
        _mm_loadu_si128((const __m128i *)p3));
}

static inline void zmm_store4_128(void *p0, void *p1, void *p2, void *p3, __m512i z)
{
    _mm_storeu_si128((__m128i *)p0, _mm512_castsi512_si128(z));
    _mm_storeu_si128((__m128i *)p1, _mm512_extracti32x4_epi32(z, 1));
    _mm_storeu_si128((__m128i *)p2, _mm512_extracti32x4_epi32(z, 2));
    _mm_storeu_si128((__m128i *)p3, _mm512_extracti32x4_epi32(z, 3));
}

static inline __m512i zmm_gf2_xtime(__m512i v, __m512i poly)
{
    const __mmask64 m = _mm512_movepi8_mask(v);
    const __m512i v2  = _mm512_add_epi8(v, v);
    return _mm512_xor_si512(v2, _mm512_maskz_mov_epi8(m, poly));
}

/* =========================================================================
 * 1. 8-Way AVX-512 Keccak-f1600 (native vprolq + vpternlogq)
 * ========================================================================= */

static const uint64_t KECCAK_RC_X8[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL, 0x8000000080008000ULL,
    0x000000000000808bULL, 0x0000000080000001ULL, 0x8000000080008081ULL, 0x8000000000008009ULL,
    0x000000000000008aULL, 0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
    0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL, 0x8000000000008003ULL,
    0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800aULL, 0x800000008000000aULL,
    0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL
};

#define ROL64_512(x, n)      _mm512_rol_epi64((x), (n))
#define XOR_512(a, b)        _mm512_xor_si512((a), (b))
#define XOR3_512(a, b, c)    _mm512_ternarylogic_epi64((a), (b), (c), 0x96)
#define CHI_512(a, b, c)     _mm512_ternarylogic_epi64((a), (b), (c), 0xD2)

static void keccak_f1600_x8_avx512(__m512i st[25])
{
    __m512i Aba = st[ 0], Abe = st[ 1], Abi = st[ 2], Abo = st[ 3], Abu = st[ 4];
    __m512i Aga = st[ 5], Age = st[ 6], Agi = st[ 7], Ago = st[ 8], Agu = st[ 9];
    __m512i Aka = st[10], Ake = st[11], Aki = st[12], Ako = st[13], Aku = st[14];
    __m512i Ama = st[15], Ame = st[16], Ami = st[17], Amo = st[18], Amu = st[19];
    __m512i Asa = st[20], Ase = st[21], Asi = st[22], Aso = st[23], Asu = st[24];

    for (int round = 0; round < 24; round += 2) {
        __m512i BCa = XOR3_512(XOR3_512(Aba, Aga, Aka), Ama, Asa);
        __m512i BCe = XOR3_512(XOR3_512(Abe, Age, Ake), Ame, Ase);
        __m512i BCi = XOR3_512(XOR3_512(Abi, Agi, Aki), Ami, Asi);
        __m512i BCo = XOR3_512(XOR3_512(Abo, Ago, Ako), Amo, Aso);
        __m512i BCu = XOR3_512(XOR3_512(Abu, Agu, Aku), Amu, Asu);

        __m512i Da = XOR_512(BCu, ROL64_512(BCe, 1));
        __m512i De = XOR_512(BCa, ROL64_512(BCi, 1));
        __m512i Di = XOR_512(BCe, ROL64_512(BCo, 1));
        __m512i Do = XOR_512(BCi, ROL64_512(BCu, 1));
        __m512i Du = XOR_512(BCo, ROL64_512(BCa, 1));

        Aba = XOR_512(Aba, Da); BCa = Aba;
        Age = XOR_512(Age, De); BCe = ROL64_512(Age, 44);
        Aki = XOR_512(Aki, Di); BCi = ROL64_512(Aki, 43);
        Amo = XOR_512(Amo, Do); BCo = ROL64_512(Amo, 21);
        Asu = XOR_512(Asu, Du); BCu = ROL64_512(Asu, 14);
        __m512i Eba = XOR_512(CHI_512(BCa, BCe, BCi), _mm512_set1_epi64((long long)KECCAK_RC_X8[round]));
        __m512i Ebe = CHI_512(BCe, BCi, BCo);
        __m512i Ebi = CHI_512(BCi, BCo, BCu);
        __m512i Ebo = CHI_512(BCo, BCu, BCa);
        __m512i Ebu = CHI_512(BCu, BCa, BCe);

        Abo = XOR_512(Abo, Do); BCa = ROL64_512(Abo, 28);
        Agu = XOR_512(Agu, Du); BCe = ROL64_512(Agu, 20);
        Aka = XOR_512(Aka, Da); BCi = ROL64_512(Aka,  3);
        Ame = XOR_512(Ame, De); BCo = ROL64_512(Ame, 45);
        Asi = XOR_512(Asi, Di); BCu = ROL64_512(Asi, 61);
        __m512i Ega = CHI_512(BCa, BCe, BCi);
        __m512i Ege = CHI_512(BCe, BCi, BCo);
        __m512i Egi = CHI_512(BCi, BCo, BCu);
        __m512i Ego = CHI_512(BCo, BCu, BCa);
        __m512i Egu = CHI_512(BCu, BCa, BCe);

        Abe = XOR_512(Abe, De); BCa = ROL64_512(Abe,  1);
        Agi = XOR_512(Agi, Di); BCe = ROL64_512(Agi,  6);
        Ako = XOR_512(Ako, Do); BCi = ROL64_512(Ako, 25);
        Amu = XOR_512(Amu, Du); BCo = ROL64_512(Amu,  8);
        Asa = XOR_512(Asa, Da); BCu = ROL64_512(Asa, 18);
        __m512i Eka = CHI_512(BCa, BCe, BCi);
        __m512i Eke = CHI_512(BCe, BCi, BCo);
        __m512i Eki = CHI_512(BCi, BCo, BCu);
        __m512i Eko = CHI_512(BCo, BCu, BCa);
        __m512i Eku = CHI_512(BCu, BCa, BCe);

        Abu = XOR_512(Abu, Du); BCa = ROL64_512(Abu, 27);
        Aga = XOR_512(Aga, Da); BCe = ROL64_512(Aga, 36);
        Ake = XOR_512(Ake, De); BCi = ROL64_512(Ake, 10);
        Ami = XOR_512(Ami, Di); BCo = ROL64_512(Ami, 15);
        Aso = XOR_512(Aso, Do); BCu = ROL64_512(Aso, 56);
        __m512i Ema = CHI_512(BCa, BCe, BCi);
        __m512i Eme = CHI_512(BCe, BCi, BCo);
        __m512i Emi = CHI_512(BCi, BCo, BCu);
        __m512i Emo = CHI_512(BCo, BCu, BCa);
        __m512i Emu = CHI_512(BCu, BCa, BCe);

        Abi = XOR_512(Abi, Di); BCa = ROL64_512(Abi, 62);
        Ago = XOR_512(Ago, Do); BCe = ROL64_512(Ago, 55);
        Aku = XOR_512(Aku, Du); BCi = ROL64_512(Aku, 39);
        Ama = XOR_512(Ama, Da); BCo = ROL64_512(Ama, 41);
        Ase = XOR_512(Ase, De); BCu = ROL64_512(Ase,  2);
        __m512i Esa = CHI_512(BCa, BCe, BCi);
        __m512i Ese = CHI_512(BCe, BCi, BCo);
        __m512i Esi = CHI_512(BCi, BCo, BCu);
        __m512i Eso = CHI_512(BCo, BCu, BCa);
        __m512i Esu = CHI_512(BCu, BCa, BCe);

        BCa = XOR3_512(XOR3_512(Eba, Ega, Eka), Ema, Esa);
        BCe = XOR3_512(XOR3_512(Ebe, Ege, Eke), Eme, Ese);
        BCi = XOR3_512(XOR3_512(Ebi, Egi, Eki), Emi, Esi);
        BCo = XOR3_512(XOR3_512(Ebo, Ego, Eko), Emo, Eso);
        BCu = XOR3_512(XOR3_512(Ebu, Egu, Eku), Emu, Esu);

        Da = XOR_512(BCu, ROL64_512(BCe, 1));
        De = XOR_512(BCa, ROL64_512(BCi, 1));
        Di = XOR_512(BCe, ROL64_512(BCo, 1));
        Do = XOR_512(BCi, ROL64_512(BCu, 1));
        Du = XOR_512(BCo, ROL64_512(BCa, 1));

        Eba = XOR_512(Eba, Da); BCa = Eba;
        Ege = XOR_512(Ege, De); BCe = ROL64_512(Ege, 44);
        Eki = XOR_512(Eki, Di); BCi = ROL64_512(Eki, 43);
        Emo = XOR_512(Emo, Do); BCo = ROL64_512(Emo, 21);
        Esu = XOR_512(Esu, Du); BCu = ROL64_512(Esu, 14);
        Aba = XOR_512(CHI_512(BCa, BCe, BCi), _mm512_set1_epi64((long long)KECCAK_RC_X8[round + 1]));
        Abe = CHI_512(BCe, BCi, BCo);
        Abi = CHI_512(BCi, BCo, BCu);
        Abo = CHI_512(BCo, BCu, BCa);
        Abu = CHI_512(BCu, BCa, BCe);

        Ebo = XOR_512(Ebo, Do); BCa = ROL64_512(Ebo, 28);
        Egu = XOR_512(Egu, Du); BCe = ROL64_512(Egu, 20);
        Eka = XOR_512(Eka, Da); BCi = ROL64_512(Eka,  3);
        Eme = XOR_512(Eme, De); BCo = ROL64_512(Eme, 45);
        Esi = XOR_512(Esi, Di); BCu = ROL64_512(Esi, 61);
        Aga = CHI_512(BCa, BCe, BCi);
        Age = CHI_512(BCe, BCi, BCo);
        Agi = CHI_512(BCi, BCo, BCu);
        Ago = CHI_512(BCo, BCu, BCa);
        Agu = CHI_512(BCu, BCa, BCe);

        Ebe = XOR_512(Ebe, De); BCa = ROL64_512(Ebe,  1);
        Egi = XOR_512(Egi, Di); BCe = ROL64_512(Egi,  6);
        Eko = XOR_512(Eko, Do); BCi = ROL64_512(Eko, 25);
        Emu = XOR_512(Emu, Du); BCo = ROL64_512(Emu,  8);
        Esa = XOR_512(Esa, Da); BCu = ROL64_512(Esa, 18);
        Aka = CHI_512(BCa, BCe, BCi);
        Ake = CHI_512(BCe, BCi, BCo);
        Aki = CHI_512(BCi, BCo, BCu);
        Ako = CHI_512(BCo, BCu, BCa);
        Aku = CHI_512(BCu, BCa, BCe);

        Ebu = XOR_512(Ebu, Du); BCa = ROL64_512(Ebu, 27);
        Ega = XOR_512(Ega, Da); BCe = ROL64_512(Ega, 36);
        Eke = XOR_512(Eke, De); BCi = ROL64_512(Eke, 10);
        Emi = XOR_512(Emi, Di); BCo = ROL64_512(Emi, 15);
        Eso = XOR_512(Eso, Do); BCu = ROL64_512(Eso, 56);
        Ama = CHI_512(BCa, BCe, BCi);
        Ame = CHI_512(BCe, BCi, BCo);
        Ami = CHI_512(BCi, BCo, BCu);
        Amo = CHI_512(BCo, BCu, BCa);
        Amu = CHI_512(BCu, BCa, BCe);

        Ebi = XOR_512(Ebi, Di); BCa = ROL64_512(Ebi, 62);
        Ego = XOR_512(Ego, Do); BCe = ROL64_512(Ego, 55);
        Eku = XOR_512(Eku, Du); BCi = ROL64_512(Eku, 39);
        Ema = XOR_512(Ema, Da); BCo = ROL64_512(Ema, 41);
        Ese = XOR_512(Ese, De); BCu = ROL64_512(Ese,  2);
        Asa = CHI_512(BCa, BCe, BCi);
        Ase = CHI_512(BCe, BCi, BCo);
        Asi = CHI_512(BCi, BCo, BCu);
        Aso = CHI_512(BCo, BCu, BCa);
        Asu = CHI_512(BCu, BCa, BCe);
    }

    st[ 0] = Aba; st[ 1] = Abe; st[ 2] = Abi; st[ 3] = Abo; st[ 4] = Abu;
    st[ 5] = Aga; st[ 6] = Age; st[ 7] = Agi; st[ 8] = Ago; st[ 9] = Agu;
    st[10] = Aka; st[11] = Ake; st[12] = Aki; st[13] = Ako; st[14] = Aku;
    st[15] = Ama; st[16] = Ame; st[17] = Ami; st[18] = Amo; st[19] = Amu;
    st[20] = Asa; st[21] = Ase; st[22] = Asi; st[23] = Aso; st[24] = Asu;
}

#undef ROL64_512
#undef XOR_512
#undef XOR3_512
#undef CHI_512

static inline void keccak_absorb_block_x8(__m512i st[25], const uint8_t *const b[8], size_t rate_lanes)
{
    for (size_t i = 0; i < rate_lanes; ++i) {
        const size_t off = i * 8;
        __m512i v = _mm512_set_epi64(
            (long long)load_le64_512(b[7] + off),
            (long long)load_le64_512(b[6] + off),
            (long long)load_le64_512(b[5] + off),
            (long long)load_le64_512(b[4] + off),
            (long long)load_le64_512(b[3] + off),
            (long long)load_le64_512(b[2] + off),
            (long long)load_le64_512(b[1] + off),
            (long long)load_le64_512(b[0] + off));
        st[i] = _mm512_xor_si512(st[i], v);
    }
    keccak_f1600_x8_avx512(st);
}

static void keccak_x8_common(
    const uint8_t *const in[8], size_t size, uint8_t *const out[8],
    size_t rate_bytes, size_t out_lanes, uint8_t domain_byte)
{
    const size_t rate_lanes = rate_bytes / 8;
    __m512i st[25];
    const __m512i zero = _mm512_setzero_si512();
    for (int i = 0; i < 25; ++i) {
        st[i] = zero;
    }

    size_t off = 0;
    while (size - off >= rate_bytes) {
        const uint8_t *ptrs[8] = {
            in[0] + off, in[1] + off, in[2] + off, in[3] + off,
            in[4] + off, in[5] + off, in[6] + off, in[7] + off
        };
        keccak_absorb_block_x8(st, ptrs, rate_lanes);
        off += rate_bytes;
    }

    const size_t rem = size - off;
    uint8_t blk[8][136];
    const uint8_t *bptrs[8];
    for (int k = 0; k < 8; ++k) {
        memset(blk[k], 0, rate_bytes);
        if (rem > 0) {
            memcpy(blk[k], in[k] + off, rem);
        }
        blk[k][rem] = domain_byte;
        blk[k][rate_bytes - 1] |= 0x80;
        bptrs[k] = blk[k];
    }
    keccak_absorb_block_x8(st, bptrs, rate_lanes);

    for (size_t i = 0; i < out_lanes; ++i) {
        uint64_t lanes[8];
        _mm512_storeu_si512(lanes, st[i]);
        for (int k = 0; k < 8; ++k) {
            memcpy(out[k] + i * 8, &lanes[k], 8);
        }
    }
}

void xmrig_keccak512_x8_avx512(const uint8_t *const in[8], size_t size, uint8_t *const out[8])
{
    keccak_x8_common(in, size, out, 72, 8, 0x01);
}

void xmrig_flex_keccak512_x8_avx512(const uint8_t *const in[8], size_t size, uint8_t *const out[8])
{
    keccak_x8_common(in, size, out, 72, 8, 0x06);
}

void xmrig_flex_keccak256_x8_avx512(const uint8_t *const in[8], size_t size, uint8_t *const out[8])
{
    keccak_x8_common(in, size, out, 136, 4, 0x06);
}

/* =========================================================================
 * 2. 8-Way AVX-512 Blake-512 (native vprorq)
 * ========================================================================= */

static const uint64_t BLAKE_IV512_512[8] = {
    0x6A09E667F3BCC908ULL, 0xBB67AE8584CAA73BULL,
    0x3C6EF372FE94F82BULL, 0xA54FF53A5F1D36F1ULL,
    0x510E527FADE682D1ULL, 0x9B05688C2B3E6C1FULL,
    0x1F83D9ABFB41BD6BULL, 0x5BE0CD19137E2179ULL
};

static const uint64_t BLAKE_C512_512[16] = {
    0x243F6A8885A308D3ULL, 0x13198A2E03707344ULL,
    0xA4093822299F31D0ULL, 0x082EFA98EC4E6C89ULL,
    0x452821E638D01377ULL, 0xBE5466CF34E90C6CULL,
    0xC0AC29B7C97C50DDULL, 0x3F84D5B5B5470917ULL,
    0x9216D5D98979FB1BULL, 0xD1310BA698DFB5ACULL,
    0x2FFD72DBD01ADFB7ULL, 0xB8E1AFED6A267E96ULL,
    0xBA7C9045F12C7F99ULL, 0x24A19947B3916CF7ULL,
    0x0801F2E2858EFC16ULL, 0x636920D871574E69ULL
};

static const uint8_t BLAKE_SIGMA_512[16][16] = {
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

#define BLAKE_G_512(a, b, c, d, i0, i1) do { \
    __m512i _mc0 = _mm512_xor_si512(M[i0], _mm512_set1_epi64((long long)BLAKE_C512_512[i1])); \
    (a) = _mm512_add_epi64(_mm512_add_epi64((a), (b)), _mc0); \
    (d) = _mm512_ror_epi64(_mm512_xor_si512((d), (a)), 32); \
    (c) = _mm512_add_epi64((c), (d)); \
    (b) = _mm512_ror_epi64(_mm512_xor_si512((b), (c)), 25); \
    __m512i _mc1 = _mm512_xor_si512(M[i1], _mm512_set1_epi64((long long)BLAKE_C512_512[i0])); \
    (a) = _mm512_add_epi64(_mm512_add_epi64((a), (b)), _mc1); \
    (d) = _mm512_ror_epi64(_mm512_xor_si512((d), (a)), 16); \
    (c) = _mm512_add_epi64((c), (d)); \
    (b) = _mm512_ror_epi64(_mm512_xor_si512((b), (c)), 11); \
} while (0)

static void blake512_compress_x8_avx512(__m512i H[8], const uint8_t *const b[8], uint64_t t0, uint64_t t1)
{
    __m512i M[16];
    for (int i = 0; i < 16; ++i) {
        const size_t off = (size_t)i * 8;
        M[i] = _mm512_set_epi64(
            (long long)load_be64_512(b[7] + off),
            (long long)load_be64_512(b[6] + off),
            (long long)load_be64_512(b[5] + off),
            (long long)load_be64_512(b[4] + off),
            (long long)load_be64_512(b[3] + off),
            (long long)load_be64_512(b[2] + off),
            (long long)load_be64_512(b[1] + off),
            (long long)load_be64_512(b[0] + off));
    }

    __m512i v0  = H[0], v1  = H[1], v2  = H[2], v3  = H[3];
    __m512i v4  = H[4], v5  = H[5], v6  = H[6], v7  = H[7];
    __m512i v8  = _mm512_set1_epi64((long long)BLAKE_C512_512[0]);
    __m512i v9  = _mm512_set1_epi64((long long)BLAKE_C512_512[1]);
    __m512i v10 = _mm512_set1_epi64((long long)BLAKE_C512_512[2]);
    __m512i v11 = _mm512_set1_epi64((long long)BLAKE_C512_512[3]);
    __m512i v12 = _mm512_set1_epi64((long long)(t0 ^ BLAKE_C512_512[4]));
    __m512i v13 = _mm512_set1_epi64((long long)(t0 ^ BLAKE_C512_512[5]));
    __m512i v14 = _mm512_set1_epi64((long long)(t1 ^ BLAKE_C512_512[6]));
    __m512i v15 = _mm512_set1_epi64((long long)(t1 ^ BLAKE_C512_512[7]));

    for (int r = 0; r < 16; ++r) {
        const uint8_t *s = BLAKE_SIGMA_512[r];
        BLAKE_G_512(v0, v4, v8,  v12, s[ 0], s[ 1]);
        BLAKE_G_512(v1, v5, v9,  v13, s[ 2], s[ 3]);
        BLAKE_G_512(v2, v6, v10, v14, s[ 4], s[ 5]);
        BLAKE_G_512(v3, v7, v11, v15, s[ 6], s[ 7]);
        BLAKE_G_512(v0, v5, v10, v15, s[ 8], s[ 9]);
        BLAKE_G_512(v1, v6, v11, v12, s[10], s[11]);
        BLAKE_G_512(v2, v7, v8,  v13, s[12], s[13]);
        BLAKE_G_512(v3, v4, v9,  v14, s[14], s[15]);
    }

    H[0] = _mm512_ternarylogic_epi64(H[0], v0, v8,  0x96);
    H[1] = _mm512_ternarylogic_epi64(H[1], v1, v9,  0x96);
    H[2] = _mm512_ternarylogic_epi64(H[2], v2, v10, 0x96);
    H[3] = _mm512_ternarylogic_epi64(H[3], v3, v11, 0x96);
    H[4] = _mm512_ternarylogic_epi64(H[4], v4, v12, 0x96);
    H[5] = _mm512_ternarylogic_epi64(H[5], v5, v13, 0x96);
    H[6] = _mm512_ternarylogic_epi64(H[6], v6, v14, 0x96);
    H[7] = _mm512_ternarylogic_epi64(H[7], v7, v15, 0x96);
}

#undef BLAKE_G_512

void xmrig_blake512_x8_avx512(const uint8_t *const in[8], size_t size, uint8_t *const out[8])
{
    __m512i H[8];
    for (int i = 0; i < 8; ++i) {
        H[i] = _mm512_set1_epi64((long long)BLAKE_IV512_512[i]);
    }

    size_t off = 0;
    uint64_t t0 = 0, t1 = 0;
    while (size - off >= 128) {
        t0 += 1024;
        if (t0 < 1024) {
            ++t1;
        }
        const uint8_t *ptrs[8] = {
            in[0] + off, in[1] + off, in[2] + off, in[3] + off,
            in[4] + off, in[5] + off, in[6] + off, in[7] + off
        };
        blake512_compress_x8_avx512(H, ptrs, t0, t1);
        off += 128;
    }

    const size_t rem = size - off;
    const uint64_t total_bits = (uint64_t)size * 8ULL;
    uint8_t blk[8][128];
    const uint8_t *bptrs[8];
    for (int k = 0; k < 8; ++k) {
        memset(blk[k], 0, 128);
        if (rem > 0) {
            memcpy(blk[k], in[k] + off, rem);
        }
        blk[k][rem] = 0x80;
        bptrs[k] = blk[k];
    }

    if (rem <= 111) {
        for (int k = 0; k < 8; ++k) {
            blk[k][111] |= 0x01;
            store_be64_512(blk[k] + 120, total_bits);
        }
        const uint64_t ft0 = (rem == 0) ? 0ULL : total_bits;
        blake512_compress_x8_avx512(H, bptrs, ft0, 0);
    } else {
        blake512_compress_x8_avx512(H, bptrs, total_bits, 0);
        memset(blk[0], 0, 128);
        blk[0][111] = 0x01;
        store_be64_512(blk[0] + 120, total_bits);
        const uint8_t *same[8] = { blk[0], blk[0], blk[0], blk[0], blk[0], blk[0], blk[0], blk[0] };
        blake512_compress_x8_avx512(H, same, 0, 0);
    }

    for (int i = 0; i < 8; ++i) {
        uint64_t lanes[8];
        _mm512_storeu_si512(lanes, H[i]);
        for (int k = 0; k < 8; ++k) {
            store_be64_512(out[k] + i * 8, lanes[k]);
        }
    }
}

/* =========================================================================
 * 3. 8-Way AVX-512 BMW-512 (native vprolq + vprolvq + vpternlogq)
 * ========================================================================= */

static const uint64_t BMW_IV512_512[16] = {
    0x8081828384858687ULL, 0x88898A8B8C8D8E8FULL,
    0x9091929394959697ULL, 0x98999A9B9C9D9E9FULL,
    0xA0A1A2A3A4A5A6A7ULL, 0xA8A9AAABACADAEAFULL,
    0xB0B1B2B3B4B5B6B7ULL, 0xB8B9BABBBCBDBEBFULL,
    0xC0C1C2C3C4C5C6C7ULL, 0xC8C9CACBCCCDCECFULL,
    0xD0D1D2D3D4D5D6D7ULL, 0xD8D9DADBDCDDDEDFULL,
    0xE0E1E2E3E4E5E6E7ULL, 0xE8E9EAEBECEDEEEFULL,
    0xF0F1F2F3F4F5F6F7ULL, 0xF8F9FAFBFCFDFEFFULL
};

static const uint64_t BMW_FINAL512_512[16] = {
    0xAAAAAAAAAAAAAAA0ULL, 0xAAAAAAAAAAAAAAA1ULL,
    0xAAAAAAAAAAAAAAA2ULL, 0xAAAAAAAAAAAAAAA3ULL,
    0xAAAAAAAAAAAAAAA4ULL, 0xAAAAAAAAAAAAAAA5ULL,
    0xAAAAAAAAAAAAAAA6ULL, 0xAAAAAAAAAAAAAAA7ULL,
    0xAAAAAAAAAAAAAAA8ULL, 0xAAAAAAAAAAAAAAA9ULL,
    0xAAAAAAAAAAAAAAAAULL, 0xAAAAAAAAAAAAAAABULL,
    0xAAAAAAAAAAAAAAACULL, 0xAAAAAAAAAAAAAAADULL,
    0xAAAAAAAAAAAAAAAEULL, 0xAAAAAAAAAAAAAAAFULL
};

static inline __m512i bmw_sb0_512(__m512i x)
{
    __m512i t = _mm512_ternarylogic_epi64(_mm512_srli_epi64(x, 1), _mm512_slli_epi64(x, 3), _mm512_rol_epi64(x, 4), 0x96);
    return _mm512_xor_si512(t, _mm512_rol_epi64(x, 37));
}

static inline __m512i bmw_sb1_512(__m512i x)
{
    __m512i t = _mm512_ternarylogic_epi64(_mm512_srli_epi64(x, 1), _mm512_slli_epi64(x, 2), _mm512_rol_epi64(x, 13), 0x96);
    return _mm512_xor_si512(t, _mm512_rol_epi64(x, 43));
}

static inline __m512i bmw_sb2_512(__m512i x)
{
    __m512i t = _mm512_ternarylogic_epi64(_mm512_srli_epi64(x, 2), _mm512_slli_epi64(x, 1), _mm512_rol_epi64(x, 19), 0x96);
    return _mm512_xor_si512(t, _mm512_rol_epi64(x, 53));
}

static inline __m512i bmw_sb3_512(__m512i x)
{
    __m512i t = _mm512_ternarylogic_epi64(_mm512_srli_epi64(x, 2), _mm512_slli_epi64(x, 2), _mm512_rol_epi64(x, 28), 0x96);
    return _mm512_xor_si512(t, _mm512_rol_epi64(x, 59));
}

static inline __m512i bmw_sb4_512(__m512i x) { return _mm512_xor_si512(_mm512_srli_epi64(x, 1), x); }
static inline __m512i bmw_sb5_512(__m512i x) { return _mm512_xor_si512(_mm512_srli_epi64(x, 2), x); }

#define BMW_ADD_512(a, b)       _mm512_add_epi64((a), (b))
#define BMW_SUB_512(a, b)       _mm512_sub_epi64((a), (b))
#define BMW_XOR_512(a, b)       _mm512_xor_si512((a), (b))
#define BMW_XOR3_512(a, b, c)   _mm512_ternarylogic_epi64((a), (b), (c), 0x96)

static inline __m512i bmw_add_elt_512(const __m512i M[16], const __m512i H[16], int j)
{
    const int i0  = j & 15;
    const int i3  = (j + 3) & 15;
    const int i7  = (j + 7) & 15;
    const int i10 = (j + 10) & 15;
    const __m512i k = _mm512_set1_epi64((long long)((uint64_t)(j + 16) * 0x0555555555555555ULL));
    __m512i t = BMW_ADD_512(
        _mm512_rolv_epi64(M[i0], _mm512_set1_epi64(i0 + 1)),
        _mm512_rolv_epi64(M[i3], _mm512_set1_epi64(i3 + 1)));
    t = BMW_ADD_512(BMW_SUB_512(t, _mm512_rolv_epi64(M[i10], _mm512_set1_epi64(i10 + 1))), k);
    return BMW_XOR_512(t, H[i7]);
}

static void bmw512_compress_x8_avx512(const __m512i M[16], const __m512i H[16], __m512i dH[16])
{
    __m512i X[16];
    for (int i = 0; i < 16; ++i) {
        X[i] = BMW_XOR_512(M[i], H[i]);
    }

    __m512i W[16];
    W[ 0] = BMW_ADD_512(BMW_ADD_512(BMW_ADD_512(BMW_SUB_512(X[ 5], X[ 7]), X[10]), X[13]), X[14]);
    W[ 1] = BMW_SUB_512(BMW_ADD_512(BMW_ADD_512(BMW_SUB_512(X[ 6], X[ 8]), X[11]), X[14]), X[15]);
    W[ 2] = BMW_ADD_512(BMW_SUB_512(BMW_ADD_512(BMW_ADD_512(X[ 0], X[ 7]), X[ 9]), X[12]), X[15]);
    W[ 3] = BMW_ADD_512(BMW_SUB_512(BMW_ADD_512(BMW_SUB_512(X[ 0], X[ 1]), X[ 8]), X[10]), X[13]);
    W[ 4] = BMW_SUB_512(BMW_SUB_512(BMW_ADD_512(BMW_ADD_512(X[ 1], X[ 2]), X[ 9]), X[11]), X[14]);
    W[ 5] = BMW_ADD_512(BMW_SUB_512(BMW_ADD_512(BMW_SUB_512(X[ 3], X[ 2]), X[10]), X[12]), X[15]);
    W[ 6] = BMW_ADD_512(BMW_SUB_512(BMW_SUB_512(BMW_SUB_512(X[ 4], X[ 0]), X[ 3]), X[11]), X[13]);
    W[ 7] = BMW_SUB_512(BMW_SUB_512(BMW_SUB_512(BMW_SUB_512(X[ 1], X[ 4]), X[ 5]), X[12]), X[14]);
    W[ 8] = BMW_SUB_512(BMW_ADD_512(BMW_SUB_512(BMW_SUB_512(X[ 2], X[ 5]), X[ 6]), X[13]), X[15]);
    W[ 9] = BMW_ADD_512(BMW_SUB_512(BMW_ADD_512(BMW_SUB_512(X[ 0], X[ 3]), X[ 6]), X[ 7]), X[14]);
    W[10] = BMW_ADD_512(BMW_SUB_512(BMW_SUB_512(BMW_SUB_512(X[ 8], X[ 1]), X[ 4]), X[ 7]), X[15]);
    W[11] = BMW_ADD_512(BMW_SUB_512(BMW_SUB_512(BMW_SUB_512(X[ 8], X[ 0]), X[ 2]), X[ 5]), X[ 9]);
    W[12] = BMW_ADD_512(BMW_SUB_512(BMW_SUB_512(BMW_ADD_512(X[ 1], X[ 3]), X[ 6]), X[ 9]), X[10]);
    W[13] = BMW_ADD_512(BMW_ADD_512(BMW_ADD_512(BMW_ADD_512(X[ 2], X[ 4]), X[ 7]), X[10]), X[11]);
    W[14] = BMW_SUB_512(BMW_SUB_512(BMW_ADD_512(BMW_SUB_512(X[ 3], X[ 5]), X[ 8]), X[11]), X[12]);
    W[15] = BMW_ADD_512(BMW_SUB_512(BMW_SUB_512(BMW_SUB_512(X[12], X[ 4]), X[ 6]), X[ 9]), X[13]);

    __m512i Q[32];
    for (int u = 0; u < 15; u += 5) {
        Q[u + 0] = BMW_ADD_512(bmw_sb0_512(W[u + 0]), H[u + 1]);
        Q[u + 1] = BMW_ADD_512(bmw_sb1_512(W[u + 1]), H[u + 2]);
        Q[u + 2] = BMW_ADD_512(bmw_sb2_512(W[u + 2]), H[u + 3]);
        Q[u + 3] = BMW_ADD_512(bmw_sb3_512(W[u + 3]), H[u + 4]);
        Q[u + 4] = BMW_ADD_512(bmw_sb4_512(W[u + 4]), H[u + 5]);
    }
    Q[15] = BMW_ADD_512(bmw_sb0_512(W[15]), H[0]);

    for (int i = 16; i < 18; ++i) {
        __m512i acc = bmw_add_elt_512(M, H, i - 16);
        acc = BMW_ADD_512(acc, BMW_ADD_512(BMW_ADD_512(bmw_sb1_512(Q[i - 16]), bmw_sb2_512(Q[i - 15])),
                                           BMW_ADD_512(bmw_sb3_512(Q[i - 14]), bmw_sb0_512(Q[i - 13]))));
        acc = BMW_ADD_512(acc, BMW_ADD_512(BMW_ADD_512(bmw_sb1_512(Q[i - 12]), bmw_sb2_512(Q[i - 11])),
                                           BMW_ADD_512(bmw_sb3_512(Q[i - 10]), bmw_sb0_512(Q[i -  9]))));
        acc = BMW_ADD_512(acc, BMW_ADD_512(BMW_ADD_512(bmw_sb1_512(Q[i -  8]), bmw_sb2_512(Q[i -  7])),
                                           BMW_ADD_512(bmw_sb3_512(Q[i -  6]), bmw_sb0_512(Q[i -  5]))));
        acc = BMW_ADD_512(acc, BMW_ADD_512(BMW_ADD_512(bmw_sb1_512(Q[i -  4]), bmw_sb2_512(Q[i -  3])),
                                           BMW_ADD_512(bmw_sb3_512(Q[i -  2]), bmw_sb0_512(Q[i -  1]))));
        Q[i] = acc;
    }

    for (int i = 18; i < 32; ++i) {
        __m512i acc = bmw_add_elt_512(M, H, i - 16);
        acc = BMW_ADD_512(acc, BMW_ADD_512(BMW_ADD_512(Q[i - 16], _mm512_rol_epi64(Q[i - 15],  5)),
                                           BMW_ADD_512(Q[i - 14], _mm512_rol_epi64(Q[i - 13], 11))));
        acc = BMW_ADD_512(acc, BMW_ADD_512(BMW_ADD_512(Q[i - 12], _mm512_rol_epi64(Q[i - 11], 27)),
                                           BMW_ADD_512(Q[i - 10], _mm512_rol_epi64(Q[i -  9], 32))));
        acc = BMW_ADD_512(acc, BMW_ADD_512(BMW_ADD_512(Q[i -  8], _mm512_rol_epi64(Q[i -  7], 37)),
                                           BMW_ADD_512(Q[i -  6], _mm512_rol_epi64(Q[i -  5], 43))));
        acc = BMW_ADD_512(acc, BMW_ADD_512(BMW_ADD_512(Q[i -  4], _mm512_rol_epi64(Q[i -  3], 53)),
                                           BMW_ADD_512(bmw_sb4_512(Q[i - 2]), bmw_sb5_512(Q[i - 1]))));
        Q[i] = acc;
    }

    __m512i xl = BMW_XOR3_512(BMW_XOR3_512(Q[16], Q[17], Q[18]), BMW_XOR3_512(Q[19], Q[20], Q[21]), BMW_XOR_512(Q[22], Q[23]));
    __m512i xh = BMW_XOR3_512(xl, BMW_XOR3_512(Q[24], Q[25], Q[26]), BMW_XOR3_512(BMW_XOR3_512(Q[27], Q[28], Q[29]), Q[30], Q[31]));

    dH[ 0] = BMW_ADD_512(BMW_XOR3_512(_mm512_slli_epi64(xh,  5), _mm512_srli_epi64(Q[16], 5), M[ 0]), BMW_XOR3_512(xl, Q[24], Q[ 0]));
    dH[ 1] = BMW_ADD_512(BMW_XOR3_512(_mm512_srli_epi64(xh,  7), _mm512_slli_epi64(Q[17], 8), M[ 1]), BMW_XOR3_512(xl, Q[25], Q[ 1]));
    dH[ 2] = BMW_ADD_512(BMW_XOR3_512(_mm512_srli_epi64(xh,  5), _mm512_slli_epi64(Q[18], 5), M[ 2]), BMW_XOR3_512(xl, Q[26], Q[ 2]));
    dH[ 3] = BMW_ADD_512(BMW_XOR3_512(_mm512_srli_epi64(xh,  1), _mm512_slli_epi64(Q[19], 5), M[ 3]), BMW_XOR3_512(xl, Q[27], Q[ 3]));
    dH[ 4] = BMW_ADD_512(BMW_XOR3_512(_mm512_srli_epi64(xh,  3), Q[20],                       M[ 4]), BMW_XOR3_512(xl, Q[28], Q[ 4]));
    dH[ 5] = BMW_ADD_512(BMW_XOR3_512(_mm512_slli_epi64(xh,  6), _mm512_srli_epi64(Q[21], 6), M[ 5]), BMW_XOR3_512(xl, Q[29], Q[ 5]));
    dH[ 6] = BMW_ADD_512(BMW_XOR3_512(_mm512_srli_epi64(xh,  4), _mm512_slli_epi64(Q[22], 6), M[ 6]), BMW_XOR3_512(xl, Q[30], Q[ 6]));
    dH[ 7] = BMW_ADD_512(BMW_XOR3_512(_mm512_srli_epi64(xh, 11), _mm512_slli_epi64(Q[23], 2), M[ 7]), BMW_XOR3_512(xl, Q[31], Q[ 7]));

    dH[ 8] = BMW_ADD_512(BMW_ADD_512(_mm512_rol_epi64(dH[4],  9), BMW_XOR3_512(xh, Q[24], M[ 8])), BMW_XOR3_512(_mm512_slli_epi64(xl, 8), Q[23], Q[ 8]));
    dH[ 9] = BMW_ADD_512(BMW_ADD_512(_mm512_rol_epi64(dH[5], 10), BMW_XOR3_512(xh, Q[25], M[ 9])), BMW_XOR3_512(_mm512_srli_epi64(xl, 6), Q[16], Q[ 9]));
    dH[10] = BMW_ADD_512(BMW_ADD_512(_mm512_rol_epi64(dH[6], 11), BMW_XOR3_512(xh, Q[26], M[10])), BMW_XOR3_512(_mm512_slli_epi64(xl, 6), Q[17], Q[10]));
    dH[11] = BMW_ADD_512(BMW_ADD_512(_mm512_rol_epi64(dH[7], 12), BMW_XOR3_512(xh, Q[27], M[11])), BMW_XOR3_512(_mm512_slli_epi64(xl, 4), Q[18], Q[11]));
    dH[12] = BMW_ADD_512(BMW_ADD_512(_mm512_rol_epi64(dH[0], 13), BMW_XOR3_512(xh, Q[28], M[12])), BMW_XOR3_512(_mm512_srli_epi64(xl, 3), Q[19], Q[12]));
    dH[13] = BMW_ADD_512(BMW_ADD_512(_mm512_rol_epi64(dH[1], 14), BMW_XOR3_512(xh, Q[29], M[13])), BMW_XOR3_512(_mm512_srli_epi64(xl, 4), Q[20], Q[13]));
    dH[14] = BMW_ADD_512(BMW_ADD_512(_mm512_rol_epi64(dH[2], 15), BMW_XOR3_512(xh, Q[30], M[14])), BMW_XOR3_512(_mm512_srli_epi64(xl, 7), Q[21], Q[14]));
    dH[15] = BMW_ADD_512(BMW_ADD_512(_mm512_rol_epi64(dH[3], 16), BMW_XOR3_512(xh, Q[31], M[15])), BMW_XOR3_512(_mm512_srli_epi64(xl, 2), Q[22], Q[15]));
}

#undef BMW_ADD_512
#undef BMW_SUB_512
#undef BMW_XOR_512
#undef BMW_XOR3_512

static inline void bmw_load_block_x8(__m512i M[16], const uint8_t *const b[8])
{
    for (int i = 0; i < 16; ++i) {
        const size_t off = (size_t)i * 8;
        M[i] = _mm512_set_epi64(
            (long long)load_le64_512(b[7] + off),
            (long long)load_le64_512(b[6] + off),
            (long long)load_le64_512(b[5] + off),
            (long long)load_le64_512(b[4] + off),
            (long long)load_le64_512(b[3] + off),
            (long long)load_le64_512(b[2] + off),
            (long long)load_le64_512(b[1] + off),
            (long long)load_le64_512(b[0] + off));
    }
}

void xmrig_bmw512_x8_avx512(const uint8_t *const in[8], size_t size, uint8_t *const out[8])
{
    __m512i H[16], Htmp[16], M[16];
    for (int i = 0; i < 16; ++i) {
        H[i] = _mm512_set1_epi64((long long)BMW_IV512_512[i]);
    }

    size_t off = 0;
    while (size - off >= 128) {
        const uint8_t *ptrs[8] = {
            in[0] + off, in[1] + off, in[2] + off, in[3] + off,
            in[4] + off, in[5] + off, in[6] + off, in[7] + off
        };
        bmw_load_block_x8(M, ptrs);
        bmw512_compress_x8_avx512(M, H, Htmp);
        memcpy(H, Htmp, sizeof(H));
        off += 128;
    }

    const size_t rem = size - off;
    uint8_t blk[8][128];
    const uint8_t *bptrs[8];
    for (int k = 0; k < 8; ++k) {
        memset(blk[k], 0, 128);
        if (rem > 0) {
            memcpy(blk[k], in[k] + off, rem);
        }
        blk[k][rem] = 0x80;
        bptrs[k] = blk[k];
    }

    if (rem + 1 > 120) {
        bmw_load_block_x8(M, bptrs);
        bmw512_compress_x8_avx512(M, H, Htmp);
        memcpy(H, Htmp, sizeof(H));
        for (int k = 0; k < 8; ++k) {
            memset(blk[k], 0, 128);
        }
    }

    const uint64_t bitlen = (uint64_t)size * 8ULL;
    for (int k = 0; k < 8; ++k) {
        store_le64_512(blk[k] + 120, bitlen);
    }

    bmw_load_block_x8(M, bptrs);
    bmw512_compress_x8_avx512(M, H, Htmp);

    __m512i finalH[16];
    for (int i = 0; i < 16; ++i) {
        finalH[i] = _mm512_set1_epi64((long long)BMW_FINAL512_512[i]);
    }
    bmw512_compress_x8_avx512(Htmp, finalH, H);

    for (int i = 0; i < 8; ++i) {
        uint64_t lanes[8];
        _mm512_storeu_si512(lanes, H[8 + i]);
        for (int k = 0; k < 8; ++k) {
            store_le64_512(out[k] + i * 8, lanes[k]);
        }
    }
}

/* =========================================================================
 * 4. 8-Way AVX-512 Skein-512 (Threefish-512, native vprolq)
 * ========================================================================= */

static const uint64_t SKEIN_IV512_512[8] = {
    0x4903ADFF749C51CEULL, 0x0D95DE399746DF03ULL,
    0x8FD1934127C79BCEULL, 0x9A255629FF352CB1ULL,
    0x5DB62599DF6CA7B0ULL, 0xEABE394CA9D5C3F4ULL,
    0x991112C71A75B523ULL, 0xAE18A40B660FCC33ULL
};

#define TF_MIX_512(a, b, r) do { \
    (a) = _mm512_add_epi64((a), (b)); \
    (b) = _mm512_xor_si512(_mm512_rol_epi64((b), (r)), (a)); \
} while (0)

#define TF_MIX8_512(a0, a1, a2, a3, a4, a5, a6, a7, r0, r1, r2, r3) do { \
    TF_MIX_512(a0, a1, r0); \
    TF_MIX_512(a2, a3, r1); \
    TF_MIX_512(a4, a5, r2); \
    TF_MIX_512(a6, a7, r3); \
} while (0)

#define TF_ADDKEY_512(s, tt0, tt1) do { \
    p0 = _mm512_add_epi64(p0, K[(s) + 0]); \
    p1 = _mm512_add_epi64(p1, K[(s) + 1]); \
    p2 = _mm512_add_epi64(p2, K[(s) + 2]); \
    p3 = _mm512_add_epi64(p3, K[(s) + 3]); \
    p4 = _mm512_add_epi64(p4, K[(s) + 4]); \
    p5 = _mm512_add_epi64(p5, _mm512_add_epi64(K[(s) + 5], (tt0))); \
    p6 = _mm512_add_epi64(p6, _mm512_add_epi64(K[(s) + 6], (tt1))); \
    p7 = _mm512_add_epi64(p7, _mm512_add_epi64(K[(s) + 7], _mm512_set1_epi64((long long)(s)))); \
} while (0)

static void skein512_ubi_x8_avx512(__m512i H[8], const __m512i M[8], uint64_t t0_val, uint64_t t1_val)
{
    __m512i K[27];
    __m512i parity = _mm512_set1_epi64((long long)0x1BD11BDAA9FC1A22ULL);
    for (int i = 0; i < 8; ++i) {
        K[i] = H[i];
        parity = _mm512_xor_si512(parity, H[i]);
    }
    K[8] = parity;
    for (int i = 0; i < 18; ++i) {
        K[i + 9] = K[i];
    }

    __m512i t0 = _mm512_set1_epi64((long long)t0_val);
    __m512i t1 = _mm512_set1_epi64((long long)t1_val);
    __m512i t2 = _mm512_xor_si512(t0, t1);

    __m512i p0 = M[0], p1 = M[1], p2 = M[2], p3 = M[3];
    __m512i p4 = M[4], p5 = M[5], p6 = M[6], p7 = M[7];

    for (int u = 0; u < 9; ++u) {
        const int s = u * 2;
        TF_ADDKEY_512(s, t0, t1);
        TF_MIX8_512(p0, p1, p2, p3, p4, p5, p6, p7, 46, 36, 19, 37);
        TF_MIX8_512(p2, p1, p4, p7, p6, p5, p0, p3, 33, 27, 14, 42);
        TF_MIX8_512(p4, p1, p6, p3, p0, p5, p2, p7, 17, 49, 36, 39);
        TF_MIX8_512(p6, p1, p0, p7, p2, p5, p4, p3, 44,  9, 54, 56);

        TF_ADDKEY_512(s + 1, t1, t2);
        TF_MIX8_512(p0, p1, p2, p3, p4, p5, p6, p7, 39, 30, 34, 24);
        TF_MIX8_512(p2, p1, p4, p7, p6, p5, p0, p3, 13, 50, 10, 17);
        TF_MIX8_512(p4, p1, p6, p3, p0, p5, p2, p7, 25, 29, 39, 43);
        TF_MIX8_512(p6, p1, p0, p7, p2, p5, p4, p3,  8, 35, 56, 22);

        __m512i tmp = t2;
        t2 = t1;
        t1 = t0;
        t0 = tmp;
    }

    TF_ADDKEY_512(18, t0, t1);

    H[0] = _mm512_xor_si512(M[0], p0);
    H[1] = _mm512_xor_si512(M[1], p1);
    H[2] = _mm512_xor_si512(M[2], p2);
    H[3] = _mm512_xor_si512(M[3], p3);
    H[4] = _mm512_xor_si512(M[4], p4);
    H[5] = _mm512_xor_si512(M[5], p5);
    H[6] = _mm512_xor_si512(M[6], p6);
    H[7] = _mm512_xor_si512(M[7], p7);
}

#undef TF_MIX_512
#undef TF_MIX8_512
#undef TF_ADDKEY_512

static inline void skein_load_block_x8(__m512i M[8], const uint8_t *const b[8])
{
    for (int i = 0; i < 8; ++i) {
        const size_t off = (size_t)i * 8;
        M[i] = _mm512_set_epi64(
            (long long)load_le64_512(b[7] + off),
            (long long)load_le64_512(b[6] + off),
            (long long)load_le64_512(b[5] + off),
            (long long)load_le64_512(b[4] + off),
            (long long)load_le64_512(b[3] + off),
            (long long)load_le64_512(b[2] + off),
            (long long)load_le64_512(b[1] + off),
            (long long)load_le64_512(b[0] + off));
    }
}

void xmrig_skein512_x8_avx512(const uint8_t *const in[8], size_t size, uint8_t *const out[8])
{
    __m512i H[8], M[8];
    for (int i = 0; i < 8; ++i) {
        H[i] = _mm512_set1_epi64((long long)SKEIN_IV512_512[i]);
    }

    size_t off = 0;
    uint64_t bcount = 0;
    while (size - off > 64) {
        const uint64_t first = (bcount == 0) ? 128ULL : 0ULL;
        ++bcount;
        const uint8_t *ptrs[8] = {
            in[0] + off, in[1] + off, in[2] + off, in[3] + off,
            in[4] + off, in[5] + off, in[6] + off, in[7] + off
        };
        skein_load_block_x8(M, ptrs);
        skein512_ubi_x8_avx512(H, M, bcount << 6, (bcount >> 58) + ((96ULL + first) << 55));
        off += 64;
    }

    const size_t rem = size - off;
    uint8_t blk[8][64];
    const uint8_t *bptrs[8];
    for (int k = 0; k < 8; ++k) {
        memset(blk[k], 0, 64);
        if (rem > 0) {
            memcpy(blk[k], in[k] + off, rem);
        }
        bptrs[k] = blk[k];
    }
    const uint64_t et = 352ULL + ((bcount == 0) ? 128ULL : 0ULL);
    skein_load_block_x8(M, bptrs);
    skein512_ubi_x8_avx512(H, M, (bcount << 6) + (uint64_t)rem, (bcount >> 58) + (et << 55));

    const __m512i zero = _mm512_setzero_si512();
    for (int i = 0; i < 8; ++i) {
        M[i] = zero;
    }
    skein512_ubi_x8_avx512(H, M, 8ULL, 510ULL << 55);

    for (int i = 0; i < 8; ++i) {
        uint64_t lanes[8];
        _mm512_storeu_si512(lanes, H[i]);
        for (int k = 0; k < 8; ++k) {
            store_le64_512(out[k] + i * 8, lanes[k]);
        }
    }
}

/* =========================================================================
 * 5. 8-Way AVX-512VL Shabal-512 (native vprold + vpternlogd)
 * ========================================================================= */

static const uint32_t SHABAL_A_INIT_512V[12] = {
    0x20728DFDU, 0x46C0BD53U, 0xE782B699U, 0x55304632U,
    0x71B4EF90U, 0x0EA9E82CU, 0xDBB930F1U, 0xFAD06B8BU,
    0xBE0CAE40U, 0x8BD14410U, 0x76D2ADACU, 0x28ACAB7FU
};

static const uint32_t SHABAL_B_INIT_512V[16] = {
    0xC1099CB7U, 0x07B385F3U, 0xE7442C26U, 0xCC8AD640U,
    0xEB6F56C7U, 0x1EA81AA9U, 0x73B9D314U, 0x1DE85D08U,
    0x48910A5AU, 0x893B22DBU, 0xC5A0DF44U, 0xBBC4324EU,
    0x72D2F240U, 0x75941D99U, 0x6D8BDE82U, 0xA1A7502BU
};

static const uint32_t SHABAL_C_INIT_512V[16] = {
    0xD9BF68D1U, 0x58BAD750U, 0x56028CB2U, 0x8134F359U,
    0xB5D469D8U, 0x941A8CC2U, 0x418B2A6EU, 0x04052780U,
    0x7F07D787U, 0x5194358FU, 0x3C60D665U, 0xBE97D79AU,
    0x950C3434U, 0xAED9A06DU, 0x2537DC8DU, 0x7CDB5969U
};

static inline __m256i shabal_mul3_512vl(__m256i x) { return _mm256_add_epi32(x, _mm256_slli_epi32(x, 1)); }
static inline __m256i shabal_mul5_512vl(__m256i x) { return _mm256_add_epi32(x, _mm256_slli_epi32(x, 2)); }

static void shabal_apply_p_x8_avx512(__m256i A[12], __m256i B[16], const __m256i C[16], const __m256i M[16])
{
    for (int i = 0; i < 16; ++i) {
        B[i] = _mm256_rol_epi32(B[i], 17);
    }

    for (int step = 0; step < 3; ++step) {
        for (int i = 0; i < 16; ++i) {
            const int ai  = (step * 4 + i) % 12;
            const int ai1 = (ai + 11) % 12;
            const int ci  = (8 - i + 16) & 15;
            __m256i u = shabal_mul5_512vl(_mm256_rol_epi32(A[ai1], 15));
            __m256i v = shabal_mul3_512vl(_mm256_ternarylogic_epi32(A[ai], u, C[ci], 0x96));
            __m256i t = _mm256_ternarylogic_epi32(v, B[(i + 9) & 15], B[(i + 6) & 15], 0xB4);
            A[ai] = _mm256_ternarylogic_epi32(t, B[(i + 13) & 15], M[i], 0x96);
            B[i]  = _mm256_ternarylogic_epi32(_mm256_rol_epi32(B[i], 1), A[ai], A[ai], 0xC3);
        }
    }

    for (int k = 0; k < 36; ++k) {
        const int ai = (11 - (k % 12));
        const int ci = (6 - k + 48) & 15;
        A[ai] = _mm256_add_epi32(A[ai], C[ci]);
    }
}

static inline void shabal_load_block_x8_512vl(__m256i M[16], const uint8_t *const b[8])
{
    for (int i = 0; i < 16; ++i) {
        const size_t off = (size_t)i * 4;
        M[i] = _mm256_set_epi32(
            (int)load_le32_512(b[7] + off),
            (int)load_le32_512(b[6] + off),
            (int)load_le32_512(b[5] + off),
            (int)load_le32_512(b[4] + off),
            (int)load_le32_512(b[3] + off),
            (int)load_le32_512(b[2] + off),
            (int)load_le32_512(b[1] + off),
            (int)load_le32_512(b[0] + off));
    }
}

void xmrig_shabal512_x8_avx512(const uint8_t *const in[8], size_t size, uint8_t *const out[8])
{
    __m256i A[12], B[16], C[16], M[16];
    for (int i = 0; i < 12; ++i) {
        A[i] = _mm256_set1_epi32((int)SHABAL_A_INIT_512V[i]);
    }
    for (int i = 0; i < 16; ++i) {
        B[i] = _mm256_set1_epi32((int)SHABAL_B_INIT_512V[i]);
        C[i] = _mm256_set1_epi32((int)SHABAL_C_INIT_512V[i]);
    }

    uint32_t wlow = 1, whigh = 0;
    size_t off = 0;
    while (size - off >= 64) {
        const uint8_t *ptrs[8] = {
            in[0] + off, in[1] + off, in[2] + off, in[3] + off,
            in[4] + off, in[5] + off, in[6] + off, in[7] + off
        };
        shabal_load_block_x8_512vl(M, ptrs);
        for (int i = 0; i < 16; ++i) {
            B[i] = _mm256_add_epi32(B[i], M[i]);
        }
        A[0] = _mm256_xor_si256(A[0], _mm256_set1_epi32((int)wlow));
        A[1] = _mm256_xor_si256(A[1], _mm256_set1_epi32((int)whigh));
        shabal_apply_p_x8_avx512(A, B, C, M);
        for (int i = 0; i < 16; ++i) {
            C[i] = _mm256_sub_epi32(C[i], M[i]);
            __m256i tmp = B[i]; B[i] = C[i]; C[i] = tmp;
        }
        if (++wlow == 0) {
            ++whigh;
        }
        off += 64;
    }

    const size_t rem = size - off;
    uint8_t blk[8][64];
    const uint8_t *bptrs[8];
    for (int k = 0; k < 8; ++k) {
        memset(blk[k], 0, 64);
        if (rem > 0) {
            memcpy(blk[k], in[k] + off, rem);
        }
        blk[k][rem] = 0x80;
        bptrs[k] = blk[k];
    }

    shabal_load_block_x8_512vl(M, bptrs);
    for (int i = 0; i < 16; ++i) {
        B[i] = _mm256_add_epi32(B[i], M[i]);
    }
    const __m256i wlv = _mm256_set1_epi32((int)wlow);
    const __m256i whv = _mm256_set1_epi32((int)whigh);
    A[0] = _mm256_xor_si256(A[0], wlv);
    A[1] = _mm256_xor_si256(A[1], whv);
    shabal_apply_p_x8_avx512(A, B, C, M);

    for (int r = 0; r < 3; ++r) {
        for (int i = 0; i < 16; ++i) {
            __m256i tmp = B[i]; B[i] = C[i]; C[i] = tmp;
        }
        A[0] = _mm256_xor_si256(A[0], wlv);
        A[1] = _mm256_xor_si256(A[1], whv);
        shabal_apply_p_x8_avx512(A, B, C, M);
    }

    for (int i = 0; i < 16; ++i) {
        uint32_t lanes[8];
        _mm256_storeu_si256((__m256i *)lanes, B[i]);
        for (int k = 0; k < 8; ++k) {
            memcpy(out[k] + i * 4, &lanes[k], 4);
        }
    }
}

/* =========================================================================
 * 6. 4-Way VAES-512 ECHO-512
 * ========================================================================= */

#define ECHO_MIX_COL_512(a, b, c, d) do { \
    __m512i ab  = _mm512_xor_si512((a), (b)); \
    __m512i bc  = _mm512_xor_si512((b), (c)); \
    __m512i cd  = _mm512_xor_si512((c), (d)); \
    __m512i abx = zmm_gf2_xtime(ab, poly); \
    __m512i bcx = zmm_gf2_xtime(bc, poly); \
    __m512i cdx = zmm_gf2_xtime(cd, poly); \
    __m512i na  = _mm512_ternarylogic_epi32(abx, bc, (d), 0x96); \
    __m512i nb  = _mm512_ternarylogic_epi32(bcx, (a), cd, 0x96); \
    __m512i nc  = _mm512_ternarylogic_epi32(cdx, ab, (d), 0x96); \
    __m512i nd  = _mm512_ternarylogic_epi32(_mm512_ternarylogic_epi32(abx, bcx, cdx, 0x96), ab, (c), 0x96); \
    (a) = na; (b) = nb; (c) = nc; (d) = nd; \
} while (0)

#define ECHO_SUB_512(x) do { \
    (x) = _mm512_aesenc_epi128((x), k); \
    (x) = _mm512_aesenc_epi128((x), zero); \
    k = _mm512_add_epi32(k, k_inc); \
} while (0)

void xmrig_echo512_x4_vaes512(
    const uint8_t *in0, const uint8_t *in1, const uint8_t *in2, const uint8_t *in3,
    size_t size,
    uint8_t *out0, uint8_t *out1, uint8_t *out2, uint8_t *out3)
{
    if (size > 109) {
        xmrig_echo512_aesni(in0, size, out0);
        xmrig_echo512_aesni(in1, size, out1);
        xmrig_echo512_aesni(in2, size, out2);
        xmrig_echo512_aesni(in3, size, out3);
        return;
    }

    uint8_t buf[4][128];
    const uint8_t *ins[4] = { in0, in1, in2, in3 };
    const uint32_t bitlen = (uint32_t)(size << 3);
    for (int l = 0; l < 4; ++l) {
        memset(buf[l], 0, 128);
        if (size > 0) {
            memcpy(buf[l], ins[l], size);
        }
        buf[l][size] = 0x80;
        buf[l][110] = 0x00;
        buf[l][111] = 0x02;
        memcpy(buf[l] + 112, &bitlen, 4);
    }

    const __m512i zero  = _mm512_setzero_si512();
    const __m512i poly  = _mm512_set1_epi8(0x1B);
    const __m512i iv    = _mm512_broadcast_i32x4(_mm_set_epi32(0, 0, 0, 512));
    const __m512i k_inc = _mm512_broadcast_i32x4(_mm_set_epi32(0, 0, 0, 1));

    __m512i m0 = zmm_load4_128(buf[0] +   0, buf[1] +   0, buf[2] +   0, buf[3] +   0);
    __m512i m1 = zmm_load4_128(buf[0] +  16, buf[1] +  16, buf[2] +  16, buf[3] +  16);
    __m512i m2 = zmm_load4_128(buf[0] +  32, buf[1] +  32, buf[2] +  32, buf[3] +  32);
    __m512i m3 = zmm_load4_128(buf[0] +  48, buf[1] +  48, buf[2] +  48, buf[3] +  48);
    __m512i m4 = zmm_load4_128(buf[0] +  64, buf[1] +  64, buf[2] +  64, buf[3] +  64);
    __m512i m5 = zmm_load4_128(buf[0] +  80, buf[1] +  80, buf[2] +  80, buf[3] +  80);
    __m512i m6 = zmm_load4_128(buf[0] +  96, buf[1] +  96, buf[2] +  96, buf[3] +  96);
    __m512i m7 = zmm_load4_128(buf[0] + 112, buf[1] + 112, buf[2] + 112, buf[3] + 112);

    __m512i w0 = iv, w1 = iv, w2 = iv, w3 = iv;
    __m512i w4 = iv, w5 = iv, w6 = iv, w7 = iv;
    __m512i w8 = m0, w9 = m1, w10 = m2, w11 = m3;
    __m512i w12 = m4, w13 = m5, w14 = m6, w15 = m7;

    __m512i k = _mm512_broadcast_i32x4(_mm_set_epi32(0, 0, 0, (int)bitlen));

    for (int r = 0; r < 10; ++r) {
        ECHO_SUB_512(w0);  ECHO_SUB_512(w1);  ECHO_SUB_512(w2);  ECHO_SUB_512(w3);
        ECHO_SUB_512(w4);  ECHO_SUB_512(w5);  ECHO_SUB_512(w6);  ECHO_SUB_512(w7);
        ECHO_SUB_512(w8);  ECHO_SUB_512(w9);  ECHO_SUB_512(w10); ECHO_SUB_512(w11);
        ECHO_SUB_512(w12); ECHO_SUB_512(w13); ECHO_SUB_512(w14); ECHO_SUB_512(w15);

        __m512i t;
        t = w1;  w1 = w5;  w5 = w9;  w9 = w13; w13 = t;
        t = w2;  w2 = w10; w10 = t;
        t = w6;  w6 = w14; w14 = t;
        t = w15; w15 = w11; w11 = w7; w7 = w3; w3 = t;

        ECHO_MIX_COL_512(w0,  w1,  w2,  w3);
        ECHO_MIX_COL_512(w4,  w5,  w6,  w7);
        ECHO_MIX_COL_512(w8,  w9,  w10, w11);
        ECHO_MIX_COL_512(w12, w13, w14, w15);
    }

    zmm_store4_128(out0 +  0, out1 +  0, out2 +  0, out3 +  0, _mm512_xor_si512(_mm512_ternarylogic_epi32(iv, m0, w0, 0x96), w8));
    zmm_store4_128(out0 + 16, out1 + 16, out2 + 16, out3 + 16, _mm512_xor_si512(_mm512_ternarylogic_epi32(iv, m1, w1, 0x96), w9));
    zmm_store4_128(out0 + 32, out1 + 32, out2 + 32, out3 + 32, _mm512_xor_si512(_mm512_ternarylogic_epi32(iv, m2, w2, 0x96), w10));
    zmm_store4_128(out0 + 48, out1 + 48, out2 + 48, out3 + 48, _mm512_xor_si512(_mm512_ternarylogic_epi32(iv, m3, w3, 0x96), w11));
}

#undef ECHO_MIX_COL_512
#undef ECHO_SUB_512

/* =========================================================================
 * 7. 4-Way VAES-512 SHAvite-3-512
 * ========================================================================= */

static const uint32_t SHAVITE_IV512_512[16] = {
    0x72FCCDD8U, 0x79CA4727U, 0x128A077BU, 0x40D55AECU,
    0xD1901A06U, 0x430AE307U, 0xB29F5CD1U, 0xDF07FBFCU,
    0x8E45D73DU, 0x681AB538U, 0xBDE86578U, 0xDD577E47U,
    0xE275EADEU, 0x502D9FCDU, 0xB9357178U, 0x022A4B9AU
};

void xmrig_shavite512_x4_vaes512(
    const uint8_t *in0, const uint8_t *in1, const uint8_t *in2, const uint8_t *in3,
    size_t size,
    uint8_t *out0, uint8_t *out1, uint8_t *out2, uint8_t *out3)
{
    if (size >= 110) {
        xmrig_shavite512_aesni(in0, size, out0);
        xmrig_shavite512_aesni(in1, size, out1);
        xmrig_shavite512_aesni(in2, size, out2);
        xmrig_shavite512_aesni(in3, size, out3);
        return;
    }

    uint8_t buf[4][128];
    const uint8_t *ins[4] = { in0, in1, in2, in3 };
    const uint32_t count0 = (uint32_t)(size << 3);
    for (int l = 0; l < 4; ++l) {
        memset(buf[l], 0, 128);
        if (size > 0) {
            memcpy(buf[l], ins[l], size);
        }
        buf[l][size] = 0x80;
        memcpy(buf[l] + 110, &count0, 4);
        buf[l][126] = 0x00;
        buf[l][127] = 0x02;
    }

    const __m512i zero = _mm512_setzero_si512();
    __m512i rk[112];
    for (int i = 0; i < 8; ++i) {
        rk[i] = zmm_load4_128(buf[0] + i * 16, buf[1] + i * 16, buf[2] + i * 16, buf[3] + i * 16);
    }

    const __m512i cnt_u32  = _mm512_broadcast_i32x4(_mm_set_epi32((int)(~0U), 0, 0, (int)count0));
    const __m512i cnt_u164 = _mm512_broadcast_i32x4(_mm_set_epi32((int)(~count0), 0, 0, 0));
    const __m512i cnt_u316 = _mm512_broadcast_i32x4(_mm_set_epi32((int)(~0U), (int)count0, 0, 0));
    const __m512i cnt_u440 = _mm512_broadcast_i32x4(_mm_set_epi32((int)(~0U), 0, (int)count0, 0));

    int v = 8;
    for (;;) {
        for (int s = 0; s < 4; ++s) {
            __m512i t = _mm512_aesenc_epi128(_mm512_shuffle_epi32(rk[v - 8], (_MM_PERM_ENUM)0x39), zero);
            t = _mm512_xor_si512(t, rk[v - 1]);
            if (v == 8) {
                t = _mm512_xor_si512(t, cnt_u32);
            } else if (v == 110) {
                t = _mm512_xor_si512(t, cnt_u440);
            }
            rk[v++] = t;

            t = _mm512_aesenc_epi128(_mm512_shuffle_epi32(rk[v - 8], (_MM_PERM_ENUM)0x39), zero);
            t = _mm512_xor_si512(t, rk[v - 1]);
            if (v == 41) {
                t = _mm512_xor_si512(t, cnt_u164);
            } else if (v == 79) {
                t = _mm512_xor_si512(t, cnt_u316);
            }
            rk[v++] = t;
        }
        if (v == 112) {
            break;
        }
        for (int s = 0; s < 8; ++s) {
            __m512i shifted = _mm512_alignr_epi8(rk[v - 1], rk[v - 2], 4);
            rk[v] = _mm512_xor_si512(rk[v - 8], shifted);
            ++v;
        }
    }

    const __m512i iv0 = zmm_bcast128(SHAVITE_IV512_512 +  0);
    const __m512i iv1 = zmm_bcast128(SHAVITE_IV512_512 +  4);
    const __m512i iv2 = zmm_bcast128(SHAVITE_IV512_512 +  8);
    const __m512i iv3 = zmm_bcast128(SHAVITE_IV512_512 + 12);

    __m512i p0 = iv0, p1 = iv1, p2 = iv2, p3 = iv3;
    v = 0;
    for (int r = 0; r < 14; ++r) {
        __m512i x0 = _mm512_xor_si512(p1, rk[v + 0]);
        __m512i x1 = _mm512_xor_si512(p3, rk[v + 4]);
        x0 = _mm512_aesenc_epi128(x0, rk[v + 1]);
        x1 = _mm512_aesenc_epi128(x1, rk[v + 5]);
        x0 = _mm512_aesenc_epi128(x0, rk[v + 2]);
        x1 = _mm512_aesenc_epi128(x1, rk[v + 6]);
        x0 = _mm512_aesenc_epi128(x0, rk[v + 3]);
        x1 = _mm512_aesenc_epi128(x1, rk[v + 7]);
        x0 = _mm512_aesenc_epi128(x0, zero);
        x1 = _mm512_aesenc_epi128(x1, zero);
        v += 8;

        p0 = _mm512_xor_si512(p0, x0);
        p2 = _mm512_xor_si512(p2, x1);

        __m512i t = p3; p3 = p2; p2 = p1; p1 = p0; p0 = t;
    }

    zmm_store4_128(out0 +  0, out1 +  0, out2 +  0, out3 +  0, _mm512_xor_si512(iv0, p0));
    zmm_store4_128(out0 + 16, out1 + 16, out2 + 16, out3 + 16, _mm512_xor_si512(iv1, p1));
    zmm_store4_128(out0 + 32, out1 + 32, out2 + 32, out3 + 32, _mm512_xor_si512(iv2, p2));
    zmm_store4_128(out0 + 48, out1 + 48, out2 + 48, out3 + 48, _mm512_xor_si512(iv3, p3));
}

/* =========================================================================
 * 8. 4-Way VAES-512 Groestl-512
 * ========================================================================= */

static const uint8_t GROESTL_SHUF_512[8][16] = {
    {  0, 13, 10,  7,  4,  1, 14, 11,  8,  5,  2, 15, 12,  9,  6,  3 },
    {  1, 14, 11,  8,  5,  2, 15, 12,  9,  6,  3,  0, 13, 10,  7,  4 },
    {  2, 15, 12,  9,  6,  3,  0, 13, 10,  7,  4,  1, 14, 11,  8,  5 },
    {  3,  0, 13, 10,  7,  4,  1, 14, 11,  8,  5,  2, 15, 12,  9,  6 },
    {  4,  1, 14, 11,  8,  5,  2, 15, 12,  9,  6,  3,  0, 13, 10,  7 },
    {  5,  2, 15, 12,  9,  6,  3,  0, 13, 10,  7,  4,  1, 14, 11,  8 },
    {  6,  3,  0, 13, 10,  7,  4,  1, 14, 11,  8,  5,  2, 15, 12,  9 },
    { 11,  8,  5,  2, 15, 12,  9,  6,  3,  0, 13, 10,  7,  4,  1, 14 },
};

static inline void groestl_load_block_x4(
    const uint8_t *s0, const uint8_t *s1, const uint8_t *s2, const uint8_t *s3, __m512i r[8])
{
    const __m512i c0 = zmm_load4_128(s0 +   0, s1 +   0, s2 +   0, s3 +   0);
    const __m512i c1 = zmm_load4_128(s0 +  16, s1 +  16, s2 +  16, s3 +  16);
    const __m512i c2 = zmm_load4_128(s0 +  32, s1 +  32, s2 +  32, s3 +  32);
    const __m512i c3 = zmm_load4_128(s0 +  48, s1 +  48, s2 +  48, s3 +  48);
    const __m512i c4 = zmm_load4_128(s0 +  64, s1 +  64, s2 +  64, s3 +  64);
    const __m512i c5 = zmm_load4_128(s0 +  80, s1 +  80, s2 +  80, s3 +  80);
    const __m512i c6 = zmm_load4_128(s0 +  96, s1 +  96, s2 +  96, s3 +  96);
    const __m512i c7 = zmm_load4_128(s0 + 112, s1 + 112, s2 + 112, s3 + 112);

    const __m512i p0 = _mm512_unpacklo_epi8(c0, c1);
    const __m512i p1 = _mm512_unpackhi_epi8(c0, c1);
    const __m512i p2 = _mm512_unpacklo_epi8(c2, c3);
    const __m512i p3 = _mm512_unpackhi_epi8(c2, c3);
    const __m512i p4 = _mm512_unpacklo_epi8(c4, c5);
    const __m512i p5 = _mm512_unpackhi_epi8(c4, c5);
    const __m512i p6 = _mm512_unpacklo_epi8(c6, c7);
    const __m512i p7 = _mm512_unpackhi_epi8(c6, c7);

    const __m512i u0 = _mm512_unpacklo_epi8(p0, p1);
    const __m512i u1 = _mm512_unpackhi_epi8(p0, p1);
    const __m512i u2 = _mm512_unpacklo_epi8(p2, p3);
    const __m512i u3 = _mm512_unpackhi_epi8(p2, p3);
    const __m512i u4 = _mm512_unpacklo_epi8(p4, p5);
    const __m512i u5 = _mm512_unpackhi_epi8(p4, p5);
    const __m512i u6 = _mm512_unpacklo_epi8(p6, p7);
    const __m512i u7 = _mm512_unpackhi_epi8(p6, p7);

    const __m512i q0 = _mm512_unpacklo_epi32(u0, u2);
    const __m512i q1 = _mm512_unpackhi_epi32(u0, u2);
    const __m512i q2 = _mm512_unpacklo_epi32(u4, u6);
    const __m512i q3 = _mm512_unpackhi_epi32(u4, u6);

    r[0] = _mm512_unpacklo_epi64(q0, q2);
    r[1] = _mm512_unpackhi_epi64(q0, q2);
    r[2] = _mm512_unpacklo_epi64(q1, q3);
    r[3] = _mm512_unpackhi_epi64(q1, q3);

    const __m512i q4 = _mm512_unpacklo_epi32(u1, u3);
    const __m512i q5 = _mm512_unpackhi_epi32(u1, u3);
    const __m512i q6 = _mm512_unpacklo_epi32(u5, u7);
    const __m512i q7 = _mm512_unpackhi_epi32(u5, u7);

    r[4] = _mm512_unpacklo_epi64(q4, q6);
    r[5] = _mm512_unpackhi_epi64(q4, q6);
    r[6] = _mm512_unpacklo_epi64(q5, q7);
    r[7] = _mm512_unpackhi_epi64(q5, q7);
}

static inline void groestl_store_tail_x4(
    const __m512i r[8], uint8_t *d0, uint8_t *d1, uint8_t *d2, uint8_t *d3)
{
    const __m512i a0 = _mm512_unpackhi_epi8(r[0], r[1]);
    const __m512i a1 = _mm512_unpackhi_epi8(r[2], r[3]);
    const __m512i a2 = _mm512_unpackhi_epi8(r[4], r[5]);
    const __m512i a3 = _mm512_unpackhi_epi8(r[6], r[7]);

    const __m512i b0 = _mm512_unpacklo_epi16(a0, a1);
    const __m512i b1 = _mm512_unpackhi_epi16(a0, a1);
    const __m512i b2 = _mm512_unpacklo_epi16(a2, a3);
    const __m512i b3 = _mm512_unpackhi_epi16(a2, a3);

    zmm_store4_128(d0 +  0, d1 +  0, d2 +  0, d3 +  0, _mm512_unpacklo_epi32(b0, b2));
    zmm_store4_128(d0 + 16, d1 + 16, d2 + 16, d3 + 16, _mm512_unpackhi_epi32(b0, b2));
    zmm_store4_128(d0 + 32, d1 + 32, d2 + 32, d3 + 32, _mm512_unpacklo_epi32(b1, b3));
    zmm_store4_128(d0 + 48, d1 + 48, d2 + 48, d3 + 48, _mm512_unpackhi_epi32(b1, b3));
}

static inline void groestl_mix_bytes_x4(__m512i r[8], __m512i poly)
{
    __m512i t[8], a[8];
    for (int i = 0; i < 8; ++i) {
        t[i] = _mm512_xor_si512(r[i], r[(i + 1) & 7]);
        a[i] = _mm512_xor_si512(r[i], r[(i + 2) & 7]);
    }
    __m512i out[8];
    for (int i = 0; i < 8; ++i) {
        const __m512i c0 = _mm512_ternarylogic_epi32(r[(i + 2) & 7], t[(i + 4) & 7], t[(i + 6) & 7], 0x96);
        const __m512i c1 = _mm512_ternarylogic_epi32(t[i], r[(i + 2) & 7], a[(i + 5) & 7], 0x96);
        const __m512i c2 = _mm512_xor_si512(t[(i + 3) & 7], t[(i + 6) & 7]);
        out[i] = _mm512_xor_si512(c0, zmm_gf2_xtime(_mm512_xor_si512(c1, zmm_gf2_xtime(c2, poly)), poly));
    }
    for (int i = 0; i < 8; ++i) {
        r[i] = out[i];
    }
}

static void groestl_perm_p_x4(__m512i r[8])
{
    const __m512i zero = _mm512_setzero_si512();
    const __m512i poly = _mm512_set1_epi8(0x1B);
    static const uint8_t BASE_P[16] = {
        0x00, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70,
        0x80, 0x90, 0xA0, 0xB0, 0xC0, 0xD0, 0xE0, 0xF0
    };
    const __m512i base_c = zmm_bcast128(BASE_P);
    const __m512i s0 = zmm_bcast128(GROESTL_SHUF_512[0]);
    const __m512i s1 = zmm_bcast128(GROESTL_SHUF_512[1]);
    const __m512i s2 = zmm_bcast128(GROESTL_SHUF_512[2]);
    const __m512i s3 = zmm_bcast128(GROESTL_SHUF_512[3]);
    const __m512i s4 = zmm_bcast128(GROESTL_SHUF_512[4]);
    const __m512i s5 = zmm_bcast128(GROESTL_SHUF_512[5]);
    const __m512i s6 = zmm_bcast128(GROESTL_SHUF_512[6]);
    const __m512i s7 = zmm_bcast128(GROESTL_SHUF_512[7]);

    for (int round = 0; round < 14; ++round) {
        r[0] = _mm512_ternarylogic_epi32(r[0], base_c, _mm512_set1_epi8((char)round), 0x96);
        r[0] = _mm512_aesenclast_epi128(_mm512_shuffle_epi8(r[0], s0), zero);
        r[1] = _mm512_aesenclast_epi128(_mm512_shuffle_epi8(r[1], s1), zero);
        r[2] = _mm512_aesenclast_epi128(_mm512_shuffle_epi8(r[2], s2), zero);
        r[3] = _mm512_aesenclast_epi128(_mm512_shuffle_epi8(r[3], s3), zero);
        r[4] = _mm512_aesenclast_epi128(_mm512_shuffle_epi8(r[4], s4), zero);
        r[5] = _mm512_aesenclast_epi128(_mm512_shuffle_epi8(r[5], s5), zero);
        r[6] = _mm512_aesenclast_epi128(_mm512_shuffle_epi8(r[6], s6), zero);
        r[7] = _mm512_aesenclast_epi128(_mm512_shuffle_epi8(r[7], s7), zero);
        groestl_mix_bytes_x4(r, poly);
    }
}

static void groestl_perm_q_x4(__m512i r[8])
{
    const __m512i zero = _mm512_setzero_si512();
    const __m512i poly = _mm512_set1_epi8(0x1B);
    const __m512i ff   = _mm512_set1_epi8((char)0xFF);
    static const uint8_t BASE_Q[16] = {
        0xFF, 0xEF, 0xDF, 0xCF, 0xBF, 0xAF, 0x9F, 0x8F,
        0x7F, 0x6F, 0x5F, 0x4F, 0x3F, 0x2F, 0x1F, 0x0F
    };
    const __m512i base_c = zmm_bcast128(BASE_Q);
    const __m512i s0 = zmm_bcast128(GROESTL_SHUF_512[1]);
    const __m512i s1 = zmm_bcast128(GROESTL_SHUF_512[3]);
    const __m512i s2 = zmm_bcast128(GROESTL_SHUF_512[5]);
    const __m512i s3 = zmm_bcast128(GROESTL_SHUF_512[7]);
    const __m512i s4 = zmm_bcast128(GROESTL_SHUF_512[0]);
    const __m512i s5 = zmm_bcast128(GROESTL_SHUF_512[2]);
    const __m512i s6 = zmm_bcast128(GROESTL_SHUF_512[4]);
    const __m512i s7 = zmm_bcast128(GROESTL_SHUF_512[6]);

    for (int round = 0; round < 14; ++round) {
        r[0] = _mm512_xor_si512(r[0], ff);
        r[1] = _mm512_xor_si512(r[1], ff);
        r[2] = _mm512_xor_si512(r[2], ff);
        r[3] = _mm512_xor_si512(r[3], ff);
        r[4] = _mm512_xor_si512(r[4], ff);
        r[5] = _mm512_xor_si512(r[5], ff);
        r[6] = _mm512_xor_si512(r[6], ff);
        r[7] = _mm512_ternarylogic_epi32(r[7], base_c, _mm512_set1_epi8((char)round), 0x96);

        r[0] = _mm512_aesenclast_epi128(_mm512_shuffle_epi8(r[0], s0), zero);
        r[1] = _mm512_aesenclast_epi128(_mm512_shuffle_epi8(r[1], s1), zero);
        r[2] = _mm512_aesenclast_epi128(_mm512_shuffle_epi8(r[2], s2), zero);
        r[3] = _mm512_aesenclast_epi128(_mm512_shuffle_epi8(r[3], s3), zero);
        r[4] = _mm512_aesenclast_epi128(_mm512_shuffle_epi8(r[4], s4), zero);
        r[5] = _mm512_aesenclast_epi128(_mm512_shuffle_epi8(r[5], s5), zero);
        r[6] = _mm512_aesenclast_epi128(_mm512_shuffle_epi8(r[6], s6), zero);
        r[7] = _mm512_aesenclast_epi128(_mm512_shuffle_epi8(r[7], s7), zero);
        groestl_mix_bytes_x4(r, poly);
    }
}

static inline void groestl_compress_block_x4(
    __m512i h[8], const uint8_t *b0, const uint8_t *b1, const uint8_t *b2, const uint8_t *b3)
{
    __m512i m[8], p[8];
    groestl_load_block_x4(b0, b1, b2, b3, m);
    for (int i = 0; i < 8; ++i) {
        p[i] = _mm512_xor_si512(h[i], m[i]);
    }
    groestl_perm_p_x4(p);
    groestl_perm_q_x4(m);
    for (int i = 0; i < 8; ++i) {
        h[i] = _mm512_ternarylogic_epi32(h[i], p[i], m[i], 0x96);
    }
}

void xmrig_groestl512_x4_vaes512(
    const uint8_t *in0, const uint8_t *in1, const uint8_t *in2, const uint8_t *in3,
    size_t size,
    uint8_t *out0, uint8_t *out1, uint8_t *out2, uint8_t *out3)
{
    static const uint8_t IV6[16] = { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2 };
    __m512i h[8];
    for (int i = 0; i < 8; ++i) {
        h[i] = _mm512_setzero_si512();
    }
    h[6] = zmm_bcast128(IV6);

    uint64_t blocks = 0;
    size_t off = 0;
    while (size - off >= 128) {
        groestl_compress_block_x4(h, in0 + off, in1 + off, in2 + off, in3 + off);
        off += 128;
        ++blocks;
    }

    const size_t rem = size - off;
    uint8_t pad[4][256];
    const uint8_t *ins[4] = { in0, in1, in2, in3 };
    for (int l = 0; l < 4; ++l) {
        memset(pad[l], 0, 256);
        if (rem > 0) {
            memcpy(pad[l], ins[l] + off, rem);
        }
        pad[l][rem] = 0x80;
    }

    if (rem < 120) {
        ++blocks;
        for (int l = 0; l < 4; ++l) {
            store_be64_512(pad[l] + 120, blocks);
        }
        groestl_compress_block_x4(h, pad[0], pad[1], pad[2], pad[3]);
    } else {
        blocks += 2;
        for (int l = 0; l < 4; ++l) {
            store_be64_512(pad[l] + 248, blocks);
        }
        groestl_compress_block_x4(h, pad[0], pad[1], pad[2], pad[3]);
        groestl_compress_block_x4(h, pad[0] + 128, pad[1] + 128, pad[2] + 128, pad[3] + 128);
    }

    __m512i p[8];
    for (int i = 0; i < 8; ++i) {
        p[i] = h[i];
    }
    groestl_perm_p_x4(p);
    for (int i = 0; i < 8; ++i) {
        h[i] = _mm512_xor_si512(h[i], p[i]);
    }
    groestl_store_tail_x4(h, out0, out1, out2, out3);
}

/* =========================================================================
 * 9. 4-Way VAES-512 Fugue-512
 * ========================================================================= */

static const uint32_t FUGUE_IV512_BE_512[16] = {
    0x7ea50788U, 0x75af16e6U, 0xdbe4d3c5U, 0x27b09aacU,
    0x17f115d9U, 0x54cceeb6U, 0x0b02e806U, 0xd1ef924aU,
    0xc9e2c6aaU, 0x9813b2ddU, 0x3858e6caU, 0x3f207f43U,
    0xe778ea25U, 0xd6dd1f95U, 0x1dd16edaU, 0x67353ee1U
};

static const uint8_t FUGUE_MOD36_512[72] = {
     0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,
    18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,
     0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,
    18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35
};

static inline __m512i fugue_smix_vec_x4_vaes512(__m512i x)
{
    static const uint8_t INV_SR[16]    = { 0,13,10, 7,  4, 1,14,11,  8, 5, 2,15, 12, 9, 6, 3 };
    static const uint8_t ROT1[16]      = { 1, 2, 3, 0,  5, 6, 7, 4,  9,10,11, 8, 13,14,15,12 };
    static const uint8_t ROT2[16]      = { 2, 3, 0, 1,  6, 7, 4, 5, 10,11, 8, 9, 14,15,12,13 };
    static const uint8_t ROT3[16]      = { 3, 0, 1, 2,  7, 4, 5, 6, 11, 8, 9,10, 15,12,13,14 };
    static const uint8_t SHUF_DIAG[16] = { 0, 5,10,15,  4, 9,14, 3,  8,13, 2, 7, 12, 1, 6,11 };
    static const uint8_t SHUF_YD[16]   = { 0, 5,10,15,  0, 5,10,15,  0, 5,10,15,  0, 5,10,15 };

    const __m512i zero = _mm512_setzero_si512();
    const __m512i poly = _mm512_set1_epi8(0x1b);

    __m512i y1 = _mm512_aesenclast_epi128(_mm512_shuffle_epi8(x, zmm_bcast128(INV_SR)), zero);
    __m512i y2 = zmm_gf2_xtime(y1, poly);
    __m512i y4 = zmm_gf2_xtime(y2, poly);
    __m512i y7 = _mm512_ternarylogic_epi32(y4, y2, y1, 0x96);

    __m512i C = _mm512_xor_si512(
        _mm512_ternarylogic_epi32(y1, _mm512_shuffle_epi8(y4, zmm_bcast128(ROT1)), _mm512_shuffle_epi8(y7, zmm_bcast128(ROT2)), 0x96),
        _mm512_shuffle_epi8(y1, zmm_bcast128(ROT3)));

    __m512i C_diag = _mm512_shuffle_epi8(C, zmm_bcast128(SHUF_DIAG));

    __m512i c1 = _mm512_xor_si512(y1, _mm512_shuffle_epi32(y1, (_MM_PERM_ENUM)_MM_SHUFFLE(1, 0, 3, 2)));
    c1 = _mm512_xor_si512(c1, _mm512_shuffle_epi32(c1, (_MM_PERM_ENUM)_MM_SHUFFLE(2, 3, 0, 1)));
    __m512i s1 = _mm512_xor_si512(c1, _mm512_shuffle_epi8(y1, zmm_bcast128(SHUF_YD)));
    __m512i s2 = zmm_gf2_xtime(s1, poly);
    __m512i s4 = zmm_gf2_xtime(s2, poly);
    __m512i s7 = _mm512_ternarylogic_epi32(s4, s2, s1, 0x96);

    __m512i s74 = _mm512_unpacklo_epi32(s7, s4);
    __m512i R   = _mm512_unpacklo_epi64(s1, s74);
    return _mm512_xor_si512(C_diag, R);
}

#define FG512(l, off) S[(l)][FUGUE_MOD36_512[b + (off)]]

static inline void fugue_smix_at_x4_vaes512(uint32_t S[4][36], unsigned b)
{
    uint32_t t[4][4];
    for (int l = 0; l < 4; ++l) {
        t[l][0] = FG512(l, 0); t[l][1] = FG512(l, 1); t[l][2] = FG512(l, 2); t[l][3] = FG512(l, 3);
    }
    __m512i v = fugue_smix_vec_x4_vaes512(zmm_load4_128(t[0], t[1], t[2], t[3]));
    zmm_store4_128(t[0], t[1], t[2], t[3], v);
    for (int l = 0; l < 4; ++l) {
        FG512(l, 0) = t[l][0]; FG512(l, 1) = t[l][1]; FG512(l, 2) = t[l][2]; FG512(l, 3) = t[l][3];
    }
}

static inline void fugue512_round_word_x4_vaes512(uint32_t S[4][36], unsigned *bp, const uint32_t q[4])
{
    unsigned b = *bp;
    for (int l = 0; l < 4; ++l) {
        FG512(l, 22) ^= FG512(l, 0);
        FG512(l, 0)   = q[l];
        FG512(l, 8)  ^= q[l];
        FG512(l, 1)  ^= FG512(l, 24);
        FG512(l, 4)  ^= FG512(l, 27);
        FG512(l, 7)  ^= FG512(l, 30);
    }
    for (int sub = 0; sub < 4; ++sub) {
        b = (b >= 3) ? (b - 3) : (b + 33);
        for (int l = 0; l < 4; ++l) {
            FG512(l, 0)  ^= FG512(l, 4); FG512(l, 1)  ^= FG512(l, 5); FG512(l, 2)  ^= FG512(l, 6);
            FG512(l, 18) ^= FG512(l, 4); FG512(l, 19) ^= FG512(l, 5); FG512(l, 20) ^= FG512(l, 6);
        }
        fugue_smix_at_x4_vaes512(S, b);
    }
    *bp = b;
}

void xmrig_fugue512_x4_vaes512(
    const uint8_t *in0, const uint8_t *in1, const uint8_t *in2, const uint8_t *in3,
    size_t size,
    uint8_t *out0, uint8_t *out1, uint8_t *out2, uint8_t *out3)
{
    uint32_t S[4][36];
    const uint8_t *ins[4] = { in0, in1, in2, in3 };
    uint8_t *outs[4] = { out0, out1, out2, out3 };
    for (int l = 0; l < 4; ++l) {
        memset(S[l], 0, 20 * sizeof(uint32_t));
        memcpy(S[l] + 20, FUGUE_IV512_BE_512, 16 * sizeof(uint32_t));
    }
    unsigned b = 0;

    size_t i = 0;
    for (; i + 4 <= size; i += 4) {
        uint32_t q[4];
        for (int l = 0; l < 4; ++l) {
            memcpy(&q[l], ins[l] + i, 4);
        }
        fugue512_round_word_x4_vaes512(S, &b, q);
    }
    if (i < size) {
        uint32_t q[4];
        for (int l = 0; l < 4; ++l) {
            uint8_t tail[4] = { 0, 0, 0, 0 };
            memcpy(tail, ins[l] + i, size - i);
            memcpy(&q[l], tail, 4);
        }
        fugue512_round_word_x4_vaes512(S, &b, q);
    }
    const uint64_t bitlen = (uint64_t)size * 8ULL;
    const uint32_t bhi = bswap32_512((uint32_t)(bitlen >> 32));
    const uint32_t blo = bswap32_512((uint32_t)(bitlen));
    const uint32_t qhi[4] = { bhi, bhi, bhi, bhi };
    const uint32_t qlo[4] = { blo, blo, blo, blo };
    fugue512_round_word_x4_vaes512(S, &b, qhi);
    fugue512_round_word_x4_vaes512(S, &b, qlo);

    for (int r = 0; r < 32; ++r) {
        b = (b >= 3) ? (b - 3) : (b + 33);
        for (int l = 0; l < 4; ++l) {
            FG512(l, 0)  ^= FG512(l, 4); FG512(l, 1)  ^= FG512(l, 5); FG512(l, 2)  ^= FG512(l, 6);
            FG512(l, 18) ^= FG512(l, 4); FG512(l, 19) ^= FG512(l, 5); FG512(l, 20) ^= FG512(l, 6);
        }
        fugue_smix_at_x4_vaes512(S, b);
    }

    for (int r = 0; r < 13; ++r) {
        for (int l = 0; l < 4; ++l) {
            uint32_t a = FG512(l, 0);
            FG512(l, 4) ^= a; FG512(l, 9) ^= a; FG512(l, 18) ^= a; FG512(l, 27) ^= a;
        }
        b = (b >= 9) ? (b - 9) : (b + 27);
        fugue_smix_at_x4_vaes512(S, b);

        for (int l = 0; l < 4; ++l) {
            uint32_t a = FG512(l, 0);
            FG512(l, 4) ^= a; FG512(l, 10) ^= a; FG512(l, 18) ^= a; FG512(l, 27) ^= a;
        }
        b = (b >= 9) ? (b - 9) : (b + 27);
        fugue_smix_at_x4_vaes512(S, b);

        for (int l = 0; l < 4; ++l) {
            uint32_t a = FG512(l, 0);
            FG512(l, 4) ^= a; FG512(l, 10) ^= a; FG512(l, 19) ^= a; FG512(l, 27) ^= a;
        }
        b = (b >= 9) ? (b - 9) : (b + 27);
        fugue_smix_at_x4_vaes512(S, b);

        for (int l = 0; l < 4; ++l) {
            uint32_t a = FG512(l, 0);
            FG512(l, 4) ^= a; FG512(l, 10) ^= a; FG512(l, 19) ^= a; FG512(l, 28) ^= a;
        }
        b = (b >= 8) ? (b - 8) : (b + 28);
        fugue_smix_at_x4_vaes512(S, b);
    }

    for (int l = 0; l < 4; ++l) {
        uint32_t a = FG512(l, 0);
        FG512(l, 4) ^= a; FG512(l, 9) ^= a; FG512(l, 18) ^= a; FG512(l, 27) ^= a;
        uint32_t out_w[16] = {
            FG512(l,  1), FG512(l,  2), FG512(l,  3), FG512(l,  4),
            FG512(l,  9), FG512(l, 10), FG512(l, 11), FG512(l, 12),
            FG512(l, 18), FG512(l, 19), FG512(l, 20), FG512(l, 21),
            FG512(l, 27), FG512(l, 28), FG512(l, 29), FG512(l, 30)
        };
        memcpy(outs[l], out_w, 64);
    }
}

#undef FG512

/* =========================================================================
 * 10. 4-Way AVX-512 JH-512 (8x512-bit bit-sliced + vpternlogd S-boxes)
 * ========================================================================= */

#define JH_C64_512(x) ( \
    (((uint64_t)(x) >> 56) & 0x00000000000000FFULL) | \
    (((uint64_t)(x) >> 40) & 0x000000000000FF00ULL) | \
    (((uint64_t)(x) >> 24) & 0x0000000000FF0000ULL) | \
    (((uint64_t)(x) >>  8) & 0x00000000FF000000ULL) | \
    (((uint64_t)(x) <<  8) & 0x000000FF00000000ULL) | \
    (((uint64_t)(x) << 24) & 0x0000FF0000000000ULL) | \
    (((uint64_t)(x) << 40) & 0x00FF000000000000ULL) | \
    (((uint64_t)(x) << 56) & 0xFF00000000000000ULL) )

static const uint64_t JH_C_512[168] = {
    JH_C64_512(0x72d5dea2df15f867ULL), JH_C64_512(0x7b84150ab7231557ULL), JH_C64_512(0x81abd6904d5a87f6ULL), JH_C64_512(0x4e9f4fc5c3d12b40ULL),
    JH_C64_512(0xea983ae05c45fa9cULL), JH_C64_512(0x03c5d29966b2999aULL), JH_C64_512(0x660296b4f2bb538aULL), JH_C64_512(0xb556141a88dba231ULL),
    JH_C64_512(0x03a35a5c9a190edbULL), JH_C64_512(0x403fb20a87c14410ULL), JH_C64_512(0x1c051980849e951dULL), JH_C64_512(0x6f33ebad5ee7cddcULL),
    JH_C64_512(0x10ba139202bf6b41ULL), JH_C64_512(0xdc786515f7bb27d0ULL), JH_C64_512(0x0a2c813937aa7850ULL), JH_C64_512(0x3f1abfd2410091d3ULL),
    JH_C64_512(0x422d5a0df6cc7e90ULL), JH_C64_512(0xdd629f9c92c097ceULL), JH_C64_512(0x185ca70bc72b44acULL), JH_C64_512(0xd1df65d663c6fc23ULL),
    JH_C64_512(0x976e6c039ee0b81aULL), JH_C64_512(0x2105457e446ceca8ULL), JH_C64_512(0xeef103bb5d8e61faULL), JH_C64_512(0xfd9697b294838197ULL),
    JH_C64_512(0x4a8e8537db03302fULL), JH_C64_512(0x2a678d2dfb9f6a95ULL), JH_C64_512(0x8afe7381f8b8696cULL), JH_C64_512(0x8ac77246c07f4214ULL),
    JH_C64_512(0xc5f4158fbdc75ec4ULL), JH_C64_512(0x75446fa78f11bb80ULL), JH_C64_512(0x52de75b7aee488bcULL), JH_C64_512(0x82b8001e98a6a3f4ULL),
    JH_C64_512(0x8ef48f33a9a36315ULL), JH_C64_512(0xaa5f5624d5b7f989ULL), JH_C64_512(0xb6f1ed207c5ae0fdULL), JH_C64_512(0x36cae95a06422c36ULL),
    JH_C64_512(0xce2935434efe983dULL), JH_C64_512(0x533af974739a4ba7ULL), JH_C64_512(0xd0f51f596f4e8186ULL), JH_C64_512(0x0e9dad81afd85a9fULL),
    JH_C64_512(0xa7050667ee34626aULL), JH_C64_512(0x8b0b28be6eb91727ULL), JH_C64_512(0x47740726c680103fULL), JH_C64_512(0xe0a07e6fc67e487bULL),
    JH_C64_512(0x0d550aa54af8a4c0ULL), JH_C64_512(0x91e3e79f978ef19eULL), JH_C64_512(0x8676728150608dd4ULL), JH_C64_512(0x7e9e5a41f3e5b062ULL),
    JH_C64_512(0xfc9f1fec4054207aULL), JH_C64_512(0xe3e41a00cef4c984ULL), JH_C64_512(0x4fd794f59dfa95d8ULL), JH_C64_512(0x552e7e1124c354a5ULL),
    JH_C64_512(0x5bdf7228bdfe6e28ULL), JH_C64_512(0x78f57fe20fa5c4b2ULL), JH_C64_512(0x05897cefee49d32eULL), JH_C64_512(0x447e9385eb28597fULL),
    JH_C64_512(0x705f6937b324314aULL), JH_C64_512(0x5e8628f11dd6e465ULL), JH_C64_512(0xc71b770451b920e7ULL), JH_C64_512(0x74fe43e823d4878aULL),
    JH_C64_512(0x7d29e8a3927694f2ULL), JH_C64_512(0xddcb7a099b30d9c1ULL), JH_C64_512(0x1d1b30fb5bdc1be0ULL), JH_C64_512(0xda24494ff29c82bfULL),
    JH_C64_512(0xa4e7ba31b470bfffULL), JH_C64_512(0x0d324405def8bc48ULL), JH_C64_512(0x3baefc3253bbd339ULL), JH_C64_512(0x459fc3c1e0298ba0ULL),
    JH_C64_512(0xe5c905fdf7ae090fULL), JH_C64_512(0x947034124290f134ULL), JH_C64_512(0xa271b701e344ed95ULL), JH_C64_512(0xe93b8e364f2f984aULL),
    JH_C64_512(0x88401d63a06cf615ULL), JH_C64_512(0x47c1444b8752afffULL), JH_C64_512(0x7ebb4af1e20ac630ULL), JH_C64_512(0x4670b6c5cc6e8ce6ULL),
    JH_C64_512(0xa4d5a456bd4fca00ULL), JH_C64_512(0xda9d844bc83e18aeULL), JH_C64_512(0x7357ce453064d1adULL), JH_C64_512(0xe8a6ce68145c2567ULL),
    JH_C64_512(0xa3da8cf2cb0ee116ULL), JH_C64_512(0x33e906589a94999aULL), JH_C64_512(0x1f60b220c26f847bULL), JH_C64_512(0xd1ceac7fa0d18518ULL),
    JH_C64_512(0x32595ba18ddd19d3ULL), JH_C64_512(0x509a1cc0aaa5b446ULL), JH_C64_512(0x9f3d6367e4046bbaULL), JH_C64_512(0xf6ca19ab0b56ee7eULL),
    JH_C64_512(0x1fb179eaa9282174ULL), JH_C64_512(0xe9bdf7353b3651eeULL), JH_C64_512(0x1d57ac5a7550d376ULL), JH_C64_512(0x3a46c2fea37d7001ULL),
    JH_C64_512(0xf735c1af98a4d842ULL), JH_C64_512(0x78edec209e6b6779ULL), JH_C64_512(0x41836315ea3adba8ULL), JH_C64_512(0xfac33b4d32832c83ULL),
    JH_C64_512(0xa7403b1f1c2747f3ULL), JH_C64_512(0x5940f034b72d769aULL), JH_C64_512(0xe73e4e6cd2214ffdULL), JH_C64_512(0xb8fd8d39dc5759efULL),
    JH_C64_512(0x8d9b0c492b49ebdaULL), JH_C64_512(0x5ba2d74968f3700dULL), JH_C64_512(0x7d3baed07a8d5584ULL), JH_C64_512(0xf5a5e9f0e4f88e65ULL),
    JH_C64_512(0xa0b8a2f436103b53ULL), JH_C64_512(0x0ca8079e753eec5aULL), JH_C64_512(0x9168949256e8884fULL), JH_C64_512(0x5bb05c55f8babc4cULL),
    JH_C64_512(0xe3bb3b99f387947bULL), JH_C64_512(0x75daf4d6726b1c5dULL), JH_C64_512(0x64aeac28dc34b36dULL), JH_C64_512(0x6c34a550b828db71ULL),
    JH_C64_512(0xf861e2f2108d512aULL), JH_C64_512(0xe3db643359dd75fcULL), JH_C64_512(0x1cacbcf143ce3fa2ULL), JH_C64_512(0x67bbd13c02e843b0ULL),
    JH_C64_512(0x330a5bca8829a175ULL), JH_C64_512(0x7f34194db416535cULL), JH_C64_512(0x923b94c30e794d1eULL), JH_C64_512(0x797475d7b6eeaf3fULL),
    JH_C64_512(0xeaa8d4f7be1a3921ULL), JH_C64_512(0x5cf47e094c232751ULL), JH_C64_512(0x26a32453ba323cd2ULL), JH_C64_512(0x44a3174a6da6d5adULL),
    JH_C64_512(0xb51d3ea6aff2c908ULL), JH_C64_512(0x83593d98916b3c56ULL), JH_C64_512(0x4cf87ca17286604dULL), JH_C64_512(0x46e23ecc086ec7f6ULL),
    JH_C64_512(0x2f9833b3b1bc765eULL), JH_C64_512(0x2bd666a5efc4e62aULL), JH_C64_512(0x06f4b6e8bec1d436ULL), JH_C64_512(0x74ee8215bcef2163ULL),
    JH_C64_512(0xfdc14e0df453c969ULL), JH_C64_512(0xa77d5ac406585826ULL), JH_C64_512(0x7ec1141606e0fa16ULL), JH_C64_512(0x7e90af3d28639d3fULL),
    JH_C64_512(0xd2c9f2e3009bd20cULL), JH_C64_512(0x5faace30b7d40c30ULL), JH_C64_512(0x742a5116f2e03298ULL), JH_C64_512(0x0deb30d8e3cef89aULL),
    JH_C64_512(0x4bc59e7bb5f17992ULL), JH_C64_512(0xff51e66e048668d3ULL), JH_C64_512(0x9b234d57e6966731ULL), JH_C64_512(0xcce6a6f3170a7505ULL),
    JH_C64_512(0xb17681d913326cceULL), JH_C64_512(0x3c175284f805a262ULL), JH_C64_512(0xf42bcbb378471547ULL), JH_C64_512(0xff46548223936a48ULL),
    JH_C64_512(0x38df58074e5e6565ULL), JH_C64_512(0xf2fc7c89fc86508eULL), JH_C64_512(0x31702e44d00bca86ULL), JH_C64_512(0xf04009a23078474eULL),
    JH_C64_512(0x65a0ee39d1f73883ULL), JH_C64_512(0xf75ee937e42c3abdULL), JH_C64_512(0x2197b2260113f86fULL), JH_C64_512(0xa344edd1ef9fdee7ULL),
    JH_C64_512(0x8ba0df15762592d9ULL), JH_C64_512(0x3c85f7f612dc42beULL), JH_C64_512(0xd8a7ec7cab27b07eULL), JH_C64_512(0x538d7ddaaa3ea8deULL),
    JH_C64_512(0xaa25ce93bd0269d8ULL), JH_C64_512(0x5af643fd1a7308f9ULL), JH_C64_512(0xc05fefda174a19a5ULL), JH_C64_512(0x974d66334cfd216aULL),
    JH_C64_512(0x35b49831db411570ULL), JH_C64_512(0xea1e0fbbedcd549bULL), JH_C64_512(0x9ad063a151974072ULL), JH_C64_512(0xf6759dbf91476fe2ULL)
};

static const uint64_t JH_IV512_512[16] = {
    JH_C64_512(0x6fd14b963e00aa17ULL), JH_C64_512(0x636a2e057a15d543ULL),
    JH_C64_512(0x8a225e8d0c97ef0bULL), JH_C64_512(0xe9341259f2b3c361ULL),
    JH_C64_512(0x891da0c1536f801eULL), JH_C64_512(0x2aa9056bea2b6d80ULL),
    JH_C64_512(0x588eccdb2075baa6ULL), JH_C64_512(0xa90f3a76baf83bf7ULL),
    JH_C64_512(0x0169e60541e34a69ULL), JH_C64_512(0x46b58a8e2e6fe65aULL),
    JH_C64_512(0x1047a7d0c1843c24ULL), JH_C64_512(0x3b6e71b12d5ac199ULL),
    JH_C64_512(0xcf57f6ec9db1f856ULL), JH_C64_512(0xa706887c5716b156ULL),
    JH_C64_512(0xe3c2fcdfe68517fbULL), JH_C64_512(0x545a4678cc8cdd4bULL)
};

#undef JH_C64_512

#define JH_S_512(x0, x1, x2, x3, cv) do { \
    __m512i _c = (cv); \
    (x3) = _mm512_ternarylogic_epi32((x3), (x3), (x3), 0x55); \
    (x0) = _mm512_ternarylogic_epi32((x0), (x2), _c,   0xD2); \
    __m512i _tmp = _mm512_ternarylogic_epi32(_c, (x0), (x1), 0x78); \
    (x0) = _mm512_ternarylogic_epi32((x0), (x2), (x3), 0x78); \
    (x3) = _mm512_ternarylogic_epi32((x3), (x1), (x2), 0xD2); \
    (x1) = _mm512_ternarylogic_epi32((x1), (x0), (x2), 0x78); \
    (x2) = _mm512_ternarylogic_epi32((x2), (x3), (x0), 0xD2); \
    (x0) = _mm512_ternarylogic_epi32((x0), (x1), (x3), 0x1E); \
    (x3) = _mm512_ternarylogic_epi32((x3), (x1), (x2), 0x78); \
    (x1) = _mm512_ternarylogic_epi32((x1), _tmp, (x0), 0x78); \
    (x2) = _mm512_xor_si512((x2), _tmp); \
} while (0)

#define JH_L_512(x0, x1, x2, x3, x4, x5, x6, x7) do { \
    (x4) = _mm512_xor_si512((x4), (x1)); \
    (x5) = _mm512_xor_si512((x5), (x2)); \
    (x6) = _mm512_ternarylogic_epi32((x6), (x3), (x0), 0x96); \
    (x7) = _mm512_xor_si512((x7), (x0)); \
    (x0) = _mm512_xor_si512((x0), (x5)); \
    (x1) = _mm512_xor_si512((x1), (x6)); \
    (x2) = _mm512_ternarylogic_epi32((x2), (x7), (x4), 0x96); \
    (x3) = _mm512_xor_si512((x3), (x4)); \
} while (0)

#define JH_WZ_512(x, mask, n) do { \
    __m512i _m = (mask); \
    __m512i _t = _mm512_slli_epi64(_mm512_and_si512((x), _m), (n)); \
    (x) = _mm512_ternarylogic_epi64(_mm512_srli_epi64((x), (n)), _m, _t, 0xEA); \
} while (0)

#define JH_W0_512(x) JH_WZ_512(x, m55, 1)
#define JH_W1_512(x) JH_WZ_512(x, m33, 2)
#define JH_W2_512(x) JH_WZ_512(x, m0f, 4)
#define JH_W3_512(x) (x) = _mm512_shuffle_epi8((x), shuf_w3)
#define JH_W4_512(x) (x) = _mm512_shuffle_epi8((x), shuf_w4)
#define JH_W5_512(x) (x) = _mm512_shuffle_epi32((x), (_MM_PERM_ENUM)_MM_SHUFFLE(2, 3, 0, 1))
#define JH_W6_512(x) (x) = _mm512_shuffle_epi32((x), (_MM_PERM_ENUM)_MM_SHUFFLE(1, 0, 3, 2))

#define JH_ROUND_512(r, wn) do { \
    JH_S_512(h0, h2, h4, h6, zmm_bcast128(JH_C_512 + (r) * 4)); \
    JH_S_512(h1, h3, h5, h7, zmm_bcast128(JH_C_512 + (r) * 4 + 2)); \
    JH_L_512(h0, h2, h4, h6, h1, h3, h5, h7); \
    JH_W##wn##_512(h1); \
    JH_W##wn##_512(h3); \
    JH_W##wn##_512(h5); \
    JH_W##wn##_512(h7); \
} while (0)

static void jh512_block_x4_avx512(
    __m512i H[8], const uint8_t *b0, const uint8_t *b1, const uint8_t *b2, const uint8_t *b3)
{
    static const uint8_t W3_MASK[16] = { 1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14 };
    static const uint8_t W4_MASK[16] = { 2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13 };

    __m512i m0 = zmm_load4_128(b0 +  0, b1 +  0, b2 +  0, b3 +  0);
    __m512i m1 = zmm_load4_128(b0 + 16, b1 + 16, b2 + 16, b3 + 16);
    __m512i m2 = zmm_load4_128(b0 + 32, b1 + 32, b2 + 32, b3 + 32);
    __m512i m3 = zmm_load4_128(b0 + 48, b1 + 48, b2 + 48, b3 + 48);

    __m512i h0 = _mm512_xor_si512(H[0], m0);
    __m512i h1 = _mm512_xor_si512(H[1], m1);
    __m512i h2 = _mm512_xor_si512(H[2], m2);
    __m512i h3 = _mm512_xor_si512(H[3], m3);
    __m512i h4 = H[4], h5 = H[5], h6 = H[6], h7 = H[7];

    const __m512i m55     = _mm512_set1_epi8(0x55);
    const __m512i m33     = _mm512_set1_epi8(0x33);
    const __m512i m0f     = _mm512_set1_epi8(0x0F);
    const __m512i shuf_w3 = zmm_bcast128(W3_MASK);
    const __m512i shuf_w4 = zmm_bcast128(W4_MASK);

    for (unsigned r = 0; r < 42; r += 7) {
        JH_ROUND_512(r + 0, 0);
        JH_ROUND_512(r + 1, 1);
        JH_ROUND_512(r + 2, 2);
        JH_ROUND_512(r + 3, 3);
        JH_ROUND_512(r + 4, 4);
        JH_ROUND_512(r + 5, 5);
        JH_ROUND_512(r + 6, 6);
    }

    H[0] = h0; H[1] = h1; H[2] = h2; H[3] = h3;
    H[4] = _mm512_xor_si512(h4, m0);
    H[5] = _mm512_xor_si512(h5, m1);
    H[6] = _mm512_xor_si512(h6, m2);
    H[7] = _mm512_xor_si512(h7, m3);
}

#undef JH_S_512
#undef JH_L_512
#undef JH_WZ_512
#undef JH_W0_512
#undef JH_W1_512
#undef JH_W2_512
#undef JH_W3_512
#undef JH_W4_512
#undef JH_W5_512
#undef JH_W6_512
#undef JH_ROUND_512

void xmrig_jh512_x4_avx512(
    const uint8_t *in0, const uint8_t *in1, const uint8_t *in2, const uint8_t *in3,
    size_t size,
    uint8_t *out0, uint8_t *out1, uint8_t *out2, uint8_t *out3)
{
    __m512i H[8];
    for (int i = 0; i < 8; ++i) {
        H[i] = zmm_bcast128(JH_IV512_512 + i * 2);
    }

    size_t off = 0;
    while (size - off >= 64) {
        jh512_block_x4_avx512(H, in0 + off, in1 + off, in2 + off, in3 + off);
        off += 64;
    }

    const size_t rem = size - off;
    uint8_t p[4][128];
    const uint8_t *ins[4] = { in0, in1, in2, in3 };
    if (rem == 0) {
        memset(p[0], 0, 64);
        p[0][0] = 0x80;
        store_be64_512(p[0] + 56, (uint64_t)size * 8ULL);
        jh512_block_x4_avx512(H, p[0], p[0], p[0], p[0]);
    } else {
        for (int l = 0; l < 4; ++l) {
            memset(p[l], 0, 128);
            memcpy(p[l], ins[l] + off, rem);
            p[l][rem] = 0x80;
            store_be64_512(p[l] + 120, (uint64_t)size * 8ULL);
        }
        jh512_block_x4_avx512(H, p[0], p[1], p[2], p[3]);
        jh512_block_x4_avx512(H, p[0] + 64, p[1] + 64, p[2] + 64, p[3] + 64);
    }

    for (int i = 0; i < 4; ++i) {
        zmm_store4_128(out0 + i * 16, out1 + i * 16, out2 + i * 16, out3 + i * 16, H[4 + i]);
    }
}

/* =========================================================================
 * 11. 4-Way AVX-512 CubeHash-512 (native vprold)
 * ========================================================================= */

static const uint32_t CUBEHASH_IV512_512[32] = {
    0x2AEA2A61U, 0x50F494D4U, 0x2D538B8BU, 0x4167D83EU,
    0x3FEE2313U, 0xC701CF8CU, 0xCC39968EU, 0x50AC5695U,
    0x4D42C787U, 0xA647A8B3U, 0x97CF0BEFU, 0x825B4537U,
    0xEEF864D2U, 0xF22090C4U, 0xD0E5CD33U, 0xA23911AEU,
    0xFCD398D9U, 0x148FE485U, 0x1B017BEFU, 0xB6444532U,
    0x6A536159U, 0x2FF5781CU, 0x91FA7934U, 0x0DBADEA9U,
    0xD65C8A2BU, 0xA5A70E75U, 0xB1C62456U, 0xBC796576U,
    0x1921C8F7U, 0xE7989AF1U, 0x7795D246U, 0xD43E3B44U
};

#define CUBE_ROUND_512 do { \
    y0 = _mm512_add_epi32(y0, x0); \
    y1 = _mm512_add_epi32(y1, x1); \
    y2 = _mm512_add_epi32(y2, x2); \
    y3 = _mm512_add_epi32(y3, x3); \
    x0 = _mm512_rol_epi32(x0, 7); \
    x1 = _mm512_rol_epi32(x1, 7); \
    x2 = _mm512_rol_epi32(x2, 7); \
    x3 = _mm512_rol_epi32(x3, 7); \
    __m512i t0 = x0; x0 = _mm512_xor_si512(x2, y0); x2 = _mm512_xor_si512(t0, y2); \
    __m512i t1 = x1; x1 = _mm512_xor_si512(x3, y1); x3 = _mm512_xor_si512(t1, y3); \
    y0 = _mm512_shuffle_epi32(y0, (_MM_PERM_ENUM)0x4E); \
    y1 = _mm512_shuffle_epi32(y1, (_MM_PERM_ENUM)0x4E); \
    y2 = _mm512_shuffle_epi32(y2, (_MM_PERM_ENUM)0x4E); \
    y3 = _mm512_shuffle_epi32(y3, (_MM_PERM_ENUM)0x4E); \
    y0 = _mm512_add_epi32(y0, x0); \
    y1 = _mm512_add_epi32(y1, x1); \
    y2 = _mm512_add_epi32(y2, x2); \
    y3 = _mm512_add_epi32(y3, x3); \
    x0 = _mm512_rol_epi32(x0, 11); \
    x1 = _mm512_rol_epi32(x1, 11); \
    x2 = _mm512_rol_epi32(x2, 11); \
    x3 = _mm512_rol_epi32(x3, 11); \
    t0 = x0; x0 = _mm512_xor_si512(x1, y0); x1 = _mm512_xor_si512(t0, y1); \
    t1 = x2; x2 = _mm512_xor_si512(x3, y2); x3 = _mm512_xor_si512(t1, y3); \
    y0 = _mm512_shuffle_epi32(y0, (_MM_PERM_ENUM)0xB1); \
    y1 = _mm512_shuffle_epi32(y1, (_MM_PERM_ENUM)0xB1); \
    y2 = _mm512_shuffle_epi32(y2, (_MM_PERM_ENUM)0xB1); \
    y3 = _mm512_shuffle_epi32(y3, (_MM_PERM_ENUM)0xB1); \
} while (0)

void xmrig_cubehash512_x4_avx512(
    const uint8_t *in0, const uint8_t *in1, const uint8_t *in2, const uint8_t *in3,
    size_t size,
    uint8_t *out0, uint8_t *out1, uint8_t *out2, uint8_t *out3)
{
    __m512i x0 = zmm_bcast128(CUBEHASH_IV512_512 +  0);
    __m512i x1 = zmm_bcast128(CUBEHASH_IV512_512 +  4);
    __m512i x2 = zmm_bcast128(CUBEHASH_IV512_512 +  8);
    __m512i x3 = zmm_bcast128(CUBEHASH_IV512_512 + 12);
    __m512i y0 = zmm_bcast128(CUBEHASH_IV512_512 + 16);
    __m512i y1 = zmm_bcast128(CUBEHASH_IV512_512 + 20);
    __m512i y2 = zmm_bcast128(CUBEHASH_IV512_512 + 24);
    __m512i y3 = zmm_bcast128(CUBEHASH_IV512_512 + 28);

    size_t off = 0;
    while (size - off >= 32) {
        x0 = _mm512_xor_si512(x0, zmm_load4_128(in0 + off +  0, in1 + off +  0, in2 + off +  0, in3 + off +  0));
        x1 = _mm512_xor_si512(x1, zmm_load4_128(in0 + off + 16, in1 + off + 16, in2 + off + 16, in3 + off + 16));
        off += 32;
        for (int r = 0; r < 16; ++r) {
            CUBE_ROUND_512;
        }
    }

    const size_t rem = size - off;
    uint8_t b[4][32];
    const uint8_t *ins[4] = { in0, in1, in2, in3 };
    for (int l = 0; l < 4; ++l) {
        memset(b[l], 0, 32);
        if (rem > 0) {
            memcpy(b[l], ins[l] + off, rem);
        }
        b[l][rem] = 0x80;
    }
    x0 = _mm512_xor_si512(x0, zmm_load4_128(b[0] +  0, b[1] +  0, b[2] +  0, b[3] +  0));
    x1 = _mm512_xor_si512(x1, zmm_load4_128(b[0] + 16, b[1] + 16, b[2] + 16, b[3] + 16));
    for (int r = 0; r < 16; ++r) {
        CUBE_ROUND_512;
    }

    y3 = _mm512_xor_si512(y3, _mm512_broadcast_i32x4(_mm_set_epi32(1, 0, 0, 0)));
    for (int i = 0; i < 160; ++i) {
        CUBE_ROUND_512;
    }

    zmm_store4_128(out0 +  0, out1 +  0, out2 +  0, out3 +  0, x0);
    zmm_store4_128(out0 + 16, out1 + 16, out2 + 16, out3 + 16, x1);
    zmm_store4_128(out0 + 32, out1 + 32, out2 + 32, out3 + 32, x2);
    zmm_store4_128(out0 + 48, out1 + 48, out2 + 48, out3 + 48, x3);
}

#undef CUBE_ROUND_512

/* =========================================================================
 * 12. 4-Way AVX-512 Luffa-512 (full 16-lane V0..V3 in ZMM + 4-lane V4 in XMM)
 * ========================================================================= */

static const uint32_t LUFFA_IV_512[5][8] = {
    { 0x6d251e69U, 0x44b051e0U, 0x4eaa6fb4U, 0xdbf78465U, 0x6e292011U, 0x90152df4U, 0xee058139U, 0xdef610bbU },
    { 0xc3b44b95U, 0xd9d2f256U, 0x70eee9a0U, 0xde099fa3U, 0x5d9b0557U, 0x8fc944b3U, 0xcf1ccf0eU, 0x746cd581U },
    { 0xf7efc89dU, 0x5dba5781U, 0x04016ce5U, 0xad659c05U, 0x0306194fU, 0x666d1836U, 0x24aa230aU, 0x8b264ae7U },
    { 0x858075d5U, 0x36d79cceU, 0xe571f7d7U, 0x204b1f67U, 0x35870c6aU, 0x57e9e923U, 0x14bcb808U, 0x7cde72ceU },
    { 0x6c68e9beU, 0x5ec41e22U, 0xc825b7c7U, 0xaffb4363U, 0xf5df3999U, 0x0fc688f1U, 0xb07224ccU, 0x03e86ceaU }
};

static const uint32_t LUFFA_RC0_0123_512[8][4] = {
    { 0x303994a6U, 0xb6de10edU, 0xfc20d9d2U, 0xb213afa5U },
    { 0xc0e65299U, 0x70f47aaeU, 0x34552e25U, 0xc84ebe95U },
    { 0x6cc33a12U, 0x0707a3d4U, 0x7ad8818fU, 0x4e608a22U },
    { 0xdc56983eU, 0x1c1e8f51U, 0x8438764aU, 0x56d858feU },
    { 0x1e00108fU, 0x707a3d45U, 0xbb6de032U, 0x343b138fU },
    { 0x7800423dU, 0xaeb28562U, 0xedb780c8U, 0xd0ec4e3dU },
    { 0x8f5b7882U, 0xbaca1589U, 0xd9847356U, 0x2ceb4882U },
    { 0x96e1db12U, 0x40a46f3eU, 0xa2c78434U, 0xb3ad2208U }
};

static const uint32_t LUFFA_RC4_0123_512[8][4] = {
    { 0xe0337818U, 0x01685f3dU, 0xe25e72c1U, 0xe028c9bfU },
    { 0x441ba90dU, 0x05a17cf4U, 0xe623bb72U, 0x44756f91U },
    { 0x7f34d442U, 0xbd09cacaU, 0x5c58a4a4U, 0x7e8fce32U },
    { 0x9389217fU, 0xf4272b28U, 0x1e38e2e7U, 0x956548beU },
    { 0xe5a8bce6U, 0x144ae5ccU, 0x78e38b9dU, 0xfe191be2U },
    { 0x5274baf4U, 0xfaa7ae2bU, 0x27586719U, 0x3cb226e5U },
    { 0x26889ba7U, 0x2e48f1c1U, 0x36eda57fU, 0x5944a28eU },
    { 0x9a226e9dU, 0xb923c704U, 0x703aace7U, 0xa1c4c355U }
};

static const uint32_t LUFFA_RC40_512[8] = {
    0xf0d2e9e3U, 0xac11d7faU, 0x1bcb66f2U, 0x6f2d9bc9U,
    0x78602649U, 0x8edae952U, 0x3b6ba548U, 0xedae9520U
};

static const uint32_t LUFFA_RC44_512[8] = {
    0x5090d577U, 0x2d1925abU, 0xb46496acU, 0xd1925ab0U,
    0x29131ab6U, 0x0fc053c3U, 0x3f014f0cU, 0xfc053c31U
};

#define LUFFA_M2_512(dlo, dhi, slo, shi) do { \
    __m512i _s3 = _mm512_bsrli_epi128((slo), 12); \
    __m512i _s7 = _mm512_bsrli_epi128((shi), 12); \
    __m512i _nlo = _mm512_xor_si512(_mm512_bslli_epi128((slo), 4), _mm512_shuffle_epi32(_s7, (_MM_PERM_ENUM)0x10)); \
    __m512i _nhi = _mm512_ternarylogic_epi32(_mm512_bslli_epi128((shi), 4), _s3, _s7, 0x96); \
    (dlo) = _nlo; \
    (dhi) = _nhi; \
} while (0)

#define LUFFA_TRANSPOSE4_512(r0, r1, r2, r3) do { \
    __m512i _t0 = _mm512_unpacklo_epi32((r0), (r1)); \
    __m512i _t1 = _mm512_unpacklo_epi32((r2), (r3)); \
    __m512i _t2 = _mm512_unpackhi_epi32((r0), (r1)); \
    __m512i _t3 = _mm512_unpackhi_epi32((r2), (r3)); \
    (r0) = _mm512_unpacklo_epi64(_t0, _t1); \
    (r1) = _mm512_unpackhi_epi64(_t0, _t1); \
    (r2) = _mm512_unpacklo_epi64(_t2, _t3); \
    (r3) = _mm512_unpackhi_epi64(_t2, _t3); \
} while (0)

#define LUFFA_TRANSPOSE4_128(r0, r1, r2, r3) do { \
    __m128i _t0 = _mm_unpacklo_epi32((r0), (r1)); \
    __m128i _t1 = _mm_unpacklo_epi32((r2), (r3)); \
    __m128i _t2 = _mm_unpackhi_epi32((r0), (r1)); \
    __m128i _t3 = _mm_unpackhi_epi32((r2), (r3)); \
    (r0) = _mm_unpacklo_epi64(_t0, _t1); \
    (r1) = _mm_unpackhi_epi64(_t0, _t1); \
    (r2) = _mm_unpacklo_epi64(_t2, _t3); \
    (r3) = _mm_unpackhi_epi64(_t2, _t3); \
} while (0)

#define LUFFA_SUB_CRUMB_512(a0, a1, a2, a3) do { \
    __m512i _tmp = (a0); \
    (a0) = _mm512_ternarylogic_epi32((a3), (a0), (a1), 0x1E); /* a3 ^ (a0 | a1) */ \
    (a2) = _mm512_xor_si512((a2), (a3)); \
    (a3) = _mm512_and_si512((a3), _tmp); \
    (a1) = _mm512_ternarylogic_epi32((a1), (a3), (a3), 0xC3); /* ~(a1 ^ a3) */ \
    (a3) = _mm512_xor_si512((a3), (a2)); \
    (a2) = _mm512_ternarylogic_epi32((a1), (a2), (a0), 0x78); /* a1 ^ (a2 & a0) */ \
    (a0) = _mm512_ternarylogic_epi32((a0), (a0), (a0), 0x55); /* ~a0 */ \
    (a1) = _mm512_or_si512((a1), (a3)); \
    _tmp = _mm512_xor_si512(_tmp, (a1)); \
    (a3) = _mm512_xor_si512((a3), (a2)); \
    (a2) = _mm512_and_si512((a2), (a1)); \
    (a1) = _mm512_xor_si512((a1), (a0)); \
    (a0) = _tmp; \
} while (0)

#define LUFFA_MIX_WORD_512(u, v) do { \
    (v) = _mm512_xor_si512((v), (u)); \
    (u) = _mm512_xor_si512(_mm512_rol_epi32((u),  2), (v)); \
    (v) = _mm512_xor_si512(_mm512_rol_epi32((v), 14), (u)); \
    (u) = _mm512_xor_si512(_mm512_rol_epi32((u), 10), (v)); \
    (v) = _mm512_rol_epi32((v), 1); \
} while (0)

#define LUFFA_SUB_CRUMB_128VL(a0, a1, a2, a3) do { \
    __m128i _tmp = (a0); \
    (a0) = _mm_ternarylogic_epi32((a3), (a0), (a1), 0x1E); \
    (a2) = _mm_xor_si128((a2), (a3)); \
    (a3) = _mm_and_si128((a3), _tmp); \
    (a1) = _mm_ternarylogic_epi32((a1), (a3), (a3), 0xC3); \
    (a3) = _mm_xor_si128((a3), (a2)); \
    (a2) = _mm_ternarylogic_epi32((a1), (a2), (a0), 0x78); \
    (a0) = _mm_ternarylogic_epi32((a0), (a0), (a0), 0x55); \
    (a1) = _mm_or_si128((a1), (a3)); \
    _tmp = _mm_xor_si128(_tmp, (a1)); \
    (a3) = _mm_xor_si128((a3), (a2)); \
    (a2) = _mm_and_si128((a2), (a1)); \
    (a1) = _mm_xor_si128((a1), (a0)); \
    (a0) = _tmp; \
} while (0)

#define LUFFA_MIX_WORD_128VL(u, v) do { \
    (v) = _mm_xor_si128((v), (u)); \
    (u) = _mm_xor_si128(_mm_rol_epi32((u),  2), (v)); \
    (v) = _mm_xor_si128(_mm_rol_epi32((v), 14), (u)); \
    (u) = _mm_xor_si128(_mm_rol_epi32((u), 10), (v)); \
    (v) = _mm_rol_epi32((v), 1); \
} while (0)

static void luffa5_step_x4_avx512(__m512i vlo[5], __m512i vhi[5], __m512i mlo, __m512i mhi, int has_msg)
{
    __m512i alo = _mm512_ternarylogic_epi32(_mm512_ternarylogic_epi32(vlo[0], vlo[1], vlo[2], 0x96), vlo[3], vlo[4], 0x96);
    __m512i ahi = _mm512_ternarylogic_epi32(_mm512_ternarylogic_epi32(vhi[0], vhi[1], vhi[2], 0x96), vhi[3], vhi[4], 0x96);
    LUFFA_M2_512(alo, ahi, alo, ahi);

    for (int i = 0; i < 5; ++i) {
        vlo[i] = _mm512_xor_si512(vlo[i], alo);
        vhi[i] = _mm512_xor_si512(vhi[i], ahi);
    }

    __m512i blo, bhi;
    LUFFA_M2_512(blo, bhi, vlo[0], vhi[0]);
    blo = _mm512_xor_si512(blo, vlo[1]);
    bhi = _mm512_xor_si512(bhi, vhi[1]);

    LUFFA_M2_512(vlo[1], vhi[1], vlo[1], vhi[1]);
    vlo[1] = _mm512_xor_si512(vlo[1], vlo[2]); vhi[1] = _mm512_xor_si512(vhi[1], vhi[2]);
    LUFFA_M2_512(vlo[2], vhi[2], vlo[2], vhi[2]);
    vlo[2] = _mm512_xor_si512(vlo[2], vlo[3]); vhi[2] = _mm512_xor_si512(vhi[2], vhi[3]);
    LUFFA_M2_512(vlo[3], vhi[3], vlo[3], vhi[3]);
    vlo[3] = _mm512_xor_si512(vlo[3], vlo[4]); vhi[3] = _mm512_xor_si512(vhi[3], vhi[4]);
    LUFFA_M2_512(vlo[4], vhi[4], vlo[4], vhi[4]);
    vlo[4] = _mm512_xor_si512(vlo[4], vlo[0]); vhi[4] = _mm512_xor_si512(vhi[4], vhi[0]);
    LUFFA_M2_512(vlo[0], vhi[0], blo, bhi);
    vlo[0] = _mm512_xor_si512(vlo[0], vlo[4]); vhi[0] = _mm512_xor_si512(vhi[0], vhi[4]);
    LUFFA_M2_512(vlo[4], vhi[4], vlo[4], vhi[4]);
    vlo[4] = _mm512_xor_si512(vlo[4], vlo[3]); vhi[4] = _mm512_xor_si512(vhi[4], vhi[3]);
    LUFFA_M2_512(vlo[3], vhi[3], vlo[3], vhi[3]);
    vlo[3] = _mm512_xor_si512(vlo[3], vlo[2]); vhi[3] = _mm512_xor_si512(vhi[3], vhi[2]);
    LUFFA_M2_512(vlo[2], vhi[2], vlo[2], vhi[2]);
    vlo[2] = _mm512_xor_si512(vlo[2], vlo[1]); vhi[2] = _mm512_xor_si512(vhi[2], vhi[1]);
    LUFFA_M2_512(vlo[1], vhi[1], vlo[1], vhi[1]);
    vlo[1] = _mm512_xor_si512(vlo[1], blo);    vhi[1] = _mm512_xor_si512(vhi[1], bhi);

    if (has_msg) {
        vlo[0] = _mm512_xor_si512(vlo[0], mlo); vhi[0] = _mm512_xor_si512(vhi[0], mhi);
        LUFFA_M2_512(mlo, mhi, mlo, mhi);
        vlo[1] = _mm512_xor_si512(vlo[1], mlo); vhi[1] = _mm512_xor_si512(vhi[1], mhi);
        LUFFA_M2_512(mlo, mhi, mlo, mhi);
        vlo[2] = _mm512_xor_si512(vlo[2], mlo); vhi[2] = _mm512_xor_si512(vhi[2], mhi);
        LUFFA_M2_512(mlo, mhi, mlo, mhi);
        vlo[3] = _mm512_xor_si512(vlo[3], mlo); vhi[3] = _mm512_xor_si512(vhi[3], mhi);
        LUFFA_M2_512(mlo, mhi, mlo, mhi);
        vlo[4] = _mm512_xor_si512(vlo[4], mlo); vhi[4] = _mm512_xor_si512(vhi[4], mhi);
    }

    /* TWEAK5 */
    vhi[1] = _mm512_rol_epi32(vhi[1], 1);
    vhi[2] = _mm512_rol_epi32(vhi[2], 2);
    vhi[3] = _mm512_rol_epi32(vhi[3], 3);
    vhi[4] = _mm512_rol_epi32(vhi[4], 4);

    /* P5: 4x4-way ZMM for V0..V3 */
    __m512i w0 = vlo[0], w1 = vlo[1], w2 = vlo[2], w3 = vlo[3];
    __m512i w4 = vhi[0], w5 = vhi[1], w6 = vhi[2], w7 = vhi[3];
    LUFFA_TRANSPOSE4_512(w0, w1, w2, w3);
    LUFFA_TRANSPOSE4_512(w4, w5, w6, w7);

    for (int r = 0; r < 8; ++r) {
        LUFFA_SUB_CRUMB_512(w0, w1, w2, w3);
        LUFFA_SUB_CRUMB_512(w5, w6, w7, w4);
        LUFFA_MIX_WORD_512(w0, w4);
        LUFFA_MIX_WORD_512(w1, w5);
        LUFFA_MIX_WORD_512(w2, w6);
        LUFFA_MIX_WORD_512(w3, w7);
        w0 = _mm512_xor_si512(w0, zmm_bcast128(LUFFA_RC0_0123_512[r]));
        w4 = _mm512_xor_si512(w4, zmm_bcast128(LUFFA_RC4_0123_512[r]));
    }

    LUFFA_TRANSPOSE4_512(w0, w1, w2, w3);
    LUFFA_TRANSPOSE4_512(w4, w5, w6, w7);
    vlo[0] = w0; vlo[1] = w1; vlo[2] = w2; vlo[3] = w3;
    vhi[0] = w4; vhi[1] = w5; vhi[2] = w6; vhi[3] = w7;

    /* P5: full 4-way XMM (AVX-512VL) for all 4 V4 chains */
    __m128i s0 = _mm512_castsi512_si128(vlo[4]);
    __m128i s1 = _mm512_extracti32x4_epi32(vlo[4], 1);
    __m128i s2 = _mm512_extracti32x4_epi32(vlo[4], 2);
    __m128i s3 = _mm512_extracti32x4_epi32(vlo[4], 3);
    __m128i s4 = _mm512_castsi512_si128(vhi[4]);
    __m128i s5 = _mm512_extracti32x4_epi32(vhi[4], 1);
    __m128i s6 = _mm512_extracti32x4_epi32(vhi[4], 2);
    __m128i s7 = _mm512_extracti32x4_epi32(vhi[4], 3);
    LUFFA_TRANSPOSE4_128(s0, s1, s2, s3);
    LUFFA_TRANSPOSE4_128(s4, s5, s6, s7);

    for (int r = 0; r < 8; ++r) {
        LUFFA_SUB_CRUMB_128VL(s0, s1, s2, s3);
        LUFFA_SUB_CRUMB_128VL(s5, s6, s7, s4);
        LUFFA_MIX_WORD_128VL(s0, s4);
        LUFFA_MIX_WORD_128VL(s1, s5);
        LUFFA_MIX_WORD_128VL(s2, s6);
        LUFFA_MIX_WORD_128VL(s3, s7);
        s0 = _mm_xor_si128(s0, _mm_set1_epi32((int)LUFFA_RC40_512[r]));
        s4 = _mm_xor_si128(s4, _mm_set1_epi32((int)LUFFA_RC44_512[r]));
    }

    LUFFA_TRANSPOSE4_128(s0, s1, s2, s3);
    LUFFA_TRANSPOSE4_128(s4, s5, s6, s7);
    vlo[4] = zmm_pack4_128(s0, s1, s2, s3);
    vhi[4] = zmm_pack4_128(s4, s5, s6, s7);
}

#undef LUFFA_M2_512
#undef LUFFA_TRANSPOSE4_512
#undef LUFFA_TRANSPOSE4_128
#undef LUFFA_SUB_CRUMB_512
#undef LUFFA_MIX_WORD_512
#undef LUFFA_SUB_CRUMB_128VL
#undef LUFFA_MIX_WORD_128VL

static inline void luffa5_extract_x4_be32(
    const __m512i vlo[5], const __m512i vhi[5], __m512i bswap,
    uint8_t *o0, uint8_t *o1, uint8_t *o2, uint8_t *o3)
{
    __m512i rlo = _mm512_ternarylogic_epi32(_mm512_ternarylogic_epi32(vlo[0], vlo[1], vlo[2], 0x96), vlo[3], vlo[4], 0x96);
    __m512i rhi = _mm512_ternarylogic_epi32(_mm512_ternarylogic_epi32(vhi[0], vhi[1], vhi[2], 0x96), vhi[3], vhi[4], 0x96);
    zmm_store4_128(o0 +  0, o1 +  0, o2 +  0, o3 +  0, _mm512_shuffle_epi8(rlo, bswap));
    zmm_store4_128(o0 + 16, o1 + 16, o2 + 16, o3 + 16, _mm512_shuffle_epi8(rhi, bswap));
}

void xmrig_luffa512_x4_avx512(
    const uint8_t *in0, const uint8_t *in1, const uint8_t *in2, const uint8_t *in3,
    size_t size,
    uint8_t *out0, uint8_t *out1, uint8_t *out2, uint8_t *out3)
{
    static const uint8_t BSWAP32[16] = { 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12 };
    const __m512i bswap = zmm_bcast128(BSWAP32);

    __m512i vlo[5], vhi[5];
    for (int i = 0; i < 5; ++i) {
        vlo[i] = zmm_bcast128(LUFFA_IV_512[i] + 0);
        vhi[i] = zmm_bcast128(LUFFA_IV_512[i] + 4);
    }

    size_t off = 0;
    while (size - off >= 32) {
        __m512i mlo = _mm512_shuffle_epi8(zmm_load4_128(in0 + off +  0, in1 + off +  0, in2 + off +  0, in3 + off +  0), bswap);
        __m512i mhi = _mm512_shuffle_epi8(zmm_load4_128(in0 + off + 16, in1 + off + 16, in2 + off + 16, in3 + off + 16), bswap);
        luffa5_step_x4_avx512(vlo, vhi, mlo, mhi, 1);
        off += 32;
    }

    const size_t rem = size - off;
    uint8_t b[4][32];
    const uint8_t *ins[4] = { in0, in1, in2, in3 };
    for (int l = 0; l < 4; ++l) {
        memset(b[l], 0, 32);
        if (rem > 0) {
            memcpy(b[l], ins[l] + off, rem);
        }
        b[l][rem] = 0x80;
    }
    __m512i mlo = _mm512_shuffle_epi8(zmm_load4_128(b[0] +  0, b[1] +  0, b[2] +  0, b[3] +  0), bswap);
    __m512i mhi = _mm512_shuffle_epi8(zmm_load4_128(b[0] + 16, b[1] + 16, b[2] + 16, b[3] + 16), bswap);
    luffa5_step_x4_avx512(vlo, vhi, mlo, mhi, 1);

    const __m512i zero = _mm512_setzero_si512();
    luffa5_step_x4_avx512(vlo, vhi, zero, zero, 0);
    luffa5_extract_x4_be32(vlo, vhi, bswap, out0 +  0, out1 +  0, out2 +  0, out3 +  0);

    luffa5_step_x4_avx512(vlo, vhi, zero, zero, 0);
    luffa5_extract_x4_be32(vlo, vhi, bswap, out0 + 32, out1 + 32, out2 + 32, out3 + 32);
}

/* =========================================================================
 * 13. 4-Way AVX-512 Hamsi-512 (native vprold + vpternlogd)
 * ========================================================================= */

static const uint32_t HAMSI_IV512_512[16] = {
    0x73746565U, 0x6c706172U, 0x6b204172U, 0x656e6265U,
    0x72672031U, 0x302c2062U, 0x75732032U, 0x3434362cU,
    0x20422d33U, 0x30303120U, 0x4c657576U, 0x656e2d48U,
    0x65766572U, 0x6c65652cU, 0x2042656cU, 0x6769756dU
};

static const uint32_t HAMSI_ALPHA_N_512[32] = {
    0xff00f0f0U, 0xccccaaaaU, 0xf0f0ccccU, 0xff00aaaaU, 0xccccaaaaU, 0xf0f0ff00U, 0xaaaaccccU, 0xf0f0ff00U,
    0xf0f0ccccU, 0xaaaaff00U, 0xccccff00U, 0xaaaaf0f0U, 0xaaaaf0f0U, 0xff00ccccU, 0xccccf0f0U, 0xff00aaaaU,
    0xccccaaaaU, 0xff00f0f0U, 0xff00aaaaU, 0xf0f0ccccU, 0xf0f0ff00U, 0xccccaaaaU, 0xf0f0ff00U, 0xaaaaccccU,
    0xaaaaff00U, 0xf0f0ccccU, 0xaaaaf0f0U, 0xccccff00U, 0xff00ccccU, 0xaaaaf0f0U, 0xff00aaaaU, 0xccccf0f0U
};

static const uint32_t HAMSI_ALPHA_F_512[32] = {
    0xcaf9639cU, 0x0ff0f9c0U, 0x639c0ff0U, 0xcaf9f9c0U, 0x0ff0f9c0U, 0x639ccaf9U, 0xf9c00ff0U, 0x639ccaf9U,
    0x639c0ff0U, 0xf9c0caf9U, 0x0ff0caf9U, 0xf9c0639cU, 0xf9c0639cU, 0xcaf90ff0U, 0x0ff0639cU, 0xcaf9f9c0U,
    0x0ff0f9c0U, 0xcaf9639cU, 0xcaf9f9c0U, 0x639c0ff0U, 0x639ccaf9U, 0x0ff0f9c0U, 0x639ccaf9U, 0xf9c00ff0U,
    0xf9c0caf9U, 0x639c0ff0U, 0xf9c0639cU, 0x0ff0caf9U, 0xcaf90ff0U, 0xf9c0639cU, 0xcaf9f9c0U, 0x0ff0639cU
};

#define HAMSI_SBOX_512(a, b, c, d) do { \
    __m512i _t = (a); \
    (a) = _mm512_ternarylogic_epi32((d), (a), (c), 0x78); \
    (c) = _mm512_ternarylogic_epi32((c), (b), (a), 0x96); \
    (d) = _mm512_ternarylogic_epi32((b), (d), _t,  0x1E); \
    _t  = _mm512_xor_si512(_t, (c)); \
    (b) = (d); \
    (d) = _mm512_ternarylogic_epi32((a), (d), _t,  0x1E); \
    _t  = _mm512_ternarylogic_epi32(_t,  (a), (b), 0x78); \
    (b) = _mm512_ternarylogic_epi32((b), (d), _t,  0x96); \
    (a) = (c); \
    (c) = (b); \
    (b) = (d); \
    (d) = _mm512_ternarylogic_epi32(_t, _t, _t, 0x55); \
} while (0)

#define HAMSI_L_512(a, b, c, d) do { \
    (a) = _mm512_rol_epi32((a), 13); \
    (c) = _mm512_rol_epi32((c),  3); \
    (b) = _mm512_ternarylogic_epi32((b), (a), (c), 0x96); \
    (d) = _mm512_ternarylogic_epi32((d), (c), _mm512_slli_epi32((a), 3), 0x96); \
    (b) = _mm512_rol_epi32((b),  1); \
    (d) = _mm512_rol_epi32((d),  7); \
    (a) = _mm512_ternarylogic_epi32((a), (b), (d), 0x96); \
    (c) = _mm512_ternarylogic_epi32((c), (d), _mm512_slli_epi32((b), 7), 0x96); \
    (a) = _mm512_rol_epi32((a),  5); \
    (c) = _mm512_rol_epi32((c), 22); \
} while (0)

#define HAMSI_SHUF_PS_512(a, b, imm) \
    _mm512_castps_si512(_mm512_shuffle_ps(_mm512_castsi512_ps(a), _mm512_castsi512_ps(b), (imm)))

#define HAMSI_TRANSPOSE4_512(r0, r1, r2, r3, o0, o1, o2, o3) do { \
    __m512i _t0 = _mm512_unpacklo_epi32((r0), (r1)); \
    __m512i _t1 = _mm512_unpackhi_epi32((r0), (r1)); \
    __m512i _t2 = _mm512_unpacklo_epi32((r2), (r3)); \
    __m512i _t3 = _mm512_unpackhi_epi32((r2), (r3)); \
    (o0) = _mm512_unpacklo_epi64(_t0, _t2); \
    (o1) = _mm512_unpackhi_epi64(_t0, _t2); \
    (o2) = _mm512_unpacklo_epi64(_t1, _t3); \
    (o3) = _mm512_unpackhi_epi64(_t1, _t3); \
} while (0)

static void hamsi512_block_x4_avx512(
    __m512i cv[4], const uint8_t *b0, const uint8_t *b1, const uint8_t *b2, const uint8_t *b3,
    const uint32_t *alpha, int rounds)
{
    const uint32_t *p0 = HAMSI512_T4[0][b0[0] >> 4];
    const uint32_t *p1 = HAMSI512_T4[0][b1[0] >> 4];
    const uint32_t *p2 = HAMSI512_T4[0][b2[0] >> 4];
    const uint32_t *p3 = HAMSI512_T4[0][b3[0] >> 4];
    __m512i mv0 = zmm_load4_128(p0 +  0, p1 +  0, p2 +  0, p3 +  0);
    __m512i mv1 = zmm_load4_128(p0 +  4, p1 +  4, p2 +  4, p3 +  4);
    __m512i mv2 = zmm_load4_128(p0 +  8, p1 +  8, p2 +  8, p3 +  8);
    __m512i mv3 = zmm_load4_128(p0 + 12, p1 + 12, p2 + 12, p3 + 12);

    p0 = HAMSI512_T4[1][b0[0] & 0x0F];
    p1 = HAMSI512_T4[1][b1[0] & 0x0F];
    p2 = HAMSI512_T4[1][b2[0] & 0x0F];
    p3 = HAMSI512_T4[1][b3[0] & 0x0F];
    mv0 = _mm512_xor_si512(mv0, zmm_load4_128(p0 +  0, p1 +  0, p2 +  0, p3 +  0));
    mv1 = _mm512_xor_si512(mv1, zmm_load4_128(p0 +  4, p1 +  4, p2 +  4, p3 +  4));
    mv2 = _mm512_xor_si512(mv2, zmm_load4_128(p0 +  8, p1 +  8, p2 +  8, p3 +  8));
    mv3 = _mm512_xor_si512(mv3, zmm_load4_128(p0 + 12, p1 + 12, p2 + 12, p3 + 12));

    for (int i = 1; i < 8; ++i) {
        const uint32_t *hi0 = HAMSI512_T4[i * 2][b0[i] >> 4];
        const uint32_t *hi1 = HAMSI512_T4[i * 2][b1[i] >> 4];
        const uint32_t *hi2 = HAMSI512_T4[i * 2][b2[i] >> 4];
        const uint32_t *hi3 = HAMSI512_T4[i * 2][b3[i] >> 4];
        const uint32_t *lo0 = HAMSI512_T4[i * 2 + 1][b0[i] & 0x0F];
        const uint32_t *lo1 = HAMSI512_T4[i * 2 + 1][b1[i] & 0x0F];
        const uint32_t *lo2 = HAMSI512_T4[i * 2 + 1][b2[i] & 0x0F];
        const uint32_t *lo3 = HAMSI512_T4[i * 2 + 1][b3[i] & 0x0F];
        mv0 = _mm512_ternarylogic_epi32(mv0, zmm_load4_128(hi0 +  0, hi1 +  0, hi2 +  0, hi3 +  0), zmm_load4_128(lo0 +  0, lo1 +  0, lo2 +  0, lo3 +  0), 0x96);
        mv1 = _mm512_ternarylogic_epi32(mv1, zmm_load4_128(hi0 +  4, hi1 +  4, hi2 +  4, hi3 +  4), zmm_load4_128(lo0 +  4, lo1 +  4, lo2 +  4, lo3 +  4), 0x96);
        mv2 = _mm512_ternarylogic_epi32(mv2, zmm_load4_128(hi0 +  8, hi1 +  8, hi2 +  8, hi3 +  8), zmm_load4_128(lo0 +  8, lo1 +  8, lo2 +  8, lo3 +  8), 0x96);
        mv3 = _mm512_ternarylogic_epi32(mv3, zmm_load4_128(hi0 + 12, hi1 + 12, hi2 + 12, hi3 + 12), zmm_load4_128(lo0 + 12, lo1 + 12, lo2 + 12, lo3 + 12), 0x96);
    }

    __m512i r0a = _mm512_unpacklo_epi64(mv0, cv[0]);
    __m512i r0b = _mm512_unpackhi_epi64(mv0, cv[0]);
    __m512i r1a = _mm512_unpacklo_epi64(cv[1], mv1);
    __m512i r1b = _mm512_unpackhi_epi64(cv[1], mv1);
    __m512i r2a = _mm512_unpacklo_epi64(mv2, cv[2]);
    __m512i r2b = _mm512_unpackhi_epi64(mv2, cv[2]);
    __m512i r3a = _mm512_unpacklo_epi64(cv[3], mv3);
    __m512i r3b = _mm512_unpackhi_epi64(cv[3], mv3);

    const __m512i a0 = zmm_bcast128(alpha +  0);
    const __m512i a1 = zmm_bcast128(alpha +  4);
    const __m512i a2 = zmm_bcast128(alpha +  8);
    const __m512i a3 = zmm_bcast128(alpha + 12);
    const __m512i a4 = zmm_bcast128(alpha + 16);
    const __m512i a5 = zmm_bcast128(alpha + 20);
    const __m512i a6 = zmm_bcast128(alpha + 24);
    const __m512i a7 = zmm_bcast128(alpha + 28);

    for (int r = 0; r < rounds; ++r) {
        r0a = _mm512_ternarylogic_epi32(r0a, a0, _mm512_broadcast_i32x4(_mm_set_epi32(0, 0, r, 0)), 0x96);
        r0b = _mm512_xor_si512(r0b, a1);
        r1a = _mm512_xor_si512(r1a, a2);
        r1b = _mm512_xor_si512(r1b, a3);
        r2a = _mm512_xor_si512(r2a, a4);
        r2b = _mm512_xor_si512(r2b, a5);
        r3a = _mm512_xor_si512(r3a, a6);
        r3b = _mm512_xor_si512(r3b, a7);

        HAMSI_SBOX_512(r0a, r1a, r2a, r3a);
        HAMSI_SBOX_512(r0b, r1b, r2b, r3b);

        __m512i t1a = _mm512_alignr_epi8(r1b, r1a, 4);
        __m512i t1b = _mm512_alignr_epi8(r1a, r1b, 4);
        __m512i t2a = _mm512_alignr_epi8(r2b, r2a, 8);
        __m512i t2b = _mm512_alignr_epi8(r2a, r2b, 8);
        __m512i t3a = _mm512_alignr_epi8(r3b, r3a, 12);
        __m512i t3b = _mm512_alignr_epi8(r3a, r3b, 12);

        HAMSI_L_512(r0a, t1a, t2a, t3a);
        HAMSI_L_512(r0b, t1b, t2b, t3b);

        r1a = _mm512_alignr_epi8(t1a, t1b, 12);
        r1b = _mm512_alignr_epi8(t1b, t1a, 12);
        r2a = _mm512_alignr_epi8(t2a, t2b, 8);
        r2b = _mm512_alignr_epi8(t2b, t2a, 8);
        r3a = _mm512_alignr_epi8(t3a, t3b, 4);
        r3b = _mm512_alignr_epi8(t3b, t3a, 4);

        __m512i p0v = HAMSI_SHUF_PS_512(r0a, r0b, _MM_SHUFFLE(3, 1, 2, 0));
        __m512i p1v = HAMSI_SHUF_PS_512(r1a, r1b, _MM_SHUFFLE(2, 0, 3, 1));
        __m512i p2v = HAMSI_SHUF_PS_512(r2a, r2b, _MM_SHUFFLE(2, 1, 3, 0));
        __m512i p3v = HAMSI_SHUF_PS_512(r3a, r3b, _MM_SHUFFLE(3, 0, 2, 1));

        __m512i qa, qb, qc, qd;
        HAMSI_TRANSPOSE4_512(p0v, p1v, p2v, p3v, qa, qb, qc, qd);
        HAMSI_L_512(qa, qb, qc, qd);
        HAMSI_TRANSPOSE4_512(qa, qb, qc, qd, p0v, p1v, p2v, p3v);

        r0a = _mm512_shuffle_epi32(HAMSI_SHUF_PS_512(p0v, r0a, _MM_SHUFFLE(3, 1, 1, 0)), (_MM_PERM_ENUM)_MM_SHUFFLE(3, 1, 2, 0));
        r0b = _mm512_shuffle_epi32(HAMSI_SHUF_PS_512(p0v, r0b, _MM_SHUFFLE(2, 0, 3, 2)), (_MM_PERM_ENUM)_MM_SHUFFLE(1, 3, 0, 2));
        r1a = _mm512_shuffle_epi32(HAMSI_SHUF_PS_512(p1v, r1a, _MM_SHUFFLE(2, 0, 1, 0)), (_MM_PERM_ENUM)_MM_SHUFFLE(1, 3, 0, 2));
        r1b = _mm512_shuffle_epi32(HAMSI_SHUF_PS_512(p1v, r1b, _MM_SHUFFLE(3, 1, 3, 2)), (_MM_PERM_ENUM)_MM_SHUFFLE(3, 1, 2, 0));
        r2a = _mm512_shuffle_epi32(HAMSI_SHUF_PS_512(p2v, r2a, _MM_SHUFFLE(2, 1, 1, 0)), (_MM_PERM_ENUM)_MM_SHUFFLE(1, 3, 2, 0));
        r2b = _mm512_shuffle_epi32(HAMSI_SHUF_PS_512(p2v, r2b, _MM_SHUFFLE(3, 0, 3, 2)), (_MM_PERM_ENUM)_MM_SHUFFLE(3, 1, 0, 2));
        r3a = _mm512_shuffle_epi32(HAMSI_SHUF_PS_512(p3v, r3a, _MM_SHUFFLE(3, 0, 1, 0)), (_MM_PERM_ENUM)_MM_SHUFFLE(3, 1, 0, 2));
        r3b = _mm512_shuffle_epi32(HAMSI_SHUF_PS_512(p3v, r3b, _MM_SHUFFLE(2, 1, 3, 2)), (_MM_PERM_ENUM)_MM_SHUFFLE(1, 3, 2, 0));
    }

    cv[0] = _mm512_xor_si512(cv[0], r0a);
    cv[1] = _mm512_xor_si512(cv[1], r0b);
    cv[2] = _mm512_xor_si512(cv[2], r2a);
    cv[3] = _mm512_xor_si512(cv[3], r2b);
}

#undef HAMSI_SBOX_512
#undef HAMSI_L_512
#undef HAMSI_SHUF_PS_512
#undef HAMSI_TRANSPOSE4_512

void xmrig_hamsi512_x4_avx512(
    const uint8_t *in0, const uint8_t *in1, const uint8_t *in2, const uint8_t *in3,
    size_t size,
    uint8_t *out0, uint8_t *out1, uint8_t *out2, uint8_t *out3)
{
    static const uint8_t BSWAP32[16] = { 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12 };
    __m512i cv[4];
    cv[0] = zmm_bcast128(HAMSI_IV512_512 +  0);
    cv[1] = zmm_bcast128(HAMSI_IV512_512 +  4);
    cv[2] = zmm_bcast128(HAMSI_IV512_512 +  8);
    cv[3] = zmm_bcast128(HAMSI_IV512_512 + 12);

    size_t off = 0;
    while (size - off >= 8) {
        hamsi512_block_x4_avx512(cv, in0 + off, in1 + off, in2 + off, in3 + off, HAMSI_ALPHA_N_512, 6);
        off += 8;
    }

    const size_t rem = size - off;
    uint8_t p[4][8];
    const uint8_t *ins[4] = { in0, in1, in2, in3 };
    for (int l = 0; l < 4; ++l) {
        memset(p[l], 0, 8);
        if (rem > 0) {
            memcpy(p[l], ins[l] + off, rem);
        }
        p[l][rem] = 0x80;
    }
    hamsi512_block_x4_avx512(cv, p[0], p[1], p[2], p[3], HAMSI_ALPHA_N_512, 6);

    uint8_t pad[8];
    store_be64_512(pad, (uint64_t)size * 8ULL);
    hamsi512_block_x4_avx512(cv, pad, pad, pad, pad, HAMSI_ALPHA_F_512, 12);

    const __m512i bswap = zmm_bcast128(BSWAP32);
    for (int i = 0; i < 4; ++i) {
        zmm_store4_128(out0 + i * 16, out1 + i * 16, out2 + i * 16, out3 + i * 16, _mm512_shuffle_epi8(cv[i], bswap));
    }
}

/* =========================================================================
 * 14. 4-Way AVX-512 SIMD-512 (4x256-pt NTT + 4x128-bit Feistel + vpternlogd)
 * ========================================================================= */

static const int16_t SIMD_TW16_512[16] = {
       1,   60,    2,  120,    4,  -17,    8,  -34,
      16,  -68,   32,  121,   64,  -15,  128,  -30
};

static const int16_t SIMD_TW32_512[32] = {
       1,   46,   60,  -67,    2,   92,  120,  123,
       4,  -73,  -17,  -11,    8,  111,  -34,  -22,
      16,  -35,  -68,  -44,   32,  -70,  121,  -88,
      64,  117,  -15,   81,  128,  -23,  -30,  -95
};

static const int16_t SIMD_TW64_512[64] = {
       1, -118,   46,  -31,   60,  116,  -67,  -61,
       2,   21,   92,  -62,  120,  -25,  123, -122,
       4,   42,  -73, -124,  -17,  -50,  -11,   13,
       8,   84,  111,    9,  -34, -100,  -22,   26,
      16,  -89,  -35,   18,  -68,   57,  -44,   52,
      32,   79,  -70,   36,  121,  114,  -88,  104,
      64,  -99,  117,   72,  -15,  -29,   81,  -49,
     128,   59,  -23, -113,  -30,  -58,  -95,  -98
};

static const int16_t SIMD_TW128_512[128] = {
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

static const int16_t SIMD_YOFF_N_512[256] = {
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

static const int16_t SIMD_YOFF_F_512[256] = {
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

static const uint32_t SIMD_IV512_512[32] = {
    0x0BA16B95U, 0x72F999ADU, 0x9FECC2AEU, 0xBA3264FCU,
    0x5E894929U, 0x8E9F30E5U, 0x2F1DAA37U, 0xF0F2C558U,
    0xAC506643U, 0xA90635A5U, 0xE25B878BU, 0xAAB7878FU,
    0x88817F7AU, 0x0A02892BU, 0x559A7550U, 0x598F657EU,
    0x7EEF60A1U, 0x6B70E3E8U, 0x9C1714D1U, 0xB958E2A8U,
    0xAB02675EU, 0xED1C014FU, 0xCD8D65BBU, 0xFDB7A257U,
    0x09254899U, 0xD699C7BCU, 0x9019B6DCU, 0x2B9022E4U,
    0x8FA14956U, 0x21BF9BD3U, 0xB94D0943U, 0x6FFDDC22U
};

static inline __m512i simd_red257_s16_512(__m512i x)
{
    const __m512i lo = _mm512_and_si512(x, _mm512_set1_epi16(0x00FF));
    const __m512i hi = _mm512_srai_epi16(x, 8);
    const __m512i y  = _mm512_sub_epi16(lo, hi);
    const __mmask32 gt = _mm512_cmpgt_epi16_mask(y, _mm512_set1_epi16(128));
    return _mm512_mask_sub_epi16(y, gt, y, _mm512_set1_epi16(257));
}

static inline __m128i simd_fft8_lane_512(const uint8_t *x, size_t xb, size_t xs)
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
    return _mm_setr_epi16(
        (int16_t)(a0 + b0), (int16_t)(a1 + b1), (int16_t)(a2 + b2), (int16_t)(a3 + b3),
        (int16_t)(a0 - b0), (int16_t)(a1 - b1), (int16_t)(a2 - b2), (int16_t)(a3 - b3));
}

static inline __m512i simd_fft8_vec_x4(
    const uint8_t *x0, const uint8_t *x1, const uint8_t *x2, const uint8_t *x3, size_t xb, size_t xs)
{
    return simd_red257_s16_512(zmm_pack4_128(
        simd_fft8_lane_512(x0, xb, xs),
        simd_fft8_lane_512(x1, xb, xs),
        simd_fft8_lane_512(x2, xb, xs),
        simd_fft8_lane_512(x3, xb, xs)));
}

static inline void simd_fft16_vec_x4(
    const uint8_t *x0, const uint8_t *x1, const uint8_t *x2, const uint8_t *x3,
    size_t xb, size_t xs, __m512i *qv)
{
    static const int16_t POW2[8] = { 1, 2, 4, 8, 16, 32, 64, 128 };
    const __m512i pow2 = zmm_bcast128(POW2);
    const __m512i d1 = simd_fft8_vec_x4(x0, x1, x2, x3, xb, xs << 1);
    const __m512i d2 = simd_fft8_vec_x4(x0, x1, x2, x3, xb + xs, xs << 1);
    const __m512i t  = simd_red257_s16_512(_mm512_mullo_epi16(d2, pow2));
    qv[0] = simd_red257_s16_512(_mm512_add_epi16(d1, t));
    qv[1] = simd_red257_s16_512(_mm512_sub_epi16(d1, t));
}

static inline void simd_fft_stage_x4(__m512i *qv, size_t base, size_t half_vecs, const int16_t *tw)
{
    for (size_t u = 0; u < half_vecs; ++u) {
        const __m512i m = qv[base + u];
        const __m512i n = qv[base + u + half_vecs];
        const __m512i w = zmm_bcast128(tw + u * 8);
        const __m512i t = simd_red257_s16_512(_mm512_mullo_epi16(n, w));
        qv[base + u]             = simd_red257_s16_512(_mm512_add_epi16(m, t));
        qv[base + u + half_vecs] = simd_red257_s16_512(_mm512_sub_epi16(m, t));
    }
}

static void simd_fft256_x4_avx512(
    const uint8_t *x0, const uint8_t *x1, const uint8_t *x2, const uint8_t *x3, int last, __m512i qv[32])
{
    static const uint8_t LEAF_OFF[16] = {
        0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15
    };
    for (size_t i = 0; i < 16; ++i) {
        simd_fft16_vec_x4(x0, x1, x2, x3, LEAF_OFF[i], 16, qv + i * 2);
    }
    for (size_t b = 0; b < 32; b += 4) {
        simd_fft_stage_x4(qv, b, 2, SIMD_TW16_512);
    }
    for (size_t b = 0; b < 32; b += 8) {
        simd_fft_stage_x4(qv, b, 4, SIMD_TW32_512);
    }
    simd_fft_stage_x4(qv,  0, 8, SIMD_TW64_512);
    simd_fft_stage_x4(qv, 16, 8, SIMD_TW64_512);
    simd_fft_stage_x4(qv,  0, 16, SIMD_TW128_512);

    const int16_t *yoff = last ? SIMD_YOFF_F_512 : SIMD_YOFF_N_512;
    for (size_t i = 0; i < 32; ++i) {
        qv[i] = simd_red257_s16_512(_mm512_add_epi16(qv[i], zmm_bcast128(yoff + i * 8)));
    }
}

static inline void simd_perm_pp8_512(int pp8, __m512i t0, __m512i t1, __m512i *o0, __m512i *o1)
{
    if (pp8 & 4) {
        __m512i tmp = t0; t0 = t1; t1 = tmp;
    }
    switch (pp8 & 3) {
    case 1:
        *o0 = _mm512_shuffle_epi32(t0, (_MM_PERM_ENUM)_MM_SHUFFLE(2, 3, 0, 1));
        *o1 = _mm512_shuffle_epi32(t1, (_MM_PERM_ENUM)_MM_SHUFFLE(2, 3, 0, 1));
        break;
    case 2:
        *o0 = _mm512_shuffle_epi32(t0, (_MM_PERM_ENUM)_MM_SHUFFLE(1, 0, 3, 2));
        *o1 = _mm512_shuffle_epi32(t1, (_MM_PERM_ENUM)_MM_SHUFFLE(1, 0, 3, 2));
        break;
    case 3:
        *o0 = _mm512_shuffle_epi32(t0, (_MM_PERM_ENUM)_MM_SHUFFLE(0, 1, 2, 3));
        *o1 = _mm512_shuffle_epi32(t1, (_MM_PERM_ENUM)_MM_SHUFFLE(0, 1, 2, 3));
        break;
    default:
        *o0 = t0;
        *o1 = t1;
        break;
    }
}

#define SIMD_STEP_IF_512(w0, w1, r, s, pp8) do { \
    const __m512i tA0 = _mm512_rol_epi32(A0, (r)); \
    const __m512i tA1 = _mm512_rol_epi32(A1, (r)); \
    __m512i pA0, pA1; \
    simd_perm_pp8_512((pp8), tA0, tA1, &pA0, &pA1); \
    const __m512i tt0 = _mm512_add_epi32(_mm512_add_epi32(D0, (w0)), _mm512_ternarylogic_epi32(A0, B0, C0, 0xCA)); \
    const __m512i tt1 = _mm512_add_epi32(_mm512_add_epi32(D1, (w1)), _mm512_ternarylogic_epi32(A1, B1, C1, 0xCA)); \
    A0 = _mm512_add_epi32(_mm512_rol_epi32(tt0, (s)), pA0); \
    A1 = _mm512_add_epi32(_mm512_rol_epi32(tt1, (s)), pA1); \
    D0 = C0; D1 = C1; C0 = B0; C1 = B1; B0 = tA0; B1 = tA1; \
} while (0)

#define SIMD_STEP_MAJ_512(w0, w1, r, s, pp8) do { \
    const __m512i tA0 = _mm512_rol_epi32(A0, (r)); \
    const __m512i tA1 = _mm512_rol_epi32(A1, (r)); \
    __m512i pA0, pA1; \
    simd_perm_pp8_512((pp8), tA0, tA1, &pA0, &pA1); \
    const __m512i tt0 = _mm512_add_epi32(_mm512_add_epi32(D0, (w0)), _mm512_ternarylogic_epi32(A0, B0, C0, 0xE8)); \
    const __m512i tt1 = _mm512_add_epi32(_mm512_add_epi32(D1, (w1)), _mm512_ternarylogic_epi32(A1, B1, C1, 0xE8)); \
    A0 = _mm512_add_epi32(_mm512_rol_epi32(tt0, (s)), pA0); \
    A1 = _mm512_add_epi32(_mm512_rol_epi32(tt1, (s)), pA1); \
    D0 = C0; D1 = C1; C0 = B0; C1 = B1; B0 = tA0; B1 = tA1; \
} while (0)

static void simd_compress_big_x4_avx512(
    __m512i S[8], const uint8_t *b0, const uint8_t *b1, const uint8_t *b2, const uint8_t *b3, int last)
{
    static const uint8_t EVOD[16] = { 0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15 };
    __m512i qv[32];
    simd_fft256_x4_avx512(b0, b1, b2, b3, last, qv);

    const __m512i S0 = S[0], S1 = S[1], S2 = S[2], S3 = S[3];
    const __m512i S4 = S[4], S5 = S[5], S6 = S[6], S7 = S[7];

    __m512i A0 = _mm512_xor_si512(S0, zmm_load4_128(b0 +   0, b1 +   0, b2 +   0, b3 +   0));
    __m512i A1 = _mm512_xor_si512(S1, zmm_load4_128(b0 +  16, b1 +  16, b2 +  16, b3 +  16));
    __m512i B0 = _mm512_xor_si512(S2, zmm_load4_128(b0 +  32, b1 +  32, b2 +  32, b3 +  32));
    __m512i B1 = _mm512_xor_si512(S3, zmm_load4_128(b0 +  48, b1 +  48, b2 +  48, b3 +  48));
    __m512i C0 = _mm512_xor_si512(S4, zmm_load4_128(b0 +  64, b1 +  64, b2 +  64, b3 +  64));
    __m512i C1 = _mm512_xor_si512(S5, zmm_load4_128(b0 +  80, b1 +  80, b2 +  80, b3 +  80));
    __m512i D0 = _mm512_xor_si512(S6, zmm_load4_128(b0 +  96, b1 +  96, b2 +  96, b3 +  96));
    __m512i D1 = _mm512_xor_si512(S7, zmm_load4_128(b0 + 112, b1 + 112, b2 + 112, b3 + 112));

    const __m512i m185 = _mm512_set1_epi16(185);
    const __m512i m233 = _mm512_set1_epi16(233);
    __m512i q185[32], q233[32];
    for (size_t i = 0; i < 32; ++i) {
        q185[i] = _mm512_mullo_epi16(qv[i], m185);
        q233[i] = _mm512_mullo_epi16(qv[i], m233);
    }

    SIMD_STEP_IF_512 (q185[ 8], q185[ 9],  3, 23, 1);
    SIMD_STEP_IF_512 (q185[12], q185[13], 23, 17, 6);
    SIMD_STEP_IF_512 (q185[ 0], q185[ 1], 17, 27, 2);
    SIMD_STEP_IF_512 (q185[ 4], q185[ 5], 27,  3, 3);
    SIMD_STEP_MAJ_512(q185[14], q185[15],  3, 23, 5);
    SIMD_STEP_MAJ_512(q185[10], q185[11], 23, 17, 7);
    SIMD_STEP_MAJ_512(q185[ 6], q185[ 7], 17, 27, 4);
    SIMD_STEP_MAJ_512(q185[ 2], q185[ 3], 27,  3, 1);

    SIMD_STEP_IF_512 (q185[30], q185[31], 28, 19, 6);
    SIMD_STEP_IF_512 (q185[22], q185[23], 19, 22, 2);
    SIMD_STEP_IF_512 (q185[24], q185[25], 22,  7, 3);
    SIMD_STEP_IF_512 (q185[16], q185[17],  7, 28, 5);
    SIMD_STEP_MAJ_512(q185[18], q185[19], 28, 19, 7);
    SIMD_STEP_MAJ_512(q185[26], q185[27], 19, 22, 4);
    SIMD_STEP_MAJ_512(q185[20], q185[21], 22,  7, 1);
    SIMD_STEP_MAJ_512(q185[28], q185[29],  7, 28, 6);

    const __m512i shuf_evod = zmm_bcast128(EVOD);
    __m512i q233_ev[16], q233_od[16];
    for (size_t k = 0; k < 16; ++k) {
        const __m512i t0 = _mm512_shuffle_epi8(q233[2 * k + 0], shuf_evod);
        const __m512i t1 = _mm512_shuffle_epi8(q233[2 * k + 1], shuf_evod);
        q233_ev[k] = _mm512_unpacklo_epi64(t0, t1);
        q233_od[k] = _mm512_unpackhi_epi64(t0, t1);
    }

    SIMD_STEP_IF_512 (_mm512_unpacklo_epi16(q233_ev[1], q233_ev[ 9]), _mm512_unpackhi_epi16(q233_ev[1], q233_ev[ 9]), 29,  9, 2);
    SIMD_STEP_IF_512 (_mm512_unpacklo_epi16(q233_ev[2], q233_ev[10]), _mm512_unpackhi_epi16(q233_ev[2], q233_ev[10]),  9, 15, 3);
    SIMD_STEP_IF_512 (_mm512_unpacklo_epi16(q233_ev[7], q233_ev[15]), _mm512_unpackhi_epi16(q233_ev[7], q233_ev[15]), 15,  5, 5);
    SIMD_STEP_IF_512 (_mm512_unpacklo_epi16(q233_ev[4], q233_ev[12]), _mm512_unpackhi_epi16(q233_ev[4], q233_ev[12]),  5, 29, 7);
    SIMD_STEP_MAJ_512(_mm512_unpacklo_epi16(q233_ev[6], q233_ev[14]), _mm512_unpackhi_epi16(q233_ev[6], q233_ev[14]), 29,  9, 4);
    SIMD_STEP_MAJ_512(_mm512_unpacklo_epi16(q233_ev[5], q233_ev[13]), _mm512_unpackhi_epi16(q233_ev[5], q233_ev[13]),  9, 15, 1);
    SIMD_STEP_MAJ_512(_mm512_unpacklo_epi16(q233_ev[0], q233_ev[ 8]), _mm512_unpackhi_epi16(q233_ev[0], q233_ev[ 8]), 15,  5, 6);
    SIMD_STEP_MAJ_512(_mm512_unpacklo_epi16(q233_ev[3], q233_ev[11]), _mm512_unpackhi_epi16(q233_ev[3], q233_ev[11]),  5, 29, 2);

    SIMD_STEP_IF_512 (_mm512_unpacklo_epi16(q233_od[6], q233_od[14]), _mm512_unpackhi_epi16(q233_od[6], q233_od[14]),  4, 13, 3);
    SIMD_STEP_IF_512 (_mm512_unpacklo_epi16(q233_od[0], q233_od[ 8]), _mm512_unpackhi_epi16(q233_od[0], q233_od[ 8]), 13, 10, 5);
    SIMD_STEP_IF_512 (_mm512_unpacklo_epi16(q233_od[1], q233_od[ 9]), _mm512_unpackhi_epi16(q233_od[1], q233_od[ 9]), 10, 25, 7);
    SIMD_STEP_IF_512 (_mm512_unpacklo_epi16(q233_od[7], q233_od[15]), _mm512_unpackhi_epi16(q233_od[7], q233_od[15]), 25,  4, 4);
    SIMD_STEP_MAJ_512(_mm512_unpacklo_epi16(q233_od[3], q233_od[11]), _mm512_unpackhi_epi16(q233_od[3], q233_od[11]),  4, 13, 1);
    SIMD_STEP_MAJ_512(_mm512_unpacklo_epi16(q233_od[5], q233_od[13]), _mm512_unpackhi_epi16(q233_od[5], q233_od[13]), 13, 10, 6);
    SIMD_STEP_MAJ_512(_mm512_unpacklo_epi16(q233_od[4], q233_od[12]), _mm512_unpackhi_epi16(q233_od[4], q233_od[12]), 10, 25, 2);
    SIMD_STEP_MAJ_512(_mm512_unpacklo_epi16(q233_od[2], q233_od[10]), _mm512_unpackhi_epi16(q233_od[2], q233_od[10]), 25,  4, 3);

    SIMD_STEP_IF_512(S0, S1,  4, 13, 5);
    SIMD_STEP_IF_512(S2, S3, 13, 10, 7);
    SIMD_STEP_IF_512(S4, S5, 10, 25, 4);
    SIMD_STEP_IF_512(S6, S7, 25,  4, 1);

    S[0] = A0; S[1] = A1; S[2] = B0; S[3] = B1;
    S[4] = C0; S[5] = C1; S[6] = D0; S[7] = D1;
}

#undef SIMD_STEP_IF_512
#undef SIMD_STEP_MAJ_512

void xmrig_simd512_x4_avx512(
    const uint8_t *in0, const uint8_t *in1, const uint8_t *in2, const uint8_t *in3,
    size_t size,
    uint8_t *out0, uint8_t *out1, uint8_t *out2, uint8_t *out3)
{
    __m512i S[8];
    for (int i = 0; i < 8; ++i) {
        S[i] = zmm_bcast128(SIMD_IV512_512 + i * 4);
    }

    const uint64_t total_bits = (uint64_t)size * 8ULL;
    size_t off = 0;
    while (size - off >= 128) {
        simd_compress_big_x4_avx512(S, in0 + off, in1 + off, in2 + off, in3 + off, 0);
        off += 128;
    }

    const size_t rem = size - off;
    uint8_t b[4][128];
    const uint8_t *ins[4] = { in0, in1, in2, in3 };
    if (rem > 0) {
        for (int l = 0; l < 4; ++l) {
            memset(b[l], 0, 128);
            memcpy(b[l], ins[l] + off, rem);
        }
        simd_compress_big_x4_avx512(S, b[0], b[1], b[2], b[3], 0);
    }

    memset(b[0], 0, 128);
    store_le64_512(b[0], total_bits);
    simd_compress_big_x4_avx512(S, b[0], b[0], b[0], b[0], 1);

    for (int i = 0; i < 4; ++i) {
        zmm_store4_128(out0 + i * 16, out1 + i * 16, out2 + i * 16, out3 + i * 16, S[i]);
    }
}

#else

typedef int xmrig_sph_simd_avx512_unused;

#endif /* XMRIG_GHOSTRIDER_AVX512 */
