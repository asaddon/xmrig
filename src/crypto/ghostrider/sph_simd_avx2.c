/*
 * Multi-way AVX2 SIMD hash kernels for GhostRider and Flex on x86-64 CPUs:
 * - 4-way AVX2: Keccak-512 (0x01 & Flex 0x06), Flex Keccak-256 (0x06),
 *               Blake-512, BMW-512, Skein-512
 * - 8-way / 4-way AVX2: Shabal-512
 * - 2-way AVX2: JH-512, CubeHash-512, Luffa-512, Hamsi-512
 *
 * Compiled in its own translation unit with -O3 -mavx2 (/O2 /arch:AVX2) and
 * strictly runtime-dispatched via Cpu::info()->hasAVX2().
 */

#include "sph_simd_avx2.h"

#ifdef XMRIG_GHOSTRIDER_AVX2

#include <string.h>
#include <immintrin.h>
#include "sph_hamsi_t4.h"

static inline uint32_t load_le32_avx2(const uint8_t *p)
{
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint64_t load_le64_avx2(const uint8_t *p)
{
    uint64_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint64_t load_be64_avx2(const uint8_t *p)
{
    return ((uint64_t)p[0] << 56) | ((uint64_t)p[1] << 48)
         | ((uint64_t)p[2] << 40) | ((uint64_t)p[3] << 32)
         | ((uint64_t)p[4] << 24) | ((uint64_t)p[5] << 16)
         | ((uint64_t)p[6] <<  8) |  (uint64_t)p[7];
}

static inline void store_be64_avx2(uint8_t *p, uint64_t v)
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

static inline void store_le64_avx2(uint8_t *p, uint64_t v)
{
    memcpy(p, &v, sizeof(v));
}

static inline __m256i rotl32_avx2(__m256i x, int n)
{
    return _mm256_or_si256(_mm256_slli_epi32(x, n), _mm256_srli_epi32(x, 32 - n));
}

static inline __m256i rotl64_avx2(__m256i x, int n)
{
    return _mm256_or_si256(_mm256_slli_epi64(x, n), _mm256_srli_epi64(x, 64 - n));
}

static inline __m256i rotr64_avx2(__m256i x, int n)
{
    return _mm256_or_si256(_mm256_srli_epi64(x, n), _mm256_slli_epi64(x, 64 - n));
}

/* =========================================================================
 * 1. 4-Way AVX2 Keccak-f1600 (GhostRider 0x01 & Flex 0x06)
 * ========================================================================= */

static const uint64_t KECCAK_RC_X4[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL, 0x8000000080008000ULL,
    0x000000000000808bULL, 0x0000000080000001ULL, 0x8000000080008081ULL, 0x8000000000008009ULL,
    0x000000000000008aULL, 0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
    0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL, 0x8000000000008003ULL,
    0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800aULL, 0x800000008000000aULL,
    0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL
};

#define ROL64_AVX2(x, n) _mm256_or_si256(_mm256_slli_epi64((x), (n)), _mm256_srli_epi64((x), 64 - (n)))
#define XOR_AVX2(a, b)   _mm256_xor_si256((a), (b))
#define CHI_AVX2(a, b, c) _mm256_xor_si256((a), _mm256_andnot_si256((b), (c)))

static void keccakf1600_x4_avx2(__m256i st[25])
{
    __m256i Aba = st[ 0], Abe = st[ 1], Abi = st[ 2], Abo = st[ 3], Abu = st[ 4];
    __m256i Aga = st[ 5], Age = st[ 6], Agi = st[ 7], Ago = st[ 8], Agu = st[ 9];
    __m256i Aka = st[10], Ake = st[11], Aki = st[12], Ako = st[13], Aku = st[14];
    __m256i Ama = st[15], Ame = st[16], Ami = st[17], Amo = st[18], Amu = st[19];
    __m256i Asa = st[20], Ase = st[21], Asi = st[22], Aso = st[23], Asu = st[24];

    for (int r = 0; r < 24; r += 2) {
        __m256i BCa = XOR_AVX2(XOR_AVX2(Aba, Aga), XOR_AVX2(Aka, XOR_AVX2(Ama, Asa)));
        __m256i BCe = XOR_AVX2(XOR_AVX2(Abe, Age), XOR_AVX2(Ake, XOR_AVX2(Ame, Ase)));
        __m256i BCi = XOR_AVX2(XOR_AVX2(Abi, Agi), XOR_AVX2(Aki, XOR_AVX2(Ami, Asi)));
        __m256i BCo = XOR_AVX2(XOR_AVX2(Abo, Ago), XOR_AVX2(Ako, XOR_AVX2(Amo, Aso)));
        __m256i BCu = XOR_AVX2(XOR_AVX2(Abu, Agu), XOR_AVX2(Aku, XOR_AVX2(Amu, Asu)));

        __m256i Da = XOR_AVX2(BCu, ROL64_AVX2(BCe, 1));
        __m256i De = XOR_AVX2(BCa, ROL64_AVX2(BCi, 1));
        __m256i Di = XOR_AVX2(BCe, ROL64_AVX2(BCo, 1));
        __m256i Do = XOR_AVX2(BCi, ROL64_AVX2(BCu, 1));
        __m256i Du = XOR_AVX2(BCo, ROL64_AVX2(BCa, 1));

        BCa = XOR_AVX2(Aba, Da);
        BCe = ROL64_AVX2(XOR_AVX2(Age, De), 44);
        BCi = ROL64_AVX2(XOR_AVX2(Aki, Di), 43);
        BCo = ROL64_AVX2(XOR_AVX2(Amo, Do), 21);
        BCu = ROL64_AVX2(XOR_AVX2(Asu, Du), 14);
        __m256i Eba = XOR_AVX2(CHI_AVX2(BCa, BCe, BCi), _mm256_set1_epi64x((long long)KECCAK_RC_X4[r]));
        __m256i Ebe = CHI_AVX2(BCe, BCi, BCo);
        __m256i Ebi = CHI_AVX2(BCi, BCo, BCu);
        __m256i Ebo = CHI_AVX2(BCo, BCu, BCa);
        __m256i Ebu = CHI_AVX2(BCu, BCa, BCe);

        BCa = ROL64_AVX2(XOR_AVX2(Abo, Do), 28);
        BCe = ROL64_AVX2(XOR_AVX2(Agu, Du), 20);
        BCi = ROL64_AVX2(XOR_AVX2(Aka, Da),  3);
        BCo = ROL64_AVX2(XOR_AVX2(Ame, De), 45);
        BCu = ROL64_AVX2(XOR_AVX2(Asi, Di), 61);
        __m256i Ega = CHI_AVX2(BCa, BCe, BCi);
        __m256i Ege = CHI_AVX2(BCe, BCi, BCo);
        __m256i Egi = CHI_AVX2(BCi, BCo, BCu);
        __m256i Ego = CHI_AVX2(BCo, BCu, BCa);
        __m256i Egu = CHI_AVX2(BCu, BCa, BCe);

        BCa = ROL64_AVX2(XOR_AVX2(Abe, De),  1);
        BCe = ROL64_AVX2(XOR_AVX2(Agi, Di),  6);
        BCi = ROL64_AVX2(XOR_AVX2(Ako, Do), 25);
        BCo = ROL64_AVX2(XOR_AVX2(Amu, Du),  8);
        BCu = ROL64_AVX2(XOR_AVX2(Asa, Da), 18);
        __m256i Eka = CHI_AVX2(BCa, BCe, BCi);
        __m256i Eke = CHI_AVX2(BCe, BCi, BCo);
        __m256i Eki = CHI_AVX2(BCi, BCo, BCu);
        __m256i Eko = CHI_AVX2(BCo, BCu, BCa);
        __m256i Eku = CHI_AVX2(BCu, BCa, BCe);

        BCa = ROL64_AVX2(XOR_AVX2(Abu, Du), 27);
        BCe = ROL64_AVX2(XOR_AVX2(Aga, Da), 36);
        BCi = ROL64_AVX2(XOR_AVX2(Ake, De), 10);
        BCo = ROL64_AVX2(XOR_AVX2(Ami, Di), 15);
        BCu = ROL64_AVX2(XOR_AVX2(Aso, Do), 56);
        __m256i Ema = CHI_AVX2(BCa, BCe, BCi);
        __m256i Eme = CHI_AVX2(BCe, BCi, BCo);
        __m256i Emi = CHI_AVX2(BCi, BCo, BCu);
        __m256i Emo = CHI_AVX2(BCo, BCu, BCa);
        __m256i Emu = CHI_AVX2(BCu, BCa, BCe);

        BCa = ROL64_AVX2(XOR_AVX2(Abi, Di), 62);
        BCe = ROL64_AVX2(XOR_AVX2(Ago, Do), 55);
        BCi = ROL64_AVX2(XOR_AVX2(Aku, Du), 39);
        BCo = ROL64_AVX2(XOR_AVX2(Ama, Da), 41);
        BCu = ROL64_AVX2(XOR_AVX2(Ase, De),  2);
        __m256i Esa = CHI_AVX2(BCa, BCe, BCi);
        __m256i Ese = CHI_AVX2(BCe, BCi, BCo);
        __m256i Esi = CHI_AVX2(BCi, BCo, BCu);
        __m256i Eso = CHI_AVX2(BCo, BCu, BCa);
        __m256i Esu = CHI_AVX2(BCu, BCa, BCe);

        BCa = XOR_AVX2(XOR_AVX2(Eba, Ega), XOR_AVX2(Eka, XOR_AVX2(Ema, Esa)));
        BCe = XOR_AVX2(XOR_AVX2(Ebe, Ege), XOR_AVX2(Eke, XOR_AVX2(Eme, Ese)));
        BCi = XOR_AVX2(XOR_AVX2(Ebi, Egi), XOR_AVX2(Eki, XOR_AVX2(Emi, Esi)));
        BCo = XOR_AVX2(XOR_AVX2(Ebo, Ego), XOR_AVX2(Eko, XOR_AVX2(Emo, Eso)));
        BCu = XOR_AVX2(XOR_AVX2(Ebu, Egu), XOR_AVX2(Eku, XOR_AVX2(Emu, Esu)));

        Da = XOR_AVX2(BCu, ROL64_AVX2(BCe, 1));
        De = XOR_AVX2(BCa, ROL64_AVX2(BCi, 1));
        Di = XOR_AVX2(BCe, ROL64_AVX2(BCo, 1));
        Do = XOR_AVX2(BCi, ROL64_AVX2(BCu, 1));
        Du = XOR_AVX2(BCo, ROL64_AVX2(BCa, 1));

        BCa = XOR_AVX2(Eba, Da);
        BCe = ROL64_AVX2(XOR_AVX2(Ege, De), 44);
        BCi = ROL64_AVX2(XOR_AVX2(Eki, Di), 43);
        BCo = ROL64_AVX2(XOR_AVX2(Emo, Do), 21);
        BCu = ROL64_AVX2(XOR_AVX2(Esu, Du), 14);
        Aba = XOR_AVX2(CHI_AVX2(BCa, BCe, BCi), _mm256_set1_epi64x((long long)KECCAK_RC_X4[r + 1]));
        Abe = CHI_AVX2(BCe, BCi, BCo);
        Abi = CHI_AVX2(BCi, BCo, BCu);
        Abo = CHI_AVX2(BCo, BCu, BCa);
        Abu = CHI_AVX2(BCu, BCa, BCe);

        BCa = ROL64_AVX2(XOR_AVX2(Ebo, Do), 28);
        BCe = ROL64_AVX2(XOR_AVX2(Egu, Du), 20);
        BCi = ROL64_AVX2(XOR_AVX2(Eka, Da),  3);
        BCo = ROL64_AVX2(XOR_AVX2(Eme, De), 45);
        BCu = ROL64_AVX2(XOR_AVX2(Esi, Di), 61);
        Aga = CHI_AVX2(BCa, BCe, BCi);
        Age = CHI_AVX2(BCe, BCi, BCo);
        Agi = CHI_AVX2(BCi, BCo, BCu);
        Ago = CHI_AVX2(BCo, BCu, BCa);
        Agu = CHI_AVX2(BCu, BCa, BCe);

        BCa = ROL64_AVX2(XOR_AVX2(Ebe, De),  1);
        BCe = ROL64_AVX2(XOR_AVX2(Egi, Di),  6);
        BCi = ROL64_AVX2(XOR_AVX2(Eko, Do), 25);
        BCo = ROL64_AVX2(XOR_AVX2(Emu, Du),  8);
        BCu = ROL64_AVX2(XOR_AVX2(Esa, Da), 18);
        Aka = CHI_AVX2(BCa, BCe, BCi);
        Ake = CHI_AVX2(BCe, BCi, BCo);
        Aki = CHI_AVX2(BCi, BCo, BCu);
        Ako = CHI_AVX2(BCo, BCu, BCa);
        Aku = CHI_AVX2(BCu, BCa, BCe);

        BCa = ROL64_AVX2(XOR_AVX2(Ebu, Du), 27);
        BCe = ROL64_AVX2(XOR_AVX2(Ega, Da), 36);
        BCi = ROL64_AVX2(XOR_AVX2(Eke, De), 10);
        BCo = ROL64_AVX2(XOR_AVX2(Emi, Di), 15);
        BCu = ROL64_AVX2(XOR_AVX2(Eso, Do), 56);
        Ama = CHI_AVX2(BCa, BCe, BCi);
        Ame = CHI_AVX2(BCe, BCi, BCo);
        Ami = CHI_AVX2(BCi, BCo, BCu);
        Amo = CHI_AVX2(BCo, BCu, BCa);
        Amu = CHI_AVX2(BCu, BCa, BCe);

        BCa = ROL64_AVX2(XOR_AVX2(Ebi, Di), 62);
        BCe = ROL64_AVX2(XOR_AVX2(Ego, Do), 55);
        BCi = ROL64_AVX2(XOR_AVX2(Eku, Du), 39);
        BCo = ROL64_AVX2(XOR_AVX2(Ema, Da), 41);
        BCu = ROL64_AVX2(XOR_AVX2(Ese, De),  2);
        Asa = CHI_AVX2(BCa, BCe, BCi);
        Ase = CHI_AVX2(BCe, BCi, BCo);
        Asi = CHI_AVX2(BCi, BCo, BCu);
        Aso = CHI_AVX2(BCo, BCu, BCa);
        Asu = CHI_AVX2(BCu, BCa, BCe);
    }

    st[ 0] = Aba; st[ 1] = Abe; st[ 2] = Abi; st[ 3] = Abo; st[ 4] = Abu;
    st[ 5] = Aga; st[ 6] = Age; st[ 7] = Agi; st[ 8] = Ago; st[ 9] = Agu;
    st[10] = Aka; st[11] = Ake; st[12] = Aki; st[13] = Ako; st[14] = Aku;
    st[15] = Ama; st[16] = Ame; st[17] = Ami; st[18] = Amo; st[19] = Amu;
    st[20] = Asa; st[21] = Ase; st[22] = Asi; st[23] = Aso; st[24] = Asu;
}

#undef ROL64_AVX2
#undef XOR_AVX2
#undef CHI_AVX2

static inline void absorb_block_x4(
    __m256i st[25],
    const uint8_t *p0, const uint8_t *p1, const uint8_t *p2, const uint8_t *p3,
    size_t rate_lanes)
{
    for (size_t i = 0; i < rate_lanes; ++i) {
        const size_t off = i * 8;
        __m256i v = _mm256_set_epi64x(
            (long long)load_le64_avx2(p3 + off),
            (long long)load_le64_avx2(p2 + off),
            (long long)load_le64_avx2(p1 + off),
            (long long)load_le64_avx2(p0 + off)
        );
        st[i] = _mm256_xor_si256(st[i], v);
    }
    keccakf1600_x4_avx2(st);
}

static inline void keccak_x4_common(
    const uint8_t *in0, const uint8_t *in1, const uint8_t *in2, const uint8_t *in3,
    size_t size,
    uint8_t *out0, uint8_t *out1, uint8_t *out2, uint8_t *out3,
    size_t rate_bytes, size_t out_lanes, uint8_t domain_byte)
{
    __m256i st[25];
    const __m256i zero = _mm256_setzero_si256();
    for (int i = 0; i < 25; ++i) {
        st[i] = zero;
    }

    const size_t rate_lanes = rate_bytes / 8;
    size_t off = 0;
    while (size - off >= rate_bytes) {
        absorb_block_x4(st, in0 + off, in1 + off, in2 + off, in3 + off, rate_lanes);
        off += rate_bytes;
    }

    const size_t rem = size - off;
    uint8_t b0[136], b1[136], b2[136], b3[136];
    memset(b0, 0, rate_bytes);
    memset(b1, 0, rate_bytes);
    memset(b2, 0, rate_bytes);
    memset(b3, 0, rate_bytes);
    if (rem > 0) {
        memcpy(b0, in0 + off, rem);
        memcpy(b1, in1 + off, rem);
        memcpy(b2, in2 + off, rem);
        memcpy(b3, in3 + off, rem);
    }
    b0[rem] = domain_byte; b0[rate_bytes - 1] |= 0x80;
    b1[rem] = domain_byte; b1[rate_bytes - 1] |= 0x80;
    b2[rem] = domain_byte; b2[rate_bytes - 1] |= 0x80;
    b3[rem] = domain_byte; b3[rate_bytes - 1] |= 0x80;
    absorb_block_x4(st, b0, b1, b2, b3, rate_lanes);

    for (size_t i = 0; i < out_lanes; ++i) {
        uint64_t lanes[4];
        _mm256_storeu_si256((__m256i *)lanes, st[i]);
        memcpy(out0 + i * 8, &lanes[0], 8);
        memcpy(out1 + i * 8, &lanes[1], 8);
        memcpy(out2 + i * 8, &lanes[2], 8);
        memcpy(out3 + i * 8, &lanes[3], 8);
    }
}

void xmrig_flex_keccak512_x4_avx2(
    const uint8_t *in0, const uint8_t *in1, const uint8_t *in2, const uint8_t *in3,
    size_t size,
    uint8_t *out0, uint8_t *out1, uint8_t *out2, uint8_t *out3)
{
    keccak_x4_common(in0, in1, in2, in3, size, out0, out1, out2, out3, 72, 8, 0x06);
}

void xmrig_flex_keccak256_x4_avx2(
    const uint8_t *in0, const uint8_t *in1, const uint8_t *in2, const uint8_t *in3,
    size_t size,
    uint8_t *out0, uint8_t *out1, uint8_t *out2, uint8_t *out3)
{
    keccak_x4_common(in0, in1, in2, in3, size, out0, out1, out2, out3, 136, 4, 0x06);
}

void xmrig_keccak512_x4_avx2(
    const uint8_t *in0, const uint8_t *in1, const uint8_t *in2, const uint8_t *in3,
    size_t size,
    uint8_t *out0, uint8_t *out1, uint8_t *out2, uint8_t *out3)
{
    keccak_x4_common(in0, in1, in2, in3, size, out0, out1, out2, out3, 72, 8, 0x01);
}

/* =========================================================================
 * 2. 4-Way AVX2 Blake-512
 * ========================================================================= */

static const uint64_t BLAKE_IV512[8] = {
    0x6A09E667F3BCC908ULL, 0xBB67AE8584CAA73BULL,
    0x3C6EF372FE94F82BULL, 0xA54FF53A5F1D36F1ULL,
    0x510E527FADE682D1ULL, 0x9B05688C2B3E6C1FULL,
    0x1F83D9ABFB41BD6BULL, 0x5BE0CD19137E2179ULL
};

static const uint64_t BLAKE_C512[16] = {
    0x243F6A8885A308D3ULL, 0x13198A2E03707344ULL,
    0xA4093822299F31D0ULL, 0x082EFA98EC4E6C89ULL,
    0x452821E638D01377ULL, 0xBE5466CF34E90C6CULL,
    0xC0AC29B7C97C50DDULL, 0x3F84D5B5B5470917ULL,
    0x9216D5D98979FB1BULL, 0xD1310BA698DFB5ACULL,
    0x2FFD72DBD01ADFB7ULL, 0xB8E1AFED6A267E96ULL,
    0xBA7C9045F12C7F99ULL, 0x24A19947B3916CF7ULL,
    0x0801F2E2858EFC16ULL, 0x636920D871574E69ULL
};

static const uint8_t BLAKE_SIGMA[16][16] = {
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

#define BLAKE_G_AVX2(a, b, c, d, i0, i1) do { \
    __m256i _mc0 = _mm256_xor_si256(M[i0], _mm256_set1_epi64x((long long)BLAKE_C512[i1])); \
    (a) = _mm256_add_epi64(_mm256_add_epi64((a), (b)), _mc0); \
    (d) = _mm256_shuffle_epi32(_mm256_xor_si256((d), (a)), _MM_SHUFFLE(2, 3, 0, 1)); \
    (c) = _mm256_add_epi64((c), (d)); \
    (b) = rotr64_avx2(_mm256_xor_si256((b), (c)), 25); \
    __m256i _mc1 = _mm256_xor_si256(M[i1], _mm256_set1_epi64x((long long)BLAKE_C512[i0])); \
    (a) = _mm256_add_epi64(_mm256_add_epi64((a), (b)), _mc1); \
    (d) = _mm256_shuffle_epi8(_mm256_xor_si256((d), (a)), rot16); \
    (c) = _mm256_add_epi64((c), (d)); \
    (b) = rotr64_avx2(_mm256_xor_si256((b), (c)), 11); \
} while (0)

static void blake512_compress_x4_avx2(
    __m256i H[8],
    const uint8_t *b0, const uint8_t *b1, const uint8_t *b2, const uint8_t *b3,
    uint64_t t0, uint64_t t1)
{
    __m256i M[16];
    for (int i = 0; i < 16; ++i) {
        const size_t off = (size_t)i * 8;
        M[i] = _mm256_set_epi64x(
            (long long)load_be64_avx2(b3 + off),
            (long long)load_be64_avx2(b2 + off),
            (long long)load_be64_avx2(b1 + off),
            (long long)load_be64_avx2(b0 + off));
    }

    const __m256i rot16 = _mm256_set_epi8(
        9, 8, 15, 14, 13, 12, 11, 10, 1, 0, 7, 6, 5, 4, 3, 2,
        9, 8, 15, 14, 13, 12, 11, 10, 1, 0, 7, 6, 5, 4, 3, 2);

    __m256i v0  = H[0], v1  = H[1], v2  = H[2], v3  = H[3];
    __m256i v4  = H[4], v5  = H[5], v6  = H[6], v7  = H[7];
    __m256i v8  = _mm256_set1_epi64x((long long)BLAKE_C512[0]);
    __m256i v9  = _mm256_set1_epi64x((long long)BLAKE_C512[1]);
    __m256i v10 = _mm256_set1_epi64x((long long)BLAKE_C512[2]);
    __m256i v11 = _mm256_set1_epi64x((long long)BLAKE_C512[3]);
    __m256i v12 = _mm256_set1_epi64x((long long)(t0 ^ BLAKE_C512[4]));
    __m256i v13 = _mm256_set1_epi64x((long long)(t0 ^ BLAKE_C512[5]));
    __m256i v14 = _mm256_set1_epi64x((long long)(t1 ^ BLAKE_C512[6]));
    __m256i v15 = _mm256_set1_epi64x((long long)(t1 ^ BLAKE_C512[7]));

    for (int r = 0; r < 16; ++r) {
        const uint8_t *s = BLAKE_SIGMA[r];
        BLAKE_G_AVX2(v0, v4, v8,  v12, s[ 0], s[ 1]);
        BLAKE_G_AVX2(v1, v5, v9,  v13, s[ 2], s[ 3]);
        BLAKE_G_AVX2(v2, v6, v10, v14, s[ 4], s[ 5]);
        BLAKE_G_AVX2(v3, v7, v11, v15, s[ 6], s[ 7]);
        BLAKE_G_AVX2(v0, v5, v10, v15, s[ 8], s[ 9]);
        BLAKE_G_AVX2(v1, v6, v11, v12, s[10], s[11]);
        BLAKE_G_AVX2(v2, v7, v8,  v13, s[12], s[13]);
        BLAKE_G_AVX2(v3, v4, v9,  v14, s[14], s[15]);
    }

    H[0] = _mm256_xor_si256(H[0], _mm256_xor_si256(v0, v8));
    H[1] = _mm256_xor_si256(H[1], _mm256_xor_si256(v1, v9));
    H[2] = _mm256_xor_si256(H[2], _mm256_xor_si256(v2, v10));
    H[3] = _mm256_xor_si256(H[3], _mm256_xor_si256(v3, v11));
    H[4] = _mm256_xor_si256(H[4], _mm256_xor_si256(v4, v12));
    H[5] = _mm256_xor_si256(H[5], _mm256_xor_si256(v5, v13));
    H[6] = _mm256_xor_si256(H[6], _mm256_xor_si256(v6, v14));
    H[7] = _mm256_xor_si256(H[7], _mm256_xor_si256(v7, v15));
}

#undef BLAKE_G_AVX2

void xmrig_blake512_x4_avx2(
    const uint8_t *in0, const uint8_t *in1, const uint8_t *in2, const uint8_t *in3,
    size_t size,
    uint8_t *out0, uint8_t *out1, uint8_t *out2, uint8_t *out3)
{
    __m256i H[8];
    for (int i = 0; i < 8; ++i) {
        H[i] = _mm256_set1_epi64x((long long)BLAKE_IV512[i]);
    }

    size_t off = 0;
    uint64_t t0 = 0, t1 = 0;
    while (size - off >= 128) {
        t0 += 1024;
        if (t0 < 1024) {
            ++t1;
        }
        blake512_compress_x4_avx2(H, in0 + off, in1 + off, in2 + off, in3 + off, t0, t1);
        off += 128;
    }

    const size_t rem = size - off;
    const uint64_t total_bits = (uint64_t)size * 8ULL;
    uint8_t b0[128], b1[128], b2[128], b3[128];
    memset(b0, 0, 128);
    memset(b1, 0, 128);
    memset(b2, 0, 128);
    memset(b3, 0, 128);
    if (rem > 0) {
        memcpy(b0, in0 + off, rem);
        memcpy(b1, in1 + off, rem);
        memcpy(b2, in2 + off, rem);
        memcpy(b3, in3 + off, rem);
    }
    b0[rem] = 0x80;
    b1[rem] = 0x80;
    b2[rem] = 0x80;
    b3[rem] = 0x80;

    if (rem <= 111) {
        b0[111] |= 0x01; store_be64_avx2(b0 + 120, total_bits);
        b1[111] |= 0x01; store_be64_avx2(b1 + 120, total_bits);
        b2[111] |= 0x01; store_be64_avx2(b2 + 120, total_bits);
        b3[111] |= 0x01; store_be64_avx2(b3 + 120, total_bits);
        const uint64_t ft0 = (rem == 0) ? 0ULL : total_bits;
        blake512_compress_x4_avx2(H, b0, b1, b2, b3, ft0, 0);
    } else {
        blake512_compress_x4_avx2(H, b0, b1, b2, b3, total_bits, 0);
        memset(b0, 0, 128);
        b0[111] = 0x01;
        store_be64_avx2(b0 + 120, total_bits);
        blake512_compress_x4_avx2(H, b0, b0, b0, b0, 0, 0);
    }

    for (int i = 0; i < 8; ++i) {
        uint64_t lanes[4];
        _mm256_storeu_si256((__m256i *)lanes, H[i]);
        store_be64_avx2(out0 + i * 8, lanes[0]);
        store_be64_avx2(out1 + i * 8, lanes[1]);
        store_be64_avx2(out2 + i * 8, lanes[2]);
        store_be64_avx2(out3 + i * 8, lanes[3]);
    }
}

/* =========================================================================
 * 3. 4-Way AVX2 BMW-512
 * ========================================================================= */

static const uint64_t BMW_IV512[16] = {
    0x8081828384858687ULL, 0x88898A8B8C8D8E8FULL,
    0x9091929394959697ULL, 0x98999A9B9C9D9E9FULL,
    0xA0A1A2A3A4A5A6A7ULL, 0xA8A9AAABACADAEAFULL,
    0xB0B1B2B3B4B5B6B7ULL, 0xB8B9BABBBCBDBEBFULL,
    0xC0C1C2C3C4C5C6C7ULL, 0xC8C9CACBCCCDCECFULL,
    0xD0D1D2D3D4D5D6D7ULL, 0xD8D9DADBDCDDDEDFULL,
    0xE0E1E2E3E4E5E6E7ULL, 0xE8E9EAEBECEDEEEFULL,
    0xF0F1F2F3F4F5F6F7ULL, 0xF8F9FAFBFCFDFEFFULL
};

static const uint64_t BMW_FINAL512[16] = {
    0xAAAAAAAAAAAAAAA0ULL, 0xAAAAAAAAAAAAAAA1ULL,
    0xAAAAAAAAAAAAAAA2ULL, 0xAAAAAAAAAAAAAAA3ULL,
    0xAAAAAAAAAAAAAAA4ULL, 0xAAAAAAAAAAAAAAA5ULL,
    0xAAAAAAAAAAAAAAA6ULL, 0xAAAAAAAAAAAAAAA7ULL,
    0xAAAAAAAAAAAAAAA8ULL, 0xAAAAAAAAAAAAAAA9ULL,
    0xAAAAAAAAAAAAAAAAULL, 0xAAAAAAAAAAAAAAABULL,
    0xAAAAAAAAAAAAAAACULL, 0xAAAAAAAAAAAAAAADULL,
    0xAAAAAAAAAAAAAAAEULL, 0xAAAAAAAAAAAAAAAFULL
};

static inline __m256i bmw_sb0(__m256i x)
{
    return _mm256_xor_si256(
        _mm256_xor_si256(_mm256_srli_epi64(x, 1), _mm256_slli_epi64(x, 3)),
        _mm256_xor_si256(rotl64_avx2(x, 4), rotl64_avx2(x, 37)));
}

static inline __m256i bmw_sb1(__m256i x)
{
    return _mm256_xor_si256(
        _mm256_xor_si256(_mm256_srli_epi64(x, 1), _mm256_slli_epi64(x, 2)),
        _mm256_xor_si256(rotl64_avx2(x, 13), rotl64_avx2(x, 43)));
}

static inline __m256i bmw_sb2(__m256i x)
{
    return _mm256_xor_si256(
        _mm256_xor_si256(_mm256_srli_epi64(x, 2), _mm256_slli_epi64(x, 1)),
        _mm256_xor_si256(rotl64_avx2(x, 19), rotl64_avx2(x, 53)));
}

static inline __m256i bmw_sb3(__m256i x)
{
    return _mm256_xor_si256(
        _mm256_xor_si256(_mm256_srli_epi64(x, 2), _mm256_slli_epi64(x, 2)),
        _mm256_xor_si256(rotl64_avx2(x, 28), rotl64_avx2(x, 59)));
}

static inline __m256i bmw_sb4(__m256i x) { return _mm256_xor_si256(_mm256_srli_epi64(x, 1), x); }
static inline __m256i bmw_sb5(__m256i x) { return _mm256_xor_si256(_mm256_srli_epi64(x, 2), x); }

#define BMW_ADD(a, b) _mm256_add_epi64((a), (b))
#define BMW_SUB(a, b) _mm256_sub_epi64((a), (b))
#define BMW_XOR(a, b) _mm256_xor_si256((a), (b))

static inline __m256i bmw_add_elt(const __m256i M[16], const __m256i H[16], int j)
{
    const int i0  = j & 15;
    const int i3  = (j + 3) & 15;
    const int i7  = (j + 7) & 15;
    const int i10 = (j + 10) & 15;
    const __m256i k = _mm256_set1_epi64x((long long)((uint64_t)(j + 16) * 0x0555555555555555ULL));
    __m256i t = BMW_ADD(rotl64_avx2(M[i0], i0 + 1), rotl64_avx2(M[i3], i3 + 1));
    t = BMW_ADD(BMW_SUB(t, rotl64_avx2(M[i10], i10 + 1)), k);
    return BMW_XOR(t, H[i7]);
}

static void bmw512_compress_x4_avx2(const __m256i M[16], const __m256i H[16], __m256i dH[16])
{
    __m256i X[16];
    for (int i = 0; i < 16; ++i) {
        X[i] = BMW_XOR(M[i], H[i]);
    }

    __m256i W[16];
    W[ 0] = BMW_ADD(BMW_ADD(BMW_ADD(BMW_SUB(X[ 5], X[ 7]), X[10]), X[13]), X[14]);
    W[ 1] = BMW_SUB(BMW_ADD(BMW_ADD(BMW_SUB(X[ 6], X[ 8]), X[11]), X[14]), X[15]);
    W[ 2] = BMW_ADD(BMW_SUB(BMW_ADD(BMW_ADD(X[ 0], X[ 7]), X[ 9]), X[12]), X[15]);
    W[ 3] = BMW_ADD(BMW_SUB(BMW_ADD(BMW_SUB(X[ 0], X[ 1]), X[ 8]), X[10]), X[13]);
    W[ 4] = BMW_SUB(BMW_SUB(BMW_ADD(BMW_ADD(X[ 1], X[ 2]), X[ 9]), X[11]), X[14]);
    W[ 5] = BMW_ADD(BMW_SUB(BMW_ADD(BMW_SUB(X[ 3], X[ 2]), X[10]), X[12]), X[15]);
    W[ 6] = BMW_ADD(BMW_SUB(BMW_SUB(BMW_SUB(X[ 4], X[ 0]), X[ 3]), X[11]), X[13]);
    W[ 7] = BMW_SUB(BMW_SUB(BMW_SUB(BMW_SUB(X[ 1], X[ 4]), X[ 5]), X[12]), X[14]);
    W[ 8] = BMW_SUB(BMW_ADD(BMW_SUB(BMW_SUB(X[ 2], X[ 5]), X[ 6]), X[13]), X[15]);
    W[ 9] = BMW_ADD(BMW_SUB(BMW_ADD(BMW_SUB(X[ 0], X[ 3]), X[ 6]), X[ 7]), X[14]);
    W[10] = BMW_ADD(BMW_SUB(BMW_SUB(BMW_SUB(X[ 8], X[ 1]), X[ 4]), X[ 7]), X[15]);
    W[11] = BMW_ADD(BMW_SUB(BMW_SUB(BMW_SUB(X[ 8], X[ 0]), X[ 2]), X[ 5]), X[ 9]);
    W[12] = BMW_ADD(BMW_SUB(BMW_SUB(BMW_ADD(X[ 1], X[ 3]), X[ 6]), X[ 9]), X[10]);
    W[13] = BMW_ADD(BMW_ADD(BMW_ADD(BMW_ADD(X[ 2], X[ 4]), X[ 7]), X[10]), X[11]);
    W[14] = BMW_SUB(BMW_SUB(BMW_ADD(BMW_SUB(X[ 3], X[ 5]), X[ 8]), X[11]), X[12]);
    W[15] = BMW_ADD(BMW_SUB(BMW_SUB(BMW_SUB(X[12], X[ 4]), X[ 6]), X[ 9]), X[13]);

    __m256i Q[32];
    for (int u = 0; u < 15; u += 5) {
        Q[u + 0] = BMW_ADD(bmw_sb0(W[u + 0]), H[u + 1]);
        Q[u + 1] = BMW_ADD(bmw_sb1(W[u + 1]), H[u + 2]);
        Q[u + 2] = BMW_ADD(bmw_sb2(W[u + 2]), H[u + 3]);
        Q[u + 3] = BMW_ADD(bmw_sb3(W[u + 3]), H[u + 4]);
        Q[u + 4] = BMW_ADD(bmw_sb4(W[u + 4]), H[u + 5]);
    }
    Q[15] = BMW_ADD(bmw_sb0(W[15]), H[0]);

    for (int i = 16; i < 18; ++i) {
        __m256i acc = bmw_add_elt(M, H, i - 16);
        acc = BMW_ADD(acc, BMW_ADD(BMW_ADD(bmw_sb1(Q[i - 16]), bmw_sb2(Q[i - 15])),
                                   BMW_ADD(bmw_sb3(Q[i - 14]), bmw_sb0(Q[i - 13]))));
        acc = BMW_ADD(acc, BMW_ADD(BMW_ADD(bmw_sb1(Q[i - 12]), bmw_sb2(Q[i - 11])),
                                   BMW_ADD(bmw_sb3(Q[i - 10]), bmw_sb0(Q[i -  9]))));
        acc = BMW_ADD(acc, BMW_ADD(BMW_ADD(bmw_sb1(Q[i -  8]), bmw_sb2(Q[i -  7])),
                                   BMW_ADD(bmw_sb3(Q[i -  6]), bmw_sb0(Q[i -  5]))));
        acc = BMW_ADD(acc, BMW_ADD(BMW_ADD(bmw_sb1(Q[i -  4]), bmw_sb2(Q[i -  3])),
                                   BMW_ADD(bmw_sb3(Q[i -  2]), bmw_sb0(Q[i -  1]))));
        Q[i] = acc;
    }

    for (int i = 18; i < 32; ++i) {
        __m256i acc = bmw_add_elt(M, H, i - 16);
        acc = BMW_ADD(acc, BMW_ADD(BMW_ADD(Q[i - 16], rotl64_avx2(Q[i - 15],  5)),
                                   BMW_ADD(Q[i - 14], rotl64_avx2(Q[i - 13], 11))));
        acc = BMW_ADD(acc, BMW_ADD(BMW_ADD(Q[i - 12], rotl64_avx2(Q[i - 11], 27)),
                                   BMW_ADD(Q[i - 10], rotl64_avx2(Q[i -  9], 32))));
        acc = BMW_ADD(acc, BMW_ADD(BMW_ADD(Q[i -  8], rotl64_avx2(Q[i -  7], 37)),
                                   BMW_ADD(Q[i -  6], rotl64_avx2(Q[i -  5], 43))));
        acc = BMW_ADD(acc, BMW_ADD(BMW_ADD(Q[i -  4], rotl64_avx2(Q[i -  3], 53)),
                                   BMW_ADD(bmw_sb4(Q[i - 2]), bmw_sb5(Q[i - 1]))));
        Q[i] = acc;
    }

    __m256i xl = BMW_XOR(BMW_XOR(BMW_XOR(Q[16], Q[17]), BMW_XOR(Q[18], Q[19])),
                         BMW_XOR(BMW_XOR(Q[20], Q[21]), BMW_XOR(Q[22], Q[23])));
    __m256i xh = BMW_XOR(xl,
                 BMW_XOR(BMW_XOR(BMW_XOR(Q[24], Q[25]), BMW_XOR(Q[26], Q[27])),
                         BMW_XOR(BMW_XOR(Q[28], Q[29]), BMW_XOR(Q[30], Q[31]))));

    dH[ 0] = BMW_ADD(BMW_XOR(BMW_XOR(_mm256_slli_epi64(xh,  5), _mm256_srli_epi64(Q[16], 5)), M[ 0]), BMW_XOR(BMW_XOR(xl, Q[24]), Q[ 0]));
    dH[ 1] = BMW_ADD(BMW_XOR(BMW_XOR(_mm256_srli_epi64(xh,  7), _mm256_slli_epi64(Q[17], 8)), M[ 1]), BMW_XOR(BMW_XOR(xl, Q[25]), Q[ 1]));
    dH[ 2] = BMW_ADD(BMW_XOR(BMW_XOR(_mm256_srli_epi64(xh,  5), _mm256_slli_epi64(Q[18], 5)), M[ 2]), BMW_XOR(BMW_XOR(xl, Q[26]), Q[ 2]));
    dH[ 3] = BMW_ADD(BMW_XOR(BMW_XOR(_mm256_srli_epi64(xh,  1), _mm256_slli_epi64(Q[19], 5)), M[ 3]), BMW_XOR(BMW_XOR(xl, Q[27]), Q[ 3]));
    dH[ 4] = BMW_ADD(BMW_XOR(BMW_XOR(_mm256_srli_epi64(xh,  3), Q[20]),                       M[ 4]), BMW_XOR(BMW_XOR(xl, Q[28]), Q[ 4]));
    dH[ 5] = BMW_ADD(BMW_XOR(BMW_XOR(_mm256_slli_epi64(xh,  6), _mm256_srli_epi64(Q[21], 6)), M[ 5]), BMW_XOR(BMW_XOR(xl, Q[29]), Q[ 5]));
    dH[ 6] = BMW_ADD(BMW_XOR(BMW_XOR(_mm256_srli_epi64(xh,  4), _mm256_slli_epi64(Q[22], 6)), M[ 6]), BMW_XOR(BMW_XOR(xl, Q[30]), Q[ 6]));
    dH[ 7] = BMW_ADD(BMW_XOR(BMW_XOR(_mm256_srli_epi64(xh, 11), _mm256_slli_epi64(Q[23], 2)), M[ 7]), BMW_XOR(BMW_XOR(xl, Q[31]), Q[ 7]));

    dH[ 8] = BMW_ADD(BMW_ADD(rotl64_avx2(dH[4],  9), BMW_XOR(BMW_XOR(xh, Q[24]), M[ 8])), BMW_XOR(BMW_XOR(_mm256_slli_epi64(xl, 8), Q[23]), Q[ 8]));
    dH[ 9] = BMW_ADD(BMW_ADD(rotl64_avx2(dH[5], 10), BMW_XOR(BMW_XOR(xh, Q[25]), M[ 9])), BMW_XOR(BMW_XOR(_mm256_srli_epi64(xl, 6), Q[16]), Q[ 9]));
    dH[10] = BMW_ADD(BMW_ADD(rotl64_avx2(dH[6], 11), BMW_XOR(BMW_XOR(xh, Q[26]), M[10])), BMW_XOR(BMW_XOR(_mm256_slli_epi64(xl, 6), Q[17]), Q[10]));
    dH[11] = BMW_ADD(BMW_ADD(rotl64_avx2(dH[7], 12), BMW_XOR(BMW_XOR(xh, Q[27]), M[11])), BMW_XOR(BMW_XOR(_mm256_slli_epi64(xl, 4), Q[18]), Q[11]));
    dH[12] = BMW_ADD(BMW_ADD(rotl64_avx2(dH[0], 13), BMW_XOR(BMW_XOR(xh, Q[28]), M[12])), BMW_XOR(BMW_XOR(_mm256_srli_epi64(xl, 3), Q[19]), Q[12]));
    dH[13] = BMW_ADD(BMW_ADD(rotl64_avx2(dH[1], 14), BMW_XOR(BMW_XOR(xh, Q[29]), M[13])), BMW_XOR(BMW_XOR(_mm256_srli_epi64(xl, 4), Q[20]), Q[13]));
    dH[14] = BMW_ADD(BMW_ADD(rotl64_avx2(dH[2], 15), BMW_XOR(BMW_XOR(xh, Q[30]), M[14])), BMW_XOR(BMW_XOR(_mm256_srli_epi64(xl, 7), Q[21]), Q[14]));
    dH[15] = BMW_ADD(BMW_ADD(rotl64_avx2(dH[3], 16), BMW_XOR(BMW_XOR(xh, Q[31]), M[15])), BMW_XOR(BMW_XOR(_mm256_srli_epi64(xl, 2), Q[22]), Q[15]));
}

#undef BMW_ADD
#undef BMW_SUB
#undef BMW_XOR

static inline void bmw_load_block_x4(
    __m256i M[16],
    const uint8_t *b0, const uint8_t *b1, const uint8_t *b2, const uint8_t *b3)
{
    for (int i = 0; i < 16; ++i) {
        const size_t off = (size_t)i * 8;
        M[i] = _mm256_set_epi64x(
            (long long)load_le64_avx2(b3 + off),
            (long long)load_le64_avx2(b2 + off),
            (long long)load_le64_avx2(b1 + off),
            (long long)load_le64_avx2(b0 + off));
    }
}

void xmrig_bmw512_x4_avx2(
    const uint8_t *in0, const uint8_t *in1, const uint8_t *in2, const uint8_t *in3,
    size_t size,
    uint8_t *out0, uint8_t *out1, uint8_t *out2, uint8_t *out3)
{
    __m256i H[16], Htmp[16], M[16];
    for (int i = 0; i < 16; ++i) {
        H[i] = _mm256_set1_epi64x((long long)BMW_IV512[i]);
    }

    size_t off = 0;
    while (size - off >= 128) {
        bmw_load_block_x4(M, in0 + off, in1 + off, in2 + off, in3 + off);
        bmw512_compress_x4_avx2(M, H, Htmp);
        memcpy(H, Htmp, sizeof(H));
        off += 128;
    }

    const size_t rem = size - off;
    uint8_t b0[128], b1[128], b2[128], b3[128];
    memset(b0, 0, 128);
    memset(b1, 0, 128);
    memset(b2, 0, 128);
    memset(b3, 0, 128);
    if (rem > 0) {
        memcpy(b0, in0 + off, rem);
        memcpy(b1, in1 + off, rem);
        memcpy(b2, in2 + off, rem);
        memcpy(b3, in3 + off, rem);
    }
    b0[rem] = 0x80;
    b1[rem] = 0x80;
    b2[rem] = 0x80;
    b3[rem] = 0x80;

    if (rem + 1 > 120) {
        bmw_load_block_x4(M, b0, b1, b2, b3);
        bmw512_compress_x4_avx2(M, H, Htmp);
        memcpy(H, Htmp, sizeof(H));
        memset(b0, 0, 128);
        memset(b1, 0, 128);
        memset(b2, 0, 128);
        memset(b3, 0, 128);
    }

    const uint64_t bitlen = (uint64_t)size * 8ULL;
    store_le64_avx2(b0 + 120, bitlen);
    store_le64_avx2(b1 + 120, bitlen);
    store_le64_avx2(b2 + 120, bitlen);
    store_le64_avx2(b3 + 120, bitlen);

    bmw_load_block_x4(M, b0, b1, b2, b3);
    bmw512_compress_x4_avx2(M, H, Htmp);

    __m256i finalH[16];
    for (int i = 0; i < 16; ++i) {
        finalH[i] = _mm256_set1_epi64x((long long)BMW_FINAL512[i]);
    }
    bmw512_compress_x4_avx2(Htmp, finalH, H);

    for (int i = 0; i < 8; ++i) {
        uint64_t lanes[4];
        _mm256_storeu_si256((__m256i *)lanes, H[8 + i]);
        store_le64_avx2(out0 + i * 8, lanes[0]);
        store_le64_avx2(out1 + i * 8, lanes[1]);
        store_le64_avx2(out2 + i * 8, lanes[2]);
        store_le64_avx2(out3 + i * 8, lanes[3]);
    }
}

/* =========================================================================
 * 4. 4-Way AVX2 Skein-512 (Threefish-512)
 * ========================================================================= */

static const uint64_t SKEIN_IV512[8] = {
    0x4903ADFF749C51CEULL, 0x0D95DE399746DF03ULL,
    0x8FD1934127C79BCEULL, 0x9A255629FF352CB1ULL,
    0x5DB62599DF6CA7B0ULL, 0xEABE394CA9D5C3F4ULL,
    0x991112C71A75B523ULL, 0xAE18A40B660FCC33ULL
};

#define TF_MIX(a, b, r) do { \
    (a) = _mm256_add_epi64((a), (b)); \
    (b) = _mm256_xor_si256(rotl64_avx2((b), (r)), (a)); \
} while (0)

#define TF_MIX8(a0, a1, a2, a3, a4, a5, a6, a7, r0, r1, r2, r3) do { \
    TF_MIX(a0, a1, r0); \
    TF_MIX(a2, a3, r1); \
    TF_MIX(a4, a5, r2); \
    TF_MIX(a6, a7, r3); \
} while (0)

#define TF_ADDKEY(s, tt0, tt1) do { \
    p0 = _mm256_add_epi64(p0, K[(s) + 0]); \
    p1 = _mm256_add_epi64(p1, K[(s) + 1]); \
    p2 = _mm256_add_epi64(p2, K[(s) + 2]); \
    p3 = _mm256_add_epi64(p3, K[(s) + 3]); \
    p4 = _mm256_add_epi64(p4, K[(s) + 4]); \
    p5 = _mm256_add_epi64(p5, _mm256_add_epi64(K[(s) + 5], (tt0))); \
    p6 = _mm256_add_epi64(p6, _mm256_add_epi64(K[(s) + 6], (tt1))); \
    p7 = _mm256_add_epi64(p7, _mm256_add_epi64(K[(s) + 7], _mm256_set1_epi64x((long long)(s)))); \
} while (0)

static void skein512_ubi_x4_avx2(
    __m256i H[8],
    const __m256i M[8],
    uint64_t t0_val, uint64_t t1_val)
{
    __m256i K[27];
    __m256i parity = _mm256_set1_epi64x((long long)0x1BD11BDAA9FC1A22ULL);
    for (int i = 0; i < 8; ++i) {
        K[i] = H[i];
        parity = _mm256_xor_si256(parity, H[i]);
    }
    K[8] = parity;
    for (int i = 0; i < 18; ++i) {
        K[i + 9] = K[i];
    }

    __m256i t0 = _mm256_set1_epi64x((long long)t0_val);
    __m256i t1 = _mm256_set1_epi64x((long long)t1_val);
    __m256i t2 = _mm256_xor_si256(t0, t1);

    __m256i p0 = M[0], p1 = M[1], p2 = M[2], p3 = M[3];
    __m256i p4 = M[4], p5 = M[5], p6 = M[6], p7 = M[7];

    for (int u = 0; u < 9; ++u) {
        const int s = u * 2;
        TF_ADDKEY(s, t0, t1);
        TF_MIX8(p0, p1, p2, p3, p4, p5, p6, p7, 46, 36, 19, 37);
        TF_MIX8(p2, p1, p4, p7, p6, p5, p0, p3, 33, 27, 14, 42);
        TF_MIX8(p4, p1, p6, p3, p0, p5, p2, p7, 17, 49, 36, 39);
        TF_MIX8(p6, p1, p0, p7, p2, p5, p4, p3, 44,  9, 54, 56);

        TF_ADDKEY(s + 1, t1, t2);
        TF_MIX8(p0, p1, p2, p3, p4, p5, p6, p7, 39, 30, 34, 24);
        TF_MIX8(p2, p1, p4, p7, p6, p5, p0, p3, 13, 50, 10, 17);
        TF_MIX8(p4, p1, p6, p3, p0, p5, p2, p7, 25, 29, 39, 43);
        TF_MIX8(p6, p1, p0, p7, p2, p5, p4, p3,  8, 35, 56, 22);

        __m256i tmp = t2;
        t2 = t1;
        t1 = t0;
        t0 = tmp;
    }

    TF_ADDKEY(18, t0, t1);

    H[0] = _mm256_xor_si256(M[0], p0);
    H[1] = _mm256_xor_si256(M[1], p1);
    H[2] = _mm256_xor_si256(M[2], p2);
    H[3] = _mm256_xor_si256(M[3], p3);
    H[4] = _mm256_xor_si256(M[4], p4);
    H[5] = _mm256_xor_si256(M[5], p5);
    H[6] = _mm256_xor_si256(M[6], p6);
    H[7] = _mm256_xor_si256(M[7], p7);
}

#undef TF_MIX
#undef TF_MIX8
#undef TF_ADDKEY

static inline void skein_load_block_x4(
    __m256i M[8],
    const uint8_t *b0, const uint8_t *b1, const uint8_t *b2, const uint8_t *b3)
{
    for (int i = 0; i < 8; ++i) {
        const size_t off = (size_t)i * 8;
        M[i] = _mm256_set_epi64x(
            (long long)load_le64_avx2(b3 + off),
            (long long)load_le64_avx2(b2 + off),
            (long long)load_le64_avx2(b1 + off),
            (long long)load_le64_avx2(b0 + off));
    }
}

void xmrig_skein512_x4_avx2(
    const uint8_t *in0, const uint8_t *in1, const uint8_t *in2, const uint8_t *in3,
    size_t size,
    uint8_t *out0, uint8_t *out1, uint8_t *out2, uint8_t *out3)
{
    __m256i H[8], M[8];
    for (int i = 0; i < 8; ++i) {
        H[i] = _mm256_set1_epi64x((long long)SKEIN_IV512[i]);
    }

    size_t off = 0;
    uint64_t bcount = 0;
    while (size - off > 64) {
        const uint64_t first = (bcount == 0) ? 128ULL : 0ULL;
        ++bcount;
        skein_load_block_x4(M, in0 + off, in1 + off, in2 + off, in3 + off);
        skein512_ubi_x4_avx2(H, M, bcount << 6, (bcount >> 58) + ((96ULL + first) << 55));
        off += 64;
    }

    const size_t rem = size - off;
    uint8_t b0[64], b1[64], b2[64], b3[64];
    memset(b0, 0, 64);
    memset(b1, 0, 64);
    memset(b2, 0, 64);
    memset(b3, 0, 64);
    if (rem > 0) {
        memcpy(b0, in0 + off, rem);
        memcpy(b1, in1 + off, rem);
        memcpy(b2, in2 + off, rem);
        memcpy(b3, in3 + off, rem);
    }
    const uint64_t et = 352ULL + ((bcount == 0) ? 128ULL : 0ULL);
    skein_load_block_x4(M, b0, b1, b2, b3);
    skein512_ubi_x4_avx2(H, M, (bcount << 6) + (uint64_t)rem, (bcount >> 58) + (et << 55));

    const __m256i zero = _mm256_setzero_si256();
    for (int i = 0; i < 8; ++i) {
        M[i] = zero;
    }
    skein512_ubi_x4_avx2(H, M, 8ULL, 510ULL << 55);

    for (int i = 0; i < 8; ++i) {
        uint64_t lanes[4];
        _mm256_storeu_si256((__m256i *)lanes, H[i]);
        store_le64_avx2(out0 + i * 8, lanes[0]);
        store_le64_avx2(out1 + i * 8, lanes[1]);
        store_le64_avx2(out2 + i * 8, lanes[2]);
        store_le64_avx2(out3 + i * 8, lanes[3]);
    }
}

/* =========================================================================
 * 5. 8-Way / 4-Way AVX2 Shabal-512
 * ========================================================================= */

static const uint32_t SHABAL_A_INIT_512[12] = {
    0x20728DFDU, 0x46C0BD53U, 0xE782B699U, 0x55304632U,
    0x71B4EF90U, 0x0EA9E82CU, 0xDBB930F1U, 0xFAD06B8BU,
    0xBE0CAE40U, 0x8BD14410U, 0x76D2ADACU, 0x28ACAB7FU
};

static const uint32_t SHABAL_B_INIT_512[16] = {
    0xC1099CB7U, 0x07B385F3U, 0xE7442C26U, 0xCC8AD640U,
    0xEB6F56C7U, 0x1EA81AA9U, 0x73B9D314U, 0x1DE85D08U,
    0x48910A5AU, 0x893B22DBU, 0xC5A0DF44U, 0xBBC4324EU,
    0x72D2F240U, 0x75941D99U, 0x6D8BDE82U, 0xA1A7502BU
};

static const uint32_t SHABAL_C_INIT_512[16] = {
    0xD9BF68D1U, 0x58BAD750U, 0x56028CB2U, 0x8134F359U,
    0xB5D469D8U, 0x941A8CC2U, 0x418B2A6EU, 0x04052780U,
    0x7F07D787U, 0x5194358FU, 0x3C60D665U, 0xBE97D79AU,
    0x950C3434U, 0xAED9A06DU, 0x2537DC8DU, 0x7CDB5969U
};

static inline __m256i shabal_mul3_avx2(__m256i x)
{
    return _mm256_add_epi32(x, _mm256_slli_epi32(x, 1));
}

static inline __m256i shabal_mul5_avx2(__m256i x)
{
    return _mm256_add_epi32(x, _mm256_slli_epi32(x, 2));
}

static void shabal_apply_p_x8_avx2(__m256i A[12], __m256i B[16], const __m256i C[16], const __m256i M[16])
{
    const __m256i ones = _mm256_set1_epi32(-1);
    for (int i = 0; i < 16; ++i) {
        B[i] = rotl32_avx2(B[i], 17);
    }

    for (int step = 0; step < 3; ++step) {
        for (int i = 0; i < 16; ++i) {
            const int ai  = (step * 4 + i) % 12;
            const int ai1 = (ai + 11) % 12;
            const int ci  = (8 - i + 16) & 15;
            __m256i u = shabal_mul5_avx2(rotl32_avx2(A[ai1], 15));
            __m256i v = shabal_mul3_avx2(_mm256_xor_si256(_mm256_xor_si256(A[ai], u), C[ci]));
            __m256i b2_not_b3 = _mm256_andnot_si256(B[(i + 6) & 15], B[(i + 9) & 15]);
            A[ai] = _mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(v, B[(i + 13) & 15]), b2_not_b3), M[i]);
            B[i]  = _mm256_xor_si256(_mm256_xor_si256(rotl32_avx2(B[i], 1), A[ai]), ones);
        }
    }

    for (int k = 0; k < 36; ++k) {
        const int ai = (11 - (k % 12));
        const int ci = (6 - k + 48) & 15;
        A[ai] = _mm256_add_epi32(A[ai], C[ci]);
    }
}

static inline void shabal_load_block_x8(__m256i M[16], const uint8_t *const b[8])
{
    for (int i = 0; i < 16; ++i) {
        const size_t off = (size_t)i * 4;
        M[i] = _mm256_set_epi32(
            (int)load_le32_avx2(b[7] + off),
            (int)load_le32_avx2(b[6] + off),
            (int)load_le32_avx2(b[5] + off),
            (int)load_le32_avx2(b[4] + off),
            (int)load_le32_avx2(b[3] + off),
            (int)load_le32_avx2(b[2] + off),
            (int)load_le32_avx2(b[1] + off),
            (int)load_le32_avx2(b[0] + off));
    }
}

void xmrig_shabal512_x8_avx2(
    const uint8_t *const in[8], size_t size, uint8_t *const out[8])
{
    __m256i A[12], B[16], C[16], M[16];
    for (int i = 0; i < 12; ++i) {
        A[i] = _mm256_set1_epi32((int)SHABAL_A_INIT_512[i]);
    }
    for (int i = 0; i < 16; ++i) {
        B[i] = _mm256_set1_epi32((int)SHABAL_B_INIT_512[i]);
        C[i] = _mm256_set1_epi32((int)SHABAL_C_INIT_512[i]);
    }

    uint32_t wlow = 1, whigh = 0;
    size_t off = 0;
    while (size - off >= 64) {
        const uint8_t *ptrs[8] = {
            in[0] + off, in[1] + off, in[2] + off, in[3] + off,
            in[4] + off, in[5] + off, in[6] + off, in[7] + off
        };
        shabal_load_block_x8(M, ptrs);
        for (int i = 0; i < 16; ++i) {
            B[i] = _mm256_add_epi32(B[i], M[i]);
        }
        A[0] = _mm256_xor_si256(A[0], _mm256_set1_epi32((int)wlow));
        A[1] = _mm256_xor_si256(A[1], _mm256_set1_epi32((int)whigh));
        shabal_apply_p_x8_avx2(A, B, C, M);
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

    shabal_load_block_x8(M, bptrs);
    for (int i = 0; i < 16; ++i) {
        B[i] = _mm256_add_epi32(B[i], M[i]);
    }
    const __m256i wlv = _mm256_set1_epi32((int)wlow);
    const __m256i whv = _mm256_set1_epi32((int)whigh);
    A[0] = _mm256_xor_si256(A[0], wlv);
    A[1] = _mm256_xor_si256(A[1], whv);
    shabal_apply_p_x8_avx2(A, B, C, M);

    for (int r = 0; r < 3; ++r) {
        for (int i = 0; i < 16; ++i) {
            __m256i tmp = B[i]; B[i] = C[i]; C[i] = tmp;
        }
        A[0] = _mm256_xor_si256(A[0], wlv);
        A[1] = _mm256_xor_si256(A[1], whv);
        shabal_apply_p_x8_avx2(A, B, C, M);
    }

    for (int i = 0; i < 16; ++i) {
        uint32_t lanes[8];
        _mm256_storeu_si256((__m256i *)lanes, B[i]);
        for (int k = 0; k < 8; ++k) {
            memcpy(out[k] + i * 4, &lanes[k], 4);
        }
    }
}

void xmrig_shabal512_x4_avx2(
    const uint8_t *in0, const uint8_t *in1, const uint8_t *in2, const uint8_t *in3,
    size_t size,
    uint8_t *out0, uint8_t *out1, uint8_t *out2, uint8_t *out3)
{
    uint8_t dummy[64];
    const uint8_t *ins[8] = { in0, in1, in2, in3, in0, in0, in0, in0 };
    uint8_t *outs[8] = { out0, out1, out2, out3, dummy, dummy, dummy, dummy };
    xmrig_shabal512_x8_avx2(ins, size, outs);
}

/* =========================================================================
 * 6. 2-Way AVX2 JH-512 (8x256-bit bit-sliced)
 * ========================================================================= */

#define JH_C64_AVX2(x) ( \
    (((uint64_t)(x) >> 56) & 0x00000000000000FFULL) | \
    (((uint64_t)(x) >> 40) & 0x000000000000FF00ULL) | \
    (((uint64_t)(x) >> 24) & 0x0000000000FF0000ULL) | \
    (((uint64_t)(x) >>  8) & 0x00000000FF000000ULL) | \
    (((uint64_t)(x) <<  8) & 0x000000FF00000000ULL) | \
    (((uint64_t)(x) << 24) & 0x0000FF0000000000ULL) | \
    (((uint64_t)(x) << 40) & 0x00FF000000000000ULL) | \
    (((uint64_t)(x) << 56) & 0xFF00000000000000ULL) )

static const uint64_t JH_C_AVX2[168] = {
    JH_C64_AVX2(0x72d5dea2df15f867ULL), JH_C64_AVX2(0x7b84150ab7231557ULL), JH_C64_AVX2(0x81abd6904d5a87f6ULL), JH_C64_AVX2(0x4e9f4fc5c3d12b40ULL),
    JH_C64_AVX2(0xea983ae05c45fa9cULL), JH_C64_AVX2(0x03c5d29966b2999aULL), JH_C64_AVX2(0x660296b4f2bb538aULL), JH_C64_AVX2(0xb556141a88dba231ULL),
    JH_C64_AVX2(0x03a35a5c9a190edbULL), JH_C64_AVX2(0x403fb20a87c14410ULL), JH_C64_AVX2(0x1c051980849e951dULL), JH_C64_AVX2(0x6f33ebad5ee7cddcULL),
    JH_C64_AVX2(0x10ba139202bf6b41ULL), JH_C64_AVX2(0xdc786515f7bb27d0ULL), JH_C64_AVX2(0x0a2c813937aa7850ULL), JH_C64_AVX2(0x3f1abfd2410091d3ULL),
    JH_C64_AVX2(0x422d5a0df6cc7e90ULL), JH_C64_AVX2(0xdd629f9c92c097ceULL), JH_C64_AVX2(0x185ca70bc72b44acULL), JH_C64_AVX2(0xd1df65d663c6fc23ULL),
    JH_C64_AVX2(0x976e6c039ee0b81aULL), JH_C64_AVX2(0x2105457e446ceca8ULL), JH_C64_AVX2(0xeef103bb5d8e61faULL), JH_C64_AVX2(0xfd9697b294838197ULL),
    JH_C64_AVX2(0x4a8e8537db03302fULL), JH_C64_AVX2(0x2a678d2dfb9f6a95ULL), JH_C64_AVX2(0x8afe7381f8b8696cULL), JH_C64_AVX2(0x8ac77246c07f4214ULL),
    JH_C64_AVX2(0xc5f4158fbdc75ec4ULL), JH_C64_AVX2(0x75446fa78f11bb80ULL), JH_C64_AVX2(0x52de75b7aee488bcULL), JH_C64_AVX2(0x82b8001e98a6a3f4ULL),
    JH_C64_AVX2(0x8ef48f33a9a36315ULL), JH_C64_AVX2(0xaa5f5624d5b7f989ULL), JH_C64_AVX2(0xb6f1ed207c5ae0fdULL), JH_C64_AVX2(0x36cae95a06422c36ULL),
    JH_C64_AVX2(0xce2935434efe983dULL), JH_C64_AVX2(0x533af974739a4ba7ULL), JH_C64_AVX2(0xd0f51f596f4e8186ULL), JH_C64_AVX2(0x0e9dad81afd85a9fULL),
    JH_C64_AVX2(0xa7050667ee34626aULL), JH_C64_AVX2(0x8b0b28be6eb91727ULL), JH_C64_AVX2(0x47740726c680103fULL), JH_C64_AVX2(0xe0a07e6fc67e487bULL),
    JH_C64_AVX2(0x0d550aa54af8a4c0ULL), JH_C64_AVX2(0x91e3e79f978ef19eULL), JH_C64_AVX2(0x8676728150608dd4ULL), JH_C64_AVX2(0x7e9e5a41f3e5b062ULL),
    JH_C64_AVX2(0xfc9f1fec4054207aULL), JH_C64_AVX2(0xe3e41a00cef4c984ULL), JH_C64_AVX2(0x4fd794f59dfa95d8ULL), JH_C64_AVX2(0x552e7e1124c354a5ULL),
    JH_C64_AVX2(0x5bdf7228bdfe6e28ULL), JH_C64_AVX2(0x78f57fe20fa5c4b2ULL), JH_C64_AVX2(0x05897cefee49d32eULL), JH_C64_AVX2(0x447e9385eb28597fULL),
    JH_C64_AVX2(0x705f6937b324314aULL), JH_C64_AVX2(0x5e8628f11dd6e465ULL), JH_C64_AVX2(0xc71b770451b920e7ULL), JH_C64_AVX2(0x74fe43e823d4878aULL),
    JH_C64_AVX2(0x7d29e8a3927694f2ULL), JH_C64_AVX2(0xddcb7a099b30d9c1ULL), JH_C64_AVX2(0x1d1b30fb5bdc1be0ULL), JH_C64_AVX2(0xda24494ff29c82bfULL),
    JH_C64_AVX2(0xa4e7ba31b470bfffULL), JH_C64_AVX2(0x0d324405def8bc48ULL), JH_C64_AVX2(0x3baefc3253bbd339ULL), JH_C64_AVX2(0x459fc3c1e0298ba0ULL),
    JH_C64_AVX2(0xe5c905fdf7ae090fULL), JH_C64_AVX2(0x947034124290f134ULL), JH_C64_AVX2(0xa271b701e344ed95ULL), JH_C64_AVX2(0xe93b8e364f2f984aULL),
    JH_C64_AVX2(0x88401d63a06cf615ULL), JH_C64_AVX2(0x47c1444b8752afffULL), JH_C64_AVX2(0x7ebb4af1e20ac630ULL), JH_C64_AVX2(0x4670b6c5cc6e8ce6ULL),
    JH_C64_AVX2(0xa4d5a456bd4fca00ULL), JH_C64_AVX2(0xda9d844bc83e18aeULL), JH_C64_AVX2(0x7357ce453064d1adULL), JH_C64_AVX2(0xe8a6ce68145c2567ULL),
    JH_C64_AVX2(0xa3da8cf2cb0ee116ULL), JH_C64_AVX2(0x33e906589a94999aULL), JH_C64_AVX2(0x1f60b220c26f847bULL), JH_C64_AVX2(0xd1ceac7fa0d18518ULL),
    JH_C64_AVX2(0x32595ba18ddd19d3ULL), JH_C64_AVX2(0x509a1cc0aaa5b446ULL), JH_C64_AVX2(0x9f3d6367e4046bbaULL), JH_C64_AVX2(0xf6ca19ab0b56ee7eULL),
    JH_C64_AVX2(0x1fb179eaa9282174ULL), JH_C64_AVX2(0xe9bdf7353b3651eeULL), JH_C64_AVX2(0x1d57ac5a7550d376ULL), JH_C64_AVX2(0x3a46c2fea37d7001ULL),
    JH_C64_AVX2(0xf735c1af98a4d842ULL), JH_C64_AVX2(0x78edec209e6b6779ULL), JH_C64_AVX2(0x41836315ea3adba8ULL), JH_C64_AVX2(0xfac33b4d32832c83ULL),
    JH_C64_AVX2(0xa7403b1f1c2747f3ULL), JH_C64_AVX2(0x5940f034b72d769aULL), JH_C64_AVX2(0xe73e4e6cd2214ffdULL), JH_C64_AVX2(0xb8fd8d39dc5759efULL),
    JH_C64_AVX2(0x8d9b0c492b49ebdaULL), JH_C64_AVX2(0x5ba2d74968f3700dULL), JH_C64_AVX2(0x7d3baed07a8d5584ULL), JH_C64_AVX2(0xf5a5e9f0e4f88e65ULL),
    JH_C64_AVX2(0xa0b8a2f436103b53ULL), JH_C64_AVX2(0x0ca8079e753eec5aULL), JH_C64_AVX2(0x9168949256e8884fULL), JH_C64_AVX2(0x5bb05c55f8babc4cULL),
    JH_C64_AVX2(0xe3bb3b99f387947bULL), JH_C64_AVX2(0x75daf4d6726b1c5dULL), JH_C64_AVX2(0x64aeac28dc34b36dULL), JH_C64_AVX2(0x6c34a550b828db71ULL),
    JH_C64_AVX2(0xf861e2f2108d512aULL), JH_C64_AVX2(0xe3db643359dd75fcULL), JH_C64_AVX2(0x1cacbcf143ce3fa2ULL), JH_C64_AVX2(0x67bbd13c02e843b0ULL),
    JH_C64_AVX2(0x330a5bca8829a175ULL), JH_C64_AVX2(0x7f34194db416535cULL), JH_C64_AVX2(0x923b94c30e794d1eULL), JH_C64_AVX2(0x797475d7b6eeaf3fULL),
    JH_C64_AVX2(0xeaa8d4f7be1a3921ULL), JH_C64_AVX2(0x5cf47e094c232751ULL), JH_C64_AVX2(0x26a32453ba323cd2ULL), JH_C64_AVX2(0x44a3174a6da6d5adULL),
    JH_C64_AVX2(0xb51d3ea6aff2c908ULL), JH_C64_AVX2(0x83593d98916b3c56ULL), JH_C64_AVX2(0x4cf87ca17286604dULL), JH_C64_AVX2(0x46e23ecc086ec7f6ULL),
    JH_C64_AVX2(0x2f9833b3b1bc765eULL), JH_C64_AVX2(0x2bd666a5efc4e62aULL), JH_C64_AVX2(0x06f4b6e8bec1d436ULL), JH_C64_AVX2(0x74ee8215bcef2163ULL),
    JH_C64_AVX2(0xfdc14e0df453c969ULL), JH_C64_AVX2(0xa77d5ac406585826ULL), JH_C64_AVX2(0x7ec1141606e0fa16ULL), JH_C64_AVX2(0x7e90af3d28639d3fULL),
    JH_C64_AVX2(0xd2c9f2e3009bd20cULL), JH_C64_AVX2(0x5faace30b7d40c30ULL), JH_C64_AVX2(0x742a5116f2e03298ULL), JH_C64_AVX2(0x0deb30d8e3cef89aULL),
    JH_C64_AVX2(0x4bc59e7bb5f17992ULL), JH_C64_AVX2(0xff51e66e048668d3ULL), JH_C64_AVX2(0x9b234d57e6966731ULL), JH_C64_AVX2(0xcce6a6f3170a7505ULL),
    JH_C64_AVX2(0xb17681d913326cceULL), JH_C64_AVX2(0x3c175284f805a262ULL), JH_C64_AVX2(0xf42bcbb378471547ULL), JH_C64_AVX2(0xff46548223936a48ULL),
    JH_C64_AVX2(0x38df58074e5e6565ULL), JH_C64_AVX2(0xf2fc7c89fc86508eULL), JH_C64_AVX2(0x31702e44d00bca86ULL), JH_C64_AVX2(0xf04009a23078474eULL),
    JH_C64_AVX2(0x65a0ee39d1f73883ULL), JH_C64_AVX2(0xf75ee937e42c3abdULL), JH_C64_AVX2(0x2197b2260113f86fULL), JH_C64_AVX2(0xa344edd1ef9fdee7ULL),
    JH_C64_AVX2(0x8ba0df15762592d9ULL), JH_C64_AVX2(0x3c85f7f612dc42beULL), JH_C64_AVX2(0xd8a7ec7cab27b07eULL), JH_C64_AVX2(0x538d7ddaaa3ea8deULL),
    JH_C64_AVX2(0xaa25ce93bd0269d8ULL), JH_C64_AVX2(0x5af643fd1a7308f9ULL), JH_C64_AVX2(0xc05fefda174a19a5ULL), JH_C64_AVX2(0x974d66334cfd216aULL),
    JH_C64_AVX2(0x35b49831db411570ULL), JH_C64_AVX2(0xea1e0fbbedcd549bULL), JH_C64_AVX2(0x9ad063a151974072ULL), JH_C64_AVX2(0xf6759dbf91476fe2ULL)
};

static const uint64_t JH_IV512_AVX2[16] = {
    JH_C64_AVX2(0x6fd14b963e00aa17ULL), JH_C64_AVX2(0x636a2e057a15d543ULL),
    JH_C64_AVX2(0x8a225e8d0c97ef0bULL), JH_C64_AVX2(0xe9341259f2b3c361ULL),
    JH_C64_AVX2(0x891da0c1536f801eULL), JH_C64_AVX2(0x2aa9056bea2b6d80ULL),
    JH_C64_AVX2(0x588eccdb2075baa6ULL), JH_C64_AVX2(0xa90f3a76baf83bf7ULL),
    JH_C64_AVX2(0x0169e60541e34a69ULL), JH_C64_AVX2(0x46b58a8e2e6fe65aULL),
    JH_C64_AVX2(0x1047a7d0c1843c24ULL), JH_C64_AVX2(0x3b6e71b12d5ac199ULL),
    JH_C64_AVX2(0xcf57f6ec9db1f856ULL), JH_C64_AVX2(0xa706887c5716b156ULL),
    JH_C64_AVX2(0xe3c2fcdfe68517fbULL), JH_C64_AVX2(0x545a4678cc8cdd4bULL)
};

#undef JH_C64_AVX2

static inline __m256i load_pair_128(const void *p0, const void *p1)
{
    __m128i lo = _mm_loadu_si128((const __m128i *)p0);
    __m128i hi = _mm_loadu_si128((const __m128i *)p1);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

static inline __m256i bcast_128(const void *p)
{
    return _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)p));
}

#define JH_S_AVX2(x0, x1, x2, x3, cv, ones) do { \
    __m256i _c = (cv); \
    (x3) = _mm256_xor_si256((x3), (ones)); \
    (x0) = _mm256_xor_si256((x0), _mm256_andnot_si256((x2), _c)); \
    __m256i _tmp = _mm256_xor_si256(_c, _mm256_and_si256((x0), (x1))); \
    (x0) = _mm256_xor_si256((x0), _mm256_and_si256((x2), (x3))); \
    (x3) = _mm256_xor_si256((x3), _mm256_andnot_si256((x1), (x2))); \
    (x1) = _mm256_xor_si256((x1), _mm256_and_si256((x0), (x2))); \
    (x2) = _mm256_xor_si256((x2), _mm256_andnot_si256((x3), (x0))); \
    (x0) = _mm256_xor_si256((x0), _mm256_or_si256((x1), (x3))); \
    (x3) = _mm256_xor_si256((x3), _mm256_and_si256((x1), (x2))); \
    (x1) = _mm256_xor_si256((x1), _mm256_and_si256(_tmp, (x0))); \
    (x2) = _mm256_xor_si256((x2), _tmp); \
} while (0)

#define JH_L_AVX2(x0, x1, x2, x3, x4, x5, x6, x7) do { \
    (x4) = _mm256_xor_si256((x4), (x1)); \
    (x5) = _mm256_xor_si256((x5), (x2)); \
    (x6) = _mm256_xor_si256((x6), _mm256_xor_si256((x3), (x0))); \
    (x7) = _mm256_xor_si256((x7), (x0)); \
    (x0) = _mm256_xor_si256((x0), (x5)); \
    (x1) = _mm256_xor_si256((x1), (x6)); \
    (x2) = _mm256_xor_si256((x2), _mm256_xor_si256((x7), (x4))); \
    (x3) = _mm256_xor_si256((x3), (x4)); \
} while (0)

#define JH_WZ_AVX2(x, mask, n) do { \
    __m256i _m = (mask); \
    __m256i _t = _mm256_slli_epi64(_mm256_and_si256((x), _m), (n)); \
    (x) = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi64((x), (n)), _m), _t); \
} while (0)

#define JH_W0_AVX2(x) JH_WZ_AVX2(x, m55, 1)
#define JH_W1_AVX2(x) JH_WZ_AVX2(x, m33, 2)
#define JH_W2_AVX2(x) JH_WZ_AVX2(x, m0f, 4)
#define JH_W3_AVX2(x) (x) = _mm256_shuffle_epi8((x), shuf_w3)
#define JH_W4_AVX2(x) (x) = _mm256_shuffle_epi8((x), shuf_w4)
#define JH_W5_AVX2(x) (x) = _mm256_shuffle_epi32((x), _MM_SHUFFLE(2, 3, 0, 1))
#define JH_W6_AVX2(x) (x) = _mm256_shuffle_epi32((x), _MM_SHUFFLE(1, 0, 3, 2))

#define JH_ROUND_AVX2(r, wn) do { \
    JH_S_AVX2(h0, h2, h4, h6, bcast_128(JH_C_AVX2 + (r) * 4), ones); \
    JH_S_AVX2(h1, h3, h5, h7, bcast_128(JH_C_AVX2 + (r) * 4 + 2), ones); \
    JH_L_AVX2(h0, h2, h4, h6, h1, h3, h5, h7); \
    JH_W##wn##_AVX2(h1); \
    JH_W##wn##_AVX2(h3); \
    JH_W##wn##_AVX2(h5); \
    JH_W##wn##_AVX2(h7); \
} while (0)

static void jh512_block_x2_avx2(__m256i H[8], const uint8_t *b0, const uint8_t *b1)
{
    __m256i m0 = load_pair_128(b0 +  0, b1 +  0);
    __m256i m1 = load_pair_128(b0 + 16, b1 + 16);
    __m256i m2 = load_pair_128(b0 + 32, b1 + 32);
    __m256i m3 = load_pair_128(b0 + 48, b1 + 48);

    __m256i h0 = _mm256_xor_si256(H[0], m0);
    __m256i h1 = _mm256_xor_si256(H[1], m1);
    __m256i h2 = _mm256_xor_si256(H[2], m2);
    __m256i h3 = _mm256_xor_si256(H[3], m3);
    __m256i h4 = H[4], h5 = H[5], h6 = H[6], h7 = H[7];

    const __m256i ones    = _mm256_set1_epi32(-1);
    const __m256i m55     = _mm256_set1_epi8(0x55);
    const __m256i m33     = _mm256_set1_epi8(0x33);
    const __m256i m0f     = _mm256_set1_epi8(0x0F);
    const __m256i shuf_w3 = _mm256_set_epi8(
        14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1,
        14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1);
    const __m256i shuf_w4 = _mm256_set_epi8(
        13, 12, 15, 14, 9, 8, 11, 10, 5, 4, 7, 6, 1, 0, 3, 2,
        13, 12, 15, 14, 9, 8, 11, 10, 5, 4, 7, 6, 1, 0, 3, 2);

    for (unsigned r = 0; r < 42; r += 7) {
        JH_ROUND_AVX2(r + 0, 0);
        JH_ROUND_AVX2(r + 1, 1);
        JH_ROUND_AVX2(r + 2, 2);
        JH_ROUND_AVX2(r + 3, 3);
        JH_ROUND_AVX2(r + 4, 4);
        JH_ROUND_AVX2(r + 5, 5);
        JH_ROUND_AVX2(r + 6, 6);
    }

    H[0] = h0;
    H[1] = h1;
    H[2] = h2;
    H[3] = h3;
    H[4] = _mm256_xor_si256(h4, m0);
    H[5] = _mm256_xor_si256(h5, m1);
    H[6] = _mm256_xor_si256(h6, m2);
    H[7] = _mm256_xor_si256(h7, m3);
}

#undef JH_S_AVX2
#undef JH_L_AVX2
#undef JH_WZ_AVX2
#undef JH_W0_AVX2
#undef JH_W1_AVX2
#undef JH_W2_AVX2
#undef JH_W3_AVX2
#undef JH_W4_AVX2
#undef JH_W5_AVX2
#undef JH_W6_AVX2
#undef JH_ROUND_AVX2

void xmrig_jh512_x2_avx2(
    const uint8_t *in0, const uint8_t *in1, size_t size,
    uint8_t *out0, uint8_t *out1)
{
    __m256i H[8];
    for (int i = 0; i < 8; ++i) {
        H[i] = bcast_128(JH_IV512_AVX2 + i * 2);
    }

    size_t off = 0;
    while (size - off >= 64) {
        jh512_block_x2_avx2(H, in0 + off, in1 + off);
        off += 64;
    }

    const size_t rem = size - off;
    uint8_t p0[128], p1[128];
    if (rem == 0) {
        memset(p0, 0, 64);
        p0[0] = 0x80;
        store_be64_avx2(p0 + 56, (uint64_t)size * 8ULL);
        jh512_block_x2_avx2(H, p0, p0);
    } else {
        memset(p0, 0, 128);
        memset(p1, 0, 128);
        memcpy(p0, in0 + off, rem);
        memcpy(p1, in1 + off, rem);
        p0[rem] = 0x80;
        p1[rem] = 0x80;
        store_be64_avx2(p0 + 120, (uint64_t)size * 8ULL);
        store_be64_avx2(p1 + 120, (uint64_t)size * 8ULL);
        jh512_block_x2_avx2(H, p0, p1);
        jh512_block_x2_avx2(H, p0 + 64, p1 + 64);
    }

    for (int i = 0; i < 4; ++i) {
        _mm_storeu_si128((__m128i *)(out0 + i * 16), _mm256_castsi256_si128(H[4 + i]));
        _mm_storeu_si128((__m128i *)(out1 + i * 16), _mm256_extracti128_si256(H[4 + i], 1));
    }
}

/* =========================================================================
 * 7. 2-Way AVX2 CubeHash-512
 * ========================================================================= */

static const uint32_t CUBEHASH_IV512_AVX2[32] = {
    0x2AEA2A61U, 0x50F494D4U, 0x2D538B8BU, 0x4167D83EU,
    0x3FEE2313U, 0xC701CF8CU, 0xCC39968EU, 0x50AC5695U,
    0x4D42C787U, 0xA647A8B3U, 0x97CF0BEFU, 0x825B4537U,
    0xEEF864D2U, 0xF22090C4U, 0xD0E5CD33U, 0xA23911AEU,
    0xFCD398D9U, 0x148FE485U, 0x1B017BEFU, 0xB6444532U,
    0x6A536159U, 0x2FF5781CU, 0x91FA7934U, 0x0DBADEA9U,
    0xD65C8A2BU, 0xA5A70E75U, 0xB1C62456U, 0xBC796576U,
    0x1921C8F7U, 0xE7989AF1U, 0x7795D246U, 0xD43E3B44U
};

#define CUBE_ROUND_AVX2 do { \
    y0 = _mm256_add_epi32(y0, x0); \
    y1 = _mm256_add_epi32(y1, x1); \
    y2 = _mm256_add_epi32(y2, x2); \
    y3 = _mm256_add_epi32(y3, x3); \
    x0 = rotl32_avx2(x0, 7); \
    x1 = rotl32_avx2(x1, 7); \
    x2 = rotl32_avx2(x2, 7); \
    x3 = rotl32_avx2(x3, 7); \
    __m256i t0 = x0; x0 = _mm256_xor_si256(x2, y0); x2 = _mm256_xor_si256(t0, y2); \
    __m256i t1 = x1; x1 = _mm256_xor_si256(x3, y1); x3 = _mm256_xor_si256(t1, y3); \
    y0 = _mm256_shuffle_epi32(y0, 0x4E); \
    y1 = _mm256_shuffle_epi32(y1, 0x4E); \
    y2 = _mm256_shuffle_epi32(y2, 0x4E); \
    y3 = _mm256_shuffle_epi32(y3, 0x4E); \
    y0 = _mm256_add_epi32(y0, x0); \
    y1 = _mm256_add_epi32(y1, x1); \
    y2 = _mm256_add_epi32(y2, x2); \
    y3 = _mm256_add_epi32(y3, x3); \
    x0 = rotl32_avx2(x0, 11); \
    x1 = rotl32_avx2(x1, 11); \
    x2 = rotl32_avx2(x2, 11); \
    x3 = rotl32_avx2(x3, 11); \
    t0 = x0; x0 = _mm256_xor_si256(x1, y0); x1 = _mm256_xor_si256(t0, y1); \
    t1 = x2; x2 = _mm256_xor_si256(x3, y2); x3 = _mm256_xor_si256(t1, y3); \
    y0 = _mm256_shuffle_epi32(y0, 0xB1); \
    y1 = _mm256_shuffle_epi32(y1, 0xB1); \
    y2 = _mm256_shuffle_epi32(y2, 0xB1); \
    y3 = _mm256_shuffle_epi32(y3, 0xB1); \
} while (0)

void xmrig_cubehash512_x2_avx2(
    const uint8_t *in0, const uint8_t *in1, size_t size,
    uint8_t *out0, uint8_t *out1)
{
    __m256i x0 = bcast_128(CUBEHASH_IV512_AVX2 +  0);
    __m256i x1 = bcast_128(CUBEHASH_IV512_AVX2 +  4);
    __m256i x2 = bcast_128(CUBEHASH_IV512_AVX2 +  8);
    __m256i x3 = bcast_128(CUBEHASH_IV512_AVX2 + 12);
    __m256i y0 = bcast_128(CUBEHASH_IV512_AVX2 + 16);
    __m256i y1 = bcast_128(CUBEHASH_IV512_AVX2 + 20);
    __m256i y2 = bcast_128(CUBEHASH_IV512_AVX2 + 24);
    __m256i y3 = bcast_128(CUBEHASH_IV512_AVX2 + 28);

    size_t off = 0;
    while (size - off >= 32) {
        x0 = _mm256_xor_si256(x0, load_pair_128(in0 + off +  0, in1 + off +  0));
        x1 = _mm256_xor_si256(x1, load_pair_128(in0 + off + 16, in1 + off + 16));
        off += 32;
        for (int r = 0; r < 16; ++r) {
            CUBE_ROUND_AVX2;
        }
    }

    const size_t rem = size - off;
    uint8_t b0[32], b1[32];
    memset(b0, 0, 32);
    memset(b1, 0, 32);
    if (rem > 0) {
        memcpy(b0, in0 + off, rem);
        memcpy(b1, in1 + off, rem);
    }
    b0[rem] = 0x80;
    b1[rem] = 0x80;
    x0 = _mm256_xor_si256(x0, load_pair_128(b0 +  0, b1 +  0));
    x1 = _mm256_xor_si256(x1, load_pair_128(b0 + 16, b1 + 16));
    for (int r = 0; r < 16; ++r) {
        CUBE_ROUND_AVX2;
    }

    y3 = _mm256_xor_si256(y3, _mm256_set_epi32(1, 0, 0, 0, 1, 0, 0, 0));
    for (int i = 0; i < 160; ++i) {
        CUBE_ROUND_AVX2;
    }

    _mm_storeu_si128((__m128i *)(out0 +  0), _mm256_castsi256_si128(x0));
    _mm_storeu_si128((__m128i *)(out0 + 16), _mm256_castsi256_si128(x1));
    _mm_storeu_si128((__m128i *)(out0 + 32), _mm256_castsi256_si128(x2));
    _mm_storeu_si128((__m128i *)(out0 + 48), _mm256_castsi256_si128(x3));
    _mm_storeu_si128((__m128i *)(out1 +  0), _mm256_extracti128_si256(x0, 1));
    _mm_storeu_si128((__m128i *)(out1 + 16), _mm256_extracti128_si256(x1, 1));
    _mm_storeu_si128((__m128i *)(out1 + 32), _mm256_extracti128_si256(x2, 1));
    _mm_storeu_si128((__m128i *)(out1 + 48), _mm256_extracti128_si256(x3, 1));
}

#undef CUBE_ROUND_AVX2

/* =========================================================================
 * 8. 2-Way AVX2 Luffa-512
 * ========================================================================= */

static const uint32_t LUFFA_IV_AVX2[5][8] = {
    { 0x6d251e69U, 0x44b051e0U, 0x4eaa6fb4U, 0xdbf78465U, 0x6e292011U, 0x90152df4U, 0xee058139U, 0xdef610bbU },
    { 0xc3b44b95U, 0xd9d2f256U, 0x70eee9a0U, 0xde099fa3U, 0x5d9b0557U, 0x8fc944b3U, 0xcf1ccf0eU, 0x746cd581U },
    { 0xf7efc89dU, 0x5dba5781U, 0x04016ce5U, 0xad659c05U, 0x0306194fU, 0x666d1836U, 0x24aa230aU, 0x8b264ae7U },
    { 0x858075d5U, 0x36d79cceU, 0xe571f7d7U, 0x204b1f67U, 0x35870c6aU, 0x57e9e923U, 0x14bcb808U, 0x7cde72ceU },
    { 0x6c68e9beU, 0x5ec41e22U, 0xc825b7c7U, 0xaffb4363U, 0xf5df3999U, 0x0fc688f1U, 0xb07224ccU, 0x03e86ceaU }
};

static const uint32_t LUFFA_RC0_0123_AVX2[8][4] = {
    { 0x303994a6U, 0xb6de10edU, 0xfc20d9d2U, 0xb213afa5U },
    { 0xc0e65299U, 0x70f47aaeU, 0x34552e25U, 0xc84ebe95U },
    { 0x6cc33a12U, 0x0707a3d4U, 0x7ad8818fU, 0x4e608a22U },
    { 0xdc56983eU, 0x1c1e8f51U, 0x8438764aU, 0x56d858feU },
    { 0x1e00108fU, 0x707a3d45U, 0xbb6de032U, 0x343b138fU },
    { 0x7800423dU, 0xaeb28562U, 0xedb780c8U, 0xd0ec4e3dU },
    { 0x8f5b7882U, 0xbaca1589U, 0xd9847356U, 0x2ceb4882U },
    { 0x96e1db12U, 0x40a46f3eU, 0xa2c78434U, 0xb3ad2208U }
};

static const uint32_t LUFFA_RC4_0123_AVX2[8][4] = {
    { 0xe0337818U, 0x01685f3dU, 0xe25e72c1U, 0xe028c9bfU },
    { 0x441ba90dU, 0x05a17cf4U, 0xe623bb72U, 0x44756f91U },
    { 0x7f34d442U, 0xbd09cacaU, 0x5c58a4a4U, 0x7e8fce32U },
    { 0x9389217fU, 0xf4272b28U, 0x1e38e2e7U, 0x956548beU },
    { 0xe5a8bce6U, 0x144ae5ccU, 0x78e38b9dU, 0xfe191be2U },
    { 0x5274baf4U, 0xfaa7ae2bU, 0x27586719U, 0x3cb226e5U },
    { 0x26889ba7U, 0x2e48f1c1U, 0x36eda57fU, 0x5944a28eU },
    { 0x9a226e9dU, 0xb923c704U, 0x703aace7U, 0xa1c4c355U }
};

static const uint32_t LUFFA_RC40_AVX2[8] = {
    0xf0d2e9e3U, 0xac11d7faU, 0x1bcb66f2U, 0x6f2d9bc9U,
    0x78602649U, 0x8edae952U, 0x3b6ba548U, 0xedae9520U
};

static const uint32_t LUFFA_RC44_AVX2[8] = {
    0x5090d577U, 0x2d1925abU, 0xb46496acU, 0xd1925ab0U,
    0x29131ab6U, 0x0fc053c3U, 0x3f014f0cU, 0xfc053c31U
};

#define LUFFA_M2_AVX2(dlo, dhi, slo, shi) do { \
    __m256i _s3 = _mm256_srli_si256((slo), 12); \
    __m256i _s7 = _mm256_srli_si256((shi), 12); \
    __m256i _nlo = _mm256_xor_si256(_mm256_slli_si256((slo), 4), _mm256_shuffle_epi32(_s7, 0x10)); \
    __m256i _nhi = _mm256_xor_si256(_mm256_slli_si256((shi), 4), _mm256_xor_si256(_s3, _s7)); \
    (dlo) = _nlo; \
    (dhi) = _nhi; \
} while (0)

#define LUFFA_TRANSPOSE4_AVX2(r0, r1, r2, r3) do { \
    __m256i _t0 = _mm256_unpacklo_epi32((r0), (r1)); \
    __m256i _t1 = _mm256_unpacklo_epi32((r2), (r3)); \
    __m256i _t2 = _mm256_unpackhi_epi32((r0), (r1)); \
    __m256i _t3 = _mm256_unpackhi_epi32((r2), (r3)); \
    (r0) = _mm256_unpacklo_epi64(_t0, _t1); \
    (r1) = _mm256_unpackhi_epi64(_t0, _t1); \
    (r2) = _mm256_unpacklo_epi64(_t2, _t3); \
    (r3) = _mm256_unpackhi_epi64(_t2, _t3); \
} while (0)

#define LUFFA_SUB_CRUMB_AVX2(a0, a1, a2, a3) do { \
    __m256i _tmp = (a0); \
    (a0) = _mm256_or_si256((a0), (a1)); \
    (a2) = _mm256_xor_si256((a2), (a3)); \
    (a1) = _mm256_xor_si256((a1), ones); \
    (a0) = _mm256_xor_si256((a0), (a3)); \
    (a3) = _mm256_and_si256((a3), _tmp); \
    (a1) = _mm256_xor_si256((a1), (a3)); \
    (a3) = _mm256_xor_si256((a3), (a2)); \
    (a2) = _mm256_and_si256((a2), (a0)); \
    (a0) = _mm256_xor_si256((a0), ones); \
    (a2) = _mm256_xor_si256((a2), (a1)); \
    (a1) = _mm256_or_si256((a1), (a3)); \
    _tmp = _mm256_xor_si256(_tmp, (a1)); \
    (a3) = _mm256_xor_si256((a3), (a2)); \
    (a2) = _mm256_and_si256((a2), (a1)); \
    (a1) = _mm256_xor_si256((a1), (a0)); \
    (a0) = _tmp; \
} while (0)

#define LUFFA_MIX_WORD_AVX2(u, v) do { \
    (v) = _mm256_xor_si256((v), (u)); \
    (u) = _mm256_xor_si256(rotl32_avx2((u), 2), (v)); \
    (v) = _mm256_xor_si256(rotl32_avx2((v), 14), (u)); \
    (u) = _mm256_xor_si256(rotl32_avx2((u), 10), (v)); \
    (v) = rotl32_avx2((v), 1); \
} while (0)

static inline __m128i rotl32_sse2_avx2(__m128i v, int s)
{
    return _mm_or_si128(_mm_slli_epi32(v, s), _mm_srli_epi32(v, 32 - s));
}

#define LUFFA_SUB_CRUMB_SSE2_PAIR(a0, a1, a2, a3) do { \
    __m128i _tmp = (a0); \
    (a0) = _mm_or_si128((a0), (a1)); \
    (a2) = _mm_xor_si128((a2), (a3)); \
    (a1) = _mm_xor_si128((a1), ones128); \
    (a0) = _mm_xor_si128((a0), (a3)); \
    (a3) = _mm_and_si128((a3), _tmp); \
    (a1) = _mm_xor_si128((a1), (a3)); \
    (a3) = _mm_xor_si128((a3), (a2)); \
    (a2) = _mm_and_si128((a2), (a0)); \
    (a0) = _mm_xor_si128((a0), ones128); \
    (a2) = _mm_xor_si128((a2), (a1)); \
    (a1) = _mm_or_si128((a1), (a3)); \
    _tmp = _mm_xor_si128(_tmp, (a1)); \
    (a3) = _mm_xor_si128((a3), (a2)); \
    (a2) = _mm_and_si128((a2), (a1)); \
    (a1) = _mm_xor_si128((a1), (a0)); \
    (a0) = _tmp; \
} while (0)

#define LUFFA_MIX_WORD_SSE2_PAIR(u, v) do { \
    (v) = _mm_xor_si128((v), (u)); \
    (u) = _mm_xor_si128(rotl32_sse2_avx2((u), 2), (v)); \
    (v) = _mm_xor_si128(rotl32_sse2_avx2((v), 14), (u)); \
    (u) = _mm_xor_si128(rotl32_sse2_avx2((u), 10), (v)); \
    (v) = rotl32_sse2_avx2((v), 1); \
} while (0)

static void luffa5_step_x2_avx2(__m256i vlo[5], __m256i vhi[5], __m256i mlo, __m256i mhi, int has_msg)
{
    __m256i alo = _mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(vlo[0], vlo[1]), _mm256_xor_si256(vlo[2], vlo[3])), vlo[4]);
    __m256i ahi = _mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(vhi[0], vhi[1]), _mm256_xor_si256(vhi[2], vhi[3])), vhi[4]);
    LUFFA_M2_AVX2(alo, ahi, alo, ahi);

    for (int i = 0; i < 5; ++i) {
        vlo[i] = _mm256_xor_si256(vlo[i], alo);
        vhi[i] = _mm256_xor_si256(vhi[i], ahi);
    }

    __m256i blo, bhi;
    LUFFA_M2_AVX2(blo, bhi, vlo[0], vhi[0]);
    blo = _mm256_xor_si256(blo, vlo[1]);
    bhi = _mm256_xor_si256(bhi, vhi[1]);

    LUFFA_M2_AVX2(vlo[1], vhi[1], vlo[1], vhi[1]);
    vlo[1] = _mm256_xor_si256(vlo[1], vlo[2]);
    vhi[1] = _mm256_xor_si256(vhi[1], vhi[2]);

    LUFFA_M2_AVX2(vlo[2], vhi[2], vlo[2], vhi[2]);
    vlo[2] = _mm256_xor_si256(vlo[2], vlo[3]);
    vhi[2] = _mm256_xor_si256(vhi[2], vhi[3]);

    LUFFA_M2_AVX2(vlo[3], vhi[3], vlo[3], vhi[3]);
    vlo[3] = _mm256_xor_si256(vlo[3], vlo[4]);
    vhi[3] = _mm256_xor_si256(vhi[3], vhi[4]);

    LUFFA_M2_AVX2(vlo[4], vhi[4], vlo[4], vhi[4]);
    vlo[4] = _mm256_xor_si256(vlo[4], vlo[0]);
    vhi[4] = _mm256_xor_si256(vhi[4], vhi[0]);

    LUFFA_M2_AVX2(vlo[0], vhi[0], blo, bhi);
    vlo[0] = _mm256_xor_si256(vlo[0], vlo[4]);
    vhi[0] = _mm256_xor_si256(vhi[0], vhi[4]);

    LUFFA_M2_AVX2(vlo[4], vhi[4], vlo[4], vhi[4]);
    vlo[4] = _mm256_xor_si256(vlo[4], vlo[3]);
    vhi[4] = _mm256_xor_si256(vhi[4], vhi[3]);

    LUFFA_M2_AVX2(vlo[3], vhi[3], vlo[3], vhi[3]);
    vlo[3] = _mm256_xor_si256(vlo[3], vlo[2]);
    vhi[3] = _mm256_xor_si256(vhi[3], vhi[2]);

    LUFFA_M2_AVX2(vlo[2], vhi[2], vlo[2], vhi[2]);
    vlo[2] = _mm256_xor_si256(vlo[2], vlo[1]);
    vhi[2] = _mm256_xor_si256(vhi[2], vhi[1]);

    LUFFA_M2_AVX2(vlo[1], vhi[1], vlo[1], vhi[1]);
    vlo[1] = _mm256_xor_si256(vlo[1], blo);
    vhi[1] = _mm256_xor_si256(vhi[1], bhi);

    if (has_msg) {
        vlo[0] = _mm256_xor_si256(vlo[0], mlo); vhi[0] = _mm256_xor_si256(vhi[0], mhi);
        LUFFA_M2_AVX2(mlo, mhi, mlo, mhi);
        vlo[1] = _mm256_xor_si256(vlo[1], mlo); vhi[1] = _mm256_xor_si256(vhi[1], mhi);
        LUFFA_M2_AVX2(mlo, mhi, mlo, mhi);
        vlo[2] = _mm256_xor_si256(vlo[2], mlo); vhi[2] = _mm256_xor_si256(vhi[2], mhi);
        LUFFA_M2_AVX2(mlo, mhi, mlo, mhi);
        vlo[3] = _mm256_xor_si256(vlo[3], mlo); vhi[3] = _mm256_xor_si256(vhi[3], mhi);
        LUFFA_M2_AVX2(mlo, mhi, mlo, mhi);
        vlo[4] = _mm256_xor_si256(vlo[4], mlo); vhi[4] = _mm256_xor_si256(vhi[4], mhi);
    }

    /* TWEAK5 */
    vhi[1] = rotl32_avx2(vhi[1], 1);
    vhi[2] = rotl32_avx2(vhi[2], 2);
    vhi[3] = rotl32_avx2(vhi[3], 3);
    vhi[4] = rotl32_avx2(vhi[4], 4);

    /* P5: 2x4-way SIMD for V0..V3 */
    __m256i w0 = vlo[0], w1 = vlo[1], w2 = vlo[2], w3 = vlo[3];
    __m256i w4 = vhi[0], w5 = vhi[1], w6 = vhi[2], w7 = vhi[3];
    LUFFA_TRANSPOSE4_AVX2(w0, w1, w2, w3);
    LUFFA_TRANSPOSE4_AVX2(w4, w5, w6, w7);

    const __m256i ones = _mm256_set1_epi32(-1);
    for (int r = 0; r < 8; ++r) {
        LUFFA_SUB_CRUMB_AVX2(w0, w1, w2, w3);
        LUFFA_SUB_CRUMB_AVX2(w5, w6, w7, w4);
        LUFFA_MIX_WORD_AVX2(w0, w4);
        LUFFA_MIX_WORD_AVX2(w1, w5);
        LUFFA_MIX_WORD_AVX2(w2, w6);
        LUFFA_MIX_WORD_AVX2(w3, w7);
        w0 = _mm256_xor_si256(w0, bcast_128(LUFFA_RC0_0123_AVX2[r]));
        w4 = _mm256_xor_si256(w4, bcast_128(LUFFA_RC4_0123_AVX2[r]));
    }

    LUFFA_TRANSPOSE4_AVX2(w0, w1, w2, w3);
    LUFFA_TRANSPOSE4_AVX2(w4, w5, w6, w7);
    vlo[0] = w0; vlo[1] = w1; vlo[2] = w2; vlo[3] = w3;
    vhi[0] = w4; vhi[1] = w5; vhi[2] = w6; vhi[3] = w7;

    /* P5: 2-way SSE2 for both V4 chains simultaneously */
    __m128i lo0 = _mm256_castsi256_si128(vlo[4]);
    __m128i lo1 = _mm256_extracti128_si256(vlo[4], 1);
    __m128i hi0 = _mm256_castsi256_si128(vhi[4]);
    __m128i hi1 = _mm256_extracti128_si256(vhi[4], 1);

    /* Pack lane0 word k into element 0 and lane1 word k into element 1 of s[k] */
    __m128i t01 = _mm_unpacklo_epi32(lo0, lo1); /* [a0, b0, a1, b1] */
    __m128i t23 = _mm_unpackhi_epi32(lo0, lo1); /* [a2, b2, a3, b3] */
    __m128i t45 = _mm_unpacklo_epi32(hi0, hi1); /* [a4, b4, a5, b5] */
    __m128i t67 = _mm_unpackhi_epi32(hi0, hi1); /* [a6, b6, a7, b7] */
    __m128i s0 = t01;
    __m128i s1 = _mm_srli_si128(t01, 8);
    __m128i s2 = t23;
    __m128i s3 = _mm_srli_si128(t23, 8);
    __m128i s4 = t45;
    __m128i s5 = _mm_srli_si128(t45, 8);
    __m128i s6 = t67;
    __m128i s7 = _mm_srli_si128(t67, 8);

    const __m128i ones128 = _mm_set1_epi32(-1);
    for (int r = 0; r < 8; ++r) {
        LUFFA_SUB_CRUMB_SSE2_PAIR(s0, s1, s2, s3);
        LUFFA_SUB_CRUMB_SSE2_PAIR(s5, s6, s7, s4);
        LUFFA_MIX_WORD_SSE2_PAIR(s0, s4);
        LUFFA_MIX_WORD_SSE2_PAIR(s1, s5);
        LUFFA_MIX_WORD_SSE2_PAIR(s2, s6);
        LUFFA_MIX_WORD_SSE2_PAIR(s3, s7);
        s0 = _mm_xor_si128(s0, _mm_set1_epi32((int)LUFFA_RC40_AVX2[r]));
        s4 = _mm_xor_si128(s4, _mm_set1_epi32((int)LUFFA_RC44_AVX2[r]));
    }

    __m128i u01 = _mm_unpacklo_epi32(s0, s1); /* [a0, a1, b0, b1] */
    __m128i u23 = _mm_unpacklo_epi32(s2, s3); /* [a2, a3, b2, b3] */
    __m128i u45 = _mm_unpacklo_epi32(s4, s5); /* [a4, a5, b4, b5] */
    __m128i u67 = _mm_unpacklo_epi32(s6, s7); /* [a6, a7, b6, b7] */
    lo0 = _mm_unpacklo_epi64(u01, u23);
    lo1 = _mm_unpackhi_epi64(u01, u23);
    hi0 = _mm_unpacklo_epi64(u45, u67);
    hi1 = _mm_unpackhi_epi64(u45, u67);
    vlo[4] = _mm256_inserti128_si256(_mm256_castsi128_si256(lo0), lo1, 1);
    vhi[4] = _mm256_inserti128_si256(_mm256_castsi128_si256(hi0), hi1, 1);
}

#undef LUFFA_M2_AVX2
#undef LUFFA_TRANSPOSE4_AVX2
#undef LUFFA_SUB_CRUMB_AVX2
#undef LUFFA_MIX_WORD_AVX2
#undef LUFFA_SUB_CRUMB_SSE2_PAIR
#undef LUFFA_MIX_WORD_SSE2_PAIR

static inline void luffa5_extract_x2_be32(
    const __m256i vlo[5], const __m256i vhi[5], uint8_t *out0, uint8_t *out1)
{
    __m256i rlo = _mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(vlo[0], vlo[1]), _mm256_xor_si256(vlo[2], vlo[3])), vlo[4]);
    __m256i rhi = _mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(vhi[0], vhi[1]), _mm256_xor_si256(vhi[2], vhi[3])), vhi[4]);
    const __m256i bswap = _mm256_set_epi8(
        12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3,
        12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3);
    rlo = _mm256_shuffle_epi8(rlo, bswap);
    rhi = _mm256_shuffle_epi8(rhi, bswap);
    _mm_storeu_si128((__m128i *)(out0 +  0), _mm256_castsi256_si128(rlo));
    _mm_storeu_si128((__m128i *)(out0 + 16), _mm256_castsi256_si128(rhi));
    _mm_storeu_si128((__m128i *)(out1 +  0), _mm256_extracti128_si256(rlo, 1));
    _mm_storeu_si128((__m128i *)(out1 + 16), _mm256_extracti128_si256(rhi, 1));
}

void xmrig_luffa512_x2_avx2(
    const uint8_t *in0, const uint8_t *in1, size_t size,
    uint8_t *out0, uint8_t *out1)
{
    __m256i vlo[5], vhi[5];
    for (int i = 0; i < 5; ++i) {
        vlo[i] = bcast_128(LUFFA_IV_AVX2[i] + 0);
        vhi[i] = bcast_128(LUFFA_IV_AVX2[i] + 4);
    }

    const __m256i bswap = _mm256_set_epi8(
        12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3,
        12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3);

    size_t off = 0;
    while (size - off >= 32) {
        __m256i mlo = _mm256_shuffle_epi8(load_pair_128(in0 + off +  0, in1 + off +  0), bswap);
        __m256i mhi = _mm256_shuffle_epi8(load_pair_128(in0 + off + 16, in1 + off + 16), bswap);
        luffa5_step_x2_avx2(vlo, vhi, mlo, mhi, 1);
        off += 32;
    }

    const size_t rem = size - off;
    uint8_t b0[32], b1[32];
    memset(b0, 0, 32);
    memset(b1, 0, 32);
    if (rem > 0) {
        memcpy(b0, in0 + off, rem);
        memcpy(b1, in1 + off, rem);
    }
    b0[rem] = 0x80;
    b1[rem] = 0x80;
    __m256i mlo = _mm256_shuffle_epi8(load_pair_128(b0 +  0, b1 +  0), bswap);
    __m256i mhi = _mm256_shuffle_epi8(load_pair_128(b0 + 16, b1 + 16), bswap);
    luffa5_step_x2_avx2(vlo, vhi, mlo, mhi, 1);

    const __m256i zero = _mm256_setzero_si256();
    luffa5_step_x2_avx2(vlo, vhi, zero, zero, 0);
    luffa5_extract_x2_be32(vlo, vhi, out0 +  0, out1 +  0);

    luffa5_step_x2_avx2(vlo, vhi, zero, zero, 0);
    luffa5_extract_x2_be32(vlo, vhi, out0 + 32, out1 + 32);
}

/* =========================================================================
 * 9. 2-Way AVX2 Hamsi-512 (8x256-bit state + 16 KB shared L1 nibble table)
 * ========================================================================= */

static const uint32_t HAMSI_IV512_AVX2[16] = {
    0x73746565U, 0x6c706172U, 0x6b204172U, 0x656e6265U,
    0x72672031U, 0x302c2062U, 0x75732032U, 0x3434362cU,
    0x20422d33U, 0x30303120U, 0x4c657576U, 0x656e2d48U,
    0x65766572U, 0x6c65652cU, 0x2042656cU, 0x6769756dU
};

static const uint32_t HAMSI_ALPHA_N_AVX2[32] = {
    0xff00f0f0U, 0xccccaaaaU, 0xf0f0ccccU, 0xff00aaaaU, 0xccccaaaaU, 0xf0f0ff00U, 0xaaaaccccU, 0xf0f0ff00U,
    0xf0f0ccccU, 0xaaaaff00U, 0xccccff00U, 0xaaaaf0f0U, 0xaaaaf0f0U, 0xff00ccccU, 0xccccf0f0U, 0xff00aaaaU,
    0xccccaaaaU, 0xff00f0f0U, 0xff00aaaaU, 0xf0f0ccccU, 0xf0f0ff00U, 0xccccaaaaU, 0xf0f0ff00U, 0xaaaaccccU,
    0xaaaaff00U, 0xf0f0ccccU, 0xaaaaf0f0U, 0xccccff00U, 0xff00ccccU, 0xaaaaf0f0U, 0xff00aaaaU, 0xccccf0f0U
};

static const uint32_t HAMSI_ALPHA_F_AVX2[32] = {
    0xcaf9639cU, 0x0ff0f9c0U, 0x639c0ff0U, 0xcaf9f9c0U, 0x0ff0f9c0U, 0x639ccaf9U, 0xf9c00ff0U, 0x639ccaf9U,
    0x639c0ff0U, 0xf9c0caf9U, 0x0ff0caf9U, 0xf9c0639cU, 0xf9c0639cU, 0xcaf90ff0U, 0x0ff0639cU, 0xcaf9f9c0U,
    0x0ff0f9c0U, 0xcaf9639cU, 0xcaf9f9c0U, 0x639c0ff0U, 0x639ccaf9U, 0x0ff0f9c0U, 0x639ccaf9U, 0xf9c00ff0U,
    0xf9c0caf9U, 0x639c0ff0U, 0xf9c0639cU, 0x0ff0caf9U, 0xcaf90ff0U, 0xf9c0639cU, 0xcaf9f9c0U, 0x0ff0639cU
};

#define HAMSI_SBOX_AVX2(a, b, c, d, ones) do { \
    __m256i _t = (a); \
    (a) = _mm256_and_si256((a), (c)); \
    (a) = _mm256_xor_si256((a), (d)); \
    (c) = _mm256_xor_si256((c), (b)); \
    (c) = _mm256_xor_si256((c), (a)); \
    (d) = _mm256_or_si256((d), _t); \
    (d) = _mm256_xor_si256((d), (b)); \
    _t  = _mm256_xor_si256(_t, (c)); \
    (b) = (d); \
    (d) = _mm256_or_si256((d), _t); \
    (d) = _mm256_xor_si256((d), (a)); \
    (a) = _mm256_and_si256((a), (b)); \
    _t  = _mm256_xor_si256(_t, (a)); \
    (b) = _mm256_xor_si256((b), (d)); \
    (b) = _mm256_xor_si256((b), _t); \
    (a) = (c); \
    (c) = (b); \
    (b) = (d); \
    (d) = _mm256_xor_si256(_t, (ones)); \
} while (0)

#define HAMSI_L_AVX2(a, b, c, d) do { \
    (a) = rotl32_avx2((a), 13); \
    (c) = rotl32_avx2((c),  3); \
    (b) = _mm256_xor_si256((b), _mm256_xor_si256((a), (c))); \
    (d) = _mm256_xor_si256((d), _mm256_xor_si256((c), _mm256_slli_epi32((a), 3))); \
    (b) = rotl32_avx2((b),  1); \
    (d) = rotl32_avx2((d),  7); \
    (a) = _mm256_xor_si256((a), _mm256_xor_si256((b), (d))); \
    (c) = _mm256_xor_si256((c), _mm256_xor_si256((d), _mm256_slli_epi32((b), 7))); \
    (a) = rotl32_avx2((a),  5); \
    (c) = rotl32_avx2((c), 22); \
} while (0)

#define HAMSI_SHUF_PS_AVX2(a, b, imm) \
    _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b), (imm)))

#define HAMSI_TRANSPOSE4_AVX2(r0, r1, r2, r3, o0, o1, o2, o3) do { \
    __m256i _t0 = _mm256_unpacklo_epi32((r0), (r1)); \
    __m256i _t1 = _mm256_unpackhi_epi32((r0), (r1)); \
    __m256i _t2 = _mm256_unpacklo_epi32((r2), (r3)); \
    __m256i _t3 = _mm256_unpackhi_epi32((r2), (r3)); \
    (o0) = _mm256_unpacklo_epi64(_t0, _t2); \
    (o1) = _mm256_unpackhi_epi64(_t0, _t2); \
    (o2) = _mm256_unpacklo_epi64(_t1, _t3); \
    (o3) = _mm256_unpackhi_epi64(_t1, _t3); \
} while (0)

static void hamsi512_block_x2_avx2(
    __m256i cv[4], const uint8_t *b0, const uint8_t *b1, const uint32_t *alpha, int rounds)
{
    const uint32_t *p0 = HAMSI512_T4[0][b0[0] >> 4];
    const uint32_t *p1 = HAMSI512_T4[0][b1[0] >> 4];
    __m256i mv0 = load_pair_128(p0 +  0, p1 +  0);
    __m256i mv1 = load_pair_128(p0 +  4, p1 +  4);
    __m256i mv2 = load_pair_128(p0 +  8, p1 +  8);
    __m256i mv3 = load_pair_128(p0 + 12, p1 + 12);

    p0 = HAMSI512_T4[1][b0[0] & 0x0F];
    p1 = HAMSI512_T4[1][b1[0] & 0x0F];
    mv0 = _mm256_xor_si256(mv0, load_pair_128(p0 +  0, p1 +  0));
    mv1 = _mm256_xor_si256(mv1, load_pair_128(p0 +  4, p1 +  4));
    mv2 = _mm256_xor_si256(mv2, load_pair_128(p0 +  8, p1 +  8));
    mv3 = _mm256_xor_si256(mv3, load_pair_128(p0 + 12, p1 + 12));

    for (int i = 1; i < 8; ++i) {
        const uint32_t *hi0 = HAMSI512_T4[i * 2][b0[i] >> 4];
        const uint32_t *hi1 = HAMSI512_T4[i * 2][b1[i] >> 4];
        const uint32_t *lo0 = HAMSI512_T4[i * 2 + 1][b0[i] & 0x0F];
        const uint32_t *lo1 = HAMSI512_T4[i * 2 + 1][b1[i] & 0x0F];
        mv0 = _mm256_xor_si256(mv0, _mm256_xor_si256(load_pair_128(hi0 +  0, hi1 +  0), load_pair_128(lo0 +  0, lo1 +  0)));
        mv1 = _mm256_xor_si256(mv1, _mm256_xor_si256(load_pair_128(hi0 +  4, hi1 +  4), load_pair_128(lo0 +  4, lo1 +  4)));
        mv2 = _mm256_xor_si256(mv2, _mm256_xor_si256(load_pair_128(hi0 +  8, hi1 +  8), load_pair_128(lo0 +  8, lo1 +  8)));
        mv3 = _mm256_xor_si256(mv3, _mm256_xor_si256(load_pair_128(hi0 + 12, hi1 + 12), load_pair_128(lo0 + 12, lo1 + 12)));
    }

    __m256i r0a = _mm256_unpacklo_epi64(mv0, cv[0]);
    __m256i r0b = _mm256_unpackhi_epi64(mv0, cv[0]);
    __m256i r1a = _mm256_unpacklo_epi64(cv[1], mv1);
    __m256i r1b = _mm256_unpackhi_epi64(cv[1], mv1);
    __m256i r2a = _mm256_unpacklo_epi64(mv2, cv[2]);
    __m256i r2b = _mm256_unpackhi_epi64(mv2, cv[2]);
    __m256i r3a = _mm256_unpacklo_epi64(cv[3], mv3);
    __m256i r3b = _mm256_unpackhi_epi64(cv[3], mv3);
    const __m256i ones = _mm256_set1_epi32(-1);

    const __m256i a0 = bcast_128(alpha +  0);
    const __m256i a1 = bcast_128(alpha +  4);
    const __m256i a2 = bcast_128(alpha +  8);
    const __m256i a3 = bcast_128(alpha + 12);
    const __m256i a4 = bcast_128(alpha + 16);
    const __m256i a5 = bcast_128(alpha + 20);
    const __m256i a6 = bcast_128(alpha + 24);
    const __m256i a7 = bcast_128(alpha + 28);

    for (int r = 0; r < rounds; ++r) {
        r0a = _mm256_xor_si256(r0a, _mm256_xor_si256(a0, _mm256_set_epi32(0, 0, r, 0, 0, 0, r, 0)));
        r0b = _mm256_xor_si256(r0b, a1);
        r1a = _mm256_xor_si256(r1a, a2);
        r1b = _mm256_xor_si256(r1b, a3);
        r2a = _mm256_xor_si256(r2a, a4);
        r2b = _mm256_xor_si256(r2b, a5);
        r3a = _mm256_xor_si256(r3a, a6);
        r3b = _mm256_xor_si256(r3b, a7);

        HAMSI_SBOX_AVX2(r0a, r1a, r2a, r3a, ones);
        HAMSI_SBOX_AVX2(r0b, r1b, r2b, r3b, ones);

        __m256i t1a = _mm256_alignr_epi8(r1b, r1a, 4);
        __m256i t1b = _mm256_alignr_epi8(r1a, r1b, 4);
        __m256i t2a = _mm256_alignr_epi8(r2b, r2a, 8);
        __m256i t2b = _mm256_alignr_epi8(r2a, r2b, 8);
        __m256i t3a = _mm256_alignr_epi8(r3b, r3a, 12);
        __m256i t3b = _mm256_alignr_epi8(r3a, r3b, 12);

        HAMSI_L_AVX2(r0a, t1a, t2a, t3a);
        HAMSI_L_AVX2(r0b, t1b, t2b, t3b);

        r1a = _mm256_alignr_epi8(t1a, t1b, 12);
        r1b = _mm256_alignr_epi8(t1b, t1a, 12);
        r2a = _mm256_alignr_epi8(t2a, t2b, 8);
        r2b = _mm256_alignr_epi8(t2b, t2a, 8);
        r3a = _mm256_alignr_epi8(t3a, t3b, 4);
        r3b = _mm256_alignr_epi8(t3b, t3a, 4);

        __m256i p0v = HAMSI_SHUF_PS_AVX2(r0a, r0b, _MM_SHUFFLE(3, 1, 2, 0));
        __m256i p1v = HAMSI_SHUF_PS_AVX2(r1a, r1b, _MM_SHUFFLE(2, 0, 3, 1));
        __m256i p2v = HAMSI_SHUF_PS_AVX2(r2a, r2b, _MM_SHUFFLE(2, 1, 3, 0));
        __m256i p3v = HAMSI_SHUF_PS_AVX2(r3a, r3b, _MM_SHUFFLE(3, 0, 2, 1));

        __m256i qa, qb, qc, qd;
        HAMSI_TRANSPOSE4_AVX2(p0v, p1v, p2v, p3v, qa, qb, qc, qd);
        HAMSI_L_AVX2(qa, qb, qc, qd);
        HAMSI_TRANSPOSE4_AVX2(qa, qb, qc, qd, p0v, p1v, p2v, p3v);

        r0a = _mm256_shuffle_epi32(HAMSI_SHUF_PS_AVX2(p0v, r0a, _MM_SHUFFLE(3, 1, 1, 0)), _MM_SHUFFLE(3, 1, 2, 0));
        r0b = _mm256_shuffle_epi32(HAMSI_SHUF_PS_AVX2(p0v, r0b, _MM_SHUFFLE(2, 0, 3, 2)), _MM_SHUFFLE(1, 3, 0, 2));
        r1a = _mm256_shuffle_epi32(HAMSI_SHUF_PS_AVX2(p1v, r1a, _MM_SHUFFLE(2, 0, 1, 0)), _MM_SHUFFLE(1, 3, 0, 2));
        r1b = _mm256_shuffle_epi32(HAMSI_SHUF_PS_AVX2(p1v, r1b, _MM_SHUFFLE(3, 1, 3, 2)), _MM_SHUFFLE(3, 1, 2, 0));
        r2a = _mm256_shuffle_epi32(HAMSI_SHUF_PS_AVX2(p2v, r2a, _MM_SHUFFLE(2, 1, 1, 0)), _MM_SHUFFLE(1, 3, 2, 0));
        r2b = _mm256_shuffle_epi32(HAMSI_SHUF_PS_AVX2(p2v, r2b, _MM_SHUFFLE(3, 0, 3, 2)), _MM_SHUFFLE(3, 1, 0, 2));
        r3a = _mm256_shuffle_epi32(HAMSI_SHUF_PS_AVX2(p3v, r3a, _MM_SHUFFLE(3, 0, 1, 0)), _MM_SHUFFLE(3, 1, 0, 2));
        r3b = _mm256_shuffle_epi32(HAMSI_SHUF_PS_AVX2(p3v, r3b, _MM_SHUFFLE(2, 1, 3, 2)), _MM_SHUFFLE(1, 3, 2, 0));
    }

    cv[0] = _mm256_xor_si256(cv[0], r0a);
    cv[1] = _mm256_xor_si256(cv[1], r0b);
    cv[2] = _mm256_xor_si256(cv[2], r2a);
    cv[3] = _mm256_xor_si256(cv[3], r2b);
}

#undef HAMSI_SBOX_AVX2
#undef HAMSI_L_AVX2
#undef HAMSI_SHUF_PS_AVX2
#undef HAMSI_TRANSPOSE4_AVX2

void xmrig_hamsi512_x2_avx2(
    const uint8_t *in0, const uint8_t *in1, size_t size,
    uint8_t *out0, uint8_t *out1)
{
    __m256i cv[4];
    cv[0] = bcast_128(HAMSI_IV512_AVX2 +  0);
    cv[1] = bcast_128(HAMSI_IV512_AVX2 +  4);
    cv[2] = bcast_128(HAMSI_IV512_AVX2 +  8);
    cv[3] = bcast_128(HAMSI_IV512_AVX2 + 12);

    size_t off = 0;
    while (size - off >= 8) {
        hamsi512_block_x2_avx2(cv, in0 + off, in1 + off, HAMSI_ALPHA_N_AVX2, 6);
        off += 8;
    }

    const size_t rem = size - off;
    uint8_t p0[8] = { 0 }, p1[8] = { 0 };
    if (rem > 0) {
        memcpy(p0, in0 + off, rem);
        memcpy(p1, in1 + off, rem);
    }
    p0[rem] = 0x80;
    p1[rem] = 0x80;
    hamsi512_block_x2_avx2(cv, p0, p1, HAMSI_ALPHA_N_AVX2, 6);

    uint8_t pad[8];
    store_be64_avx2(pad, (uint64_t)size * 8ULL);
    hamsi512_block_x2_avx2(cv, pad, pad, HAMSI_ALPHA_F_AVX2, 12);

    const __m256i bswap = _mm256_set_epi8(
        12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3,
        12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3);
    for (int i = 0; i < 4; ++i) {
        __m256i v = _mm256_shuffle_epi8(cv[i], bswap);
        _mm_storeu_si128((__m128i *)(out0 + i * 16), _mm256_castsi256_si128(v));
        _mm_storeu_si128((__m128i *)(out1 + i * 16), _mm256_extracti128_si256(v, 1));
    }
}

/* =========================================================================
 * 10. 2-Way AVX2 SIMD-512 (dual 256-point NTT mod 257 + dual 128-bit Feistel)
 * ========================================================================= */

static const int16_t SIMD_TW16_AVX2[16] = {
       1,   60,    2,  120,    4,  -17,    8,  -34,
      16,  -68,   32,  121,   64,  -15,  128,  -30
};

static const int16_t SIMD_TW32_AVX2[32] = {
       1,   46,   60,  -67,    2,   92,  120,  123,
       4,  -73,  -17,  -11,    8,  111,  -34,  -22,
      16,  -35,  -68,  -44,   32,  -70,  121,  -88,
      64,  117,  -15,   81,  128,  -23,  -30,  -95
};

static const int16_t SIMD_TW64_AVX2[64] = {
       1, -118,   46,  -31,   60,  116,  -67,  -61,
       2,   21,   92,  -62,  120,  -25,  123, -122,
       4,   42,  -73, -124,  -17,  -50,  -11,   13,
       8,   84,  111,    9,  -34, -100,  -22,   26,
      16,  -89,  -35,   18,  -68,   57,  -44,   52,
      32,   79,  -70,   36,  121,  114,  -88,  104,
      64,  -99,  117,   72,  -15,  -29,   81,  -49,
     128,   59,  -23, -113,  -30,  -58,  -95,  -98
};

static const int16_t SIMD_TW128_AVX2[128] = {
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

static const int16_t SIMD_YOFF_N_AVX2[256] = {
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

static const int16_t SIMD_YOFF_F_AVX2[256] = {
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

static const uint32_t SIMD_IV512_AVX2[32] = {
    0x0BA16B95U, 0x72F999ADU, 0x9FECC2AEU, 0xBA3264FCU,
    0x5E894929U, 0x8E9F30E5U, 0x2F1DAA37U, 0xF0F2C558U,
    0xAC506643U, 0xA90635A5U, 0xE25B878BU, 0xAAB7878FU,
    0x88817F7AU, 0x0A02892BU, 0x559A7550U, 0x598F657EU,
    0x7EEF60A1U, 0x6B70E3E8U, 0x9C1714D1U, 0xB958E2A8U,
    0xAB02675EU, 0xED1C014FU, 0xCD8D65BBU, 0xFDB7A257U,
    0x09254899U, 0xD699C7BCU, 0x9019B6DCU, 0x2B9022E4U,
    0x8FA14956U, 0x21BF9BD3U, 0xB94D0943U, 0x6FFDDC22U
};

static inline __m256i simd_red257_s16_avx2(__m256i x)
{
    const __m256i lo = _mm256_and_si256(x, _mm256_set1_epi16(0x00FF));
    const __m256i hi = _mm256_srai_epi16(x, 8);
    const __m256i y  = _mm256_sub_epi16(lo, hi);
    const __m256i gt = _mm256_cmpgt_epi16(y, _mm256_set1_epi16(128));
    return _mm256_sub_epi16(y, _mm256_and_si256(gt, _mm256_set1_epi16(257)));
}

static inline __m128i simd_fft8_lane(const uint8_t *x, size_t xb, size_t xs)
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

static inline __m256i simd_fft8_vec_x2(const uint8_t *x0, const uint8_t *x1, size_t xb, size_t xs)
{
    const __m128i lo = simd_fft8_lane(x0, xb, xs);
    const __m128i hi = simd_fft8_lane(x1, xb, xs);
    return simd_red257_s16_avx2(_mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1));
}

static inline void simd_fft16_vec_x2(const uint8_t *x0, const uint8_t *x1, size_t xb, size_t xs, __m256i *qv)
{
    const __m256i pow2 = _mm256_setr_epi16(
        1, 2, 4, 8, 16, 32, 64, 128,
        1, 2, 4, 8, 16, 32, 64, 128);
    const __m256i d1 = simd_fft8_vec_x2(x0, x1, xb, xs << 1);
    const __m256i d2 = simd_fft8_vec_x2(x0, x1, xb + xs, xs << 1);
    const __m256i t  = simd_red257_s16_avx2(_mm256_mullo_epi16(d2, pow2));
    qv[0] = simd_red257_s16_avx2(_mm256_add_epi16(d1, t));
    qv[1] = simd_red257_s16_avx2(_mm256_sub_epi16(d1, t));
}

static inline void simd_fft_stage_x2(__m256i *qv, size_t base, size_t half_vecs, const int16_t *tw)
{
    for (size_t u = 0; u < half_vecs; ++u) {
        const __m256i m = qv[base + u];
        const __m256i n = qv[base + u + half_vecs];
        const __m256i w = bcast_128(tw + u * 8);
        const __m256i t = simd_red257_s16_avx2(_mm256_mullo_epi16(n, w));
        qv[base + u]             = simd_red257_s16_avx2(_mm256_add_epi16(m, t));
        qv[base + u + half_vecs] = simd_red257_s16_avx2(_mm256_sub_epi16(m, t));
    }
}

static void simd_fft256_x2_avx2(const uint8_t *x0, const uint8_t *x1, int last, __m256i qv[32])
{
    static const uint8_t LEAF_OFF[16] = {
        0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15
    };
    for (size_t i = 0; i < 16; ++i) {
        simd_fft16_vec_x2(x0, x1, LEAF_OFF[i], 16, qv + i * 2);
    }
    for (size_t b = 0; b < 32; b += 4) {
        simd_fft_stage_x2(qv, b, 2, SIMD_TW16_AVX2);
    }
    for (size_t b = 0; b < 32; b += 8) {
        simd_fft_stage_x2(qv, b, 4, SIMD_TW32_AVX2);
    }
    simd_fft_stage_x2(qv,  0, 8, SIMD_TW64_AVX2);
    simd_fft_stage_x2(qv, 16, 8, SIMD_TW64_AVX2);
    simd_fft_stage_x2(qv,  0, 16, SIMD_TW128_AVX2);

    const int16_t *yoff = last ? SIMD_YOFF_F_AVX2 : SIMD_YOFF_N_AVX2;
    for (size_t i = 0; i < 32; ++i) {
        const __m256i y = bcast_128(yoff + i * 8);
        qv[i] = simd_red257_s16_avx2(_mm256_add_epi16(qv[i], y));
    }
}

static inline __m256i simd_if_avx2(__m256i a, __m256i b, __m256i c)
{
    return _mm256_xor_si256(_mm256_and_si256(_mm256_xor_si256(b, c), a), c);
}

static inline __m256i simd_maj_avx2(__m256i a, __m256i b, __m256i c)
{
    return _mm256_or_si256(_mm256_and_si256(a, b), _mm256_and_si256(_mm256_or_si256(a, b), c));
}

static inline void simd_perm_pp8_avx2(int pp8, __m256i t0, __m256i t1, __m256i *o0, __m256i *o1)
{
    if (pp8 & 4) {
        __m256i tmp = t0; t0 = t1; t1 = tmp;
    }
    switch (pp8 & 3) {
    case 1:
        *o0 = _mm256_shuffle_epi32(t0, _MM_SHUFFLE(2, 3, 0, 1));
        *o1 = _mm256_shuffle_epi32(t1, _MM_SHUFFLE(2, 3, 0, 1));
        break;
    case 2:
        *o0 = _mm256_shuffle_epi32(t0, _MM_SHUFFLE(1, 0, 3, 2));
        *o1 = _mm256_shuffle_epi32(t1, _MM_SHUFFLE(1, 0, 3, 2));
        break;
    case 3:
        *o0 = _mm256_shuffle_epi32(t0, _MM_SHUFFLE(0, 1, 2, 3));
        *o1 = _mm256_shuffle_epi32(t1, _MM_SHUFFLE(0, 1, 2, 3));
        break;
    default:
        *o0 = t0;
        *o1 = t1;
        break;
    }
}

#define SIMD_STEP_IF_AVX2(w0, w1, r, s, pp8) do { \
    const __m256i tA0 = rotl32_avx2(A0, (r)); \
    const __m256i tA1 = rotl32_avx2(A1, (r)); \
    __m256i pA0, pA1; \
    simd_perm_pp8_avx2((pp8), tA0, tA1, &pA0, &pA1); \
    const __m256i tt0 = _mm256_add_epi32(_mm256_add_epi32(D0, (w0)), simd_if_avx2(A0, B0, C0)); \
    const __m256i tt1 = _mm256_add_epi32(_mm256_add_epi32(D1, (w1)), simd_if_avx2(A1, B1, C1)); \
    A0 = _mm256_add_epi32(rotl32_avx2(tt0, (s)), pA0); \
    A1 = _mm256_add_epi32(rotl32_avx2(tt1, (s)), pA1); \
    D0 = C0; D1 = C1; C0 = B0; C1 = B1; B0 = tA0; B1 = tA1; \
} while (0)

#define SIMD_STEP_MAJ_AVX2(w0, w1, r, s, pp8) do { \
    const __m256i tA0 = rotl32_avx2(A0, (r)); \
    const __m256i tA1 = rotl32_avx2(A1, (r)); \
    __m256i pA0, pA1; \
    simd_perm_pp8_avx2((pp8), tA0, tA1, &pA0, &pA1); \
    const __m256i tt0 = _mm256_add_epi32(_mm256_add_epi32(D0, (w0)), simd_maj_avx2(A0, B0, C0)); \
    const __m256i tt1 = _mm256_add_epi32(_mm256_add_epi32(D1, (w1)), simd_maj_avx2(A1, B1, C1)); \
    A0 = _mm256_add_epi32(rotl32_avx2(tt0, (s)), pA0); \
    A1 = _mm256_add_epi32(rotl32_avx2(tt1, (s)), pA1); \
    D0 = C0; D1 = C1; C0 = B0; C1 = B1; B0 = tA0; B1 = tA1; \
} while (0)

static void simd_compress_big_x2_avx2(__m256i S[8], const uint8_t *blk0, const uint8_t *blk1, int last)
{
    __m256i qv[32];
    simd_fft256_x2_avx2(blk0, blk1, last, qv);

    const __m256i S0 = S[0], S1 = S[1], S2 = S[2], S3 = S[3];
    const __m256i S4 = S[4], S5 = S[5], S6 = S[6], S7 = S[7];

    __m256i A0 = _mm256_xor_si256(S0, load_pair_128(blk0 +   0, blk1 +   0));
    __m256i A1 = _mm256_xor_si256(S1, load_pair_128(blk0 +  16, blk1 +  16));
    __m256i B0 = _mm256_xor_si256(S2, load_pair_128(blk0 +  32, blk1 +  32));
    __m256i B1 = _mm256_xor_si256(S3, load_pair_128(blk0 +  48, blk1 +  48));
    __m256i C0 = _mm256_xor_si256(S4, load_pair_128(blk0 +  64, blk1 +  64));
    __m256i C1 = _mm256_xor_si256(S5, load_pair_128(blk0 +  80, blk1 +  80));
    __m256i D0 = _mm256_xor_si256(S6, load_pair_128(blk0 +  96, blk1 +  96));
    __m256i D1 = _mm256_xor_si256(S7, load_pair_128(blk0 + 112, blk1 + 112));

    const __m256i m185 = _mm256_set1_epi16(185);
    const __m256i m233 = _mm256_set1_epi16(233);
    __m256i q185[32], q233[32];
    for (size_t i = 0; i < 32; ++i) {
        q185[i] = _mm256_mullo_epi16(qv[i], m185);
        q233[i] = _mm256_mullo_epi16(qv[i], m233);
    }

    /* Round 0 */
    SIMD_STEP_IF_AVX2 (q185[ 8], q185[ 9],  3, 23, 1);
    SIMD_STEP_IF_AVX2 (q185[12], q185[13], 23, 17, 6);
    SIMD_STEP_IF_AVX2 (q185[ 0], q185[ 1], 17, 27, 2);
    SIMD_STEP_IF_AVX2 (q185[ 4], q185[ 5], 27,  3, 3);
    SIMD_STEP_MAJ_AVX2(q185[14], q185[15],  3, 23, 5);
    SIMD_STEP_MAJ_AVX2(q185[10], q185[11], 23, 17, 7);
    SIMD_STEP_MAJ_AVX2(q185[ 6], q185[ 7], 17, 27, 4);
    SIMD_STEP_MAJ_AVX2(q185[ 2], q185[ 3], 27,  3, 1);

    /* Round 1 */
    SIMD_STEP_IF_AVX2 (q185[30], q185[31], 28, 19, 6);
    SIMD_STEP_IF_AVX2 (q185[22], q185[23], 19, 22, 2);
    SIMD_STEP_IF_AVX2 (q185[24], q185[25], 22,  7, 3);
    SIMD_STEP_IF_AVX2 (q185[16], q185[17],  7, 28, 5);
    SIMD_STEP_MAJ_AVX2(q185[18], q185[19], 28, 19, 7);
    SIMD_STEP_MAJ_AVX2(q185[26], q185[27], 19, 22, 4);
    SIMD_STEP_MAJ_AVX2(q185[20], q185[21], 22,  7, 1);
    SIMD_STEP_MAJ_AVX2(q185[28], q185[29],  7, 28, 6);

    const __m256i shuf_evod = _mm256_setr_epi8(
        0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15,
        0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15);
    __m256i q233_ev[16], q233_od[16];
    for (size_t k = 0; k < 16; ++k) {
        const __m256i t0 = _mm256_shuffle_epi8(q233[2 * k + 0], shuf_evod);
        const __m256i t1 = _mm256_shuffle_epi8(q233[2 * k + 1], shuf_evod);
        q233_ev[k] = _mm256_unpacklo_epi64(t0, t1);
        q233_od[k] = _mm256_unpackhi_epi64(t0, t1);
    }

    /* Round 2 */
    SIMD_STEP_IF_AVX2 (_mm256_unpacklo_epi16(q233_ev[1], q233_ev[ 9]), _mm256_unpackhi_epi16(q233_ev[1], q233_ev[ 9]), 29,  9, 2);
    SIMD_STEP_IF_AVX2 (_mm256_unpacklo_epi16(q233_ev[2], q233_ev[10]), _mm256_unpackhi_epi16(q233_ev[2], q233_ev[10]),  9, 15, 3);
    SIMD_STEP_IF_AVX2 (_mm256_unpacklo_epi16(q233_ev[7], q233_ev[15]), _mm256_unpackhi_epi16(q233_ev[7], q233_ev[15]), 15,  5, 5);
    SIMD_STEP_IF_AVX2 (_mm256_unpacklo_epi16(q233_ev[4], q233_ev[12]), _mm256_unpackhi_epi16(q233_ev[4], q233_ev[12]),  5, 29, 7);
    SIMD_STEP_MAJ_AVX2(_mm256_unpacklo_epi16(q233_ev[6], q233_ev[14]), _mm256_unpackhi_epi16(q233_ev[6], q233_ev[14]), 29,  9, 4);
    SIMD_STEP_MAJ_AVX2(_mm256_unpacklo_epi16(q233_ev[5], q233_ev[13]), _mm256_unpackhi_epi16(q233_ev[5], q233_ev[13]),  9, 15, 1);
    SIMD_STEP_MAJ_AVX2(_mm256_unpacklo_epi16(q233_ev[0], q233_ev[ 8]), _mm256_unpackhi_epi16(q233_ev[0], q233_ev[ 8]), 15,  5, 6);
    SIMD_STEP_MAJ_AVX2(_mm256_unpacklo_epi16(q233_ev[3], q233_ev[11]), _mm256_unpackhi_epi16(q233_ev[3], q233_ev[11]),  5, 29, 2);

    /* Round 3 */
    SIMD_STEP_IF_AVX2 (_mm256_unpacklo_epi16(q233_od[6], q233_od[14]), _mm256_unpackhi_epi16(q233_od[6], q233_od[14]),  4, 13, 3);
    SIMD_STEP_IF_AVX2 (_mm256_unpacklo_epi16(q233_od[0], q233_od[ 8]), _mm256_unpackhi_epi16(q233_od[0], q233_od[ 8]), 13, 10, 5);
    SIMD_STEP_IF_AVX2 (_mm256_unpacklo_epi16(q233_od[1], q233_od[ 9]), _mm256_unpackhi_epi16(q233_od[1], q233_od[ 9]), 10, 25, 7);
    SIMD_STEP_IF_AVX2 (_mm256_unpacklo_epi16(q233_od[7], q233_od[15]), _mm256_unpackhi_epi16(q233_od[7], q233_od[15]), 25,  4, 4);
    SIMD_STEP_MAJ_AVX2(_mm256_unpacklo_epi16(q233_od[3], q233_od[11]), _mm256_unpackhi_epi16(q233_od[3], q233_od[11]),  4, 13, 1);
    SIMD_STEP_MAJ_AVX2(_mm256_unpacklo_epi16(q233_od[5], q233_od[13]), _mm256_unpackhi_epi16(q233_od[5], q233_od[13]), 13, 10, 6);
    SIMD_STEP_MAJ_AVX2(_mm256_unpacklo_epi16(q233_od[4], q233_od[12]), _mm256_unpackhi_epi16(q233_od[4], q233_od[12]), 10, 25, 2);
    SIMD_STEP_MAJ_AVX2(_mm256_unpacklo_epi16(q233_od[2], q233_od[10]), _mm256_unpackhi_epi16(q233_od[2], q233_od[10]), 25,  4, 3);

    /* Final 4 feed-forward steps */
    SIMD_STEP_IF_AVX2(S0, S1,  4, 13, 5);
    SIMD_STEP_IF_AVX2(S2, S3, 13, 10, 7);
    SIMD_STEP_IF_AVX2(S4, S5, 10, 25, 4);
    SIMD_STEP_IF_AVX2(S6, S7, 25,  4, 1);

    S[0] = A0; S[1] = A1; S[2] = B0; S[3] = B1;
    S[4] = C0; S[5] = C1; S[6] = D0; S[7] = D1;
}

#undef SIMD_STEP_IF_AVX2
#undef SIMD_STEP_MAJ_AVX2

void xmrig_simd512_x2_avx2(
    const uint8_t *in0, const uint8_t *in1, size_t size,
    uint8_t *out0, uint8_t *out1)
{
    __m256i S[8];
    for (int i = 0; i < 8; ++i) {
        S[i] = bcast_128(SIMD_IV512_AVX2 + i * 4);
    }

    const uint64_t total_bits = (uint64_t)size * 8ULL;
    size_t off = 0;
    while (size - off >= 128) {
        simd_compress_big_x2_avx2(S, in0 + off, in1 + off, 0);
        off += 128;
    }

    const size_t rem = size - off;
    uint8_t b0[128], b1[128];
    if (rem > 0) {
        memset(b0, 0, sizeof(b0));
        memset(b1, 0, sizeof(b1));
        memcpy(b0, in0 + off, rem);
        memcpy(b1, in1 + off, rem);
        simd_compress_big_x2_avx2(S, b0, b1, 0);
    }

    memset(b0, 0, sizeof(b0));
    store_le64_avx2(b0, total_bits);
    simd_compress_big_x2_avx2(S, b0, b0, 1);

    for (int i = 0; i < 4; ++i) {
        _mm_storeu_si128((__m128i *)(out0 + i * 16), _mm256_castsi256_si128(S[i]));
        _mm_storeu_si128((__m128i *)(out1 + i * 16), _mm256_extracti128_si256(S[i], 1));
    }
}

#else

typedef int xmrig_sph_simd_avx2_unused;

#endif /* XMRIG_GHOSTRIDER_AVX2 */
