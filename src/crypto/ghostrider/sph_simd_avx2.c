/*
 * 4-way AVX2 Keccak-f1600 (Flex SHA3-512 / SHA3-256, domain byte 0x06)
 * Compiled in its own translation unit with -mavx2 (/arch:AVX2) and
 * strictly runtime-dispatched via Cpu::info()->hasAVX2().
 */

#include "sph_simd_avx2.h"

#ifdef XMRIG_GHOSTRIDER_AVX2

#include <string.h>
#include <immintrin.h>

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
        /* Round r: A -> E */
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

        /* Round r + 1: E -> A */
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

static inline uint64_t load_le64_avx2(const uint8_t *p)
{
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}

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

static inline void flex_keccak_x4_common(
    const uint8_t *in0, const uint8_t *in1, const uint8_t *in2, const uint8_t *in3,
    size_t size,
    uint8_t *out0, uint8_t *out1, uint8_t *out2, uint8_t *out3,
    size_t rate_bytes, size_t out_lanes)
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
    /* Flex uses NIST SHA3 domain byte 0x06 (flex_hard_coded_eb = 6) */
    b0[rem] = 0x06; b0[rate_bytes - 1] |= 0x80;
    b1[rem] = 0x06; b1[rate_bytes - 1] |= 0x80;
    b2[rem] = 0x06; b2[rate_bytes - 1] |= 0x80;
    b3[rem] = 0x06; b3[rate_bytes - 1] |= 0x80;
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
    flex_keccak_x4_common(in0, in1, in2, in3, size, out0, out1, out2, out3, 72, 8);
}

void xmrig_flex_keccak256_x4_avx2(
    const uint8_t *in0, const uint8_t *in1, const uint8_t *in2, const uint8_t *in3,
    size_t size,
    uint8_t *out0, uint8_t *out1, uint8_t *out2, uint8_t *out3)
{
    flex_keccak_x4_common(in0, in1, in2, in3, size, out0, out1, out2, out3, 136, 4);
}

#else

typedef int xmrig_sph_simd_avx2_unused;

#endif /* XMRIG_GHOSTRIDER_AVX2 */
