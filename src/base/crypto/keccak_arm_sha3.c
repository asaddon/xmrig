/*
 * ARMv8.2-SHA3 (EOR3 / RAX1 / XAR / BCAX) Keccak-p[1600] implementation.
 * Uses hardware EOR3, RAX1, XAR, and BCAX instructions in 128-bit NEON registers
 * (all 25 state lanes live in v0..v24 with zero stack spills).
 */

#include "keccak_arm_sha3.h"

#if defined(__aarch64__) && defined(__ARM_FEATURE_SHA3)

#include <arm_neon.h>
#include <string.h>

static const uint64_t KECCAK_RC_SHA3[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL, 0x8000000080008000ULL,
    0x000000000000808bULL, 0x0000000080000001ULL, 0x8000000080008081ULL, 0x8000000000008009ULL,
    0x000000000000008aULL, 0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
    0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL, 0x8000000000008003ULL,
    0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800aULL, 0x800000008000000aULL,
    0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL
};

#define EOR3(a, b, c)  veor3q_u64((a), (b), (c))
#define RAX1(a, b)     vrax1q_u64((a), (b))
/* vxarq_u64(a, b, imm) computes ROR64(a ^ b, imm); ROL64(a ^ b, r) = ROR64(a ^ b, 64 - r) */
#define XAR_ROL(a, b, r) vxarq_u64((a), (b), (64 - (r)))
/* vbcaxq_u64(a, b, c) computes a ^ (b & ~c); Keccak Chi: A ^ ((~B) & C) = A ^ (C & ~B) */
#define CHI(a, b, c)   vbcaxq_u64((a), (c), (b))

#define SHA3_ROUND_BODY(rc, Sba, Sbe, Sbi, Sbo, Sbu, Sga, Sge, Sgi, Sgo, Sgu, \
                        Ska, Ske, Ski, Sko, Sku, Sma, Sme, Smi, Smo, Smu, \
                        Ssa, Sse, Ssi, Sso, Ssu, \
                        Dba, Dbe, Dbi, Dbo, Dbu, Dga, Dge, Dgi, Dgo, Dgu, \
                        Dka, Dke, Dki, Dko, Dku, Dma, Dme, Dmi, Dmo, Dmu, \
                        Dsa, Dse, Dsi, Dso, Dsu) do { \
    uint64x2_t BCa = EOR3(Sba, Sga, EOR3(Ska, Sma, Ssa)); \
    uint64x2_t BCe = EOR3(Sbe, Sge, EOR3(Ske, Sme, Sse)); \
    uint64x2_t BCi = EOR3(Sbi, Sgi, EOR3(Ski, Smi, Ssi)); \
    uint64x2_t BCo = EOR3(Sbo, Sgo, EOR3(Sko, Smo, Sso)); \
    uint64x2_t BCu = EOR3(Sbu, Sgu, EOR3(Sku, Smu, Ssu)); \
    \
    uint64x2_t Da = RAX1(BCu, BCe); \
    uint64x2_t De = RAX1(BCa, BCi); \
    uint64x2_t Di = RAX1(BCe, BCo); \
    uint64x2_t Do = RAX1(BCi, BCu); \
    uint64x2_t Du = RAX1(BCo, BCa); \
    \
    BCa = veorq_u64(Sba, Da); \
    BCe = XAR_ROL(Sge, De, 44); \
    BCi = XAR_ROL(Ski, Di, 43); \
    BCo = XAR_ROL(Smo, Do, 21); \
    BCu = XAR_ROL(Ssu, Du, 14); \
    Dba = veorq_u64(CHI(BCa, BCe, BCi), vdupq_n_u64(rc)); \
    Dbe = CHI(BCe, BCi, BCo); \
    Dbi = CHI(BCi, BCo, BCu); \
    Dbo = CHI(BCo, BCu, BCa); \
    Dbu = CHI(BCu, BCa, BCe); \
    \
    BCa = XAR_ROL(Sbo, Do, 28); \
    BCe = XAR_ROL(Sgu, Du, 20); \
    BCi = XAR_ROL(Ska, Da,  3); \
    BCo = XAR_ROL(Sme, De, 45); \
    BCu = XAR_ROL(Ssi, Di, 61); \
    Dga = CHI(BCa, BCe, BCi); \
    Dge = CHI(BCe, BCi, BCo); \
    Dgi = CHI(BCi, BCo, BCu); \
    Dgo = CHI(BCo, BCu, BCa); \
    Dgu = CHI(BCu, BCa, BCe); \
    \
    BCa = XAR_ROL(Sbe, De,  1); \
    BCe = XAR_ROL(Sgi, Di,  6); \
    BCi = XAR_ROL(Sko, Do, 25); \
    BCo = XAR_ROL(Smu, Du,  8); \
    BCu = XAR_ROL(Ssa, Da, 18); \
    Dka = CHI(BCa, BCe, BCi); \
    Dke = CHI(BCe, BCi, BCo); \
    Dki = CHI(BCi, BCo, BCu); \
    Dko = CHI(BCo, BCu, BCa); \
    Dku = CHI(BCu, BCa, BCe); \
    \
    BCa = XAR_ROL(Sbu, Du, 27); \
    BCe = XAR_ROL(Sga, Da, 36); \
    BCi = XAR_ROL(Ske, De, 10); \
    BCo = XAR_ROL(Smi, Di, 15); \
    BCu = XAR_ROL(Sso, Do, 56); \
    Dma = CHI(BCa, BCe, BCi); \
    Dme = CHI(BCe, BCi, BCo); \
    Dmi = CHI(BCi, BCo, BCu); \
    Dmo = CHI(BCo, BCu, BCa); \
    Dmu = CHI(BCu, BCa, BCe); \
    \
    BCa = XAR_ROL(Sbi, Di, 62); \
    BCe = XAR_ROL(Sgo, Do, 55); \
    BCi = XAR_ROL(Sku, Du, 39); \
    BCo = XAR_ROL(Sma, Da, 41); \
    BCu = XAR_ROL(Sse, De,  2); \
    Dsa = CHI(BCa, BCe, BCi); \
    Dse = CHI(BCe, BCi, BCo); \
    Dsi = CHI(BCi, BCo, BCu); \
    Dso = CHI(BCo, BCu, BCa); \
    Dsu = CHI(BCu, BCa, BCe); \
} while (0)

static inline void keccak_permute_arm_sha3_range(uint64_t *st, int start_round, int end_round)
{
    uint64x2_t Aba = vld1q_dup_u64(st +  0), Abe = vld1q_dup_u64(st +  1), Abi = vld1q_dup_u64(st +  2), Abo = vld1q_dup_u64(st +  3), Abu = vld1q_dup_u64(st +  4);
    uint64x2_t Aga = vld1q_dup_u64(st +  5), Age = vld1q_dup_u64(st +  6), Agi = vld1q_dup_u64(st +  7), Ago = vld1q_dup_u64(st +  8), Agu = vld1q_dup_u64(st +  9);
    uint64x2_t Aka = vld1q_dup_u64(st + 10), Ake = vld1q_dup_u64(st + 11), Aki = vld1q_dup_u64(st + 12), Ako = vld1q_dup_u64(st + 13), Aku = vld1q_dup_u64(st + 14);
    uint64x2_t Ama = vld1q_dup_u64(st + 15), Ame = vld1q_dup_u64(st + 16), Ami = vld1q_dup_u64(st + 17), Amo = vld1q_dup_u64(st + 18), Amu = vld1q_dup_u64(st + 19);
    uint64x2_t Asa = vld1q_dup_u64(st + 20), Ase = vld1q_dup_u64(st + 21), Asi = vld1q_dup_u64(st + 22), Aso = vld1q_dup_u64(st + 23), Asu = vld1q_dup_u64(st + 24);

    uint64x2_t Eba, Ebe, Ebi, Ebo, Ebu;
    uint64x2_t Ega, Ege, Egi, Ego, Egu;
    uint64x2_t Eka, Eke, Eki, Eko, Eku;
    uint64x2_t Ema, Eme, Emi, Emo, Emu;
    uint64x2_t Esa, Ese, Esi, Eso, Esu;

    int r = start_round;
    for (; r + 1 < end_round; r += 2) {
        SHA3_ROUND_BODY(KECCAK_RC_SHA3[r],
            Aba, Abe, Abi, Abo, Abu, Aga, Age, Agi, Ago, Agu,
            Aka, Ake, Aki, Ako, Aku, Ama, Ame, Ami, Amo, Amu,
            Asa, Ase, Asi, Aso, Asu,
            Eba, Ebe, Ebi, Ebo, Ebu, Ega, Ege, Egi, Ego, Egu,
            Eka, Eke, Eki, Eko, Eku, Ema, Eme, Emi, Emo, Emu,
            Esa, Ese, Esi, Eso, Esu);

        SHA3_ROUND_BODY(KECCAK_RC_SHA3[r + 1],
            Eba, Ebe, Ebi, Ebo, Ebu, Ega, Ege, Egi, Ego, Egu,
            Eka, Eke, Eki, Eko, Eku, Ema, Eme, Emi, Emo, Emu,
            Esa, Ese, Esi, Eso, Esu,
            Aba, Abe, Abi, Abo, Abu, Aga, Age, Agi, Ago, Agu,
            Aka, Ake, Aki, Ako, Aku, Ama, Ame, Ami, Amo, Amu,
            Asa, Ase, Asi, Aso, Asu);
    }

    if (r < end_round) {
        SHA3_ROUND_BODY(KECCAK_RC_SHA3[r],
            Aba, Abe, Abi, Abo, Abu, Aga, Age, Agi, Ago, Agu,
            Aka, Ake, Aki, Ako, Aku, Ama, Ame, Ami, Amo, Amu,
            Asa, Ase, Asi, Aso, Asu,
            Eba, Ebe, Ebi, Ebo, Ebu, Ega, Ege, Egi, Ego, Egu,
            Eka, Eke, Eki, Eko, Eku, Ema, Eme, Emi, Emo, Emu,
            Esa, Ese, Esi, Eso, Esu);
        Aba = Eba; Abe = Ebe; Abi = Ebi; Abo = Ebo; Abu = Ebu;
        Aga = Ega; Age = Ege; Agi = Egi; Ago = Ego; Agu = Egu;
        Aka = Eka; Ake = Eke; Aki = Eki; Ako = Eko; Aku = Eku;
        Ama = Ema; Ame = Eme; Ami = Emi; Amo = Emo; Amu = Emu;
        Asa = Esa; Ase = Ese; Asi = Esi; Aso = Eso; Asu = Esu;
    }

    vst1q_lane_u64(st +  0, Aba, 0); vst1q_lane_u64(st +  1, Abe, 0); vst1q_lane_u64(st +  2, Abi, 0); vst1q_lane_u64(st +  3, Abo, 0); vst1q_lane_u64(st +  4, Abu, 0);
    vst1q_lane_u64(st +  5, Aga, 0); vst1q_lane_u64(st +  6, Age, 0); vst1q_lane_u64(st +  7, Agi, 0); vst1q_lane_u64(st +  8, Ago, 0); vst1q_lane_u64(st +  9, Agu, 0);
    vst1q_lane_u64(st + 10, Aka, 0); vst1q_lane_u64(st + 11, Ake, 0); vst1q_lane_u64(st + 12, Aki, 0); vst1q_lane_u64(st + 13, Ako, 0); vst1q_lane_u64(st + 14, Aku, 0);
    vst1q_lane_u64(st + 15, Ama, 0); vst1q_lane_u64(st + 16, Ame, 0); vst1q_lane_u64(st + 17, Ami, 0); vst1q_lane_u64(st + 18, Amo, 0); vst1q_lane_u64(st + 19, Amu, 0);
    vst1q_lane_u64(st + 20, Asa, 0); vst1q_lane_u64(st + 21, Ase, 0); vst1q_lane_u64(st + 22, Asi, 0); vst1q_lane_u64(st + 23, Aso, 0); vst1q_lane_u64(st + 24, Asu, 0);
}

static inline void keccak_permute_x2_arm_sha3(uint64x2_t st[25])
{
    uint64x2_t Aba = st[ 0], Abe = st[ 1], Abi = st[ 2], Abo = st[ 3], Abu = st[ 4];
    uint64x2_t Aga = st[ 5], Age = st[ 6], Agi = st[ 7], Ago = st[ 8], Agu = st[ 9];
    uint64x2_t Aka = st[10], Ake = st[11], Aki = st[12], Ako = st[13], Aku = st[14];
    uint64x2_t Ama = st[15], Ame = st[16], Ami = st[17], Amo = st[18], Amu = st[19];
    uint64x2_t Asa = st[20], Ase = st[21], Asi = st[22], Aso = st[23], Asu = st[24];

    uint64x2_t Eba, Ebe, Ebi, Ebo, Ebu;
    uint64x2_t Ega, Ege, Egi, Ego, Egu;
    uint64x2_t Eka, Eke, Eki, Eko, Eku;
    uint64x2_t Ema, Eme, Emi, Emo, Emu;
    uint64x2_t Esa, Ese, Esi, Eso, Esu;

    for (int r = 0; r < 24; r += 2) {
        SHA3_ROUND_BODY(KECCAK_RC_SHA3[r],
            Aba, Abe, Abi, Abo, Abu, Aga, Age, Agi, Ago, Agu,
            Aka, Ake, Aki, Ako, Aku, Ama, Ame, Ami, Amo, Amu,
            Asa, Ase, Asi, Aso, Asu,
            Eba, Ebe, Ebi, Ebo, Ebu, Ega, Ege, Egi, Ego, Egu,
            Eka, Eke, Eki, Eko, Eku, Ema, Eme, Emi, Emo, Emu,
            Esa, Ese, Esi, Eso, Esu);

        SHA3_ROUND_BODY(KECCAK_RC_SHA3[r + 1],
            Eba, Ebe, Ebi, Ebo, Ebu, Ega, Ege, Egi, Ego, Egu,
            Eka, Eke, Eki, Eko, Eku, Ema, Eme, Emi, Emo, Emu,
            Esa, Ese, Esi, Eso, Esu,
            Aba, Abe, Abi, Abo, Abu, Aga, Age, Agi, Ago, Agu,
            Aka, Ake, Aki, Ako, Aku, Ama, Ame, Ami, Amo, Amu,
            Asa, Ase, Asi, Aso, Asu);
    }

    st[ 0] = Aba; st[ 1] = Abe; st[ 2] = Abi; st[ 3] = Abo; st[ 4] = Abu;
    st[ 5] = Aga; st[ 6] = Age; st[ 7] = Agi; st[ 8] = Ago; st[ 9] = Agu;
    st[10] = Aka; st[11] = Ake; st[12] = Aki; st[13] = Ako; st[14] = Aku;
    st[15] = Ama; st[16] = Ame; st[17] = Ami; st[18] = Amo; st[19] = Amu;
    st[20] = Asa; st[21] = Ase; st[22] = Asi; st[23] = Aso; st[24] = Asu;
}

#undef EOR3
#undef RAX1
#undef XAR_ROL
#undef CHI
#undef SHA3_ROUND_BODY

static inline uint64_t load_le64_sha3(const uint8_t *p)
{
    uint64_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline void keccak_1x_arm_sha3_common(
    const uint8_t *data, size_t size, uint8_t *output,
    size_t rate_bytes, size_t out_bytes, uint8_t domain_byte)
{
    uint64_t st[25];
    memset(st, 0, sizeof(st));
    const size_t rate_lanes = rate_bytes / 8;

    size_t off = 0;
    while (size - off >= rate_bytes) {
        for (size_t i = 0; i < rate_lanes; ++i) {
            st[i] ^= load_le64_sha3(data + off + i * 8);
        }
        keccak_permute_arm_sha3_range(st, 0, 24);
        off += rate_bytes;
    }

    const size_t rem = size - off;
    uint8_t blk[136];
    memset(blk, 0, rate_bytes);
    if (rem > 0) {
        memcpy(blk, data + off, rem);
    }
    blk[rem] = domain_byte;
    blk[rate_bytes - 1] |= 0x80;
    for (size_t i = 0; i < rate_lanes; ++i) {
        st[i] ^= load_le64_sha3(blk + i * 8);
    }
    keccak_permute_arm_sha3_range(st, 0, 24);
    memcpy(output, st, out_bytes);
}

static inline void keccak_x2_arm_sha3_common(
    const uint8_t *in0, const uint8_t *in1, size_t size,
    uint8_t *out0, uint8_t *out1,
    size_t rate_bytes, size_t out_lanes, uint8_t domain_byte)
{
    uint64x2_t st[25];
    const uint64x2_t zero = vdupq_n_u64(0);
    for (int i = 0; i < 25; ++i) {
        st[i] = zero;
    }

    const size_t rate_lanes = rate_bytes / 8;
    size_t off = 0;
    while (size - off >= rate_bytes) {
        for (size_t i = 0; i < rate_lanes; ++i) {
            uint64_t pair[2] = {
                load_le64_sha3(in0 + off + i * 8),
                load_le64_sha3(in1 + off + i * 8)
            };
            st[i] = veorq_u64(st[i], vld1q_u64(pair));
        }
        keccak_permute_x2_arm_sha3(st);
        off += rate_bytes;
    }

    const size_t rem = size - off;
    uint8_t b0[136], b1[136];
    memset(b0, 0, rate_bytes);
    memset(b1, 0, rate_bytes);
    if (rem > 0) {
        memcpy(b0, in0 + off, rem);
        memcpy(b1, in1 + off, rem);
    }
    b0[rem] = domain_byte; b0[rate_bytes - 1] |= 0x80;
    b1[rem] = domain_byte; b1[rate_bytes - 1] |= 0x80;
    for (size_t i = 0; i < rate_lanes; ++i) {
        uint64_t pair[2] = {
            load_le64_sha3(b0 + i * 8),
            load_le64_sha3(b1 + i * 8)
        };
        st[i] = veorq_u64(st[i], vld1q_u64(pair));
    }
    keccak_permute_x2_arm_sha3(st);

    for (size_t i = 0; i < out_lanes; ++i) {
        uint64_t pair[2];
        vst1q_u64(pair, st[i]);
        memcpy(out0 + i * 8, &pair[0], 8);
        memcpy(out1 + i * 8, &pair[1], 8);
    }
}

int xmrig_arm_sha3_compiled(void)
{
    return 1;
}

void xmrig_keccakf_arm_sha3(uint64_t st[25], int rounds)
{
    if (rounds > 24) {
        rounds = 24;
    }
    if (rounds > 0) {
        keccak_permute_arm_sha3_range(st, 0, rounds);
    }
}

void xmrig_keccakp1600_arm_sha3_12(void *state)
{
    keccak_permute_arm_sha3_range((uint64_t *)state, 12, 24);
}

void xmrig_keccakp1600_arm_sha3_24(void *state)
{
    keccak_permute_arm_sha3_range((uint64_t *)state, 0, 24);
}

void xmrig_keccak512_arm_sha3(const uint8_t *data, size_t size, uint8_t *output)
{
    keccak_1x_arm_sha3_common(data, size, output, 72, 64, 0x01);
}

void xmrig_flex_keccak512_arm_sha3(const uint8_t *data, size_t size, uint8_t *output)
{
    keccak_1x_arm_sha3_common(data, size, output, 72, 64, 0x06);
}

void xmrig_flex_keccak256_arm_sha3(const uint8_t *data, size_t size, uint8_t *output)
{
    keccak_1x_arm_sha3_common(data, size, output, 136, 32, 0x06);
}

void xmrig_keccak512_x2_arm_sha3(
    const uint8_t *in0, const uint8_t *in1, size_t size,
    uint8_t *out0, uint8_t *out1)
{
    keccak_x2_arm_sha3_common(in0, in1, size, out0, out1, 72, 8, 0x01);
}

void xmrig_flex_keccak512_x2_arm_sha3(
    const uint8_t *in0, const uint8_t *in1, size_t size,
    uint8_t *out0, uint8_t *out1)
{
    keccak_x2_arm_sha3_common(in0, in1, size, out0, out1, 72, 8, 0x06);
}

void xmrig_flex_keccak256_x2_arm_sha3(
    const uint8_t *in0, const uint8_t *in1, size_t size,
    uint8_t *out0, uint8_t *out1)
{
    keccak_x2_arm_sha3_common(in0, in1, size, out0, out1, 136, 4, 0x06);
}

#elif defined(XMRIG_KECCAK_ARM64)

int xmrig_arm_sha3_compiled(void)
{
    return 0;
}

void xmrig_keccakf_arm_sha3(uint64_t st[25], int rounds)
{
    (void)st;
    (void)rounds;
}

void xmrig_keccakp1600_arm_sha3_12(void *state)
{
    (void)state;
}

void xmrig_keccakp1600_arm_sha3_24(void *state)
{
    (void)state;
}

void xmrig_keccak512_arm_sha3(const uint8_t *data, size_t size, uint8_t *output)
{
    (void)data; (void)size; (void)output;
}

void xmrig_flex_keccak512_arm_sha3(const uint8_t *data, size_t size, uint8_t *output)
{
    (void)data; (void)size; (void)output;
}

void xmrig_flex_keccak256_arm_sha3(const uint8_t *data, size_t size, uint8_t *output)
{
    (void)data; (void)size; (void)output;
}

void xmrig_keccak512_x2_arm_sha3(
    const uint8_t *in0, const uint8_t *in1, size_t size,
    uint8_t *out0, uint8_t *out1)
{
    (void)in0; (void)in1; (void)size; (void)out0; (void)out1;
}

void xmrig_flex_keccak512_x2_arm_sha3(
    const uint8_t *in0, const uint8_t *in1, size_t size,
    uint8_t *out0, uint8_t *out1)
{
    (void)in0; (void)in1; (void)size; (void)out0; (void)out1;
}

void xmrig_flex_keccak256_x2_arm_sha3(
    const uint8_t *in0, const uint8_t *in1, size_t size,
    uint8_t *out0, uint8_t *out1)
{
    (void)in0; (void)in1; (void)size; (void)out0; (void)out1;
}

#else

typedef int xmrig_keccak_arm_sha3_unused;

#endif
