/*
 * Unrolled 64-bit Keccak-p[1600] implementation (SnP-compatible)
 * Replaces KeccakP-1600-reference.c for Panthera / KangarooTwelve.
 */

#include <assert.h>
#include <stdint.h>
#include <string.h>
#include "brg_endian.h"
#include "base/crypto/keccak_arm_sha3.h"

typedef uint64_t tKeccakLane;

#define ROL64(a, offset) (((a) << (offset)) | ((a) >> (64 - (offset))))

static const tKeccakLane KeccakRoundConstants[24] = {
    0x0000000000000001ULL,
    0x0000000000008082ULL,
    0x800000000000808aULL,
    0x8000000080008000ULL,
    0x000000000000808bULL,
    0x0000000080000001ULL,
    0x8000000080008081ULL,
    0x8000000000008009ULL,
    0x000000000000008aULL,
    0x0000000000000088ULL,
    0x0000000080008009ULL,
    0x000000008000000aULL,
    0x000000008000808bULL,
    0x800000000000008bULL,
    0x8000000000008089ULL,
    0x8000000000008003ULL,
    0x8000000000008002ULL,
    0x8000000000000080ULL,
    0x000000000000800aULL,
    0x800000008000000aULL,
    0x8000000080008081ULL,
    0x8000000000008080ULL,
    0x0000000080000001ULL,
    0x8000000080008008ULL,
};

#if (PLATFORM_BYTE_ORDER != IS_LITTLE_ENDIAN)
static inline tKeccakLane load64le(const unsigned char *p)
{
    return  ((tKeccakLane)p[0])
          | ((tKeccakLane)p[1] <<  8)
          | ((tKeccakLane)p[2] << 16)
          | ((tKeccakLane)p[3] << 24)
          | ((tKeccakLane)p[4] << 32)
          | ((tKeccakLane)p[5] << 40)
          | ((tKeccakLane)p[6] << 48)
          | ((tKeccakLane)p[7] << 56);
}

static inline void store64le(unsigned char *p, tKeccakLane v)
{
    p[0] = (unsigned char)(v);
    p[1] = (unsigned char)(v >>  8);
    p[2] = (unsigned char)(v >> 16);
    p[3] = (unsigned char)(v >> 24);
    p[4] = (unsigned char)(v >> 32);
    p[5] = (unsigned char)(v >> 40);
    p[6] = (unsigned char)(v >> 48);
    p[7] = (unsigned char)(v >> 56);
}
#endif

void KeccakP1600_Initialize(void *state)
{
    memset(state, 0, 200);
}

void KeccakP1600_AddByte(void *state, unsigned char byte, unsigned int offset)
{
    assert(offset < 200);
    ((unsigned char *)state)[offset] ^= byte;
}

void KeccakP1600_AddBytes(void *state, const unsigned char *data, unsigned int offset, unsigned int length)
{
    unsigned char *dst = (unsigned char *)state + offset;
    unsigned int i = 0;

    assert(offset < 200);
    assert(offset + length <= 200);

    while (i + 8 <= length) {
        uint64_t a, b;
        memcpy(&a, dst + i, 8);
        memcpy(&b, data + i, 8);
        a ^= b;
        memcpy(dst + i, &a, 8);
        i += 8;
    }
    while (i < length) {
        dst[i] ^= data[i];
        ++i;
    }
}

void KeccakP1600_OverwriteBytes(void *state, const unsigned char *data, unsigned int offset, unsigned int length)
{
    assert(offset < 200);
    assert(offset + length <= 200);
    memcpy((unsigned char *)state + offset, data, length);
}

void KeccakP1600_OverwriteWithZeroes(void *state, unsigned int byteCount)
{
    assert(byteCount <= 200);
    memset(state, 0, byteCount);
}

void KeccakP1600_ExtractBytes(const void *state, unsigned char *data, unsigned int offset, unsigned int length)
{
    assert(offset < 200);
    assert(offset + length <= 200);
    memcpy(data, (const unsigned char *)state + offset, length);
}

void KeccakP1600_ExtractAndAddBytes(const void *state, const unsigned char *input, unsigned char *output, unsigned int offset, unsigned int length)
{
    const unsigned char *src = (const unsigned char *)state + offset;
    unsigned int i = 0;

    assert(offset < 200);
    assert(offset + length <= 200);

    while (i + 8 <= length) {
        uint64_t a, b;
        memcpy(&a, src + i, 8);
        memcpy(&b, input + i, 8);
        a ^= b;
        memcpy(output + i, &a, 8);
        i += 8;
    }
    while (i < length) {
        output[i] = input[i] ^ src[i];
        ++i;
    }
}

#define DECLARE_STATE_VARS \
    tKeccakLane Aba, Abe, Abi, Abo, Abu; \
    tKeccakLane Aga, Age, Agi, Ago, Agu; \
    tKeccakLane Aka, Ake, Aki, Ako, Aku; \
    tKeccakLane Ama, Ame, Ami, Amo, Amu; \
    tKeccakLane Asa, Ase, Asi, Aso, Asu; \
    tKeccakLane BCa, BCe, BCi, BCo, BCu; \
    tKeccakLane Da, De, Di, Do, Du; \
    tKeccakLane Eba, Ebe, Ebi, Ebo, Ebu; \
    tKeccakLane Ega, Ege, Egi, Ego, Egu; \
    tKeccakLane Eka, Eke, Eki, Eko, Eku; \
    tKeccakLane Ema, Eme, Emi, Emo, Emu; \
    tKeccakLane Esa, Ese, Esi, Eso, Esu

#if (PLATFORM_BYTE_ORDER == IS_LITTLE_ENDIAN)
#define LOAD_STATE(state) \
    do { \
        const tKeccakLane *s = (const tKeccakLane *)(state); \
        Aba = s[ 0]; Abe = s[ 1]; Abi = s[ 2]; Abo = s[ 3]; Abu = s[ 4]; \
        Aga = s[ 5]; Age = s[ 6]; Agi = s[ 7]; Ago = s[ 8]; Agu = s[ 9]; \
        Aka = s[10]; Ake = s[11]; Aki = s[12]; Ako = s[13]; Aku = s[14]; \
        Ama = s[15]; Ame = s[16]; Ami = s[17]; Amo = s[18]; Amu = s[19]; \
        Asa = s[20]; Ase = s[21]; Asi = s[22]; Aso = s[23]; Asu = s[24]; \
    } while (0)

#define STORE_STATE(state) \
    do { \
        tKeccakLane *s = (tKeccakLane *)(state); \
        s[ 0] = Aba; s[ 1] = Abe; s[ 2] = Abi; s[ 3] = Abo; s[ 4] = Abu; \
        s[ 5] = Aga; s[ 6] = Age; s[ 7] = Agi; s[ 8] = Ago; s[ 9] = Agu; \
        s[10] = Aka; s[11] = Ake; s[12] = Aki; s[13] = Ako; s[14] = Aku; \
        s[15] = Ama; s[16] = Ame; s[17] = Ami; s[18] = Amo; s[19] = Amu; \
        s[20] = Asa; s[21] = Ase; s[22] = Asi; s[23] = Aso; s[24] = Asu; \
    } while (0)
#else
#define LOAD_STATE(state) \
    do { \
        const unsigned char *s = (const unsigned char *)(state); \
        Aba = load64le(s +   0); Abe = load64le(s +   8); Abi = load64le(s +  16); Abo = load64le(s +  24); Abu = load64le(s +  32); \
        Aga = load64le(s +  40); Age = load64le(s +  48); Agi = load64le(s +  56); Ago = load64le(s +  64); Agu = load64le(s +  72); \
        Aka = load64le(s +  80); Ake = load64le(s +  88); Aki = load64le(s +  96); Ako = load64le(s + 104); Aku = load64le(s + 112); \
        Ama = load64le(s + 120); Ame = load64le(s + 128); Ami = load64le(s + 136); Amo = load64le(s + 144); Amu = load64le(s + 152); \
        Asa = load64le(s + 160); Ase = load64le(s + 168); Asi = load64le(s + 176); Aso = load64le(s + 184); Asu = load64le(s + 192); \
    } while (0)

#define STORE_STATE(state) \
    do { \
        unsigned char *s = (unsigned char *)(state); \
        store64le(s +   0, Aba); store64le(s +   8, Abe); store64le(s +  16, Abi); store64le(s +  24, Abo); store64le(s +  32, Abu); \
        store64le(s +  40, Aga); store64le(s +  48, Age); store64le(s +  56, Agi); store64le(s +  64, Ago); store64le(s +  72, Agu); \
        store64le(s +  80, Aka); store64le(s +  88, Ake); store64le(s +  96, Aki); store64le(s + 104, Ako); store64le(s + 112, Aku); \
        store64le(s + 120, Ama); store64le(s + 128, Ame); store64le(s + 136, Ami); store64le(s + 144, Amo); store64le(s + 152, Amu); \
        store64le(s + 160, Asa); store64le(s + 168, Ase); store64le(s + 176, Asi); store64le(s + 184, Aso); store64le(s + 192, Asu); \
    } while (0)
#endif

#define PREPARE_THETA \
    BCa = Aba ^ Aga ^ Aka ^ Ama ^ Asa; \
    BCe = Abe ^ Age ^ Ake ^ Ame ^ Ase; \
    BCi = Abi ^ Agi ^ Aki ^ Ami ^ Asi; \
    BCo = Abo ^ Ago ^ Ako ^ Amo ^ Aso; \
    BCu = Abu ^ Agu ^ Aku ^ Amu ^ Asu

#define THETA_RHO_PI_CHI_IOTA_A_TO_E(rc) \
    Da = BCu ^ ROL64(BCe, 1); \
    De = BCa ^ ROL64(BCi, 1); \
    Di = BCe ^ ROL64(BCo, 1); \
    Do = BCi ^ ROL64(BCu, 1); \
    Du = BCo ^ ROL64(BCa, 1); \
    Aba ^= Da; BCa = Aba; \
    Age ^= De; BCe = ROL64(Age, 44); \
    Aki ^= Di; BCi = ROL64(Aki, 43); \
    Amo ^= Do; BCo = ROL64(Amo, 21); \
    Asu ^= Du; BCu = ROL64(Asu, 14); \
    Eba = BCa ^ ((~BCe) & BCi) ^ (rc); \
    Ebe = BCe ^ ((~BCi) & BCo); \
    Ebi = BCi ^ ((~BCo) & BCu); \
    Ebo = BCo ^ ((~BCu) & BCa); \
    Ebu = BCu ^ ((~BCa) & BCe); \
    Abo ^= Do; BCa = ROL64(Abo, 28); \
    Agu ^= Du; BCe = ROL64(Agu, 20); \
    Aka ^= Da; BCi = ROL64(Aka,  3); \
    Ame ^= De; BCo = ROL64(Ame, 45); \
    Asi ^= Di; BCu = ROL64(Asi, 61); \
    Ega = BCa ^ ((~BCe) & BCi); \
    Ege = BCe ^ ((~BCi) & BCo); \
    Egi = BCi ^ ((~BCo) & BCu); \
    Ego = BCo ^ ((~BCu) & BCa); \
    Egu = BCu ^ ((~BCa) & BCe); \
    Abe ^= De; BCa = ROL64(Abe,  1); \
    Agi ^= Di; BCe = ROL64(Agi,  6); \
    Ako ^= Do; BCi = ROL64(Ako, 25); \
    Amu ^= Du; BCo = ROL64(Amu,  8); \
    Asa ^= Da; BCu = ROL64(Asa, 18); \
    Eka = BCa ^ ((~BCe) & BCi); \
    Eke = BCe ^ ((~BCi) & BCo); \
    Eki = BCi ^ ((~BCo) & BCu); \
    Eko = BCo ^ ((~BCu) & BCa); \
    Eku = BCu ^ ((~BCa) & BCe); \
    Abu ^= Du; BCa = ROL64(Abu, 27); \
    Aga ^= Da; BCe = ROL64(Aga, 36); \
    Ake ^= De; BCi = ROL64(Ake, 10); \
    Ami ^= Di; BCo = ROL64(Ami, 15); \
    Aso ^= Do; BCu = ROL64(Aso, 56); \
    Ema = BCa ^ ((~BCe) & BCi); \
    Eme = BCe ^ ((~BCi) & BCo); \
    Emi = BCi ^ ((~BCo) & BCu); \
    Emo = BCo ^ ((~BCu) & BCa); \
    Emu = BCu ^ ((~BCa) & BCe); \
    Abi ^= Di; BCa = ROL64(Abi, 62); \
    Ago ^= Do; BCe = ROL64(Ago, 55); \
    Aku ^= Du; BCi = ROL64(Aku, 39); \
    Ama ^= Da; BCo = ROL64(Ama, 41); \
    Ase ^= De; BCu = ROL64(Ase,  2); \
    Esa = BCa ^ ((~BCe) & BCi); \
    Ese = BCe ^ ((~BCi) & BCo); \
    Esi = BCi ^ ((~BCo) & BCu); \
    Eso = BCo ^ ((~BCu) & BCa); \
    Esu = BCu ^ ((~BCa) & BCe); \
    BCa = Eba ^ Ega ^ Eka ^ Ema ^ Esa; \
    BCe = Ebe ^ Ege ^ Eke ^ Eme ^ Ese; \
    BCi = Ebi ^ Egi ^ Eki ^ Emi ^ Esi; \
    BCo = Ebo ^ Ego ^ Eko ^ Emo ^ Eso; \
    BCu = Ebu ^ Egu ^ Eku ^ Emu ^ Esu

#define THETA_RHO_PI_CHI_IOTA_E_TO_A(rc) \
    Da = BCu ^ ROL64(BCe, 1); \
    De = BCa ^ ROL64(BCi, 1); \
    Di = BCe ^ ROL64(BCo, 1); \
    Do = BCi ^ ROL64(BCu, 1); \
    Du = BCo ^ ROL64(BCa, 1); \
    Eba ^= Da; BCa = Eba; \
    Ege ^= De; BCe = ROL64(Ege, 44); \
    Eki ^= Di; BCi = ROL64(Eki, 43); \
    Emo ^= Do; BCo = ROL64(Emo, 21); \
    Esu ^= Du; BCu = ROL64(Esu, 14); \
    Aba = BCa ^ ((~BCe) & BCi) ^ (rc); \
    Abe = BCe ^ ((~BCi) & BCo); \
    Abi = BCi ^ ((~BCo) & BCu); \
    Abo = BCo ^ ((~BCu) & BCa); \
    Abu = BCu ^ ((~BCa) & BCe); \
    Ebo ^= Do; BCa = ROL64(Ebo, 28); \
    Egu ^= Du; BCe = ROL64(Egu, 20); \
    Eka ^= Da; BCi = ROL64(Eka,  3); \
    Eme ^= De; BCo = ROL64(Eme, 45); \
    Esi ^= Di; BCu = ROL64(Esi, 61); \
    Aga = BCa ^ ((~BCe) & BCi); \
    Age = BCe ^ ((~BCi) & BCo); \
    Agi = BCi ^ ((~BCo) & BCu); \
    Ago = BCo ^ ((~BCu) & BCa); \
    Agu = BCu ^ ((~BCa) & BCe); \
    Ebe ^= De; BCa = ROL64(Ebe,  1); \
    Egi ^= Di; BCe = ROL64(Egi,  6); \
    Eko ^= Do; BCi = ROL64(Eko, 25); \
    Emu ^= Du; BCo = ROL64(Emu,  8); \
    Esa ^= Da; BCu = ROL64(Esa, 18); \
    Aka = BCa ^ ((~BCe) & BCi); \
    Ake = BCe ^ ((~BCi) & BCo); \
    Aki = BCi ^ ((~BCo) & BCu); \
    Ako = BCo ^ ((~BCu) & BCa); \
    Aku = BCu ^ ((~BCa) & BCe); \
    Ebu ^= Du; BCa = ROL64(Ebu, 27); \
    Ega ^= Da; BCe = ROL64(Ega, 36); \
    Eke ^= De; BCi = ROL64(Eke, 10); \
    Emi ^= Di; BCo = ROL64(Emi, 15); \
    Eso ^= Do; BCu = ROL64(Eso, 56); \
    Ama = BCa ^ ((~BCe) & BCi); \
    Ame = BCe ^ ((~BCi) & BCo); \
    Ami = BCi ^ ((~BCo) & BCu); \
    Amo = BCo ^ ((~BCu) & BCa); \
    Amu = BCu ^ ((~BCa) & BCe); \
    Ebi ^= Di; BCa = ROL64(Ebi, 62); \
    Ego ^= Do; BCe = ROL64(Ego, 55); \
    Eku ^= Du; BCi = ROL64(Eku, 39); \
    Ema ^= Da; BCo = ROL64(Ema, 41); \
    Ese ^= De; BCu = ROL64(Ese,  2); \
    Asa = BCa ^ ((~BCe) & BCi); \
    Ase = BCe ^ ((~BCi) & BCo); \
    Asi = BCi ^ ((~BCo) & BCu); \
    Aso = BCo ^ ((~BCu) & BCa); \
    Asu = BCu ^ ((~BCa) & BCe); \
    BCa = Aba ^ Aga ^ Aka ^ Ama ^ Asa; \
    BCe = Abe ^ Age ^ Ake ^ Ame ^ Ase; \
    BCi = Abi ^ Agi ^ Aki ^ Ami ^ Asi; \
    BCo = Abo ^ Ago ^ Ako ^ Amo ^ Aso; \
    BCu = Abu ^ Agu ^ Aku ^ Amu ^ Asu

#define DOUBLE_ROUND(i) \
    THETA_RHO_PI_CHI_IOTA_A_TO_E(KeccakRoundConstants[(i)]); \
    THETA_RHO_PI_CHI_IOTA_E_TO_A(KeccakRoundConstants[(i) + 1])

void KeccakP1600_Permute_12rounds(void *state)
{
#if defined(XMRIG_KECCAK_ARM64) && (PLATFORM_BYTE_ORDER == IS_LITTLE_ENDIAN)
    if (xmrig_has_arm_sha3()) {
        xmrig_keccakp1600_arm_sha3_12(state);
        return;
    }
#endif
    DECLARE_STATE_VARS;
    LOAD_STATE(state);
    PREPARE_THETA;

    DOUBLE_ROUND(12);
    DOUBLE_ROUND(14);
    DOUBLE_ROUND(16);
    DOUBLE_ROUND(18);
    DOUBLE_ROUND(20);
    DOUBLE_ROUND(22);

    STORE_STATE(state);
}

void KeccakP1600_Permute_24rounds(void *state)
{
#if defined(XMRIG_KECCAK_ARM64) && (PLATFORM_BYTE_ORDER == IS_LITTLE_ENDIAN)
    if (xmrig_has_arm_sha3()) {
        xmrig_keccakp1600_arm_sha3_24(state);
        return;
    }
#endif
    DECLARE_STATE_VARS;
    LOAD_STATE(state);
    PREPARE_THETA;

    DOUBLE_ROUND( 0);
    DOUBLE_ROUND( 2);
    DOUBLE_ROUND( 4);
    DOUBLE_ROUND( 6);
    DOUBLE_ROUND( 8);
    DOUBLE_ROUND(10);
    DOUBLE_ROUND(12);
    DOUBLE_ROUND(14);
    DOUBLE_ROUND(16);
    DOUBLE_ROUND(18);
    DOUBLE_ROUND(20);
    DOUBLE_ROUND(22);

    STORE_STATE(state);
}

void KeccakP1600_Permute_Nrounds(void *state, unsigned int nrounds)
{
    DECLARE_STATE_VARS;
    unsigned int i;

    if (nrounds == 0) {
        return;
    }
    if (nrounds == 12) {
        KeccakP1600_Permute_12rounds(state);
        return;
    }
    if (nrounds == 24) {
        KeccakP1600_Permute_24rounds(state);
        return;
    }

    LOAD_STATE(state);
    PREPARE_THETA;

    i = 24 - nrounds;
    if (nrounds & 1) {
        THETA_RHO_PI_CHI_IOTA_A_TO_E(KeccakRoundConstants[i]);
        Aba = Eba; Abe = Ebe; Abi = Ebi; Abo = Ebo; Abu = Ebu;
        Aga = Ega; Age = Ege; Agi = Egi; Ago = Ego; Agu = Egu;
        Aka = Eka; Ake = Eke; Aki = Eki; Ako = Eko; Aku = Eku;
        Ama = Ema; Ame = Eme; Ami = Emi; Amo = Emo; Amu = Emu;
        Asa = Esa; Ase = Ese; Asi = Esi; Aso = Eso; Asu = Esu;
        ++i;
    }
    while (i < 24) {
        DOUBLE_ROUND(i);
        i += 2;
    }

    STORE_STATE(state);
}
