/*
 * Hardware SHA-256 single-block transform for Panthera (Yespower PBKDF2/HMAC):
 * - x86-64: SHA-NI (-O3 -msha -mssse3 on GCC/Clang, /O2 on MSVC)
 * - ARM64:  ARMv8 SHA2 (-O3 -march=armv8-a+crypto on GCC/Clang, /O2 on MSVC)
 */

#include "sha256_simd.h"

#if (defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64)) && (defined(__SHA__) || defined(_MSC_VER))

#include <immintrin.h>

#if defined(_MSC_VER)
#include <intrin.h>
static int detect_sha_ni(void)
{
    int info[4];
    __cpuid(info, 0);
    if (info[0] < 7) {
        return 0;
    }
    __cpuid(info, 1);
    if ((info[2] & (1 << 9)) == 0) { /* SSSE3 */
        return 0;
    }
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 29)) != 0; /* SHA-NI */
}
#else
#include <cpuid.h>
static int detect_sha_ni(void)
{
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid_max(0, 0) < 7) {
        return 0;
    }
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx) || (ecx & (1U << 9)) == 0) {
        return 0;
    }
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    return (ebx & (1U << 29)) != 0;
}
#endif

int xmrig_sha256_hw_available(void)
{
    static int cached = -1;
    if (cached < 0) {
        cached = detect_sha_ni();
    }
    return cached;
}

void xmrig_sha256_transform_hw(uint32_t state[8], const uint8_t block[64])
{
    const __m128i SHUF_MASK = _mm_set_epi64x(0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL);

    __m128i s_dcba = _mm_shuffle_epi32(_mm_loadu_si128((const __m128i *)(state + 0)), 0x1B);
    __m128i s_hgfe = _mm_shuffle_epi32(_mm_loadu_si128((const __m128i *)(state + 4)), 0x1B);
    __m128i STATE0 = _mm_unpackhi_epi64(s_hgfe, s_dcba); /* [f, e, b, a] */
    __m128i STATE1 = _mm_unpacklo_epi64(s_hgfe, s_dcba); /* [h, g, d, c] */
    const __m128i ABEF_SAVE = STATE0;
    const __m128i CDGH_SAVE = STATE1;

    __m128i MSG0, MSG1, MSG2, MSG3, MSG, TMP;

    /* Rounds 0-3 */
    MSG0   = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(block +  0)), SHUF_MASK);
    MSG    = _mm_add_epi32(MSG0, _mm_set_epi32((int)0xe9b5dba5U, (int)0xb5c0fbcfU, 0x71374491, 0x428a2f98));
    STATE1 = _mm_sha256rnds2_epu32(STATE1, STATE0, MSG);
    MSG    = _mm_shuffle_epi32(MSG, 0x0E);
    STATE0 = _mm_sha256rnds2_epu32(STATE0, STATE1, MSG);

    /* Rounds 4-7 */
    MSG1   = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(block + 16)), SHUF_MASK);
    MSG    = _mm_add_epi32(MSG1, _mm_set_epi32((int)0xab1c5ed5U, (int)0x923f82a4U, 0x59f111f1, 0x3956c25b));
    STATE1 = _mm_sha256rnds2_epu32(STATE1, STATE0, MSG);
    MSG    = _mm_shuffle_epi32(MSG, 0x0E);
    STATE0 = _mm_sha256rnds2_epu32(STATE0, STATE1, MSG);
    MSG0   = _mm_sha256msg1_epu32(MSG0, MSG1);

    /* Rounds 8-11 */
    MSG2   = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(block + 32)), SHUF_MASK);
    MSG    = _mm_add_epi32(MSG2, _mm_set_epi32(0x550c7dc3, 0x243185be, 0x12835b01, (int)0xd807aa98U));
    STATE1 = _mm_sha256rnds2_epu32(STATE1, STATE0, MSG);
    MSG    = _mm_shuffle_epi32(MSG, 0x0E);
    STATE0 = _mm_sha256rnds2_epu32(STATE0, STATE1, MSG);
    MSG1   = _mm_sha256msg1_epu32(MSG1, MSG2);

    /* Rounds 12-15 */
    MSG3   = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(block + 48)), SHUF_MASK);
    MSG    = _mm_add_epi32(MSG3, _mm_set_epi32((int)0xc19bf174U, (int)0x9bdc06a7U, (int)0x80deb1feU, 0x72be5d74));
    STATE1 = _mm_sha256rnds2_epu32(STATE1, STATE0, MSG);
    TMP    = _mm_alignr_epi8(MSG3, MSG2, 4);
    MSG0   = _mm_add_epi32(MSG0, TMP);
    MSG0   = _mm_sha256msg2_epu32(MSG0, MSG3);
    MSG    = _mm_shuffle_epi32(MSG, 0x0E);
    STATE0 = _mm_sha256rnds2_epu32(STATE0, STATE1, MSG);
    MSG2   = _mm_sha256msg1_epu32(MSG2, MSG3);

    /* Rounds 16-19 */
    MSG    = _mm_add_epi32(MSG0, _mm_set_epi32(0x240ca1cc, 0x0fc19dc6, (int)0xefbe4786U, (int)0xe49b69c1U));
    STATE1 = _mm_sha256rnds2_epu32(STATE1, STATE0, MSG);
    TMP    = _mm_alignr_epi8(MSG0, MSG3, 4);
    MSG1   = _mm_add_epi32(MSG1, TMP);
    MSG1   = _mm_sha256msg2_epu32(MSG1, MSG0);
    MSG    = _mm_shuffle_epi32(MSG, 0x0E);
    STATE0 = _mm_sha256rnds2_epu32(STATE0, STATE1, MSG);
    MSG3   = _mm_sha256msg1_epu32(MSG3, MSG0);

    /* Rounds 20-23 */
    MSG    = _mm_add_epi32(MSG1, _mm_set_epi32(0x76f988da, 0x5cb0a9dc, 0x4a7484aa, 0x2de92c6f));
    STATE1 = _mm_sha256rnds2_epu32(STATE1, STATE0, MSG);
    TMP    = _mm_alignr_epi8(MSG1, MSG0, 4);
    MSG2   = _mm_add_epi32(MSG2, TMP);
    MSG2   = _mm_sha256msg2_epu32(MSG2, MSG1);
    MSG    = _mm_shuffle_epi32(MSG, 0x0E);
    STATE0 = _mm_sha256rnds2_epu32(STATE0, STATE1, MSG);
    MSG0   = _mm_sha256msg1_epu32(MSG0, MSG1);

    /* Rounds 24-27 */
    MSG    = _mm_add_epi32(MSG2, _mm_set_epi32((int)0xbf597fc7U, (int)0xb00327c8U, (int)0xa831c66dU, (int)0x983e5152U));
    STATE1 = _mm_sha256rnds2_epu32(STATE1, STATE0, MSG);
    TMP    = _mm_alignr_epi8(MSG2, MSG1, 4);
    MSG3   = _mm_add_epi32(MSG3, TMP);
    MSG3   = _mm_sha256msg2_epu32(MSG3, MSG2);
    MSG    = _mm_shuffle_epi32(MSG, 0x0E);
    STATE0 = _mm_sha256rnds2_epu32(STATE0, STATE1, MSG);
    MSG1   = _mm_sha256msg1_epu32(MSG1, MSG2);

    /* Rounds 28-31 */
    MSG    = _mm_add_epi32(MSG3, _mm_set_epi32(0x14292967, 0x06ca6351, (int)0xd5a79147U, (int)0xc6e00bf3U));
    STATE1 = _mm_sha256rnds2_epu32(STATE1, STATE0, MSG);
    TMP    = _mm_alignr_epi8(MSG3, MSG2, 4);
    MSG0   = _mm_add_epi32(MSG0, TMP);
    MSG0   = _mm_sha256msg2_epu32(MSG0, MSG3);
    MSG    = _mm_shuffle_epi32(MSG, 0x0E);
    STATE0 = _mm_sha256rnds2_epu32(STATE0, STATE1, MSG);
    MSG2   = _mm_sha256msg1_epu32(MSG2, MSG3);

    /* Rounds 32-35 */
    MSG    = _mm_add_epi32(MSG0, _mm_set_epi32(0x53380d13, 0x4d2c6dfc, 0x2e1b2138, 0x27b70a85));
    STATE1 = _mm_sha256rnds2_epu32(STATE1, STATE0, MSG);
    TMP    = _mm_alignr_epi8(MSG0, MSG3, 4);
    MSG1   = _mm_add_epi32(MSG1, TMP);
    MSG1   = _mm_sha256msg2_epu32(MSG1, MSG0);
    MSG    = _mm_shuffle_epi32(MSG, 0x0E);
    STATE0 = _mm_sha256rnds2_epu32(STATE0, STATE1, MSG);
    MSG3   = _mm_sha256msg1_epu32(MSG3, MSG0);

    /* Rounds 36-39 */
    MSG    = _mm_add_epi32(MSG1, _mm_set_epi32((int)0x92722c85U, (int)0x81c2c92eU, 0x766a0abb, 0x650a7354));
    STATE1 = _mm_sha256rnds2_epu32(STATE1, STATE0, MSG);
    TMP    = _mm_alignr_epi8(MSG1, MSG0, 4);
    MSG2   = _mm_add_epi32(MSG2, TMP);
    MSG2   = _mm_sha256msg2_epu32(MSG2, MSG1);
    MSG    = _mm_shuffle_epi32(MSG, 0x0E);
    STATE0 = _mm_sha256rnds2_epu32(STATE0, STATE1, MSG);
    MSG0   = _mm_sha256msg1_epu32(MSG0, MSG1);

    /* Rounds 40-43 */
    MSG    = _mm_add_epi32(MSG2, _mm_set_epi32((int)0xc76c51a3U, (int)0xc24b8b70U, (int)0xa81a664bU, (int)0xa2bfe8a1U));
    STATE1 = _mm_sha256rnds2_epu32(STATE1, STATE0, MSG);
    TMP    = _mm_alignr_epi8(MSG2, MSG1, 4);
    MSG3   = _mm_add_epi32(MSG3, TMP);
    MSG3   = _mm_sha256msg2_epu32(MSG3, MSG2);
    MSG    = _mm_shuffle_epi32(MSG, 0x0E);
    STATE0 = _mm_sha256rnds2_epu32(STATE0, STATE1, MSG);
    MSG1   = _mm_sha256msg1_epu32(MSG1, MSG2);

    /* Rounds 44-47 */
    MSG    = _mm_add_epi32(MSG3, _mm_set_epi32(0x106aa070, (int)0xf40e3585U, (int)0xd6990624U, (int)0xd192e819U));
    STATE1 = _mm_sha256rnds2_epu32(STATE1, STATE0, MSG);
    TMP    = _mm_alignr_epi8(MSG3, MSG2, 4);
    MSG0   = _mm_add_epi32(MSG0, TMP);
    MSG0   = _mm_sha256msg2_epu32(MSG0, MSG3);
    MSG    = _mm_shuffle_epi32(MSG, 0x0E);
    STATE0 = _mm_sha256rnds2_epu32(STATE0, STATE1, MSG);
    MSG2   = _mm_sha256msg1_epu32(MSG2, MSG3);

    /* Rounds 48-51 */
    MSG    = _mm_add_epi32(MSG0, _mm_set_epi32(0x34b0bcb5, 0x2748774c, 0x1e376c08, 0x19a4c116));
    STATE1 = _mm_sha256rnds2_epu32(STATE1, STATE0, MSG);
    TMP    = _mm_alignr_epi8(MSG0, MSG3, 4);
    MSG1   = _mm_add_epi32(MSG1, TMP);
    MSG1   = _mm_sha256msg2_epu32(MSG1, MSG0);
    MSG    = _mm_shuffle_epi32(MSG, 0x0E);
    STATE0 = _mm_sha256rnds2_epu32(STATE0, STATE1, MSG);
    MSG3   = _mm_sha256msg1_epu32(MSG3, MSG0);

    /* Rounds 52-55 */
    MSG    = _mm_add_epi32(MSG1, _mm_set_epi32(0x682e6ff3, 0x5b9cca4f, 0x4ed8aa4a, 0x391c0cb3));
    STATE1 = _mm_sha256rnds2_epu32(STATE1, STATE0, MSG);
    TMP    = _mm_alignr_epi8(MSG1, MSG0, 4);
    MSG2   = _mm_add_epi32(MSG2, TMP);
    MSG2   = _mm_sha256msg2_epu32(MSG2, MSG1);
    MSG    = _mm_shuffle_epi32(MSG, 0x0E);
    STATE0 = _mm_sha256rnds2_epu32(STATE0, STATE1, MSG);

    /* Rounds 56-59 */
    MSG    = _mm_add_epi32(MSG2, _mm_set_epi32((int)0x8cc70208U, (int)0x84c87814U, 0x78a5636f, 0x748f82ee));
    STATE1 = _mm_sha256rnds2_epu32(STATE1, STATE0, MSG);
    TMP    = _mm_alignr_epi8(MSG2, MSG1, 4);
    MSG3   = _mm_add_epi32(MSG3, TMP);
    MSG3   = _mm_sha256msg2_epu32(MSG3, MSG2);
    MSG    = _mm_shuffle_epi32(MSG, 0x0E);
    STATE0 = _mm_sha256rnds2_epu32(STATE0, STATE1, MSG);

    /* Rounds 60-63 */
    MSG    = _mm_add_epi32(MSG3, _mm_set_epi32((int)0xc67178f2U, (int)0xbef9a3f7U, (int)0xa4506cebU, (int)0x90befffaU));
    STATE1 = _mm_sha256rnds2_epu32(STATE1, STATE0, MSG);
    MSG    = _mm_shuffle_epi32(MSG, 0x0E);
    STATE0 = _mm_sha256rnds2_epu32(STATE0, STATE1, MSG);

    STATE0 = _mm_add_epi32(STATE0, ABEF_SAVE);
    STATE1 = _mm_add_epi32(STATE1, CDGH_SAVE);

    _mm_storeu_si128((__m128i *)(state + 0), _mm_shuffle_epi32(_mm_unpackhi_epi64(STATE1, STATE0), 0x1B));
    _mm_storeu_si128((__m128i *)(state + 4), _mm_shuffle_epi32(_mm_unpacklo_epi64(STATE1, STATE0), 0x1B));
}

#elif (defined(__aarch64__) || defined(_M_ARM64)) && (defined(__ARM_FEATURE_CRYPTO) || defined(__ARM_FEATURE_SHA2) || defined(_M_ARM64))

#if defined(_M_ARM64)
#include <arm64_neon.h>
#include <windows.h>
static int detect_arm_sha2(void)
{
    return IsProcessorFeaturePresent(PF_ARM_V8_CRYPTO_INSTRUCTIONS_AVAILABLE) != 0;
}
#elif defined(__APPLE__)
#include <arm_neon.h>
#include <sys/sysctl.h>
static int detect_arm_sha2(void)
{
    int val = 0;
    size_t len = sizeof(val);
    if (sysctlbyname("hw.optional.arm.FEAT_SHA2", &val, &len, NULL, 0) == 0 && val) {
        return 1;
    }
    val = 0; len = sizeof(val);
    if (sysctlbyname("hw.optional.armv8_2_sha256", &val, &len, NULL, 0) == 0 && val) {
        return 1;
    }
    return 1; /* All Apple Silicon ARM64 CPUs support ARMv8 SHA2 */
}
#elif defined(__linux__)
#include <arm_neon.h>
#include <sys/auxv.h>
#ifndef HWCAP_SHA2
#define HWCAP_SHA2 (1UL << 6)
#endif
static int detect_arm_sha2(void)
{
    return (getauxval(AT_HWCAP) & HWCAP_SHA2) != 0;
}
#elif defined(__FreeBSD__)
#include <arm_neon.h>
#include <sys/auxv.h>
#ifndef HWCAP_SHA2
#define HWCAP_SHA2 (1UL << 6)
#endif
static int detect_arm_sha2(void)
{
    unsigned long hwcap = 0;
    elf_aux_info(AT_HWCAP, &hwcap, sizeof(hwcap));
    return (hwcap & HWCAP_SHA2) != 0;
}
#else
#include <arm_neon.h>
static int detect_arm_sha2(void)
{
    return 0;
}
#endif

static const uint32_t SHA256_K_ARM[64] = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U,
    0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
    0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
    0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
    0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU,
    0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
    0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
    0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
    0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
    0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U,
    0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U,
    0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
    0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U
};

int xmrig_sha256_hw_available(void)
{
    static int cached = -1;
    if (cached < 0) {
        cached = detect_arm_sha2();
    }
    return cached;
}

#define ARM_SHA256_4ROUNDS(m, k_off) do { \
    uint32x4_t _t = vaddq_u32((m), vld1q_u32(SHA256_K_ARM + (k_off))); \
    uint32x4_t _prev = abcd; \
    abcd = vsha256hq_u32(abcd, efgh, _t); \
    efgh = vsha256h2q_u32(efgh, _prev, _t); \
} while (0)

void xmrig_sha256_transform_hw(uint32_t state[8], const uint8_t block[64])
{
    uint32x4_t abcd = vld1q_u32(state + 0);
    uint32x4_t efgh = vld1q_u32(state + 4);
    const uint32x4_t abcd_save = abcd;
    const uint32x4_t efgh_save = efgh;

    uint32x4_t m0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block +  0)));
    uint32x4_t m1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block + 16)));
    uint32x4_t m2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block + 32)));
    uint32x4_t m3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block + 48)));

    ARM_SHA256_4ROUNDS(m0,  0); m0 = vsha256su1q_u32(vsha256su0q_u32(m0, m1), m2, m3);
    ARM_SHA256_4ROUNDS(m1,  4); m1 = vsha256su1q_u32(vsha256su0q_u32(m1, m2), m3, m0);
    ARM_SHA256_4ROUNDS(m2,  8); m2 = vsha256su1q_u32(vsha256su0q_u32(m2, m3), m0, m1);
    ARM_SHA256_4ROUNDS(m3, 12); m3 = vsha256su1q_u32(vsha256su0q_u32(m3, m0), m1, m2);

    ARM_SHA256_4ROUNDS(m0, 16); m0 = vsha256su1q_u32(vsha256su0q_u32(m0, m1), m2, m3);
    ARM_SHA256_4ROUNDS(m1, 20); m1 = vsha256su1q_u32(vsha256su0q_u32(m1, m2), m3, m0);
    ARM_SHA256_4ROUNDS(m2, 24); m2 = vsha256su1q_u32(vsha256su0q_u32(m2, m3), m0, m1);
    ARM_SHA256_4ROUNDS(m3, 28); m3 = vsha256su1q_u32(vsha256su0q_u32(m3, m0), m1, m2);

    ARM_SHA256_4ROUNDS(m0, 32); m0 = vsha256su1q_u32(vsha256su0q_u32(m0, m1), m2, m3);
    ARM_SHA256_4ROUNDS(m1, 36); m1 = vsha256su1q_u32(vsha256su0q_u32(m1, m2), m3, m0);
    ARM_SHA256_4ROUNDS(m2, 40); m2 = vsha256su1q_u32(vsha256su0q_u32(m2, m3), m0, m1);
    ARM_SHA256_4ROUNDS(m3, 44); m3 = vsha256su1q_u32(vsha256su0q_u32(m3, m0), m1, m2);

    ARM_SHA256_4ROUNDS(m0, 48);
    ARM_SHA256_4ROUNDS(m1, 52);
    ARM_SHA256_4ROUNDS(m2, 56);
    ARM_SHA256_4ROUNDS(m3, 60);

    vst1q_u32(state + 0, vaddq_u32(abcd, abcd_save));
    vst1q_u32(state + 4, vaddq_u32(efgh, efgh_save));
}

#undef ARM_SHA256_4ROUNDS

#else

int xmrig_sha256_hw_available(void)
{
    return 0;
}

void xmrig_sha256_transform_hw(uint32_t state[8], const uint8_t block[64])
{
    (void)state;
    (void)block;
}

#endif
