#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "backend/cpu/Cpu.h"
#include "base/crypto/Algorithm.h"
#include "base/crypto/keccak_arm_sha3.h"
#include "crypto/cn/CnCtx.h"
#include "crypto/cn/CnHash.h"
#include "crypto/cn/CryptoNight_test.h"
#include "crypto/cn/cn_final_simd.h"
#include "crypto/common/Assembly.h"
#include "crypto/common/VirtualMemory.h"
#include "crypto/flex/flex.h"
#include "crypto/flex/flex_keccak.h"
#include "crypto/ghostrider/ghostrider.h"
#include "crypto/ghostrider/sph_blake.h"
#include "crypto/ghostrider/sph_bmw.h"
#include "crypto/ghostrider/sph_cubehash.h"
#include "crypto/ghostrider/sph_echo.h"
#include "crypto/ghostrider/sph_fugue.h"
#include "crypto/ghostrider/sph_groestl.h"
#include "crypto/ghostrider/sph_hamsi.h"
#include "crypto/ghostrider/sph_jh.h"
#include "crypto/ghostrider/sph_luffa.h"
#include "crypto/ghostrider/sph_shabal.h"
#include "crypto/ghostrider/sph_shavite.h"
#include "crypto/ghostrider/sph_simd.h"
#include "crypto/ghostrider/sph_skein.h"
#include "crypto/ghostrider/sph_simd_x86.h"
#include "crypto/ghostrider/sph_simd_avx2.h"
#include "crypto/ghostrider/sph_simd_vaes.h"
#include "crypto/ghostrider/sph_simd_avx512.h"
#include "crypto/ghostrider/sph_simd_arm.h"
#include "crypto/randomx/blake2/blake2.h"
#include "crypto/randomx/panthera/sha256_simd.h"
#include "crypto/randomx/intrin_portable.h"
#include "crypto/randomx/randomx.h"
#include "crypto/rx/RxAlgo.h"

extern "C" {
#include "crypto/cn/c_groestl.h"
#include "crypto/cn/c_jh.h"
void sph_keccak512_init(void *cc);
void sph_keccak512(void *cc, const void *data, size_t len);
void sph_keccak512_close(void *cc, void *dst);
}


namespace {


using namespace xmrig;


using Hash = std::array<uint8_t, 32>;


static std::string hex(const uint8_t *data, size_t size);


class AlignedBuffer
{
public:
    explicit AlignedBuffer(size_t size, size_t align = 64) :
        m_data(static_cast<uint8_t *>(rx_aligned_alloc(size, align)))
    {
        if (m_data == nullptr) {
            throw std::runtime_error("aligned allocation failed");
        }
    }

    ~AlignedBuffer()
    {
        rx_aligned_free(m_data);
    }

    uint8_t *data()
    {
        return m_data;
    }

private:
    AlignedBuffer(const AlignedBuffer &);
    AlignedBuffer &operator=(const AlignedBuffer &);

    uint8_t *m_data;
};


struct TestState
{
    int failed = 0;
    bool verbose = false;

    void expect(const char *name, const uint8_t *actual, const uint8_t *expected, size_t size)
    {
        if (std::memcmp(actual, expected, size) == 0) {
            if (verbose) {
                std::cout << "ok " << name << "\n";
            }
            return;
        }

        ++failed;
        std::cerr << "FAIL " << name << "\n";
        std::cerr << "  actual   " << hex(actual, size) << "\n";
        std::cerr << "  expected " << hex(expected, size) << "\n";
    }
};


static uint8_t *align64(std::vector<uint8_t> &bytes)
{
    const auto p = reinterpret_cast<uintptr_t>(bytes.data());
    return reinterpret_cast<uint8_t *>((p + 63U) & ~uintptr_t(63U));
}


static std::string hex(const uint8_t *data, size_t size)
{
    std::ostringstream out;
    out << std::hex << std::setfill('0');

    for (size_t i = 0; i < size; ++i) {
        out << std::setw(2) << static_cast<unsigned>(data[i]);
    }

    return out.str();
}


class CnContext
{
public:
    CnContext(size_t scratchpadSize, size_t count) :
        memory(scratchpadSize * count, false, false, false, 0, VirtualMemory::kDefaultHugePageSize),
        ctx(count, nullptr)
    {
        CnCtx::create(ctx.data(), memory.scratchpad(), scratchpadSize, count);
    }

    ~CnContext()
    {
        CnCtx::release(ctx.data(), ctx.size());
    }

    cryptonight_ctx **data()
    {
        return ctx.data();
    }

private:
    VirtualMemory memory;
    std::vector<cryptonight_ctx *> ctx;
};


static void verifyCn(TestState &state, Algorithm::Id id, const char *name, const uint8_t *expected)
{
    const Algorithm algorithm(id);
    CnContext ctx(algorithm.l3(), 1);
    Hash out{};
    const auto av = Cpu::info()->hasAES() ? CnHash::AV_SINGLE : CnHash::AV_SINGLE_SOFT;
    auto fn = CnHash::fn(algorithm, av, Assembly::NONE);

    if (!fn) {
        ++state.failed;
        std::cerr << "FAIL " << name << " missing hash function\n";
        return;
    }

    fn(test_input, 76, out.data(), ctx.data(), 0);
    state.expect(name, out.data(), expected, out.size());

    auto fnAsm = CnHash::fn(algorithm, av, Assembly::AUTO);
    if (fnAsm && fnAsm != fn) {
        out.fill(0);
        fnAsm(test_input, 76, out.data(), ctx.data(), 0);
        state.expect(name, out.data(), expected, out.size());
    }
}


static void verifyCnR(TestState &state)
{
    const Algorithm algorithm(Algorithm::CN_R);
    CnContext ctx(algorithm.l3(), 1);
    Hash out{};
    const auto av = Cpu::info()->hasAES() ? CnHash::AV_SINGLE : CnHash::AV_SINGLE_SOFT;
    auto fn = CnHash::fn(algorithm, av, Assembly::NONE);

    for (size_t i = 0; i < sizeof(cn_r_test_input) / sizeof(cn_r_test_input[0]); ++i) {
        fn(cn_r_test_input[i].data, cn_r_test_input[i].size, out.data(), ctx.data(), cn_r_test_input[i].height);
        state.expect("cn/r", out.data(), test_output_r + i * out.size(), out.size());
    }

    auto fnAsm = CnHash::fn(algorithm, av, Assembly::AUTO);
    if (fnAsm && fnAsm != fn) {
        for (size_t i = 0; i < sizeof(cn_r_test_input) / sizeof(cn_r_test_input[0]); ++i) {
            out.fill(0);
            fnAsm(cn_r_test_input[i].data, cn_r_test_input[i].size, out.data(), ctx.data(), cn_r_test_input[i].height);
            state.expect("cn/r (asm)", out.data(), test_output_r + i * out.size(), out.size());
        }
    }
}


static void verifyGhostRider(TestState &state)
{
    const Algorithm algorithm(Algorithm::GHOSTRIDER_RTM);
    CnContext ctx(algorithm.l3(), 8);
    uint8_t blob[8 * 80] = {};

    for (size_t i = 0; i < 8; ++i) {
        blob[i * 80 + 0] = static_cast<uint8_t>(i);
        blob[i * 80 + 4] = 0x10;
        blob[i * 80 + 5] = 0x02;
    }

    uint8_t hash1[8 * 32] = {};
    xmrig::ghostrider::hash_octa(blob, 80, hash1, ctx.data(), nullptr, false);

    for (size_t i = 0; i < 8; ++i) {
        blob[i * 80 + 0] = static_cast<uint8_t>(i);
        blob[i * 80 + 4] = 0x43;
        blob[i * 80 + 5] = 0x05;
    }

    uint8_t hash2[8 * 32] = {};
    xmrig::ghostrider::hash_octa(blob, 80, hash2, ctx.data(), nullptr, false);

    for (size_t i = 0; i < sizeof(hash1); ++i) {
        hash1[i] ^= hash2[i];
    }

    state.expect("ghostrider", hash1, test_output_gr, sizeof(hash1));

#ifdef XMRIG_GHOSTRIDER_SIMD_X86
    if (Cpu::info()->hasAES() && Cpu::info()->has(ICpuInfo::FLAG_SSE41)) {
        static const size_t lengths[] = { 0, 1, 31, 32, 64, 80, 109, 110, 119, 120, 127, 128, 129, 256 };
        uint8_t input[256];
        for (size_t i = 0; i < sizeof(input); ++i) {
            input[i] = static_cast<uint8_t>(i * 37 + 13);
        }

        uint8_t ref[64], opt[64];
        for (size_t len : lengths) {
            sph_echo512_context echoCtx;
            sph_echo512_init(&echoCtx);
            sph_echo512(&echoCtx, input, len);
            sph_echo512_close(&echoCtx, ref);
            xmrig_echo512_aesni(input, len, opt);
            state.expect("sph/echo512-aesni", opt, ref, sizeof(ref));

            sph_shavite512_context shaviteCtx;
            sph_shavite512_init(&shaviteCtx);
            sph_shavite512(&shaviteCtx, input, len);
            sph_shavite512_close(&shaviteCtx, ref);
            xmrig_shavite512_aesni(input, len, opt);
            state.expect("sph/shavite512-aesni", opt, ref, sizeof(ref));

            sph_cubehash512_context cubeCtx;
            sph_cubehash512_init(&cubeCtx);
            sph_cubehash512(&cubeCtx, input, len);
            sph_cubehash512_close(&cubeCtx, ref);
            xmrig_cubehash512_sse2(input, len, opt);
            state.expect("sph/cubehash512-sse2", opt, ref, sizeof(ref));

            sph_luffa512_context luffaCtx;
            sph_luffa512_init(&luffaCtx);
            sph_luffa512(&luffaCtx, input, len);
            sph_luffa512_close(&luffaCtx, ref);
            xmrig_luffa512_sse2(input, len, opt);
            state.expect("sph/luffa512-sse2", opt, ref, sizeof(ref));

            sph_groestl512_context groestlCtx;
            sph_groestl512_init(&groestlCtx);
            sph_groestl512(&groestlCtx, input, len);
            sph_groestl512_close(&groestlCtx, ref);
            xmrig_groestl512_aesni(input, len, opt);
            state.expect("sph/groestl512-aesni", opt, ref, sizeof(ref));

            sph_simd512_context simdCtx;
            sph_simd512_init(&simdCtx);
            sph_simd512(&simdCtx, input, len);
            sph_simd512_close(&simdCtx, ref);
            xmrig_simd512_sse2(input, len, opt);
            state.expect("sph/simd512-sse2", opt, ref, sizeof(ref));

            sph_hamsi512_context hamsiCtx;
            sph_hamsi512_init(&hamsiCtx);
            sph_hamsi512(&hamsiCtx, input, len);
            sph_hamsi512_close(&hamsiCtx, ref);
            xmrig_hamsi512_sse2(input, len, opt);
            state.expect("sph/hamsi512-sse2", opt, ref, sizeof(ref));

            sph_fugue512_context fugueCtx;
            sph_fugue512_init(&fugueCtx);
            sph_fugue512(&fugueCtx, input, len);
            sph_fugue512_close(&fugueCtx, ref);
            xmrig_fugue512_aesni(input, len, opt);
            state.expect("sph/fugue512-aesni", opt, ref, sizeof(ref));

            sph_jh512_context jhCtx;
            sph_jh512_init(&jhCtx);
            sph_jh512(&jhCtx, input, len);
            sph_jh512_close(&jhCtx, ref);
            xmrig_jh512_sse2(input, len, opt);
            state.expect("sph/jh512-sse2", opt, ref, sizeof(ref));

#ifdef XMRIG_CN_FINAL_SIMD_X86
            uint8_t cnRef[32], cnOpt[32];
            groestl(input, len * 8, cnRef);
            xmrig_groestl256_aesni(input, len, cnOpt);
            state.expect("cn/groestl256-aesni", cnOpt, cnRef, sizeof(cnRef));

            jh_hash(256, input, len * 8, cnRef);
            xmrig_jh256_sse2(input, len, cnOpt);
            state.expect("cn/jh256-sse2", cnOpt, cnRef, sizeof(cnRef));
#endif
        }
    }
#ifdef XMRIG_GHOSTRIDER_AVX2
    if (Cpu::info()->hasAVX2()) {
        static const size_t klengths[] = { 0, 1, 31, 32, 64, 71, 72, 80, 111, 112, 120, 128, 135, 136, 256 };
        uint8_t in[8][256];
        for (int lane = 0; lane < 8; ++lane) {
            for (size_t i = 0; i < 256; ++i) {
                in[lane][i] = static_cast<uint8_t>(i * 37 + lane * 53 + 13);
            }
        }
        uint8_t ref512[8][64], opt512[8][64];
        uint8_t ref256[4][32], opt256[4][32];
        const uint8_t *in8[8] = { in[0], in[1], in[2], in[3], in[4], in[5], in[6], in[7] };
        uint8_t *opt8[8] = { opt512[0], opt512[1], opt512[2], opt512[3], opt512[4], opt512[5], opt512[6], opt512[7] };
        for (size_t len : klengths) {
            for (int lane = 0; lane < 4; ++lane) {
                sph_keccak_context kc;
                flex_keccak512_init(&kc);
                flex_keccak512(&kc, in[lane], len);
                flex_keccak512_close(&kc, ref512[lane]);
                flex_keccak256_init(&kc);
                flex_keccak256(&kc, in[lane], len);
                flex_keccak256_close(&kc, ref256[lane]);
            }
            xmrig_flex_keccak512_x4_avx2(in[0], in[1], in[2], in[3], len, opt512[0], opt512[1], opt512[2], opt512[3]);
            xmrig_flex_keccak256_x4_avx2(in[0], in[1], in[2], in[3], len, opt256[0], opt256[1], opt256[2], opt256[3]);
            for (int lane = 0; lane < 4; ++lane) {
                state.expect("flex/keccak512-x4-avx2", opt512[lane], ref512[lane], 64);
                state.expect("flex/keccak256-x4-avx2", opt256[lane], ref256[lane], 32);
            }

            xmrig_keccak512_x4_avx2(in[0], in[1], in[2], in[3], len, opt512[0], opt512[1], opt512[2], opt512[3]);
            for (int lane = 0; lane < 4; ++lane) {
                sph_keccak_context kc;
                sph_keccak512_init(&kc);
                sph_keccak512(&kc, in[lane], len);
                sph_keccak512_close(&kc, ref512[lane]);
                state.expect("sph/keccak512-x4-avx2", opt512[lane], ref512[lane], 64);
            }

            xmrig_blake512_x4_avx2(in[0], in[1], in[2], in[3], len, opt512[0], opt512[1], opt512[2], opt512[3]);
            for (int lane = 0; lane < 4; ++lane) {
                sph_blake512_context bc;
                sph_blake512_init(&bc);
                sph_blake512(&bc, in[lane], len);
                sph_blake512_close(&bc, ref512[lane]);
                state.expect("sph/blake512-x4-avx2", opt512[lane], ref512[lane], 64);
            }

            xmrig_bmw512_x4_avx2(in[0], in[1], in[2], in[3], len, opt512[0], opt512[1], opt512[2], opt512[3]);
            for (int lane = 0; lane < 4; ++lane) {
                sph_bmw512_context wc;
                sph_bmw512_init(&wc);
                sph_bmw512(&wc, in[lane], len);
                sph_bmw512_close(&wc, ref512[lane]);
                state.expect("sph/bmw512-x4-avx2", opt512[lane], ref512[lane], 64);
            }

            xmrig_skein512_x4_avx2(in[0], in[1], in[2], in[3], len, opt512[0], opt512[1], opt512[2], opt512[3]);
            for (int lane = 0; lane < 4; ++lane) {
                sph_skein512_context sc;
                sph_skein512_init(&sc);
                sph_skein512(&sc, in[lane], len);
                sph_skein512_close(&sc, ref512[lane]);
                state.expect("sph/skein512-x4-avx2", opt512[lane], ref512[lane], 64);
            }

            xmrig_shabal512_x8_avx2(in8, len, opt8);
            for (int lane = 0; lane < 8; ++lane) {
                sph_shabal512_context shc;
                sph_shabal512_init(&shc);
                sph_shabal512(&shc, in[lane], len);
                sph_shabal512_close(&shc, ref512[lane]);
                state.expect("sph/shabal512-x8-avx2", opt512[lane], ref512[lane], 64);
            }
            xmrig_shabal512_x4_avx2(in[0], in[1], in[2], in[3], len, opt512[0], opt512[1], opt512[2], opt512[3]);
            for (int lane = 0; lane < 4; ++lane) {
                state.expect("sph/shabal512-x4-avx2", opt512[lane], ref512[lane], 64);
            }

            xmrig_jh512_x2_avx2(in[0], in[1], len, opt512[0], opt512[1]);
            for (int lane = 0; lane < 2; ++lane) {
                sph_jh512_context jc;
                sph_jh512_init(&jc);
                sph_jh512(&jc, in[lane], len);
                sph_jh512_close(&jc, ref512[lane]);
                state.expect("sph/jh512-x2-avx2", opt512[lane], ref512[lane], 64);
            }

            xmrig_cubehash512_x2_avx2(in[0], in[1], len, opt512[0], opt512[1]);
            for (int lane = 0; lane < 2; ++lane) {
                sph_cubehash512_context cc;
                sph_cubehash512_init(&cc);
                sph_cubehash512(&cc, in[lane], len);
                sph_cubehash512_close(&cc, ref512[lane]);
                state.expect("sph/cubehash512-x2-avx2", opt512[lane], ref512[lane], 64);
            }

            xmrig_luffa512_x2_avx2(in[0], in[1], len, opt512[0], opt512[1]);
            for (int lane = 0; lane < 2; ++lane) {
                sph_luffa512_context lc;
                sph_luffa512_init(&lc);
                sph_luffa512(&lc, in[lane], len);
                sph_luffa512_close(&lc, ref512[lane]);
                state.expect("sph/luffa512-x2-avx2", opt512[lane], ref512[lane], 64);
            }

            xmrig_hamsi512_x2_avx2(in[0], in[1], len, opt512[0], opt512[1]);
            for (int lane = 0; lane < 2; ++lane) {
                sph_hamsi512_context hc;
                sph_hamsi512_init(&hc);
                sph_hamsi512(&hc, in[lane], len);
                sph_hamsi512_close(&hc, ref512[lane]);
                state.expect("sph/hamsi512-x2-avx2", opt512[lane], ref512[lane], 64);
            }

            xmrig_simd512_x2_avx2(in[0], in[1], len, opt512[0], opt512[1]);
            for (int lane = 0; lane < 2; ++lane) {
                sph_simd512_context sc;
                sph_simd512_init(&sc);
                sph_simd512(&sc, in[lane], len);
                sph_simd512_close(&sc, ref512[lane]);
                state.expect("sph/simd512-x2-avx2", opt512[lane], ref512[lane], 64);
            }
        }
    }
#endif
#ifdef XMRIG_GHOSTRIDER_VAES
    if (Cpu::info()->hasVAES()) {
        static const size_t lengths[] = { 0, 1, 31, 32, 64, 80, 109, 110, 119, 120, 127, 128, 129, 256 };
        uint8_t in[2][256];
        for (int lane = 0; lane < 2; ++lane) {
            for (size_t i = 0; i < sizeof(in[lane]); ++i) {
                in[lane][i] = static_cast<uint8_t>(i * 41 + lane * 97 + 19);
            }
        }
        uint8_t opt512[2][64], ref512[2][64];
        for (size_t len : lengths) {
            xmrig_echo512_x2_vaes(in[0], in[1], len, opt512[0], opt512[1]);
            for (int lane = 0; lane < 2; ++lane) {
                sph_echo512_context ec;
                sph_echo512_init(&ec);
                sph_echo512(&ec, in[lane], len);
                sph_echo512_close(&ec, ref512[lane]);
                state.expect("sph/echo512-x2-vaes", opt512[lane], ref512[lane], 64);
            }

            xmrig_shavite512_x2_vaes(in[0], in[1], len, opt512[0], opt512[1]);
            for (int lane = 0; lane < 2; ++lane) {
                sph_shavite512_context sc;
                sph_shavite512_init(&sc);
                sph_shavite512(&sc, in[lane], len);
                sph_shavite512_close(&sc, ref512[lane]);
                state.expect("sph/shavite512-x2-vaes", opt512[lane], ref512[lane], 64);
            }

            xmrig_groestl512_x2_vaes(in[0], in[1], len, opt512[0], opt512[1]);
            for (int lane = 0; lane < 2; ++lane) {
                sph_groestl512_context gc;
                sph_groestl512_init(&gc);
                sph_groestl512(&gc, in[lane], len);
                sph_groestl512_close(&gc, ref512[lane]);
                state.expect("sph/groestl512-x2-vaes", opt512[lane], ref512[lane], 64);
            }

            xmrig_fugue512_x2_vaes(in[0], in[1], len, opt512[0], opt512[1]);
            for (int lane = 0; lane < 2; ++lane) {
                sph_fugue512_context fc;
                sph_fugue512_init(&fc);
                sph_fugue512(&fc, in[lane], len);
                sph_fugue512_close(&fc, ref512[lane]);
                state.expect("sph/fugue512-x2-vaes", opt512[lane], ref512[lane], 64);
            }
        }
    }
#endif
#ifdef XMRIG_GHOSTRIDER_AVX512
    if (Cpu::info()->has(ICpuInfo::FLAG_AVX512F) && Cpu::info()->hasVAES()) {
        static const size_t lengths[] = { 0, 1, 31, 32, 64, 80, 109, 110, 119, 120, 127, 128, 129, 256 };
        uint8_t in[8][256];
        const uint8_t *inPtrs[8];
        uint8_t opt512[8][64], ref512[8][64], opt256[8][32], ref256[8][32];
        uint8_t *outPtrs512[8], *outPtrs256[8];
        for (int lane = 0; lane < 8; ++lane) {
            for (size_t i = 0; i < sizeof(in[lane]); ++i) {
                in[lane][i] = static_cast<uint8_t>(i * 43 + lane * 67 + 23);
            }
            inPtrs[lane] = in[lane];
            outPtrs512[lane] = opt512[lane];
            outPtrs256[lane] = opt256[lane];
        }
        for (size_t len : lengths) {
            xmrig_keccak512_x8_avx512(inPtrs, len, outPtrs512);
            for (int lane = 0; lane < 8; ++lane) {
                sph_keccak_context kc; sph_keccak512_init(&kc); sph_keccak512(&kc, in[lane], len); sph_keccak512_close(&kc, ref512[lane]);
                state.expect("sph/keccak512-x8-avx512", opt512[lane], ref512[lane], 64);
            }
            xmrig_flex_keccak512_x8_avx512(inPtrs, len, outPtrs512);
            for (int lane = 0; lane < 8; ++lane) {
                sph_keccak_context kc; flex_keccak512_init(&kc); flex_keccak512(&kc, in[lane], len); flex_keccak512_close(&kc, ref512[lane]);
                state.expect("flex/keccak512-x8-avx512", opt512[lane], ref512[lane], 64);
            }
            xmrig_flex_keccak256_x8_avx512(inPtrs, len, outPtrs256);
            for (int lane = 0; lane < 8; ++lane) {
                sph_keccak_context kc; flex_keccak256_init(&kc); flex_keccak256(&kc, in[lane], len); flex_keccak256_close(&kc, ref256[lane]);
                state.expect("flex/keccak256-x8-avx512", opt256[lane], ref256[lane], 32);
            }
            xmrig_blake512_x8_avx512(inPtrs, len, outPtrs512);
            for (int lane = 0; lane < 8; ++lane) {
                sph_blake512_context bc; sph_blake512_init(&bc); sph_blake512(&bc, in[lane], len); sph_blake512_close(&bc, ref512[lane]);
                state.expect("sph/blake512-x8-avx512", opt512[lane], ref512[lane], 64);
            }
            xmrig_bmw512_x8_avx512(inPtrs, len, outPtrs512);
            for (int lane = 0; lane < 8; ++lane) {
                sph_bmw512_context bmc; sph_bmw512_init(&bmc); sph_bmw512(&bmc, in[lane], len); sph_bmw512_close(&bmc, ref512[lane]);
                state.expect("sph/bmw512-x8-avx512", opt512[lane], ref512[lane], 64);
            }
            xmrig_skein512_x8_avx512(inPtrs, len, outPtrs512);
            for (int lane = 0; lane < 8; ++lane) {
                sph_skein512_context skc; sph_skein512_init(&skc); sph_skein512(&skc, in[lane], len); sph_skein512_close(&skc, ref512[lane]);
                state.expect("sph/skein512-x8-avx512", opt512[lane], ref512[lane], 64);
            }
            xmrig_shabal512_x8_avx512(inPtrs, len, outPtrs512);
            for (int lane = 0; lane < 8; ++lane) {
                sph_shabal512_context shc; sph_shabal512_init(&shc); sph_shabal512(&shc, in[lane], len); sph_shabal512_close(&shc, ref512[lane]);
                state.expect("sph/shabal512-x8-avx512", opt512[lane], ref512[lane], 64);
            }
            xmrig_echo512_x4_vaes512(in[0], in[1], in[2], in[3], len, opt512[0], opt512[1], opt512[2], opt512[3]);
            for (int lane = 0; lane < 4; ++lane) {
                sph_echo512_context ec; sph_echo512_init(&ec); sph_echo512(&ec, in[lane], len); sph_echo512_close(&ec, ref512[lane]);
                state.expect("sph/echo512-x4-vaes512", opt512[lane], ref512[lane], 64);
            }
            xmrig_shavite512_x4_vaes512(in[0], in[1], in[2], in[3], len, opt512[0], opt512[1], opt512[2], opt512[3]);
            for (int lane = 0; lane < 4; ++lane) {
                sph_shavite512_context sc; sph_shavite512_init(&sc); sph_shavite512(&sc, in[lane], len); sph_shavite512_close(&sc, ref512[lane]);
                state.expect("sph/shavite512-x4-vaes512", opt512[lane], ref512[lane], 64);
            }
            xmrig_groestl512_x4_vaes512(in[0], in[1], in[2], in[3], len, opt512[0], opt512[1], opt512[2], opt512[3]);
            for (int lane = 0; lane < 4; ++lane) {
                sph_groestl512_context gc; sph_groestl512_init(&gc); sph_groestl512(&gc, in[lane], len); sph_groestl512_close(&gc, ref512[lane]);
                state.expect("sph/groestl512-x4-vaes512", opt512[lane], ref512[lane], 64);
            }
            xmrig_fugue512_x4_vaes512(in[0], in[1], in[2], in[3], len, opt512[0], opt512[1], opt512[2], opt512[3]);
            for (int lane = 0; lane < 4; ++lane) {
                sph_fugue512_context fc; sph_fugue512_init(&fc); sph_fugue512(&fc, in[lane], len); sph_fugue512_close(&fc, ref512[lane]);
                state.expect("sph/fugue512-x4-vaes512", opt512[lane], ref512[lane], 64);
            }
            xmrig_jh512_x4_avx512(in[0], in[1], in[2], in[3], len, opt512[0], opt512[1], opt512[2], opt512[3]);
            for (int lane = 0; lane < 4; ++lane) {
                sph_jh512_context jc; sph_jh512_init(&jc); sph_jh512(&jc, in[lane], len); sph_jh512_close(&jc, ref512[lane]);
                state.expect("sph/jh512-x4-avx512", opt512[lane], ref512[lane], 64);
            }
            xmrig_cubehash512_x4_avx512(in[0], in[1], in[2], in[3], len, opt512[0], opt512[1], opt512[2], opt512[3]);
            for (int lane = 0; lane < 4; ++lane) {
                sph_cubehash512_context cc; sph_cubehash512_init(&cc); sph_cubehash512(&cc, in[lane], len); sph_cubehash512_close(&cc, ref512[lane]);
                state.expect("sph/cubehash512-x4-avx512", opt512[lane], ref512[lane], 64);
            }
            xmrig_luffa512_x4_avx512(in[0], in[1], in[2], in[3], len, opt512[0], opt512[1], opt512[2], opt512[3]);
            for (int lane = 0; lane < 4; ++lane) {
                sph_luffa512_context lc; sph_luffa512_init(&lc); sph_luffa512(&lc, in[lane], len); sph_luffa512_close(&lc, ref512[lane]);
                state.expect("sph/luffa512-x4-avx512", opt512[lane], ref512[lane], 64);
            }
            xmrig_hamsi512_x4_avx512(in[0], in[1], in[2], in[3], len, opt512[0], opt512[1], opt512[2], opt512[3]);
            for (int lane = 0; lane < 4; ++lane) {
                sph_hamsi512_context hc; sph_hamsi512_init(&hc); sph_hamsi512(&hc, in[lane], len); sph_hamsi512_close(&hc, ref512[lane]);
                state.expect("sph/hamsi512-x4-avx512", opt512[lane], ref512[lane], 64);
            }
            xmrig_simd512_x4_avx512(in[0], in[1], in[2], in[3], len, opt512[0], opt512[1], opt512[2], opt512[3]);
            for (int lane = 0; lane < 4; ++lane) {
                sph_simd512_context sc; sph_simd512_init(&sc); sph_simd512(&sc, in[lane], len); sph_simd512_close(&sc, ref512[lane]);
                state.expect("sph/simd512-x4-avx512", opt512[lane], ref512[lane], 64);
            }
        }
    }
#endif
#elif defined(XMRIG_GHOSTRIDER_SIMD_ARM64)
    {
        static const size_t lengths[] = { 0, 1, 31, 32, 64, 80, 109, 110, 119, 120, 127, 128, 129, 256 };
        uint8_t input[256];
        for (size_t i = 0; i < sizeof(input); ++i) {
            input[i] = static_cast<uint8_t>(i * 37 + 13);
        }

        uint8_t ref[64], opt[64];
        const bool hwAES = Cpu::info()->hasAES();
        for (size_t len : lengths) {
            sph_cubehash512_context cubeCtx;
            sph_cubehash512_init(&cubeCtx);
            sph_cubehash512(&cubeCtx, input, len);
            sph_cubehash512_close(&cubeCtx, ref);
            xmrig_cubehash512_neon(input, len, opt);
            state.expect("sph/cubehash512-neon", opt, ref, sizeof(ref));

            sph_luffa512_context luffaCtx;
            sph_luffa512_init(&luffaCtx);
            sph_luffa512(&luffaCtx, input, len);
            sph_luffa512_close(&luffaCtx, ref);
            xmrig_luffa512_neon(input, len, opt);
            state.expect("sph/luffa512-neon", opt, ref, sizeof(ref));

            sph_simd512_context simdCtx;
            sph_simd512_init(&simdCtx);
            sph_simd512(&simdCtx, input, len);
            sph_simd512_close(&simdCtx, ref);
            xmrig_simd512_neon(input, len, opt);
            state.expect("sph/simd512-neon", opt, ref, sizeof(ref));

            sph_hamsi512_context hamsiCtx;
            sph_hamsi512_init(&hamsiCtx);
            sph_hamsi512(&hamsiCtx, input, len);
            sph_hamsi512_close(&hamsiCtx, ref);
            xmrig_hamsi512_neon(input, len, opt);
            state.expect("sph/hamsi512-neon", opt, ref, sizeof(ref));

            sph_jh512_context jhCtx;
            sph_jh512_init(&jhCtx);
            sph_jh512(&jhCtx, input, len);
            sph_jh512_close(&jhCtx, ref);
            xmrig_jh512_neon(input, len, opt);
            state.expect("sph/jh512-neon", opt, ref, sizeof(ref));

            {
                uint8_t mIn[4][256];
                for (int lane = 0; lane < 4; ++lane) {
                    for (size_t i = 0; i < sizeof(mIn[lane]); ++i) {
                        mIn[lane][i] = static_cast<uint8_t>(i * 37 + lane * 53 + 13);
                    }
                }
                uint8_t mOpt[4][64], mRef[4][64];

                xmrig_blake512_x2_neon(mIn[0], mIn[1], len, mOpt[0], mOpt[1]);
                for (int lane = 0; lane < 2; ++lane) {
                    sph_blake512_context bc;
                    sph_blake512_init(&bc);
                    sph_blake512(&bc, mIn[lane], len);
                    sph_blake512_close(&bc, mRef[lane]);
                    state.expect("sph/blake512-x2-neon", mOpt[lane], mRef[lane], 64);
                }

                xmrig_bmw512_x2_neon(mIn[0], mIn[1], len, mOpt[0], mOpt[1]);
                for (int lane = 0; lane < 2; ++lane) {
                    sph_bmw512_context bmc;
                    sph_bmw512_init(&bmc);
                    sph_bmw512(&bmc, mIn[lane], len);
                    sph_bmw512_close(&bmc, mRef[lane]);
                    state.expect("sph/bmw512-x2-neon", mOpt[lane], mRef[lane], 64);
                }

                xmrig_skein512_x2_neon(mIn[0], mIn[1], len, mOpt[0], mOpt[1]);
                for (int lane = 0; lane < 2; ++lane) {
                    sph_skein512_context skc;
                    sph_skein512_init(&skc);
                    sph_skein512(&skc, mIn[lane], len);
                    sph_skein512_close(&skc, mRef[lane]);
                    state.expect("sph/skein512-x2-neon", mOpt[lane], mRef[lane], 64);
                }

                xmrig_shabal512_x4_neon(mIn[0], mIn[1], mIn[2], mIn[3], len, mOpt[0], mOpt[1], mOpt[2], mOpt[3]);
                for (int lane = 0; lane < 4; ++lane) {
                    sph_shabal512_context shc;
                    sph_shabal512_init(&shc);
                    sph_shabal512(&shc, mIn[lane], len);
                    sph_shabal512_close(&shc, mRef[lane]);
                    state.expect("sph/shabal512-x4-neon", mOpt[lane], mRef[lane], 64);
                }
            }

#ifdef XMRIG_CN_FINAL_SIMD_ARM64
            {
                uint8_t cnRef[32], cnOpt[32];
                jh_hash(256, input, len * 8, cnRef);
                xmrig_jh256_neon(input, len, cnOpt);
                state.expect("cn/jh256-neon", cnOpt, cnRef, sizeof(cnRef));
#ifdef XMRIG_CN_FINAL_AES_ARM64
                if (hwAES) {
                    groestl(input, len * 8, cnRef);
                    xmrig_groestl256_arm(input, len, cnOpt);
                    state.expect("cn/groestl256-arm", cnOpt, cnRef, sizeof(cnRef));
                }
#endif
            }
#endif

#ifdef XMRIG_KECCAK_ARM64
            if (xmrig_has_arm_sha3()) {
                uint8_t input2[256];
                for (size_t i = 0; i < sizeof(input2); ++i) {
                    input2[i] = static_cast<uint8_t>(input[i] ^ 0x5Au);
                }
                uint8_t ref2[64], opt2[64];

                sph_keccak_context kc;
                sph_keccak512_init(&kc);
                sph_keccak512(&kc, input, len);
                sph_keccak512_close(&kc, ref);
                xmrig_keccak512_arm_sha3(input, len, opt);
                state.expect("sph/keccak512-arm-sha3", opt, ref, 64);

                sph_keccak512_init(&kc);
                sph_keccak512(&kc, input2, len);
                sph_keccak512_close(&kc, ref2);
                xmrig_keccak512_x2_arm_sha3(input, input2, len, opt, opt2);
                state.expect("sph/keccak512-x2-arm-sha3-0", opt, ref, 64);
                state.expect("sph/keccak512-x2-arm-sha3-1", opt2, ref2, 64);

                flex_keccak512_init(&kc);
                flex_keccak512(&kc, input, len);
                flex_keccak512_close(&kc, ref);
                xmrig_flex_keccak512_arm_sha3(input, len, opt);
                state.expect("flex/keccak512-arm-sha3", opt, ref, 64);

                flex_keccak512_init(&kc);
                flex_keccak512(&kc, input2, len);
                flex_keccak512_close(&kc, ref2);
                xmrig_flex_keccak512_x2_arm_sha3(input, input2, len, opt, opt2);
                state.expect("flex/keccak512-x2-arm-sha3-0", opt, ref, 64);
                state.expect("flex/keccak512-x2-arm-sha3-1", opt2, ref2, 64);

                flex_keccak256_init(&kc);
                flex_keccak256(&kc, input, len);
                flex_keccak256_close(&kc, ref);
                xmrig_flex_keccak256_arm_sha3(input, len, opt);
                state.expect("flex/keccak256-arm-sha3", opt, ref, 32);

                flex_keccak256_init(&kc);
                flex_keccak256(&kc, input2, len);
                flex_keccak256_close(&kc, ref2);
                xmrig_flex_keccak256_x2_arm_sha3(input, input2, len, opt, opt2);
                state.expect("flex/keccak256-x2-arm-sha3-0", opt, ref, 32);
                state.expect("flex/keccak256-x2-arm-sha3-1", opt2, ref2, 32);
            }
#endif

#ifdef XMRIG_GHOSTRIDER_AES_ARM64
            if (hwAES) {
                sph_echo512_context echoCtx;
                sph_echo512_init(&echoCtx);
                sph_echo512(&echoCtx, input, len);
                sph_echo512_close(&echoCtx, ref);
                xmrig_echo512_arm(input, len, opt);
                state.expect("sph/echo512-arm", opt, ref, sizeof(ref));

                sph_shavite512_context shaviteCtx;
                sph_shavite512_init(&shaviteCtx);
                sph_shavite512(&shaviteCtx, input, len);
                sph_shavite512_close(&shaviteCtx, ref);
                xmrig_shavite512_arm(input, len, opt);
                state.expect("sph/shavite512-arm", opt, ref, sizeof(ref));

                sph_groestl512_context groestlCtx;
                sph_groestl512_init(&groestlCtx);
                sph_groestl512(&groestlCtx, input, len);
                sph_groestl512_close(&groestlCtx, ref);
                xmrig_groestl512_arm(input, len, opt);
                state.expect("sph/groestl512-arm", opt, ref, sizeof(ref));

                sph_fugue512_context fugueCtx;
                sph_fugue512_init(&fugueCtx);
                sph_fugue512(&fugueCtx, input, len);
                sph_fugue512_close(&fugueCtx, ref);
                xmrig_fugue512_arm(input, len, opt);
                state.expect("sph/fugue512-arm", opt, ref, sizeof(ref));
            }
#else
            (void)hwAES;
#endif
        }
#if defined(__aarch64__) || defined(_M_ARM64)
        {
            blake2b_state stRef{}, stNeon{};
            rx_blake2b_init(&stRef, 64);
            rx_blake2b_init(&stNeon, 64);
            stRef.t[0] = stNeon.t[0] = 128;
            stRef.t[1] = stNeon.t[1] = 0;
            stRef.f[0] = stNeon.f[0] = static_cast<uint64_t>(-1);
            stRef.f[1] = stNeon.f[1] = 0;
            uint8_t blk[128];
            for (size_t i = 0; i < sizeof(blk); ++i) {
                blk[i] = static_cast<uint8_t>(i * 29 + 7);
            }
            rx_blake2b_compress_integer(&stRef, blk);
            rx_blake2b_compress_neon(&stNeon, blk);
            state.expect("rx/blake2b-compress-neon",
                reinterpret_cast<const uint8_t *>(stNeon.h),
                reinterpret_cast<const uint8_t *>(stRef.h),
                sizeof(stRef.h));
        }
#endif
    }
#endif
    if (xmrig_sha256_hw_available()) {
        uint32_t st[8] = {
            0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
            0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U
        };
        uint8_t blk[64] = { 'a', 'b', 'c', 0x80 };
        blk[63] = 24;
        xmrig_sha256_transform_hw(st, blk);
        const uint32_t expected[8] = {
            0xba7816bfU, 0x8f01cfeaU, 0x414140deU, 0x5dae2223U,
            0xb00361a3U, 0x96177a9cU, 0xb410ff61U, 0xf20015adU
        };
        state.expect("panthera/sha256-hw",
            reinterpret_cast<const uint8_t *>(st),
            reinterpret_cast<const uint8_t *>(expected),
            sizeof(expected));
    }
}


static Hash flexHash()
{
    static const uint8_t header[80] = {
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1c, 0xcc, 0xa6, 0x6a,
        0x44, 0xf8, 0xbd, 0x55, 0x45, 0xc3, 0x16, 0x4a, 0x3a, 0x76,
        0xda, 0x50, 0x39, 0x53, 0x28, 0xc9, 0x07, 0x56, 0x33, 0x77,
        0x5b, 0xc4, 0xc8, 0x79, 0x8f, 0xd6, 0x77, 0x2b, 0x70, 0x0d,
        0x21, 0x5c, 0xf0, 0xff, 0x0f, 0x1e, 0x00, 0x00, 0x00, 0x00
    };

    const Algorithm algorithm(Algorithm::FLEX_KCN);
    CnContext ctx(algorithm.l3(), 8);
    Hash out{};
    flex_hash(reinterpret_cast<const char *>(header), reinterpret_cast<char *>(out.data()), ctx.data());

    std::array<uint8_t, 8 * 80> blobs{};
    std::array<uint8_t, 8 * 32> octaOut{};
    for (size_t i = 0; i < 8; ++i) {
        std::memcpy(blobs.data() + i * 80, header, 80);
        blobs[i * 80 + 76] = static_cast<uint8_t>(i);
    }
    flex_hash_octa(blobs.data(), 80, octaOut.data(), ctx.data());
    for (size_t i = 0; i < 8; ++i) {
        Hash single{};
        flex_hash(reinterpret_cast<const char *>(blobs.data() + i * 80), reinterpret_cast<char *>(single.data()), ctx.data());
        if (std::memcmp(single.data(), octaOut.data() + i * 32, 32) != 0) {
            throw std::runtime_error("flex_hash_octa mismatch against single flex_hash");
        }
    }

    return out;
}


class RxRunner
{
public:
    static const std::string seed;

    explicit RxRunner(Algorithm::Id id) :
        algorithm(id)
    {
        RxAlgo::apply(algorithm);

        cacheBytes.resize(RandomX_CurrentConfig.ArgonMemory * 1024 + 64);
        scratchpadBytes.resize(RandomX_CurrentConfig.ScratchpadL3_Size + 64);

        cache = randomx_create_cache(RANDOMX_FLAG_DEFAULT, align64(cacheBytes));
        randomx_init_cache(cache, seed.data(), seed.size());
        vm = randomx_create_vm(RANDOMX_FLAG_DEFAULT, cache, nullptr, align64(scratchpadBytes), 0);

        if (vm == nullptr) {
            throw std::runtime_error("randomx_create_vm failed");
        }
    }

    ~RxRunner()
    {
        randomx_destroy_vm(vm);
        randomx_release_cache(cache);
    }

    Hash hash(const std::string &input)
    {
        Hash out{};
        randomx_calculate_hash(vm, input.data(), input.size(), out.data(), algorithm);

        return out;
    }

    void hashFirst(uint64_t (&temp)[8], const std::string &input)
    {
        randomx_calculate_hash_first(vm, temp, input.data(), input.size(), algorithm);
    }

    Hash hashNext(uint64_t (&temp)[8], const std::string &input)
    {
        Hash out{};
        randomx_calculate_hash_next(vm, temp, input.data(), input.size(), out.data(), algorithm);

        return out;
    }

private:
    Algorithm algorithm;
    std::vector<uint8_t> cacheBytes;
    std::vector<uint8_t> scratchpadBytes;
    randomx_cache *cache = nullptr;
    randomx_vm *vm       = nullptr;
};


const std::string RxRunner::seed = "xmrig-mo-check-hashes seed";


class RxFullDataset
{
public:
    explicit RxFullDataset(Algorithm::Id id) :
        algorithm(id)
    {
        RxAlgo::apply(algorithm);

        // Match the miner: Panthera's reduced cache requires the portable initializer.
        randomx_set_optimized_dataset_init(algorithm == Algorithm::RX_XLA ? 0 : -1);

        cacheMemory.reset(new AlignedBuffer(RandomX_CurrentConfig.ArgonMemory * 1024));
        cache = randomx_create_cache(RANDOMX_FLAG_JIT, cacheMemory->data());
        if (cache == nullptr) {
            cache = randomx_create_cache(RANDOMX_FLAG_DEFAULT, cacheMemory->data());
        }

        if (cache == nullptr) {
            throw std::runtime_error("randomx_create_cache failed");
        }

        randomx_init_cache(cache, RxRunner::seed.data(), RxRunner::seed.size());

        const size_t datasetSize = randomx_dataset_item_count() * RANDOMX_DATASET_ITEM_SIZE;
        datasetMemory.reset(new AlignedBuffer(datasetSize));
        dataset = randomx_create_dataset(datasetMemory->data());

        if (dataset == nullptr) {
            throw std::runtime_error("randomx_create_dataset failed");
        }

        randomx_init_dataset(dataset, cache, 0, randomx_dataset_item_count());
    }

    ~RxFullDataset()
    {
        if (dataset != nullptr) {
            randomx_release_dataset(dataset);
        }

        if (cache != nullptr) {
            randomx_release_cache(cache);
        }
    }

    Hash hash(randomx_flags flags, const std::string &input)
    {
        AlignedBuffer scratchpad(RandomX_CurrentConfig.ScratchpadL3_Size);
        randomx_vm *vm = randomx_create_vm(flags, nullptr, dataset, scratchpad.data(), 0);

        if (vm == nullptr) {
            throw std::runtime_error("randomx_create_vm failed");
        }

        Hash out{};
        randomx_calculate_hash(vm, input.data(), input.size(), out.data(), algorithm);
        randomx_destroy_vm(vm);

        return out;
    }

    void hashFirstNext(randomx_flags flags, const std::string &inputA, const std::string &inputB, Hash &outA, Hash &outB)
    {
        AlignedBuffer scratchpad(RandomX_CurrentConfig.ScratchpadL3_Size);
        randomx_vm *vm = randomx_create_vm(flags, nullptr, dataset, scratchpad.data(), 0);

        if (vm == nullptr) {
            throw std::runtime_error("randomx_create_vm failed");
        }

        uint64_t temp[8] = {};
        randomx_calculate_hash_first(vm, temp, inputA.data(), inputA.size(), algorithm);
        randomx_calculate_hash_next(vm, temp, inputB.data(), inputB.size(), outA.data(), algorithm);
        randomx_calculate_hash_next(vm, temp, inputA.data(), inputA.size(), outB.data(), algorithm);
        randomx_destroy_vm(vm);
    }

private:
    RxFullDataset(const RxFullDataset &);
    RxFullDataset &operator=(const RxFullDataset &);

    Algorithm algorithm;
    std::unique_ptr<AlignedBuffer> cacheMemory;
    std::unique_ptr<AlignedBuffer> datasetMemory;
    randomx_cache *cache     = nullptr;
    randomx_dataset *dataset = nullptr;
};


struct RxVector
{
    Algorithm::Id id;
    const char *name;
    Hash expected;
};


static const RxVector rxVectors[] = {
    { Algorithm::RX_0,     "rx/0",     {{ 0x18, 0x33, 0xff, 0x32, 0x2e, 0x60, 0xda, 0xd7, 0xd6, 0x88, 0x5b, 0xcd, 0x5e, 0x08, 0x44, 0xec,
                                           0x8e, 0x48, 0x08, 0xa4, 0x7d, 0x8d, 0x35, 0x48, 0x06, 0x66, 0x8f, 0x0c, 0x24, 0x1a, 0x6a, 0xf5 }} },
    { Algorithm::RX_V2,    "rx/2",     {{ 0x7a, 0x42, 0x79, 0x43, 0x5b, 0x2d, 0x80, 0x0e, 0x7e, 0x63, 0x8f, 0x1a, 0xa2, 0x10, 0x2d, 0x8a,
                                           0x3a, 0x01, 0x84, 0x3a, 0xb8, 0xd6, 0x6c, 0x26, 0xe9, 0x39, 0x63, 0x26, 0x6e, 0x42, 0x47, 0x68 }} },
    { Algorithm::RX_WOW,   "rx/wow",   {{ 0x45, 0x89, 0x62, 0x10, 0x53, 0x9d, 0x9b, 0xa3, 0x73, 0x77, 0xb9, 0xc1, 0x86, 0xb7, 0x34, 0x33,
                                           0x04, 0xcd, 0x6b, 0xf7, 0x97, 0xc7, 0x5f, 0x3d, 0x10, 0x87, 0xee, 0x63, 0xf2, 0x2a, 0x73, 0xe4 }} },
    { Algorithm::RX_ARQ,   "rx/arq",   {{ 0xca, 0x2b, 0x7a, 0xfe, 0x5c, 0x50, 0xab, 0x45, 0x29, 0x6c, 0x54, 0x57, 0x33, 0x7f, 0xf7, 0xcf,
                                           0x27, 0x62, 0x41, 0x39, 0xf0, 0x5e, 0xc5, 0xd4, 0x4c, 0x1e, 0x4a, 0xe8, 0xbf, 0xe9, 0x5b, 0xb6 }} },
    { Algorithm::RX_GRAFT, "rx/graft", {{ 0xc4, 0xa9, 0xcf, 0xd2, 0xf0, 0xa9, 0x35, 0x9c, 0x78, 0xf0, 0x89, 0x90, 0x2b, 0x44, 0xb4, 0x26,
                                           0x23, 0xfb, 0xf1, 0x8a, 0x1a, 0x01, 0x78, 0x68, 0x79, 0xbf, 0xed, 0x3f, 0x0b, 0xe2, 0x55, 0xf7 }} },
    { Algorithm::RX_SFX,   "rx/sfx",   {{ 0x3b, 0x88, 0x93, 0x6e, 0x28, 0x9f, 0xf3, 0x24, 0x0d, 0xc0, 0x74, 0xb2, 0x89, 0xfe, 0x64, 0x64,
                                           0x19, 0x4b, 0xdf, 0xe3, 0x1a, 0x80, 0xc9, 0xdc, 0x10, 0xc9, 0xc1, 0xea, 0xa1, 0x97, 0x55, 0x13 }} },
    { Algorithm::RX_YADA,  "rx/yada",  {{ 0x04, 0xd6, 0x8f, 0xb9, 0xc4, 0x45, 0xf4, 0x43, 0x7d, 0xfc, 0xe6, 0xeb, 0xb8, 0x02, 0x83, 0x67,
                                           0xb0, 0x60, 0x14, 0x00, 0x66, 0xeb, 0xaa, 0x41, 0x6a, 0x4c, 0xd2, 0xca, 0x63, 0xcd, 0xb7, 0x23 }} },
    { Algorithm::RX_XLA,   "panthera", {{ 0x18, 0x05, 0xaa, 0x4f, 0xd2, 0x6f, 0x56, 0x86, 0xda, 0xda, 0x26, 0xd9, 0xe1, 0x6c, 0xcb, 0x29,
                                           0x08, 0x11, 0xb2, 0xa7, 0x94, 0x04, 0xfd, 0xd1, 0x06, 0x4f, 0x1c, 0xa0, 0x92, 0x90, 0x22, 0x12 }} },
};


static void dumpVectors()
{
    const auto flex = flexHash();
    std::cout << "flex " << hex(flex.data(), flex.size()) << "\n";

    for (const auto &item : rxVectors) {
        RxRunner rx(item.id);
        const auto out = rx.hash("xmrig-mo-check-hashes input A");
        std::cout << item.name << " " << hex(out.data(), out.size()) << "\n";
    }
}


static void verifyRandomX(TestState &state, const RxVector &item)
{
    static const std::string inputA = "xmrig-mo-check-hashes input A";
    static const std::string inputB = "xmrig-mo-check-hashes input B";
    static const std::string inputC = "xmrig-mo-check-hashes input C";

    RxRunner rx(item.id);
    const auto directA = rx.hash(inputA);
    const auto directB = rx.hash(inputB);

    state.expect(item.name, directA.data(), item.expected.data(), directA.size());

    uint64_t temp[8] = {};
    rx.hashFirst(temp, inputA);
    const auto nextA = rx.hashNext(temp, inputB);
    const auto nextB = rx.hashNext(temp, inputC);

    state.expect((std::string(item.name) + " first/next A").c_str(), nextA.data(), directA.data(), nextA.size());
    state.expect((std::string(item.name) + " first/next B").c_str(), nextB.data(), directB.data(), nextB.size());
}


static void verifyRandomXFull(TestState &state, const RxVector &item)
{
    static const std::string inputA = "xmrig-mo-check-hashes input A";
    static const std::string inputB = "xmrig-mo-check-hashes input B";

    try {
        RxFullDataset full(item.id);
        const auto fullA = full.hash(RANDOMX_FLAG_FULL_MEM, inputA);
        const auto fullB = full.hash(RANDOMX_FLAG_FULL_MEM, inputB);

        Hash nextA{};
        Hash nextB{};
        full.hashFirstNext(RANDOMX_FLAG_FULL_MEM, inputA, inputB, nextA, nextB);
        state.expect((std::string(item.name) + " full first/next A").c_str(), nextA.data(), fullA.data(), nextA.size());
        state.expect((std::string(item.name) + " full first/next B").c_str(), nextB.data(), fullB.data(), nextB.size());

        // rx/2 VM JIT is left as upstream v6.26 behavior, which does not match the interpreter.
        if (item.id != Algorithm::RX_V2) {
            const auto fullJitA = full.hash(static_cast<randomx_flags>(RANDOMX_FLAG_FULL_MEM | RANDOMX_FLAG_JIT), inputA);
            state.expect((std::string(item.name) + " full jit").c_str(), fullJitA.data(), fullA.data(), fullJitA.size());

            full.hashFirstNext(static_cast<randomx_flags>(RANDOMX_FLAG_FULL_MEM | RANDOMX_FLAG_JIT),
                               inputA, inputB, nextA, nextB);
            state.expect((std::string(item.name) + " full jit first/next A").c_str(), nextA.data(), fullA.data(), nextA.size());
            state.expect((std::string(item.name) + " full jit first/next B").c_str(), nextB.data(), fullB.data(), nextB.size());
        }

        if (Cpu::info()->hasAES()) {
            const auto fullHardAesA = full.hash(static_cast<randomx_flags>(RANDOMX_FLAG_FULL_MEM | RANDOMX_FLAG_HARD_AES), inputA);
            state.expect((std::string(item.name) + " full hard-aes").c_str(), fullHardAesA.data(), fullA.data(), fullHardAesA.size());

            if (item.id != Algorithm::RX_V2) {
                const auto fullJitHardAesA = full.hash(static_cast<randomx_flags>(RANDOMX_FLAG_FULL_MEM | RANDOMX_FLAG_JIT | RANDOMX_FLAG_HARD_AES), inputA);
                state.expect((std::string(item.name) + " full jit hard-aes").c_str(), fullJitHardAesA.data(), fullA.data(), fullJitHardAesA.size());
            }
        }
    }
    catch (const std::exception &ex) {
        ++state.failed;
        std::cerr << "FAIL " << item.name << " full setup: " << ex.what() << "\n";
    }
}


struct TestCase
{
    std::string name;
    std::function<void(TestState &)> run;
};


static const std::vector<TestCase> &smallTests()
{
    static const std::vector<TestCase> tests = {
        { "cn/0",              [](TestState &state) { verifyCn(state, Algorithm::CN_0, "cn/0", test_output_v0); } },
        { "cn/1",              [](TestState &state) { verifyCn(state, Algorithm::CN_1, "cn/1", test_output_v1); } },
        { "cn/2",              [](TestState &state) { verifyCn(state, Algorithm::CN_2, "cn/2", test_output_v2); } },
        { "cn/fast",           [](TestState &state) { verifyCn(state, Algorithm::CN_FAST, "cn/fast", test_output_msr); } },
        { "cn/xao",            [](TestState &state) { verifyCn(state, Algorithm::CN_XAO, "cn/xao", test_output_xao); } },
        { "cn/rto",            [](TestState &state) { verifyCn(state, Algorithm::CN_RTO, "cn/rto", test_output_rto); } },
        { "cn/half",           [](TestState &state) { verifyCn(state, Algorithm::CN_HALF, "cn/half", test_output_half); } },
        { "cn/r",              [](TestState &state) { verifyCnR(state); } },
        { "cn/rwz",            [](TestState &state) { verifyCn(state, Algorithm::CN_RWZ, "cn/rwz", test_output_rwz); } },
        { "cn/zls",            [](TestState &state) { verifyCn(state, Algorithm::CN_ZLS, "cn/zls", test_output_zls); } },
        { "cn/ccx",            [](TestState &state) { verifyCn(state, Algorithm::CN_CCX, "cn/ccx", test_output_ccx); } },
        { "cn/double",         [](TestState &state) { verifyCn(state, Algorithm::CN_DOUBLE, "cn/double", test_output_double); } },
        { "cn/gpu",            [](TestState &state) { verifyCn(state, Algorithm::CN_GPU, "cn/gpu", test_output_gpu); } },
        { "cn-lite/0",         [](TestState &state) { verifyCn(state, Algorithm::CN_LITE_0, "cn-lite/0", test_output_v0_lite); } },
        { "cn-lite/1",         [](TestState &state) { verifyCn(state, Algorithm::CN_LITE_1, "cn-lite/1", test_output_v1_lite); } },
        { "cn-heavy/0",        [](TestState &state) { verifyCn(state, Algorithm::CN_HEAVY_0, "cn-heavy/0", test_output_v0_heavy); } },
        { "cn-heavy/xhv",      [](TestState &state) { verifyCn(state, Algorithm::CN_HEAVY_XHV, "cn-heavy/xhv", test_output_xhv_heavy); } },
        { "cn-heavy/tube",     [](TestState &state) { verifyCn(state, Algorithm::CN_HEAVY_TUBE, "cn-heavy/tube", test_output_tube_heavy); } },
        { "cn-pico",           [](TestState &state) { verifyCn(state, Algorithm::CN_PICO_0, "cn-pico", test_output_pico_trtl); } },
        { "cn-pico/tlo",       [](TestState &state) { verifyCn(state, Algorithm::CN_PICO_TLO, "cn-pico/tlo", test_output_pico_tlo); } },
        { "cn/upx2",           [](TestState &state) { verifyCn(state, Algorithm::CN_UPX2, "cn/upx2", test_output_femto_upx2); } },
        { "argon2/chukwa",     [](TestState &state) { verifyCn(state, Algorithm::AR2_CHUKWA, "argon2/chukwa", argon2_chukwa_test_out); } },
        { "argon2/chukwav2",   [](TestState &state) { verifyCn(state, Algorithm::AR2_CHUKWA_V2, "argon2/chukwav2", argon2_chukwa_v2_test_out); } },
        { "argon2/ninja",      [](TestState &state) { verifyCn(state, Algorithm::AR2_WRKZ, "argon2/wrkz", argon2_wrkz_test_out); } },
        { "ghostrider",        [](TestState &state) { verifyGhostRider(state); } },
        { "flex",              [](TestState &state) {
                                      const auto flex = flexHash();
                                      state.expect("flex", flex.data(), test_output_flex, flex.size());
                                  } },
        { "rx/0",              [](TestState &state) { verifyRandomX(state, rxVectors[0]); } },
        { "rx/2",              [](TestState &state) { verifyRandomX(state, rxVectors[1]); } },
        { "rx/wow",            [](TestState &state) { verifyRandomX(state, rxVectors[2]); } },
        { "rx/arq",            [](TestState &state) { verifyRandomX(state, rxVectors[3]); } },
        { "rx/graft",          [](TestState &state) { verifyRandomX(state, rxVectors[4]); } },
        { "rx/sfx",            [](TestState &state) { verifyRandomX(state, rxVectors[5]); } },
        { "rx/yada",           [](TestState &state) { verifyRandomX(state, rxVectors[6]); } },
        { "panthera",          [](TestState &state) { verifyRandomX(state, rxVectors[7]); } },
    };

    return tests;
}


static const std::vector<TestCase> &fullTests()
{
    static const std::vector<TestCase> tests = {
        { "rx/0",      [](TestState &state) { verifyRandomXFull(state, rxVectors[0]); } },
        { "rx/2",      [](TestState &state) { verifyRandomXFull(state, rxVectors[1]); } },
        { "rx/wow",    [](TestState &state) { verifyRandomXFull(state, rxVectors[2]); } },
        { "rx/arq",    [](TestState &state) { verifyRandomXFull(state, rxVectors[3]); } },
        { "rx/graft",  [](TestState &state) { verifyRandomXFull(state, rxVectors[4]); } },
        { "rx/sfx",    [](TestState &state) { verifyRandomXFull(state, rxVectors[5]); } },
        { "rx/yada",   [](TestState &state) { verifyRandomXFull(state, rxVectors[6]); } },
        { "panthera",  [](TestState &state) { verifyRandomXFull(state, rxVectors[7]); } },
    };

    return tests;
}


static const std::vector<TestCase> &suiteTests(const std::string &suite)
{
    if (suite == "small" || suite == "hash-small") {
        return smallTests();
    }

    if (suite == "full" || suite == "hash-full") {
        return fullTests();
    }

    throw std::runtime_error("unknown suite: " + suite);
}


static int listTests(const std::vector<TestCase> &tests)
{
    for (const auto &test : tests) {
        std::cout << test.name << "\n";
    }

    return 0;
}


static int runTests(const std::vector<TestCase> &tests, const std::string &caseName, bool verbose)
{
    int failed = 0;
    bool found = caseName.empty();

    for (const auto &test : tests) {
        if (!caseName.empty() && caseName != test.name) {
            continue;
        }

        found = true;
        TestState state;
        state.verbose = verbose;

        try {
            test.run(state);
        }
        catch (const std::exception &ex) {
            ++state.failed;
            std::cerr << "FAIL " << test.name << ": " << ex.what() << "\n";
        }

        if (state.failed > 0) {
            failed += state.failed;
        }
        else if (verbose) {
            std::cout << "ok " << test.name << "\n";
        }
    }

    if (!found) {
        std::cerr << "unknown test case: " << caseName << "\n";
        return 1;
    }

    return failed == 0 ? 0 : 1;
}


static void printHelp()
{
    std::cout << "Usage: hash-tests [options]\n\n"
              << "Options:\n"
              << "  --suite NAME       test suite to run: small or full (default: small)\n"
              << "  --case NAME        run one named test case from the selected suite\n"
              << "  --list             list test cases from the selected suite\n"
              << "  --full-randomx     compatibility alias for --suite full\n"
              << "  --dump-vectors     print generated vector hashes\n"
              << "  --verbose          print successful sub-checks\n"
              << "  --help             show this help\n";
}


} // namespace


int main(int argc, char **argv)
{
    std::string suite = "small";
    std::string caseName;
    bool list = false;
    bool verbose = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);

        if (arg == "--dump-vectors") {
            dumpVectors();
            return 0;
        }

        if (arg == "--full-randomx") {
            suite = "full";
        }
        else if (arg == "--suite") {
            if (++i >= argc) {
                std::cerr << "missing value for --suite\n";
                return 1;
            }

            suite = argv[i];
        }
        else if (arg.find("--suite=") == 0) {
            suite = arg.substr(8);
        }
        else if (arg == "--case") {
            if (++i >= argc) {
                std::cerr << "missing value for --case\n";
                return 1;
            }

            caseName = argv[i];
        }
        else if (arg.find("--case=") == 0) {
            caseName = arg.substr(7);
        }
        else if (arg == "--list") {
            list = true;
        }
        else if (arg == "--verbose") {
            verbose = true;
        }
        else if (arg == "--help" || arg == "-h") {
            printHelp();
            return 0;
        }
        else {
            std::cerr << "unknown argument: " << arg << "\n";
            return 1;
        }
    }

    try {
        const auto &tests = suiteTests(suite);
        return list ? listTests(tests) : runTests(tests, caseName, verbose);
    }
    catch (const std::exception &ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
