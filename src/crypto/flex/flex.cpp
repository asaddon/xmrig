#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>

#include "crypto/cn/CnHash.h"
#include "crypto/cn/CryptoNight.h"
#include "backend/cpu/Cpu.h"

extern "C" {
#include "../randomx/panthera/sysendian.h"
#include "../ghostrider/sph_blake.h"
#include "../ghostrider/sph_bmw.h"
#include "../ghostrider/sph_groestl.h"
#include "../ghostrider/sph_jh.h"
#include "../ghostrider/sph_skein.h"
#include "../ghostrider/sph_luffa.h"
#include "../ghostrider/sph_cubehash.h"
#include "../ghostrider/sph_shavite.h"
#include "../ghostrider/sph_simd.h"
#include "../ghostrider/sph_echo.h"
#include "../ghostrider/sph_hamsi.h"
#include "../ghostrider/sph_fugue.h"
#include "../ghostrider/sph_shabal.h"
#include "../ghostrider/sph_whirlpool.h"
#include "../ghostrider/sph_sha2.h"
#include "../ghostrider/sph_simd_x86.h"
#include "../ghostrider/sph_simd_avx2.h"
#include "../ghostrider/sph_simd_arm.h"
#include "./flex_keccak.h"
}
#include <stdio.h>

using namespace xmrig;

enum Algo {
        BLAKE = 0,
        BMW,
        GROESTL,
        KECCAK,
        SKEIN,
        LUFFA,
        CUBEHASH,
        SHAVITE,
        SIMD,
        ECHO,
        HAMSI,
        FUGUE,
        SHABAL,
        WHIRLPOOL,
        HASH_FUNC_COUNT
};

enum CNAlgo {
	CNDark = 0,
	CNDarklite,
	CNFast,
	CNLite,
	CNTurtle,
	CNTurtlelite,
	CN_HASH_FUNC_COUNT
};


static inline void selectAlgo(unsigned char nibble, uint16_t& selectedMask, uint8_t* selectedIndex, unsigned int algoCount, unsigned int& currentCount) {
	uint8_t algoDigit = static_cast<uint8_t>((nibble & 0x0Fu) % algoCount);
	uint16_t bit = static_cast<uint16_t>(1u << algoDigit);
	if ((selectedMask & bit) == 0) {
		selectedMask |= bit;
		selectedIndex[currentCount++] = algoDigit;
	}
	algoDigit = static_cast<uint8_t>((nibble >> 4) % algoCount);
	bit = static_cast<uint16_t>(1u << algoDigit);
	if ((selectedMask & bit) == 0) {
		selectedMask |= bit;
		selectedIndex[currentCount++] = algoDigit;
	}
}

static void getAlgoString(const void *mem, unsigned int size, uint8_t* selectedAlgoOutput, unsigned int algoCount) {
	const unsigned char *p = static_cast<const unsigned char *>(mem);
	const unsigned int len = size / 2;
	uint16_t selectedMask = 0;
	unsigned int selectedCount = 0;
	for (unsigned int i = 0; i < len; ++i) {
		selectAlgo(p[i], selectedMask, selectedAlgoOutput, algoCount, selectedCount);
		if (selectedCount == algoCount) {
			return;
		}
	}
	for (uint8_t i = 0; i < algoCount; ++i) {
		if ((selectedMask & static_cast<uint16_t>(1u << i)) == 0) {
			selectedAlgoOutput[selectedCount++] = i;
		}
	}
}

void print_hex_memory(void *mem, unsigned int size) {
  unsigned char *p = (unsigned char *)mem;
  unsigned int len = size/2;
  for (unsigned int i=0;i<len; i++) {
    printf("%02x", p[(len - i - 1)]);
  }
  printf("\n");
}

void SwapBytes(void *pv, unsigned int n)
{
    char *p = (char*)pv;
    unsigned int lo, hi;
    for(lo=0, hi=n-1; hi>lo; lo++, hi--)
    {
        char tmp=p[lo];
        p[lo] = p[hi];
        p[hi] = tmp;
    }
}

namespace {

struct FlexCnTable {
	cn_hash_fun fn1[CN_HASH_FUNC_COUNT];
	cn_hash_fun fn2[CN_HASH_FUNC_COUNT];
	cn_hash_fun fn4[CN_HASH_FUNC_COUNT];
	bool hwSimd;
	bool hwAvx2;

	FlexCnTable() {
		const bool hwAES = Cpu::info()->hasAES();
#ifdef XMRIG_GHOSTRIDER_SIMD_X86
		hwSimd = hwAES && Cpu::info()->has(ICpuInfo::FLAG_SSE41);
#elif defined(XMRIG_GHOSTRIDER_AES_ARM64)
		hwSimd = hwAES;
#else
		hwSimd = false;
#endif
#ifdef XMRIG_GHOSTRIDER_AVX2
		hwAvx2 = Cpu::info()->hasAVX2();
#else
		hwAvx2 = false;
#endif
		const CnHash::AlgoVariant av1 = hwAES ? CnHash::AV_SINGLE : CnHash::AV_SINGLE_SOFT;
		const CnHash::AlgoVariant av2 = hwAES ? CnHash::AV_DOUBLE : CnHash::AV_DOUBLE_SOFT;
		const CnHash::AlgoVariant av4 = hwAES ? CnHash::AV_QUAD   : CnHash::AV_QUAD_SOFT;
		static constexpr Algorithm::Id ids[CN_HASH_FUNC_COUNT] = {
			Algorithm::CN_GR_0,
			Algorithm::CN_GR_1,
			Algorithm::CN_GR_2,
			Algorithm::CN_GR_3,
			Algorithm::CN_GR_4,
			Algorithm::CN_GR_5,
		};
		for (int i = 0; i < CN_HASH_FUNC_COUNT; ++i) {
			fn1[i] = CnHash::fn(ids[i], av1, Assembly::AUTO, CnHash::Finalizer::Flex);
			fn2[i] = CnHash::fn(ids[i], av2, Assembly::AUTO, CnHash::Finalizer::Flex);
			fn4[i] = CnHash::fn(ids[i], av4, Assembly::AUTO, CnHash::Finalizer::Flex);
		}
	}
};

#if defined(XMRIG_ARM) || defined(XMRIG_RISCV)
// CryptoNight_arm.h explodes/implodes full Algorithm::l3() without the x86 half_mem split.
static constexpr size_t kFlexCnSizes[CN_HASH_FUNC_COUNT] = {
	Algorithm::l3(Algorithm::CN_GR_0), // 512 KB
	Algorithm::l3(Algorithm::CN_GR_1), // 512 KB
	Algorithm::l3(Algorithm::CN_GR_2), // 2 MB
	Algorithm::l3(Algorithm::CN_GR_3), // 1 MB
	Algorithm::l3(Algorithm::CN_GR_4), // 256 KB
	Algorithm::l3(Algorithm::CN_GR_5), // 256 KB
};
static constexpr uint32_t kFlexMaxWay[CN_HASH_FUNC_COUNT] = { 2, 2, 1, 2, 2, 2 };
#else
static constexpr size_t kFlexCnSizes[CN_HASH_FUNC_COUNT] = {
	Algorithm::l3(Algorithm::CN_GR_0),     // 512 KB
	Algorithm::l3(Algorithm::CN_GR_1) / 2, // 256 KB
	Algorithm::l3(Algorithm::CN_GR_2),     // 2 MB
	Algorithm::l3(Algorithm::CN_GR_3),     // 1 MB
	Algorithm::l3(Algorithm::CN_GR_4),     // 256 KB
	Algorithm::l3(Algorithm::CN_GR_5) / 2, // 128 KB
};
static constexpr uint32_t kFlexMaxWay[CN_HASH_FUNC_COUNT] = { 4, 4, 1, 2, 4, 4 };
#endif

union FlexHashCtx {
	sph_blake512_context blake;
	sph_bmw512_context bmw;
	sph_groestl512_context groestl;
	sph_keccak512_context keccak;
	sph_skein512_context skein;
	sph_luffa512_context luffa;
	sph_cubehash512_context cubehash;
	sph_shavite512_context shavite;
	sph_simd512_context simd;
	sph_echo512_context echo;
	sph_hamsi512_context hamsi;
	sph_fugue512_context fugue;
	sph_shabal512_context shabal;
	sph_whirlpool_context whirlpool;
};

static inline void runCoreHash(uint8_t algo, FlexHashCtx& hctx, const void* in, size_t size, uint32_t* hash, bool hwSimd) {
#if !defined(XMRIG_GHOSTRIDER_SIMD_X86) && !defined(XMRIG_GHOSTRIDER_AES_ARM64)
	(void)hwSimd;
#endif
	switch (algo) {
	case BLAKE:
		sph_blake512_init(&hctx.blake);
		sph_blake512(&hctx.blake, in, size);
		sph_blake512_close(&hctx.blake, hash);
		break;
	case BMW:
		sph_bmw512_init(&hctx.bmw);
		sph_bmw512(&hctx.bmw, in, size);
		sph_bmw512_close(&hctx.bmw, hash);
		break;
	case GROESTL:
#ifdef XMRIG_GHOSTRIDER_SIMD_X86
		if (hwSimd) {
			xmrig_groestl512_aesni(static_cast<const uint8_t*>(in), size, reinterpret_cast<uint8_t*>(hash));
			break;
		}
#elif defined(XMRIG_GHOSTRIDER_AES_ARM64)
		if (hwSimd) {
			xmrig_groestl512_arm(static_cast<const uint8_t*>(in), size, reinterpret_cast<uint8_t*>(hash));
			break;
		}
#endif
		sph_groestl512_init(&hctx.groestl);
		sph_groestl512(&hctx.groestl, in, size);
		sph_groestl512_close(&hctx.groestl, hash);
		break;
	case KECCAK:
		flex_keccak512_init(&hctx.keccak);
		flex_keccak512(&hctx.keccak, in, size);
		flex_keccak512_close(&hctx.keccak, hash);
		break;
	case SKEIN:
		sph_skein512_init(&hctx.skein);
		sph_skein512(&hctx.skein, in, size);
		sph_skein512_close(&hctx.skein, hash);
		break;
	case LUFFA:
#ifdef XMRIG_GHOSTRIDER_SIMD_ARM64
		xmrig_luffa512_neon(static_cast<const uint8_t*>(in), size, reinterpret_cast<uint8_t*>(hash));
#else
#ifdef XMRIG_GHOSTRIDER_SIMD_X86
		if (hwSimd) {
			xmrig_luffa512_sse2(static_cast<const uint8_t*>(in), size, reinterpret_cast<uint8_t*>(hash));
			break;
		}
#endif
		sph_luffa512_init(&hctx.luffa);
		sph_luffa512(&hctx.luffa, in, size);
		sph_luffa512_close(&hctx.luffa, hash);
#endif
		break;
	case CUBEHASH:
#ifdef XMRIG_GHOSTRIDER_SIMD_ARM64
		xmrig_cubehash512_neon(static_cast<const uint8_t*>(in), size, reinterpret_cast<uint8_t*>(hash));
#else
#ifdef XMRIG_GHOSTRIDER_SIMD_X86
		if (hwSimd) {
			xmrig_cubehash512_sse2(static_cast<const uint8_t*>(in), size, reinterpret_cast<uint8_t*>(hash));
			break;
		}
#endif
		sph_cubehash512_init(&hctx.cubehash);
		sph_cubehash512(&hctx.cubehash, in, size);
		sph_cubehash512_close(&hctx.cubehash, hash);
#endif
		break;
	case SHAVITE:
#ifdef XMRIG_GHOSTRIDER_SIMD_X86
		if (hwSimd) {
			xmrig_shavite512_aesni(static_cast<const uint8_t*>(in), size, reinterpret_cast<uint8_t*>(hash));
			break;
		}
#elif defined(XMRIG_GHOSTRIDER_AES_ARM64)
		if (hwSimd) {
			xmrig_shavite512_arm(static_cast<const uint8_t*>(in), size, reinterpret_cast<uint8_t*>(hash));
			break;
		}
#endif
		sph_shavite512_init(&hctx.shavite);
		sph_shavite512(&hctx.shavite, in, size);
		sph_shavite512_close(&hctx.shavite, hash);
		break;
	case SIMD:
#ifdef XMRIG_GHOSTRIDER_SIMD_ARM64
		xmrig_simd512_neon(static_cast<const uint8_t*>(in), size, reinterpret_cast<uint8_t*>(hash));
#else
#ifdef XMRIG_GHOSTRIDER_SIMD_X86
		if (hwSimd) {
			xmrig_simd512_sse2(static_cast<const uint8_t*>(in), size, reinterpret_cast<uint8_t*>(hash));
			break;
		}
#endif
		sph_simd512_init(&hctx.simd);
		sph_simd512(&hctx.simd, in, size);
		sph_simd512_close(&hctx.simd, hash);
#endif
		break;
	case ECHO:
#ifdef XMRIG_GHOSTRIDER_SIMD_X86
		if (hwSimd) {
			xmrig_echo512_aesni(static_cast<const uint8_t*>(in), size, reinterpret_cast<uint8_t*>(hash));
			break;
		}
#elif defined(XMRIG_GHOSTRIDER_AES_ARM64)
		if (hwSimd) {
			xmrig_echo512_arm(static_cast<const uint8_t*>(in), size, reinterpret_cast<uint8_t*>(hash));
			break;
		}
#endif
		sph_echo512_init(&hctx.echo);
		sph_echo512(&hctx.echo, in, size);
		sph_echo512_close(&hctx.echo, hash);
		break;
	case HAMSI:
#ifdef XMRIG_GHOSTRIDER_SIMD_ARM64
		xmrig_hamsi512_neon(static_cast<const uint8_t*>(in), size, reinterpret_cast<uint8_t*>(hash));
#else
#ifdef XMRIG_GHOSTRIDER_SIMD_X86
		if (hwSimd) {
			xmrig_hamsi512_sse2(static_cast<const uint8_t*>(in), size, reinterpret_cast<uint8_t*>(hash));
			break;
		}
#endif
		sph_hamsi512_init(&hctx.hamsi);
		sph_hamsi512(&hctx.hamsi, in, size);
		sph_hamsi512_close(&hctx.hamsi, hash);
#endif
		break;
	case FUGUE:
#ifdef XMRIG_GHOSTRIDER_SIMD_X86
		if (hwSimd) {
			xmrig_fugue512_aesni(static_cast<const uint8_t*>(in), size, reinterpret_cast<uint8_t*>(hash));
			break;
		}
#elif defined(XMRIG_GHOSTRIDER_AES_ARM64)
		if (hwSimd) {
			xmrig_fugue512_arm(static_cast<const uint8_t*>(in), size, reinterpret_cast<uint8_t*>(hash));
			break;
		}
#endif
		sph_fugue512_init(&hctx.fugue);
		sph_fugue512(&hctx.fugue, in, size);
		sph_fugue512_close(&hctx.fugue, hash);
		break;
	case SHABAL:
		sph_shabal512_init(&hctx.shabal);
		sph_shabal512(&hctx.shabal, in, size);
		sph_shabal512_close(&hctx.shabal, hash);
		break;
	case WHIRLPOOL:
		sph_whirlpool_init(&hctx.whirlpool);
		sph_whirlpool(&hctx.whirlpool, in, size);
		sph_whirlpool_close(&hctx.whirlpool, hash);
		break;
	}
}

} // namespace

void flex_hash(const char* input, char* output, cryptonight_ctx** ctx) {
	static const FlexCnTable cnTable;
	alignas(64) uint32_t hash[64 / 4];
	FlexHashCtx hctx;

	const void* in = input;
	size_t size = 80;

	flex_keccak512_init(&hctx.keccak);
	flex_keccak512(&hctx.keccak, in, size);
	flex_keccak512_close(&hctx.keccak, hash);

	uint8_t selectedAlgoOutput[15] = { 0 };
	uint8_t selectedCNAlgoOutput[6] = { 0 };
	getAlgoString(hash, 64, selectedAlgoOutput, 14);
	getAlgoString(hash, 64, selectedCNAlgoOutput, 6);

	for (unsigned int stage = 0; stage < 3; ++stage) {
		for (unsigned int j = 0; j < 5; ++j) {
			runCoreHash(selectedAlgoOutput[stage * 5 + j], hctx, in, size, hash, cnTable.hwSimd);
			in = hash;
			size = 64;
		}
		const cn_hash_fun f = cnTable.fn1[selectedCNAlgoOutput[stage]];
		if (f) {
			f(reinterpret_cast<const uint8_t*>(in), size, reinterpret_cast<uint8_t*>(hash), ctx, 0);
		}
	}

	flex_keccak256_init(&hctx.keccak);
	flex_keccak256(&hctx.keccak, in, size);
	flex_keccak256_close(&hctx.keccak, hash);
	memcpy(output, hash, 32);
}

void flex_hash_octa(const uint8_t* input, size_t size, uint8_t* output, cryptonight_ctx** ctx) {
	static const FlexCnTable cnTable;
	constexpr unsigned int N = 8;

	uint8_t* saved_memory[N];
	for (unsigned int k = 0; k < N; ++k) {
		saved_memory[k] = ctx[k]->memory;
	}

	alignas(64) uint32_t hashes[N][16];
	uint8_t selectedAlgo[N][15] = {};
	uint8_t selectedCN[N][6] = {};
	FlexHashCtx hctx;

#ifdef XMRIG_GHOSTRIDER_AVX2
	if (cnTable.hwAvx2) {
		xmrig_flex_keccak512_x4_avx2(
			input + 0 * size, input + 1 * size, input + 2 * size, input + 3 * size, size,
			reinterpret_cast<uint8_t*>(hashes[0]), reinterpret_cast<uint8_t*>(hashes[1]),
			reinterpret_cast<uint8_t*>(hashes[2]), reinterpret_cast<uint8_t*>(hashes[3]));
		xmrig_flex_keccak512_x4_avx2(
			input + 4 * size, input + 5 * size, input + 6 * size, input + 7 * size, size,
			reinterpret_cast<uint8_t*>(hashes[4]), reinterpret_cast<uint8_t*>(hashes[5]),
			reinterpret_cast<uint8_t*>(hashes[6]), reinterpret_cast<uint8_t*>(hashes[7]));
		for (unsigned int k = 0; k < N; ++k) {
			getAlgoString(hashes[k], 64, selectedAlgo[k], 14);
			getAlgoString(hashes[k], 64, selectedCN[k], 6);
		}
	} else
#endif
	for (unsigned int k = 0; k < N; ++k) {
		flex_keccak512_init(&hctx.keccak);
		flex_keccak512(&hctx.keccak, input + k * size, size);
		flex_keccak512_close(&hctx.keccak, hashes[k]);
		getAlgoString(hashes[k], 64, selectedAlgo[k], 14);
		getAlgoString(hashes[k], 64, selectedCN[k], 6);
	}

	alignas(64) uint8_t batch_in[4 * 64];
	alignas(64) uint8_t batch_out[4 * 64];

	for (unsigned int stage = 0; stage < 3; ++stage) {
		// Run 5 core hashes per nonce
		for (unsigned int k = 0; k < N; ++k) {
			const void* in = (stage == 0) ? static_cast<const void*>(input + k * size) : static_cast<const void*>(hashes[k]);
			size_t in_size = (stage == 0) ? size : 64;
			for (unsigned int j = 0; j < 5; ++j) {
				runCoreHash(selectedAlgo[k][stage * 5 + j], hctx, in, in_size, hashes[k], cnTable.hwSimd);
				in = hashes[k];
				in_size = 64;
			}
		}

		// Bucket the 8 nonces by their CN variant for this stage so matching variants
		// execute together via AV_QUAD / AV_DOUBLE (unlocking multi-way ASM & VAES).
		uint8_t buckets[CN_HASH_FUNC_COUNT][N];
		unsigned int counts[CN_HASH_FUNC_COUNT] = {};
		for (unsigned int k = 0; k < N; ++k) {
			const uint8_t cn = selectedCN[k][stage];
			buckets[cn][counts[cn]++] = static_cast<uint8_t>(k);
		}

		for (unsigned int cn = 0; cn < CN_HASH_FUNC_COUNT; ++cn) {
			const unsigned int cnt = counts[cn];
			if (cnt == 0) {
				continue;
			}

			const uint32_t maxWay = kFlexMaxWay[cn];
			const size_t cnSize = kFlexCnSizes[cn];

			// Pack active scratchpads tightly inside ctx[0]'s 2 MB region to stay hot in L3
			uint8_t* p = saved_memory[0];
			for (unsigned int m = 0; m < maxWay; ++m) {
				ctx[m]->memory = p;
				p += cnSize;
			}

			// Note: Finalizer::Flex can write 32 bytes (blake256/groestl256, preserving bytes 32..63)
			// OR 64 bytes (skein512), so multi-way Flex uses a 64-byte output stride pre-seeded
			// with each lane's existing 64-byte state.
			unsigned int pos = 0;
			while (pos < cnt) {
				const unsigned int rem = cnt - pos;
				if (rem >= 4 && maxWay >= 4 && cnTable.fn4[cn]) {
					for (unsigned int m = 0; m < 4; ++m) {
						memcpy(batch_in + m * 64, hashes[buckets[cn][pos + m]], 64);
						memcpy(batch_out + m * 64, hashes[buckets[cn][pos + m]], 64);
					}
					cnTable.fn4[cn](batch_in, 64, batch_out, ctx, 0);
					for (unsigned int m = 0; m < 4; ++m) {
						memcpy(hashes[buckets[cn][pos + m]], batch_out + m * 64, 64);
					}
					pos += 4;
				}
				else if (rem >= 2 && maxWay >= 2 && cnTable.fn2[cn]) {
					for (unsigned int m = 0; m < 2; ++m) {
						memcpy(batch_in + m * 64, hashes[buckets[cn][pos + m]], 64);
						memcpy(batch_out + m * 64, hashes[buckets[cn][pos + m]], 64);
					}
					cnTable.fn2[cn](batch_in, 64, batch_out, ctx, 0);
					for (unsigned int m = 0; m < 2; ++m) {
						memcpy(hashes[buckets[cn][pos + m]], batch_out + m * 64, 64);
					}
					pos += 2;
				}
				else {
					const unsigned int idx = buckets[cn][pos];
					cnTable.fn1[cn](reinterpret_cast<const uint8_t*>(hashes[idx]), 64, reinterpret_cast<uint8_t*>(hashes[idx]), ctx, 0);
					pos += 1;
				}
			}
		}
	}

#ifdef XMRIG_GHOSTRIDER_AVX2
	if (cnTable.hwAvx2) {
		xmrig_flex_keccak256_x4_avx2(
			reinterpret_cast<const uint8_t*>(hashes[0]), reinterpret_cast<const uint8_t*>(hashes[1]),
			reinterpret_cast<const uint8_t*>(hashes[2]), reinterpret_cast<const uint8_t*>(hashes[3]), 64,
			output + 0 * 32, output + 1 * 32, output + 2 * 32, output + 3 * 32);
		xmrig_flex_keccak256_x4_avx2(
			reinterpret_cast<const uint8_t*>(hashes[4]), reinterpret_cast<const uint8_t*>(hashes[5]),
			reinterpret_cast<const uint8_t*>(hashes[6]), reinterpret_cast<const uint8_t*>(hashes[7]), 64,
			output + 4 * 32, output + 5 * 32, output + 6 * 32, output + 7 * 32);
	} else
#endif
	for (unsigned int k = 0; k < N; ++k) {
		flex_keccak256_init(&hctx.keccak);
		flex_keccak256(&hctx.keccak, hashes[k], 64);
		flex_keccak256_close(&hctx.keccak, hashes[k]);
		memcpy(output + k * 32, hashes[k], 32);
	}

	for (unsigned int k = 0; k < N; ++k) {
		ctx[k]->memory = saved_memory[k];
	}
}
