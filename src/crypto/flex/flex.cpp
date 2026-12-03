#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>

#include "crypto/cn/CnHash.h"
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
	cn_hash_fun fn[CN_HASH_FUNC_COUNT];

	FlexCnTable() {
		const CnHash::AlgoVariant av = Cpu::info()->hasAES() ? CnHash::AV_SINGLE : CnHash::AV_SINGLE_SOFT;
		fn[CNDark]       = CnHash::fn(Algorithm::CN_GR_0, av, Assembly::AUTO, CnHash::Finalizer::Flex);
		fn[CNDarklite]   = CnHash::fn(Algorithm::CN_GR_1, av, Assembly::AUTO, CnHash::Finalizer::Flex);
		fn[CNFast]       = CnHash::fn(Algorithm::CN_GR_2, av, Assembly::AUTO, CnHash::Finalizer::Flex);
		fn[CNLite]       = CnHash::fn(Algorithm::CN_GR_3, av, Assembly::AUTO, CnHash::Finalizer::Flex);
		fn[CNTurtle]     = CnHash::fn(Algorithm::CN_GR_4, av, Assembly::AUTO, CnHash::Finalizer::Flex);
		fn[CNTurtlelite] = CnHash::fn(Algorithm::CN_GR_5, av, Assembly::AUTO, CnHash::Finalizer::Flex);
	}
};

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

static inline void runCoreHash(uint8_t algo, FlexHashCtx& hctx, const void* in, size_t size, uint32_t* hash) {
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
		sph_luffa512_init(&hctx.luffa);
		sph_luffa512(&hctx.luffa, in, size);
		sph_luffa512_close(&hctx.luffa, hash);
		break;
	case CUBEHASH:
		sph_cubehash512_init(&hctx.cubehash);
		sph_cubehash512(&hctx.cubehash, in, size);
		sph_cubehash512_close(&hctx.cubehash, hash);
		break;
	case SHAVITE:
		sph_shavite512_init(&hctx.shavite);
		sph_shavite512(&hctx.shavite, in, size);
		sph_shavite512_close(&hctx.shavite, hash);
		break;
	case SIMD:
		sph_simd512_init(&hctx.simd);
		sph_simd512(&hctx.simd, in, size);
		sph_simd512_close(&hctx.simd, hash);
		break;
	case ECHO:
		sph_echo512_init(&hctx.echo);
		sph_echo512(&hctx.echo, in, size);
		sph_echo512_close(&hctx.echo, hash);
		break;
	case HAMSI:
		sph_hamsi512_init(&hctx.hamsi);
		sph_hamsi512(&hctx.hamsi, in, size);
		sph_hamsi512_close(&hctx.hamsi, hash);
		break;
	case FUGUE:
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
			runCoreHash(selectedAlgoOutput[stage * 5 + j], hctx, in, size, hash);
			in = hash;
			size = 64;
		}
		const cn_hash_fun f = cnTable.fn[selectedCNAlgoOutput[stage]];
		if (f) {
			f(reinterpret_cast<const uint8_t*>(in), size, reinterpret_cast<uint8_t*>(hash), ctx, 0);
		}
	}

	flex_keccak256_init(&hctx.keccak);
	flex_keccak256(&hctx.keccak, in, size);
	flex_keccak256_close(&hctx.keccak, hash);
	memcpy(output, hash, 32);
}
