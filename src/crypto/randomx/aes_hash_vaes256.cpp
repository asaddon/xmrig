/*
Copyright (c) 2018-2019, tevador <tevador@gmail.com>
Copyright (c) 2026 XMRig       <support@xmrig.com>

All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:
	* Redistributions of source code must retain the above copyright
	  notice, this list of conditions and the following disclaimer.
	* Redistributions in binary form must reproduce the above copyright
	  notice, this list of conditions and the following disclaimer in the
	  documentation and/or other materials provided with the distribution.
	* Neither the name of the copyright holder nor the
	  names of its contributors may be used to endorse or promote products
	  derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/

#include <cstddef>
#include <cstdint>
#include <immintrin.h>

#define REVERSE_4(A, B, C, D) D, C, B, A

alignas(32) static const uint32_t AES_HASH_1R_STATE_256[] = {
	REVERSE_4(0xd7983aad, 0xcc82db47, 0x9fa856de, 0x92b52c0d),
	REVERSE_4(0xace78057, 0xf59e125a, 0x15c7b798, 0x338d996e),
	REVERSE_4(0xe8a07ce4, 0x5079506b, 0xae62c7d0, 0x6a770017),
	REVERSE_4(0x7e994948, 0x79a10005, 0x07ad828d, 0x630a240c)
};

alignas(32) static const uint32_t AES_GEN_1R_KEY_256[] = {
	REVERSE_4(0xb4f44917, 0xdbb5552b, 0x62716609, 0x6daca553),
	REVERSE_4(0x0da1dc4e, 0x1725d378, 0x846a710d, 0x6d7caf07),
	REVERSE_4(0x3e20e345, 0xf4c0794f, 0x9f947ec6, 0x3f1262f1),
	REVERSE_4(0x49169154, 0x16314c88, 0xb1ba317c, 0x6aef8135)
};

alignas(32) static const uint32_t AES_HASH_1R_XKEY0_256[] = {
	REVERSE_4(0x06890201, 0x90dc56bf, 0x8b24949f, 0xf6fa8389),
	REVERSE_4(0x06890201, 0x90dc56bf, 0x8b24949f, 0xf6fa8389)
};

alignas(32) static const uint32_t AES_HASH_1R_XKEY1_256[] = {
	REVERSE_4(0xed18f99b, 0xee1043c6, 0x51f4e03c, 0x61b263d1),
	REVERSE_4(0xed18f99b, 0xee1043c6, 0x51f4e03c, 0x61b263d1)
};

void hashAndFillAes1Rx4_VAES256(void *scratchpad, size_t scratchpadSize, void *hash, void *fill_state)
{
	uint8_t *scratchpadPtr = reinterpret_cast<uint8_t *>(scratchpad);
	const uint8_t *scratchpadEnd = scratchpadPtr + scratchpadSize;

	const __m256i fill_key01 = _mm256_load_si256(reinterpret_cast<const __m256i *>(AES_GEN_1R_KEY_256));
	const __m256i fill_key23 = _mm256_load_si256(reinterpret_cast<const __m256i *>(AES_GEN_1R_KEY_256 + 8));

	const __m256i init_hash01 = _mm256_load_si256(reinterpret_cast<const __m256i *>(AES_HASH_1R_STATE_256));
	const __m256i init_hash23 = _mm256_load_si256(reinterpret_cast<const __m256i *>(AES_HASH_1R_STATE_256 + 8));

	const __m256i init_fill01 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(fill_state));
	const __m256i init_fill23 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(fill_state) + 1);

	// Pack AESENC lanes together and AESDEC lanes together (0xF0 selects high 128-bit lane from b):
	// enc01 = { hash_state0, fill_state1 }, dec01 = { fill_state0, hash_state1 }
	// enc23 = { hash_state2, fill_state3 }, dec23 = { fill_state2, hash_state3 }
	__m256i enc01 = _mm256_blend_epi32(init_hash01, init_fill01, 0xF0);
	__m256i dec01 = _mm256_blend_epi32(init_fill01, init_hash01, 0xF0);
	__m256i enc23 = _mm256_blend_epi32(init_hash23, init_fill23, 0xF0);
	__m256i dec23 = _mm256_blend_epi32(init_fill23, init_hash23, 0xF0);

	constexpr size_t PREFETCH_DISTANCE = 7168;
	const size_t prefetchDist = (scratchpadSize > PREFETCH_DISTANCE) ? PREFETCH_DISTANCE : 0;

	const uint8_t *prefetchPtr = scratchpadPtr + prefetchDist;
	scratchpadEnd -= prefetchDist;

	for (const uint8_t *p = scratchpadPtr; p < prefetchPtr; p += 256) {
		_mm_prefetch(reinterpret_cast<const char *>(p +   0), _MM_HINT_T0);
		_mm_prefetch(reinterpret_cast<const char *>(p +  64), _MM_HINT_T0);
		_mm_prefetch(reinterpret_cast<const char *>(p + 128), _MM_HINT_T0);
		_mm_prefetch(reinterpret_cast<const char *>(p + 192), _MM_HINT_T0);
	}

	const int passes = prefetchDist ? 2 : 1;
	for (int i = 0; i < passes; ++i) {
		while (scratchpadPtr < scratchpadEnd) {
			const __m256i s01 = _mm256_load_si256(reinterpret_cast<const __m256i *>(scratchpadPtr));
			const __m256i s23 = _mm256_load_si256(reinterpret_cast<const __m256i *>(scratchpadPtr + 32));

			enc01 = _mm256_aesenc_epi128(enc01, _mm256_blend_epi32(s01, fill_key01, 0xF0));
			dec01 = _mm256_aesdec_epi128(dec01, _mm256_blend_epi32(fill_key01, s01, 0xF0));
			enc23 = _mm256_aesenc_epi128(enc23, _mm256_blend_epi32(s23, fill_key23, 0xF0));
			dec23 = _mm256_aesdec_epi128(dec23, _mm256_blend_epi32(fill_key23, s23, 0xF0));

			_mm256_store_si256(reinterpret_cast<__m256i *>(scratchpadPtr),      _mm256_blend_epi32(dec01, enc01, 0xF0));
			_mm256_store_si256(reinterpret_cast<__m256i *>(scratchpadPtr + 32), _mm256_blend_epi32(dec23, enc23, 0xF0));

			_mm_prefetch(reinterpret_cast<const char *>(prefetchPtr), _MM_HINT_T0);

			scratchpadPtr += 64;
			prefetchPtr += 64;
		}
		prefetchPtr = reinterpret_cast<const uint8_t *>(scratchpad);
		scratchpadEnd += prefetchDist;
	}

	_mm256_storeu_si256(reinterpret_cast<__m256i *>(fill_state),     _mm256_blend_epi32(dec01, enc01, 0xF0));
	_mm256_storeu_si256(reinterpret_cast<__m256i *>(fill_state) + 1, _mm256_blend_epi32(dec23, enc23, 0xF0));

	// Two extra rounds to achieve full diffusion
	const __m256i xkey0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(AES_HASH_1R_XKEY0_256));
	const __m256i xkey1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(AES_HASH_1R_XKEY1_256));

	enc01 = _mm256_aesenc_epi128(enc01, xkey0);
	dec01 = _mm256_aesdec_epi128(dec01, xkey0);
	enc23 = _mm256_aesenc_epi128(enc23, xkey0);
	dec23 = _mm256_aesdec_epi128(dec23, xkey0);

	enc01 = _mm256_aesenc_epi128(enc01, xkey1);
	dec01 = _mm256_aesdec_epi128(dec01, xkey1);
	enc23 = _mm256_aesenc_epi128(enc23, xkey1);
	dec23 = _mm256_aesdec_epi128(dec23, xkey1);

	// Output hash
	_mm256_storeu_si256(reinterpret_cast<__m256i *>(hash),     _mm256_blend_epi32(enc01, dec01, 0xF0));
	_mm256_storeu_si256(reinterpret_cast<__m256i *>(hash) + 1, _mm256_blend_epi32(enc23, dec23, 0xF0));

	_mm256_zeroupper();
}

void fillAes4Rx4_VAES256(const void *state, size_t outputSize, void *buffer, const void *keys, const void *instMask)
{
	uint8_t *outptr = reinterpret_cast<uint8_t *>(buffer);
	const uint8_t *outputEnd = outptr + outputSize;

	const __m128i *k128 = reinterpret_cast<const __m128i *>(keys);
	const __m256i k04 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128(k128 + 0)), _mm_loadu_si128(k128 + 4), 1);
	const __m256i k15 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128(k128 + 1)), _mm_loadu_si128(k128 + 5), 1);
	const __m256i k26 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128(k128 + 2)), _mm_loadu_si128(k128 + 6), 1);
	const __m256i k37 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128(k128 + 3)), _mm_loadu_si128(k128 + 7), 1);

	const __m128i *s128 = reinterpret_cast<const __m128i *>(state);
	__m256i dec02 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128(s128 + 0)), _mm_loadu_si128(s128 + 2), 1);
	__m256i enc13 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128(s128 + 1)), _mm_loadu_si128(s128 + 3), 1);

#define VAES256_FILL4_ROUND do { \
	dec02 = _mm256_aesdec_epi128(dec02, k04); \
	enc13 = _mm256_aesenc_epi128(enc13, k04); \
	dec02 = _mm256_aesdec_epi128(dec02, k15); \
	enc13 = _mm256_aesenc_epi128(enc13, k15); \
	dec02 = _mm256_aesdec_epi128(dec02, k26); \
	enc13 = _mm256_aesenc_epi128(enc13, k26); \
	dec02 = _mm256_aesdec_epi128(dec02, k37); \
	enc13 = _mm256_aesenc_epi128(enc13, k37); \
} while (0)

	for (int i = 0; i < 2; ++i, outptr += 64) {
		VAES256_FILL4_ROUND;
		_mm256_storeu_si256(reinterpret_cast<__m256i *>(outptr),      _mm256_permute2x128_si256(dec02, enc13, 0x20));
		_mm256_storeu_si256(reinterpret_cast<__m256i *>(outptr + 32), _mm256_permute2x128_si256(dec02, enc13, 0x31));
	}

	const __m256i mask = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(instMask)));

	while (outptr < outputEnd) {
		VAES256_FILL4_ROUND;
		_mm256_storeu_si256(reinterpret_cast<__m256i *>(outptr),      _mm256_and_si256(_mm256_permute2x128_si256(dec02, enc13, 0x20), mask));
		_mm256_storeu_si256(reinterpret_cast<__m256i *>(outptr + 32), _mm256_and_si256(_mm256_permute2x128_si256(dec02, enc13, 0x31), mask));
		outptr += 64;
	}

#undef VAES256_FILL4_ROUND
	_mm256_zeroupper();
}

void hashAes1Rx4_VAES256(const void *input, size_t inputSize, void *hash)
{
	const uint8_t *inptr = reinterpret_cast<const uint8_t *>(input);
	const uint8_t *inputEnd = inptr + inputSize;

	const __m256i init01 = _mm256_load_si256(reinterpret_cast<const __m256i *>(AES_HASH_1R_STATE_256));
	const __m256i init23 = _mm256_load_si256(reinterpret_cast<const __m256i *>(AES_HASH_1R_STATE_256 + 8));

	__m256i enc02 = _mm256_permute2x128_si256(init01, init23, 0x20);
	__m256i dec13 = _mm256_permute2x128_si256(init01, init23, 0x31);

	while (inptr < inputEnd) {
		const __m256i s01 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(inptr));
		const __m256i s23 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(inptr + 32));
		enc02 = _mm256_aesenc_epi128(enc02, _mm256_permute2x128_si256(s01, s23, 0x20));
		dec13 = _mm256_aesdec_epi128(dec13, _mm256_permute2x128_si256(s01, s23, 0x31));
		inptr += 64;
	}

	const __m256i xkey0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(AES_HASH_1R_XKEY0_256));
	const __m256i xkey1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(AES_HASH_1R_XKEY1_256));

	enc02 = _mm256_aesenc_epi128(enc02, xkey0);
	dec13 = _mm256_aesdec_epi128(dec13, xkey0);
	enc02 = _mm256_aesenc_epi128(enc02, xkey1);
	dec13 = _mm256_aesdec_epi128(dec13, xkey1);

	_mm256_storeu_si256(reinterpret_cast<__m256i *>(hash),     _mm256_permute2x128_si256(enc02, dec13, 0x20));
	_mm256_storeu_si256(reinterpret_cast<__m256i *>(hash) + 1, _mm256_permute2x128_si256(enc02, dec13, 0x31));

	_mm256_zeroupper();
}

void fillAes1Rx4_VAES256(void *state, size_t outputSize, void *buffer)
{
	uint8_t *outptr = reinterpret_cast<uint8_t *>(buffer);
	const uint8_t *outputEnd = outptr + outputSize;

	const __m256i k01 = _mm256_load_si256(reinterpret_cast<const __m256i *>(AES_GEN_1R_KEY_256));
	const __m256i k23 = _mm256_load_si256(reinterpret_cast<const __m256i *>(AES_GEN_1R_KEY_256 + 8));
	const __m256i k02 = _mm256_permute2x128_si256(k01, k23, 0x20);
	const __m256i k13 = _mm256_permute2x128_si256(k01, k23, 0x31);

	const __m256i s01 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(state));
	const __m256i s23 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(state) + 1);
	__m256i dec02 = _mm256_permute2x128_si256(s01, s23, 0x20);
	__m256i enc13 = _mm256_permute2x128_si256(s01, s23, 0x31);

	while (outptr < outputEnd) {
		dec02 = _mm256_aesdec_epi128(dec02, k02);
		enc13 = _mm256_aesenc_epi128(enc13, k13);
		_mm256_storeu_si256(reinterpret_cast<__m256i *>(outptr),      _mm256_permute2x128_si256(dec02, enc13, 0x20));
		_mm256_storeu_si256(reinterpret_cast<__m256i *>(outptr + 32), _mm256_permute2x128_si256(dec02, enc13, 0x31));
		outptr += 64;
	}

	_mm256_storeu_si256(reinterpret_cast<__m256i *>(state),     _mm256_permute2x128_si256(dec02, enc13, 0x20));
	_mm256_storeu_si256(reinterpret_cast<__m256i *>(state) + 1, _mm256_permute2x128_si256(dec02, enc13, 0x31));

	_mm256_zeroupper();
}
