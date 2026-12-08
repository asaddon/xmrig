#include "argon2-neon.h"

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#include <string.h>

static inline uint64x2_t ror64_32(uint64x2_t x)
{
    return vreinterpretq_u64_u32(vrev64q_u32(vreinterpretq_u32_u64(x)));
}

static inline uint64x2_t ror64_24(uint64x2_t x)
{
    return vsriq_n_u64(vshlq_n_u64(x, 40), x, 24);
}

static inline uint64x2_t ror64_16(uint64x2_t x)
{
    return vsriq_n_u64(vshlq_n_u64(x, 48), x, 16);
}

static inline uint64x2_t ror64_63(uint64x2_t x)
{
    return vsriq_n_u64(vshlq_n_u64(x, 1), x, 63);
}

static inline uint64x2_t f_neon(uint64x2_t x, uint64x2_t y)
{
    uint64x2_t z = vmull_u32(vmovn_u64(x), vmovn_u64(y));
    return vaddq_u64(vaddq_u64(x, y), vaddq_u64(z, z));
}

#define G1(A0, B0, C0, D0, A1, B1, C1, D1) \
    do { \
        A0 = f_neon(A0, B0); \
        A1 = f_neon(A1, B1); \
\
        D0 = veorq_u64(D0, A0); \
        D1 = veorq_u64(D1, A1); \
\
        D0 = ror64_32(D0); \
        D1 = ror64_32(D1); \
\
        C0 = f_neon(C0, D0); \
        C1 = f_neon(C1, D1); \
\
        B0 = veorq_u64(B0, C0); \
        B1 = veorq_u64(B1, C1); \
\
        B0 = ror64_24(B0); \
        B1 = ror64_24(B1); \
    } while ((void)0, 0)

#define G2(A0, B0, C0, D0, A1, B1, C1, D1) \
    do { \
        A0 = f_neon(A0, B0); \
        A1 = f_neon(A1, B1); \
\
        D0 = veorq_u64(D0, A0); \
        D1 = veorq_u64(D1, A1); \
\
        D0 = ror64_16(D0); \
        D1 = ror64_16(D1); \
\
        C0 = f_neon(C0, D0); \
        C1 = f_neon(C1, D1); \
\
        B0 = veorq_u64(B0, C0); \
        B1 = veorq_u64(B1, C1); \
\
        B0 = ror64_63(B0); \
        B1 = ror64_63(B1); \
    } while ((void)0, 0)

#define DIAGONALIZE(A0, B0, C0, D0, A1, B1, C1, D1) \
    do { \
        uint64x2_t t0 = D0; \
        uint64x2_t t1 = B0; \
        D0 = vextq_u64(D1, t0, 1); \
        D1 = vextq_u64(t0, D1, 1); \
        B0 = vextq_u64(t1, B1, 1); \
        B1 = vextq_u64(B1, t1, 1); \
    } while ((void)0, 0)

#define UNDIAGONALIZE(A0, B0, C0, D0, A1, B1, C1, D1) \
    do { \
        uint64x2_t t0 = B0; \
        uint64x2_t t1 = D0; \
        B0 = vextq_u64(B1, t0, 1); \
        B1 = vextq_u64(t0, B1, 1); \
        D0 = vextq_u64(t1, D1, 1); \
        D1 = vextq_u64(D1, t1, 1); \
    } while ((void)0, 0)

#define BLAKE2_ROUND(A0, A1, B0, B1, C0, C1, D0, D1) \
    do { \
        G1(A0, B0, C0, D0, A1, B1, C1, D1); \
        G2(A0, B0, C0, D0, A1, B1, C1, D1); \
\
        DIAGONALIZE(A0, B0, C0, D0, A1, B1, C1, D1); \
\
        G1(A0, B0, C1, D0, A1, B1, C0, D1); \
        G2(A0, B0, C1, D0, A1, B1, C0, D1); \
\
        UNDIAGONALIZE(A0, B0, C0, D0, A1, B1, C1, D1); \
    } while ((void)0, 0)

static void fill_block_neon(uint64x2_t *s, const block *ref_block, block *next_block,
                            int with_xor)
{
    uint64x2_t block_XY[ARGON2_OWORDS_IN_BLOCK];
    unsigned int i;

    if (with_xor) {
        for (i = 0; i < ARGON2_OWORDS_IN_BLOCK; i++) {
            s[i] = veorq_u64(s[i], vld1q_u64(ref_block->v + 2 * i));
            block_XY[i] = veorq_u64(s[i], vld1q_u64(next_block->v + 2 * i));
        }
    } else {
        for (i = 0; i < ARGON2_OWORDS_IN_BLOCK; i++) {
            block_XY[i] = s[i] = veorq_u64(s[i], vld1q_u64(ref_block->v + 2 * i));
        }
    }

    for (i = 0; i < 8; ++i) {
        BLAKE2_ROUND(
            s[8 * i + 0], s[8 * i + 1], s[8 * i + 2], s[8 * i + 3],
            s[8 * i + 4], s[8 * i + 5], s[8 * i + 6], s[8 * i + 7]);
    }

    for (i = 0; i < 8; ++i) {
        BLAKE2_ROUND(
            s[8 * 0 + i], s[8 * 1 + i], s[8 * 2 + i], s[8 * 3 + i],
            s[8 * 4 + i], s[8 * 5 + i], s[8 * 6 + i], s[8 * 7 + i]);
    }

    for (i = 0; i < ARGON2_OWORDS_IN_BLOCK; i++) {
        s[i] = veorq_u64(s[i], block_XY[i]);
        vst1q_u64(next_block->v + 2 * i, s[i]);
    }
}

static void next_addresses_neon(block *address_block, block *input_block)
{
    uint64x2_t zero_block[ARGON2_OWORDS_IN_BLOCK];
    uint64x2_t zero2_block[ARGON2_OWORDS_IN_BLOCK];

    memset(zero_block, 0, sizeof(zero_block));
    memset(zero2_block, 0, sizeof(zero2_block));

    input_block->v[6]++;

    fill_block_neon(zero_block, input_block, address_block, 0);
    fill_block_neon(zero2_block, address_block, address_block, 0);
}

void xmrig_ar2_fill_segment_neon(const argon2_instance_t *instance,
                                 argon2_position_t position)
{
    block *ref_block = NULL, *curr_block = NULL;
    block address_block, input_block;
    uint64_t pseudo_rand, ref_index, ref_lane;
    uint32_t prev_offset, curr_offset;
    uint32_t starting_index, i;
    uint64x2_t state[ARGON2_OWORDS_IN_BLOCK];
    int data_independent_addressing;

    if (instance == NULL) {
        return;
    }

    data_independent_addressing = (instance->type == Argon2_i) ||
            (instance->type == Argon2_id && (position.pass == 0) &&
             (position.slice < ARGON2_SYNC_POINTS / 2));

    if (data_independent_addressing) {
        init_block_value(&input_block, 0);

        input_block.v[0] = position.pass;
        input_block.v[1] = position.lane;
        input_block.v[2] = position.slice;
        input_block.v[3] = instance->memory_blocks;
        input_block.v[4] = instance->passes;
        input_block.v[5] = instance->type;
    }

    starting_index = 0;

    if ((0 == position.pass) && (0 == position.slice)) {
        starting_index = 2;

        if (data_independent_addressing) {
            next_addresses_neon(&address_block, &input_block);
        }
    }

    curr_offset = position.lane * instance->lane_length +
                  position.slice * instance->segment_length + starting_index;

    if (0 == curr_offset % instance->lane_length) {
        prev_offset = curr_offset + instance->lane_length - 1;
    } else {
        prev_offset = curr_offset - 1;
    }

    memcpy(state, ((instance->memory + prev_offset)->v), ARGON2_BLOCK_SIZE);

    for (i = starting_index; i < instance->segment_length;
         ++i, ++curr_offset, ++prev_offset) {
        if (curr_offset % instance->lane_length == 1) {
            prev_offset = curr_offset - 1;
        }

        if (data_independent_addressing) {
            if (i % ARGON2_ADDRESSES_IN_BLOCK == 0) {
                next_addresses_neon(&address_block, &input_block);
            }
            pseudo_rand = address_block.v[i % ARGON2_ADDRESSES_IN_BLOCK];
        } else {
            pseudo_rand = instance->memory[prev_offset].v[0];
        }

        ref_lane = ((pseudo_rand >> 32)) % instance->lanes;

        if ((position.pass == 0) && (position.slice == 0)) {
            ref_lane = position.lane;
        }

        position.index = i;
        ref_index = xmrig_ar2_index_alpha(instance, &position, pseudo_rand & 0xFFFFFFFF, ref_lane == position.lane);

        ref_block = instance->memory + instance->lane_length * ref_lane + ref_index;
        curr_block = instance->memory + curr_offset;

        if (0 == position.pass || ARGON2_VERSION_10 == instance->version) {
            fill_block_neon(state, ref_block, curr_block, 0);
        } else {
            fill_block_neon(state, ref_block, curr_block, 1);
        }
    }
}

int xmrig_ar2_check_neon(void)
{
    return 1;
}

#else

void xmrig_ar2_fill_segment_neon(const argon2_instance_t *instance, argon2_position_t position)
{
    (void)instance;
    (void)position;
}

int xmrig_ar2_check_neon(void)
{
    return 0;
}

#endif
