#pragma once

#include <stddef.h>
#include <stdint.h>

struct cryptonight_ctx;
void flex_hash(const char* input, char* output, cryptonight_ctx** ctx);
void flex_hash_octa(const uint8_t* input, size_t size, uint8_t* output, cryptonight_ctx** ctx);
