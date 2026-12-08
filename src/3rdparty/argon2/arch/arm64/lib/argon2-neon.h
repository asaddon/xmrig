#ifndef ARGON2_NEON_H
#define ARGON2_NEON_H

#include "core.h"

void xmrig_ar2_fill_segment_neon(const argon2_instance_t *instance, argon2_position_t position);
int xmrig_ar2_check_neon(void);

#endif /* ARGON2_NEON_H */
