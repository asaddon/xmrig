cmake_minimum_required(VERSION 3.10)
project(GhostRider)

set(HEADERS
    sph_types.h
    sph_blake.h
    sph_bmw.h
    sph_cubehash.h
    sph_echo.h
    sph_fugue.h
    sph_groestl.h
    sph_hamsi.h
    sph_jh.h
    sph_keccak.h
    sph_luffa.h
    sph_sha2.h
    sph_shabal.h
    sph_shavite.h
    sph_simd.h
    sph_skein.h
    sph_whirlpool.h
    sph_simd_x86.h
    sph_simd_avx2.h
    sph_simd_vaes.h
    sph_simd_avx512.h
    sph_simd_arm.h
    sph_hamsi_t4.h
    ghostrider.h
)

set(SOURCES
    sph_blake.c
    sph_bmw.c
    sph_cubehash.c
    sph_echo.c
    sph_fugue.c
    sph_groestl.c
    sph_hamsi.c
    sph_jh.c
    sph_keccak.c
    sph_luffa.c
    sph_shabal.c
    sph_shavite.c
    sph_simd.c
    sph_sha2.c
    sph_skein.c
    sph_whirlpool.c
    sph_simd_x86.c
    sph_simd_avx2.c
    sph_simd_vaes.c
    sph_simd_avx512.c
    sph_simd_arm.c
    ghostrider.cpp
)

if (CMAKE_C_COMPILER_ID MATCHES MSVC)
    set_source_files_properties(sph_blake.c PROPERTIES COMPILE_FLAGS_RELEASE "/O1 /Oi /Os")
    set_source_files_properties(sph_bmw.c PROPERTIES COMPILE_FLAGS_RELEASE "/O1 /Oi /Os")
    set_source_files_properties(sph_cubehash.c PROPERTIES COMPILE_FLAGS_RELEASE "/O1 /Oi /Os")
    set_source_files_properties(sph_echo.c PROPERTIES COMPILE_FLAGS_RELEASE "/O1 /Oi /Os")
    set_source_files_properties(sph_fugue.c PROPERTIES COMPILE_FLAGS_RELEASE "/O1 /Oi /Os")
    set_source_files_properties(sph_groestl.c PROPERTIES COMPILE_FLAGS_RELEASE "/O1 /Oi /Os")
    set_source_files_properties(sph_hamsi.c PROPERTIES COMPILE_FLAGS_RELEASE "/O1 /Oi /Os")
    set_source_files_properties(sph_jh.c PROPERTIES COMPILE_FLAGS_RELEASE "/O1 /Oi /Os")
    set_source_files_properties(sph_keccak.c PROPERTIES COMPILE_FLAGS_RELEASE "/O1 /Oi /Os")
    set_source_files_properties(sph_luffa.c PROPERTIES COMPILE_FLAGS_RELEASE "/O1 /Oi /Os")
    set_source_files_properties(sph_shabal.c PROPERTIES COMPILE_FLAGS_RELEASE "/O1 /Oi /Os")
    set_source_files_properties(sph_shavite.c PROPERTIES COMPILE_FLAGS_RELEASE "/O1 /Oi /Os")
    set_source_files_properties(sph_simd.c PROPERTIES COMPILE_FLAGS_RELEASE "/O1 /Oi /Os")
    set_source_files_properties(sph_sha2.c PROPERTIES COMPILE_FLAGS_RELEASE "/O1 /Oi /Os")
    set_source_files_properties(sph_skein.c PROPERTIES COMPILE_FLAGS_RELEASE "/O1 /Oi /Os")
    set_source_files_properties(sph_whirlpool.c PROPERTIES COMPILE_FLAGS_RELEASE "/O1 /Oi /Os")
    set_source_files_properties(sph_simd_x86.c PROPERTIES COMPILE_FLAGS_RELEASE "/O2")
    if (NOT XMRIG_ARM AND NOT XMRIG_RISCV)
        set_source_files_properties(sph_simd_avx2.c PROPERTIES COMPILE_FLAGS "/arch:AVX2")
        if (WITH_VAES AND CMAKE_SIZEOF_VOID_P EQUAL 8)
            set_source_files_properties(sph_simd_vaes.c PROPERTIES COMPILE_FLAGS "/arch:AVX2")
            set_source_files_properties(sph_simd_avx512.c PROPERTIES COMPILE_FLAGS "/arch:AVX512")
        endif()
    endif()
    set_source_files_properties(sph_simd_arm.c PROPERTIES COMPILE_FLAGS_RELEASE "/O2")
elseif (CMAKE_C_COMPILER_ID MATCHES GNU OR CMAKE_C_COMPILER_ID MATCHES Clang)
    set_source_files_properties(sph_blake.c PROPERTIES COMPILE_FLAGS "-O3")
    set_source_files_properties(sph_bmw.c PROPERTIES COMPILE_FLAGS "-O3")
    set_source_files_properties(sph_cubehash.c PROPERTIES COMPILE_FLAGS "-Os")
    set_source_files_properties(sph_echo.c PROPERTIES COMPILE_FLAGS "-Os")
    set_source_files_properties(sph_fugue.c PROPERTIES COMPILE_FLAGS "-Os")
    set_source_files_properties(sph_groestl.c PROPERTIES COMPILE_FLAGS "-Os")
    set_source_files_properties(sph_hamsi.c PROPERTIES COMPILE_FLAGS "-O3")
    set_source_files_properties(sph_jh.c PROPERTIES COMPILE_FLAGS "-O3 -fno-tree-vrp")
    set_source_files_properties(sph_keccak.c PROPERTIES COMPILE_FLAGS "-O3")
    set_source_files_properties(sph_luffa.c PROPERTIES COMPILE_FLAGS "-O3 -Wno-unused-const-variable")
    set_source_files_properties(sph_shabal.c PROPERTIES COMPILE_FLAGS "-O3")
    set_source_files_properties(sph_shavite.c PROPERTIES COMPILE_FLAGS "-Os")
    set_source_files_properties(sph_simd.c PROPERTIES COMPILE_FLAGS "-Os")
    set_source_files_properties(sph_sha2.c PROPERTIES COMPILE_FLAGS "-Os")
    set_source_files_properties(sph_skein.c PROPERTIES COMPILE_FLAGS "-O3")
    set_source_files_properties(sph_whirlpool.c PROPERTIES COMPILE_FLAGS "-Os")
    if (NOT XMRIG_ARM AND NOT XMRIG_RISCV)
        set_source_files_properties(sph_simd_x86.c PROPERTIES COMPILE_FLAGS "-O3 -maes -mssse3")
        set_source_files_properties(sph_simd_avx2.c PROPERTIES COMPILE_FLAGS "-O3 -mavx2")
        if (WITH_VAES AND CMAKE_SIZEOF_VOID_P EQUAL 8)
            set_source_files_properties(sph_simd_vaes.c PROPERTIES COMPILE_FLAGS "-O3 -mavx2 -mvaes")
            set_source_files_properties(sph_simd_avx512.c PROPERTIES COMPILE_FLAGS "-O3 -mavx512f -mavx512bw -mavx512dq -mavx512vl -mvaes")
        else()
            set_source_files_properties(sph_simd_vaes.c PROPERTIES COMPILE_FLAGS "-O3")
            set_source_files_properties(sph_simd_avx512.c PROPERTIES COMPILE_FLAGS "-O3")
        endif()
        set_source_files_properties(sph_simd_arm.c PROPERTIES COMPILE_FLAGS "-O3")
    else()
        set_source_files_properties(sph_simd_x86.c PROPERTIES COMPILE_FLAGS "-O3")
        set_source_files_properties(sph_simd_avx2.c PROPERTIES COMPILE_FLAGS "-O3")
        set_source_files_properties(sph_simd_vaes.c PROPERTIES COMPILE_FLAGS "-O3")
        set_source_files_properties(sph_simd_avx512.c PROPERTIES COMPILE_FLAGS "-O3")
        set_source_files_properties(sph_simd_arm.c PROPERTIES COMPILE_FLAGS "-O3")
    endif()
endif()

include_directories(.)
include_directories(../..)
include_directories(${UV_INCLUDE_DIR})

add_library(ghostrider STATIC ${HEADERS} ${SOURCES})
