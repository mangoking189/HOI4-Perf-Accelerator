cmake_minimum_required(VERSION 3.22)
project(HOI4PerfAccelerator LANGUAGES C CXX)

# Enforce static CRT (/MT) across every target and third-party subproject
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")
if(POLICY CMP0091)
    cmake_policy(SET CMP0091 NEW)
endif()

set(OUT_DIR "\${CMAKE_SOURCE_DIR}/src/build")
set(PDX_PGO_MODE "OFF" CACHE STRING "Optional MSVC PGO mode: OFF|GEN|USE")
set_property(CACHE PDX_PGO_MODE PROPERTY STRINGS OFF GEN USE)
set(PDX_LTCG_MODE "ON" CACHE STRING "Enable Release interprocedural optimization/LTCG: ON|OFF")
set_property(CACHE PDX_LTCG_MODE PROPERTY STRINGS ON OFF)

# Enable whole-program optimization before adding SDK/third-party subdirectories.
# This lets MSVC optimize across the plugin and its statically linked dependencies,
# rather than only within individual .cpp files. PGO's /LTCG:PGI|PGO mode takes
# precedence when explicitly requested.
if(MSVC)
    string(TOUPPER "\${PDX_PGO_MODE}" _PDX_PGO_MODE_UP)
    string(TOUPPER "\${PDX_LTCG_MODE}" _PDX_LTCG_MODE_UP)
    if(NOT _PDX_PGO_MODE_UP IN_LIST _PDX_VALID_PGO_MODES)
        set(_PDX_VALID_PGO_MODES OFF GEN USE)
    endif()
    if(NOT _PDX_PGO_MODE_UP IN_LIST _PDX_VALID_PGO_MODES)
        message(FATAL_ERROR "PDX_PGO_MODE must be OFF, GEN, or USE (got '\${PDX_PGO_MODE}')")
    endif()
    if(NOT _PDX_LTCG_MODE_UP STREQUAL "ON" AND NOT _PDX_LTCG_MODE_UP STREQUAL "OFF")
        message(FATAL_ERROR "PDX_LTCG_MODE must be ON or OFF (got '\${PDX_LTCG_MODE}')")
    endif()

    if(_PDX_PGO_MODE_UP STREQUAL "OFF" AND _PDX_LTCG_MODE_UP STREQUAL "ON")
        include(CheckIPOSupported)
        check_ipo_supported(RESULT _PDX_IPO_SUPPORTED OUTPUT _PDX_IPO_ERROR LANGUAGES C CXX)
        if(_PDX_IPO_SUPPORTED)
            set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
            message(STATUS "[HOI4 Perf] Release LTCG enabled for plugin, SDKs, and static dependencies")
        else()
            message(WARNING "[HOI4 Perf] Release LTCG unavailable; continuing without IPO: \${_PDX_IPO_ERROR}")
        endif()
    elseif(_PDX_PGO_MODE_UP STREQUAL "OFF")
        message(STATUS "[HOI4 Perf] Release LTCG disabled by PDX_LTCG_MODE=OFF")
    endif()
endif()

# Shared baseline x86-64 C++20 compiler flags (NEVER add /arch:AVX2 or /fp:fast here!)
add_library(perf_baseline_opts INTERFACE)
target_compile_features(perf_baseline_opts INTERFACE cxx_std_20)
target_compile_options(perf_baseline_opts INTERFACE
    /nologo /O2 /Oi /Gy /Gw /Zc:inline /W4 /wd4324 /utf-8 /EHsc /fp:precise
)

# ==============================================================================
# Core SDK Submodules (GPL-3.0): algo_core, sig_engine, engine_core, clausewitz_kit
# Uses local sdk/ if present, otherwise reuses shared sibling SDK checkout.
# ==============================================================================
if(EXISTS "\${CMAKE_SOURCE_DIR}/sdk/algo_core/CMakeLists.txt")
    set(_DEFAULT_SDK_ROOT "\${CMAKE_SOURCE_DIR}/sdk")
elseif(EXISTS "\${CMAKE_SOURCE_DIR}/../../sdk/algo_core/CMakeLists.txt")
    set(_DEFAULT_SDK_ROOT "\${CMAKE_SOURCE_DIR}/../../sdk")
else()
    set(_DEFAULT_SDK_ROOT "\${CMAKE_SOURCE_DIR}/../EU4-Perf-Accelerator/sdk")
endif()
if(EXISTS "\${CMAKE_SOURCE_DIR}/src/third_party/mimalloc/src/static.c")
    set(_DEFAULT_TP_ROOT  "\${CMAKE_SOURCE_DIR}/src/third_party")
elseif(EXISTS "\${CMAKE_SOURCE_DIR}/../../third_party/mimalloc/src/static.c")
    set(_DEFAULT_TP_ROOT  "\${CMAKE_SOURCE_DIR}/../../third_party")
else()
    set(_DEFAULT_TP_ROOT  "\${CMAKE_SOURCE_DIR}/../EU4-Perf-Accelerator/src/third_party")
endif()

set(ALGO_CORE_DIR      "\${_DEFAULT_SDK_ROOT}/algo_core"      CACHE PATH "" FORCE)
set(SIG_ENGINE_DIR     "\${_DEFAULT_SDK_ROOT}/sig_engine"     CACHE PATH "" FORCE)
set(ENGINE_CORE_DIR    "\${_DEFAULT_SDK_ROOT}/engine_core"    CACHE PATH "" FORCE)
set(CLAUSEWITZ_KIT_DIR "\${_DEFAULT_SDK_ROOT}/clausewitz_kit" CACHE PATH "" FORCE)
set(THIRD_PARTY_DIR    "\${_DEFAULT_TP_ROOT}"                 CACHE PATH "" FORCE)

add_subdirectory("\${ALGO_CORE_DIR}"      "\${CMAKE_BINARY_DIR}/algo_core")
add_subdirectory("\${SIG_ENGINE_DIR}"     "\${CMAKE_BINARY_DIR}/sig_engine")
add_subdirectory("\${ENGINE_CORE_DIR}"    "\${CMAKE_BINARY_DIR}/engine_core")
add_subdirectory("\${CLAUSEWITZ_KIT_DIR}" "\${CMAKE_BINARY_DIR}/clausewitz_kit")

# ==============================================================================
# HOI4 Thin Game Plugin -> src/build/hoi4_perf_accel.dll
# ==============================================================================
add_library(hoi4_perf_accel SHARED
    src/games/hoi4/plugin_main.cpp
    src/games/hoi4/hoi4_sigs.cpp
    src/games/hoi4/hoi4_startup.cpp
    src/games/hoi4/hoi4_save_accel.cpp
    src/games/hoi4/hoi4_mp_accel.cpp
    src/games/hoi4/hoi4_threadpool.cpp
    src/games/hoi4/hoi4_frame_gov.cpp
    src/games/hoi4/hoi4_sim_accel.cpp
    src/games/hoi4/hoi4_supply_pwch.cpp
    src/games/hoi4/hoi4_kswi_jit.cpp
    src/games/hoi4/hoi4_jzmc_accel.cpp
    src/games/hoi4/hoi4_unit_ai_accel.cpp
    src/games/hoi4/hoi4_render_accel.cpp
    src/games/hoi4/hoi4_late_accel.cpp
    src/games/hoi4/hoi4_lpt_sched.cpp
    src/games/hoi4/hoi4_collapse_accel.cpp
    src/games/hoi4/hoi4_bench.cpp
)
target_include_directories(hoi4_perf_accel PRIVATE
    "\${CMAKE_SOURCE_DIR}/src/games/hoi4"
)
target_link_libraries(hoi4_perf_accel PRIVATE
    perf_baseline_opts
    clausewitz_kit algo_core engine_core sig_engine
    mimalloc_static zlibstatic libdeflate_static
    advapi32 psapi user32
)
target_link_options(hoi4_perf_accel PRIVATE /NOIMPLIB /NOEXP)
if(MSVC)
    target_link_options(hoi4_perf_accel PRIVATE
        "$<$<CONFIG:Release>:/OPT:REF>"
        "$<$<CONFIG:Release>:/OPT:ICF>"
    )
    string(TOUPPER "\${PDX_PGO_MODE}" _PDX_PGO_MODE_UP)
    if(_PDX_PGO_MODE_UP STREQUAL "GEN")
        target_compile_options(hoi4_perf_accel PRIVATE /GL)
        target_link_options(hoi4_perf_accel PRIVATE
            /LTCG:PGI
            "/PGD:\${CMAKE_CURRENT_BINARY_DIR}/hoi4_perf_accel.pgd"
        )
    elseif(_PDX_PGO_MODE_UP STREQUAL "USE")
        target_compile_options(hoi4_perf_accel PRIVATE /GL)
        target_link_options(hoi4_perf_accel PRIVATE
            /LTCG:PGO
            "/PGD:\${CMAKE_CURRENT_BINARY_DIR}/hoi4_perf_accel.pgd"
        )
    endif()
endif()
set_target_properties(hoi4_perf_accel PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "\${OUT_DIR}"
)

# ==============================================================================
# Offline Verification Suite -> src/build/test_hoi4_offline.exe
# ==============================================================================
add_executable(test_hoi4_offline
    src/tests/test_hoi4_offline.cpp
    src/games/hoi4/hoi4_sigs.cpp
    src/games/hoi4/hoi4_startup.cpp
    src/games/hoi4/hoi4_save_accel.cpp
    src/games/hoi4/hoi4_mp_accel.cpp
    src/games/hoi4/hoi4_threadpool.cpp
    src/games/hoi4/hoi4_sim_accel.cpp
    src/games/hoi4/hoi4_supply_pwch.cpp
    src/games/hoi4/hoi4_kswi_jit.cpp
    src/games/hoi4/hoi4_jzmc_accel.cpp
    src/games/hoi4/hoi4_unit_ai_accel.cpp
    src/games/hoi4/hoi4_render_accel.cpp
    src/games/hoi4/hoi4_late_accel.cpp
    src/games/hoi4/hoi4_lpt_sched.cpp
    src/games/hoi4/hoi4_collapse_accel.cpp
)
target_include_directories(test_hoi4_offline PRIVATE
    "\${CMAKE_SOURCE_DIR}/src/games/hoi4"
)
target_link_libraries(test_hoi4_offline PRIVATE
    perf_baseline_opts
    clausewitz_kit algo_core engine_core sig_engine
    mimalloc_static zlibstatic libdeflate_static
    advapi32 psapi user32
)
if(MSVC)
    target_link_options(test_hoi4_offline PRIVATE
        "$<$<CONFIG:Release>:/OPT:REF>"
        "$<$<CONFIG:Release>:/OPT:ICF>"
    )
endif()
set_target_properties(test_hoi4_offline PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "\${OUT_DIR}"
)
