cmake_minimum_required(VERSION 3.26)

project(tm_short_align LANGUAGES CXX)

set(PYBIND11_FINDPYTHON ON)

option(TM_SHORT_ALIGN_ENABLE_IPO "Enable interprocedural optimization" OFF)
set(
    TM_SHORT_ALIGN_OPTIMIZATION_LEVEL
    ""
    CACHE STRING
    "Override the compiler optimization level (0, 1, 2, 3, s, or fast)"
)
set_property(
    CACHE TM_SHORT_ALIGN_OPTIMIZATION_LEVEL
    PROPERTY STRINGS "" 0 1 2 3 s fast
)

set(Python_FIND_STRATEGY LOCATION)
set(Python_FIND_VIRTUALENV FIRST)
find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)

set(CMAKE_FIND_PACKAGE_PREFER_CONFIG TRUE)
find_package(pybind11 CONFIG REQUIRED)
find_package(OpenMP REQUIRED COMPONENTS CXX)

message(STATUS "Python executable: ${Python_EXECUTABLE}")

# Conda and other toolchains may inject build-host RPATH entries through
# LDFLAGS.  Python extension wheels must not retain those absolute paths.
function(tm_short_align_remove_inherited_rpath variable_name)
    set(value "${${variable_name}}")
    string(
        REGEX REPLACE
        "(^|[ \t])-Wl,-rpath(,|=)[^ \t]+"
        "\\1"
        value
        "${value}"
    )
    string(STRIP "${value}" value)
    set("${variable_name}" "${value}" PARENT_SCOPE)
endfunction()

tm_short_align_remove_inherited_rpath(CMAKE_MODULE_LINKER_FLAGS)

set(
    TM_SHORT_ALIGN_NATIVE_ROOT
    "${CMAKE_CURRENT_SOURCE_DIR}/tm_short_align/_native_src"
)

if(NOT CMAKE_CXX_COMPILER_LAUNCHER)
    find_program(TM_SHORT_ALIGN_CCACHE_EXECUTABLE ccache)
    if(TM_SHORT_ALIGN_CCACHE_EXECUTABLE)
        set(
            CMAKE_CXX_COMPILER_LAUNCHER
            "${TM_SHORT_ALIGN_CCACHE_EXECUTABLE}"
        )
    endif()
endif()

if(TM_SHORT_ALIGN_ENABLE_IPO)
    include(CheckIPOSupported)
    check_ipo_supported(
        RESULT TM_SHORT_ALIGN_IPO_SUPPORTED
        OUTPUT TM_SHORT_ALIGN_IPO_ERROR
    )
    if(NOT TM_SHORT_ALIGN_IPO_SUPPORTED)
        message(FATAL_ERROR "IPO is not supported: ${TM_SHORT_ALIGN_IPO_ERROR}")
    endif()
endif()

function(tm_short_align_configure_target target_name)
    target_compile_features("${target_name}" PRIVATE cxx_std_20)
    set_target_properties(
        "${target_name}"
        PROPERTIES
            CXX_EXTENSIONS OFF
            INTERPROCEDURAL_OPTIMIZATION "${TM_SHORT_ALIGN_ENABLE_IPO}"
    )
    target_include_directories(
        "${target_name}"
        PRIVATE "${TM_SHORT_ALIGN_NATIVE_ROOT}"
    )
    target_link_libraries("${target_name}" PRIVATE OpenMP::OpenMP_CXX)

    if(TM_SHORT_ALIGN_OPTIMIZATION_LEVEL)
        if(
            NOT TM_SHORT_ALIGN_OPTIMIZATION_LEVEL
            MATCHES "^(0|1|2|3|s|fast)$"
        )
            message(
                FATAL_ERROR
                "TM_SHORT_ALIGN_OPTIMIZATION_LEVEL must be "
                "0, 1, 2, 3, s, or fast"
            )
        endif()
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            target_compile_options(
                "${target_name}"
                PRIVATE "-O${TM_SHORT_ALIGN_OPTIMIZATION_LEVEL}"
            )
        endif()
    endif()
endfunction()

function(tm_short_align_add_module target_name python_module)
    string(REPLACE "." ";" module_parts "${python_module}")
    list(POP_BACK module_parts output_name)
    string(JOIN "/" install_directory ${module_parts})

    pybind11_add_module("${target_name}" MODULE NO_EXTRAS ${ARGN})
    set_target_properties(
        "${target_name}"
        PROPERTIES
            OUTPUT_NAME "${output_name}"
            SKIP_BUILD_RPATH TRUE
            BUILD_WITH_INSTALL_RPATH FALSE
            INSTALL_RPATH ""
            INSTALL_RPATH_USE_LINK_PATH FALSE
            LIBRARY_OUTPUT_DIRECTORY
                "${CMAKE_CURRENT_BINARY_DIR}/python/${install_directory}"
            RUNTIME_OUTPUT_DIRECTORY
                "${CMAKE_CURRENT_BINARY_DIR}/python/${install_directory}"
    )
    tm_short_align_configure_target("${target_name}")
    if(UNIX AND NOT APPLE)
        add_custom_command(
            TARGET "${target_name}"
            POST_BUILD
            COMMAND
                "${CMAKE_COMMAND}"
                "-Dextension_file=$<TARGET_FILE:${target_name}>"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/remove_rpath.cmake"
            VERBATIM
        )
    endif()
    install(
        TARGETS "${target_name}"
        LIBRARY DESTINATION "${install_directory}" COMPONENT python
        RUNTIME DESTINATION "${install_directory}" COMPONENT python
    )
endfunction()

tm_short_align_add_module(
    tm_short_align_native_tm_score
    tm_short_align.tm_score._native
    tm_short_align/_native_src/oracle/tm_score/backend.cpp
    tm_short_align/_native_src/oracle/tm_score/kernel.cpp
)

tm_short_align_add_module(
    tm_short_align_native_alignment
    tm_short_align.tm_short_align._native
    tm_short_align/_native_src/oracle/tm_short_align/native/correspondence_dp.cpp
    tm_short_align/_native_src/oracle/tm_short_align/native/correspondence/batch.cpp
    tm_short_align/_native_src/oracle/tm_short_align/native/correspondence/gapless.cpp
    tm_short_align/_native_src/oracle/tm_short_align/native/correspondence/topology.cpp
    tm_short_align/_native_src/oracle/tm_short_align/native/correspondence/zero_gap.cpp
    tm_short_align/_native_src/oracle/tm_short_align/native/tm_pose_search.cpp
    tm_short_align/_native_src/oracle/tm_short_align/native/pose/distance_kernels.cpp
    tm_short_align/_native_src/oracle/tm_short_align/native/pose/fit.cpp
    tm_short_align/_native_src/oracle/tm_short_align/native/pose/fragment_search.cpp
    tm_short_align/_native_src/oracle/tm_short_align/native/pose/full_search.cpp
    tm_short_align/_native_src/oracle/tm_short_align/native/pose/refine.cpp
    tm_short_align/_native_src/oracle/tm_short_align/native/seeds.cpp
    tm_short_align/_native_src/oracle/tm_short_align/native/refinement.cpp
    tm_short_align/_native_src/oracle/tm_short_align/native/batch.cpp
    tm_short_align/_native_src/oracle/tm_short_align/native/spectral/core.cpp
    tm_short_align/_native_src/oracle/tm_short_align/native/spectral/common/token_bank_io.cpp
    tm_short_align/_native_src/oracle/tm_short_align/native/spectral/spectral/spectral_layout.cpp
    tm_short_align/_native_src/oracle/tm_short_align/native/spectral/spectral/spectral_token_bank.cpp
    tm_short_align/_native_src/oracle/tm_short_align/native/bindings.cpp
)
