if(NOT DEFINED extension_file OR extension_file STREQUAL "")
    message(FATAL_ERROR "extension_file is required")
endif()

if(NOT EXISTS "${extension_file}")
    message(FATAL_ERROR "extension file does not exist: ${extension_file}")
endif()

file(RPATH_REMOVE FILE "${extension_file}")
