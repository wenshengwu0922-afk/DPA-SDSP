cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(Disassembly LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(WIN32 AND NOT CMAKE_PREFIX_PATH)
    set(CMAKE_PREFIX_PATH "D:/libtorch_cuda")
endif()

find_package(Torch REQUIRED)

# Build one executable for every .cpp file in this folder
file(GLOB SRC_FILES CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/*.cpp")

foreach(SRC ${SRC_FILES})
    get_filename_component(TGT ${SRC} NAME_WE)

    add_executable(${TGT} ${SRC})

    target_link_libraries(${TGT} PRIVATE "${TORCH_LIBRARIES}")
    target_include_directories(${TGT} PRIVATE ${CMAKE_SOURCE_DIR})

    set_property(TARGET ${TGT} PROPERTY CXX_STANDARD 20)
    set_property(TARGET ${TGT} PROPERTY CXX_STANDARD_REQUIRED ON)

    if(MSVC)
        target_compile_options(${TGT} PRIVATE
            /utf-8
            /bigobj
            /Zc:__cplusplus
        )

        target_compile_definitions(${TGT} PRIVATE
            NOMINMAX
            WIN32_LEAN_AND_MEAN
        )

        file(GLOB TORCH_DLLS "${TORCH_INSTALL_PREFIX}/lib/*.dll")

        add_custom_command(
            TARGET ${TGT}
            POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    ${TORCH_DLLS}
                    $<TARGET_FILE_DIR:${TGT}>
        )
    endif()
endforeach()
