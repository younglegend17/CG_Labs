cmake_minimum_required(VERSION 3.22)
include(FetchContent)

project(vulkan-starter-app LANGUAGES C CXX)

# Use a self-contained MSVC runtime for new builds.
if(MSVC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

add_executable(${PROJECT_NAME} source/main.cpp source/graphics_internal.cpp source/application.cpp)

if(LINUX)
	target_compile_options(${PROJECT_NAME} PRIVATE -Wall -Wextra -Wno-missing-field-initializers)
elseif(APPLE)
	target_compile_options(${PROJECT_NAME} PRIVATE -Wall -Wextra -Wno-missing-field-initializers)
elseif(WIN32)
	if(MSVC)
		target_compile_options(${PROJECT_NAME} PRIVATE /W4 /wd4201)
		target_link_options(${PROJECT_NAME} PRIVATE /subsystem:windows /entry:mainCRTStartup)
	else()
		target_compile_options(${PROJECT_NAME} PRIVATE -Wall -Wextra -Wno-missing-field-initializers)
		target_link_options(${PROJECT_NAME} PRIVATE -mwindows)
	endif()
	target_compile_definitions(${PROJECT_NAME} PRIVATE -D_USE_MATH_DEFINES)
else()
	message(FATAL_ERROR "${CMAKE_SYSTEM_NAME} is not supported")
endif()

set_target_properties(${PROJECT_NAME} PROPERTIES CXX_STANDARD_REQUIRED TRUE CXX_STANDARD 20)

# All dependency sources are bundled with the project.
set(FETCHCONTENT_SOURCE_DIR_GLFW "${CMAKE_CURRENT_SOURCE_DIR}/third_party/glfw")
set(FETCHCONTENT_SOURCE_DIR_VK-BOOTSTRAP "${CMAKE_CURRENT_SOURCE_DIR}/third_party/vk-bootstrap")
set(FETCHCONTENT_SOURCE_DIR_VULKANMEMORYALLOCATOR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/vulkanmemoryallocator")
set(FETCHCONTENT_SOURCE_DIR_IMGUI "${CMAKE_CURRENT_SOURCE_DIR}/third_party/imgui")
FetchContent_Declare(glfw SOURCE_DIR "${FETCHCONTENT_SOURCE_DIR_GLFW}")
FetchContent_Declare(vk-bootstrap SOURCE_DIR "${FETCHCONTENT_SOURCE_DIR_VK-BOOTSTRAP}")
FetchContent_Declare(VulkanMemoryAllocator SOURCE_DIR "${FETCHCONTENT_SOURCE_DIR_VULKANMEMORYALLOCATOR}")
FetchContent_Declare(imgui SOURCE_DIR "${FETCHCONTENT_SOURCE_DIR_IMGUI}")

find_package(Vulkan REQUIRED)

set(GLFW_LIBRARY_TYPE STATIC)
set(GLFW_BUILD_EXAMPLES OFF)
set(GLFW_BUILD_TESTS OFF)
set(GLFW_BUILD_DOCS OFF)

FetchContent_MakeAvailable(
	glfw
	vk-bootstrap
	VulkanMemoryAllocator
	imgui
)

target_link_libraries(${PROJECT_NAME} PRIVATE
	glfw
	Vulkan::Vulkan
	vk-bootstrap::vk-bootstrap
	GPUOpen::VulkanMemoryAllocator
)

# Explicit Windows SDK libraries, including GLFW and Win32 backend imports.
if(WIN32)
    target_link_libraries(${PROJECT_NAME} PRIVATE
        kernel32 user32 gdi32 winspool shell32 ole32 oleaut32
        uuid comdlg32 advapi32 imm32 dwmapi winmm version setupapi
    )
endif()

# The Vulkan app does not use or require OpenGL headers.
set_source_files_properties("${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp"
    PROPERTIES COMPILE_DEFINITIONS GLFW_INCLUDE_NONE)
target_include_directories(${PROJECT_NAME} PRIVATE ${imgui_SOURCE_DIR} ${imgui_SOURCE_DIR}/backends)
target_sources(${PROJECT_NAME} PRIVATE
	${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
	${imgui_SOURCE_DIR}/backends/imgui_impl_vulkan.cpp
	${imgui_SOURCE_DIR}/imgui.cpp
	${imgui_SOURCE_DIR}/imgui_draw.cpp
	${imgui_SOURCE_DIR}/imgui_tables.cpp
	${imgui_SOURCE_DIR}/imgui_widgets.cpp
	${imgui_SOURCE_DIR}/imgui_demo.cpp
)

# Compile shaders
find_program(GLSLC_FOUND glslc HINTS "$ENV{VULKAN_SDK}/Bin")
if(GLSLC_FOUND)
	set(_SHADER_BINARIES)

	macro(compile_shader SHADER_FILE)
		set(SHADER_SOURCE ${CMAKE_SOURCE_DIR}/shaders/${SHADER_FILE})
		set(SHADER_BINARY ${SHADER_FILE}.spv)
		set(SHADER_BINARY_PATH ${CMAKE_SOURCE_DIR}/shaders/${SHADER_BINARY})

		add_custom_command(
			OUTPUT ${SHADER_BINARY_PATH}
			COMMAND "${GLSLC_FOUND}" "${SHADER_SOURCE}" -o "${SHADER_BINARY_PATH}"
			DEPENDS ${SHADER_SOURCE}
			COMMENT "Compiling ${SHADER_FILE} shader"
		)

		list(APPEND _SHADER_BINARIES ${SHADER_BINARY_PATH})
	endmacro()

	# To compile shader file, use compile_shader function with a file name
	# of a shader inside shaders directory. See example below:

	# compile_shader(example.vert)
	# compile_shader(example.frag)

	compile_shader(octahedron.vert)
	compile_shader(octahedron.frag)
	compile_shader(shadow.vert)

	add_custom_target(shaders DEPENDS ${_SHADER_BINARIES})
	add_dependencies(${PROJECT_NAME} shaders)
endif()