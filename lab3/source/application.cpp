#include "application.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>

#include <fstream>
#include <iostream>
#include <vector>

#include <imgui.h>

// Загрузка изображений: библиотека stb_image (один заголовочный файл, public domain / MIT).
// Реализация подключается ровно в одном .cpp файле.
#if defined(_MSC_VER)
#pragma warning(push, 0)
#elif defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmisleading-indentation"
#pragma GCC diagnostic ignored "-Wimplicit-fallthrough"
#endif
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#if defined(_MSC_VER)
#pragma warning(pop)
#elif defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace application {

namespace {

constexpr float pi = 3.14159265358979323846f;

// Путь к текстуре относительно корня проекта (программу нужно запускать из корня)
constexpr const char* texture_path = "textures/planet.png";

// ---------------------------------------------------------------------------
// Матрицы 4x4 (хранение по столбцам: m[столбец][строка], как в GLSL)
// ---------------------------------------------------------------------------

struct Mat4 {
	float m[4][4];
};

Mat4 identity() {
	Mat4 r{};
	r.m[0][0] = r.m[1][1] = r.m[2][2] = r.m[3][3] = 1.0f;
	return r;
}

Mat4 operator*(const Mat4& a, const Mat4& b) {
	Mat4 r{};
	for (int c = 0; c < 4; ++c) {
		for (int row = 0; row < 4; ++row) {
			float sum = 0.0f;
			for (int k = 0; k < 4; ++k) {
				sum += a.m[k][row] * b.m[c][k];
			}
			r.m[c][row] = sum;
		}
	}
	return r;
}

Mat4 translation(float x, float y, float z) {
	Mat4 r = identity();
	r.m[3][0] = x;
	r.m[3][1] = y;
	r.m[3][2] = z;
	return r;
}

Mat4 rotationX(float angle) {
	const float c = std::cos(angle), s = std::sin(angle);
	Mat4 r = identity();
	r.m[1][1] = c;  r.m[2][1] = -s;
	r.m[1][2] = s;  r.m[2][2] = c;
	return r;
}

Mat4 rotationY(float angle) {
	const float c = std::cos(angle), s = std::sin(angle);
	Mat4 r = identity();
	r.m[0][0] = c;  r.m[2][0] = s;
	r.m[0][2] = -s; r.m[2][2] = c;
	return r;
}

// Перспективная проекция для Vulkan: правая система координат,
// глубина в [0, 1], ось Y clip-пространства направлена вниз (поэтому -f).
Mat4 perspective(float fov_y, float aspect, float z_near, float z_far) {
	const float f = 1.0f / std::tan(fov_y * 0.5f);
	Mat4 r{};
	r.m[0][0] = f / aspect;
	r.m[1][1] = -f;
	r.m[2][2] = z_far / (z_near - z_far);
	r.m[2][3] = -1.0f;
	r.m[3][2] = (z_near * z_far) / (z_near - z_far);
	return r;
}

// ---------------------------------------------------------------------------
// Данные для шейдеров (раскладка std140, совпадает с блоками в шейдерах)
// ---------------------------------------------------------------------------

// Данные сцены - set 0, binding 0 (обычный uniform-буфер, один на всю сцену)
struct SceneUBO {
	Mat4 view_proj;
	float camera_pos[4];
	float light_dir[4];
	float light_color[4];
	float ambient[4];
};

static_assert(sizeof(SceneUBO) == 64 + 4 * 16, "SceneUBO must match std140 layout");

// Свойства одной модели - set 0, binding 1 (ДИНАМИЧЕСКИЙ uniform-буфер).
// В буфере лежит массив таких структур, по одной на модель.
struct ModelUBO {
	Mat4 model;
	float specular[4]; // rgb - цвет блика, w - коэффициент блика
};

static_assert(sizeof(ModelUBO) == 64 + 16, "ModelUBO must match std140 layout");

// Сколько моделей помещается в динамическом буфере (у нас один октаэдр)
constexpr uint32_t model_count = 1;

// ---------------------------------------------------------------------------
// Геометрия: правильный октаэдр с нормалями и текстурными координатами
// ---------------------------------------------------------------------------

struct Vertex {
	float position[3];
	float normal[3];
	float uv[2];
};

// Правильный октаэдр: 6 геометрических вершин, 8 треугольных граней.
void generateOctahedron(std::vector<Vertex>& vertices, std::vector<uint16_t>& indices) {
    vertices.clear();
    indices.clear();
    const float points[6][3] = {
        { 1.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 1.0f },
        { -1.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, -1.0f },
        { 0.0f, 1.0f, 0.0f }, { 0.0f, -1.0f, 0.0f }
    };
    const uint16_t faces[8][3] = {
        { 4, 1, 0 }, { 4, 2, 1 }, { 4, 3, 2 }, { 4, 0, 3 },
        { 5, 0, 1 }, { 5, 1, 2 }, { 5, 2, 3 }, { 5, 3, 0 }
    };
    // На каждой грани нормаль постоянна. Общие геометрические вершины
    // дублируются, чтобы нормали соседних граней не усреднялись.
    const float invSqrt3 = 1.0f / std::sqrt(3.0f);
    for (uint32_t i = 0; i < 8; ++i) {
        const auto& face = faces[i];
        float normal[3] = {};
        for (int axis = 0; axis < 3; ++axis)
            normal[axis] = (points[face[0]][axis] + points[face[1]][axis] +
                            points[face[2]][axis]) * invSqrt3;
        // Развёртка прежней панорамной текстуры: четверть по U на грань,
        // верхняя и нижняя половины по V. На шве U = 0 / 1.
        const float u0 = 1.0f - float(i % 4) * 0.25f;
        const float u1 = u0 - 0.25f;
        const float poleU = (u0 + u1) * 0.5f;
        const float uv[3][2] = {
            { poleU, i < 4 ? 0.0f : 1.0f },
            { i < 4 ? u1 : u0, 0.5f },
            { i < 4 ? u0 : u1, 0.5f }
        };
        for (uint32_t j = 0; j < 3; ++j) {
            const auto& p = points[face[j]];
            indices.push_back(uint16_t(vertices.size()));
            vertices.push_back({ { p[0], p[1], p[2] },
                                 { normal[0], normal[1], normal[2] },
                                 { uv[j][0], uv[j][1] } });
        }
    }
}

// ---------------------------------------------------------------------------
// Параметры, которые меняются через интерфейс ImGui
// ---------------------------------------------------------------------------

struct Settings {
	// Камера
	float camera_position[3] = { 0.0f, 0.0f, 3.0f };
	float camera_yaw = 0.0f;   // градусы, поворот влево/вправо
	float camera_pitch = 0.0f; // градусы, поворот вверх/вниз
	float camera_fov = 60.0f;  // градусы, вертикальный угол обзора

	// Направленный источник света
	float light_azimuth = 40.0f;   // градусы
	float light_elevation = 35.0f; // градусы
	float light_color[3] = { 1.0f, 1.0f, 1.0f };
	float light_intensity = 1.0f;

	// Рассеянный свет
	float ambient[3] = { 0.15f, 0.15f, 0.18f };

	// Материал (Блинн-Фонг). Альбедо теперь берётся из текстуры.
	float specular[3] = { 0.6f, 0.6f, 0.6f };
	float shininess = 32.0f;
};

Settings settings;

// ---------------------------------------------------------------------------
// Состояние приложения
// ---------------------------------------------------------------------------

// Один набор дескрипторов на всё: сцена + динамический буфер моделей + текстура
VkDescriptorSetLayout descriptor_set_layout = VK_NULL_HANDLE;
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
VkDescriptorSet descriptor_set = VK_NULL_HANDLE;

VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline pipeline = VK_NULL_HANDLE;

// Вершинный и индексный буферы - в памяти видеокарты (VRAM)
VkBuffer vertex_buffer = VK_NULL_HANDLE;
VmaAllocation vertex_allocation = VK_NULL_HANDLE;
VkBuffer index_buffer = VK_NULL_HANDLE;
VmaAllocation index_allocation = VK_NULL_HANDLE;

// Uniform-буферы обновляются каждый кадр, поэтому лежат в памяти, доступной процессору
VkBuffer scene_buffer = VK_NULL_HANDLE;
VmaAllocation scene_allocation = VK_NULL_HANDLE;

VkBuffer model_buffer = VK_NULL_HANDLE; // динамический: массив ModelUBO
VmaAllocation model_allocation = VK_NULL_HANDLE;
VkDeviceSize model_stride = 0;          // расстояние между элементами массива в байтах

// Текстура: изображение в VRAM, его view и сэмплер
VkImage texture_image = VK_NULL_HANDLE;
VmaAllocation texture_allocation = VK_NULL_HANDLE;
VkImageView texture_view = VK_NULL_HANDLE;
VkSampler texture_sampler = VK_NULL_HANDLE;

uint32_t vertex_count = 0;
uint32_t index_count = 0;

double current_time = 0.0;

// ---------------------------------------------------------------------------
// Вспомогательные функции
// ---------------------------------------------------------------------------

bool loadShader(const char* path, VkShaderModule& module) {
	auto& context = graphics::internal::context;

	std::ifstream file(path, std::ios::binary | std::ios::ate);
	if (!file) {
		std::cerr << "Failed to open shader file '" << path
		          << "'. Run the app from the project root and build the 'shaders' target\n";
		return false;
	}

	const size_t size = size_t(file.tellg());
	if (size == 0 || size % sizeof(uint32_t) != 0) {
		std::cerr << "Shader file '" << path << "' is not valid SPIR-V\n";
		return false;
	}

	std::vector<uint32_t> code(size / sizeof(uint32_t));
	file.seekg(0);
	file.read(reinterpret_cast<char*>(code.data()), std::streamsize(size));

	const VkShaderModuleCreateInfo info = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = size,
		.pCode = code.data(),
	};

	if (vkCreateShaderModule(context.device, &info, nullptr, &module) != VK_SUCCESS) {
		std::cerr << "Failed to create shader module from '" << path << "'\n";
		return false;
	}

	return true;
}

// Создаёт буфер. Параметры памяти задают, где он будет лежать (RAM или VRAM)
bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                  VmaAllocationCreateFlags flags, VmaMemoryUsage memory_usage,
                  VkBuffer& buffer, VmaAllocation& allocation) {
	auto& context = graphics::internal::context;

	const VkBufferCreateInfo buffer_info = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};

	const VmaAllocationCreateInfo allocation_info = {
		.flags = flags,
		.usage = memory_usage,
	};

	if (vmaCreateBuffer(context.allocator, &buffer_info, &allocation_info,
	                    &buffer, &allocation, nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan buffer\n";
		return false;
	}

	return true;
}

// Буфер в памяти, в которую процессор может писать (для uniform-буферов и staging)
bool createHostBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                      VkBuffer& buffer, VmaAllocation& allocation) {
	return createBuffer(size, usage, VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
	                    VMA_MEMORY_USAGE_AUTO, buffer, allocation);
}

void destroyBuffer(VkBuffer& buffer, VmaAllocation& allocation) {
	if (buffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(graphics::internal::context.allocator, buffer, allocation);
		buffer = VK_NULL_HANDLE;
		allocation = VK_NULL_HANDLE;
	}
}

// Записывает команды с помощью record(cmd), отправляет их в очередь и ждёт выполнения.
// Используется при загрузке данных в VRAM до начала главного цикла.
template <typename Record>
bool submitOneTime(Record record) {
	auto& context = graphics::internal::context;

	const VkCommandPoolCreateInfo pool_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
		.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
		.queueFamilyIndex = context.graphics_queue_index,
	};

	VkCommandPool pool = VK_NULL_HANDLE;
	if (vkCreateCommandPool(context.device, &pool_info, nullptr, &pool) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan command pool\n";
		return false;
	}

	const VkCommandBufferAllocateInfo allocate_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = pool,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 1,
	};

	VkCommandBuffer cmd = VK_NULL_HANDLE;
	bool ok = vkAllocateCommandBuffers(context.device, &allocate_info, &cmd) == VK_SUCCESS;

	if (ok) {
		const VkCommandBufferBeginInfo begin = {
			.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
			.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
		};
		vkBeginCommandBuffer(cmd, &begin);
		record(cmd);
		vkEndCommandBuffer(cmd);

		const VkSubmitInfo submit = {
			.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
			.commandBufferCount = 1,
			.pCommandBuffers = &cmd,
		};
		ok = vkQueueSubmit(context.graphics_queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS;
		if (ok) {
			vkQueueWaitIdle(context.graphics_queue);
		}
	}

	if (!ok) {
		std::cerr << "Failed to execute one-time Vulkan commands\n";
	}

	vkDestroyCommandPool(context.device, pool, nullptr); // освобождает и командный буфер
	return ok;
}

// Загружает данные в буфер, который лежит в VRAM:
// 1) данные копируются в промежуточный (staging) буфер в RAM,
// 2) командой GPU vkCmdCopyBuffer они переносятся в буфер в VRAM,
// 3) staging буфер удаляется.
bool uploadToDeviceBuffer(const void* data, VkDeviceSize size, VkBufferUsageFlags usage,
                          VkBuffer& buffer, VmaAllocation& allocation) {
	auto& context = graphics::internal::context;

	VkBuffer staging = VK_NULL_HANDLE;
	VmaAllocation staging_allocation = VK_NULL_HANDLE;

	if (!createHostBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, staging, staging_allocation)) {
		return false;
	}

	bool ok = vmaCopyMemoryToAllocation(context.allocator, data, staging_allocation, 0, size) == VK_SUCCESS;

	// Буфер назначения: память на видеокарте, процессору недоступна
	ok = ok && createBuffer(size, usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0,
	                        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, buffer, allocation);

	ok = ok && submitOneTime([&](VkCommandBuffer cmd) {
		const VkBufferCopy region = { .srcOffset = 0, .dstOffset = 0, .size = size };
		vkCmdCopyBuffer(cmd, staging, buffer, 1, &region);
	});

	destroyBuffer(staging, staging_allocation);

	if (!ok) {
		std::cerr << "Failed to upload data to GPU buffer\n";
	}
	return ok;
}

// Загружает изображение из файла и создаёт из него текстуру в VRAM
bool createTexture(const char* path) {
	auto& context = graphics::internal::context;

	// 1. Декодируем файл (PNG, JPEG, BMP, TGA и др.) в массив пикселей RGBA, 8 бит на канал
	int width = 0, height = 0, channels = 0;
	stbi_uc* pixels = stbi_load(path, &width, &height, &channels, STBI_rgb_alpha);
	if (pixels == nullptr) {
		std::cerr << "Failed to load texture '" << path << "': " << stbi_failure_reason()
		          << ". Run the app from the project root\n";
		return false;
	}

	const VkDeviceSize size = VkDeviceSize(width) * VkDeviceSize(height) * 4;

	// 2. Копируем пиксели в staging буфер
	VkBuffer staging = VK_NULL_HANDLE;
	VmaAllocation staging_allocation = VK_NULL_HANDLE;

	bool ok = createHostBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, staging, staging_allocation);
	ok = ok && vmaCopyMemoryToAllocation(context.allocator, pixels, staging_allocation, 0, size) == VK_SUCCESS;

	stbi_image_free(pixels);

	// 3. Создаём изображение в VRAM. Формат SRGB: при чтении в шейдере видеокарта
	// сама переводит цвета из sRGB в линейное пространство, в котором считается освещение.
	if (ok) {
		const VkImageCreateInfo image_info = {
			.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
			.imageType = VK_IMAGE_TYPE_2D,
			.format = VK_FORMAT_R8G8B8A8_SRGB,
			.extent = { uint32_t(width), uint32_t(height), 1 },
			.mipLevels = 1,
			.arrayLayers = 1,
			.samples = VK_SAMPLE_COUNT_1_BIT,
			.tiling = VK_IMAGE_TILING_OPTIMAL,
			.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
			.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
			.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
		};

		const VmaAllocationCreateInfo allocation_info = {
			.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
		};

		ok = vmaCreateImage(context.allocator, &image_info, &allocation_info,
		                    &texture_image, &texture_allocation, nullptr) == VK_SUCCESS;
		if (!ok) {
			std::cerr << "Failed to create Vulkan image\n";
		}
	}

	// 4. Командами GPU копируем пиксели из staging буфера в изображение.
	// Изображение должно менять раскладку (layout) памяти под каждую операцию.
	ok = ok && submitOneTime([&](VkCommandBuffer cmd) {
		const VkImageSubresourceRange range = {
			.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
			.baseMipLevel = 0,
			.levelCount = 1,
			.baseArrayLayer = 0,
			.layerCount = 1,
		};

		// UNDEFINED -> TRANSFER_DST: подготовка к записи
		const VkImageMemoryBarrier to_transfer = {
			.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
			.srcAccessMask = 0,
			.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
			.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
			.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.image = texture_image,
			.subresourceRange = range,
		};
		vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
		                     0, 0, nullptr, 0, nullptr, 1, &to_transfer);

		const VkBufferImageCopy region = {
			.bufferOffset = 0,
			.bufferRowLength = 0,   // 0 - пиксели лежат плотно, без пропусков
			.bufferImageHeight = 0,
			.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
			.imageOffset = { 0, 0, 0 },
			.imageExtent = { uint32_t(width), uint32_t(height), 1 },
		};
		vkCmdCopyBufferToImage(cmd, staging, texture_image,
		                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

		// TRANSFER_DST -> SHADER_READ_ONLY: подготовка к чтению из фрагментного шейдера
		const VkImageMemoryBarrier to_shader = {
			.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
			.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
			.dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
			.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.image = texture_image,
			.subresourceRange = range,
		};
		vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
		                     0, 0, nullptr, 0, nullptr, 1, &to_shader);
	});

	destroyBuffer(staging, staging_allocation);

	if (!ok) {
		return false;
	}

	// 5. View: через него шейдер «смотрит» на изображение
	const VkImageViewCreateInfo view_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = texture_image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = VK_FORMAT_R8G8B8A8_SRGB,
		.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
	};
	if (vkCreateImageView(context.device, &view_info, nullptr, &texture_view) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan image view\n";
		return false;
	}

	// 6. Сэмплер: правила чтения текстуры (фильтрация и поведение за краями)
	const VkSamplerCreateInfo sampler_info = {
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_LINEAR,  // при увеличении - линейная интерполяция
		.minFilter = VK_FILTER_LINEAR,  // при уменьшении - линейная интерполяция
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,          // по долготе текстура повторяется
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,   // у полюсов края не повторяются
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.anisotropyEnable = VK_FALSE,
		.maxAnisotropy = 1.0f,
		.minLod = 0.0f,
		.maxLod = 0.0f,
		.borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK,
	};
	if (vkCreateSampler(context.device, &sampler_info, nullptr, &texture_sampler) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan sampler\n";
		return false;
	}

	return true;
}

// Один набор дескрипторов с тремя привязками:
//   binding 0 - uniform-буфер сцены (камера, свет)
//   binding 1 - ДИНАМИЧЕСКИЙ uniform-буфер (массив свойств моделей)
//   binding 2 - изображение + сэмплер (текстура)
bool createDescriptors() {
	auto& context = graphics::internal::context;

	const VkDescriptorSetLayoutBinding bindings[] = {
		{
			.binding = 0,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			.binding = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			.binding = 2,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
	};

	const VkDescriptorSetLayoutCreateInfo layout_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = sizeof(bindings) / sizeof(bindings[0]),
		.pBindings = bindings,
	};

	if (vkCreateDescriptorSetLayout(context.device, &layout_info, nullptr,
	                                &descriptor_set_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan descriptor set layout\n";
		return false;
	}

	const VkDescriptorPoolSize pool_sizes[] = {
		{ VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1 },
		{ VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1 },
		{ VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1 },
	};

	const VkDescriptorPoolCreateInfo pool_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = 1,
		.poolSizeCount = sizeof(pool_sizes) / sizeof(pool_sizes[0]),
		.pPoolSizes = pool_sizes,
	};

	if (vkCreateDescriptorPool(context.device, &pool_info, nullptr,
	                           &descriptor_pool) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan descriptor pool\n";
		return false;
	}

	const VkDescriptorSetAllocateInfo allocate_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = descriptor_pool,
		.descriptorSetCount = 1,
		.pSetLayouts = &descriptor_set_layout,
	};

	if (vkAllocateDescriptorSets(context.device, &allocate_info, &descriptor_set) != VK_SUCCESS) {
		std::cerr << "Failed to allocate Vulkan descriptor set\n";
		return false;
	}

	// Привязываем реальные ресурсы к ячейкам набора
	const VkDescriptorBufferInfo scene_info = {
		.buffer = scene_buffer,
		.offset = 0,
		.range = sizeof(SceneUBO),
	};

	// Для динамического буфера range - размер ОДНОГО элемента. Смещение к нужному
	// элементу добавляется позже, при vkCmdBindDescriptorSets.
	const VkDescriptorBufferInfo model_info = {
		.buffer = model_buffer,
		.offset = 0,
		.range = sizeof(ModelUBO),
	};

	const VkDescriptorImageInfo image_info = {
		.sampler = texture_sampler,
		.imageView = texture_view,
		.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
	};

	const VkWriteDescriptorSet writes[] = {
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = descriptor_set,
			.dstBinding = 0,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
			.pBufferInfo = &scene_info,
		},
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = descriptor_set,
			.dstBinding = 1,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
			.pBufferInfo = &model_info,
		},
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = descriptor_set,
			.dstBinding = 2,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.pImageInfo = &image_info,
		},
	};

	vkUpdateDescriptorSets(context.device, sizeof(writes) / sizeof(writes[0]), writes, 0, nullptr);

	return true;
}

bool createPipeline() {
	auto& context = graphics::internal::context;

	VkShaderModule vert = VK_NULL_HANDLE;
	VkShaderModule frag = VK_NULL_HANDLE;

	if (!loadShader("shaders/octahedron.vert.spv", vert) ||
	    !loadShader("shaders/octahedron.frag.spv", frag)) {
		if (vert != VK_NULL_HANDLE) {
			vkDestroyShaderModule(context.device, vert, nullptr);
		}
		return false;
	}

	// Push constants не используются: все данные идут через набор дескрипторов
	const VkPipelineLayoutCreateInfo layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 1,
		.pSetLayouts = &descriptor_set_layout,
	};

	bool ok = vkCreatePipelineLayout(context.device, &layout_info, nullptr,
	                                 &pipeline_layout) == VK_SUCCESS;
	if (!ok) {
		std::cerr << "Failed to create Vulkan pipeline layout\n";
	}

	if (ok) {
		const VkPipelineShaderStageCreateInfo stages[] = {
			{
				.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
				.stage = VK_SHADER_STAGE_VERTEX_BIT,
				.module = vert,
				.pName = "main",
			},
			{
				.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
				.stage = VK_SHADER_STAGE_FRAGMENT_BIT,
				.module = frag,
				.pName = "main",
			},
		};

		const VkVertexInputBindingDescription binding = {
			.binding = 0,
			.stride = sizeof(Vertex),
			.inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
		};

		const VkVertexInputAttributeDescription attributes[] = {
			{
				.location = 0, // in_position
				.binding = 0,
				.format = VK_FORMAT_R32G32B32_SFLOAT,
				.offset = offsetof(Vertex, position),
			},
			{
				.location = 1, // in_normal
				.binding = 0,
				.format = VK_FORMAT_R32G32B32_SFLOAT,
				.offset = offsetof(Vertex, normal),
			},
			{
				.location = 2, // in_uv
				.binding = 0,
				.format = VK_FORMAT_R32G32_SFLOAT,
				.offset = offsetof(Vertex, uv),
			},
		};

		const VkPipelineVertexInputStateCreateInfo vertex_input = {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
			.vertexBindingDescriptionCount = 1,
			.pVertexBindingDescriptions = &binding,
			.vertexAttributeDescriptionCount = sizeof(attributes) / sizeof(attributes[0]),
			.pVertexAttributeDescriptions = attributes,
		};

		const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
			.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
		};

		// Viewport и scissor задаются динамически (размер окна может меняться)
		const VkPipelineViewportStateCreateInfo viewport = {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
			.viewportCount = 1,
			.scissorCount = 1,
		};

		// Отсечение обратных граней выключено, поэтому порядок обхода вершин
		// и переворот оси Y в проекции не влияют на результат.
		const VkPipelineRasterizationStateCreateInfo rasterization = {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
			.polygonMode = VK_POLYGON_MODE_FILL,
			.cullMode = VK_CULL_MODE_NONE,
			.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
			.lineWidth = 1.0f,
		};

		const VkPipelineMultisampleStateCreateInfo multisample = {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
			.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
		};

		const VkPipelineDepthStencilStateCreateInfo depth_stencil = {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
			.depthTestEnable = VK_TRUE,
			.depthWriteEnable = VK_TRUE,
			.depthCompareOp = VK_COMPARE_OP_LESS,
		};

		const VkPipelineColorBlendAttachmentState blend_attachment = {
			.blendEnable = VK_FALSE,
			.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
			                  VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
		};

		const VkPipelineColorBlendStateCreateInfo color_blend = {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
			.attachmentCount = 1,
			.pAttachments = &blend_attachment,
		};

		const VkDynamicState dynamic_states[] = {
			VK_DYNAMIC_STATE_VIEWPORT,
			VK_DYNAMIC_STATE_SCISSOR,
		};

		const VkPipelineDynamicStateCreateInfo dynamic = {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
			.dynamicStateCount = sizeof(dynamic_states) / sizeof(dynamic_states[0]),
			.pDynamicStates = dynamic_states,
		};

		const VkGraphicsPipelineCreateInfo pipeline_info = {
			.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
			.stageCount = sizeof(stages) / sizeof(stages[0]),
			.pStages = stages,
			.pVertexInputState = &vertex_input,
			.pInputAssemblyState = &input_assembly,
			.pViewportState = &viewport,
			.pRasterizationState = &rasterization,
			.pMultisampleState = &multisample,
			.pDepthStencilState = &depth_stencil,
			.pColorBlendState = &color_blend,
			.pDynamicState = &dynamic,
			.layout = pipeline_layout,
			.renderPass = context.render_pass,
			.subpass = 0,
		};

		ok = vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &pipeline_info,
		                               nullptr, &pipeline) == VK_SUCCESS;
		if (!ok) {
			std::cerr << "Failed to create Vulkan graphics pipeline\n";
		}
	}

	// Шейдерные модули после создания пайплайна больше не нужны
	vkDestroyShaderModule(context.device, vert, nullptr);
	vkDestroyShaderModule(context.device, frag, nullptr);

	return ok;
}

void destroyResources() {
	auto& context = graphics::internal::context;

	if (pipeline != VK_NULL_HANDLE) {
		vkDestroyPipeline(context.device, pipeline, nullptr);
		pipeline = VK_NULL_HANDLE;
	}
	if (pipeline_layout != VK_NULL_HANDLE) {
		vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
		pipeline_layout = VK_NULL_HANDLE;
	}
	if (descriptor_pool != VK_NULL_HANDLE) {
		vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr); // освобождает и descriptor_set
		descriptor_pool = VK_NULL_HANDLE;
		descriptor_set = VK_NULL_HANDLE;
	}
	if (descriptor_set_layout != VK_NULL_HANDLE) {
		vkDestroyDescriptorSetLayout(context.device, descriptor_set_layout, nullptr);
		descriptor_set_layout = VK_NULL_HANDLE;
	}
	if (texture_sampler != VK_NULL_HANDLE) {
		vkDestroySampler(context.device, texture_sampler, nullptr);
		texture_sampler = VK_NULL_HANDLE;
	}
	if (texture_view != VK_NULL_HANDLE) {
		vkDestroyImageView(context.device, texture_view, nullptr);
		texture_view = VK_NULL_HANDLE;
	}
	if (texture_image != VK_NULL_HANDLE) {
		vmaDestroyImage(context.allocator, texture_image, texture_allocation);
		texture_image = VK_NULL_HANDLE;
		texture_allocation = VK_NULL_HANDLE;
	}

	destroyBuffer(model_buffer, model_allocation);
	destroyBuffer(scene_buffer, scene_allocation);
	destroyBuffer(vertex_buffer, vertex_allocation);
	destroyBuffer(index_buffer, index_allocation);
}

} // namespace

bool initialize() {
	auto& context = graphics::internal::context;

	std::vector<Vertex> vertices;
	std::vector<uint16_t> indices;
	generateOctahedron(vertices, indices);

	vertex_count = uint32_t(vertices.size());
	index_count = uint32_t(indices.size());

	// Смещение динамического uniform-буфера должно быть кратно minUniformBufferOffsetAlignment
	// (зависит от видеокарты), поэтому элементы массива ModelUBO располагаются с «шагом» model_stride
	VkPhysicalDeviceProperties properties;
	vkGetPhysicalDeviceProperties(context.physical_device, &properties);
	const VkDeviceSize alignment = properties.limits.minUniformBufferOffsetAlignment;
	model_stride = (sizeof(ModelUBO) + alignment - 1) / alignment * alignment;

	if (!uploadToDeviceBuffer(vertices.data(), vertices.size() * sizeof(Vertex),
	                          VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertex_buffer, vertex_allocation) ||
	    !uploadToDeviceBuffer(indices.data(), indices.size() * sizeof(uint16_t),
	                          VK_BUFFER_USAGE_INDEX_BUFFER_BIT, index_buffer, index_allocation) ||
	    !createHostBuffer(sizeof(SceneUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
	                      scene_buffer, scene_allocation) ||
	    !createHostBuffer(model_stride * model_count, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
	                      model_buffer, model_allocation) ||
	    !createTexture(texture_path) ||
	    !createDescriptors() ||
	    !createPipeline()) {
		destroyResources();
		return false;
	}

	return true;
}

void shutdown() {
	auto& context = graphics::internal::context;
	vkQueueWaitIdle(context.graphics_queue);

	destroyResources();
}

void update(double time) {
	current_time = time;

	ImGui::Begin("Camera and lighting");

	ImGui::Text("FPS: %.1f", double(ImGui::GetIO().Framerate));
	ImGui::Text("Vertices: %u, triangles: %u", vertex_count, index_count / 3);

	if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::DragFloat3("Position", settings.camera_position, 0.05f);
		ImGui::SliderFloat("Yaw", &settings.camera_yaw, -180.0f, 180.0f);
		ImGui::SliderFloat("Pitch", &settings.camera_pitch, -89.0f, 89.0f);
		ImGui::SliderFloat("FOV", &settings.camera_fov, 20.0f, 120.0f);
	}

	if (ImGui::CollapsingHeader("Directional light", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::SliderFloat("Azimuth", &settings.light_azimuth, -180.0f, 180.0f);
		ImGui::SliderFloat("Elevation", &settings.light_elevation, -90.0f, 90.0f);
		ImGui::ColorEdit3("Light color", settings.light_color);
		ImGui::SliderFloat("Intensity", &settings.light_intensity, 0.0f, 10.0f);
	}

	if (ImGui::CollapsingHeader("Ambient light", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::ColorEdit3("Ambient color", settings.ambient);
	}

	if (ImGui::CollapsingHeader("Material (Blinn-Phong)", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::Text("Albedo: texture %s", texture_path);
		ImGui::ColorEdit3("Specular color", settings.specular);
		ImGui::SliderFloat("Shininess", &settings.shininess, 1.0f, 256.0f);
	}

	ImGui::End();
}

void render(const graphics::internal::FrameData& fd) {
	if (fd.command_buffer == VK_NULL_HANDLE) {
		return;
	}

	auto& context = graphics::internal::context;
	const VkCommandBuffer cmd = fd.command_buffer;

	constexpr float deg_to_rad = pi / 180.0f;

	// --- Матрицы ---
	const float aspect = float(context.swapchain_extent.width) /
	                     float(context.swapchain_extent.height);

	// Модель: медленное вращение вокруг вертикальной оси, чтобы было видно всю текстуру
	const Mat4 model = rotationY(float(current_time) * 0.3f);

	// Камера: view-матрица является обратной к положению и повороту камеры
	const Mat4 view = rotationX(-settings.camera_pitch * deg_to_rad) *
	                  rotationY(-settings.camera_yaw * deg_to_rad) *
	                  translation(-settings.camera_position[0],
	                              -settings.camera_position[1],
	                              -settings.camera_position[2]);

	const Mat4 projection = perspective(settings.camera_fov * deg_to_rad, aspect, 0.1f, 100.0f);

	// --- Направление НА источник света из азимута и высоты ---
	const float azimuth = settings.light_azimuth * deg_to_rad;
	const float elevation = settings.light_elevation * deg_to_rad;
	const float light_dir[3] = {
		std::cos(elevation) * std::sin(azimuth),
		std::sin(elevation),
		std::cos(elevation) * std::cos(azimuth),
	};

	// --- Данные сцены ---
	SceneUBO scene{};
	scene.view_proj = projection * view;
	for (int i = 0; i < 3; ++i) {
		scene.camera_pos[i] = settings.camera_position[i];
		scene.light_dir[i] = light_dir[i];
		scene.light_color[i] = settings.light_color[i] * settings.light_intensity;
		scene.ambient[i] = settings.ambient[i];
	}

	// prepare() уже дождался окончания предыдущего кадра (fence), поэтому буферы
	// можно безопасно перезаписывать
	vmaCopyMemoryToAllocation(context.allocator, &scene, scene_allocation, 0, sizeof(scene));

	// --- Свойства моделей: элемент i массива лежит по смещению i * model_stride ---
	for (uint32_t i = 0; i < model_count; ++i) {
		ModelUBO object{};
		object.model = model;
		for (int c = 0; c < 3; ++c) {
			object.specular[c] = settings.specular[c];
		}
		object.specular[3] = settings.shininess;

		vmaCopyMemoryToAllocation(context.allocator, &object, model_allocation,
		                          i * model_stride, sizeof(object));
	}

	// --- Запись команд ---
	const VkCommandBufferBeginInfo begin = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	vkBeginCommandBuffer(cmd, &begin);

	VkClearValue clear_values[2] = {};
	clear_values[0].color = { { 0.05f, 0.06f, 0.09f, 1.0f } };
	clear_values[1].depthStencil = { 1.0f, 0 };

	const VkRenderPassBeginInfo render_pass_begin = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = context.render_pass,
		.framebuffer = fd.framebuffer,
		.renderArea = { .offset = { 0, 0 }, .extent = context.swapchain_extent },
		.clearValueCount = 2,
		.pClearValues = clear_values,
	};
	vkCmdBeginRenderPass(cmd, &render_pass_begin, VK_SUBPASS_CONTENTS_INLINE);

	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);

	const VkViewport viewport = {
		.x = 0.0f,
		.y = 0.0f,
		.width = float(context.swapchain_extent.width),
		.height = float(context.swapchain_extent.height),
		.minDepth = 0.0f,
		.maxDepth = 1.0f,
	};
	const VkRect2D scissor = { .offset = { 0, 0 }, .extent = context.swapchain_extent };
	vkCmdSetViewport(cmd, 0, 1, &viewport);
	vkCmdSetScissor(cmd, 0, 1, &scissor);

	const VkDeviceSize offset = 0;
	vkCmdBindVertexBuffers(cmd, 0, 1, &vertex_buffer, &offset);
	vkCmdBindIndexBuffer(cmd, index_buffer, 0, VK_INDEX_TYPE_UINT16);

	// Все модели используют ОДИН набор дескрипторов. Меняется только динамическое
	// смещение, которое указывает, какой элемент массива ModelUBO читает шейдер.
	for (uint32_t i = 0; i < model_count; ++i) {
		const uint32_t dynamic_offset = uint32_t(i * model_stride);

		vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
		                        0, 1, &descriptor_set, 1, &dynamic_offset);

		vkCmdDrawIndexed(cmd, index_count, 1, 0, 0, 0);
	}

	vkCmdEndRenderPass(cmd);
	vkEndCommandBuffer(cmd);
}

} // namespace application
