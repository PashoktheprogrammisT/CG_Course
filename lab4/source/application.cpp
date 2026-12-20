#include "application.hpp"

#ifndef GLM_FORCE_DEPTH_ZERO_TO_ONE
#define GLM_FORCE_DEPTH_ZERO_TO_ONE
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <iostream>
#include <memory>
#include <numbers>
#include <vector>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <imgui.h>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#include <stb_image.h>

namespace application {

namespace {

using graphics::internal::context;

struct Vertex {
	float position[3];
	float color[3];
	float normal[3];
	float uv[2];
};

struct Mesh {
	std::vector<Vertex> vertices;
	std::vector<uint32_t> indices;
};

inline Mesh generateTorus(float major_radius, float minor_radius,
                          uint32_t major_segments, uint32_t minor_segments) {
	Mesh mesh;
	const uint32_t row_size = minor_segments + 1;
	mesh.vertices.reserve(size_t(major_segments + 1) * row_size);
	mesh.indices.reserve(size_t(major_segments) * minor_segments * 6);

	constexpr float two_pi = 2.0f * std::numbers::pi_v<float>;
	const float extent = major_radius + minor_radius;

	for (uint32_t i = 0; i <= major_segments; ++i) {
		const float u = two_pi * float(i % major_segments) / float(major_segments);

		for (uint32_t j = 0; j <= minor_segments; ++j) {
			const float v = two_pi * float(j % minor_segments) / float(minor_segments);
			const float ring = major_radius + minor_radius * std::cos(v);

			Vertex vertex{};
			vertex.position[0] = ring * std::cos(u);
			vertex.position[1] = minor_radius * std::sin(v);
			vertex.position[2] = ring * std::sin(u);

			vertex.color[0] = vertex.position[0] / extent * 0.5f + 0.5f;
			vertex.color[1] = vertex.position[1] / minor_radius * 0.5f + 0.5f;
			vertex.color[2] = vertex.position[2] / extent * 0.5f + 0.5f;

			vertex.normal[0] = std::cos(v) * std::cos(u);
			vertex.normal[1] = std::sin(v);
			vertex.normal[2] = std::cos(v) * std::sin(u);
			vertex.uv[0] = float(i) / float(major_segments);
			vertex.uv[1] = float(j) / float(minor_segments);

			mesh.vertices.push_back(vertex);
		}
	}

	for (uint32_t i = 0; i < major_segments; ++i) {
		for (uint32_t j = 0; j < minor_segments; ++j) {
			const uint32_t a = i * row_size + j;
			const uint32_t b = a + row_size;
			const uint32_t c = b + 1;
			const uint32_t d = a + 1;

			mesh.indices.insert(mesh.indices.end(), { a, c, b });
			mesh.indices.insert(mesh.indices.end(), { a, d, c });
		}
	}

	return mesh;
}

enum Projection : int { Perspective = 0, Orthographic = 1 };
enum Trajectory : int { Circle = 0, Lissajous = 1, Trefoil = 2 };

struct Settings {
	int projection = Perspective;
	glm::vec3 camera_position = { 0.0f, 3.2f, 8.0f };
	float camera_yaw_deg = 0.0f;
	float camera_pitch_deg = -25.0f;
	float fov_deg = 45.0f;
	float ortho_half_height = 2.5f;
	float near_plane = 0.1f;
	float far_plane = 100.0f;

	glm::vec3 position = { 0.0f, 0.0f, 0.0f };
	glm::vec3 rotation_deg = { 20.0f, 0.0f, 0.0f };
	glm::vec3 scale = { 1.0f, 1.0f, 1.0f };
	bool uniform_scale = true;

	bool playing = true;
	float speed = 1.0f;
	bool move = true;
	int trajectory = Circle;
	float traj_radius = 1.2f;
	float traj_depth = 1.0f;
	int lissajous_freq[3] = { 3, 2, 5 };
	bool spin = true;
	float spin_speed_deg = 60.0f;
	glm::vec3 spin_axis = { 0.3f, 1.0f, 0.2f };

	glm::vec3 tint = { 1.0f, 1.0f, 1.0f };
	glm::vec3 specular_color = { 1.0f, 1.0f, 1.0f };
	float shininess = 32.0f;
	bool use_vertex_colors = true;
	bool use_texture = true;
	bool wireframe = false;

	glm::vec3 light_direction = { 0.45f, -1.0f, 0.38f };
	glm::vec3 light_color = { 1.0f, 1.0f, 1.0f };
	float light_intensity = 1.0f;

	glm::vec3 ambient_color = { 1.0f, 1.0f, 1.0f };
	float ambient_intensity = 0.15f;
	float shadow_half_extent = 7.0f;
	float shadow_bias = 1.5f;
};

Settings settings;
float animation_time = 0.0f;

struct alignas(16) UniformData {
	glm::mat4 model;
	glm::mat4 light_view_proj;
	glm::mat4 normal_matrix;
	glm::mat4 view;
	glm::mat4 proj;
	glm::vec4 tint;
	glm::vec4 params;
	glm::vec4 camera_position;
	glm::vec4 camera_forward;
	glm::vec4 light_direction;
	glm::vec4 light_color;
	glm::vec4 ambient;
	glm::vec4 specular;
};

constexpr float torus_major_radius = 1.0f;
constexpr float torus_minor_radius = 0.4f;
constexpr uint32_t torus_major_segments = 64;
constexpr uint32_t torus_minor_segments = 32;
constexpr float floor_height = -2.6f;
constexpr uint32_t floor_index_count = 6;
constexpr uint32_t model_count = 2;
constexpr VkExtent2D shadow_extent = { 2048, 2048 };

VkBuffer vertex_buffer;
VmaAllocation vertex_allocation;

VkBuffer index_buffer;
VmaAllocation index_allocation;
uint32_t torus_index_count;

VkBuffer uniform_buffer;
VmaAllocation uniform_allocation;
std::byte* uniform_mapped;
uint32_t uniform_stride;

constexpr VkFormat texture_format = VK_FORMAT_R8G8B8A8_SRGB;
VkImage texture_image;
VmaAllocation texture_allocation;
VkImageView texture_view;
VkSampler texture_sampler;

VkFormat shadow_format;
VkImage shadow_image;
VmaAllocation shadow_allocation;
VkImageView shadow_view;
VkSampler shadow_sampler;

VkDescriptorSetLayout descriptor_set_layout;
VkDescriptorPool descriptor_pool;
VkDescriptorSet descriptor_set;

VkPipelineLayout pipeline_layout;
VkPipeline pipeline_fill;
VkPipeline pipeline_wireframe;
VkPipeline pipeline_shadow;

constexpr VmaAllocationCreateInfo host_upload_memory = {
	.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
	         VMA_ALLOCATION_CREATE_MAPPED_BIT,
	.usage = VMA_MEMORY_USAGE_AUTO,
};

constexpr VmaAllocationCreateInfo device_local_memory = {
	.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
	.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
};

bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                  const VmaAllocationCreateInfo& memory, VkBuffer& buffer,
                  VmaAllocation& allocation, VmaAllocationInfo* result = nullptr) {
	const VkBufferCreateInfo buffer_info = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};

	if (vmaCreateBuffer(context.allocator, &buffer_info, &memory,
	                    &buffer, &allocation, result) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan buffer\n";
		return false;
	}

	return true;
}

constexpr VkImageSubresourceRange texture_subresources = {
	.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
	.levelCount = 1,
	.layerCount = 1,
};

void recordAssetCopies(VkCommandBuffer commands, VkBuffer staging, VkDeviceSize vertex_size,
                       VkDeviceSize index_size, VkExtent3D texture_extent) {
	const VkBufferCopy vertex_copy = { .size = vertex_size };
	const VkBufferCopy index_copy = { .srcOffset = vertex_size, .size = index_size };
	vkCmdCopyBuffer(commands, staging, vertex_buffer, 1, &vertex_copy);
	vkCmdCopyBuffer(commands, staging, index_buffer, 1, &index_copy);

	VkImageMemoryBarrier texture_barrier = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
		.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
		.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = texture_image,
		.subresourceRange = texture_subresources,
	};
	vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
	                     0, 0, nullptr, 0, nullptr, 1, &texture_barrier);

	const VkBufferImageCopy texture_copy = {
		.bufferOffset = vertex_size + index_size,
		.imageSubresource = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .layerCount = 1 },
		.imageExtent = texture_extent,
	};
	vkCmdCopyBufferToImage(commands, staging, texture_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
	                       1, &texture_copy);

	texture_barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
	texture_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
	texture_barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	texture_barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

	const VkBufferMemoryBarrier buffer_barriers[] = {
		{
			.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
			.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
			.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT,
			.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.buffer = vertex_buffer,
			.size = VK_WHOLE_SIZE,
		},
		{
			.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
			.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
			.dstAccessMask = VK_ACCESS_INDEX_READ_BIT,
			.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.buffer = index_buffer,
			.size = VK_WHOLE_SIZE,
		},
	};
	vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_TRANSFER_BIT,
	                     VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
	                     0, 0, nullptr, uint32_t(std::size(buffer_barriers)), buffer_barriers,
	                     1, &texture_barrier);
}

VkResult uploadAssets(VkBuffer staging, VkDeviceSize vertex_size, VkDeviceSize index_size,
                      VkExtent3D texture_extent) {
	const VkCommandPoolCreateInfo pool_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
		.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
		.queueFamilyIndex = context.graphics_queue_index,
	};
	VkCommandPool pool = VK_NULL_HANDLE;
	VkResult result = vkCreateCommandPool(context.device, &pool_info, nullptr, &pool);
	if (result != VK_SUCCESS) {
		return result;
	}

	const VkCommandBufferAllocateInfo allocation = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = pool,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 1,
	};
	const VkCommandBufferBeginInfo begin = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	VkCommandBuffer commands = VK_NULL_HANDLE;
	result = vkAllocateCommandBuffers(context.device, &allocation, &commands);
	if (result == VK_SUCCESS) {
		result = vkBeginCommandBuffer(commands, &begin);
	}
	if (result == VK_SUCCESS) {
		recordAssetCopies(commands, staging, vertex_size, index_size, texture_extent);
		result = vkEndCommandBuffer(commands);
	}
	if (result == VK_SUCCESS) {
		const VkSubmitInfo submit = {
			.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
			.commandBufferCount = 1,
			.pCommandBuffers = &commands,
		};
		result = vkQueueSubmit(context.graphics_queue, 1, &submit, VK_NULL_HANDLE);
	}
	if (result == VK_SUCCESS) {
		result = vkQueueWaitIdle(context.graphics_queue);
	}

	vkDestroyCommandPool(context.device, pool, nullptr);
	return result;
}

bool createAssets(const Mesh& mesh) {
	constexpr char texture_path[] = "textures/torus.png";
	int width = 0;
	int height = 0;
	const std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels(
		stbi_load(texture_path, &width, &height, nullptr, STBI_rgb_alpha), stbi_image_free);
	if (!pixels) {
		std::cerr << "Failed to decode " << texture_path << ": " << stbi_failure_reason() << '\n';
		return false;
	}

	const VkDeviceSize vertex_size = mesh.vertices.size() * sizeof(Vertex);
	const VkDeviceSize index_size = mesh.indices.size() * sizeof(uint32_t);
	if (!createBuffer(vertex_size, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
	                  device_local_memory, vertex_buffer, vertex_allocation) ||
	    !createBuffer(index_size, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
	                  device_local_memory, index_buffer, index_allocation)) {
		return false;
	}

	const VkExtent3D texture_extent = { uint32_t(width), uint32_t(height), 1 };
	const VkImageCreateInfo image_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = texture_format,
		.extent = texture_extent,
		.mipLevels = 1,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
		.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	};
	if (vmaCreateImage(context.allocator, &image_info, &device_local_memory,
	                   &texture_image, &texture_allocation, nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to allocate the albedo image\n";
		return false;
	}

	const VkDeviceSize texture_size = VkDeviceSize(width) * height * STBI_rgb_alpha;
	VkBuffer staging = VK_NULL_HANDLE;
	VmaAllocation staging_allocation = VK_NULL_HANDLE;
	VmaAllocationInfo staging_info{};
	if (!createBuffer(vertex_size + index_size + texture_size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
	                  host_upload_memory, staging, staging_allocation, &staging_info)) {
		return false;
	}

	auto* bytes = static_cast<std::byte*>(staging_info.pMappedData);
	std::memcpy(bytes, mesh.vertices.data(), vertex_size);
	std::memcpy(bytes + vertex_size, mesh.indices.data(), index_size);
	std::memcpy(bytes + vertex_size + index_size, pixels.get(), texture_size);
	VkResult result = vmaFlushAllocation(context.allocator, staging_allocation, 0, VK_WHOLE_SIZE);
	if (result == VK_SUCCESS) {
		result = uploadAssets(staging, vertex_size, index_size, texture_extent);
	}
	vmaDestroyBuffer(context.allocator, staging, staging_allocation);
	if (result != VK_SUCCESS) {
		std::cerr << "Failed to upload torus mesh and texture: " << result << '\n';
		return false;
	}

	const VkImageViewCreateInfo view_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = texture_image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = texture_format,
		.subresourceRange = texture_subresources,
	};
	const VkSamplerCreateInfo sampler_info = {
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_LINEAR,
		.minFilter = VK_FILTER_LINEAR,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
	};
	if (vkCreateImageView(context.device, &view_info, nullptr, &texture_view) != VK_SUCCESS ||
	    vkCreateSampler(context.device, &sampler_info, nullptr, &texture_sampler) != VK_SUCCESS) {
		std::cerr << "Failed to create the albedo image view or sampler\n";
		return false;
	}

	return true;
}

constexpr VkImageSubresourceRange shadow_subresources = {
	.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
	.levelCount = 1,
	.layerCount = 1,
};

VkFormat selectShadowFormat() {
	constexpr VkFormat candidates[] = { VK_FORMAT_D32_SFLOAT, VK_FORMAT_D16_UNORM };
	constexpr VkFormatFeatureFlags2 required = VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT |
	                                          VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT |
	                                          VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT;
	for (VkFormat format : candidates) {
		VkFormatProperties3 features = { .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3 };
		VkFormatProperties2 properties = {
			.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
			.pNext = &features,
		};
		vkGetPhysicalDeviceFormatProperties2(context.physical_device, format, &properties);
		if ((features.optimalTilingFeatures & required) == required) {
			return format;
		}
	}
	return VK_FORMAT_UNDEFINED;
}

bool createShadowMap() {
	shadow_format = selectShadowFormat();
	if (shadow_format == VK_FORMAT_UNDEFINED) {
		std::cerr << "No depth format supports shadow comparison sampling\n";
		return false;
	}

	const VkImageCreateInfo image_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = shadow_format,
		.extent = { shadow_extent.width, shadow_extent.height, 1 },
		.mipLevels = 1,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
	};
	if (vmaCreateImage(context.allocator, &image_info, &device_local_memory,
	                   &shadow_image, &shadow_allocation, nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to allocate the shadow map\n";
		return false;
	}

	const VkImageViewCreateInfo view_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = shadow_image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = shadow_format,
		.subresourceRange = shadow_subresources,
	};
	const VkSamplerCreateInfo sampler_info = {
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_NEAREST,
		.minFilter = VK_FILTER_NEAREST,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.compareEnable = VK_TRUE,
		.compareOp = VK_COMPARE_OP_LESS,
		.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
	};
	if (vkCreateImageView(context.device, &view_info, nullptr, &shadow_view) != VK_SUCCESS ||
	    vkCreateSampler(context.device, &sampler_info, nullptr, &shadow_sampler) != VK_SUCCESS) {
		std::cerr << "Failed to create the shadow map view or sampler\n";
		return false;
	}
	return true;
}

bool loadShaderModule(const char* path, VkShaderModule& module) {
	std::ifstream file(path, std::ios::binary | std::ios::ate);
	if (!file) {
		std::cerr << "Failed to open shader file '" << path
		          << "' (is the working directory the project root? was glslc found?)\n";
		return false;
	}

	const size_t size = size_t(file.tellg());
	std::vector<uint32_t> code((size + sizeof(uint32_t) - 1) / sizeof(uint32_t));
	file.seekg(0);
	file.read(reinterpret_cast<char*>(code.data()), std::streamsize(size));

	const VkShaderModuleCreateInfo module_info = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = size,
		.pCode = code.data(),	
	};

	if (vkCreateShaderModule(context.device, &module_info, nullptr, &module) != VK_SUCCESS) {
		std::cerr << "Failed to create shader module from '" << path << "'\n";
		return false;
	}

	return true;
}

bool createPipeline(VkShaderModule vert, VkShaderModule frag,
                    VkPolygonMode polygon_mode, VkPipeline& pipeline) {
	const bool shadow = frag == VK_NULL_HANDLE;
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
			.location = 0,
			.binding = 0,
			.format = VK_FORMAT_R32G32B32_SFLOAT,
			.offset = uint32_t(offsetof(Vertex, position)),
		},
		{
			.location = 1,
			.binding = 0,
			.format = VK_FORMAT_R32G32B32_SFLOAT,
			.offset = uint32_t(offsetof(Vertex, color)),
		},
		{
			.location = 2,
			.binding = 0,
			.format = VK_FORMAT_R32G32B32_SFLOAT,
			.offset = uint32_t(offsetof(Vertex, normal)),
		},
		{
			.location = 3,
			.binding = 0,
			.format = VK_FORMAT_R32G32_SFLOAT,
			.offset = uint32_t(offsetof(Vertex, uv)),
		},
	};

	const VkPipelineVertexInputStateCreateInfo vertex_input = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &binding,
		.vertexAttributeDescriptionCount = shadow ? 1u : uint32_t(std::size(attributes)),
		.pVertexAttributeDescriptions = attributes,
	};

	const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	};

	const VkPipelineViewportStateCreateInfo viewport = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.scissorCount = 1,
	};

	const VkPipelineRasterizationStateCreateInfo rasterization = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = polygon_mode,
		.cullMode = VK_CULL_MODE_NONE,
		.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
		.depthBiasEnable = shadow,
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
		VK_DYNAMIC_STATE_DEPTH_BIAS,
	};

	const VkPipelineDynamicStateCreateInfo dynamic = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = shadow ? 3u : 2u,
		.pDynamicStates = dynamic_states,
	};

	const VkPipelineRenderingCreateInfo shadow_rendering = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
		.depthAttachmentFormat = shadow_format,
	};
	const VkGraphicsPipelineCreateInfo pipeline_info = {
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.pNext = shadow ? &shadow_rendering : nullptr,
		.stageCount = shadow ? 1u : uint32_t(std::size(stages)),
		.pStages = stages,
		.pVertexInputState = &vertex_input,
		.pInputAssemblyState = &input_assembly,
		.pViewportState = &viewport,
		.pRasterizationState = &rasterization,
		.pMultisampleState = &multisample,
		.pDepthStencilState = &depth_stencil,
		.pColorBlendState = shadow ? nullptr : &color_blend,
		.pDynamicState = &dynamic,
		.layout = pipeline_layout,
		.renderPass = shadow ? VK_NULL_HANDLE : context.render_pass,
		.subpass = 0,
	};

	if (vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &pipeline_info,
	                              nullptr, &pipeline) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan graphics pipeline\n";
		return false;
	}

	return true;
}

bool createResources() {
	Mesh mesh = generateTorus(torus_major_radius, torus_minor_radius,
	                         torus_major_segments, torus_minor_segments);
	torus_index_count = uint32_t(mesh.indices.size());
	const uint32_t floor_vertex = uint32_t(mesh.vertices.size());
	const Vertex floor[] = {
		{ { -5.0f, 0.0f, -5.0f }, { 1, 1, 1 }, { 0, 1, 0 }, { 0, 0 } },
		{ {  5.0f, 0.0f, -5.0f }, { 1, 1, 1 }, { 0, 1, 0 }, { 1, 0 } },
		{ {  5.0f, 0.0f,  5.0f }, { 1, 1, 1 }, { 0, 1, 0 }, { 1, 1 } },
		{ { -5.0f, 0.0f,  5.0f }, { 1, 1, 1 }, { 0, 1, 0 }, { 0, 1 } },
	};
	mesh.vertices.insert(mesh.vertices.end(), std::begin(floor), std::end(floor));
	mesh.indices.insert(mesh.indices.end(), {
		floor_vertex, floor_vertex + 2, floor_vertex + 1,
		floor_vertex, floor_vertex + 3, floor_vertex + 2,
	});

	if (!createAssets(mesh) || !createShadowMap()) {
		return false;
	}

	VkPhysicalDeviceProperties properties{};
	vkGetPhysicalDeviceProperties(context.physical_device, &properties);
	const VkDeviceSize alignment = properties.limits.minUniformBufferOffsetAlignment;
	uniform_stride = uint32_t((sizeof(UniformData) + alignment - 1) & ~(alignment - 1));
	VmaAllocationInfo uniform_info{};
	if (!createBuffer(VkDeviceSize(uniform_stride) * model_count, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
	                  host_upload_memory, uniform_buffer, uniform_allocation, &uniform_info)) {
		return false;
	}
	uniform_mapped = static_cast<std::byte*>(uniform_info.pMappedData);

	constexpr VkShaderStageFlags shader_stages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
	const VkDescriptorSetLayoutBinding layout_bindings[] = {
		{ 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, shader_stages, nullptr },
		{ 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
		{ 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
	};

	const VkDescriptorSetLayoutCreateInfo layout_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = uint32_t(std::size(layout_bindings)),
		.pBindings = layout_bindings,
	};

	if (vkCreateDescriptorSetLayout(context.device, &layout_info, nullptr,
	                                &descriptor_set_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan descriptor set layout\n";
		return false;
	}

	const VkDescriptorPoolSize pool_sizes[] = {
		{ VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1 },
		{ VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2 },
	};

	const VkDescriptorPoolCreateInfo pool_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = 1,
		.poolSizeCount = uint32_t(std::size(pool_sizes)),
		.pPoolSizes = pool_sizes,
	};

	if (vkCreateDescriptorPool(context.device, &pool_info, nullptr,
	                           &descriptor_pool) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan descriptor pool\n";
		return false;
	}

	const VkDescriptorSetAllocateInfo set_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = descriptor_pool,
		.descriptorSetCount = 1,
		.pSetLayouts = &descriptor_set_layout,
	};

	if (vkAllocateDescriptorSets(context.device, &set_info, &descriptor_set) != VK_SUCCESS) {
		std::cerr << "Failed to allocate Vulkan descriptor set\n";
		return false;
	}

	const VkDescriptorBufferInfo buffer_info = {
		.buffer = uniform_buffer,
		.range = sizeof(UniformData),
	};
	const VkDescriptorImageInfo texture_info = {
		.sampler = texture_sampler,
		.imageView = texture_view,
		.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
	};
	const VkDescriptorImageInfo shadow_info = {
		.sampler = shadow_sampler,
		.imageView = shadow_view,
		.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
	};
	const VkWriteDescriptorSet writes[] = {
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = descriptor_set,
			.dstBinding = 0,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
			.pBufferInfo = &buffer_info,
		},
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = descriptor_set,
			.dstBinding = 1,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.pImageInfo = &texture_info,
		},
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = descriptor_set,
			.dstBinding = 2,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.pImageInfo = &shadow_info,
		},
	};

	vkUpdateDescriptorSets(context.device, uint32_t(std::size(writes)), writes, 0, nullptr);

	const VkPipelineLayoutCreateInfo layout_create_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 1,
		.pSetLayouts = &descriptor_set_layout,
	};

	if (vkCreatePipelineLayout(context.device, &layout_create_info, nullptr,
	                           &pipeline_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan pipeline layout\n";
		return false;
	}

	VkShaderModule vert = VK_NULL_HANDLE;
	VkShaderModule frag = VK_NULL_HANDLE;
	VkShaderModule shadow_vert = VK_NULL_HANDLE;

	const bool ok = loadShaderModule("shaders/torus.vert.spv", vert) &&
	                loadShaderModule("shaders/torus.frag.spv", frag) &&
	                loadShaderModule("shaders/shadow.vert.spv", shadow_vert) &&
	                createPipeline(vert, frag, VK_POLYGON_MODE_FILL, pipeline_fill) &&
	                createPipeline(vert, frag, VK_POLYGON_MODE_LINE, pipeline_wireframe) &&
	                createPipeline(shadow_vert, VK_NULL_HANDLE, VK_POLYGON_MODE_FILL, pipeline_shadow);

	vkDestroyShaderModule(context.device, vert, nullptr);
	vkDestroyShaderModule(context.device, frag, nullptr);
	vkDestroyShaderModule(context.device, shadow_vert, nullptr);

	return ok;
}

glm::vec3 trajectoryPoint(float t) {
	const Settings& s = settings;

	switch (s.trajectory) {
	case Circle:
		return { std::cos(t), std::sin(t), 0.0f };

	case Lissajous:
		return {
			std::sin(float(s.lissajous_freq[0]) * t + std::numbers::pi_v<float> * 0.5f),
			std::sin(float(s.lissajous_freq[1]) * t),
			std::sin(float(s.lissajous_freq[2]) * t),
		};

	case Trefoil:
	default:
		return glm::vec3(std::sin(t) + 2.0f * std::sin(2.0f * t),
		                 std::cos(t) - 2.0f * std::cos(2.0f * t),
		                 -std::sin(3.0f * t)) / 3.0f;
	}
}

glm::vec3 cameraForward() {
	const float yaw = glm::radians(settings.camera_yaw_deg);
	const float pitch = glm::radians(settings.camera_pitch_deg);

	return {
		std::sin(yaw) * std::cos(pitch),
		std::sin(pitch),
		-std::cos(yaw) * std::cos(pitch),
	};
}

glm::mat4 buildModelMatrix() {
	const Settings& s = settings;

	glm::vec3 offset(0.0f);
	if (s.move) {
		const glm::vec3 p = trajectoryPoint(animation_time);
		offset = glm::vec3(p.x * s.traj_radius, p.y * s.traj_radius, p.z * s.traj_depth);
	}

	glm::mat4 model = glm::translate(glm::mat4(1.0f), s.position + offset);

	if (s.spin) {
		glm::vec3 axis = s.spin_axis;
		if (glm::length(axis) < 1e-4f) {
			axis = glm::vec3(0.0f, 1.0f, 0.0f);
		}
		const float angle = animation_time * glm::radians(s.spin_speed_deg);
		model = glm::rotate(model, angle, glm::normalize(axis));
	}

	model = glm::rotate(model, glm::radians(s.rotation_deg.z), glm::vec3(0.0f, 0.0f, 1.0f));
	model = glm::rotate(model, glm::radians(s.rotation_deg.y), glm::vec3(0.0f, 1.0f, 0.0f));
	model = glm::rotate(model, glm::radians(s.rotation_deg.x), glm::vec3(1.0f, 0.0f, 0.0f));
	model = glm::scale(model, s.scale);

	return model;
}

UniformData buildUniforms(float aspect) {
	const Settings& s = settings;

	UniformData u{};
	u.model = buildModelMatrix();
	u.normal_matrix = glm::mat4(glm::transpose(glm::inverse(glm::mat3(u.model))));

	const glm::vec3 forward = cameraForward();
	u.view = glm::lookAt(s.camera_position, s.camera_position + forward,
	                     glm::vec3(0.0f, 1.0f, 0.0f));

	if (s.projection == Perspective) {
		u.proj = glm::perspective(glm::radians(s.fov_deg), aspect, s.near_plane, s.far_plane);
	} else {
		const float h = s.ortho_half_height;
		u.proj = glm::ortho(-h * aspect, h * aspect, -h, h, s.near_plane, s.far_plane);
	}

	u.proj[1][1] *= -1.0f;

	u.tint = glm::vec4(s.tint, 1.0f);
	u.params = glm::vec4(s.use_vertex_colors ? 1.0f : 0.0f,
	                     s.projection == Orthographic ? 1.0f : 0.0f,
	                     s.use_texture ? 1.0f : 0.0f, 0.0f);
	u.camera_position = glm::vec4(s.camera_position, 1.0f);
	u.camera_forward = glm::vec4(forward, 0.0f);

	glm::vec3 light_dir = s.light_direction;
	if (glm::length(light_dir) < 1e-4f) {
		light_dir = glm::vec3(0.0f, 0.0f, -1.0f);
	}
	light_dir = glm::normalize(light_dir);
	u.light_direction = glm::vec4(light_dir, 0.0f);
	u.light_color = glm::vec4(s.light_color, s.light_intensity);
	u.ambient = glm::vec4(s.ambient_color, s.ambient_intensity);
	u.specular = glm::vec4(s.specular_color, s.shininess);

	const float h = s.shadow_half_extent;
	const float distance = h + 12.0f;
	const glm::vec3 center(0.0f, floor_height * 0.5f, 0.0f);
	const glm::vec3 up = std::abs(light_dir.y) > 0.99f
		? glm::vec3(0.0f, 0.0f, 1.0f) : glm::vec3(0.0f, 1.0f, 0.0f);
	const glm::mat4 light_view = glm::lookAt(center - light_dir * distance, center, up);
	glm::mat4 light_proj = glm::ortho(-h, h, -h, h, 0.1f, 2.0f * distance);
	light_proj[1][1] *= -1.0f;
	u.light_view_proj = light_proj * light_view;

	return u;
}

void drawUI() {
	Settings& s = settings;

	ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_FirstUseEver);
	ImGui::SetNextWindowSize(ImVec2(400.0f, 700.0f), ImGuiCond_FirstUseEver);
	ImGui::Begin("Torus - Lab 4");

	ImGui::Checkbox("Use albedo texture", &s.use_texture);

	if (ImGui::CollapsingHeader("Camera and projection", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::RadioButton("Perspective", &s.projection, Perspective);
		ImGui::SameLine();
		ImGui::RadioButton("Orthographic", &s.projection, Orthographic);

		ImGui::SliderFloat3("Camera position", &s.camera_position.x, -20.0f, 20.0f);
		ImGui::SliderFloat("Camera yaw (deg)", &s.camera_yaw_deg, -180.0f, 180.0f);
		ImGui::SliderFloat("Camera pitch (deg)", &s.camera_pitch_deg, -89.0f, 89.0f);
		if (s.projection == Perspective) {
			ImGui::SliderFloat("FOV (deg)", &s.fov_deg, 20.0f, 120.0f);
		} else {
			ImGui::SliderFloat("Ortho half-height", &s.ortho_half_height, 0.5f, 10.0f);
		}
		ImGui::SliderFloat("Near", &s.near_plane, 0.01f, 5.0f);
		ImGui::SliderFloat("Far", &s.far_plane, 10.0f, 200.0f);

		if (ImGui::Button("Reset camera")) {
			const Settings defaults;
			s.camera_position = defaults.camera_position;
			s.camera_yaw_deg = defaults.camera_yaw_deg;
			s.camera_pitch_deg = defaults.camera_pitch_deg;
		}
	}

	if (ImGui::CollapsingHeader("Lighting", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::SeparatorText("Directional light");
		ImGui::SliderFloat3("Direction", &s.light_direction.x, -1.0f, 1.0f);
		ImGui::ColorEdit3("Light color", &s.light_color.x);
		ImGui::SliderFloat("Light intensity", &s.light_intensity, 0.0f, 5.0f);
		ImGui::SliderFloat("Shadow half-width", &s.shadow_half_extent, 2.0f, 18.0f);
		ImGui::SliderFloat("Depth bias", &s.shadow_bias, 0.0f, 8.0f);

		ImGui::SeparatorText("Ambient light");
		ImGui::ColorEdit3("Ambient color", &s.ambient_color.x);
		ImGui::SliderFloat("Ambient intensity", &s.ambient_intensity, 0.0f, 1.0f);
	}

	if (ImGui::CollapsingHeader("Transform", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::SliderFloat3("Position", &s.position.x, -4.0f, 4.0f);
		ImGui::SliderFloat3("Rotation (deg)", &s.rotation_deg.x, -180.0f, 180.0f);

		ImGui::Checkbox("Uniform scale", &s.uniform_scale);
		if (s.uniform_scale) {
			float uniform = s.scale.x;
			if (ImGui::SliderFloat("Scale", &uniform, 0.1f, 3.0f)) {
				s.scale = glm::vec3(uniform);
			}
		} else {
			ImGui::SliderFloat3("Scale XYZ", &s.scale.x, 0.1f, 3.0f);
		}

		if (ImGui::Button("Reset transform")) {
			s.position = glm::vec3(0.0f);
			s.rotation_deg = glm::vec3(0.0f);
			s.scale = glm::vec3(1.0f);
		}
	}

	if (ImGui::CollapsingHeader("Animation", ImGuiTreeNodeFlags_DefaultOpen)) {
		if (ImGui::Button(s.playing ? "Pause" : "Play")) {
			s.playing = !s.playing;
		}
		ImGui::SameLine();
		if (ImGui::Button("Restart")) {
			animation_time = 0.0f;
		}

		ImGui::SliderFloat("Speed", &s.speed, 0.0f, 5.0f);

		ImGui::Checkbox("Move along trajectory", &s.move);
		const char* trajectory_names[] = { "Circle", "Lissajous 3D", "Trefoil knot" };
		ImGui::Combo("Trajectory", &s.trajectory, trajectory_names, int(std::size(trajectory_names)));
		ImGui::SliderFloat("Radius (X/Y)", &s.traj_radius, 0.0f, 4.0f);
		ImGui::SliderFloat("Depth amplitude (Z)", &s.traj_depth, 0.0f, 3.0f);
		if (s.trajectory == Lissajous) {
			ImGui::SliderInt3("Frequencies XYZ", s.lissajous_freq, 1, 7);
		}

		ImGui::Checkbox("Spin", &s.spin);
		ImGui::SliderFloat("Spin speed (deg/s)", &s.spin_speed_deg, -360.0f, 360.0f);
		ImGui::DragFloat3("Spin axis", &s.spin_axis.x, 0.01f, -1.0f, 1.0f);

		glm::vec3 offset(0.0f);
		if (s.move) {
			const glm::vec3 p = trajectoryPoint(animation_time);
			offset = glm::vec3(p.x * s.traj_radius, p.y * s.traj_radius, p.z * s.traj_depth);
		}
		const glm::vec3 currentPos = s.position + offset;
		ImGui::TextDisabled("Current position: (%.2f, %.2f, %.2f)", 
		                    double(currentPos.x), double(currentPos.y), double(currentPos.z));
	}

	if (ImGui::CollapsingHeader("Material", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::BeginDisabled(s.use_texture);
		ImGui::ColorEdit3("Albedo", &s.tint.x);
		ImGui::Checkbox("Procedural vertex colors (multiplied by Albedo)", &s.use_vertex_colors);
		ImGui::EndDisabled();
		ImGui::ColorEdit3("Specular color", &s.specular_color.x);
		ImGui::SliderFloat("Shininess", &s.shininess, 1.0f, 256.0f, "%.1f", ImGuiSliderFlags_Logarithmic);
		ImGui::Checkbox("Wireframe", &s.wireframe);
	}

	ImGui::End();
}

void setViewport(VkCommandBuffer cb, VkExtent2D extent) {
	const VkViewport viewport = {
		.width = float(extent.width),
		.height = float(extent.height),
		.maxDepth = 1.0f,
	};
	const VkRect2D scissor = { .extent = extent };
	vkCmdSetViewport(cb, 0, 1, &viewport);
	vkCmdSetScissor(cb, 0, 1, &scissor);
}

void drawScene(VkCommandBuffer cb, VkPipeline torus_pipeline, VkPipeline floor_pipeline) {
	const VkDeviceSize vertex_offset = 0;
	vkCmdBindVertexBuffers(cb, 0, 1, &vertex_buffer, &vertex_offset);
	vkCmdBindIndexBuffer(cb, index_buffer, 0, VK_INDEX_TYPE_UINT32);

	const VkPipeline pipelines[] = { torus_pipeline, floor_pipeline };
	const uint32_t counts[] = { torus_index_count, floor_index_count };
	uint32_t first_index = 0;
	for (uint32_t i = 0; i < model_count; ++i) {
		const uint32_t model_offset = i * uniform_stride;
		vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines[i]);
		vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
		                        0, 1, &descriptor_set, 1, &model_offset);
		vkCmdDrawIndexed(cb, counts[i], 1, first_index, 0, 0);
		first_index += counts[i];
	}
}

void renderShadowMap(VkCommandBuffer cb) {
	constexpr VkPipelineStageFlags depth_stages = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
	                                              VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
	VkImageMemoryBarrier barrier = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
		                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
		.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
		.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = shadow_image,
		.subresourceRange = shadow_subresources,
	};
	vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, depth_stages,
	                     0, 0, nullptr, 0, nullptr, 1, &barrier);

	const VkRenderingAttachmentInfo depth_attachment = {
		.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
		.imageView = shadow_view,
		.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
		.storeOp = VK_ATTACHMENT_STORE_OP_STORE,
		.clearValue = { .depthStencil = { 1.0f, 0 } },
	};
	const VkRenderingInfo rendering = {
		.sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
		.renderArea = { .extent = shadow_extent },
		.layerCount = 1,
		.pDepthAttachment = &depth_attachment,
	};

	vkCmdBeginRendering(cb, &rendering);
	setViewport(cb, shadow_extent);
	vkCmdSetDepthBias(cb, settings.shadow_bias, 0.0f, settings.shadow_bias);
	drawScene(cb, pipeline_shadow, pipeline_shadow);
	vkCmdEndRendering(cb);

	barrier.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
	barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
	barrier.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
	barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	vkCmdPipelineBarrier(cb, depth_stages, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
	                     0, 0, nullptr, 0, nullptr, 1, &barrier);
}

} // namespace

bool initialize() {
	if (!createResources()) {
		shutdown();
		return false;
	}

	return true;
}

void shutdown() {
	vkQueueWaitIdle(context.graphics_queue);

	vkDestroyPipeline(context.device, pipeline_shadow, nullptr);
	vkDestroyPipeline(context.device, pipeline_wireframe, nullptr);
	vkDestroyPipeline(context.device, pipeline_fill, nullptr);
	vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);

	vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
	vkDestroyDescriptorSetLayout(context.device, descriptor_set_layout, nullptr);

	vkDestroySampler(context.device, shadow_sampler, nullptr);
	vkDestroyImageView(context.device, shadow_view, nullptr);
	vmaDestroyImage(context.allocator, shadow_image, shadow_allocation);
	vkDestroySampler(context.device, texture_sampler, nullptr);
	vkDestroyImageView(context.device, texture_view, nullptr);
	vmaDestroyImage(context.allocator, texture_image, texture_allocation);
	vmaDestroyBuffer(context.allocator, uniform_buffer, uniform_allocation);
	vmaDestroyBuffer(context.allocator, index_buffer, index_allocation);
	vmaDestroyBuffer(context.allocator, vertex_buffer, vertex_allocation);

	pipeline_shadow = VK_NULL_HANDLE;
	pipeline_wireframe = VK_NULL_HANDLE;
	pipeline_fill = VK_NULL_HANDLE;
	pipeline_layout = VK_NULL_HANDLE;
	descriptor_pool = VK_NULL_HANDLE;
	descriptor_set_layout = VK_NULL_HANDLE;
	shadow_sampler = VK_NULL_HANDLE;
	shadow_view = VK_NULL_HANDLE;
	shadow_image = VK_NULL_HANDLE;
	shadow_allocation = VK_NULL_HANDLE;
	texture_sampler = VK_NULL_HANDLE;
	texture_view = VK_NULL_HANDLE;
	texture_image = VK_NULL_HANDLE;
	texture_allocation = VK_NULL_HANDLE;
	uniform_buffer = VK_NULL_HANDLE;
	index_buffer = VK_NULL_HANDLE;
	vertex_buffer = VK_NULL_HANDLE;
}

void update(double time) {
	static double last_time = time;
	const float dt = std::min(float(time - last_time), 0.1f);
	last_time = time;

	if (settings.playing) {
		animation_time += dt * settings.speed;
	}

	drawUI();
}

void render(const graphics::internal::FrameData& fd) {
	if (fd.command_buffer == VK_NULL_HANDLE) {
		return;
	}

	const VkExtent2D extent = context.swapchain_extent;

	const float aspect = float(extent.width) / float(std::max(extent.height, 1u));
	const UniformData torus = buildUniforms(aspect);
	UniformData floor = torus;
	floor.model = glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, floor_height, 0.0f));
	floor.normal_matrix = glm::mat4(1.0f);
	floor.tint = glm::vec4(0.42f, 0.45f, 0.48f, 1.0f);
	floor.params.x = 0.0f;
	floor.params.z = 0.0f;
	floor.specular = glm::vec4(0.0f, 0.0f, 0.0f, 32.0f);
	std::memcpy(uniform_mapped, &torus, sizeof(torus));
	std::memcpy(uniform_mapped + uniform_stride, &floor, sizeof(floor));
	vmaFlushAllocation(context.allocator, uniform_allocation, 0, VK_WHOLE_SIZE);

	VkCommandBuffer cb = fd.command_buffer;

	vkResetCommandBuffer(cb, 0);

	const VkCommandBufferBeginInfo begin = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};

	vkBeginCommandBuffer(cb, &begin);

	renderShadowMap(cb);

	VkClearValue clear_values[2]{};
	clear_values[0].color = { { 0.05f, 0.06f, 0.09f, 1.0f } };
	clear_values[1].depthStencil = { 1.0f, 0 };

	const VkRenderPassBeginInfo render_pass_begin = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = context.render_pass,
		.framebuffer = fd.framebuffer,
		.renderArea = { .offset = { 0, 0 }, .extent = extent },
		.clearValueCount = uint32_t(std::size(clear_values)),
		.pClearValues = clear_values,
	};

	vkCmdBeginRenderPass(cb, &render_pass_begin, VK_SUBPASS_CONTENTS_INLINE);

	setViewport(cb, extent);
	drawScene(cb, settings.wireframe ? pipeline_wireframe : pipeline_fill, pipeline_fill);

	vkCmdEndRenderPass(cb);

	vkEndCommandBuffer(cb);
}

} // namespace application
