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
#include <numbers>
#include <vector>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <imgui.h>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_BMP
#define STBI_ONLY_TGA
#define STBI_ONLY_GIF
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
	const uint32_t columns = minor_segments + 1;
	mesh.vertices.reserve(size_t(major_segments + 1) * columns);
	mesh.indices.reserve(size_t(major_segments) * minor_segments * 6);

	constexpr float two_pi = 2.0f * std::numbers::pi_v<float>;
	const float extent = major_radius + minor_radius;

	for (uint32_t i = 0; i <= major_segments; ++i) {
		const float tu = float(i) / float(major_segments);
		const float u = two_pi * tu;

		for (uint32_t j = 0; j <= minor_segments; ++j) {
			const float tv = float(j) / float(minor_segments);
			const float v = two_pi * tv;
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

			vertex.uv[0] = tu;
			vertex.uv[1] = tv;

			mesh.vertices.push_back(vertex);
		}
	}

	for (uint32_t i = 0; i < major_segments; ++i) {
		for (uint32_t j = 0; j < minor_segments; ++j) {
			const uint32_t a = i * columns + j;
			const uint32_t b = (i + 1) * columns + j;
			const uint32_t c = (i + 1) * columns + (j + 1);
			const uint32_t d = i * columns + (j + 1);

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
	glm::vec3 camera_position = { 0.0f, 0.0f, 6.0f };
	float camera_yaw_deg = 0.0f;
	float camera_pitch_deg = 0.0f;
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
	bool use_texture = true;
	bool use_vertex_colors = false;
	bool wireframe = false;

	glm::vec3 light_direction = { -0.4f, -0.6f, -1.0f };
	glm::vec3 light_color = { 1.0f, 1.0f, 1.0f };
	float light_intensity = 1.0f;

	glm::vec3 ambient_color = { 1.0f, 1.0f, 1.0f };
	float ambient_intensity = 0.15f;
};

Settings settings;
float animation_time = 0.0f;

struct SceneData {
	glm::mat4 view;
	glm::mat4 proj;
	glm::vec4 camera_position;
	glm::vec4 camera_forward;
	glm::vec4 light_direction;
	glm::vec4 light_color;
	glm::vec4 ambient;
	glm::vec4 params;
};

struct ModelData {
	glm::mat4 model;
	glm::mat4 normal_matrix;
	glm::vec4 tint;
	glm::vec4 params;
	glm::vec4 specular;
};

constexpr uint32_t max_objects = 16;
constexpr char albedo_texture_path[] = "textures/albedo.png";

constexpr float torus_major_radius = 1.0f;
constexpr float torus_minor_radius = 0.4f;
constexpr uint32_t torus_major_segments = 64;
constexpr uint32_t torus_minor_segments = 32;

VkBuffer vertex_buffer;
VmaAllocation vertex_allocation;

VkBuffer index_buffer;
VmaAllocation index_allocation;
uint32_t index_count;

VkBuffer scene_buffer;
VmaAllocation scene_allocation;
void* scene_mapped;

VkBuffer model_buffer;
VmaAllocation model_allocation;
void* model_mapped;
VkDeviceSize model_stride;

VkImage albedo_image;
VmaAllocation albedo_allocation;
VkImageView albedo_view;
VkSampler albedo_sampler;
int albedo_width, albedo_height;
uint32_t albedo_mip_levels = 1;

VkCommandPool transfer_pool;

VkDescriptorSetLayout descriptor_set_layout;
VkDescriptorPool descriptor_pool;
VkDescriptorSet descriptor_set;

VkPipelineLayout pipeline_layout;
VkPipeline pipeline_fill;
VkPipeline pipeline_wireframe;

bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, const void* data,
                  VkBuffer& buffer, VmaAllocation& allocation, void** mapped) {
	const VkBufferCreateInfo buffer_info = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};

	const VmaAllocationCreateInfo allocation_info = {
		.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
		         VMA_ALLOCATION_CREATE_MAPPED_BIT,
		.usage = VMA_MEMORY_USAGE_AUTO,
	};

	VmaAllocationInfo result{};
	if (vmaCreateBuffer(context.allocator, &buffer_info, &allocation_info,
	                    &buffer, &allocation, &result) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan buffer\n";
		return false;
	}

	if (data != nullptr) {
		std::memcpy(result.pMappedData, data, size_t(size));
		vmaFlushAllocation(context.allocator, allocation, 0, VK_WHOLE_SIZE);
	}

	if (mapped != nullptr) {
		*mapped = result.pMappedData;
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
		.vertexAttributeDescriptionCount = uint32_t(std::size(attributes)),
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
		.dynamicStateCount = uint32_t(std::size(dynamic_states)),
		.pDynamicStates = dynamic_states,
	};

	const VkGraphicsPipelineCreateInfo pipeline_info = {
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.stageCount = uint32_t(std::size(stages)),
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

	if (vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &pipeline_info,
	                              nullptr, &pipeline) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan graphics pipeline\n";
		return false;
	}

	return true;
}

template <typename F>
bool submitOneTime(F&& record) {
	const VkCommandBufferAllocateInfo allocate = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = transfer_pool,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 1,
	};

	VkCommandBuffer cb = VK_NULL_HANDLE;
	if (vkAllocateCommandBuffers(context.device, &allocate, &cb) != VK_SUCCESS) {
		std::cerr << "Failed to allocate one-time command buffer\n";
		return false;
	}

	const VkCommandBufferBeginInfo begin = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};

	vkBeginCommandBuffer(cb, &begin);
	record(cb);
	vkEndCommandBuffer(cb);

	const VkSubmitInfo submit = {
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		.commandBufferCount = 1,
		.pCommandBuffers = &cb,
	};

	const bool ok = vkQueueSubmit(context.graphics_queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS;
	if (ok) {
		vkQueueWaitIdle(context.graphics_queue);
	} else {
		std::cerr << "Failed to submit one-time command buffer\n";
	}

	vkFreeCommandBuffers(context.device, transfer_pool, 1, &cb);
	return ok;
}

bool createDeviceLocalBuffer(VkDeviceSize size, VkBufferUsageFlags usage, const void* data,
                             VkBuffer& buffer, VmaAllocation& allocation) {
	VkBuffer staging = VK_NULL_HANDLE;
	VmaAllocation staging_allocation = VK_NULL_HANDLE;

	if (!createBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, data,
	                  staging, staging_allocation, nullptr)) {
		return false;
	}

	const VkBufferCreateInfo buffer_info = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};

	const VmaAllocationCreateInfo allocation_info = {
		.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
	};

	bool ok = vmaCreateBuffer(context.allocator, &buffer_info, &allocation_info,
	                          &buffer, &allocation, nullptr) == VK_SUCCESS;
	if (!ok) {
		std::cerr << "Failed to create device local Vulkan buffer\n";
	} else {
		ok = submitOneTime([&](VkCommandBuffer cb) {
			const VkBufferCopy region = { .srcOffset = 0, .dstOffset = 0, .size = size };
			vkCmdCopyBuffer(cb, staging, buffer, 1, &region);
		});
	}

	vmaDestroyBuffer(context.allocator, staging, staging_allocation);
	return ok;
}

void imageBarrier(VkCommandBuffer cb, VkImage image, VkImageLayout old_layout,
                  VkImageLayout new_layout, VkAccessFlags src_access, VkAccessFlags dst_access,
                  VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage,
                  uint32_t base_mip, uint32_t mip_count) {
	const VkImageMemoryBarrier barrier = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = src_access,
		.dstAccessMask = dst_access,
		.oldLayout = old_layout,
		.newLayout = new_layout,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = image,
		.subresourceRange = {
			.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
			.baseMipLevel = base_mip,
			.levelCount = mip_count,
			.baseArrayLayer = 0,
			.layerCount = 1,
		},
	};

	vkCmdPipelineBarrier(cb, src_stage, dst_stage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

bool createAlbedoTexture(const char* path) {
	int channels = 0;
	stbi_uc* pixels = stbi_load(path, &albedo_width, &albedo_height, &channels, STBI_rgb_alpha);
	if (pixels == nullptr) {
		std::cerr << "Failed to load texture '" << path << "': " << stbi_failure_reason()
		          << " (is the working directory the project root?)\n";
		return false;
	}

	const VkFormat format = VK_FORMAT_R8G8B8A8_SRGB;
	const VkDeviceSize size = VkDeviceSize(albedo_width) * VkDeviceSize(albedo_height) * 4;

	VkFormatProperties format_properties{};
	vkGetPhysicalDeviceFormatProperties(context.physical_device, format, &format_properties);
	const VkFormatFeatureFlags mip_features = VK_FORMAT_FEATURE_BLIT_SRC_BIT |
	                                          VK_FORMAT_FEATURE_BLIT_DST_BIT |
	                                          VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
	const bool can_generate_mips =
		(format_properties.optimalTilingFeatures & mip_features) == mip_features;

	albedo_mip_levels = 1;
	if (can_generate_mips) {
		albedo_mip_levels = uint32_t(std::floor(std::log2(float(std::max(albedo_width, albedo_height))))) + 1;
	}

	VkBuffer staging = VK_NULL_HANDLE;
	VmaAllocation staging_allocation = VK_NULL_HANDLE;
	const bool staged = createBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, pixels,
	                                 staging, staging_allocation, nullptr);
	stbi_image_free(pixels);
	if (!staged) {
		return false;
	}

	const VkImageCreateInfo image_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = format,
		.extent = { uint32_t(albedo_width), uint32_t(albedo_height), 1 },
		.mipLevels = albedo_mip_levels,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
		         VK_IMAGE_USAGE_SAMPLED_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
		.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	};

	const VmaAllocationCreateInfo allocation_info = {
		.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
	};

	if (vmaCreateImage(context.allocator, &image_info, &allocation_info,
	                   &albedo_image, &albedo_allocation, nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan image for texture\n";
		vmaDestroyBuffer(context.allocator, staging, staging_allocation);
		return false;
	}

	const bool ok = submitOneTime([&](VkCommandBuffer cb) {
		imageBarrier(cb, albedo_image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		             0, VK_ACCESS_TRANSFER_WRITE_BIT,
		             VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
		             0, albedo_mip_levels);

		const VkBufferImageCopy region = {
			.bufferOffset = 0,
			.bufferRowLength = 0,
			.bufferImageHeight = 0,
			.imageSubresource = {
				.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
				.mipLevel = 0,
				.baseArrayLayer = 0,
				.layerCount = 1,
			},
			.imageOffset = { 0, 0, 0 },
			.imageExtent = { uint32_t(albedo_width), uint32_t(albedo_height), 1 },
		};
		vkCmdCopyBufferToImage(cb, staging, albedo_image,
		                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

		int32_t mip_width = albedo_width;
		int32_t mip_height = albedo_height;

		for (uint32_t level = 1; level < albedo_mip_levels; ++level) {
			imageBarrier(cb, albedo_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			             VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
			             VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
			             VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
			             level - 1, 1);

			const int32_t next_width = std::max(mip_width / 2, 1);
			const int32_t next_height = std::max(mip_height / 2, 1);

			const VkImageBlit blit = {
				.srcSubresource = {
					.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
					.mipLevel = level - 1,
					.baseArrayLayer = 0,
					.layerCount = 1,
				},
				.srcOffsets = { { 0, 0, 0 }, { mip_width, mip_height, 1 } },
				.dstSubresource = {
					.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
					.mipLevel = level,
					.baseArrayLayer = 0,
					.layerCount = 1,
				},
				.dstOffsets = { { 0, 0, 0 }, { next_width, next_height, 1 } },
			};
			vkCmdBlitImage(cb, albedo_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
			               albedo_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			               1, &blit, VK_FILTER_LINEAR);

			imageBarrier(cb, albedo_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
			             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			             VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
			             VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
			             level - 1, 1);

			mip_width = next_width;
			mip_height = next_height;
		}

		imageBarrier(cb, albedo_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		             VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
		             VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
		             albedo_mip_levels - 1, 1);
	});

	vmaDestroyBuffer(context.allocator, staging, staging_allocation);
	if (!ok) {
		return false;
	}

	const VkImageViewCreateInfo view_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = albedo_image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = format,
		.subresourceRange = {
			.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
			.baseMipLevel = 0,
			.levelCount = albedo_mip_levels,
			.baseArrayLayer = 0,
			.layerCount = 1,
		},
	};

	if (vkCreateImageView(context.device, &view_info, nullptr, &albedo_view) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan image view for texture\n";
		return false;
	}

	VkPhysicalDeviceProperties device_properties{};
	vkGetPhysicalDeviceProperties(context.physical_device, &device_properties);

	const VkSamplerCreateInfo sampler_info = {
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_LINEAR,
		.minFilter = VK_FILTER_LINEAR,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.mipLodBias = 0.0f,
		.anisotropyEnable = VK_TRUE,
		.maxAnisotropy = std::min(16.0f, device_properties.limits.maxSamplerAnisotropy),
		.compareEnable = VK_FALSE,
		.minLod = 0.0f,
		.maxLod = float(albedo_mip_levels),
		.borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK,
		.unnormalizedCoordinates = VK_FALSE,
	};

	if (vkCreateSampler(context.device, &sampler_info, nullptr, &albedo_sampler) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan sampler\n";
		return false;
	}

	return true;
}

bool createResources() {
	const VkCommandPoolCreateInfo pool_create_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
		.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
		.queueFamilyIndex = context.graphics_queue_index,
	};

	if (vkCreateCommandPool(context.device, &pool_create_info, nullptr, &transfer_pool) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan transfer command pool\n";
		return false;
	}

	const Mesh mesh = generateTorus(torus_major_radius, torus_minor_radius,
	                                torus_major_segments, torus_minor_segments);
	index_count = uint32_t(mesh.indices.size());

	if (!createDeviceLocalBuffer(mesh.vertices.size() * sizeof(Vertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
	                             mesh.vertices.data(), vertex_buffer, vertex_allocation)) {
		return false;
	}

	if (!createDeviceLocalBuffer(mesh.indices.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
	                             mesh.indices.data(), index_buffer, index_allocation)) {
		return false;
	}

	if (!createAlbedoTexture(albedo_texture_path)) {
		return false;
	}

	VkPhysicalDeviceProperties device_properties{};
	vkGetPhysicalDeviceProperties(context.physical_device, &device_properties);
	const VkDeviceSize alignment = std::max<VkDeviceSize>(
		device_properties.limits.minUniformBufferOffsetAlignment, 1);
	model_stride = (sizeof(ModelData) + alignment - 1) / alignment * alignment;

	if (!createBuffer(sizeof(SceneData), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, nullptr,
	                  scene_buffer, scene_allocation, &scene_mapped)) {
		return false;
	}

	if (!createBuffer(model_stride * max_objects, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, nullptr,
	                  model_buffer, model_allocation, &model_mapped)) {
		return false;
	}

	const VkDescriptorSetLayoutBinding layout_bindings[] = {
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
		.bindingCount = uint32_t(std::size(layout_bindings)),
		.pBindings = layout_bindings,
	};

	if (vkCreateDescriptorSetLayout(context.device, &layout_info, nullptr,
	                                &descriptor_set_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan descriptor set layout\n";
		return false;
	}

	const VkDescriptorPoolSize pool_sizes[] = {
		{ .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1 },
		{ .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .descriptorCount = 1 },
		{ .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1 },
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

	const VkDescriptorBufferInfo scene_info = {
		.buffer = scene_buffer,
		.offset = 0,
		.range = sizeof(SceneData),
	};

	const VkDescriptorBufferInfo model_info = {
		.buffer = model_buffer,
		.offset = 0,
		.range = sizeof(ModelData),
	};

	const VkDescriptorImageInfo image_info = {
		.sampler = albedo_sampler,
		.imageView = albedo_view,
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

	bool ok = loadShaderModule("shaders/torus.vert.spv", vert) &&
	          loadShaderModule("shaders/torus.frag.spv", frag) &&
	          createPipeline(vert, frag, VK_POLYGON_MODE_FILL, pipeline_fill) &&
	          createPipeline(vert, frag, VK_POLYGON_MODE_LINE, pipeline_wireframe);

	vkDestroyShaderModule(context.device, vert, nullptr);
	vkDestroyShaderModule(context.device, frag, nullptr);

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

SceneData buildScene(float aspect) {
	const Settings& s = settings;

	SceneData u{};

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

	u.camera_position = glm::vec4(s.camera_position, 1.0f);
	u.camera_forward = glm::vec4(forward, 0.0f);

	glm::vec3 light_dir = s.light_direction;
	if (glm::length(light_dir) < 1e-4f) {
		light_dir = glm::vec3(0.0f, 0.0f, -1.0f);
	}
	u.light_direction = glm::vec4(glm::normalize(light_dir), 0.0f);
	u.light_color = glm::vec4(s.light_color, s.light_intensity);
	u.ambient = glm::vec4(s.ambient_color, s.ambient_intensity);
	u.params = glm::vec4(s.projection == Orthographic ? 1.0f : 0.0f, 0.0f, 0.0f, 0.0f);

	return u;
}

ModelData buildModel() {
	const Settings& s = settings;

	ModelData m{};
	m.model = buildModelMatrix();
	m.normal_matrix = glm::mat4(glm::transpose(glm::inverse(glm::mat3(m.model))));
	m.tint = glm::vec4(s.tint, 1.0f);
	m.params = glm::vec4(s.use_vertex_colors ? 1.0f : 0.0f,
	                     s.use_texture ? 1.0f : 0.0f, 0.0f, 0.0f);
	m.specular = glm::vec4(s.specular_color, s.shininess);

	return m;
}

void drawUI() {
	Settings& s = settings;

	ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_FirstUseEver);
	ImGui::SetNextWindowSize(ImVec2(400.0f, 700.0f), ImGuiCond_FirstUseEver);
	ImGui::Begin("Torus - Lab 3");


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
		ImGui::Checkbox("Albedo texture", &s.use_texture);
		ImGui::TextDisabled("%s (%dx%d, %u mips)", albedo_texture_path,
		                    albedo_width, albedo_height, albedo_mip_levels);
		ImGui::ColorEdit3("Albedo", &s.tint.x);
		ImGui::Checkbox("Procedural vertex colors (multiplied by Albedo and texture)", &s.use_vertex_colors);
		ImGui::ColorEdit3("Specular color", &s.specular_color.x);
		ImGui::SliderFloat("Shininess", &s.shininess, 1.0f, 256.0f, "%.1f", ImGuiSliderFlags_Logarithmic);
		ImGui::Checkbox("Wireframe", &s.wireframe);
	}

	ImGui::End();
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

	vkDestroyPipeline(context.device, pipeline_wireframe, nullptr);
	vkDestroyPipeline(context.device, pipeline_fill, nullptr);
	vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);

	vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
	vkDestroyDescriptorSetLayout(context.device, descriptor_set_layout, nullptr);

	vkDestroySampler(context.device, albedo_sampler, nullptr);
	vkDestroyImageView(context.device, albedo_view, nullptr);
	vmaDestroyImage(context.allocator, albedo_image, albedo_allocation);

	vmaDestroyBuffer(context.allocator, model_buffer, model_allocation);
	vmaDestroyBuffer(context.allocator, scene_buffer, scene_allocation);
	vmaDestroyBuffer(context.allocator, index_buffer, index_allocation);
	vmaDestroyBuffer(context.allocator, vertex_buffer, vertex_allocation);

	vkDestroyCommandPool(context.device, transfer_pool, nullptr);

	pipeline_wireframe = VK_NULL_HANDLE;
	pipeline_fill = VK_NULL_HANDLE;
	pipeline_layout = VK_NULL_HANDLE;
	descriptor_pool = VK_NULL_HANDLE;
	descriptor_set_layout = VK_NULL_HANDLE;
	albedo_sampler = VK_NULL_HANDLE;
	albedo_view = VK_NULL_HANDLE;
	albedo_image = VK_NULL_HANDLE;
	albedo_allocation = VK_NULL_HANDLE;
	model_buffer = VK_NULL_HANDLE;
	model_allocation = VK_NULL_HANDLE;
	scene_buffer = VK_NULL_HANDLE;
	scene_allocation = VK_NULL_HANDLE;
	index_buffer = VK_NULL_HANDLE;
	index_allocation = VK_NULL_HANDLE;
	vertex_buffer = VK_NULL_HANDLE;
	vertex_allocation = VK_NULL_HANDLE;
	transfer_pool = VK_NULL_HANDLE;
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

	const SceneData scene = buildScene(aspect);
	std::memcpy(scene_mapped, &scene, sizeof(scene));
	vmaFlushAllocation(context.allocator, scene_allocation, 0, sizeof(scene));

	std::vector<ModelData> objects;
	objects.push_back(buildModel());

	for (size_t i = 0; i < objects.size(); ++i) {
		std::memcpy(static_cast<char*>(model_mapped) + model_stride * i,
		            &objects[i], sizeof(ModelData));
	}
	vmaFlushAllocation(context.allocator, model_allocation, 0, model_stride * objects.size());

	VkCommandBuffer cb = fd.command_buffer;

	vkResetCommandBuffer(cb, 0);

	const VkCommandBufferBeginInfo begin = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};

	vkBeginCommandBuffer(cb, &begin);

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

	vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
	                  settings.wireframe ? pipeline_wireframe : pipeline_fill);

	const VkViewport viewport = {
		.x = 0.0f,
		.y = 0.0f,
		.width = float(extent.width),
		.height = float(extent.height),
		.minDepth = 0.0f,
		.maxDepth = 1.0f,
	};
	const VkRect2D scissor = { .offset = { 0, 0 }, .extent = extent };

	vkCmdSetViewport(cb, 0, 1, &viewport);
	vkCmdSetScissor(cb, 0, 1, &scissor);

	const VkDeviceSize vertex_offset = 0;
	vkCmdBindVertexBuffers(cb, 0, 1, &vertex_buffer, &vertex_offset);
	vkCmdBindIndexBuffer(cb, index_buffer, 0, VK_INDEX_TYPE_UINT32);

	for (size_t i = 0; i < objects.size(); ++i) {
		const uint32_t dynamic_offset = uint32_t(model_stride * i);
		vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
		                        0, 1, &descriptor_set, 1, &dynamic_offset);

		vkCmdDrawIndexed(cb, index_count, 1, 0, 0, 0);
	}

	vkCmdEndRenderPass(cb);

	vkEndCommandBuffer(cb);
}

} // namespace application