#version 450

layout(location = 0) in vec3 inPosition;

layout(std140, set = 0, binding = 0) uniform ShadowData {
	mat4 model;
	mat4 lightViewProj;
} ubo;

void main() {
	gl_Position = ubo.lightViewProj * ubo.model * vec4(inPosition, 1.0);
}
