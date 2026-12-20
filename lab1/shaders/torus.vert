#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inColor;

layout(set = 0, binding = 0) uniform Scene {
	mat4 model;
	mat4 view;
	mat4 proj;
	vec4 tint;
	vec4 params;
} ubo;

layout(location = 0) out vec3 fragColor;

void main() {
	gl_Position = ubo.proj * ubo.view * ubo.model * vec4(inPosition, 1.0);

	vec3 vertexColor = mix(vec3(1.0), inColor, ubo.params.x);
	fragColor = vertexColor * ubo.tint.rgb;
}
