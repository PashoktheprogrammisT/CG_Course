#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inColor;
layout(location = 2) in vec3 inNormal;
layout(location = 3) in vec2 inUV;

layout(std140, set = 0, binding = 0) uniform Scene {
	mat4 model;
	mat4 lightViewProj;
	mat4 normalMatrix;
	mat4 view;
	mat4 proj;
	vec4 tint;
	vec4 params;
	vec4 cameraPosition;
	vec4 cameraForward;
	vec4 lightDirection;
	vec4 lightColor;
	vec4 ambient;
	vec4 specular;
} ubo;

layout(location = 0) out vec3 fragColor;
layout(location = 1) out vec3 fragNormal;
layout(location = 2) out vec3 fragWorldPos;
layout(location = 3) out vec2 fragUV;

void main() {
	vec4 worldPos = ubo.model * vec4(inPosition, 1.0);
	gl_Position = ubo.proj * ubo.view * worldPos;

	fragWorldPos = worldPos.xyz;
	fragNormal = mat3(ubo.normalMatrix) * inNormal;
	fragUV = inUV;

	fragColor = mix(vec3(1.0), inColor, ubo.params.x);
}
