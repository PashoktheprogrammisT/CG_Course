#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inColor;
layout(location = 2) in vec3 inNormal;
layout(location = 3) in vec2 inUV;

layout(set = 0, binding = 0) uniform Scene {
	mat4 view;
	mat4 proj;
	vec4 cameraPosition;
	vec4 cameraForward;
	vec4 lightDirection;
	vec4 lightColor;
	vec4 ambient;
	vec4 sceneParams;
} scene;

layout(set = 0, binding = 1) uniform Model {
	mat4 model;
	mat4 normalMatrix;
	vec4 tint;
	vec4 params;
	vec4 specular;
} obj;

layout(location = 0) out vec3 fragColor;
layout(location = 1) out vec3 fragNormal;
layout(location = 2) out vec3 fragWorldPos;
layout(location = 3) out vec2 fragUV;

void main() {
	vec4 worldPos = obj.model * vec4(inPosition, 1.0);
	gl_Position = scene.proj * scene.view * worldPos;

	fragWorldPos = worldPos.xyz;
	fragNormal = mat3(obj.normalMatrix) * inNormal;
	fragUV = inUV;

	fragColor = mix(vec3(1.0), inColor, obj.params.x);
}
