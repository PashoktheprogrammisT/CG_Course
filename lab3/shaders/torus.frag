#version 450

layout(location = 0) in vec3 fragColor;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec3 fragWorldPos;
layout(location = 3) in vec2 fragUV;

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

layout(set = 0, binding = 2) uniform sampler2D albedoTexture;

layout(location = 0) out vec4 outColor;

void main() {
	vec3 N = normalize(fragNormal);

	vec3 V = (scene.sceneParams.x > 0.5)
		? -normalize(scene.cameraForward.xyz)
		: normalize(scene.cameraPosition.xyz - fragWorldPos);

	vec3 L = normalize(-scene.lightDirection.xyz);
	vec3 H = normalize(L + V);

	vec3 texel = (obj.params.y > 0.5) ? texture(albedoTexture, fragUV).rgb : vec3(1.0);
	vec3 albedo = texel * fragColor * obj.tint.rgb;

	float diffuse = max(dot(N, L), 0.0);
	float specularFactor = (diffuse > 0.0) ? pow(max(dot(N, H), 0.0), obj.specular.w) : 0.0;

	vec3 radiance = scene.lightColor.rgb * scene.lightColor.w;

	vec3 ambient = scene.ambient.rgb * scene.ambient.w * albedo;
	vec3 color = ambient + (albedo * diffuse + obj.specular.rgb * specularFactor) * radiance;

	outColor = vec4(color, 1.0);
}
