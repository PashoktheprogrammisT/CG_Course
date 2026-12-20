#version 450

layout(location = 0) in vec3 fragColor;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec3 fragWorldPos;
layout(location = 3) in vec2 fragUV;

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

layout(set = 0, binding = 1) uniform sampler2D albedoTexture;
layout(set = 0, binding = 2) uniform sampler2DShadow shadowMap;

layout(location = 0) out vec4 outColor;

float lightVisibility() {
	vec4 lightPos = ubo.lightViewProj * vec4(fragWorldPos, 1.0);
	vec3 projected = lightPos.xyz / lightPos.w;
	if (projected.z <= 0.0 || projected.z >= 1.0) {
		return 1.0;
	}
	vec2 uv = projected.xy * 0.5 + 0.5;
	return textureLod(shadowMap, vec3(uv, projected.z), 0.0);
}

void main() {
	vec3 N = normalize(fragNormal);

	vec3 V = (ubo.params.y > 0.5)
		? -normalize(ubo.cameraForward.xyz)
		: normalize(ubo.cameraPosition.xyz - fragWorldPos);

	vec3 L = normalize(-ubo.lightDirection.xyz);
	vec3 H = normalize(L + V);

	vec3 albedo = (ubo.params.z > 0.5)
		? texture(albedoTexture, fragUV).rgb
		: fragColor * ubo.tint.rgb;

	float diffuse = max(dot(N, L), 0.0);
	float specularFactor = (diffuse > 0.0) ? pow(max(dot(N, H), 0.0), ubo.specular.w) : 0.0;

	vec3 radiance = ubo.lightColor.rgb * ubo.lightColor.w;

	vec3 ambient = ubo.ambient.rgb * ubo.ambient.w * albedo;
	vec3 color = ambient + lightVisibility() *
	             (albedo * diffuse + ubo.specular.rgb * specularFactor) * radiance;

	outColor = vec4(color, 1.0);
}
