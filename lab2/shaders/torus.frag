#version 450

layout(location = 0) in vec3 fragColor;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec3 fragWorldPos;

layout(set = 0, binding = 0) uniform Scene {
	mat4 model;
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

layout(location = 0) out vec4 outColor;

void main() {
	vec3 N = normalize(fragNormal);

	vec3 V = (ubo.params.y > 0.5)
		? -normalize(ubo.cameraForward.xyz)
		: normalize(ubo.cameraPosition.xyz - fragWorldPos);

	vec3 L = normalize(-ubo.lightDirection.xyz);
	vec3 H = normalize(L + V);

	vec3 albedo = fragColor * ubo.tint.rgb;

	float diffuse = max(dot(N, L), 0.0);
	float specularFactor = (diffuse > 0.0) ? pow(max(dot(N, H), 0.0), ubo.specular.w) : 0.0;

	vec3 radiance = ubo.lightColor.rgb * ubo.lightColor.w;

	vec3 ambient = ubo.ambient.rgb * ubo.ambient.w * albedo;
	vec3 color = ambient + (albedo * diffuse + ubo.specular.rgb * specularFactor) * radiance;

	outColor = vec4(color, 1.0);
}
