// HLSL twin of the 3D mode's MSL shaders (src/render3d/shaders_msl.hpp + models_msl.hpp).
// Keep the two in step: same entry points, same uniform blocks, same maths.
//
// Built OFFLINE, the results are embedded (docs/3d-mode.md "Shaders", docs/building.md):
//   - SPIR-V (Vulkan: Windows / Linux, also MoltenVK): tools/compile_shaders.sh with glslangValidator
//     (--auto-sampled-textures turns each Texture + SamplerState pair into the combined image
//     sampler SDL_gpu's Vulkan backend binds) -> src/render3d/shaders_spirv.inc (checked in);
//   - DXIL (Direct3D 12, Windows): cmake/CompileShadersDXIL.cmake runs dxc from the Windows SDK at
//     build time -> <build>/generated/shaders_dxil.inc (D2K_HAVE_DXIL). Without dxc the Windows
//     build asks SDL for a Vulkan device instead (render3d/gpu.cpp).
// Renderer3D / ModelRenderer pick the blob matching SDL_GetGPUShaderFormats() (render3d/shader_blobs.*).
//
// Resource layout follows SDL_CreateGPUShader's rules:
//   vertex   shaders: uniforms b[n] space1                         (SPIR-V: set 1)
//                    storage buffers t[n] space0                  (SPIR-V: set 0)
//   fragment shaders: textures t[n] + samplers s[n] space2 (pairs), uniforms b[n] space3
//                                                                  (SPIR-V: set 2 / set 3)
// Vertex attributes: TEXCOORD<location> (SDL's D3D12 backend binds attribute n to TEXCOORDn;
// SPIR-V locations follow declaration order).
// Matrices: the C++ side uploads column-major float[16] and the MSL computes M * v; HLSL cbuffer
// matrices are column_major by default, so mul(M, v) is the same product.


// Sun shadow map (docs/3d-mode.md "Sun shadows"): LP = position in the light's clip space,
// SH = (on, texel size in uv, -, depth bias). 3x3 PCF of hardware 2x2 compares: soft edges.
// (A macro: glslang without legalisation does not like textures as function arguments.)
#define SHADOW_PCF(SM, SS, LP, SH, OUT) {                                                        \
        const float3 slp_ = (LP);                                                              \
        const float2 suv_ = float2(slp_.x * 0.5 + 0.5, 0.5 - slp_.y * 0.5);                      \
        OUT = 1.0;                                                                             \
        if ((SH).x > 0.5 && all(suv_ > float2(0.0, 0.0)) && all(suv_ < float2(1.0, 1.0)) && slp_.z < 1.0) { \
            float s_ = 0.0;                                                                    \
            [unroll] for (int j_ = -1; j_ <= 1; ++j_)                                          \
                [unroll] for (int i_ = -1; i_ <= 1; ++i_)                                      \
                    s_ += SM.SampleCmpLevelZero(SS, suv_ + float2(i_, j_) * (SH).y * 1.25, slp_.z - (SH).w); \
            OUT = s_ / 9.0;                                                                    \
        }                                                                                      \
    }

// ================================================================================== point lights
// Dynamic lights (render3d/lights.hpp): fragment uniform buffer 1 of every lit shader (the frame's
// sun / sky colours + the light grid's placement) and the clustered light grid, fragment storage
// buffer 0 (SDL: t<sampler count>, space2 - so one declaration per sampler count; the lookup is
// a macro instantiated per buffer, as glslang does not take resources as function arguments).
cbuffer PointLightsFU : register(b1, space3) {
    float4 plInfo;            // x = light count, y = specular multiplier, z = saturation of the sun / sky lit colour,
                              // w = Aerial haze: 1 - the fog's cap (0 = off)
    float4 plSunColor;        // rgb: the sun's colour multiplier (time of day / Modern lighting)
    float4 plAmbColor;        // rgb: the ambient colour multiplier
    float4 plSpriteTint;      // rgb: billboards' light
    float4 plGrid;            // xy = grid origin (world x, z), z = 1 / cell size, w = cells across
    float4 plGrid2;           // x = cells down, y = cell table start, z = index list start (uint4 units)
    float4 plHaze;            // Dust haze: xy wind direction (world x, z), z px drifted, w strength (0 = off)
    float4 plGrade;           // Realistic grade (docs/3d-mode.md): x the models' albedo scale (0 = off), y sand dust on models
    float4 plDustColor;       // rgb: that dust's colour (the ground's sand)
    float4 plSsao;            // Ambient occlusion (docs/3d-mode.md): xy = 1 / the scene target's size (px -> uv), z = strength (0 = off),
                              // w = the models' share on the sun's light
    float4 plEdge;            // World beyond the map (docs/3d-mode.md "Shroud and the map edge"): x = 1 on (0 = off), y = the
                              // land beyond's fixed fog darkness, z = its vignette, w = its distance haze share
    float4 plDrift;           // Sand drift (docs/3d-mode.md "Sand drift"): xy wind direction (world x, z), z clock (s), w strength (0 = off)
    float4 plDriftColor;      // rgb: the airborne sand's albedo, a: the gusts' overall activity (0..1)
    float4 plDrift2;          // Sand drift modes: x the ribbons' weight, y the ground's own sand flowing
    float4 plStorm;           // Sandstorm shroud (docs/3d-mode.md "Sandstorm shroud"): x = 1 its pass covers the shroud (0 = off)
};
// The darkness the lit shaders apply for shroud darkness s (MSL twin shroudLit in lights_msl.hpp): as it is, or -
// while the Sandstorm shroud's pass covers the shroud - only the innermost part of the soft band (black where the mask
// is black, nothing from 80 % down, 1 - x^2 of the way between; hazeFloor below is the same curve).
float shroudLit(float s) {
    const float x = saturate((1.0 - s) * 5.0);
    return plStorm.x > 0.5 ? 1.0 - x * x : s;
}
// The shroud darkness at world point P (xz px; MS = the map in px) from the shroud mask T (clamp sampler S); MSL twin
// shroudAt in lights_msl.hpp (inside the map / surround off: the mask; beyond it the edge's darkness blurred along the
// edge, blended over ~3 cells into the fixed fog level, then a vignette). A macro: glslang does not take resources as
// function arguments.
#define SHROUD_AT(T, S, P, MS, OUT) {                                                                       \
        const float2 shp_ = (P), shm_ = (MS);                                                               \
        const float2 sho_ = max(max(-shp_, shp_ - shm_), float2(0.0, 0.0));                                 \
        if (plEdge.x < 0.5 || sho_.x + sho_.y <= 0.0) OUT = T.Sample(S, shp_ / shm_).a;                      \
        else {                                                                                              \
            const float shd_ = length(sho_);                                                                \
            const float2 she_ = clamp(shp_, float2(0.0, 0.0), shm_);                                        \
            const float shr_ = 80.0 * smoothstep(0.0, 96.0, shd_);                                          \
            const float shw_ = sho_.x / (sho_.x + sho_.y);                                                  \
            float sha_ = 0.0, shs_ = 0.0;                                                                   \
            [unroll] for (int shi_ = -3; shi_ <= 3; ++shi_) {                                               \
                const float shk_ = exp(-float(shi_ * shi_) / 5.0), sof_ = float(shi_) * (shr_ / 3.0);       \
                float shv_ = 0.0;                                                                           \
                if (shw_ > 0.0) shv_ += shw_ * T.SampleLevel(S, float2(she_.x, clamp(she_.y + sof_, 0.0, shm_.y)) / shm_, 0.0).a; \
                if (shw_ < 1.0) shv_ += (1.0 - shw_) * T.SampleLevel(S, float2(clamp(she_.x + sof_, 0.0, shm_.x), she_.y) / shm_, 0.0).a; \
                sha_ += shk_ * shv_;                                                                        \
                shs_ += shk_;                                                                               \
            }                                                                                               \
            const bool shn_ = plEdge.x < 1.5;                                                               \
            const float shq_ = shn_ ? sha_ / shs_ : lerp(sha_ / shs_, plEdge.y, smoothstep(0.0, 92.0, shd_)); \
            OUT = 1.0 - (1.0 - shq_) * (1.0 - (shn_ ? smoothstep(96.0, 176.0, shd_) : plEdge.z * smoothstep(120.0, 1100.0, shd_))); \
            if (plStorm.x > 0.5) OUT = 1.0 - (1.0 - sha_ / shs_) * (1.0 - smoothstep(16.0, 224.0, shd_));  /* (storm: hazeBeyond) */ \
        }                                                                                                   \
        OUT = shroudLit(OUT);                                                                               \
    }
// Beyond the map: the share of the distance haze the land fades into with its distance from the map (MSL twin edgeHazeK).
float edgeHazeK(float2 p, float2 mapSize) {
    if (plEdge.x < 0.5) return 0.0;
    return plEdge.w * smoothstep(96.0, 1400.0, length(max(max(-p, p - mapSize), float2(0.0, 0.0))));
}
// Screen-space ambient occlusion (render3d/ssao.*; MSL twin ssaoAt in lights_msl.hpp): the share of the sky light that
// reaches the pixel at XY (1 when off). A macro: glslang does not take resources as function arguments.
#define SSAO_AT(T, S, XY, OUT) {                                                                  \
        OUT = 1.0;                                                                                \
        if (plSsao.z > 0.0) OUT = lerp(1.0, T.SampleLevel(S, (XY) * plSsao.xy, 0.0).r, plSsao.z); \
    }
// The 3D models' share (MSL twin ssaoModelAt): OUT.x for the sky light = the broad term times the small-scale crease
// term (green) at strength plSsao.z; OUT.y for the sun's light (and the pre-lit parts) = the crease term with 30 % of
// the broad one at share plSsao.w. (1, 1) when off.
#define SSAO_MODEL(T, S, XY, OUT) {                                                                          \
        OUT = float2(1.0, 1.0);                                                                              \
        if (plSsao.z > 0.0) {                                                                                \
            const float2 ssA = T.SampleLevel(S, (XY) * plSsao.xy, 0.0).rg;                                   \
            OUT = float2(lerp(1.0, ssA.x * ssA.y, plSsao.z), lerp(1.0, ssA.y * lerp(1.0, ssA.x, 0.3), plSsao.w)); \
        }                                                                                                    \
    }
// Reimagined "Dust haze" (docs/3d-mode.md "Dust haze"): drifting wind-blown dust veils; the light multiplier at
// world point p (1 = clear). MSL twin in lights_msl.hpp.
float hzHash(float2 p) {
    float3 q = frac(float3(p.xyx) * 0.1031);
    q += dot(q, q.yzx + 33.33);
    return frac((q.x + q.y) * q.z);
}
float hzNoise(float2 p) {
    const float2 i = floor(p), f = frac(p), w = f * f * (3.0 - 2.0 * f);
    return lerp(lerp(hzHash(i), hzHash(i + float2(1.0, 0.0)), w.x), lerp(hzHash(i + float2(0.0, 1.0)), hzHash(i + float2(1.0, 1.0)), w.x), w.y);
}
// Reimagined "Realistic grade": the share of fine sand dust settled on a model (MSL twin sandDustK in lights_msl.hpp).
float sandDustK(float2 q, float ny, float h, float4 dust) {
    if (plGrade.y <= 0.0 || dust.y <= 0.0) return 0.0;
    const float nz = hzNoise(q) * 0.6 + hzNoise(q * 3.7 + 7.0) * 0.4;
    const float low = dust.x > 0.0 ? 1.0 - smoothstep(0.0, 1.0, (h + (nz - 0.5) * 2.0) * dust.x) : 0.0;
    const float up = smoothstep(0.5, 0.95, ny) * (0.14 + 0.3 * smoothstep(0.35, 0.75, nz));
    return saturate((low * 0.62 + up) * dust.y * plGrade.y);
}
// Vehicle wrecks (docs/3d-mode.md "Vehicle wrecks"): a destroyed vehicle's hulk - the burnt albedo (rgb) and the
// ember glow (a; < 0 = crumbled away: discard). MSL twin wreckChar in lights_msl.hpp.
float4 wreckChar(float3 albedo, float2 wk, float2 q, float cav) {
    const float n1 = hzNoise(q), n2 = hzNoise(q * 3.1 + 17.0), n3 = hzNoise(q * 0.37 + 5.0);
    const float gone = n2 * 0.65 + n1 * 0.35 - (-wk.y * 1.08 - 0.04);
    if (wk.y < 0.0 && gone < 0.0) return float4(0.0, 0.0, 0.0, -1.0);
    const float3 burnt = float3(0.060, 0.044, 0.034) * (0.45 + 1.1 * n1) + float3(0.055, 0.024, 0.009) * smoothstep(0.55, 0.9, n2);
    const float3 c = lerp(albedo, burnt, saturate(wk.x * (0.84 + 0.14 * n3)));
    const float vein = 1.0 - smoothstep(0.0, 0.05, abs(n2 - 0.5));
    float e = max(wk.y, 0.0) * (vein * smoothstep(0.5, 0.78, n3) + 0.5 * cav * smoothstep(0.35, 0.7, n1));
    if (wk.y < 0.0) e = 1.0 - smoothstep(0.0, 0.09, gone);  // the crumbling edge glows
    return float4(c, e);
}
// Reimagined "Aerial haze": the share of the fog term kept (MSL twin aerialK in lights_msl.hpp).
float aerialK() {
    return 1.0 - plInfo.w;
}
float3 dustHaze(float3 p) {
    if (plHaze.w <= 0.0) return float3(1.0, 1.0, 1.0);
    const float2 wd = plHaze.xy;
    const float a = dot(p.xz, wd) - plHaze.z;
    float b = dot(p.xz, float2(-wd.y, wd.x));
    b += (hzNoise(float2(a / 800.0, b / 560.0) + 11.0) - 0.5) * 200.0;
    const float v = hzNoise(float2(a / 950.0, b / 250.0)) * 0.6 + hzNoise(float2(a / 420.0, b / 120.0) + 5.3) * 0.28 +
                    hzNoise(float2(a / 170.0, b / 64.0) + 9.1) * 0.12;
    const float k = smoothstep(0.47, 0.7, v) * plHaze.w;
    return lerp(float3(1.0, 1.0, 1.0), float3(0.92, 0.86, 0.75), k);
}
// The frame's sun + sky light: ambient and diffuse terms (scalars of the old light) tinted.
float3 sunAmb(float amb, float dif) { return amb * plAmbColor.rgb + dif * plSunColor.rgb; }
// The time of day's saturation (night: towards grey, then the blue moonlight tints it); 1 = as is.
float3 satur(float3 c) {
    if (abs(plInfo.z - 1.0) < 0.001) return c;
    const float l = dot(c, float3(0.299, 0.587, 0.114));
    return max(lerp(float3(l, l, l), c, plInfo.z), 0.0);
}
// Night: the lit ground's colour along the moonlight's blue loses part of it with brightness (pale sand = moonlit
// silver, not lilac; warm colours untouched; luminance-preserving). MSL twin moonSilver in lights_msl.hpp.
float3 moonSilver(float3 rgb) {
    const float3 w = float3(0.299, 0.587, 0.114);
    const float ls = dot(plSunColor.rgb, w);
    const float night = saturate(((plSunColor.b - plSunColor.r) / max(ls, 1e-4) - 0.2) * 2.0);
    if (night <= 0.0) return rgb;
    const float3 m = normalize(plSunColor.rgb - float3(ls, ls, ls) + float3(1e-5, 0.0, 0.0));
    const float y = dot(rgb, w);
    const float p = max(dot(rgb - float3(y, y, y), m), 0.0);
    return rgb - m * (p * night * 0.85 * smoothstep(0.02, 0.14, y));
}
// Sum of the lights at world point p with normal n; wrap 0 = Lambert, 1 = no normal dependence
// (billboards). Only the lights of p's grid cell are visited. Spot lights fade out over the outer
// 45 % of their cone; soft headlight beams (colour w = 1; MSL twin in lights_msl.hpp) fade smoothly over the whole
// cone and with the distance from the lamp.
#define D2K_POINT_LIGHTS_FN(NAME, G)                                                            \
float3 NAME(float3 p, float3 n, float wrap) {                                                   \
    float3 sum = float3(0.0, 0.0, 0.0);                                                         \
    if (plInfo.x < 0.5) return sum;                                                             \
    const float2 g = (p.xz - plGrid.xy) * plGrid.z;                                             \
    if (g.x < 0.0 || g.y < 0.0 || g.x >= plGrid.w || g.y >= plGrid2.x) return sum;              \
    const uint c = uint(g.y) * uint(plGrid.w) + uint(g.x);                                      \
    const uint e = G.Load((uint(plGrid2.y) * 4u + c) * 4u);                                         \
    const uint cnt = e & 0xFFu;                                                                 \
    const uint first = uint(plGrid2.z) * 4u + (e >> 8);                                         \
    [loop] for (uint k = 0; k < cnt; ++k) {                                                     \
        const uint w = first + k;                                                               \
        const uint li = G.Load(w * 4u) * 3u;                                                        \
        const float4 pr = asfloat(G.Load4(li * 16u));                                               \
        const float3 d = pr.xyz - p;                                                            \
        const float r2 = pr.w * pr.w;                                                           \
        const float d2 = dot(d, d);                                                             \
        if (d2 >= r2) continue;                                                                 \
        float att = 1.0 - d2 / r2;                                                              \
        att *= att;                                                                             \
        const float3 dir = d * rsqrt(max(d2, 1e-4));                                            \
        const float4 sp = asfloat(G.Load4((li + 2u) * 16u));                                        \
        const float4 lc = asfloat(G.Load4((li + 1u) * 16u));                                        \
        if (sp.w > -1.5) {                                                                      \
            const float cs = dot(-dir, sp.xyz);                                                 \
            if (lc.w > 0.5) {                                                                   \
                const float t = saturate((1.0 - cs) / max(1.0 - sp.w, 1e-4));                   \
                att *= max(exp(-3.2 * t) - 0.0408, 0.0) * 1.0425 / (1.0 + 6.0 * d2 / r2);       \
            } else {                                                                            \
                att *= smoothstep(sp.w, sp.w + (1.0 - sp.w) * 0.45, cs);                        \
            }                                                                                   \
        }                                                                                       \
        const float ndl = saturate(dot(n, dir) * (1.0 - wrap) + wrap);                          \
        sum += lc.rgb * (att * ndl);                                                            \
    }                                                                                           \
    return sum;                                                                                 \
}
// The grid at t<n>, space2 (raw ByteAddressBuffers - see ModelPalette) for the lit shaders' sampler counts: 3 (sprite_fs, clutter_fs), 4 (terrain_fs, model_fs,
// rock_fs), 6 (model_pbr_fs), 7 (terrain2_fs), 13 (terrain3_fs). (9: unused since the photo terrain.)
ByteAddressBuffer PlGrid3 : register(t3, space2);
ByteAddressBuffer PlGrid4 : register(t4, space2);
ByteAddressBuffer PlGrid7 : register(t7, space2);
ByteAddressBuffer PlGrid9 : register(t9, space2);
ByteAddressBuffer PlGrid6 : register(t6, space2);
ByteAddressBuffer PlGrid13 : register(t13, space2);
D2K_POINT_LIGHTS_FN(pointLights3, PlGrid3)
D2K_POINT_LIGHTS_FN(pointLights4, PlGrid4)
D2K_POINT_LIGHTS_FN(pointLights7, PlGrid7)
D2K_POINT_LIGHTS_FN(pointLights9, PlGrid9)
D2K_POINT_LIGHTS_FN(pointLights6, PlGrid6)
D2K_POINT_LIGHTS_FN(pointLights13, PlGrid13)

// ================================================================================== terrain
struct TVIn {
    float3 pos : TEXCOORD0;
    float3 nrm : TEXCOORD1;
    float sun : TEXCOORD2;
};
struct TVOut {
    float4 pos : SV_Position;
    float3 wpos : TEXCOORD0;
    float3 nrm : TEXCOORD1;
    float sun : TEXCOORD2;
};
cbuffer TerrainVU : register(b0, space1) {
    float4x4 tViewProj;
};

TVOut terrain_vs(TVIn i) {
    TVOut o;
    o.pos = mul(tViewProj, float4(i.pos, 1.0));
    o.wpos = i.pos;
    o.nrm = i.nrm;
    o.sun = i.sun;
    return o;
}

Texture2DArray<float4> Tiles : register(t0, space2);
Texture2D<float> TileMap : register(t1, space2);  // tile indices, exact integers in R32_FLOAT
Texture2D<float4> TerrainShroud : register(t2, space2);
SamplerState TileSamp : register(s0, space2);
SamplerState MapSamp : register(s1, space2);
SamplerState TerrainShroudSamp : register(s2, space2);
Texture2D<float> TerrainShadowMap : register(t3, space2);
SamplerComparisonState TerrainShadowSamp : register(s3, space2);
cbuffer TerrainFU : register(b0, space3) {
    float4 tSunDir;    // xyz towards the sun
    float4 tLight;     // ambient, diffuse, 1 / flat-ground light, darkest shadow factor
    float4 tFogColor;  // rgb, a = unused
    float4 tFog;       // eye xyz, fog start
    float4 tFog2;      // fog end, map width px, map height px, shroud on
    float4x4 tLightVP; // sun shadow map
    float4 tShadow;    // on, texel (uv), -, depth bias
};

float4 terrain_fs(TVOut i) : SV_Target0 {
    const float2 g = i.wpos.xz / 32.0;
    uint mw, mh;
    TileMap.GetDimensions(mw, mh);
    const uint2 cell = uint2(clamp(floor(g), float2(0.0, 0.0), float2(mw, mh) - 1.0));
    const uint tile = uint(TileMap.Load(int3(int2(cell), 0)) + 0.5);
    const float2 uv = saturate(g - float2(cell));
    // Gradients from the continuous coordinate: no mip seams at the tile borders. The layer coordinate
    // is biased by +0.25 (0.0.4): with the exact integer an NVIDIA RTX (Direct3D 12 and Vulkan) sampled a
    // NEIGHBOURING layer for some tiles - black / wrong cells in 3D Classic, while Load(tile) was right;
    // a quarter layer is the same layer whether the hardware rounds or truncates the coordinate.
    const float4 c = Tiles.SampleGrad(TileSamp, float3(uv, float(tile) + 0.25), ddx(g), ddy(g));
    const float3 n = normalize(i.nrm);
    const float ndl = max(dot(n, tSunDir.xyz), 0.0);
    float sm = i.sun;  // the shadow map, else the baked soft heightfield shadow
    if (tShadow.x > 0.5) SHADOW_PCF(TerrainShadowMap, TerrainShadowSamp, mul(tLightVP, float4(i.wpos, 1.0)).xyz, tShadow, sm);
    const float vis = lerp(tLight.w, 1.0, sm);
    const float3 shade = sunAmb(tLight.x, tLight.y * ndl * vis) * tLight.z;
    float3 rgb = satur(c.rgb) * shade + c.rgb * pointLights4(i.wpos, n, 0.3);
    rgb = moonSilver(rgb);  // night: pale ground moonlit silver, not lilac (MSL twin)
    rgb *= dustHaze(i.wpos);  // Reimagined: drifting dust veils (0 strength = off)
    // Darkness: the shroud mask, and a thin fade into the black beyond the map edge. The haze
    // is darkened too, so shrouded ground stays black at any distance.
    float s = 0.0;
    if (tFog2.w > 0.5) s = shroudLit(TerrainShroud.Sample(TerrainShroudSamp, i.wpos.xz / tFog2.yz).a);
    const float2 e = min(i.wpos.xz, tFog2.yz - i.wpos.xz);
    s = max(s, 1.0 - smoothstep(0.0, 8.0, min(e.x, e.y)));
    const float d = distance(i.wpos, tFog.xyz);
    const float f = smoothstep(tFog.w, tFog2.x, d) * aerialK();
    rgb = lerp(rgb, tFogColor.rgb, f) * (1.0 - s);
    return float4(rgb, 1.0);
}

// ================================================================================== sprites
struct SVIn {
    float3 pos : TEXCOORD0;     // corner, world
    float3 anchor : TEXCOORD1;  // depth anchor, world (billboards: the whole quad gets its depth)
    float2 uv : TEXCOORD2;
    float4 color : TEXCOORD3;
    float4 params : TEXCOORD4;  // x: 1 = billboard depth (2: a flyer's), y: flash (added grey), zw: ground xz (shroud)
    float3 spos : TEXCOORD5;    // world point whose sun shadow applies (billboards: their ground point)
};
struct SVOut {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
    float4 color : TEXCOORD1;
    float flash : TEXCOORD2;
    float2 ground : TEXCOORD3;
    float fogF : TEXCOORD4;
    float3 lpos : TEXCOORD5;
    float3 wpos : TEXCOORD6;
    float air : TEXCOORD7;  // a flyer's card (params.x 2): the lights below it do not reach its top
};
cbuffer SpriteVU : register(b0, space1) {
    float4x4 sViewProj;
    float4 sEye;  // xyz, w = fog start
    float4 sFog;  // x = fog end
    float4x4 sLightVP;
};

SVOut sprite_vs(SVIn i) {
    SVOut o;
    float4 p = mul(sViewProj, float4(i.pos, 1.0));
    if (i.params.x > 0.5) {
        const float4 a = mul(sViewProj, float4(i.anchor, 1.0));
        if (a.w > 1e-4) p.z = saturate(a.z / a.w) * p.w;
    }
    o.pos = p;
    o.uv = i.uv;
    o.color = i.color;
    o.flash = i.params.y;
    o.ground = i.params.zw;
    o.fogF = smoothstep(sEye.w, sFog.x, distance(i.anchor, sEye.xyz));
    o.lpos = mul(sLightVP, float4(i.spos, 1.0)).xyz;
    o.wpos = i.pos;
    o.air = i.params.x > 1.5 ? 1.0 : 0.0;
    if (o.air > 0.5) o.wpos.y = i.spos.y - 3.0;  // a flyer's card: lit as the plane it flies in (MSL twin)
    return o;
}

Texture2D<float4> SpriteTex : register(t0, space2);
Texture2D<float4> SpriteShroud : register(t1, space2);
SamplerState SpriteSamp : register(s0, space2);
SamplerState SpriteShroudSamp : register(s1, space2);
Texture2D<float> SpriteShadowMap : register(t2, space2);
SamplerComparisonState SpriteShadowSamp : register(s2, space2);
cbuffer SpriteFU : register(b0, space3) {
    float4 sMode;      // x: 0 alpha, 1 additive / subtractive, 2 multiply; y: shroud on; zw: map size px
    float4 sFogColor;
    float4 sShadow;    // on, texel (uv), brightness in full shadow, depth bias
};

float4 sprite_fs(SVOut i) : SV_Target0 {
    float4 c = SpriteTex.Sample(SpriteSamp, i.uv);
    const float fogA = i.fogF * aerialK();  // the fog at the anchor (Aerial haze: capped)
    if (sMode.x > 2.5) {
        // Relief decal (track marks; the MSL twin explains it): normal (rg) lit by the sun in the
        // vertex colour, relative to flat ground, times the tone (b); coverage in a; blend dst * 2 * src.
        const float2 nxy = c.rg * 2.0 - 1.0;
        const float3 n = float3(nxy, sqrt(saturate(1.0 - dot(nxy, nxy))));
        const float3 L = normalize(i.color.rgb * 2.0 - 1.0);
        float sunVis = 1.0;
        if (sShadow.x > 0.5) SHADOW_PCF(SpriteShadowMap, SpriteShadowSamp, i.lpos, sShadow, sunVis);
        const float amb = 0.62, dif = 0.55 * sunVis;
        const float lit = (amb * (0.55 + 0.45 * n.z) + dif * max(dot(n, L), 0.0)) / (amb + dif * max(L.z, 0.0));
        float dark = 0.0;
        if (sMode.y > 0.5) SHROUD_AT(SpriteShroud, SpriteShroudSamp, i.ground, sMode.zw, dark);
        const float k = c.a * i.color.a * (1.0 - dark) * (1.0 - fogA);
        const float f = lerp(1.0, clamp(lit * c.b * 2.0, 0.0, 2.0), k);
        return float4(0.5 * f, 0.5 * f, 0.5 * f, 1.0);
    }
    c *= i.color;
    c.rgb = min(c.rgb + i.flash * c.a, 1.0);
    // Darkness of the map point this pixel covers in the 2D view (decals: the ground under it);
    // nothing outside the map is ever visible.
    float dark = 0.0;
    if (sMode.y > 0.5) SHROUD_AT(SpriteShroud, SpriteShroudSamp, i.ground, sMode.zw, dark);
    if (any(i.ground < float2(0.0, 0.0)) || any(i.ground >= sMode.zw)) dark = 1.0;
    if (sMode.x < 0.5) {
        if (c.a < 0.004 || dark > 0.996) discard;
        const float3 alb = c.rgb;
        if (sShadow.x > 0.5) {  // sprites receive the sun shadow at their ground point
            float sm = 1.0;
            SHADOW_PCF(SpriteShadowMap, SpriteShadowSamp, i.lpos, sShadow, sm);
            c.rgb *= lerp(sShadow.z, 1.0, sm);
        }
        c.rgb = satur(c.rgb) * plSpriteTint.rgb;  // the light of the time of day
        // Dynamic lights (explosions, muzzle flashes, fires, lamps) on units, buildings and smoke.
        // (a flyer's card: not lit by the lamps under it; the MSL twin explains it)
        c.rgb += alb * pointLights3(i.wpos, float3(0.0, 1.0, 0.0), i.air > 0.5 ? 0.4 : 0.8);
        c.rgb *= dustHaze(float3(i.ground.x, 0.0, i.ground.y));  // Reimagined: drifting dust veils
        c.rgb = lerp(c.rgb, sFogColor.rgb, fogA) * (1.0 - dark);
    } else if (sMode.x < 1.5) {
        c.rgb *= (1.0 - dark) * (1.0 - fogA);
    } else {
        c.rgb = lerp(c.rgb, float3(1.0, 1.0, 1.0), max(dark, fogA));
    }
    return c;
}

// =================================================================================== models
// model_vs/model_fs: lit, textured meshes (house colour, shroud, fog, flash, alpha);
// shadow_fs: the flat shadow polygons as a darkening of what is below; model_shadow_vs: a glTF
// mesh flattened onto its ground plane along the sun (projected shadow, drawn with shadow_fs).
struct MVIn {
    float3 pos : TEXCOORD0;
    float3 nrm : TEXCOORD1;
    float2 uv : TEXCOORD2;
    float4 color : TEXCOORD3;
    float4 params : TEXCOORD4;  // x house (0..1 tint, 2 solid), y lit, z textured, w one-sided
    float2 pbr : TEXCOORD5;     // x gloss (1 - roughness; > 0 marks glTF shading), y metallic
    float4 joints : TEXCOORD6;  // skinning: palette entries / 255 (UBYTE4_NORM)
    float4 weights : TEXCOORD7; // their weights (sum 1; all 0 = rigid)
    float4 apart : TEXCOORD8;   // Assemble part (render3d/model_assembly.hpp): foot xyz, param
    float4 atime : TEXCOORD9;   // t0, dur, motion * 32 / 255, (1 + direction 0..254) / 255 (0 = no part)
};
struct MVOut {
    float4 pos : SV_Position;
    float3 wpos : TEXCOORD0;
    float3 nrm : TEXCOORD1;
    float2 uv : TEXCOORD2;
    float4 color : TEXCOORD3;
    float4 params : TEXCOORD4;
    float4 pbr : TEXCOORD5;
};
// model_vs and model_shadow_vs are separate shader objects with the same block at b0.
cbuffer ModelVU : register(b0, space1) {
    float4x4 mViewProj;
    float4x4 mModel;
    float4 mSun;    // model_shadow_vs only: xyz towards the sun
    float4 mPlane;  // model_shadow_vs only: ground plane, xyz normal, w = dot(normal, point on it)
    float4 mSkin;   // x = first palette entry of this draw (matrices), < 0 = not skinned;
                    // y = drop-in unfold 1 + t (0 = off; render/building_dropin.hpp), z = the model's height (px),
                    // w = Assemble progress 1 + p (0 = off; render/building_assemble.hpp)
    float4 mDrive;  // running gear (render3d/model_drive.hpp): x = 1 on, y = odometer (px), z = spin (radians, + clockwise)
};
// GPU skinning (docs/3d-models.md "Animation"): vertex storage buffer 0 (SPIR-V set 0, DXIL
// t0 space0) = the joint palette, column-major matrices as 4 float4 columns each; a vertex = the
// weighted sum of its (up to) four joints' matrices applied to it (v.w = 1 points, 0 directions).
// (A ByteAddressBuffer, as the light grids: SDL_gpu's Direct3D 12 backend makes every storage buffer view RAW -
// R32_TYPELESS, stride 0 - and a StructuredBuffer read through a raw view is undefined: NVIDIA tolerates it, AMD does
// not (SDL issue #12200; the AMD "no 3D battlefield on Direct3D 12" of #7). Same bytes and layout; SPIR-V maps it to
// the same storage buffer.)
ByteAddressBuffer ModelPalette : register(t0, space0);
float4 Skinned(float4 j, float4 w, float4 v) {
    if (mSkin.x < 0.0 || w.x + w.y + w.z + w.w < 0.001) return v;
    const int base = int(mSkin.x + 0.5);
    float4 r = float4(0.0, 0.0, 0.0, 0.0);
    [unroll] for (int k = 0; k < 4; ++k) {
        const int i = (base + int(j[k] * 255.0 + 0.5)) * 4;
        if (w[k] > 0.0)
            r += w[k] * (asfloat(ModelPalette.Load4(i * 16)) * v.x + asfloat(ModelPalette.Load4((i + 1) * 16)) * v.y +
                         asfloat(ModelPalette.Load4((i + 2) * 16)) * v.z + asfloat(ModelPalette.Load4((i + 3) * 16)) * v.w);
    }
    return r;
}

// Drop-in unfold (render/building_dropin.hpp; the MSL twin: unfoldY in render3d/models_msl.hpp): four
// height bands, folded to 28 % each, extending in turn from the lowest (ease-out-back). k = the band's scale.
float UnfoldY(float y, out float k) {
    k = 1.0;
    if (mSkin.y < 0.5 || y <= 0.0) return y;
    const float t = mSkin.y - 1.0;
    const float bh = max(mSkin.z, 1.0) * 0.25;
    float acc = 0.0;
    [unroll] for (int i = 0; i < 4; ++i) {
        const float e = clamp((t - float(i) * 0.16) / 0.52, 0.0, 1.0) - 1.0;
        const float eb = 1.0 + 2.3 * e * e * e + 1.3 * e * e;
        const float ki = lerp(0.28, 1.0, eb);
        const float lo = float(i) * bh;
        if (y < lo + bh || i == 3) {
            k = ki;
            return acc + (y - lo) * ki;
        }
        acc += bh * ki;
    }
    return y;
}

// Assemble build-up (render/building_assemble.hpp; the MSL twin: assemble in render3d/models_msl.hpp): the
// parts arrive one after another; before its window a part is collapsed onto its foot, after it it stands.
// edge = 1 + px below a glowing cut (0 = none), seam = the weld glow at the foot of a part that just seated.
struct Assembled {
    float3 p;
    float3 n;
    float edge;
    float seam;
};
float EaseBack(float t, float s) {
    const float u = t - 1.0;
    return 1.0 + (s + 1.0) * u * u * u + s * u * u;
}
Assembled Assemble(float3 p, float3 n, float4 pa, float4 pt, float prog) {
    Assembled o;
    o.p = p;
    o.n = n;
    o.edge = 0.0;
    o.seam = 0.0;
    if (pt.w <= 0.0) return o;
    const float s = clamp((prog - pt.x) / max(pt.y, 0.004), 0.0, 1.0);
    const float3 foot = pa.xyz;
    if (s >= 1.0) {
        const float after = (prog - pt.x - pt.y) / 0.05;
        if (after < 1.0) o.seam = 0.85 * (1.0 - max(after, 0.0)) * saturate(1.0 - (p.y - foot.y) / 3.0);
        return o;
    }
    if (s <= 0.0) {
        o.p = foot;
        return o;
    }
    const int motion = int(pt.z * 255.0 / 32.0 + 0.5);
    const float a = (pt.w * 255.0 - 1.0) / 254.0 * 6.2831853;
    const float2 dir = float2(cos(a), sin(a));
    if (motion == 0) {
        const float e = 1.0 - (1.0 - s) * (1.0 - s);
        const float cut = foot.y + pa.w * e;
        o.p.y = min(p.y, cut);
        o.edge = 1.0 + (cut - o.p.y);
    } else if (motion == 1) {
        const float g = smoothstep(0.0, 0.35, s);
        o.p = foot + (p - foot) * lerp(0.6, 1.0, g);
        o.p.y += pa.w * pow(1.0 - s, 2.2) + pa.w * 0.07 * sin(clamp((s - 0.7) / 0.3, 0.0, 1.0) * 3.14159265);
    } else if (motion == 2) {
        const float e = EaseBack(s, 1.2);
        o.p.xz -= dir * (pa.w * (1.0 - e));
        o.p = foot + (o.p - foot) * lerp(0.7, 1.0, min(s * 2.5, 1.0));
    } else if (motion == 3) {
        const float ang = (1.0 - EaseBack(s, 0.9)) * 1.5707963;
        const float c = cos(ang), sn = sin(ang);
        const float3 d = p - foot;
        const float r = dot(d.xz, dir);
        const float r2 = r * c + d.y * sn, y2 = -r * sn + d.y * c;
        o.p = float3(foot.x + d.x + dir.x * (r2 - r), foot.y + y2, foot.z + d.z + dir.y * (r2 - r));
        const float nr = dot(n.xz, dir);
        const float nr2 = nr * c + n.y * sn, ny2 = -nr * sn + n.y * c;
        o.n = float3(n.x + dir.x * (nr2 - nr), ny2, n.z + dir.y * (nr2 - nr));
    } else {
        const float e = EaseBack(s, 0.8);
        o.p.y = max(p.y - pa.w * (1.0 - e), foot.y);
        o.edge = 1.0 + (o.p.y - foot.y);
    }
    return o;
}

// Running gear (render3d/model_drive.hpp; the MSL twin: driveGear in render3d/models_msl.hpp).
void DriveGear(inout float3 p, inout float3 n, float4 a, float4 t) {
    if (mDrive.x < 0.5 || t.w > 0.0) return;
    const int kind = int(t.x * 255.0 + 0.5);
    if (kind < 1 || kind > 3) return;
    const float x = (t.y * 255.0 * 256.0 + t.z * 255.0) / 256.0 - 128.0;
    const float dist = mDrive.y - mDrive.z * x;
    if (kind == 3) {
        p.yz += frac(dist / a.w) * a.xy;
        return;
    }
    const float ang = kind == 1 ? -dist / max(a.z, 0.01) : frac(dist / a.w) * a.z;
    const float c = cos(ang), s = sin(ang);
    const float2 d = p.yz - a.xy;
    p.yz = a.xy + float2(c * d.x - s * d.y, s * d.x + c * d.y);
    n.yz = float2(c * n.y - s * n.z, s * n.y + c * n.z);
}

MVOut model_vs(MVIn i) {
    MVOut o;
    o.pbr = float4(i.pbr, 0.0, 0.0);
    if (mSkin.w > 0.5) {  // Assemble (pbr.z = cut edge, pbr.w = seam glow for the fragment shaders)
        const float4 m = Skinned(i.joints, i.weights, float4(i.pos, 1.0));
        const float4 mn = Skinned(i.joints, i.weights, float4(i.nrm, 0.0));
        const Assembled as = Assemble(m.xyz, mn.xyz, i.apart, i.atime, mSkin.w - 1.0);
        const float4 w = mul(mModel, float4(as.p, 1.0));
        o.pos = mul(mViewProj, w);
        o.wpos = w.xyz;
        o.nrm = mul(mModel, float4(as.n, 0.0)).xyz;
        o.pbr.zw = float2(as.edge, as.seam);
    } else {
        float3 p = i.pos, gn = i.nrm;
        DriveGear(p, gn, i.apart, i.atime);
        float4 m = Skinned(i.joints, i.weights, float4(p, 1.0));
        float k;
        m.y = UnfoldY(m.y, k);
        const float4 w = mul(mModel, m);
        o.pos = mul(mViewProj, w);
        o.wpos = w.xyz;
        float4 mn = Skinned(i.joints, i.weights, float4(gn, 0.0));
        mn.y /= k;
        o.nrm = mul(mModel, mn).xyz;
    }
    o.uv = i.uv;
    o.color = i.color;
    o.params = i.params;
    return o;
}

MVOut model_shadow_vs(MVIn i) {
    MVOut o;
    float3 p = i.pos, gn = i.nrm;
    DriveGear(p, gn, i.apart, i.atime);
    float4 m = Skinned(i.joints, i.weights, float4(p, 1.0));
    float k;
    m.y = UnfoldY(m.y, k);
    if (mSkin.w > 0.5) m.xyz = Assemble(m.xyz, float3(0.0, 1.0, 0.0), i.apart, i.atime, mSkin.w - 1.0).p;
    float3 w = mul(mModel, m).xyz;
    const float3 n = mPlane.xyz;
    const float above = max(dot(n, w) - mPlane.w, 0.0);
    w -= mSun.xyz * (above / max(dot(n, mSun.xyz), 0.2));
    w = w - n * (dot(n, w) - mPlane.w) + n * 0.35;  // onto the plane, just above it
    o.pos = mul(mViewProj, float4(w, 1.0));
    o.wpos = w;
    o.nrm = n;
    o.uv = i.uv;
    o.color = i.color;
    o.params = i.params;
    o.pbr = float4(i.pbr, 0.0, 0.0);
    return o;
}

Texture2D<float4> ModelTex : register(t0, space2);
Texture2D<float4> ModelShroud : register(t1, space2);
SamplerState ModelSamp : register(s0, space2);
SamplerState ModelShroudSamp : register(s1, space2);
Texture2D<float> ModelShadowMap : register(t2, space2);
SamplerComparisonState ModelShadowSamp : register(s2, space2);
Texture2D<float4> ModelSsao : register(t3, space2);  // model_fs: the screen-space ambient occlusion (render3d/ssao.*)
SamplerState ModelSsaoSamp : register(s3, space2);
cbuffer ModelFU : register(b0, space3) {
    float4 mHouse;     // rgb house colour, a = flash
    float4 mSunDir;    // xyz towards the sun, w = alpha
    float4 mLight;     // ambient, diffuse, 1 / flat-ground light, shroud (0 off, 1 on, 2 a flyer: along the view ray)
    float4 mFogColor;  // rgb, a = fog start
    float4 mFog;       // eye xyz, fog end
    float4 mMap;       // map width, height (px), shadow alpha, emission strength (0: alpha is no emission)
    float4x4 mLightVP; // sun shadow map
    float4 mShadow;    // on, texel (uv), diffuse kept in full shadow, depth bias
    float4 mWalk;      // walkable cells: x0, z0 of the footprint's top-left cell (world px), cell mask (bit y*4+x), min height
    float4 mWalkMode;  // x: 0 everything, 1 all but the walkable cells' parts, 2 only them (docs/3d-models.md "Walkable cells");
                       // build-up (render/buildup_fx.hpp): y = cut height (world), z = glow band (px, 0 = none), w = scan drift
    float4 mGPlane;    // the model's ground plane: xyz normal, w = dot(normal, a point on it) (Realistic grade: sand dust)
    float4 mDust;      // sand dust (docs/3d-mode.md "Realistic grade"): x = 1 / the foot band's height (px; 0 = none), y = share;
                       // zw: vehicle wrecks (wreckChar; 0, 0 = a live model)
    float4 mPs1Amb;    // PS1 disc models: rgb = the house ambient (GTE back colour / 4096), w = 1 on
};
// Look through the opening at a part underneath the workshop floor. The
// projection retains parallax. Only rays crossing the well can see the part.
// frame.xy is the centre, zw the lane direction times the half-width.
float wellLight(float3 p, float3 eye, float4 frame, float4 cut) {
    const float h = cut.y - p.y;
    if (h <= 0.0 || h >= -cut.w) discard;
    const float2 hit = p.xz + (eye.xz - p.xz) * (h / max(eye.y - p.y, 0.001)) - frame.xy;
    const float width = length(frame.zw);
    const float2 axis = frame.zw / width;
    if (abs(dot(hit, axis)) > -cut.z || abs(dot(hit, float2(axis.y, -axis.x))) > width) discard;
    return 1.0 - smoothstep(0.0, -cut.w, h);
}

// A building's part above one of its walkable cells (higher than its floor)?
bool WalkPart(float3 wpos) {
    const float2 c = floor((wpos.xz - mWalk.xy) / 32.0);
    if (any(c < float2(0.0, 0.0)) || any(c > float2(3.0, 3.0)) || wpos.y <= mWalk.w) return false;
    return ((uint(mWalk.z) >> (uint(c.y) * 4u + uint(c.x))) & 1u) != 0u;
}

float4 model_fs(MVOut i, bool front : SV_IsFrontFace) : SV_Target0 {
    if (i.params.w > 0.5 && !front) discard;  // PS1 back curtains: only from behind
    if (mWalkMode.x > 0.5 && WalkPart(i.wpos) != (mWalkMode.x > 1.5)) discard;
    float4 c = i.color;
    float emit = 0.0;  // glTF emission folded into the texture alpha (docs/3d-models.md "Emission")
    if (i.params.z > 0.5) {
        const float4 t = ModelTex.Sample(ModelSamp, i.uv);
        if (t.a < 0.5) discard;
        c.rgb *= t.rgb;
        if (mMap.w > 0.0) emit = saturate((1.0 - t.a) * 2.0) * mMap.w;
    }
    // Build-up / selling: the part above the cut is a hologram of cyan scan lines, a warm band glows below it.
    float band = 0.0, rockK = 0.0, liftLight = 1.0;
    if (mWalkMode.w < 0.0 && mWalkMode.z < 0.0) {
        liftLight = wellLight(i.wpos, mFog.xyz, mWalk, mWalkMode);
    } else if (mWalkMode.z < 0.0) {  // Rise from rock (render/building_rise.hpp): y = the ground clip, -z = the rock dust band, w = its share
        const float h = i.wpos.y - mWalkMode.y;
        if (h < 0.0) discard;  // still below the ground
        const float jag = frac(sin(dot(floor(i.wpos.xz * 0.45), float2(12.9898, 78.233))) * 43758.5453);
        rockK = saturate(1.0 - h / (-mWalkMode.z * (0.55 + 0.6 * jag))) * 0.85 * mWalkMode.w;
        rockK = max(rockK, saturate(1.0 - h / 1.2) * mWalkMode.w);  // the broken edge at the ground: all rock
        if (!front) rockK = mWalkMode.w;  // the inside, seen through the cut: rock
    } else if (mWalkMode.z > 0.0) {
        const float d = mWalkMode.y - i.wpos.y;
        if (d < 0.0) {
            if (frac((i.wpos.y - mWalkMode.w) / 3.0) > 0.25) discard;
            return float4(0.12, 0.6, 1.0, 0.4 * mSunDir.w);
        }
        band = saturate(1.0 - d / mWalkMode.z);
    }
    if (i.pbr.z > 0.5) band = max(band, 0.55 * saturate(1.0 - (i.pbr.z - 1.0) / 2.5));  // Assemble: the cut edge ...
    band = max(band, i.pbr.w);                                                  // ... and the weld seams
    const float3 glow = c.rgb / max(max(c.r, max(c.g, c.b)), 0.05);  // the albedo's hue at full brightness
    // Realistic grade (docs/3d-mode.md): the albedo darker; the house colour keeps its strength (an accent).
    const float gk = plGrade.x > 0.0 ? plGrade.x : 1.0;
    c.rgb *= gk;
    if (i.params.x > 1.5) {
        c.rgb = mHouse.rgb;
    } else if (i.params.x > 0.0) {
        const float l = dot(c.rgb, float3(0.299, 0.587, 0.114)) / gk;
        c.rgb = lerp(c.rgb, saturate(mHouse.rgb * l * 1.8), i.params.x);
    }
    float ember = 0.0;  // vehicle wrecks: a hulk is burnt black-brown, embers glow in it
    if (mDust.z > 0.0) {
        const float4 wk = wreckChar(c.rgb, mDust.zw, i.params.z > 0.5 ? i.uv * 55.0 : i.wpos.xz * 0.9 + i.wpos.y * 0.7, 0.0);
        if (wk.a < 0.0) discard;
        c.rgb = wk.rgb;
        ember = wk.a;
    }
    // Ambient occlusion (docs/3d-mode.md "Ambient occlusion"): broad + creases; x on the sky light, y (a smaller
    // share) on the sun's - and on the pre-lit parts (the buildings' baked bodies), whose texture holds the sun.
    if (rockK > 0.0) c.rgb = lerp(c.rgb, float3(0.50, 0.41, 0.31) * gk, rockK);  // Rise from rock: rock dust on the walls
    float2 sao;
    SSAO_MODEL(ModelSsao, ModelSsaoSamp, i.pos.xy, sao);
    if (i.params.y > 0.5) {
        float3 n = normalize(i.nrm);
        if (!front) n = -n;  // two-sided: the inside of a face is lit as its outside
        // ... and fine sand dust settled on the up-facing surfaces and over the model's foot.
        const float dk = sandDustK(i.uv * 61.0, n.y, dot(mGPlane.xyz, i.wpos) - mGPlane.w, mDust) *
                         (1.0 - 0.5 * saturate(i.params.x));
        if (dk > 0.0) c.rgb = lerp(c.rgb, plDustColor.rgb, dk);
        float vis = 1.0;  // the sun shadow map (1 = sunlit)
        if (mShadow.x > 0.5) {
            float sm = 1.0;
            SHADOW_PCF(ModelShadowMap, ModelShadowSamp, mul(mLightVP, float4(i.wpos, 1.0)).xyz, mShadow, sm);
            vis = lerp(mShadow.z, 1.0, sm);
        }
        const float ndl = max(dot(n, mSunDir.xyz), 0.0) * vis;
        const float3 base = c.rgb;
        c.rgb = satur(c.rgb);  // the time of day's saturation (night: towards grey) before the light
        if (i.pbr.x > 0.0) {
            // glTF models: sky ambient (brighter facing up) + a soft fill light from the side
            // opposite the sun, so faces turned away from the sun keep their shape.
            const float3 fillDir = normalize(float3(-mSunDir.x, 0.25, -mSunDir.z));
            const float amb = mLight.x * (0.72 + 0.18 * n.y) + mLight.x * 0.4 * max(dot(n, fillDir), 0.0);
            c.rgb *= sunAmb(amb * sao.x, mLight.y * ndl * sao.y) * mLight.z * (1.0 - 0.2 * i.pbr.y);
        } else if (mPs1Amb.w > 0.5) {
            // PS1 disc models, lit as DUNE.EXE lights them (models_msl.hpp; re/notes/ps1-house-colour.md).
            const float3 lp = float3(-0.57735, 0.57735, 0.57735);
            const float3 lit = min(mPs1Amb.rgb * sao.x + 0.812 * max(dot(n, lp), 0.0) * vis * sao.y, 2.0) * 1.35;
            c.rgb *= lit * sunAmb(mLight.x, mLight.y * max(mSunDir.y, 0.0)) * mLight.z;
        } else {
            c.rgb *= sunAmb(mLight.x * sao.x, mLight.y * ndl * sao.y) * mLight.z;
        }
        if (i.pbr.x > 0.0) {  // glTF materials: a sun highlight (Blinn-Phong), tinted on metals
            const float3 h = normalize(mSunDir.xyz + normalize(mFog.xyz - i.wpos));
            const float sp = pow(max(dot(n, h), 0.0), 6.0 + 90.0 * i.pbr.x * i.pbr.x) * i.pbr.x * step(0.0, ndl);
            c.rgb += sp * (0.25 + 0.45 * i.pbr.y) * lerp(float3(1.0, 1.0, 1.0), base, i.pbr.y) * plInfo.y * plSunColor.rgb;
        }
        c.rgb += base * pointLights4(i.wpos, n, 0.25);  // dynamic lights
    } else if (i.params.y > 0.2) {  // flat-shaded parts: the time of day's light, like the billboards
        c.rgb = satur(c.rgb) * plSpriteTint.rgb * sao.y + c.rgb * pointLights4(i.wpos, float3(0.0, 1.0, 0.0), 0.8);
    }
    c.rgb *= dustHaze(i.wpos);  // Reimagined: drifting dust veils
    c.rgb = min(c.rgb + mHouse.a, 1.0);
    c.rgb += glow * emit;  // may exceed 1 (HDR: blooms)
    if (ember > 0.0) c.rgb += float3(2.6, 0.7, 0.12) * ember;
    c.rgb += float3(1.0, 0.55, 0.2) * (band * band * 1.6) + float3(1.0, 0.95, 0.85) * pow(band, 12.0);
    // Let the shaft bed show through in deep shadow before the part rises into the light.
    c.rgb *= 0.08 + 0.92 * liftLight;
    const float f = smoothstep(mFogColor.a, mFog.w, distance(i.wpos, mFog.xyz)) * aerialK();
    c.rgb = lerp(c.rgb, mFogColor.rgb, f);
    // The shroud after the haze (model_fs in models_msl.hpp; light.w 2: a flyer, along the view ray).
    if (mLight.w > 0.5) {
        float2 sp = i.wpos.xz;
        const float dy = mFog.y - i.wpos.y;
        if (mLight.w > 1.5 && dy > 1.0) sp += (i.wpos.xz - mFog.xz) * (max(i.wpos.y - mGPlane.w, 0.0) / dy);
        float shroudK;
        SHROUD_AT(ModelShroud, ModelShroudSamp, sp, mMap.xy, shroudK);
        c.rgb *= 1.0 - shroudK;
    }
    return float4(c.rgb, mSunDir.w * saturate(2.2 * liftLight));
}

float4 shadow_fs(MVOut i) : SV_Target0 {
    return float4(0.0, 0.0, 0.0, mMap.z);
}

// silhouette_fs (MSL twin in models_msl.hpp): an own unit's model where something nearer hides it (drawn depth-tested
// GREATER, no depth write; Settings::unitSilhouettes) - a thin outline in the house colour (mHouse.rgb): where the
// surface turns away from the eye (mFog.xyz), a band ~mHouse.w px wide through the screen derivative of n.v, plus the
// faces seen edge-on (flat-shaded hulls); the faces turned away are dropped; inside it a faint fill (alpha mSunDir.w), the outline alpha mMap.w.
float4 silhouette_fs(MVOut i) : SV_Target0 {
    const float nv = dot(normalize(i.nrm), normalize(mFog.xyz - i.wpos));
    if (nv < -0.05) discard;  // (the far side: the hidden layers would pile up)
    const float ndv = abs(nv);
    const float band = max(fwidth(ndv), 1e-4) * mHouse.w;
    const float edge = max(1.0 - smoothstep(0.0, band, ndv), 1.0 - smoothstep(0.06, 0.18, ndv));
    return float4(mHouse.rgb, lerp(mSunDir.w, mMap.w, edge));
}

// ================================================================================== Reimagined models (PBR)
// model_pbr_fs (MSL twin: render3d/model_pbr_msl.hpp; docs/3d-models.md "Reimagined models"): model_fs for a
// model with PBR maps - t3 R occlusion / G roughness / B metallic / A house mask, t4 tangent-space normals;
// t5 the screen-space ambient occlusion; uniforms b0 ModelFU, b1 PointLightsFU, b2 PbrFU; the light grid at t6
// (6 samplers).
Texture2D<float4> ModelPbrMap : register(t3, space2);
SamplerState ModelPbrSamp : register(s3, space2);
Texture2D<float4> ModelNrmMap : register(t4, space2);
SamplerState ModelNrmSamp : register(s4, space2);
cbuffer PbrFU : register(b2, space3) {
    float4 pK;   // x normal map strength, y green sign (1 = glTF), z sun highlight, w sky reflection
    float4 pK2;  // x occlusion strength
};
Texture2D<float4> ModelPbrSsao : register(t5, space2);
SamplerState ModelPbrSsaoSamp : register(s5, space2);
float3 PbrNormal(float3 n, float3 wpos, float2 uv, float3 tn) {
    const float3 dp1 = ddx(wpos), dp2 = ddy(wpos);
    const float2 duv1 = ddx(uv), duv2 = ddy(uv);
    const float3 dp2perp = cross(dp2, n), dp1perp = cross(n, dp1);
    const float3 t = dp2perp * duv1.x + dp1perp * duv2.x;
    const float3 b = dp2perp * duv1.y + dp1perp * duv2.y;
    const float m = max(dot(t, t), dot(b, b));
    if (m < 1e-20) return n;
    const float s = rsqrt(m);
    const float2 xy = tn.xy * pK.x;
    return normalize(t * (s * xy.x) - b * (s * xy.y * pK.y) + n * max(tn.z, 0.05));
}

float4 model_pbr_fs(MVOut i, bool front : SV_IsFrontFace) : SV_Target0 {
    if (i.params.w > 0.5 && !front) discard;
    if (mWalkMode.x > 0.5 && WalkPart(i.wpos) != (mWalkMode.x > 1.5)) discard;
    float4 c = i.color;
    float emit = 0.0;
    float4 orm = float4(1.0, 1.0 - i.pbr.x, i.pbr.y, 0.0);
    float3 tn = float3(0.0, 0.0, 1.0);
    if (i.params.z > 0.5) {
        const float4 t = ModelTex.Sample(ModelSamp, i.uv);
        if (t.a < 0.5) discard;
        c.rgb *= t.rgb;
        if (mMap.w > 0.0) emit = saturate((1.0 - t.a) * 2.0) * mMap.w;
        orm = ModelPbrMap.Sample(ModelPbrSamp, i.uv);
        // x, y only (BC5 maps have no blue): z rebuilt (docs/memory.md)
        const float2 nxy = ModelNrmMap.Sample(ModelNrmSamp, i.uv).xy * 2.0 - 1.0;
        tn = float3(nxy, sqrt(saturate(1.0 - dot(nxy, nxy))));
    }
    float band = 0.0, rockK = 0.0, liftLight = 1.0;
    if (mWalkMode.w < 0.0 && mWalkMode.z < 0.0) {
        liftLight = wellLight(i.wpos, mFog.xyz, mWalk, mWalkMode);
    } else if (mWalkMode.z < 0.0) {  // Rise from rock (render/building_rise.hpp): y = the ground clip, -z = the rock dust band, w = its share
        const float h = i.wpos.y - mWalkMode.y;
        if (h < 0.0) discard;  // still below the ground
        const float jag = frac(sin(dot(floor(i.wpos.xz * 0.45), float2(12.9898, 78.233))) * 43758.5453);
        rockK = saturate(1.0 - h / (-mWalkMode.z * (0.55 + 0.6 * jag))) * 0.85 * mWalkMode.w;
        rockK = max(rockK, saturate(1.0 - h / 1.2) * mWalkMode.w);  // the broken edge at the ground: all rock
        if (!front) rockK = mWalkMode.w;  // the inside, seen through the cut: rock
    } else if (mWalkMode.z > 0.0) {
        const float d = mWalkMode.y - i.wpos.y;
        if (d < 0.0) {
            if (frac((i.wpos.y - mWalkMode.w) / 3.0) > 0.25) discard;
            return float4(0.12, 0.6, 1.0, 0.4 * mSunDir.w);
        }
        band = saturate(1.0 - d / mWalkMode.z);
    }
    if (i.pbr.z > 0.5) band = max(band, 0.55 * saturate(1.0 - (i.pbr.z - 1.0) / 2.5));  // Assemble: cut edge, weld seams
    band = max(band, i.pbr.w);
    const float3 glow = c.rgb / max(max(c.r, max(c.g, c.b)), 0.05);
    // Realistic grade (docs/3d-mode.md): the albedo darker; the house colour keeps its strength (an accent).
    const float gk = plGrade.x > 0.0 ? plGrade.x : 1.0;
    c.rgb *= gk;
    float hm = 1.0;
    if (i.params.x > 1.5) {
        c.rgb = mHouse.rgb;
    } else {
        hm = max(i.params.x, orm.a);
        const float l = dot(c.rgb, float3(0.299, 0.587, 0.114)) / gk;
        c.rgb = lerp(c.rgb, saturate(mHouse.rgb * l * 1.8), hm);
    }
    float ember = 0.0;  // vehicle wrecks: a hulk is burnt black-brown, embers glow in its seams (the baked occlusion)
    if (mDust.z > 0.0) {
        const float4 wk = wreckChar(c.rgb, mDust.zw, i.params.z > 0.5 ? i.uv * 55.0 : i.wpos.xz * 0.9 + i.wpos.y * 0.7,
                                    saturate((0.5 - orm.r) * 3.0));
        if (wk.a < 0.0) discard;
        c.rgb = wk.rgb;
        ember = wk.a;
    }
    if (rockK > 0.0) c.rgb = lerp(c.rgb, float3(0.50, 0.41, 0.31) * gk, rockK);  // Rise from rock: rock dust on the walls
    float2 sao;  // ambient occlusion: the screen-space term (broad + creases; x sky, y sun), times the baked one when lit
    SSAO_MODEL(ModelPbrSsao, ModelPbrSsaoSamp, i.pos.xy, sao);
    if (i.params.y > 0.5) {
        float3 n0 = normalize(i.nrm);
        if (!front) n0 = -n0;
        const float3 n = PbrNormal(n0, i.wpos, i.uv, tn);
        const float3 L = mSunDir.xyz;
        const float ndl = max(dot(n, L), 0.0);
        float sh = 1.0;
        if (mShadow.x > 0.5) SHADOW_PCF(ModelShadowMap, ModelShadowSamp, mul(mLightVP, float4(i.wpos, 1.0)).xyz, mShadow, sh);
        const float lit = ndl * lerp(mShadow.z, 1.0, sh);
        const float ao = lerp(1.0, orm.r, saturate(pK2.x));
        float rough = clamp(orm.g, 0.06, 1.0), metal = saturate(orm.b);
        // Realistic grade: fine sand dust on the up-facing surfaces and over the model's foot (matt, not metal).
        const float dk = sandDustK(i.uv * 61.0, n0.y, dot(mGPlane.xyz, i.wpos) - mGPlane.w, mDust) * (1.0 - 0.5 * saturate(hm));
        if (dk > 0.0) {
            c.rgb = lerp(c.rgb, plDustColor.rgb, dk);
            rough = lerp(rough, 0.95, dk);
            metal *= 1.0 - dk;
        }
        if (mDust.z > 0.0) {  // a hulk: sooty, matt
            rough = lerp(rough, 0.92, mDust.z);
            metal *= 1.0 - 0.9 * mDust.z;
        }
        const float3 base = c.rgb;
        c.rgb = satur(c.rgb);
        const float3 fillDir = normalize(float3(-L.x, 0.25, -L.z));
        const float amb = mLight.x * (0.72 + 0.18 * n.y) + mLight.x * 0.4 * max(dot(n, fillDir), 0.0);
        c.rgb *= sunAmb(amb * ao * sao.x, mLight.y * lit * sao.y) * mLight.z * (1.0 - 0.75 * metal);
        const float3 V = normalize(mFog.xyz - i.wpos);
        const float3 H = normalize(L + V);
        const float ndv = max(dot(n, V), 1e-3), ndh = max(dot(n, H), 0.0), vdh = max(dot(V, H), 0.0);
        const float a = rough * rough, a2 = a * a;
        const float dd = ndh * ndh * (a2 - 1.0) + 1.0;
        const float D = a2 / (3.14159 * dd * dd);
        const float k = a * 0.5 + 0.0001;
        const float vis = 1.0 / ((ndl * (1.0 - k) + k) * (ndv * (1.0 - k) + k) * 4.0);
        const float3 f0 = lerp(float3(0.04, 0.04, 0.04), base, metal);
        const float3 F = f0 + (1.0 - f0) * pow(1.0 - vdh, 5.0);
        c.rgb += (D * vis * 3.14159) * F * (lit * mLight.y * mLight.z * pK.z * plInfo.y) * plSunColor.rgb;
        const float3 R = reflect(-V, n);
        const float3 sky = plAmbColor.rgb * lerp(float3(0.62, 0.55, 0.46), float3(0.80, 0.86, 0.95), saturate(R.y * 0.6 + 0.5));
        const float3 fe = f0 + (max(float3(1.0 - rough, 1.0 - rough, 1.0 - rough), f0) - f0) * pow(1.0 - ndv, 5.0);
        c.rgb += sky * fe * (ao * mLight.x * mLight.z * pK.w * (1.0 - 0.6 * rough));
        c.rgb += base * (1.0 - 0.75 * metal) * pointLights6(i.wpos, n, 0.25);
    } else if (i.params.y > 0.2) {  // pre-lit parts: the occlusion's sun share (their texture holds the sun)
        c.rgb = satur(c.rgb) * plSpriteTint.rgb * sao.y + c.rgb * pointLights6(i.wpos, float3(0.0, 1.0, 0.0), 0.8);
    }
    c.rgb *= dustHaze(i.wpos);  // Reimagined: drifting dust veils
    if (mHouse.a > 0.0) c.rgb = min(c.rgb + mHouse.a, 1.0);
    c.rgb += glow * emit;
    if (ember > 0.0) c.rgb += float3(2.6, 0.7, 0.12) * ember;
    c.rgb += float3(1.0, 0.55, 0.2) * (band * band * 1.6) + float3(1.0, 0.95, 0.85) * pow(band, 12.0);
    // Let the shaft bed show through in deep shadow before the part rises into the light.
    c.rgb *= 0.08 + 0.92 * liftLight;
    const float fo = smoothstep(mFogColor.a, mFog.w, distance(i.wpos, mFog.xyz)) * aerialK();
    c.rgb = lerp(c.rgb, mFogColor.rgb, fo);
    // The shroud after the haze (model_fs in models_msl.hpp; light.w 2: a flyer, along the view ray).
    if (mLight.w > 0.5) {
        float2 sp = i.wpos.xz;
        const float dy = mFog.y - i.wpos.y;
        if (mLight.w > 1.5 && dy > 1.0) sp += (i.wpos.xz - mFog.xz) * (max(i.wpos.y - mGPlane.w, 0.0) / dy);
        float shroudK;
        SHROUD_AT(ModelShroud, ModelShroudSamp, sp, mMap.xy, shroudK);
        c.rgb *= 1.0 - shroudK;
    }
    return float4(c.rgb, mSunDir.w * saturate(2.2 * liftLight));
}

// ================================================================================== designed terrain
// HLSL twin of render3d/terrain_v2_msl.hpp (docs/3d-mode.md "Terrain v2"): terrain2_fs (with
// terrain_vs) and rock_vs / rock_fs.
Texture2DArray<float4> T2Alb : register(t0, space2);
Texture2DArray<float4> T2Nor : register(t1, space2);
Texture2D<float4> T2SplatA : register(t2, space2);
Texture2D<float4> T2SplatB : register(t3, space2);
Texture2D<float4> T2Spice : register(t4, space2);
Texture2D<float4> T2Shroud : register(t5, space2);
SamplerState T2MatSamp : register(s0, space2);
SamplerState T2MatSamp2 : register(s1, space2);
SamplerState T2SplatSamp : register(s2, space2);
SamplerState T2SplatSamp2 : register(s3, space2);
SamplerState T2SpiceSamp : register(s4, space2);
SamplerState T2ShroudSamp : register(s5, space2);
Texture2D<float> T2ShadowMap : register(t6, space2);
SamplerComparisonState T2ShadowSamp : register(s6, space2);
cbuffer Terrain2FU : register(b0, space3) {
    float4 t2SunDir;    // xyz towards the sun
    float4 t2Light;     // ambient, diffuse, 1 / flat-ground light, darkest shadow factor
    float4 t2FogColor;  // rgb, a = unused
    float4 t2Fog;       // eye xyz, fog start
    float4 t2Fog2;      // fog end, map width px, map height px, shroud on
    float4 t2Tint[8];   // per material: rgb colour lock (per channel), a = world px per texture repeat
    float4 t2Lum[8];    // per material: rgb colour lock by luminance (target / mean luminance), a = normal strength
    float4 t2Params;    // x unused, y height-blend depth, z macro variation, w luminance share of the lock
    float4x4 t2LightVP; // sun shadow map
    float4 t2Shadow;    // on, texel (uv), -, depth bias
};

float hash12(float2 p) {
    float3 p3 = frac(float3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return frac((p3.x + p3.y) * p3.z);
}
float vnoise(float2 p) {
    const float2 i = floor(p), f = frac(p);
    const float2 u = f * f * (3.0 - 2.0 * f);
    return lerp(lerp(hash12(i), hash12(i + float2(1, 0)), u.x), lerp(hash12(i + float2(0, 1)), hash12(i + float2(1, 1)), u.x), u.y);
}

struct MatS {
    float4 c;
    float3 n;
};

MatS sampleTiled(float2 uv, uint layer, float2 gx, float2 gy, float k) {
    const float l = k * 8.0;
    const float i = floor(l), f = l - i;
    const float2 oa = sin(float2(3.0, 7.0) * i), ob = sin(float2(3.0, 7.0) * (i + 1.0));
    const float4 ca = T2Alb.SampleGrad(T2MatSamp, float3(uv + oa, float(layer)), gx, gy);
    const float4 cb = T2Alb.SampleGrad(T2MatSamp, float3(uv + ob, float(layer)), gx, gy);
    const float4 na = T2Nor.SampleGrad(T2MatSamp2, float3(uv + oa, float(layer)), gx, gy);
    const float4 nb = T2Nor.SampleGrad(T2MatSamp2, float3(uv + ob, float(layer)), gx, gy);
    const float b = smoothstep(0.2, 0.8, f - 0.1 * dot(ca.rgb - cb.rgb, float3(1.0, 1.0, 1.0)));
    MatS m;
    m.c = lerp(ca, cb, b);
    m.n = lerp(na.xyz, nb.xyz, b) * 2.0 - 1.0;
    return m;
}

// Spice at p, ORGANIC (no cell grid): x = presence (0 none .. 1 thin spice or more), y = richness
// (0 thin .. 1 the core of thick spice). The texture holds per cell the presence and the richness
// blurred over two cells; both are read through a three-scale noise warp, the presence with a
// round nine-tap kernel, and the richness is broken into clumps - soft irregular patches with
// denser cores; still the simulated amount (a harvested cell thins out and clears).
float2 spiceField(float2 p, float2 mapSize) {
    const float2 q = p + (float2(vnoise(p / 45.0), vnoise(p / 45.0 + 31.7)) - 0.5) * 26.0 +
                     (float2(vnoise(p / 17.0 + 5.3), vnoise(p / 17.0 + 71.1)) - 0.5) * 14.0 +
                     (float2(vnoise(p / 6.5 + 11.7), vnoise(p / 6.5 + 3.9)) - 0.5) * 5.0;
    const float o = 18.0, od = 13.0;
    const float2 c = T2Spice.SampleLevel(T2SpiceSamp, q / mapSize, 0.0).rg;
    const float presence = saturate((c.r * 0.28 +
                                     (T2Spice.SampleLevel(T2SpiceSamp, (q + float2(o, 0.0)) / mapSize, 0.0).r +
                                      T2Spice.SampleLevel(T2SpiceSamp, (q - float2(o, 0.0)) / mapSize, 0.0).r +
                                      T2Spice.SampleLevel(T2SpiceSamp, (q + float2(0.0, o)) / mapSize, 0.0).r +
                                      T2Spice.SampleLevel(T2SpiceSamp, (q - float2(0.0, o)) / mapSize, 0.0).r) * 0.12 +
                                     (T2Spice.SampleLevel(T2SpiceSamp, (q + float2(od, od)) / mapSize, 0.0).r +
                                      T2Spice.SampleLevel(T2SpiceSamp, (q - float2(od, od)) / mapSize, 0.0).r +
                                      T2Spice.SampleLevel(T2SpiceSamp, (q + float2(od, -od)) / mapSize, 0.0).r +
                                      T2Spice.SampleLevel(T2SpiceSamp, (q - float2(od, -od)) / mapSize, 0.0).r) * 0.06) * 1.004);
    const float clump = vnoise(p / 21.0 + 9.1) * 0.55 + vnoise(p / 47.0 + 2.7) * 0.3 + vnoise(p / 9.0 + 5.5) * 0.15;
    const float rich = saturate(c.g * 2.0 * presence * (0.4 + 1.9 * clump) - 0.12);
    return float2(presence, rich);
}

// Round spots (the original's darker spice mounds): 1 inside a spot .. 0 outside. One jittered
// point per cell of `size` world px, the lattice turned off the map's axes; grow scales the
// spots' radius (0 = none). (A thresholded value noise here read as square blocks.)
float spots(float2 p, float size, float grow) {
    const float2 q = float2(p.x * 0.866 - p.y * 0.5, p.x * 0.5 + p.y * 0.866) / size;
    const float2 i = floor(q), f = q - i;
    float best = 0.0;
    [unroll] for (int y = -1; y <= 1; ++y)
        [unroll] for (int x = -1; x <= 1; ++x) {
            const float2 c = i + float2(float(x), float(y));
            const float2 d = float2(float(x), float(y)) + 0.5 + (float2(hash12(c), hash12(c + 37.3)) - 0.5) * 0.9 - f;
            const float r = (0.2 + 0.27 * hash12(c * 1.7 + 11.1)) * grow;
            const float dist = length(d * float2(1.0, 1.2 + 0.5 * hash12(c + 5.1)));
            best = max(best, 1.0 - smoothstep(r * 0.5, r, dist));
        }
    return best;
}

// Concrete foundation slabs, one per cell (docs/enhanced-graphics.md "Concrete"): crisp seams
// with a bevel that catches / loses the sun, a shade per slab, panel detail by slab (expansion
// joints, bolt plates, drainage slots), faded paint markings, weathering (dirt, oil stains,
// chipped corners) and sand drifted into the seams. look0 = dust colour rgb, a = style; look1 =
// panel detail, weathering, markings, sand drift. px = one screen pixel in cells (anti-aliasing).
float3 concreteSlab(float2 p, float3 base, inout float3 nrm, float4 look0, float4 look1, float px) {
    const float2 cell = floor(p / 32.0);
    const float2 f = p / 32.0 - cell;
    const float h1 = hash12(cell + 0.37), h2 = hash12(cell * 1.7 + 4.1), h3 = hash12(cell * 2.3 + 9.7),
                h4 = hash12(cell * 0.7 + 17.3);
    const float2 q = abs(f - 0.5);
    const float e = 0.5 - max(q.x, q.y);  // distance to the slab edge (cells)
    const float aa = px + 0.004;
    float3 col = base * (0.9 + 0.2 * h4) * float3(1.0 + 0.03 * (h2 - 0.5), 1.0, 1.0 - 0.03 * (h2 - 0.5));
    const float seam = 1.0 - smoothstep(0.012, 0.012 + aa, e);
    const float bev = 1.0 - smoothstep(0.016, 0.075, e);
    const float2 dir = q.x > q.y ? float2(sign(f.x - 0.5), 0.0) : float2(0.0, sign(f.y - 0.5));
    nrm += float3(dir.x, 0.0, dir.y) * bev * 0.85;
    float groove = 0.0, plate = 0.0;
    const float detail = look1.x;
    if (h1 < 0.26 * detail) {  // an expansion joint across the slab
        const float t = h2 < 0.5 ? abs(f.x - 0.5) : abs(f.y - 0.5);
        groove = 1.0 - smoothstep(0.005, 0.005 + aa, t);
    } else if (h1 < 0.5 * detail) {  // bolt plates in the corners
        const float2 cq = abs(q - 0.34);
        const float pq = max(cq.x, cq.y);
        plate = 1.0 - smoothstep(0.05, 0.05 + aa, pq);
        const float rim = plate * smoothstep(0.03, 0.05, pq);  // the plate's raised edge
        nrm += float3(sign(f.x - 0.5) * (cq.x > cq.y ? 1.0 : 0.0), 0.0, sign(f.y - 0.5) * (cq.x > cq.y ? 0.0 : 1.0)) * rim * 0.4;
        groove = max(groove, (1.0 - smoothstep(0.012, 0.012 + aa, length(q - 0.34))) * 0.8);  // the bolt
    } else if (h1 < 0.68 * detail) {  // drainage slots along one edge
        const float along = h2 < 0.5 ? f.x : f.y, across = h2 < 0.5 ? f.y : f.x;
        const float side = h3 < 0.5 ? across : 1.0 - across;
        groove = (1.0 - smoothstep(0.014, 0.014 + aa, abs(side - 0.13))) * step(frac(along * 7.0), 0.55) *
                 step(0.15, along) * step(along, 0.85);
    }
    if (h3 > 1.0 - look1.z) {  // paint: a stripe along one edge, sometimes hazard-striped
        const float t = h4 < 0.5 ? f.y : f.x;
        float band = smoothstep(0.08, 0.08 + aa, t) * (1.0 - smoothstep(0.15, 0.15 + aa, t));
        if (h2 > 0.55) band *= step(0.5, frac((f.x + f.y) * 4.0));
        const float worn = smoothstep(0.2, 0.62, vnoise(p / 2.5) * 0.6 + vnoise(p / 9.0) * 0.4);
        const float3 paint = h1 < 0.8 ? float3(0.74, 0.58, 0.2) : float3(0.8, 0.8, 0.78);
        col = lerp(col, paint * (0.9 + 0.2 * h4), band * worn * 0.75);
    }
    col *= 1.0 - 0.14 * plate;
    // Weathering: grime, oil / scorch stains, chipped corners.
    const float weather = look1.y;
    const float dirt = vnoise(p / 11.0) * 0.6 + vnoise(p / 3.5) * 0.4;
    col *= 1.0 - weather * 0.2 * smoothstep(0.4, 0.85, dirt);
    const float stain = smoothstep(0.6, 0.85, vnoise(p / 6.0 + h1 * 37.0) * 0.75 + vnoise(p / 2.2) * 0.25) *
                        step(h4, 0.12 + 0.25 * weather);
    col = lerp(col, col * float3(0.5, 0.48, 0.46), stain * 0.5);
    const float2 cq2 = 0.5 - q;  // corner chips
    const float chip = step(cq2.x + cq2.y, 0.05 + 0.05 * weather * vnoise(p / 1.5 + h3 * 11.0)) * step(0.5, h2 + 0.3 * weather);
    // Sand: in the seams and grooves, drifting onto the slab edges in patches.
    const float drift = look1.w * smoothstep(0.3, 0.78, vnoise(p / 7.0 + 3.1) * 0.7 + vnoise(p / 2.0) * 0.3);
    const float gap = max(max(seam, groove), chip);
    col *= 1.0 - 0.55 * gap;
    const float sand = saturate(gap * drift * 0.8 + bev * drift * 0.35 + chip * 0.3);
    return lerp(col, look0.rgb * (0.92 + 0.1 * dirt), sand);
}

float4 terrain2_fs(TVOut i) : SV_Target0 {
    const float2 p = i.wpos.xz;
    const float2 mapSize = t2Fog2.yz;
    const float3 dpx = ddx(i.wpos), dpy = ddy(i.wpos);
    const float3 gn = normalize(i.nrm);

    float w[7];
    const float4 a = T2SplatA.Sample(T2SplatSamp, p / mapSize);
    const float4 b = T2SplatB.Sample(T2SplatSamp2, p / mapSize);
    w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w; w[4] = b.x; w[6] = 0.0; w[5] = 0.0;
    // Concrete: a binary per-cell channel, thresholded at 0.5 (exactly the cell edges) with a
    // one-pixel ramp: crisp slab borders, blended over the other materials afterwards.
    const float cfw = max(fwidth(b.y), 1e-3);
    const float cw = smoothstep(0.5 - cfw, 0.5 + cfw, b.y);
    const float pxCells = max(length(dpx.xz), length(dpy.xz)) / 32.0;
    const float2 sf = spiceField(p, mapSize);
    const float amount = (sf.x + sf.y) * (2.0 / 7.0);
    const float grains = vnoise(p / 5.0) * 0.6 + vnoise(p / 15.0) * 0.4;
    // The edge of a field dissolves: the presence against a noise threshold (lobes and specks).
    const float edgeN = vnoise(p / 11.0 + 4.0) * 0.5 + vnoise(p / 4.0 + 8.0) * 0.3 + vnoise(p / 1.7) * 0.2;
    const float cover = smoothstep(-0.12, 0.2, sf.x - (0.15 + 0.6 * edgeN));
    float spice = lerp(cover * 0.78, 1.0, sf.y) * smoothstep(1.0, 0.55, grains - amount * 0.3) * 0.92;
    spice *= saturate((w[0] + w[1]) * 1.6);
    w[0] *= 1.0 - spice;
    w[1] *= 1.0 - spice;
    w[5] = spice;

    const float k = vnoise(p / 160.0);
    const bool steep = gn.y < 0.82;
    const float3 tw = pow(abs(gn), float3(4.0, 4.0, 4.0));
    const float3 tri = tw / (tw.x + tw.y + tw.z);
    float4 c[7];
    float3 nn[7];
    float hmax = -1.0;
    [unroll] for (int m = 0; m < 7; ++m) {
        c[m] = float4(0.0, 0.0, 0.0, 0.0);
        nn[m] = float3(0.0, 0.0, 0.0);
        if (w[m] >= 0.004) {
            const float sc = 1.0 / t2Tint[m].a;
            MatS s = sampleTiled(p * sc, uint(m), dpx.xz * sc, dpy.xz * sc, k);
            float3 n = gn + float3(s.n.x, 0.0, -s.n.y) * t2Lum[m].a;
            if (steep && (m == 2 || m == 3 || m == 4)) {
                const MatS mx = sampleTiled(float2(i.wpos.z, -i.wpos.y) * sc, uint(m), float2(dpx.z, -dpx.y) * sc,
                                            float2(dpy.z, -dpy.y) * sc, k);
                const MatS mz = sampleTiled(float2(i.wpos.x, -i.wpos.y) * sc, uint(m), float2(dpx.x, -dpx.y) * sc,
                                            float2(dpy.x, -dpy.y) * sc, k);
                s.c = s.c * tri.y + mx.c * tri.x + mz.c * tri.z;
                n = gn + (float3(s.n.x, 0.0, -s.n.y) * tri.y + float3(0.0, mx.n.y, mx.n.x) * tri.x +
                          float3(mz.n.x, mz.n.y, 0.0) * tri.z) * t2Lum[m].a;
            }
            c[m] = s.c;
            nn[m] = n;
            hmax = max(hmax, s.c.a + w[m]);
        }
    }
    const float depth = t2Params.y;
    float3 albedo = float3(0.0, 0.0, 0.0), n = float3(0.0, 0.0, 0.0);
    float sum = 0.0;
    [unroll] for (int j = 0; j < 7; ++j) {
        if (w[j] >= 0.004) {
            const float bw = max(c[j].a + w[j] - hmax + depth, 0.0);
            const float L = dot(c[j].rgb, float3(0.299, 0.587, 0.114));
            albedo += lerp(c[j].rgb * t2Tint[j].rgb, L * t2Lum[j].rgb, t2Params.w) * bw;
            n += nn[j] * bw;
            sum += bw;
        }
    }
    albedo /= max(sum, 1e-4);
    n = normalize(sum > 0.0 ? n : gn);
    if (cw > 0.004) {  // concrete slabs over the rest
        const float sc = 1.0 / t2Tint[6].a;
        MatS s = sampleTiled(p * sc, 6u, dpx.xz * sc, dpy.xz * sc, k);
        float3 cn = gn + float3(s.n.x, 0.0, -s.n.y) * t2Lum[6].a;
        const float L = dot(s.c.rgb, float3(0.299, 0.587, 0.114));
        float3 cc = lerp(s.c.rgb * t2Tint[6].rgb, L * t2Lum[6].rgb, t2Params.w);
        cc = concreteSlab(p, cc, cn, t2Tint[7], t2Lum[7], pxCells);
        const float t = sum > 0.0 ? cw : 1.0;
        albedo = lerp(albedo, cc, t);
        n = normalize(lerp(n, normalize(cn), t));
    }
    // Darker spice mounds (the original's spots), more of them in thick fields.
    const float mound = spots(p + (float2(vnoise(p / 23.0 + 1.3), vnoise(p / 23.0 + 9.1)) - 0.5) * 12.0, 13.0, 0.3 + 0.7 * sf.y);
    albedo *= lerp(float3(1.0, 1.0, 1.0), float3(0.85, 0.61, 0.45), spice * mound);
    albedo *= lerp(float3(1.0, 1.0, 1.0), float3(0.95, 0.84, 0.74), spice * smoothstep(0.1, 0.8, sf.y));  // richer, redder where thick
    const float macro = vnoise(p / 700.0) * 0.6 + vnoise(p / 230.0 + 5.0) * 0.4;
    albedo *= 1.0 + t2Params.z * (macro - 0.5);

    const float ndl = max(dot(n, t2SunDir.xyz), 0.0);
    float sm = i.sun;
    if (t2Shadow.x > 0.5) SHADOW_PCF(T2ShadowMap, T2ShadowSamp, mul(t2LightVP, float4(i.wpos, 1.0)).xyz, t2Shadow, sm);
    const float vis = lerp(t2Light.w, 1.0, sm);
    const float3 shade = sunAmb(t2Light.x, t2Light.y * ndl * vis) * t2Light.z;
    float3 rgb = satur(albedo) * shade + albedo * pointLights7(i.wpos, n, 0.3);
    rgb = moonSilver(rgb);  // night: pale ground moonlit silver, not lilac (MSL twin)
    rgb *= dustHaze(i.wpos);  // Reimagined: drifting dust veils (0 strength = off)
    float s2 = 0.0;
    // fog2.w: 0 no shroud, 1 shroud, 2 baked for the Enhanced 2D view (no shroud, no edge fade).
    if (t2Fog2.w > 0.5 && t2Fog2.w < 1.5) s2 = shroudLit(T2Shroud.Sample(T2ShroudSamp, p / mapSize).a);
    const float2 e = min(p, mapSize - p);
    if (t2Fog2.w < 1.5) s2 = max(s2, 1.0 - smoothstep(0.0, 8.0, min(e.x, e.y)));
    const float d = distance(i.wpos, t2Fog.xyz);
    const float f = smoothstep(t2Fog.w, t2Fog2.x, d) * aerialK();
    rgb = lerp(rgb, t2FogColor.rgb, f) * (1.0 - s2);
    return float4(rgb, 1.0);
}

// ================================================================================== faithful designed terrain
// HLSL twin of render3d/terrain_v3_msl.hpp ("Designed (faithful)", docs/3d-mode.md "Terrain v3"):
// terrain3_fs (with terrain_vs) = terrain2_fs with the layout taken from the guide texture
// (render3d/terrain_guide.*: rock coverage, macro relief, tone, ruggedness - read from the
// original tiles at run time). Uses the designed terrain's textures, uniform block and helpers
// above, plus the guide (t7) and its own block (b2). Material layer 7 = the crag rock.
Texture2D<float4> T3Guide : register(t7, space2);
SamplerState T3GuideSamp : register(s7, space2);
// The world beyond the map (docs/3d-mode.md): the far texture (render3d/surround.*).
Texture2D<float4> T3Far : register(t8, space2);
SamplerState T3FarSamp : register(s8, space2);
// Photo terrain (docs/3d-mode.md "Photo terrain"; render3d/photo_terrain.*): the scans' colour, normal (x, y) and
// occlusion / roughness / height arrays; then the screen-space ambient occlusion (render3d/ssao.*).
Texture2DArray<float4> T3PhAlb : register(t9, space2);
SamplerState T3PhSamp : register(s9, space2);
Texture2DArray<float4> T3PhNor : register(t10, space2);
SamplerState T3PhSamp2 : register(s10, space2);
Texture2DArray<float4> T3PhOrh : register(t11, space2);
SamplerState T3PhSamp3 : register(s11, space2);
Texture2D<float4> T3Ssao : register(t12, space2);
SamplerState T3SsaoSamp : register(s12, space2);
cbuffer Terrain3FU : register(b2, space3) {
    float4 t3Guide;        // x cliff height (world px), y guide texels per world px, z 1 = baked from above, w tone relief (px)
    float4 t3Level[5];     // rgb colour of the broken rock's tone level i; a = its upper tone edge (level 4: contour raggedness)
    float4 t3CragTex;      // x 1 / the crag texture's mean luminance, y contrast (gamma), z normal strength, w world px per repeat
    float4 t3RoughTex;     // x 1 / the rough texture's mean luminance, y contrast (gamma), z, w unused
    float4 t3Shade;        // a face's tone: x against its top, y + the part by the side it looks to (towards the sun
                           // lighter); z the pale rim's strength, w the share of the original's fine light and dark
    float4 t3Face;         // x gullies (strength), y ledge line, z darker foot (tone units), w contact shadow on the sand
    float4 t3Slab;         // rgb concrete slab colour, a speckle
    float4 t3SeamLight;    // rgb pale seam colour, a unused
    float4 t3SeamDark;     // rgb dark seam line colour, a unused
    float4 t3DetailSun;    // xyz the sun of the level ground's fine detail, w 1 / its flat-ground light
    float4 t3ReliefLight;  // ambient, diffuse, 1 / flat-ground light of the broken rock (lit by sunDir), w unused
    float4 t3Reim[4];      // "Reimagined" (docs/3d-mode.md): [0] x on, y spice glow, z sand ripples, w gravel;
                           // [1] xy wind direction, z cliff strata, w cavity occlusion; [2] x time, y the world beyond
                           // the map's margin (px), z shadow blue, w world beyond the map: 0 off, 1 the map with it on,
                           // 2 the land beyond;
                           // [3] x world px per shadow texel, y penumbra per px of distance, z sandstone cliffs
    float4 t3Photo[9];     // "Photo terrain": [0] x on, y the scans' share in the colour, z normal strength, w sun sheen;
                           // [1] unused; [2 + layer] rgb = 1 / the scan's mean colour, a = world px per repeat
                           // (layers: 0 sand, 1 ripples, 2 gravel, 3 rock, 4 rough rock, 5 cliff, 6 concrete)
};

// Reimagined: the macro relief's height (kCliffHeight units) for the guide's height gg (Terrain::reliefHeight).
float macroH(float gg) {
    if (t3Reim[0].x < 0.5) return gg;
    const float t = saturate((gg - 0.1333) / 0.8667);
    return gg * (1.6 + 0.8 * t * t * (3.0 - 2.0 * t));
}

// The relief (world px above the ground): the guide's macro height, and on broken rock the
// original's own light and dark as relief (pale = proud, dark = a pocket).
float faithHeight(float4 g, bool macro) {
    return (macro ? macroH(g.g) * t3Guide.x : 0.0) + g.a * (g.b * 2.0 - 1.0) * t3Guide.w;
}

// The guide at world point p, smoothly upsampled (zoomed in, a bilinear tap's kinks at every
// texel border showed the original's tile pixels as blocks and stair-steps): while a guide texel
// covers more than about a pixel a Catmull-Rom bicubic (5 bilinear taps, clamped), minified the
// plain trilinear tap (blended over lod 0.5 .. 1). texPerPx = guide texels per world px.
float4 guideAt(float2 p, float2 mapSize, float texPerPx, float lod) {
    const float4 lin = T3Guide.SampleLevel(T3GuideSamp, p / mapSize, lod);
    if (lod >= 1.0) return lin;
    const float2 size = mapSize * texPerPx;
    const float2 sp = p * texPerPx;
    const float2 t1 = floor(sp - 0.5) + 0.5;
    const float2 f = sp - t1;
    const float2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    const float2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    const float2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    const float2 w3 = f * f * (-0.5 + 0.5 * f);
    const float2 w12 = w1 + w2;
    const float2 a0 = (t1 - 1.0) / size, a12 = (t1 + w2 / w12) / size, a3 = (t1 + 2.0) / size;
    const float c = w12.x * w12.y, n = w12.x * w0.y, so = w12.x * w3.y, we = w0.x * w12.y, ea = w3.x * w12.y;
    float4 r = T3Guide.SampleLevel(T3GuideSamp, a12, lod) * c + T3Guide.SampleLevel(T3GuideSamp, float2(a12.x, a0.y), lod) * n +
               T3Guide.SampleLevel(T3GuideSamp, float2(a12.x, a3.y), lod) * so +
               T3Guide.SampleLevel(T3GuideSamp, float2(a0.x, a12.y), lod) * we +
               T3Guide.SampleLevel(T3GuideSamp, float2(a3.x, a12.y), lod) * ea;
    r = saturate(r / (c + n + so + we + ea));
    return lerp(r, lin, smoothstep(0.5, 1.0, lod));
}

// The guide for the world beyond the map (docs/3d-mode.md "World beyond the map"; sk = the margin in
// world px, the mode: 2 = the land beyond): the map's own guide, mirrored across the edge by its sampler,
// blended by the far texture's weight (b) into the procedural desert it describes (r rock coverage, g relief
// height; sk.zw = its tone and ruggedness there). Every other draw: the guide as it is.
float4 guideX(float2 p, float2 mapSize, float texPerPx, float lod, float4 sk) {
    if (sk.y < 1.5) return guideAt(p, mapSize, texPerPx, lod);
    const float4 f = T3Far.SampleLevel(T3FarSamp, (p + sk.x + 4.0) / (mapSize + 2.0 * sk.x + 8.0), 0.0);
    const float4 fg = float4(f.r, f.g, sk.z, sk.w);
    if (f.b > 0.996) return fg;
    return lerp(guideAt(p, mapSize, texPerPx, lod), fg, f.b);
}

// A column of a cliff face (the rock between two gullies) at coordinate u (world px) across the
// face: x = the position inside the column 0..1, y = a random value per column. Jittered widths.
float2 column(float u, float width, float seed) {
    const float t = u / width;
    const float i = floor(t);
    float bl = i + (hash12(float2(i, seed)) - 0.5) * 0.6;
    float br = i + 1.0 + (hash12(float2(i + 1.0, seed)) - 0.5) * 0.6;
    float idx = i;
    if (t < bl) {
        br = bl;
        bl = i - 1.0 + (hash12(float2(i - 1.0, seed)) - 0.5) * 0.6;
        idx = i - 1.0;
    } else if (t >= br) {
        bl = br;
        br = i + 2.0 + (hash12(float2(i + 2.0, seed)) - 0.5) * 0.6;
        idx = i + 1.0;
    }
    return float2((t - bl) / max(br - bl, 1e-3), hash12(float2(idx + 0.5, seed + 7.0)));
}

// The colour of broken rock of tone t: the original's tone levels (crevices, shaded rock, mid
// rock, lit facets, pale rims) with crisp edges along the tone's contours (aa = half an edge's
// width in tone units) and a little of the continuous tone inside each level.
float3 toneRamp(float t, float aa) {
    const float s0 = smoothstep(t3Level[0].a - aa, t3Level[0].a + aa, t);
    const float s1 = smoothstep(t3Level[1].a - aa, t3Level[1].a + aa, t);
    const float s2 = smoothstep(t3Level[2].a - aa, t3Level[2].a + aa, t);
    const float s3 = smoothstep(t3Level[3].a - aa, t3Level[3].a + aa, t);
    float3 c = lerp(t3Level[0].rgb, t3Level[1].rgb, s0);
    c = lerp(c, t3Level[2].rgb, s1);
    c = lerp(c, t3Level[3].rgb, s2);
    c = lerp(c, t3Level[4].rgb, s3);
    const float centre = -0.75 + s0 * 0.31 + s1 * 0.255 + s2 * 0.25 + s3 * 0.295;
    return c * (1.0 + 0.35 * clamp(t - centre, -0.3, 0.3));
}

// The original's concrete: two slabs per cell (32 x 16 px, a plain grid), a pale seam along
// each slab's south and west edge and a dark line along its north and east edge, the slab colour
// and fine speckle of the original's tiles - and USED, like the Designed concrete: a shade per
// slab, grime in soft blotches, dark stains, hairline cracks, chipped corners, dirt along the
// seams and sand drifted into them. The same with or without a building on it. grainRel = the
// scanned concrete's luminance / its mean; sand = the colour of drifted sand; px = one screen
// pixel in world px.
float3 concreteSlab3(float2 p, float grainRel, inout float3 nrm, float3 sand, float px) {
    const float2 s = float2(p.x / 32.0, p.y / 16.0);
    const float2 cell = floor(s);
    const float2 f = (s - cell) * float2(32.0, 16.0);
    const float h1 = hash12(cell + 0.37), h2 = hash12(cell * 1.7 + 4.1), h3 = hash12(cell * 2.9 + 11.3),
                h4 = hash12(cell * 0.7 + 17.3);
    const float aa = px * 0.75 + 0.05;
    float3 col = t3Slab.rgb * (0.95 + 0.2 * h1) * float3(1.0 + 0.04 * (h2 - 0.5), 1.0, 1.0 - 0.06 * (h2 - 0.5));
    // Speckle (the original's: light specks paler, dark ones red-brown), then the scan's grain.
    const float grain = vnoise(p * 1.9) * 0.55 + vnoise(p * 4.3 + 9.0) * 0.45;
    const float speck = t3Slab.a * (grain - 0.5);
    col *= float3(1.0 + speck, 1.0 + 1.5 * speck, 1.0 + 2.4 * speck) * (1.0 + 0.2 * (grainRel - 1.0));
    // Wear: grime in soft blotches; dark stains on some slabs; dirt gathered along the seams.
    const float dirtN = vnoise(p / 11.0) * 0.6 + vnoise(p / 3.5) * 0.4;
    col *= 1.0 - 0.17 * smoothstep(0.38, 0.85, dirtN);
    const float stain = smoothstep(0.56, 0.85, vnoise(p / 6.0 + h1 * 37.0) * 0.75 + vnoise(p / 2.2) * 0.25) * step(h3, 0.36);
    col = lerp(col, col * float3(0.55, 0.5, 0.46), stain * 0.55);
    const float seamDist = min(min(f.x, 32.0 - f.x), min(f.y, 16.0 - f.y));
    const float edgeBand = 1.0 - smoothstep(0.5, 3.5, seamDist);
    col *= 1.0 - 0.2 * edgeBand * (0.4 + 0.6 * vnoise(p / 4.0 + 5.0));
    // A hairline crack wandering across some slabs.
    const float wander = (vnoise(float2(p.x / 6.0, cell.y * 7.3 + 1.0)) - 0.5) * 9.0;
    const float crack = step(0.84, h4) * (1.0 - smoothstep(0.2, 0.55 + aa, abs(f.y - 8.0 - wander))) *
                        smoothstep(0.0, 4.0, f.x - 28.0 * h2 + 4.0) * 0.8;
    col *= 1.0 - 0.36 * crack;
    // Seams: pale along the south and west edges, dark along the north and east.
    const float south = smoothstep(14.5 - aa, 14.5 + aa, f.y);
    const float west = 1.0 - smoothstep(1.0 - aa, 1.0 + aa, f.x);
    const float north = 1.0 - smoothstep(1.6 - aa, 1.6 + aa, f.y);
    const float east = smoothstep(30.5 - aa, 30.5 + aa, f.x);
    const float worn = 0.75 + 0.25 * vnoise(p / 3.0 + 11.0);
    col = lerp(col, t3SeamDark.rgb, saturate(max(north, east * 0.9)) * (0.85 + 0.15 * worn));
    col = lerp(col, t3SeamLight.rgb, saturate(max(south, west)) * (0.55 + 0.3 * worn));
    // Chipped corners (some), and sand drifted into the seams and the chips in patches.
    const float2 cq = float2(min(f.x, 32.0 - f.x), min(f.y, 16.0 - f.y));
    const float cornerId = hash12(cell * 3.1 + float2(step(16.0, f.x), step(8.0, f.y)) * 5.7 + 2.9);
    const float chip = step(cq.x + cq.y, 2.2 + 3.0 * vnoise(p / 1.5 + h3 * 11.0)) * step(cornerId, 0.38);
    col *= 1.0 - 0.35 * chip;
    const float drift = smoothstep(0.32, 0.78, vnoise(p / 7.0 + 3.1) * 0.7 + vnoise(p / 2.0) * 0.3);
    col = lerp(col, sand * (0.9 + 0.12 * dirtN), saturate(edgeBand * drift * 0.22 + chip * 0.55));
    nrm = lerp(nrm, float3(0.0, 1.0, 0.0), saturate(max(max(south, west), max(north, east))) * 0.7);
    return col;
}

// ---- Reimagined (docs/3d-mode.md "Reimagined"; MSL twin in terrain_v3_msl.hpp) ----
float4 pebbles(float2 p, float size, float density) {
    const float2 q = p / size;
    const float2 ii = floor(q), f = q - ii;
    float4 best = float4(0.0, 0.0, 0.0, 0.0);
    for (int y = -1; y <= 1; ++y)
        for (int x = -1; x <= 1; ++x) {
            const float2 c = ii + float2(float(x), float(y));
            if (hash12(c + 0.71) > density) continue;
            const float2 ctr = float2(float(x), float(y)) + 0.5 + (float2(hash12(c + 3.3), hash12(c + 8.9)) - 0.5) * 0.7;
            const float r = 0.2 + 0.24 * hash12(c + 5.1);
            const float2 d = (f - ctr) / r;
            const float dist = length(d * float2(1.0, 0.8 + 0.5 * hash12(c + 2.2)));
            if (dist < 1.0 && 1.0 - dist > best.x) best = float4(1.0 - dist, d * 0.9, hash12(c + 9.7));
        }
    return best;
}

// ---- Photo terrain (docs/3d-mode.md "Photo terrain"; MSL twin in terrain_v3_msl.hpp) ----
struct PhS {
    float3 d;    // the scan's colour / its mean colour
    float2 n;    // tangent-space normal, x and y
    float3 orh;  // ambient occlusion, roughness, height
};
PhS photoTap(float2 uv, uint layer, float3 inv, float2 gx, float2 gy, float k) {
    const float l = k * 8.0;
    const float i = floor(l);
    const float b = smoothstep(0.25, 0.75, l - i);
    gx *= 0.8;  // (a little sharper than the footprint asks for)
    gy *= 0.8;
    PhS r;
    r.d = float3(0.0, 0.0, 0.0);
    r.n = float2(0.0, 0.0);
    r.orh = float3(0.0, 0.0, 0.0);
    if (b < 0.999) {
        const float3 q = float3(uv + sin(float2(3.0, 7.0) * i), float(layer));
        r.d += T3PhAlb.SampleGrad(T3PhSamp, q, gx, gy).rgb * (1.0 - b);
        r.n += T3PhNor.SampleGrad(T3PhSamp2, q, gx, gy).rg * (1.0 - b);
        r.orh += T3PhOrh.SampleGrad(T3PhSamp3, q, gx, gy).rgb * (1.0 - b);
    }
    if (b > 0.001) {
        const float3 q = float3(uv + sin(float2(3.0, 7.0) * (i + 1.0)), float(layer));
        r.d += T3PhAlb.SampleGrad(T3PhSamp, q, gx, gy).rgb * b;
        r.n += T3PhNor.SampleGrad(T3PhSamp2, q, gx, gy).rg * b;
        r.orh += T3PhOrh.SampleGrad(T3PhSamp3, q, gx, gy).rgb * b;
    }
    const float2 um = float2(uv.x * 0.8 - uv.y * 0.6, uv.x * 0.6 + uv.y * 0.8) * 0.29 + 0.37;
    const float2 mx = float2(gx.x * 0.8 - gx.y * 0.6, gx.x * 0.6 + gx.y * 0.8) * 0.29, my = float2(gy.x * 0.8 - gy.y * 0.6, gy.x * 0.6 + gy.y * 0.8) * 0.29;
    const float m = dot(T3PhAlb.SampleGrad(T3PhSamp, float3(um, float(layer)), mx, my).rgb * inv, float3(0.299, 0.587, 0.114));
    r.d *= inv * lerp(1.0, m, 0.7);
    r.n = r.n * 2.0 - 1.0;
    return r;
}
void photoAdd(PhS t, float w, float nk, inout float3 d, inout float2 n, inout float3 orh, inout float sum) {
    const float bw = w * lerp(1.0, 0.25 + 1.5 * t.orh.b, 0.7 * saturate(4.0 * w * (1.0 - w)));
    d += t.d * bw;
    n += t.n * (nk * bw);
    orh += t.orh * bw;
    sum += bw;
}

// ---- Reimagined round 2: sandstone cliffs, soft cast shadows (MSL twin in terrain_v3_msl.hpp) ----
float3 sandstone(float2 uv, float px, out float2 nt, out float occ) {
    const float fine = 1.0 - smoothstep(0.4, 1.6, px), mid = 1.0 - smoothstep(1.2, 4.0, px);
    const float sw = (vnoise(float2(uv.x / 90.0, uv.y / 60.0)) - 0.5) * 1.4 + (vnoise(uv / 17.0 + 5.0) - 0.5) * 0.12;
    const float s = uv.y / 14.0 + sw;
    const float id = floor(s), f = s - id;
    const float h1 = hash12(float2(id, 17.0)), h2 = hash12(float2(id, 41.0));
    float3 col = lerp(float3(0.60, 0.38, 0.24), float3(0.74, 0.54, 0.35), smoothstep(0.2, 0.6, h1));
    col = lerp(col, float3(0.8, 0.65, 0.47), smoothstep(0.88, 0.98, h1));
    col *= 0.92 + 0.16 * vnoise(float2(uv.x / 40.0, id * 3.1));
    const float lam = vnoise(float2(uv.x / 30.0, uv.y * 0.9 + id));
    col *= 1.0 + (lam - 0.5) * 0.12 * mid;
    const float grp = floor(s / 3.0);
    const float wid = 14.0 + 20.0 * hash12(float2(grp, 5.0));
    const float2 c = column(uv.x + (vnoise(float2(uv.y / 11.0, grp)) - 0.5) * 4.0 + grp * 37.0, wid, grp * 3.7 + 1.0);
    const float e = min(c.x, 1.0 - c.x) * wid;
    const float crackOn = smoothstep(0.45, 0.75, vnoise(float2(uv.x / 9.0, uv.y / 13.0) + 7.0));
    const float joint = (1.0 - smoothstep(0.0, 0.6 + px * 0.6, e)) * mid * crackOn;
    col *= (0.9 + 0.2 * c.y) * (1.0 - 0.32 * joint);
    const float bevel = (1.0 - smoothstep(0.0, 3.0, c.x * wid)) - (1.0 - smoothstep(0.0, 3.0, (1.0 - c.x) * wid));
    const float2 fl = column(uv.x + (vnoise(float2(uv.y / 7.0, grp)) - 0.5) * 2.5, 5.0 + 5.0 * hash12(float2(grp, 9.0)), grp * 1.3 + 4.0);
    const float flute = smoothstep(0.25, 0.65, vnoise(float2(uv.x / 40.0, uv.y / 30.0) + 11.0)) * mid;
    col *= 1.0 - 0.18 * flute * pow(abs(fl.x * 2.0 - 1.0), 3.0);
    nt.x = bevel * 0.55 * mid * crackOn + (fl.x - 0.5) * 1.5 * flute + (vnoise(uv / 5.0 + 2.0) - 0.5) * 0.5 * fine;
    const float lipW = 0.6 + 0.4 * h2;
    const float lip = smoothstep(0.78, 0.98, f) * lipW, under = (1.0 - smoothstep(0.0, 0.12, f)) * lipW;
    nt.y = (lip * 0.9 - under * 0.7) * mid + (vnoise(uv / 4.0 + 8.0) - 0.5) * 0.4 * fine;
    col *= 1.0 + 0.1 * lip * mid;
    occ = (1.0 - 0.4 * under * mid) * (1.0 - 0.35 * joint);
    col *= 1.0 + (vnoise(uv * 1.1) - 0.5) * 0.16 * fine + (vnoise(uv * 0.33 + 9.0) - 0.5) * 0.12 * mid;
    col *= 1.0 - 0.18 * smoothstep(0.6, 0.9, vnoise(float2(uv.x / 3.5, uv.y / 70.0) + 3.0)) * mid;
    return col;
}

void reimCliff(float3 wpos, float3 gn, float px, float w, bool ng, inout float3 albedo, inout float3 n, inout float ao,
               float3 dpx, float3 dpy) {
    if (w < 0.004) return;
    float2 bw = pow(abs(gn.xz) + 1e-4, float2(4.0, 4.0));
    bw = saturate(bw / (bw.x + bw.y) * 1.25 - 0.125);  // (one projection only on most faces)
    const float sx = gn.x >= 0.0 ? 1.0 : -1.0, sz = gn.z >= 0.0 ? 1.0 : -1.0;
    float2 ntX = float2(0.0, 0.0), ntZ = float2(0.0, 0.0);
    float oX = 1.0, oZ = 1.0;
    float3 col = float3(0.0, 0.0, 0.0);
    if (t3Photo[0].x > 0.5) {
        // Photo terrain: the layered sandstone scan on the two vertical projections, in the sandstone's own ochre.
        const float sc = 1.0 / t3Photo[7].a;
        const float kk = vnoise(wpos.xz / 83.0 + wpos.y / 61.0 + 3.0);
        const float bed = vnoise(float2((wpos.x + wpos.z) / 150.0, wpos.y / 16.0 + 4.0));
        const float3 base = lerp(float3(0.68, 0.46, 0.30), float3(0.85, 0.64, 0.43), smoothstep(0.25, 0.7, bed));
        if (bw.x > 0.01) {
            const PhS t = photoTap(float2(-wpos.z * sx, -wpos.y) * sc, 5u, t3Photo[7].rgb,
                                   float2(-dpx.z * sx, -dpx.y) * sc, float2(-dpy.z * sx, -dpy.y) * sc, kk);
            const float tl = dot(t.d, float3(0.299, 0.587, 0.114));
            col += base * lerp(float3(tl, tl, tl), t.d, 0.6) * bw.x;
            ntX = t.n * (1.3 * t3Photo[0].z);
            oX = lerp(1.0, t.orh.r, 0.65);
        }
        if (bw.y > 0.01) {
            const PhS t = photoTap(float2(wpos.x * sz, -wpos.y) * sc + 0.43, 5u, t3Photo[7].rgb,
                                   float2(dpx.x * sz, -dpx.y) * sc, float2(dpy.x * sz, -dpy.y) * sc, kk);
            const float tl = dot(t.d, float3(0.299, 0.587, 0.114));
            col += base * lerp(float3(tl, tl, tl), t.d, 0.6) * bw.y;
            ntZ = t.n * (1.3 * t3Photo[0].z);
            oZ = lerp(1.0, t.orh.r, 0.65);
        }
    } else {
        if (bw.x > 0.01) col += sandstone(float2(-wpos.z * sx, wpos.y), px, ntX, oX) * bw.x;
        if (bw.y > 0.01) col += sandstone(float2(wpos.x * sz, wpos.y) + 311.0, px, ntZ, oZ) * bw.y;
    }
    col *= lerp(float3(1.06, 0.97, 0.9), float3(0.94, 1.0, 1.06), vnoise(wpos.xz / 260.0 + wpos.y / 400.0));
    const float3 tX = float3(0.0, 0.0, -sx), tZ = float3(sz, 0.0, 0.0);
    const float3 fn = normalize(gn + (tX * ntX.x + float3(0.0, ntX.y, 0.0)) * bw.x + (tZ * ntZ.x + float3(0.0, ntZ.y, 0.0)) * bw.y);
    const float foot = 1.0 - smoothstep(2.0, 22.0, wpos.y);
    col *= 1.0 - 0.25 * foot;
    const float scree = (1.0 - smoothstep(7.0, 15.0, wpos.y + (vnoise(wpos.xz / 6.0) - 0.5) * 8.0)) * (1.0 - smoothstep(0.6, 2.5, px));
    float3 fnS = fn;
    if (scree > 0.01) {
        const float4 pb = pebbles(float2(wpos.x + wpos.z, wpos.y * 1.4), 3.6, 0.8);
        const float on = smoothstep(0.0, 0.25, pb.x);
        col = lerp(col, lerp(col * 0.55, float3(0.55, 0.42, 0.31) * (0.75 + 0.5 * pb.w), on), scree);
        fnS = normalize(fn + float3(pb.y, pb.x * 0.6, pb.z) * scree);
    }
    // (Realistic grade: the sandstone calmer - the same family as the paler ground, not an orange wall.)
    if (ng) {
        const float cl = dot(col, float3(0.299, 0.587, 0.114));
        col = lerp(float3(cl, cl, cl), col, 0.6) * float3(1.0, 0.985, 0.94);
    }
    albedo = lerp(albedo, col, w);
    n = normalize(lerp(n, fnS, w));
    ao = lerp(ao, ao * (oX * bw.x + oZ * bw.y) * (1.0 - 0.3 * foot), w);
}

// Soft cast shadows (contact hardening from compares only; see the MSL twin). Reads the designed
// terrain's shadow map directly (glslang does not like textures as function arguments).
static const float2 kDisk[12] = {float2(-0.326, -0.406), float2(-0.840, -0.074), float2(-0.696, 0.457), float2(-0.203, 0.621),
                                 float2(0.962, -0.195), float2(0.473, -0.480), float2(0.519, 0.767), float2(0.185, -0.893),
                                 float2(0.507, 0.064), float2(0.896, 0.412), float2(-0.322, -0.933), float2(-0.792, -0.598)};
float shadowSoft(float3 lp, float2 scr) {
    const float2 uv = float2(lp.x * 0.5 + 0.5, 0.5 - lp.y * 0.5);
    if (t2Shadow.x < 0.5 || any(uv <= float2(0.0, 0.0)) || any(uv >= float2(1.0, 1.0)) || lp.z >= 1.0) return 1.0;
    const float ref = lp.z - t2Shadow.w;
    const float a = 6.2831853 * frac(52.9829189 * frac(dot(scr, float2(0.06711056, 0.00583715))));
    const float ca = cos(a), sa = sin(a);
    const float uvPerPx = t2Shadow.y / max(t3Reim[3].x, 1e-4);
    // Fast path: the pixel and four taps the widest penumbra away agree (open ground, a shadow's core).
    float q = T2ShadowMap.SampleCmpLevelZero(T2ShadowSamp, uv, ref);
    [unroll] for (int j = 0; j < 4; ++j) {
        const float2 d = float2(j == 0 ? 1.0 : j == 1 ? -1.0 : 0.0, j == 2 ? 1.0 : j == 3 ? -1.0 : 0.0);
        q += T2ShadowMap.SampleCmpLevelZero(T2ShadowSamp, uv + float2(d.x * ca - d.y * sa, d.x * sa + d.y * ca) * (7.0 * uvPerPx), ref);
    }
    if (q > 4.995) return 1.0;
    if (q < 0.005) return 0.0;
    float o0 = 0.0, o1 = 0.0, o2 = 0.0;
    [unroll] for (int k = 0; k < 4; ++k) {
        const float2 d = kDisk[k * 3];
        const float2 q = uv + float2(d.x * ca - d.y * sa, d.x * sa + d.y * ca) * (9.0 * uvPerPx);
        o0 += 1.0 - T2ShadowMap.SampleCmpLevelZero(T2ShadowSamp, q, ref);
        o1 += 1.0 - T2ShadowMap.SampleCmpLevelZero(T2ShadowSamp, q, ref - 40.0 * t2Shadow.w);
        o2 += 1.0 - T2ShadowMap.SampleCmpLevelZero(T2ShadowSamp, q, ref - 120.0 * t2Shadow.w);
    }
    if (o0 < 0.01) return 1.0;
    const float dist = 12.0 + 70.0 * (o1 / o0) + 130.0 * (o2 / o0);
    const float r = clamp(0.6 + dist * t3Reim[3].y, 0.6, 7.0) * uvPerPx;
    float s = 0.0;
    [unroll] for (int m = 0; m < 8; ++m) {
        const float2 d = kDisk[m];
        s += T2ShadowMap.SampleCmpLevelZero(T2ShadowSamp, uv + float2(d.x * ca - d.y * sa, d.x * sa + d.y * ca) * r, ref);
    }
    return s / 8.0;
}

void reimagine(float2 p, float3 wpos, float rockW, float faceW, float spice, float rich, float cw, float px, float4 g,
               float4 gb, float3 eye, inout float3 albedo, inout float3 n, inout float ao, inout float glow,
               float2 gx, float2 gy, float dunes, float crag, inout float gloss) {
    const float3 lumW = float3(0.299, 0.587, 0.114);
    const float sandW = (1.0 - rockW) * (1.0 - cw);
    const float rockOnly = rockW * (1.0 - cw);
    const float fine = 1.0 - smoothstep(0.5, 1.8, px);
    const float mid = 1.0 - smoothstep(1.5, 5.0, px);
    const float L = dot(albedo, lumW);
    const float3 tanTint = float3(1.05, 0.98, 0.86);
    // Realistic grade (docs/3d-mode.md "Realistic grade"; MSL twin): pale ochre / khaki sand, the buildable rock a
    // greyer brown with 40 % less contrast, the spice a dark rust / cinnamon. Off: the vivid round-2 palette.
    const bool ng = t3Reim[3].w > 0.5;
    const float rockLift = rockOnly * (1.0 - spice);
    const float Lr = lerp(L, 0.36, 0.45 * faceW);  // calmer faces: the original's near-black gullies lifted
    if (ng) {
        albedo = lerp(float3(L, L, L), albedo, lerp(0.32, 0.5, spice)) * lerp(float3(1.0, 0.95, 0.845), float3(1.08, 0.98, 0.83), spice);
        albedo = lerp(albedo, float3(L, L, L) * float3(0.9, 0.89, 0.88), 0.55 * cw);  // the slabs: a cooler grey, man-made
        const float Lm = dot(lerp(t3Level[2].rgb, t3Level[3].rgb, 0.6), lumW);  // the plain rock's mean tone
        const float Lc = lerp(lerp(L, Lm, 0.4), Lr, faceW);
        albedo *= lerp(1.0, Lc / max(L, 0.03), rockLift);
        albedo = lerp(albedo, float3(Lc, Lc, Lc) * float3(1.16, 0.98, 0.78) * (1.12 + 0.3 * faceW), rockLift * lerp(0.7, 0.9, faceW));
    } else {
        // Palette (round 2): warm Dune ochre - the sand a golden ochre, the rock a darker rust-brown.
        albedo = lerp(float3(L, L, L), albedo, lerp(0.42, 0.52, spice)) * float3(1.08, 0.98, 0.83);
        albedo = lerp(albedo, float3(Lr, Lr, Lr) * float3(1.2, 0.96, 0.76) * (1.05 + 0.35 * faceW), rockLift * lerp(0.6, 0.9, faceW));
    }
    albedo *= 1.0 + (vnoise(p / 300.0 + 11.0) - 0.5) * 0.14 * sandW;
    const float2 wind = t3Reim[1].xy;
    const float warp = vnoise(p / 41.0) * 16.0 + vnoise(p / 9.0 + 4.0) * 3.0;
    const float ph = (dot(p, wind) + warp) * (6.2831853 / 7.0);
    const float ripA = sandW * (1.0 - spice) * mid * t3Reim[0].z * smoothstep(0.3, 0.75, vnoise(p / 63.0 + 3.0)) *
                       (1.0 - saturate(g.g * 6.0));
    const bool photo = t3Photo[0].x > 0.5;
    if (!photo) {
        n += float3(wind.x, 0.0, wind.y) * (-0.28 * cos(ph) * ripA);
        albedo *= 1.0 + 0.03 * sin(ph) * ripA;
        const float4 pb = pebbles(p, 3.4, 0.5);
        const float grav = sandW * (1.0 - spice) * fine * t3Reim[0].w;
        n += float3(pb.y, 0.0, pb.z) * (pb.x * 0.9 * grav);
        albedo *= lerp(1.0, 0.8 + 0.4 * pb.w, smoothstep(0.0, 0.3, pb.x) * grav);
        albedo *= 1.0 + (vnoise(p * 1.7) - 0.5) * 0.12 * fine * sandW;
    }
    if (spice > 0.0) {
        albedo *= lerp(float3(1.0, 1.0, 1.0), lerp(float3(0.95, 0.78, 0.66), float3(0.8, 0.58, 0.48), rich), saturate(spice * 1.4));
        if (ng) {  // rust / cinnamon, not orange: darker, thick spice darkest
            const float Ls = dot(albedo, lumW);
            albedo = lerp(albedo, float3(Ls, Ls, Ls) * lerp(float3(1.42, 0.84, 0.52), float3(1.42, 0.78, 0.46), rich) * lerp(0.9, 0.72, rich),
                          0.85 * saturate(spice * 1.4));
        }
        const float mott = vnoise(p / 6.0 + 13.0) * 0.6 + lerp(0.5, vnoise(p / 2.2 + 5.0), mid) * 0.4;
        albedo *= lerp(1.0, 0.8 + 0.4 * mott, saturate(spice * 1.4));
        const float4 sg = pebbles(p + 41.0, 2.6, 0.25 + 0.7 * saturate(spice * (0.6 + 0.6 * rich)));
        const float on = smoothstep(0.0, 0.25, sg.x) * saturate(spice * 1.6) * mid;
        const float3 rust = (ng ? lerp(float3(0.62, 0.3, 0.15), float3(0.45, 0.18, 0.08), rich)
                                : lerp(float3(0.78, 0.38, 0.17), float3(0.58, 0.2, 0.08), rich)) * (0.8 + 0.4 * sg.w);
        albedo = lerp(albedo, rust, on);
        n += float3(sg.y, 0.0, sg.z) * (sg.x * 1.1 * on);
        ao *= 1.0 - 0.18 * saturate(spice * 1.6) * (1.0 - smoothstep(0.0, 0.2, sg.x)) * mid;
        const float2 cell = floor(p * 1.25);
        const float tw = hash12(cell + 11.1);  // fixed to the ground: a view-dependent twinkle flickered while scrolling (owner, 2026-11-18)
        const float sparkle = step(0.965, hash12(cell + 0.37)) * smoothstep(0.55, 1.0, tw);
        glow += spice * (t3Reim[0].y * (0.35 + 0.65 * vnoise(p / 9.0)) + sparkle * fine * 0.35);
    }
    const float edge = smoothstep(0.04, 0.3, gb.r) * (1.0 - rockW) * (1.0 - cw) * (1.0 - spice);
    if (edge > 0.001) {
        const float4 rb = pebbles(p + 17.0, 7.5, 0.25 + 0.55 * edge);
        const float l2 = dot(t3Level[2].rgb, lumW);
        const float3 rockC = lerp(float3(l2, l2, l2), t3Level[2].rgb, 0.5) * tanTint;
        const float on = smoothstep(0.0, 0.2, rb.x) * edge;
        albedo = lerp(albedo, rockC * (0.75 + 0.45 * rb.w), on);
        n += float3(rb.y, 0.0, rb.z) * (rb.x * 1.3 * edge);
        ao *= 1.0 - 0.25 * edge * (1.0 - smoothstep(0.0, 0.15, rb.x));
    }
    const float c1 = abs(vnoise(p / 11.0 + 3.0) - 0.5), c2 = abs(vnoise(p / 4.3 + 7.0) - 0.5);
    const float crack = ((1.0 - smoothstep(0.0, 0.016 + px * 0.006, c1)) * smoothstep(0.55, 0.75, vnoise(p / 37.0 + 1.0)) * 0.8 +
                         0.5 * (1.0 - smoothstep(0.0, 0.02, c2)) * smoothstep(0.45, 0.7, vnoise(p / 13.0 + 5.0)) * fine) * rockOnly * mid;
    if (!photo) {
        albedo *= 1.0 - (ng ? 0.27 : 0.45) * saturate(crack);  // (Realistic grade: the cracks mostly in the cavity light)
        ao *= 1.0 - 0.3 * saturate(crack);
    }
    const float face = photo ? 0.0 : faceW * rockOnly * t3Reim[1].z;
    if (face > 0.001) {
        const float st = wpos.y / 12.0 + vnoise(p / 25.0) * 1.1 + vnoise(p / 6.0) * 0.25;
        const float band = frac(st), id = floor(st);
        const float ledge = 1.0 - smoothstep(0.0, 0.14, band);
        albedo *= lerp(1.0, (0.9 + 0.2 * hash12(float2(id, 3.7))) * (1.0 - 0.18 * ledge), face);
        n.y += ledge * face * 0.5;
    }
    ao *= 1.0 - t3Reim[1].w * saturate((gb.g - g.g) * 3.0);
    if (photo) {
        // Photo terrain: the scans' detail over the palette's colour (MSL twin).
        const float kk = vnoise(p / 97.0 + 5.0);
        const float patch = smoothstep(0.5, 0.72, vnoise(p / 120.0 + 7.0) * 0.65 + vnoise(p / 29.0 + 2.0) * 0.35);
        // (The stony scan shows by its own height: its tallest stones strewn over the fine sand everywhere.)
        PhS tg;
        tg.d = float3(1.0, 1.0, 1.0);
        tg.n = float2(0.0, 0.0);
        tg.orh = float3(1.0, 1.0, 1.0);
        float wGrav = 0.0;
        if (sandW >= 0.02) {
            const float gsc = 1.0 / t3Photo[4].a;
            tg = photoTap(p * gsc, 2u, t3Photo[4].rgb, gx * gsc, gy * gsc, kk);
            tg.d = max(1.0 + (tg.d - 1.0) * 1.15, float3(0.62, 0.62, 0.62));  // (its darkest debris lifted)
            const float cover = lerp(lerp(0.27, 0.92, saturate(max(patch, edge * 1.5))), 1.0, saturate(spice * 1.5));
            wGrav = sandW * smoothstep(-0.12, 0.12, tg.orh.b - (1.0 - cover));
        }
        const float wFine = sandW - wGrav;
        const float wRough = rockOnly * saturate(max(crag, faceW));
        float wl[7];
        wl[0] = wFine * (1.0 - dunes);
        wl[1] = wFine * dunes;
        wl[2] = wGrav;
        wl[3] = rockOnly - wRough;
        wl[4] = wRough;
        wl[5] = 0.0;
        wl[6] = cw;
        float3 d = float3(0.0, 0.0, 0.0), orh = float3(0.0, 0.0, 0.0);
        float2 nn = float2(0.0, 0.0);
        float sum = 0.0;
        for (int li = 0; li < 7; ++li) {
            if (wl[li] >= 0.02 && li == 2) {
                photoAdd(tg, wl[li], 1.0, d, nn, orh, sum);
            } else if (wl[li] >= 0.02) {
                const float sc = 1.0 / t3Photo[2 + li].a;
                PhS t = photoTap(p * sc, uint(li), t3Photo[2 + li].rgb, gx * sc, gy * sc, kk);
                t.d = 1.0 + (t.d - 1.0) * (li == 0 ? 1.7 : li == 1 ? 1.4 : li <= 4 ? 1.15 : 0.8);
                if (li == 6) t.d = max(t.d, float3(0.72, 0.72, 0.72));  // (the slabs' own stains are drawn by concreteSlab3)
                photoAdd(t, wl[li], li == 1 ? 1.25 : li >= 3 && li <= 4 ? 1.25 : li == 6 ? 0.6 : 1.0, d, nn, orh, sum);
            }
        }
        if (sum > 0.0) {
            d /= sum;
            nn /= sum;
            orh /= sum;
            const float dl = dot(d, lumW);
            const float3 dc = lerp(float3(dl, dl, dl), d, 0.55 * (1.0 - saturate(spice * 1.5)));
            albedo *= lerp(float3(1.0, 1.0, 1.0), dc, t3Photo[0].y) * (1.0 + float3(0.2, 0.2, 0.18) * rockOnly + (0.05 + 0.05 * dunes) * sandW + 0.22 * cw);
            albedo *= lerp(float3(1.0, 1.0, 1.0), lerp(float3(1.07, 0.99, 0.9), float3(0.94, 1.0, 1.05), vnoise(p / 230.0 + 17.0)) *
                                                  (0.93 + 0.14 * vnoise(p / 95.0 + 41.0)), rockOnly);
            n += float3(nn.x, 0.0, -nn.y) * t3Photo[0].z;
            ao *= lerp(1.0, orh.r, 0.75);
            gloss = (1.0 - orh.g) * (1.0 - spice);
        }
    }
}

// Reimagined spice relief, fine part (MSL twin spiceRelH; docs/3d-mode.md "Spice fields in 3D").
float spiceRelH(float2 p, float2 wind) {
    const float warp = vnoise(p / 23.0 + 7.0) * 9.0 + vnoise(p / 6.0 + 2.0) * 2.2;
    const float t = frac((dot(p, wind) + warp) / 10.0);
    const float r = t < 0.78 ? smoothstep(0.0, 0.78, t) : 1.0 - smoothstep(0.78, 1.0, t);
    const float m = vnoise(p / 3.6 + 13.0);
    return r * (0.35 + 0.65 * vnoise(p / 29.0 + 5.0)) + 1.1 * m * m;
}

// Reimagined "Sand drift" (docs/3d-mode.md "Sand drift"; MSL twin in terrain_v3_msl.hpp): soft wind-driven sand
// skimming low over the open sand. driftLayer = one layer of streamers: long thin ribbons along the wind -
// streamlines `gap` px apart (n = the across-wind coordinate b / gap + a bend; bend = the shared slow bend + this
// layer's own, both changing far more along the wind than across it, so the lines snake but never fold, loop or
// cross) - each broken into its own long wisps that flow downwind at `speed` px/s (as = the along-wind coordinate
// minus the travel) and change shape as the bend and the wisps slide past each other. width = a ribbon's half width
// (px; never under ~1 screen px: px = world px per screen px). 0..1.
float driftLayer(float as, float b, float bend, float t, float speed, float width, float gap, float px) {
    const float n = b / gap + bend + hzNoise(float2((as + 0.5 * speed * t) / 47.0, b / 130.0) + 3.0) * 0.5;
    const float id = floor(n);
    const float c = abs(frac(n) - 0.5) * gap;                                   // px to the ribbon's centre line
    const float h = hzHash(float2(id, 7.0));
    const float w = max(width * (0.6 + 0.8 * h), px * 1.1);
    const float lc = 1.0 - smoothstep(0.0, w, c);
    const float seg = smoothstep(0.48, 0.82, hzNoise(float2(as / 130.0 + h * 37.0, id * 1.7)));
    return lc * lc * seg * (0.55 + 0.45 * h);                                    // (a soft ribbon, no hard core)
}
// Ground mode: the point whose sand is seen at wpos while it flows - 2 px above the ground (parallax towards the eye),
// carried downwind at 62 px/s.
float2 driftFlowAt(float3 wpos, float3 eye) {
    const float3 v = normalize(eye - wpos);
    return wpos.xz + v.xz / max(v.y, 0.25) * 2.0 - plDrift.xy * (62.0 * plDrift.z);
}
// The sand drift at the ground point wpos (gn = the mesh normal; eye = the camera; mask = the share of open sand
// there, 0..1; px = world px per screen px). Gusts: patches of activity travelling with the wind faster than the
// veils, rare (~11 % of the sand under one at a middling activity; driftColor.a = the overall activity, with long
// lulls). In a gust, by mode (drift2):
//   x ribbons - two layers of streamers, 1.5 and 4 px above the ground (seen with parallax), the low one thin and
//     quick, the high one broader, softer and slower; faces into the wind feed the low ribbons, lee faces (behind a
//     crest) the high ones (sand spilling over);
//   y the ground's own sand - a thin broken veil (sheets, not lines) in which the ground's grain flows downwind
//     (the caller re-samples the ground at driftFlowAt), strongest on windward faces / crests, weak in the lee. (A
//     sprinkle of bright hopping grains was tried: at 1.5 px cells it twinkled like noise, and lined up; left out.)
// Returns x = the ribbons' cover (alpha), y = the veil's opacity (z, w unused). 0 = none.
float4 sandDrift(float3 wpos, float3 gn, float3 eye, float mask, float px) {
    if (plDrift.w <= 0.0 || mask <= 0.002 || px > 4.5) return float4(0.0, 0.0, 0.0, 0.0);
    const float2 wd = plDrift.xy, wp = float2(-wd.y, wd.x);
    const float t = plDrift.z;
    const float a0 = dot(wpos.xz, wd), b0 = dot(wpos.xz, wp);
    const float gv = hzNoise(float2((a0 - 38.0 * t) / 560.0, (b0 + 3.0 * t) / 330.0) + 21.0);
    const float act = plDriftColor.a;
    const float gust = smoothstep(0.84 - 0.14 * act, 0.97 - 0.08 * act, gv) * mask * plDrift.w * (1.0 - smoothstep(2.0, 4.5, px));
    if (gust <= 0.004) return float4(0.0, 0.0, 0.0, 0.0);
    const float3 v = normalize(eye - wpos);
    const float2 pv = v.xz / max(v.y, 0.25);                                     // (parallax per px of height)
    const float ww = saturate(dot(gn.xz, -wd) * 3.0), lee = saturate(dot(gn.xz, wd) * 3.0);
    float rib = 0.0, veil = 0.0;
    if (plDrift2.x > 0.0) {
        const float bend = hzNoise(float2(a0 / 260.0, b0 / 160.0 + t * 0.05)) * 2.2 + hzNoise(float2((a0 - 60.0 * t) / 95.0, b0 / 140.0) + 9.0) * 1.1;
        const float2 q1 = float2(a0 + dot(pv, wd) * 1.5, b0 + dot(pv, wp) * 1.5);
        const float2 q2 = float2(a0 + dot(pv, wd) * 4.0, b0 + dot(pv, wp) * 4.0 + 37.0);
        const float k1 = driftLayer(q1.x - 74.0 * t, q1.y, bend, t, 74.0, 2.8, 12.0, px) * (0.75 + 0.6 * ww);
        const float k2 = driftLayer(q2.x - 52.0 * t, q2.y, bend * 0.8, t, 52.0, 8.0, 26.0, px) * (0.6 + 0.9 * lee);
        rib = min(gust * (k1 * 1.25 + k2 * 0.75), 0.65) * plDrift2.x;
    }
    if (plDrift2.y > 0.0) {
        const float2 qg = float2(a0 + dot(pv, wd) * 2.0, b0 + dot(pv, wp) * 2.0);
        const float sh = smoothstep(0.38, 0.74, hzNoise(float2((qg.x - 46.0 * t) / 85.0, qg.y / 24.0) + 13.0)) *
                         smoothstep(0.26, 0.68, hzNoise(float2((qg.x - 30.0 * t) / 40.0, qg.y / 52.0) + 4.0));
        veil = min(gust * sh * (0.85 + 0.6 * ww) * (1.0 - 0.65 * lee), 0.9) * plDrift2.y;
    }
    return float4(rib, veil, 0.0, 0.0);
}

float4 terrain3_fs(TVOut i) : SV_Target0 {
    const float2 p = i.wpos.xz;
    const float2 mapSize = t2Fog2.yz;
    // Shroud / the map's edge (fog2.w: 0 no shroud, 1 shroud, 2 baked: no shroud, no edge fade).
    // (The MSL twin leaves early where a whole SIMD group is black; Vulkan 1.0 / SM 6.0 here keep
    // the full path - the same picture.)
    // The world beyond the map (docs/3d-mode.md): sk = its margin (px), the mode (2 = this draw is the land
    // beyond: the map's textures mirrored across the edge by their samplers, blended into the far texture's
    // procedural desert by its weight wF). fog2.w 3 = shroud without the edge fade (2: neither).
    float4 sk = float4(t3Reim[2].yw, 0.5, 0.0);
    const bool ring = sk.y > 1.5;
    // (The procedural rock's tone and ruggedness: mottled like the map's own broken rock, in patches.)
    if (ring) sk.zw = float2(0.5 + (vnoise(i.wpos.xz / 15.0 + 3.0) * 0.6 + vnoise(i.wpos.xz / 4.5 + 9.0) * 0.4 - 0.5) * 0.55,
                             smoothstep(0.38, 0.7, vnoise(i.wpos.xz / 70.0 + 17.0)) * 0.75);
    const float2 outXZ = max(max(-p, p - mapSize), float2(0.0, 0.0));
    const float dOut = length(outXZ);
    float4 fr = float4(0.0, 0.0, 0.0, 0.0);
    if (ring) fr = T3Far.SampleLevel(T3FarSamp, (p + sk.x + 4.0) / (mapSize + 2.0 * sk.x + 8.0), 0.0);
    const float wF = fr.b;
    float s2 = 0.0;
    if (t2Fog2.w > 0.5 && t2Fog2.w < 1.5) s2 = shroudLit(T2Shroud.Sample(T2ShroudSamp, p / mapSize).a);
    if (t2Fog2.w > 2.5) SHROUD_AT(T2Shroud, T2ShroudSamp, p, mapSize, s2);  // (beyond the map: the fixed fog level)
    const float2 ed = min(p, mapSize - p);
    if (t2Fog2.w < 1.5) s2 = max(s2, 1.0 - smoothstep(0.0, 8.0, min(ed.x, ed.y)));
    // Per cell (DesignedTerrain::buildSpiceTex): b > 0 = spice within reach of spiceField, a > 0 =
    // relief within reach of the slope / rim taps. Without them those reads are all zeros: skipped.
    const float4 near = T2Spice.Sample(T2SpiceSamp, p / mapSize);
    const float3 dpx = ddx(i.wpos), dpy = ddy(i.wpos);
    const float3 gn = normalize(i.nrm);
    const bool bake = t3Guide.z > 0.5;

    float4 a = T2SplatA.Sample(T2SplatSamp, p / mapSize);
    float4 b = T2SplatB.Sample(T2SplatSamp2, p / mapSize);
    if (ring) {  // beyond the map: dunes and the far texture's cliff mask further out; no concrete
        a = lerp(a, float4(0.0, 1.0, 0.0, fr.a), wF);
        b.y = 0.0;
    }
    const float cfw = max(fwidth(b.y), 1e-3);
    const float cw = smoothstep(0.5 - cfw, 0.5 + cfw, b.y);
    const float pxWorld = max(length(dpx.xz), length(dpy.xz));
    // The cells no vehicle can use (splat A.a: binary per cell): the only place for the raised
    // cliff look. Rock vehicles can use is always drawn low and light.
    const float cliffM = smoothstep(0.3, 0.7, a.w);

    // ---- the guide: rock outline, relief, tone
    const float lod = max(0.0, log2(pxWorld * t3Guide.y));
    const float tpp = t3Guide.y;
    // A slight warp (under half a guide texel, at about 3 texels) bends the original's pixel
    // diagonals into organic curves; every read below goes through it.
    const float2 pg = p + (float2(vnoise(p * (tpp / 2.9) + 31.0), vnoise(p * (tpp / 2.9) + 57.0)) - 0.5) * (0.9 / tpp);
    const float2 guv = pg / mapSize;
    const float4 g = guideX(pg, mapSize, tpp, lod, sk);
    const float e = 1.5;
    const bool relief = near.a > 0.0 || lod >= 2.0;
    float hE = g.g, hW = g.g, hS = g.g, hN = g.g;
    if (relief) {
        hE = guideX(pg + float2(e, 0.0), mapSize, tpp, lod, sk).g;
        hW = guideX(pg - float2(e, 0.0), mapSize, tpp, lod, sk).g;
        hS = guideX(pg + float2(0.0, e), mapSize, tpp, lod, sk).g;
        hN = guideX(pg - float2(0.0, e), mapSize, tpp, lod, sk).g;
    }
    const float2 mg = float2(macroH(hE) - macroH(hW), macroH(hS) - macroH(hN)) * (t3Guide.x / (2.0 * e));
    const float ml = length(mg);
    const float steep = smoothstep(0.45, 1.05, ml);
    const float tone = g.b * 2.0 - 1.0 + (vnoise(p / 1.3 + 3.0) - 0.5) * t3Level[4].a;
    const float aaT = max(fwidth(tone) * 0.7, 0.012);
    // ---- cliff faces, as the original tiles show their relief (tone units). A face = where the
    // relief climbs (only across the dark faces the original paints on cells no vehicle can
    // use): darker than the top by the side it looks to, the original's big light and dark, tiers
    // of blocky columns with gullies and ledge lines, a dark foot; a pale rim at its top edge.
    const float2 dir = ml > 1e-4 ? mg / ml : float2(0.0, 0.0);
    const float slopeW = smoothstep(0.25, 0.9, ml);
    const float2 sunXZ = normalize(t2SunDir.xz);
    const float facing = dot(-dir, sunXZ);
    float4 gb = T3Guide.SampleLevel(T3GuideSamp, guv, lod + 3.0);  // the surroundings (blurred)
    if (ring) gb = lerp(gb, float4(fr.r, fr.g, 0.5, sk.w), wF);
    const float hF = saturate((g.g - 0.1333) / 0.8667);                   // 0 at a face's foot .. 1 at the top
    const float hL = hF * 2.6 + (vnoise(p / 13.0 + 21.0) - 0.5) * 0.8;
    const float tier = floor(hL), tf = hL - tier;
    const bool ns = dir.y * dir.y + (vnoise(p / 17.0 + 3.0) - 0.5) * 0.5 > 0.5;
    const float uc = (ns ? p.x : p.y) + (vnoise(p / 11.0 + 7.0) - 0.5) * 6.0 + tier * 37.7;
    float2 c1 = column(uc, 8.5, 3.0 + tier), c2 = column(uc + 2.3, 3.4, 71.0 + tier);
    if (ns ? sunXZ.x > 0.0 : sunXZ.y > 0.0) {
        c1.x = 1.0 - c1.x;
        c2.x = 1.0 - c2.x;
    }
    const float gully = lerp(0.15, -0.32, smoothstep(0.42, 0.78, c1.x)) * (0.45 + 1.1 * c1.y) +
                        lerp(0.06, -0.16, smoothstep(0.45, 0.8, c2.x)) * (0.4 + c2.y) + (c1.y - 0.5) * 0.16;
    const float ledge = (1.0 - smoothstep(0.0, 0.16, tf)) * step(0.5, tier) * smoothstep(0.1, 0.3, hF);
    const float tierLight = 0.05 * (tier - 1.0) + 0.07 * smoothstep(0.75, 1.0, tf);
    const float foot = 1.0 - smoothstep(0.03, 0.16, hF);
    // The rim: the height still climbs from below (2 px down the slope) but no longer above.
    float gUp = g.g, gDn = g.g;
    if (relief) {
        gUp = guideX(pg + dir * 2.0, mapSize, tpp, lod, sk).g;
        gDn = guideX(pg - dir * 2.0, mapSize, tpp, lod, sk).g;
    }
    const float climbed = g.g - gDn, climbing = gUp - g.g;
    const float rim = smoothstep(0.35, 0.6, (climbed - climbing) / (climbed + abs(climbing) + 0.004)) *
                      smoothstep(0.012, 0.03, climbed) * smoothstep(0.3, 0.5, hF) *
                      smoothstep(0.3, 0.5, vnoise(p / 5.5 + 19.0)) * saturate(0.25 + 0.75 * facing);
    const float toneDir = t3Shade.x + t3Shade.y * facing;
    const float toneBig = clamp(gb.b * 2.0 - 1.0, -0.35, 0.35);  // the original's big light and dark
    const float toneC = toneDir + 0.5 * toneBig + t3Face.x * gully * (0.5 + 0.5 * saturate(facing + 0.6)) -
                        t3Face.y * ledge - t3Face.z * foot + tierLight + (g.b - gb.b) * 2.0 * t3Shade.w;
    const float aaC = max(fwidth(toneC) * 0.7, 0.012);
    [branch] if (s2 == 1.0) return float4(0.0, 0.0, 0.0, 1.0);
    const float toneMacro = slopeW * (-0.2 + 0.15 * facing) * lerp(0.3, 1.0, cliffM);  // plain rock on a slope: the side only
    const float toneP = lerp(max(tone, -0.18), tone, smoothstep(0.1, 0.9, a.w));  // passable broken rock: dark specks held back

    const float rockW = saturate((g.r - 0.5) * 2.6 + 0.5 + (vnoise(p / 1.6) - 0.5) * 0.25);
    const float sandAll = a.x + a.y;
    const float dunes = sandAll > 1e-3 ? a.y / sandAll : 0.0;

    // Relief normal: the height function at three points.
    const float d = clamp(pxWorld, 0.35, 1.5);
    float3 rn = float3(0.0, 1.0, 0.0);
    if (g.r > 0.02 || g.g > 0.004) {
        const float4 g1 = guideX(pg + float2(d, 0.0), mapSize, tpp, lod, sk);
        const float4 g2 = guideX(pg + float2(0.0, d), mapSize, tpp, lod, sk);
        // Baked from above the macro shape is shaded by the cliff shading above, not by this normal.
        const float h0 = faithHeight(g, !bake);
        float2 grad = float2(faithHeight(g1, !bake) - h0, faithHeight(g2, !bake) - h0) / d;
        // (Photo terrain: the guide's 8-bit height steps would show as contour lines on the calm rock; MSL twin.)
        if (t3Reim[0].x > 0.5 && t3Photo[0].x > 0.5) grad *= smoothstep(0.2, 0.6, length(grad));
        rn = normalize(float3(-grad.x, 1.0, -grad.y));
        if (ring) rn = normalize(lerp(rn, gn, wF));  // (the far texture is coarse: the mesh's own slope there)
    }
    // (Baked: sand on the ramp the mesh makes of a steep face is lit as level ground.)
    float3 gnL = gn;
    if (bake) gnL = normalize(lerp(float3(0.0, 1.0, 0.0), gn, smoothstep(0.8, 0.96, gn.y)));
    const float3 base = normalize(lerp(gnL, rn, rockW));

    // ---- material weights: crag rock (layer 7) on cliffs, rough rock on level broken rock
    const float faceW = steep * saturate(g.g * 4.0);
    const float crag = saturate(g.a * 1.4);
    const float cliffW = faceW * cliffM;
    float w[7];
    w[0] = (1.0 - rockW) * (1.0 - dunes);
    w[1] = (1.0 - rockW) * dunes;
    w[3] = rockW * cliffW;
    w[4] = rockW * (1.0 - cliffW) * crag;
    w[2] = max(rockW - w[3] - w[4], 0.0);
    w[5] = 0.0;
    w[6] = 0.0;
    float2 sf = float2(0.0, 0.0);
    float spice = 0.0;  // (no spice field within reach: no spice)
    // (Beyond the map: a little spice at the very edge at most.)
    const float spiceOut = 1.0 - smoothstep(6.0, 36.0, dOut);
    if (near.b > 0.0 && spiceOut > 0.0) {
        sf = spiceField(p, mapSize) * spiceOut;
        const float amount = (sf.x + sf.y) * (2.0 / 7.0);
        const float grains = vnoise(p / 5.0) * 0.6 + vnoise(p / 15.0) * 0.4;
        // The edge of a field dissolves: the presence against a noise threshold (lobes and specks).
        const float edgeN = vnoise(p / 11.0 + 4.0) * 0.5 + vnoise(p / 4.0 + 8.0) * 0.3 + vnoise(p / 1.7) * 0.2;
        const float cover = smoothstep(-0.12, 0.2, sf.x - (0.15 + 0.6 * edgeN));
        spice = lerp(cover * 0.78, 1.0, sf.y) * smoothstep(1.0, 0.55, grains - amount * 0.3) * 0.92;
        spice *= saturate((1.0 - rockW) * 1.6);
        if (t3Reim[0].x > 0.5) {
            // Reimagined: strays just beyond the field's edge (MSL twin).
            const float halo = smoothstep(0.03, 0.25, sf.x) * (1.0 - cover) * smoothstep(0.35, 0.7, vnoise(p / 13.0 + 3.0));
            if (halo > 0.0) spice = max(spice, halo * spots(p + 7.3, 7.0, 0.9) * 0.8 * saturate((1.0 - rockW) * 1.6));
        }
    }
    w[0] *= 1.0 - spice;
    w[1] *= 1.0 - spice;
    w[5] = spice;

    const float k = vnoise(p / 160.0);
    // (Photo terrain: the old scans give the palette and the height blend only; MSL twin.)
    const bool calm = t3Reim[0].x > 0.5 && t3Photo[0].x > 0.5;
    const bool reimFace = t3Reim[0].x > 0.5 && t3Reim[3].z > 0.5 && gn.y < 0.42 && cw < 0.004;
    const bool steepGeo = !bake && gn.y < 0.82 && !reimFace;  // (baked from above: the mesh only casts shadows)
    const float3 tw = pow(abs(gn), float3(4.0, 4.0, 4.0));
    const float3 tri = tw / (tw.x + tw.y + tw.z);
    float4 c[7];
    float3 nn[7];
    float hmax = -1.0;
    [unroll] for (int m = 0; m < 7; ++m) {
        c[m] = float4(0.0, 0.0, 0.0, 0.0);
        nn[m] = float3(0.0, 0.0, 0.0);
        [branch] if (w[m] >= 0.004) {
            // Slot 3 (cliff) is the crag rock of layer 7 here, drawn out north-south.
            const bool isCrag = m == 3;
            const uint layer = isCrag ? 7u : uint(m);
            const float2 sc = isCrag ? float2(1.0, 0.62) / t3CragTex.w : float2(1.0, 1.0) / t2Tint[m].a;
            const float ns = isCrag ? t3CragTex.z : t2Lum[m].a;
            MatS sm = sampleTiled(p * sc, layer, dpx.xz * sc, dpy.xz * sc, k);
            float3 n = base + float3(sm.n.x, 0.0, -sm.n.y) * ns;
            [branch] if (steepGeo && (m == 2 || m == 3 || m == 4)) {
                const MatS mx = sampleTiled(float2(i.wpos.z, -i.wpos.y) * sc.x, layer, float2(dpx.z, -dpx.y) * sc.x,
                                            float2(dpy.z, -dpy.y) * sc.x, k);
                const MatS mz = sampleTiled(float2(i.wpos.x, -i.wpos.y) * sc.x, layer, float2(dpx.x, -dpx.y) * sc.x,
                                            float2(dpy.x, -dpy.y) * sc.x, k);
                sm.c = sm.c * tri.y + mx.c * tri.x + mz.c * tri.z;
                n = base + (float3(sm.n.x, 0.0, -sm.n.y) * tri.y + float3(0.0, mx.n.y, mx.n.x) * tri.x +
                            float3(mz.n.x, mz.n.y, 0.0) * tri.z) * ns;
            }
            if (calm) {  // (the scan's mean colour: its smallest mip)
                sm.c.rgb = lerp(T2Alb.SampleLevel(T2MatSamp, float3(0.5, 0.5, float(layer)), 16.0).rgb, sm.c.rgb, 0.3);
                n = lerp(base, n, 0.25);
            }
            c[m] = sm.c;
            nn[m] = n;
            hmax = max(hmax, sm.c.a + w[m]);
        }
    }
    // Height blend. The broken materials (crag, rough) give only their light and dark (det):
    // their colour is the original's, by tone.
    const float depth = t2Params.y;
    float3 albedo = float3(0.0, 0.0, 0.0), n = float3(0.0, 0.0, 0.0);
    float sum = 0.0, detC = 0.0, detR = 0.0, brokenSum = 0.0;
    [unroll] for (int j = 0; j < 7; ++j) {
        if (w[j] >= 0.004) {
            const float bw = max(c[j].a + w[j] - hmax + depth, 0.0);
            const float L = dot(c[j].rgb, float3(0.299, 0.587, 0.114));
            if (j == 3) {
                detC += lerp(1.0, pow(L * t3CragTex.x, t3CragTex.y), 0.45) * bw;
                brokenSum += bw;
            } else if (j == 4) {
                detR += pow(L * t3RoughTex.x, t3RoughTex.y) * bw;
                brokenSum += bw;
            } else {
                albedo += lerp(c[j].rgb * t2Tint[j].rgb, L * t2Lum[j].rgb, t2Params.w) * (j == 2 ? 1.0 + toneMacro : 1.0) * bw;
            }
            n += nn[j] * bw;
            sum += bw;
        }
    }
    // Crags: the original's palette by the relief's tone; level broken rock: its own tone.
    albedo = (albedo + toneRamp(toneC, aaC) * detC + toneRamp(toneP + toneMacro * 0.6, aaT) * detR) / max(sum, 1e-4);
    n = normalize(sum > 0.0 ? n : base);
    float reliefW = brokenSum / max(sum, 1e-4);
    // The rim: a pale line on whatever rock lies at the top edge of a face; a soft contact
    // shadow on the ground around the foot of raised rock.
    albedo = lerp(albedo, t3Level[4].rgb * (0.92 + 0.16 * vnoise(p / 1.7 + 5.0)), rim * t3Shade.z * rockW * cliffM * (1.0 - t3Reim[0].x * t3Reim[3].z));  // (Reimagined sandstone: no pale line from the unsculpted guide - it floated off the carved rim as a dotted seam)
    albedo *= 1.0 - t3Face.w * saturate((gb.g - g.g) * 5.0) * (1.0 - rockW);
    // Large-scale variation of the open ground (not of the broken rock nor of the concrete).
    const float macro = vnoise(p / 700.0) * 0.6 + vnoise(p / 230.0 + 5.0) * 0.4;
    albedo *= 1.0 + t2Params.z * (macro - 0.5) * (1.0 - reliefW);

    if (cw > 0.004) {  // concrete slabs over the rest
        const float sc = 1.0 / t2Tint[6].a;
        const MatS sm = sampleTiled(p * sc, 6u, dpx.xz * sc, dpy.xz * sc, k);
        float3 cn = base + float3(sm.n.x, 0.0, -sm.n.y) * t2Lum[6].a;
        const float grainRel = dot(sm.c.rgb, float3(0.299, 0.587, 0.114)) * t2Lum[6].r / max(t3Slab.r, 0.01);
        const float3 cc = concreteSlab3(p, grainRel, cn, t3Level[4].rgb, pxWorld);
        const float t = sum > 0.0 ? cw : 1.0;
        albedo = lerp(albedo, cc, t);
        n = normalize(lerp(n, normalize(cn), t));
        reliefW *= 1.0 - t;
    }
    float cwR = cw;  // the concrete left bare by the sand (Realistic grade)
    if (t3Reim[0].x > 0.5 && t3Reim[3].w > 0.5 && b.a > 0.03 && !ring) {
        // Realistic grade: sand lies over the slabs' edge, ragged, a thin veil further in, a little drifted sand
        // on the ground along the slabs (MSL twin).
        const float nl = vnoise(p / 17.0 + 23.0), nm = vnoise(p / 5.3 + 41.0), nf = vnoise(p / 2.1 + 7.0);
        const float din = (b.a - 0.5) * 24.0;
        const float reach = 0.6 + 13.0 * smoothstep(0.38, 0.8, nl) + 3.0 * nm * nm;
        const float over = 1.0 - smoothstep(reach * 0.25, reach, din + (nf - 0.5) * 0.7 * reach);
        const float veil = (1.0 - smoothstep(2.0, 13.0, din)) * smoothstep(0.4, 0.7, nm * 0.6 + nf * 0.4) * 0.3;
        const float apron = smoothstep(-8.0, -0.5, din) * (0.2 + 0.5 * nl) * (0.6 + 0.4 * nf);
        const float sd = lerp(apron, max(over, veil), cw);
        albedo = lerp(albedo, t3Level[4].rgb * (0.9 + 0.14 * nm), sd);
        cwR = cw * (1.0 - max(over, veil));
        n = normalize(lerp(n, base, sd * 0.8));
    }
    if (spice > 0.0) {
        const float mound = spots(p + (float2(vnoise(p / 23.0 + 1.3), vnoise(p / 23.0 + 9.1)) - 0.5) * 12.0, 13.0, 0.3 + 0.7 * sf.y);
        albedo *= lerp(float3(1.0, 1.0, 1.0), float3(0.85, 0.61, 0.45), spice * mound);
        albedo *= lerp(float3(1.0, 1.0, 1.0), float3(0.95, 0.84, 0.74), spice * smoothstep(0.1, 0.8, sf.y));  // richer, redder where thick
    }

    float ao = 1.0, glow = 0.0, gloss = 0.0;
    const bool reim = t3Reim[0].x > 0.5;
    if (reim) {
        reimagine(p, i.wpos, rockW, faceW, spice, sf.y, cwR, pxWorld, g, gb, t2Fog.xyz, albedo, n, ao, glow, dpx.xz, dpy.xz,
                  dunes, crag, gloss);
        // The spice's fine relief: its normal and its self-shadow towards the low sun (MSL twin).
        const float spA = spice * (0.55 + 0.45 * sf.y) * (1.0 - smoothstep(1.2, 3.5, pxWorld)) * (1.0 - cwR);
        if (spA > 0.01) {
            const float2 wind = t3Reim[1].xy;
            const float h0 = spiceRelH(p, wind);
            const float hx = spiceRelH(p + float2(0.8, 0.0), wind), hz = spiceRelH(p + float2(0.0, 0.8), wind);
            n = normalize(n) - float3(hx - h0, 0.0, hz - h0) * (spA / 0.8);
            const float2 sd = normalize(t2SunDir.xz);
            const float tanE = t2SunDir.y / max(length(t2SunDir.xz), 1e-3);
            const float o1 = (spiceRelH(p + sd * 1.6, wind) - h0) * spA - 1.6 * tanE;
            const float o2 = (spiceRelH(p + sd * 3.6, wind) - h0) * spA - 3.6 * tanE;
            ao *= 1.0 - 0.55 * saturate(max(o1, o2) * 2.5) * saturate(spice * 1.5);
        }
        n = normalize(n);
        // Round 2: the mesh's steep faces in world-space sandstone, lit by their own relief.
        const float cliffGeo = (1.0 - smoothstep(0.42, 0.78, gn.y)) * (1.0 - cw) * t3Reim[3].z;
        reimCliff(i.wpos, gn, pxWorld, cliffGeo, t3Reim[3].w > 0.5, albedo, n, ao, dpx, dpy);
        reliefW = lerp(reliefW, 1.0, cliffGeo);
    }

    // Light: level ground under detailSun + the sun shadow map; broken rock under sunDir (baked
    // from above without cast shadow: the original's shading of the rock is in its tone levels).
    // (Baked: sand under the ramp the mesh makes of a steep lee face is looked up at ground level.)
    float3 sp = i.wpos;
    if (bake && rockW < 0.5 && gn.y < 0.85 && dot(gn.xz, t2SunDir.xz) < 0.0) sp.y = 0.0;
    float sv = i.sun;
    if (t2Shadow.x > 0.5) {
        const float3 lp = mul(t2LightVP, float4(sp, 1.0)).xyz;
        if (reim && t3Reim[3].y > 0.0) sv = shadowSoft(lp, i.pos.xy);
        else SHADOW_PCF(T2ShadowMap, T2ShadowSamp, lp, t2Shadow, sv);
    }
    const float visAll = lerp(t2Light.w, 1.0, sv);
    const float vis = bake ? lerp(visAll, 1.0, slopeW * 0.7 * rockW) : visAll;
    // Realistic grade: ground occlusion - the sky light cut round the foot of buildings and walls (splat B.b; MSL twin).
    const float aoG = reim && t3Reim[3].w > 0.5 && !ring ? 1.0 - 0.62 * smoothstep(0.04, 0.72, b.b) : 1.0;
    const float aoS = 1.0 - 0.2 * (1.0 - aoG);  // (a little of the sun too: a contact shadow)
    // Ambient occlusion (docs/3d-mode.md): the screen-space term on the sky light only - the darker of it and the
    // buildings' ground occlusion (the same crease: not both).
    float sao;
    SSAO_AT(T3Ssao, T3SsaoSamp, i.pos.xy, sao);
    const float aoA = min(aoG, sao);
    const float3 shadeFlat = sunAmb(t2Light.x * aoA, t2Light.y * max(dot(n, t3DetailSun.xyz), 0.0) * vis * aoS) * t3DetailSun.w;
    const float3 shadeRelief = sunAmb(t3ReliefLight.x * aoA, t3ReliefLight.y * max(dot(n, t2SunDir.xyz), 0.0) * vis * aoS) * t3ReliefLight.z;
    const float3 shade = lerp(shadeFlat, shadeRelief, reliefW);
    float3 rgb = satur(albedo) * shade + albedo * pointLights13(i.wpos, n, 0.3);
    if (reim) {
        // (Round 2: faces turned away from the sun take the sky's blue too.)
        const float lit = sv * saturate(dot(n, t2SunDir.xyz) * 4.0 + 0.15);
        rgb *= lerp(float3(1.0 - 0.13 * t3Reim[2].z, 1.0 - 0.07 * t3Reim[2].z, 1.0 + 0.06 * t3Reim[2].z), float3(1.0, 1.0, 1.0), lit) * ao;
        rgb += float3(1.0, 0.42, 0.1) * glow;
        if (gloss > 0.0) {  // Photo terrain: a faint sheen of the low sun on the smoother surfaces (the scans' roughness)
            const float3 hv = normalize(t2SunDir.xyz + normalize(t2Fog.xyz - i.wpos));
            rgb += plSunColor.rgb * (pow(max(dot(n, hv), 0.0), 18.0) * gloss * gloss * t3Photo[0].w * sv * visAll);
        }
    }
    rgb = moonSilver(rgb);  // night: pale ground moonlit silver, not lilac (MSL twin)
    if (plDrift.w > 0.0) {  // Reimagined: sand drift (docs/3d-mode.md "Sand drift"; MSL twin)
        const float4 dr = sandDrift(i.wpos, gn, t2Fog.xyz, (1.0 - rockW) * (1.0 - cw) * (1.0 - spice), pxWorld);
        const float3 lit = sunAmb(t2Light.x, t2Light.y * max(t3DetailSun.y, 0.0) * visAll) * t3DetailSun.w;
        if (dr.y > 0.0) {  // the ground's own sand flowing (MSL twin)
            const float2 fq = driftFlowAt(i.wpos, t2Fog.xyz), fq2 = fq - plDrift.xy * 3.0;
            float dA;
            if (reim && t3Photo[0].x > 0.5) {
                const uint li = dunes > 0.5 ? 1u : 0u;
                const float sc = 1.0 / t3Photo[2 + li].a;
                const float3 c = (T3PhAlb.SampleGrad(T3PhSamp, float3(fq * sc, float(li)), dpx.xz * sc, dpy.xz * sc).rgb +
                                  T3PhAlb.SampleGrad(T3PhSamp, float3(fq2 * sc, float(li)), dpx.xz * sc, dpy.xz * sc).rgb) * t3Photo[2 + li].rgb;
                dA = 1.0 + (dot(c, float3(0.1495, 0.2935, 0.057)) - 1.0) * 2.6;
            } else {
                dA = 0.78 + 0.44 * (hzNoise(fq / 1.3) * 0.5 + hzNoise(fq2 / 1.3 + 5.0) * 0.5);
            }
            rgb *= lerp(1.0, dA * 1.1, dr.y * lerp(0.4, 1.0, sv));
        }
        if (dr.x > 0.0) rgb = lerp(rgb, satur(plDriftColor.rgb) * lit, dr.x * lerp(0.3, 1.0, sv));  // (faint in the shade)
    }
    rgb *= dustHaze(i.wpos);  // Reimagined: drifting dust veils (0 strength = off)
    if (sk.y > 0.5) {
        // The world beyond the map: the land out there a little darker and greyer (clearly not the
        // battlefield), and a faint pale line along the map's edge.
        const float outW = smoothstep(0.0, 20.0, dOut);
        const float grey = dot(rgb, float3(0.299, 0.587, 0.114));
        const float2 bt = plEdge.x > 0.5 ? float2(0.3, 0.12) : float2(0.22, 0.15);  // (with the fixed fog: MSL twin)
        rgb = lerp(rgb, float3(grey, grey, grey), bt.x * outW) * (1.0 - bt.y * outW);
        const float dl = ring ? dOut : max(min(ed.x, ed.y), 0.0);
        const float lw = max(2.2, pxWorld * 1.3);
        rgb += float3(1.0, 0.88, 0.66) * (0.055 * exp(-dl * dl / (lw * lw)) * min(1.0, 2.2 / lw * 1.6));
    }
    const float dist = distance(i.wpos, t2Fog.xyz);
    float f = smoothstep(t2Fog.w, t2Fog2.x, dist) * aerialK();
    if (sk.y > 0.5) f = max(f, edgeHazeK(p, mapSize));  // (beyond the map: into the haze with distance from it)
    rgb = lerp(rgb, t2FogColor.rgb, f) * (1.0 - s2);
    return float4(rgb, 1.0);
}

struct RVIn {
    float3 pos : TEXCOORD0;
    float3 nrm : TEXCOORD1;
    float2 uv : TEXCOORD2;
    float4 i0 : TEXCOORD3;  // instance: position xyz, yaw (radians)
    float4 i1 : TEXCOORD4;  // scale xyz, texture layer
    float4 i2 : TEXCOORD5;  // sun visibility, ground y, top y, brightness
};
struct RVOut {
    float4 pos : SV_Position;
    float3 wpos : TEXCOORD0;
    float3 nrm : TEXCOORD1;
    float2 uv : TEXCOORD2;
    float layer : TEXCOORD3;
    float sun : TEXCOORD4;
    float ao : TEXCOORD5;
    float bright : TEXCOORD6;
};
cbuffer RockVU : register(b0, space1) {
    float4x4 rViewProj;
};
RVOut rock_vs(RVIn i) {
    const float c = cos(i.i0.w), s = sin(i.i0.w);
    const float3 q = i.pos * i.i1.xyz;
    const float3 w = float3(c * q.x - s * q.z, q.y, s * q.x + c * q.z) + i.i0.xyz;
    const float3 m = i.nrm / i.i1.xyz;
    RVOut o;
    o.pos = mul(rViewProj, float4(w, 1.0));
    o.wpos = w;
    o.nrm = float3(c * m.x - s * m.z, m.y, s * m.x + c * m.z);
    o.uv = i.uv;
    o.layer = i.i1.w;
    o.sun = i.i2.x;
    o.ao = saturate((w.y - i.i2.y) / max(i.i2.z - i.i2.y, 1.0));
    o.bright = i.i2.w;
    return o;
}

Texture2DArray<float4> RockTex : register(t0, space2);
Texture2D<float4> RockShroud : register(t1, space2);
SamplerState RockSamp : register(s0, space2);
SamplerState RockShroudSamp : register(s1, space2);
Texture2D<float> RockShadowMap : register(t2, space2);
SamplerComparisonState RockShadowSamp : register(s2, space2);
Texture2D<float4> RockSsao : register(t3, space2);  // the screen-space ambient occlusion (render3d/ssao.*)
SamplerState RockSsaoSamp : register(s3, space2);
cbuffer RockFU : register(b0, space3) {
    float4 rSunDir;
    float4 rLight;
    float4 rFogColor;
    float4 rFog;
    float4 rFog2;
    float4 rTint[8];
    float4x4 rLightVP;  // sun shadow map
    float4 rShadow;     // on, texel (uv), -, depth bias
};
float4 rock_fs(RVOut i) : SV_Target0 {
    const uint layer = uint(i.layer + 0.5);
    const float3 t = RockTex.Sample(RockSamp, float3(i.uv, float(layer))).rgb;
    const float L = dot(t, float3(0.299, 0.587, 0.114));
    const float Lc = lerp(rTint[layer].a, L, 0.8);
    const float3 albedo = rTint[layer].rgb * Lc * lerp(float3(1.0, 1.0, 1.0), t / max(L, 0.02), 0.1) * i.bright;
    const float3 n = normalize(i.nrm);
    const float ndl = max(dot(n, rSunDir.xyz), 0.0);
    float sm = i.sun;
    if (rShadow.x > 0.5) SHADOW_PCF(RockShadowMap, RockShadowSamp, mul(rLightVP, float4(i.wpos, 1.0)).xyz, rShadow, sm);
    const float vis = lerp(rLight.w, 1.0, sm);
    float sao;  // (ambient occlusion: the darker of the rock's own and the screen-space term)
    SSAO_AT(RockSsao, RockSsaoSamp, i.pos.xy, sao);
    const float amb = rLight.x * (0.78 + 0.22 * n.y) * min(lerp(0.62, 1.0, smoothstep(0.0, 0.55, i.ao)), sao);
    float3 rgb = satur(albedo) * sunAmb(amb, rLight.y * ndl * vis) * rLight.z + albedo * pointLights4(i.wpos, n, 0.25);
    rgb = moonSilver(rgb);  // night: pale ground moonlit silver, not lilac (MSL twin)
    const float2 p = i.wpos.xz, mapSize = rFog2.yz;
    float s = 0.0;
    if (rFog2.w > 0.5 && rFog2.w < 1.5) s = shroudLit(RockShroud.Sample(RockShroudSamp, p / mapSize).a);
    if (rFog2.w > 2.5) SHROUD_AT(RockShroud, RockShroudSamp, p, mapSize, s);  // (3: no edge fade; beyond the map the fixed fog)
    const float2 e = min(p, mapSize - p);
    if (rFog2.w < 1.5) s = max(s, 1.0 - smoothstep(0.0, 8.0, min(e.x, e.y)));
    if (s > 0.996) discard;
    rgb *= dustHaze(i.wpos);  // Reimagined: drifting dust veils
    const float f = smoothstep(rFog.w, rFog2.x, distance(i.wpos, rFog.xyz)) * aerialK();
    rgb = lerp(rgb, rFogColor.rgb, f) * (1.0 - s);
    return float4(rgb, 1.0);
}

// ================================================================================== ground clutter
// Reimagined ground clutter (render3d/ground_clutter.*; MSL twin render3d/clutter_msl.hpp): instanced pieces
// sheared onto the ground's slope; clutter_vs is also the vertex shader of their shadow map pass.
struct CVIn {
    float3 pos : TEXCOORD0;
    float3 nrm : TEXCOORD1;
    float2 uv : TEXCOORD2;
    float4 i0 : TEXCOORD3;  // instance: position xyz (ground under the centre), yaw (radians)
    float4 i1 : TEXCOORD4;  // scale xyz (world px), texture layer
    float4 i2 : TEXCOORD5;  // sun visibility (baked), height above the ground (px), dust, brightness
    float4 i3 : TEXCOORD6;  // ground slope dh/dx, dh/dz (times the class's conform share), hue shift, -
};
struct CVOut {
    float4 pos : SV_Position;
    float3 wpos : TEXCOORD0;
    float3 nrm : TEXCOORD1;
    float2 uv : TEXCOORD2;
    float layer : TEXCOORD3;
    float sun : TEXCOORD4;
    float ao : TEXCOORD5;
    float bright : TEXCOORD6;
    float dust : TEXCOORD7;
    float hue : TEXCOORD8;
};
cbuffer ClutterVU : register(b0, space1) {
    float4x4 cViewProj;
};
CVOut clutter_vs(CVIn i) {
    const float c = cos(i.i0.w), s = sin(i.i0.w);
    const float3 q = i.pos * i.i1.xyz;
    const float2 r = float2(c * q.x - s * q.z, s * q.x + c * q.z);
    const float3 w = float3(r.x, q.y + i.i3.x * r.x + i.i3.y * r.y, r.y) + i.i0.xyz;
    const float3 m = i.nrm / i.i1.xyz;
    const float3 nr = float3(c * m.x - s * m.z, m.y, s * m.x + c * m.z);
    CVOut o;
    o.pos = mul(cViewProj, float4(w, 1.0));
    o.wpos = w;
    o.nrm = float3(nr.x - i.i3.x * nr.y, nr.y, nr.z - i.i3.y * nr.y);
    o.uv = i.uv;
    o.layer = i.i1.w;
    o.sun = i.i2.x;
    o.ao = saturate(q.y / max(i.i2.y, 0.5));
    o.bright = i.i2.w;
    o.dust = i.i2.z;
    o.hue = i.i3.z;
    return o;
}

Texture2DArray<float4> ClutterTex : register(t0, space2);
Texture2D<float4> ClutterShroud : register(t1, space2);
SamplerState ClutterSamp : register(s0, space2);
SamplerState ClutterShroudSamp : register(s1, space2);
Texture2D<float> ClutterShadowMap : register(t2, space2);
SamplerComparisonState ClutterShadowSamp : register(s2, space2);
cbuffer ClutterFU : register(b0, space3) {
    float4 cSunDir;
    float4 cLight;      // ambient, diffuse, 1 / flat-ground light, darkest shadow factor
    float4 cFogColor;
    float4 cFog;        // eye xyz, fog start
    float4 cFog2;       // fog end, map width px, map height px, shroud on
    float4 cTint[12];   // per layer: rgb = colour lock, a = mean luminance; a < 0: as authored x rgb
    float4 cLook[12];   // per layer: hue kept, contrast kept, dust share, -
    float4 cDust;       // rgb = sand colour, a = the sky's blue in the shadows
    float4x4 cLightVP;  // sun shadow map
    float4 cShadow;     // on, texel (uv), -, depth bias
};
float4 clutter_fs(CVOut i, bool front : SV_IsFrontFace) : SV_Target0 {
    const uint layer = min(uint(i.layer + 0.5), 11u);
    const float3 t = ClutterTex.Sample(ClutterSamp, float3(i.uv, float(layer))).rgb;
    const float L = dot(t, float3(0.299, 0.587, 0.114));
    const float4 ti = cTint[layer];
    const float4 lk = cLook[layer];
    float3 albedo;
    if (ti.a > 0.0) albedo = ti.rgb * lerp(ti.a, L, lk.y) * lerp(float3(1.0, 1.0, 1.0), t / max(L, 0.02), lk.x);
    else albedo = t * ti.rgb;
    albedo *= i.bright * float3(1.0 + 0.07 * i.hue, 1.0, 1.0 - 0.07 * i.hue);
    float3 n = normalize(i.nrm);
    if (!front) n = -n;
    albedo = lerp(albedo, cDust.rgb, i.dust * lk.z * smoothstep(0.35, 0.9, n.y));
    const float ndl = max(dot(n, cSunDir.xyz), 0.0);
    float sm = i.sun;
    if (cShadow.x > 0.5) SHADOW_PCF(ClutterShadowMap, ClutterShadowSamp, mul(cLightVP, float4(i.wpos, 1.0)).xyz, cShadow, sm);
    const float vis = lerp(cLight.w, 1.0, sm);
    const float amb = cLight.x * (0.74 + 0.26 * max(n.y, 0.0)) * lerp(0.55, 1.0, smoothstep(0.0, 0.6, i.ao));
    float3 rgb = satur(albedo) * sunAmb(amb, cLight.y * ndl * vis) * cLight.z + albedo * pointLights3(i.wpos, n, 0.25);
    const float k = cDust.a;
    rgb *= lerp(float3(1.0 - 0.13 * k, 1.0 - 0.07 * k, 1.0 + 0.06 * k), float3(1.0, 1.0, 1.0), sm * saturate(ndl * 4.0 + 0.15));
    rgb = moonSilver(rgb);  // night: pale ground moonlit silver, not lilac (MSL twin)
    const float2 p = i.wpos.xz, mapSize = cFog2.yz;
    float s = 0.0;
    if (cFog2.w > 0.5 && cFog2.w < 1.5) s = shroudLit(ClutterShroud.Sample(ClutterShroudSamp, p / mapSize).a);
    if (cFog2.w > 2.5) SHROUD_AT(ClutterShroud, ClutterShroudSamp, p, mapSize, s);  // (3: no edge fade; beyond the map the fixed fog)
    const float2 e = min(p, mapSize - p);
    if (cFog2.w < 1.5) s = max(s, 1.0 - smoothstep(0.0, 8.0, min(e.x, e.y)));
    if (s > 0.996) discard;
    rgb *= dustHaze(i.wpos);  // Reimagined: drifting dust veils
    // (The world beyond the map: its pieces darker and greyer, as its ground - terrain3_fs.)
    const float outW = smoothstep(0.0, 20.0, length(max(max(-p, p - mapSize), float2(0.0, 0.0))));
    if (outW > 0.0) {
        const float grey = dot(rgb, float3(0.299, 0.587, 0.114));
        const float2 bt = plEdge.x > 0.5 ? float2(0.3, 0.12) : float2(0.22, 0.15);
        rgb = lerp(rgb, float3(grey, grey, grey), bt.x * outW) * (1.0 - bt.y * outW);
    }
    float f = smoothstep(cFog.w, cFog2.x, distance(i.wpos, cFog.xyz)) * aerialK();
    if (outW > 0.0) f = max(f, edgeHazeK(p, mapSize));
    rgb = lerp(rgb, cFogColor.rgb, f) * (1.0 - s);
    return float4(rgb, 1.0);
}

// ================================================================================== shadow map
// Depth-only pass of the sun shadow map (terrain, rocks, models): no colour output.
void depth_fs() {}

// ================================================================================== HDR tone map
// render/hdr.*: a custom fragment shader of SDL's GPU renderer (SDL_GPURenderState). The vertex
// stage is SDL's own: colour at location 0, uv at location 1. Slot 0 = the drawn texture (the HDR
// scene), slot 1 = the bloom; uniforms b0. Twin of kTonemap in shaders_msl.hpp.
Texture2D tmScene : register(t0, space2);
SamplerState tmSceneSamp : register(s0, space2);
Texture2D tmBloom : register(t1, space2);
SamplerState tmBloomSamp : register(s1, space2);
cbuffer TmU : register(b0, space3) {
    float4 tmA;  // exposure, peak, knee, bloom strength
    float4 tmB;  // bloom uv scale x, y, input linear, output linear
    float4 tmC;  // highlight desaturation, display adjustments on
    float4 tmD;  // display adjustments: brightness, contrast, gamma, saturation (render/hdr.hpp DisplayAdjust)
    float4 tmE;  // the Reimagined "Realistic grade" (render/hdr.hpp Grade): desaturation (0 = off), toe, cooler shadows, highlight lift
};
struct TmIn {  // the semantics of SDL's own GPU-renderer shaders (D3D12 matches by name)
    float4 color : COLOR0;
    float2 uv : TEXCOORD0;
};
float3 tmToLin(float3 c) {
    c = max(c, 0.0);
    return lerp(pow((c + 0.055) / 1.055, 2.4), c / 12.92, step(c, 0.04045));
}
float3 tmToSrgb(float3 c) {
    c = max(c, 0.0);
    return lerp(1.055 * pow(c, 1.0 / 2.4) - 0.055, c * 12.92, step(c, 0.0031308));
}
// Display adjustments (twin of displayAdjust in shaders_msl.hpp): saturation on linear light, then
// gamma / contrast / brightness on the sRGB-coded value; 0 and 1 stay fixed, EDR values above 1 kept.
float3 tmDisplayAdjust(float3 c, float4 d) {
    const float y = dot(c, float3(0.2126, 0.7152, 0.0722));
    c = max(y + (c - y) * (1.0 + d.w), 0.0);
    const float3 over = max(c - 1.0, 0.0);
    float3 e = tmToSrgb(min(c, 1.0));
    e = pow(e, 1.0 / d.z);
    const float p = d.y >= 0.0 ? 1.0 + 2.0 * d.y : 1.0 / (1.0 - 2.0 * d.y);
    const float3 lo = 0.5 * pow(2.0 * e, p), hi = 1.0 - 0.5 * pow(max(2.0 * (1.0 - e), 0.0), p);
    e = lerp(hi, lo, step(e, 0.4999999));
    e = d.x >= 0.0 ? e + d.x * (1.0 - e) : e * (1.0 + d.x);
    return tmToLin(e) + over;
}
// The Reimagined "Realistic grade" (twin of naturalGrade in shaders_msl.hpp): less saturation, a filmic toe,
// cooler shadows, lifted highlights - on the tone-mapped linear light.
float3 tmNaturalGrade(float3 c, float4 g) {
    const float y = dot(c, float3(0.2126, 0.7152, 0.0722));
    c = max(y + (c - y) * (1.0 - g.x), 0.0);
    const float yt = y * (y + 0.35 * g.y) / (y + g.y) * (1.0 + g.w * smoothstep(0.2, 0.85, y));
    c *= yt / max(y, 1e-5);
    const float sh = (1.0 - smoothstep(0.0, 0.2, y)) * g.z;
    return c * float3(1.0 - 0.07 * sh, 1.0 - 0.015 * sh, 1.0 + 0.07 * sh);
}
#define A_GPU 1
#define A_HLSL 1
#define FSR_EASU_F 1
//==============================================================================================================================
//
//                                               [A] SHADER PORTABILITY 1.20210629
//
//==============================================================================================================================
// FidelityFX Super Resolution Sample
//
// Copyright (c) 2021 Advanced Micro Devices, Inc. All rights reserved.
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files(the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and / or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions :
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.
//------------------------------------------------------------------------------------------------------------------------------
// MIT LICENSE
// ===========
// Copyright (c) 2014 Michal Drobot (for concepts used in "FLOAT APPROXIMATIONS").
// -----------
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation
// files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy,
// modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions:
// -----------
// The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
// Software.
// -----------
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
// WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE AUTHORS OR
// COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
// ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
//------------------------------------------------------------------------------------------------------------------------------
// ABOUT
// =====
// Common central point for high-level shading language and C portability for various shader headers.
//------------------------------------------------------------------------------------------------------------------------------
// DEFINES
// =======
// A_CPU ..... Include the CPU related code.
// A_GPU ..... Include the GPU related code.
// A_GLSL .... Using GLSL.
// A_HLSL .... Using HLSL.
// A_HLSL_6_2  Using HLSL 6.2 with new 'uint16_t' and related types (requires '-enable-16bit-types').
// A_NO_16_BIT_CAST Don't use instructions that are not availabe in SPIR-V (needed for running A_HLSL_6_2 on Vulkan)
// A_GCC ..... Using a GCC compatible compiler (else assume MSVC compatible compiler by default).
// =======
// A_BYTE .... Support 8-bit integer.
// A_HALF .... Support 16-bit integer and floating point.
// A_LONG .... Support 64-bit integer.
// A_DUBL .... Support 64-bit floating point.
// =======
// A_WAVE .... Support wave-wide operations.
//------------------------------------------------------------------------------------------------------------------------------
// To get #include "ffx_a.h" working in GLSL use '#extension GL_GOOGLE_include_directive:require'.
//------------------------------------------------------------------------------------------------------------------------------
// SIMPLIFIED TYPE SYSTEM
// ======================
//  - All ints will be unsigned with exception of when signed is required.
//  - Type naming simplified and shortened "A<type><#components>",
//     - H = 16-bit float (half)
//     - F = 32-bit float (float)
//     - D = 64-bit float (double)
//     - P = 1-bit integer (predicate, not using bool because 'B' is used for byte)
//     - B = 8-bit integer (byte)
//     - W = 16-bit integer (word)
//     - U = 32-bit integer (unsigned)
//     - L = 64-bit integer (long)
//  - Using "AS<type><#components>" for signed when required.
//------------------------------------------------------------------------------------------------------------------------------
// TODO
// ====
//  - Make sure 'ALerp*(a,b,m)' does 'b*m+(-a*m+a)' (2 ops).
//------------------------------------------------------------------------------------------------------------------------------
// CHANGE LOG
// ==========
// 20200914 - Expanded wave ops and prx code.
// 20200713 - Added [ZOL] section, fixed serious bugs in sRGB and Rec.709 color conversion code, etc.
//==============================================================================================================================
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//                                                           COMMON
//==============================================================================================================================
#define A_2PI 6.28318530718
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//
//
//                                                             CPU
//
//
//==============================================================================================================================
#ifdef A_CPU
 // Supporting user defined overrides.
 #ifndef A_RESTRICT
  #define A_RESTRICT __restrict
 #endif
//------------------------------------------------------------------------------------------------------------------------------
 #ifndef A_STATIC
  #define A_STATIC static
 #endif
//------------------------------------------------------------------------------------------------------------------------------
 // Same types across CPU and GPU.
 // Predicate uses 32-bit integer (C friendly bool).
 typedef uint32_t AP1;
 typedef float AF1;
 typedef double AD1;
 typedef uint8_t AB1;
 typedef uint16_t AW1;
 typedef uint32_t AU1;
 typedef uint64_t AL1;
 typedef int8_t ASB1;
 typedef int16_t ASW1;
 typedef int32_t ASU1;
 typedef int64_t ASL1;
//------------------------------------------------------------------------------------------------------------------------------
 #define AD1_(a) ((AD1)(a))
 #define AF1_(a) ((AF1)(a))
 #define AL1_(a) ((AL1)(a))
 #define AU1_(a) ((AU1)(a))
//------------------------------------------------------------------------------------------------------------------------------
 #define ASL1_(a) ((ASL1)(a))
 #define ASU1_(a) ((ASU1)(a))
//------------------------------------------------------------------------------------------------------------------------------
 A_STATIC AU1 AU1_AF1(AF1 a){union{AF1 f;AU1 u;}bits;bits.f=a;return bits.u;}
//------------------------------------------------------------------------------------------------------------------------------
 #define A_TRUE 1
 #define A_FALSE 0
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//
//                                                       CPU/GPU PORTING
//
//------------------------------------------------------------------------------------------------------------------------------
// Get CPU and GPU to share all setup code, without duplicate code paths.
// This uses a lower-case prefix for special vector constructs.
//  - In C restrict pointers are used.
//  - In the shading language, in/inout/out arguments are used.
// This depends on the ability to access a vector value in both languages via array syntax (aka color[2]).
//==============================================================================================================================
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//                                     VECTOR ARGUMENT/RETURN/INITIALIZATION PORTABILITY
//==============================================================================================================================
 #define retAD2 AD1 *A_RESTRICT
 #define retAD3 AD1 *A_RESTRICT
 #define retAD4 AD1 *A_RESTRICT
 #define retAF2 AF1 *A_RESTRICT
 #define retAF3 AF1 *A_RESTRICT
 #define retAF4 AF1 *A_RESTRICT
 #define retAL2 AL1 *A_RESTRICT
 #define retAL3 AL1 *A_RESTRICT
 #define retAL4 AL1 *A_RESTRICT
 #define retAU2 AU1 *A_RESTRICT
 #define retAU3 AU1 *A_RESTRICT
 #define retAU4 AU1 *A_RESTRICT
//------------------------------------------------------------------------------------------------------------------------------
 #define inAD2 AD1 *A_RESTRICT
 #define inAD3 AD1 *A_RESTRICT
 #define inAD4 AD1 *A_RESTRICT
 #define inAF2 AF1 *A_RESTRICT
 #define inAF3 AF1 *A_RESTRICT
 #define inAF4 AF1 *A_RESTRICT
 #define inAL2 AL1 *A_RESTRICT
 #define inAL3 AL1 *A_RESTRICT
 #define inAL4 AL1 *A_RESTRICT
 #define inAU2 AU1 *A_RESTRICT
 #define inAU3 AU1 *A_RESTRICT
 #define inAU4 AU1 *A_RESTRICT
//------------------------------------------------------------------------------------------------------------------------------
 #define inoutAD2 AD1 *A_RESTRICT
 #define inoutAD3 AD1 *A_RESTRICT
 #define inoutAD4 AD1 *A_RESTRICT
 #define inoutAF2 AF1 *A_RESTRICT
 #define inoutAF3 AF1 *A_RESTRICT
 #define inoutAF4 AF1 *A_RESTRICT
 #define inoutAL2 AL1 *A_RESTRICT
 #define inoutAL3 AL1 *A_RESTRICT
 #define inoutAL4 AL1 *A_RESTRICT
 #define inoutAU2 AU1 *A_RESTRICT
 #define inoutAU3 AU1 *A_RESTRICT
 #define inoutAU4 AU1 *A_RESTRICT
//------------------------------------------------------------------------------------------------------------------------------
 #define outAD2 AD1 *A_RESTRICT
 #define outAD3 AD1 *A_RESTRICT
 #define outAD4 AD1 *A_RESTRICT
 #define outAF2 AF1 *A_RESTRICT
 #define outAF3 AF1 *A_RESTRICT
 #define outAF4 AF1 *A_RESTRICT
 #define outAL2 AL1 *A_RESTRICT
 #define outAL3 AL1 *A_RESTRICT
 #define outAL4 AL1 *A_RESTRICT
 #define outAU2 AU1 *A_RESTRICT
 #define outAU3 AU1 *A_RESTRICT
 #define outAU4 AU1 *A_RESTRICT
//------------------------------------------------------------------------------------------------------------------------------
 #define varAD2(x) AD1 x[2]
 #define varAD3(x) AD1 x[3]
 #define varAD4(x) AD1 x[4]
 #define varAF2(x) AF1 x[2]
 #define varAF3(x) AF1 x[3]
 #define varAF4(x) AF1 x[4]
 #define varAL2(x) AL1 x[2]
 #define varAL3(x) AL1 x[3]
 #define varAL4(x) AL1 x[4]
 #define varAU2(x) AU1 x[2]
 #define varAU3(x) AU1 x[3]
 #define varAU4(x) AU1 x[4]
//------------------------------------------------------------------------------------------------------------------------------
 #define initAD2(x,y) {x,y}
 #define initAD3(x,y,z) {x,y,z}
 #define initAD4(x,y,z,w) {x,y,z,w}
 #define initAF2(x,y) {x,y}
 #define initAF3(x,y,z) {x,y,z}
 #define initAF4(x,y,z,w) {x,y,z,w}
 #define initAL2(x,y) {x,y}
 #define initAL3(x,y,z) {x,y,z}
 #define initAL4(x,y,z,w) {x,y,z,w}
 #define initAU2(x,y) {x,y}
 #define initAU3(x,y,z) {x,y,z}
 #define initAU4(x,y,z,w) {x,y,z,w}
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//                                                     SCALAR RETURN OPS
//------------------------------------------------------------------------------------------------------------------------------
// TODO
// ====
//  - Replace transcendentals with manual versions.
//==============================================================================================================================
 #ifdef A_GCC
  A_STATIC AD1 AAbsD1(AD1 a){return __builtin_fabs(a);}
  A_STATIC AF1 AAbsF1(AF1 a){return __builtin_fabsf(a);}
  A_STATIC AU1 AAbsSU1(AU1 a){return AU1_(__builtin_abs(ASU1_(a)));}
  A_STATIC AL1 AAbsSL1(AL1 a){return AL1_(__builtin_llabs(ASL1_(a)));}
 #else
  A_STATIC AD1 AAbsD1(AD1 a){return fabs(a);}
  A_STATIC AF1 AAbsF1(AF1 a){return fabsf(a);}
  A_STATIC AU1 AAbsSU1(AU1 a){return AU1_(abs(ASU1_(a)));}
  A_STATIC AL1 AAbsSL1(AL1 a){return AL1_(labs((long)ASL1_(a)));}
 #endif
//------------------------------------------------------------------------------------------------------------------------------
 #ifdef A_GCC
  A_STATIC AD1 ACosD1(AD1 a){return __builtin_cos(a);}
  A_STATIC AF1 ACosF1(AF1 a){return __builtin_cosf(a);}
 #else
  A_STATIC AD1 ACosD1(AD1 a){return cos(a);}
  A_STATIC AF1 ACosF1(AF1 a){return cosf(a);}
 #endif
//------------------------------------------------------------------------------------------------------------------------------
 A_STATIC AD1 ADotD2(inAD2 a,inAD2 b){return a[0]*b[0]+a[1]*b[1];}
 A_STATIC AD1 ADotD3(inAD3 a,inAD3 b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
 A_STATIC AD1 ADotD4(inAD4 a,inAD4 b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]+a[3]*b[3];}
 A_STATIC AF1 ADotF2(inAF2 a,inAF2 b){return a[0]*b[0]+a[1]*b[1];}
 A_STATIC AF1 ADotF3(inAF3 a,inAF3 b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
 A_STATIC AF1 ADotF4(inAF4 a,inAF4 b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]+a[3]*b[3];}
//------------------------------------------------------------------------------------------------------------------------------
 #ifdef A_GCC
  A_STATIC AD1 AExp2D1(AD1 a){return __builtin_exp2(a);}
  A_STATIC AF1 AExp2F1(AF1 a){return __builtin_exp2f(a);}
 #else
  A_STATIC AD1 AExp2D1(AD1 a){return exp2(a);}
  A_STATIC AF1 AExp2F1(AF1 a){return exp2f(a);}
 #endif
//------------------------------------------------------------------------------------------------------------------------------
 #ifdef A_GCC
  A_STATIC AD1 AFloorD1(AD1 a){return __builtin_floor(a);}
  A_STATIC AF1 AFloorF1(AF1 a){return __builtin_floorf(a);}
 #else
  A_STATIC AD1 AFloorD1(AD1 a){return floor(a);}
  A_STATIC AF1 AFloorF1(AF1 a){return floorf(a);}
 #endif
//------------------------------------------------------------------------------------------------------------------------------
 A_STATIC AD1 ALerpD1(AD1 a,AD1 b,AD1 c){return b*c+(-a*c+a);}
 A_STATIC AF1 ALerpF1(AF1 a,AF1 b,AF1 c){return b*c+(-a*c+a);}
//------------------------------------------------------------------------------------------------------------------------------
 #ifdef A_GCC
  A_STATIC AD1 ALog2D1(AD1 a){return __builtin_log2(a);}
  A_STATIC AF1 ALog2F1(AF1 a){return __builtin_log2f(a);}
 #else
  A_STATIC AD1 ALog2D1(AD1 a){return log2(a);}
  A_STATIC AF1 ALog2F1(AF1 a){return log2f(a);}
 #endif
//------------------------------------------------------------------------------------------------------------------------------
 A_STATIC AD1 AMaxD1(AD1 a,AD1 b){return a>b?a:b;}
 A_STATIC AF1 AMaxF1(AF1 a,AF1 b){return a>b?a:b;}
 A_STATIC AL1 AMaxL1(AL1 a,AL1 b){return a>b?a:b;}
 A_STATIC AU1 AMaxU1(AU1 a,AU1 b){return a>b?a:b;}
//------------------------------------------------------------------------------------------------------------------------------
 // These follow the convention that A integer types don't have signage, until they are operated on.
 A_STATIC AL1 AMaxSL1(AL1 a,AL1 b){return (ASL1_(a)>ASL1_(b))?a:b;}
 A_STATIC AU1 AMaxSU1(AU1 a,AU1 b){return (ASU1_(a)>ASU1_(b))?a:b;}
//------------------------------------------------------------------------------------------------------------------------------
 A_STATIC AD1 AMinD1(AD1 a,AD1 b){return a<b?a:b;}
 A_STATIC AF1 AMinF1(AF1 a,AF1 b){return a<b?a:b;}
 A_STATIC AL1 AMinL1(AL1 a,AL1 b){return a<b?a:b;}
 A_STATIC AU1 AMinU1(AU1 a,AU1 b){return a<b?a:b;}
//------------------------------------------------------------------------------------------------------------------------------
 A_STATIC AL1 AMinSL1(AL1 a,AL1 b){return (ASL1_(a)<ASL1_(b))?a:b;}
 A_STATIC AU1 AMinSU1(AU1 a,AU1 b){return (ASU1_(a)<ASU1_(b))?a:b;}
//------------------------------------------------------------------------------------------------------------------------------
 A_STATIC AD1 ARcpD1(AD1 a){return 1.0/a;}
 A_STATIC AF1 ARcpF1(AF1 a){return 1.0f/a;}
//------------------------------------------------------------------------------------------------------------------------------
 A_STATIC AL1 AShrSL1(AL1 a,AL1 b){return AL1_(ASL1_(a)>>ASL1_(b));}
 A_STATIC AU1 AShrSU1(AU1 a,AU1 b){return AU1_(ASU1_(a)>>ASU1_(b));}
//------------------------------------------------------------------------------------------------------------------------------
 #ifdef A_GCC
  A_STATIC AD1 ASinD1(AD1 a){return __builtin_sin(a);}
  A_STATIC AF1 ASinF1(AF1 a){return __builtin_sinf(a);}
 #else
  A_STATIC AD1 ASinD1(AD1 a){return sin(a);}
  A_STATIC AF1 ASinF1(AF1 a){return sinf(a);}
 #endif
//------------------------------------------------------------------------------------------------------------------------------
 #ifdef A_GCC
  A_STATIC AD1 ASqrtD1(AD1 a){return __builtin_sqrt(a);}
  A_STATIC AF1 ASqrtF1(AF1 a){return __builtin_sqrtf(a);}
 #else
  A_STATIC AD1 ASqrtD1(AD1 a){return sqrt(a);}
  A_STATIC AF1 ASqrtF1(AF1 a){return sqrtf(a);}
 #endif
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//                                               SCALAR RETURN OPS - DEPENDENT
//==============================================================================================================================
 A_STATIC AD1 AClampD1(AD1 x,AD1 n,AD1 m){return AMaxD1(n,AMinD1(x,m));}
 A_STATIC AF1 AClampF1(AF1 x,AF1 n,AF1 m){return AMaxF1(n,AMinF1(x,m));}
//------------------------------------------------------------------------------------------------------------------------------
 A_STATIC AD1 AFractD1(AD1 a){return a-AFloorD1(a);}
 A_STATIC AF1 AFractF1(AF1 a){return a-AFloorF1(a);}
//------------------------------------------------------------------------------------------------------------------------------
 A_STATIC AD1 APowD1(AD1 a,AD1 b){return AExp2D1(b*ALog2D1(a));}
 A_STATIC AF1 APowF1(AF1 a,AF1 b){return AExp2F1(b*ALog2F1(a));}
//------------------------------------------------------------------------------------------------------------------------------
 A_STATIC AD1 ARsqD1(AD1 a){return ARcpD1(ASqrtD1(a));}
 A_STATIC AF1 ARsqF1(AF1 a){return ARcpF1(ASqrtF1(a));}
//------------------------------------------------------------------------------------------------------------------------------
 A_STATIC AD1 ASatD1(AD1 a){return AMinD1(1.0,AMaxD1(0.0,a));}
 A_STATIC AF1 ASatF1(AF1 a){return AMinF1(1.0f,AMaxF1(0.0f,a));}
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//                                                         VECTOR OPS
//------------------------------------------------------------------------------------------------------------------------------
// These are added as needed for production or prototyping, so not necessarily a complete set.
// They follow a convention of taking in a destination and also returning the destination value to increase utility.
//==============================================================================================================================
 A_STATIC retAD2 opAAbsD2(outAD2 d,inAD2 a){d[0]=AAbsD1(a[0]);d[1]=AAbsD1(a[1]);return d;}
 A_STATIC retAD3 opAAbsD3(outAD3 d,inAD3 a){d[0]=AAbsD1(a[0]);d[1]=AAbsD1(a[1]);d[2]=AAbsD1(a[2]);return d;}
 A_STATIC retAD4 opAAbsD4(outAD4 d,inAD4 a){d[0]=AAbsD1(a[0]);d[1]=AAbsD1(a[1]);d[2]=AAbsD1(a[2]);d[3]=AAbsD1(a[3]);return d;}
//------------------------------------------------------------------------------------------------------------------------------
 A_STATIC retAF2 opAAbsF2(outAF2 d,inAF2 a){d[0]=AAbsF1(a[0]);d[1]=AAbsF1(a[1]);return d;}
 A_STATIC retAF3 opAAbsF3(outAF3 d,inAF3 a){d[0]=AAbsF1(a[0]);d[1]=AAbsF1(a[1]);d[2]=AAbsF1(a[2]);return d;}
 A_STATIC retAF4 opAAbsF4(outAF4 d,inAF4 a){d[0]=AAbsF1(a[0]);d[1]=AAbsF1(a[1]);d[2]=AAbsF1(a[2]);d[3]=AAbsF1(a[3]);return d;}
//==============================================================================================================================
 A_STATIC retAD2 opAAddD2(outAD2 d,inAD2 a,inAD2 b){d[0]=a[0]+b[0];d[1]=a[1]+b[1];return d;}
 A_STATIC retAD3 opAAddD3(outAD3 d,inAD3 a,inAD3 b){d[0]=a[0]+b[0];d[1]=a[1]+b[1];d[2]=a[2]+b[2];return d;}
 A_STATIC retAD4 opAAddD4(outAD4 d,inAD4 a,inAD4 b){d[0]=a[0]+b[0];d[1]=a[1]+b[1];d[2]=a[2]+b[2];d[3]=a[3]+b[3];return d;}
//------------------------------------------------------------------------------------------------------------------------------
 A_STATIC retAF2 opAAddF2(outAF2 d,inAF2 a,inAF2 b){d[0]=a[0]+b[0];d[1]=a[1]+b[1];return d;}
 A_STATIC retAF3 opAAddF3(outAF3 d,inAF3 a,inAF3 b){d[0]=a[0]+b[0];d[1]=a[1]+b[1];d[2]=a[2]+b[2];return d;}
 A_STATIC retAF4 opAAddF4(outAF4 d,inAF4 a,inAF4 b){d[0]=a[0]+b[0];d[1]=a[1]+b[1];d[2]=a[2]+b[2];d[3]=a[3]+b[3];return d;}
//==============================================================================================================================
 A_STATIC retAD2 opAAddOneD2(outAD2 d,inAD2 a,AD1 b){d[0]=a[0]+b;d[1]=a[1]+b;return d;}
 A_STATIC retAD3 opAAddOneD3(outAD3 d,inAD3 a,AD1 b){d[0]=a[0]+b;d[1]=a[1]+b;d[2]=a[2]+b;return d;}
 A_STATIC retAD4 opAAddOneD4(outAD4 d,inAD4 a,AD1 b){d[0]=a[0]+b;d[1]=a[1]+b;d[2]=a[2]+b;d[3]=a[3]+b;return d;}
//------------------------------------------------------------------------------------------------------------------------------
 A_STATIC retAF2 opAAddOneF2(outAF2 d,inAF2 a,AF1 b){d[0]=a[0]+b;d[1]=a[1]+b;return d;}
 A_STATIC retAF3 opAAddOneF3(outAF3 d,inAF3 a,AF1 b){d[0]=a[0]+b;d[1]=a[1]+b;d[2]=a[2]+b;return d;}
 A_STATIC retAF4 opAAddOneF4(outAF4 d,inAF4 a,AF1 b){d[0]=a[0]+b;d[1]=a[1]+b;d[2]=a[2]+b;d[3]=a[3]+b;return d;}
//==============================================================================================================================
 A_STATIC retAD2 opACpyD2(outAD2 d,inAD2 a){d[0]=a[0];d[1]=a[1];return d;}
 A_STATIC retAD3 opACpyD3(outAD3 d,inAD3 a){d[0]=a[0];d[1]=a[1];d[2]=a[2];return d;}
 A_STATIC retAD4 opACpyD4(outAD4 d,inAD4 a){d[0]=a[0];d[1]=a[1];d[2]=a[2];d[3]=a[3];return d;}
//------------------------------------------------------------------------------------------------------------------------------
 A_STATIC retAF2 opACpyF2(outAF2 d,inAF2 a){d[0]=a[0];d[1]=a[1];return d;}
 A_STATIC retAF3 opACpyF3(outAF3 d,inAF3 a){d[0]=a[0];d[1]=a[1];d[2]=a[2];return d;}
 A_STATIC retAF4 opACpyF4(outAF4 d,inAF4 a){d[0]=a[0];d[1]=a[1];d[2]=a[2];d[3]=a[3];return d;}
//==============================================================================================================================
 A_STATIC retAD2 opALerpD2(outAD2 d,inAD2 a,inAD2 b,inAD2 c){d[0]=ALerpD1(a[0],b[0],c[0]);d[1]=ALerpD1(a[1],b[1],c[1]);return d;}
 A_STATIC retAD3 opALerpD3(outAD3 d,inAD3 a,inAD3 b,inAD3 c){d[0]=ALerpD1(a[0],b[0],c[0]);d[1]=ALerpD1(a[1],b[1],c[1]);d[2]=ALerpD1(a[2],b[2],c[2]);return d;}
 A_STATIC retAD4 opALerpD4(outAD4 d,inAD4 a,inAD4 b,inAD4 c){d[0]=ALerpD1(a[0],b[0],c[0]);d[1]=ALerpD1(a[1],b[1],c[1]);d[2]=ALerpD1(a[2],b[2],c[2]);d[3]=ALerpD1(a[3],b[3],c[3]);return d;}
//------------------------------------------------------------------------------------------------------------------------------
 A_STATIC retAF2 opALerpF2(outAF2 d,inAF2 a,inAF2 b,inAF2 c){d[0]=ALerpF1(a[0],b[0],c[0]);d[1]=ALerpF1(a[1],b[1],c[1]);return d;}
 A_STATIC retAF3 opALerpF3(outAF3 d,inAF3 a,inAF3 b,inAF3 c){d[0]=ALerpF1(a[0],b[0],c[0]);d[1]=ALerpF1(a[1],b[1],c[1]);d[2]=ALerpF1(a[2],b[2],c[2]);return d;}
 A_STATIC retAF4 opALerpF4(outAF4 d,inAF4 a,inAF4 b,inAF4 c){d[0]=ALerpF1(a[0],b[0],c[0]);d[1]=ALerpF1(a[1],b[1],c[1]);d[2]=ALerpF1(a[2],b[2],c[2]);d[3]=ALerpF1(a[3],b[3],c[3]);return d;}
//==============================================================================================================================
 A_STATIC retAD2 opALerpOneD2(outAD2 d,inAD2 a,inAD2 b,AD1 c){d[0]=ALerpD1(a[0],b[0],c);d[1]=ALerpD1(a[1],b[1],c);return d;}
 A_STATIC retAD3 opALerpOneD3(outAD3 d,inAD3 a,inAD3 b,AD1 c){d[0]=ALerpD1(a[0],b[0],c);d[1]=ALerpD1(a[1],b[1],c);d[2]=ALerpD1(a[2],b[2],c);return d;}
 A_STATIC retAD4 opALerpOneD4(outAD4 d,inAD4 a,inAD4 b,AD1 c){d[0]=ALerpD1(a[0],b[0],c);d[1]=ALerpD1(a[1],b[1],c);d[2]=ALerpD1(a[2],b[2],c);d[3]=ALerpD1(a[3],b[3],c);return d;}
//------------------------------------------------------------------------------------------------------------------------------
 A_STATIC retAF2 opALerpOneF2(outAF2 d,inAF2 a,inAF2 b,AF1 c){d[0]=ALerpF1(a[0],b[0],c);d[1]=ALerpF1(a[1],b[1],c);return d;}
 A_STATIC retAF3 opALerpOneF3(outAF3 d,inAF3 a,inAF3 b,AF1 c){d[0]=ALerpF1(a[0],b[0],c);d[1]=ALerpF1(a[1],b[1],c);d[2]=ALerpF1(a[2],b[2],c);return d;}
 A_STATIC retAF4 opALerpOneF4(outAF4 d,inAF4 a,inAF4 b,AF1 c){d[0]=ALerpF1(a[0],b[0],c);d[1]=ALerpF1(a[1],b[1],c);d[2]=ALerpF1(a[2],b[2],c);d[3]=ALerpF1(a[3],b[3],c);return d;}
//==============================================================================================================================
 A_STATIC retAD2 opAMaxD2(outAD2 d,inAD2 a,inAD2 b){d[0]=AMaxD1(a[0],b[0]);d[1]=AMaxD1(a[1],b[1]);return d;}
 A_STATIC retAD3 opAMaxD3(outAD3 d,inAD3 a,inAD3 b){d[0]=AMaxD1(a[0],b[0]);d[1]=AMaxD1(a[1],b[1]);d[2]=AMaxD1(a[2],b[2]);return d;}
 A_STATIC retAD4 opAMaxD4(outAD4 d,inAD4 a,inAD4 b){d[0]=AMaxD1(a[0],b[0]);d[1]=AMaxD1(a[1],b[1]);d[2]=AMaxD1(a[2],b[2]);d[3]=AMaxD1(a[3],b[3]);return d;}
//------------------------------------------------------------------------------------------------------------------------------
 A_STATIC retAF2 opAMaxF2(outAF2 d,inAF2 a,inAF2 b){d[0]=AMaxF1(a[0],b[0]);d[1]=AMaxF1(a[1],b[1]);return d;}
 A_STATIC retAF3 opAMaxF3(outAF3 d,inAF3 a,inAF3 b){d[0]=AMaxF1(a[0],b[0]);d[1]=AMaxF1(a[1],b[1]);d[2]=AMaxF1(a[2],b[2]);return d;}
 A_STATIC retAF4 opAMaxF4(outAF4 d,inAF4 a,inAF4 b){d[0]=AMaxF1(a[0],b[0]);d[1]=AMaxF1(a[1],b[1]);d[2]=AMaxF1(a[2],b[2]);d[3]=AMaxF1(a[3],b[3]);return d;}
//==============================================================================================================================
 A_STATIC retAD2 opAMinD2(outAD2 d,inAD2 a,inAD2 b){d[0]=AMinD1(a[0],b[0]);d[1]=AMinD1(a[1],b[1]);return d;}
 A_STATIC retAD3 opAMinD3(outAD3 d,inAD3 a,inAD3 b){d[0]=AMinD1(a[0],b[0]);d[1]=AMinD1(a[1],b[1]);d[2]=AMinD1(a[2],b[2]);return d;}
 A_STATIC retAD4 opAMinD4(outAD4 d,inAD4 a,inAD4 b){d[0]=AMinD1(a[0],b[0]);d[1]=AMinD1(a[1],b[1]);d[2]=AMinD1(a[2],b[2]);d[3]=AMinD1(a[3],b[3]);return d;}
//------------------------------------------------------------------------------------------------------------------------------
 A_STATIC retAF2 opAMinF2(outAF2 d,inAF2 a,inAF2 b){d[0]=AMinF1(a[0],b[0]);d[1]=AMinF1(a[1],b[1]);return d;}
 A_STATIC retAF3 opAMinF3(outAF3 d,inAF3 a,inAF3 b){d[0]=AMinF1(a[0],b[0]);d[1]=AMinF1(a[1],b[1]);d[2]=AMinF1(a[2],b[2]);return d;}
 A_STATIC retAF4 opAMinF4(outAF4 d,inAF4 a,inAF4 b){d[0]=AMinF1(a[0],b[0]);d[1]=AMinF1(a[1],b[1]);d[2]=AMinF1(a[2],b[2]);d[3]=AMinF1(a[3],b[3]);return d;}
//==============================================================================================================================
 A_STATIC retAD2 opAMulD2(outAD2 d,inAD2 a,inAD2 b){d[0]=a[0]*b[0];d[1]=a[1]*b[1];return d;}
 A_STATIC retAD3 opAMulD3(outAD3 d,inAD3 a,inAD3 b){d[0]=a[0]*b[0];d[1]=a[1]*b[1];d[2]=a[2]*b[2];return d;}
 A_STATIC retAD4 opAMulD4(outAD4 d,inAD4 a,inAD4 b){d[0]=a[0]*b[0];d[1]=a[1]*b[1];d[2]=a[2]*b[2];d[3]=a[3]*b[3];return d;}
//------------------------------------------------------------------------------------------------------------------------------
 A_STATIC retAF2 opAMulF2(outAF2 d,inAF2 a,inAF2 b){d[0]=a[0]*b[0];d[1]=a[1]*b[1];return d;}
 A_STATIC retAF3 opAMulF3(outAF3 d,inAF3 a,inAF3 b){d[0]=a[0]*b[0];d[1]=a[1]*b[1];d[2]=a[2]*b[2];return d;}
 A_STATIC retAF4 opAMulF4(outAF4 d,inAF4 a,inAF4 b){d[0]=a[0]*b[0];d[1]=a[1]*b[1];d[2]=a[2]*b[2];d[3]=a[3]*b[3];return d;}
//==============================================================================================================================
 A_STATIC retAD2 opAMulOneD2(outAD2 d,inAD2 a,AD1 b){d[0]=a[0]*b;d[1]=a[1]*b;return d;}
 A_STATIC retAD3 opAMulOneD3(outAD3 d,inAD3 a,AD1 b){d[0]=a[0]*b;d[1]=a[1]*b;d[2]=a[2]*b;return d;}
 A_STATIC retAD4 opAMulOneD4(outAD4 d,inAD4 a,AD1 b){d[0]=a[0]*b;d[1]=a[1]*b;d[2]=a[2]*b;d[3]=a[3]*b;return d;}
//------------------------------------------------------------------------------------------------------------------------------
 A_STATIC retAF2 opAMulOneF2(outAF2 d,inAF2 a,AF1 b){d[0]=a[0]*b;d[1]=a[1]*b;return d;}
 A_STATIC retAF3 opAMulOneF3(outAF3 d,inAF3 a,AF1 b){d[0]=a[0]*b;d[1]=a[1]*b;d[2]=a[2]*b;return d;}
 A_STATIC retAF4 opAMulOneF4(outAF4 d,inAF4 a,AF1 b){d[0]=a[0]*b;d[1]=a[1]*b;d[2]=a[2]*b;d[3]=a[3]*b;return d;}
//==============================================================================================================================
 A_STATIC retAD2 opANegD2(outAD2 d,inAD2 a){d[0]=-a[0];d[1]=-a[1];return d;}
 A_STATIC retAD3 opANegD3(outAD3 d,inAD3 a){d[0]=-a[0];d[1]=-a[1];d[2]=-a[2];return d;}
 A_STATIC retAD4 opANegD4(outAD4 d,inAD4 a){d[0]=-a[0];d[1]=-a[1];d[2]=-a[2];d[3]=-a[3];return d;}
//------------------------------------------------------------------------------------------------------------------------------
 A_STATIC retAF2 opANegF2(outAF2 d,inAF2 a){d[0]=-a[0];d[1]=-a[1];return d;}
 A_STATIC retAF3 opANegF3(outAF3 d,inAF3 a){d[0]=-a[0];d[1]=-a[1];d[2]=-a[2];return d;}
 A_STATIC retAF4 opANegF4(outAF4 d,inAF4 a){d[0]=-a[0];d[1]=-a[1];d[2]=-a[2];d[3]=-a[3];return d;}
//==============================================================================================================================
 A_STATIC retAD2 opARcpD2(outAD2 d,inAD2 a){d[0]=ARcpD1(a[0]);d[1]=ARcpD1(a[1]);return d;}
 A_STATIC retAD3 opARcpD3(outAD3 d,inAD3 a){d[0]=ARcpD1(a[0]);d[1]=ARcpD1(a[1]);d[2]=ARcpD1(a[2]);return d;}
 A_STATIC retAD4 opARcpD4(outAD4 d,inAD4 a){d[0]=ARcpD1(a[0]);d[1]=ARcpD1(a[1]);d[2]=ARcpD1(a[2]);d[3]=ARcpD1(a[3]);return d;}
//------------------------------------------------------------------------------------------------------------------------------
 A_STATIC retAF2 opARcpF2(outAF2 d,inAF2 a){d[0]=ARcpF1(a[0]);d[1]=ARcpF1(a[1]);return d;}
 A_STATIC retAF3 opARcpF3(outAF3 d,inAF3 a){d[0]=ARcpF1(a[0]);d[1]=ARcpF1(a[1]);d[2]=ARcpF1(a[2]);return d;}
 A_STATIC retAF4 opARcpF4(outAF4 d,inAF4 a){d[0]=ARcpF1(a[0]);d[1]=ARcpF1(a[1]);d[2]=ARcpF1(a[2]);d[3]=ARcpF1(a[3]);return d;}
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//                                                     HALF FLOAT PACKING
//==============================================================================================================================
 // Convert float to half (in lower 16-bits of output).
 // Same fast technique as documented here: ftp://ftp.fox-toolkit.org/pub/fasthalffloatconversion.pdf
 // Supports denormals.
 // Conversion rules are to make computations possibly "safer" on the GPU,
 //  -INF & -NaN -> -65504
 //  +INF & +NaN -> +65504
 A_STATIC AU1 AU1_AH1_AF1(AF1 f){
  static AW1 base[512]={
   0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,
   0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,
   0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,
   0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,
   0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,
   0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,
   0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000,0x0001,0x0002,0x0004,0x0008,0x0010,0x0020,0x0040,0x0080,0x0100,
   0x0200,0x0400,0x0800,0x0c00,0x1000,0x1400,0x1800,0x1c00,0x2000,0x2400,0x2800,0x2c00,0x3000,0x3400,0x3800,0x3c00,
   0x4000,0x4400,0x4800,0x4c00,0x5000,0x5400,0x5800,0x5c00,0x6000,0x6400,0x6800,0x6c00,0x7000,0x7400,0x7800,0x7bff,
   0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,
   0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,
   0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,
   0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,
   0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,
   0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,
   0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,0x7bff,
   0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,
   0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,
   0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,
   0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,
   0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,
   0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,
   0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8000,0x8001,0x8002,0x8004,0x8008,0x8010,0x8020,0x8040,0x8080,0x8100,
   0x8200,0x8400,0x8800,0x8c00,0x9000,0x9400,0x9800,0x9c00,0xa000,0xa400,0xa800,0xac00,0xb000,0xb400,0xb800,0xbc00,
   0xc000,0xc400,0xc800,0xcc00,0xd000,0xd400,0xd800,0xdc00,0xe000,0xe400,0xe800,0xec00,0xf000,0xf400,0xf800,0xfbff,
   0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,
   0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,
   0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,
   0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,
   0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,
   0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,
   0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff,0xfbff};
  static AB1 shift[512]={
   0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,
   0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,
   0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,
   0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,
   0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,
   0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,
   0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x17,0x16,0x15,0x14,0x13,0x12,0x11,0x10,0x0f,
   0x0e,0x0d,0x0d,0x0d,0x0d,0x0d,0x0d,0x0d,0x0d,0x0d,0x0d,0x0d,0x0d,0x0d,0x0d,0x0d,
   0x0d,0x0d,0x0d,0x0d,0x0d,0x0d,0x0d,0x0d,0x0d,0x0d,0x0d,0x0d,0x0d,0x0d,0x0d,0x18,
   0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,
   0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,
   0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,
   0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,
   0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,
   0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,
   0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,
   0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,
   0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,
   0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,
   0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,
   0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,
   0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,
   0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x17,0x16,0x15,0x14,0x13,0x12,0x11,0x10,0x0f,
   0x0e,0x0d,0x0d,0x0d,0x0d,0x0d,0x0d,0x0d,0x0d,0x0d,0x0d,0x0d,0x0d,0x0d,0x0d,0x0d,
   0x0d,0x0d,0x0d,0x0d,0x0d,0x0d,0x0d,0x0d,0x0d,0x0d,0x0d,0x0d,0x0d,0x0d,0x0d,0x18,
   0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,
   0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,
   0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,
   0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,
   0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,
   0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,
   0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18};
  union{AF1 f;AU1 u;}bits;bits.f=f;AU1 u=bits.u;AU1 i=u>>23;return (AU1)(base[i])+((u&0x7fffff)>>shift[i]);}
//------------------------------------------------------------------------------------------------------------------------------
 // Used to output packed constant.
 A_STATIC AU1 AU1_AH2_AF2(inAF2 a){return AU1_AH1_AF1(a[0])+(AU1_AH1_AF1(a[1])<<16);}
#endif
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//
//
//                                                            GLSL
//
//
//==============================================================================================================================
#if defined(A_GLSL) && defined(A_GPU)
 #ifndef A_SKIP_EXT
  #ifdef A_HALF
   #extension GL_EXT_shader_16bit_storage:require
   #extension GL_EXT_shader_explicit_arithmetic_types:require
  #endif
//------------------------------------------------------------------------------------------------------------------------------
  #ifdef A_LONG
   #extension GL_ARB_gpu_shader_int64:require
   #extension GL_NV_shader_atomic_int64:require
  #endif
//------------------------------------------------------------------------------------------------------------------------------
  #ifdef A_WAVE
   #extension GL_KHR_shader_subgroup_arithmetic:require
   #extension GL_KHR_shader_subgroup_ballot:require
   #extension GL_KHR_shader_subgroup_quad:require
   #extension GL_KHR_shader_subgroup_shuffle:require
  #endif
 #endif
//==============================================================================================================================
 #define AP1 bool
 #define AP2 bvec2
 #define AP3 bvec3
 #define AP4 bvec4
//------------------------------------------------------------------------------------------------------------------------------
 #define AF1 float
 #define AF2 vec2
 #define AF3 vec3
 #define AF4 vec4
//------------------------------------------------------------------------------------------------------------------------------
 #define AU1 uint
 #define AU2 uvec2
 #define AU3 uvec3
 #define AU4 uvec4
//------------------------------------------------------------------------------------------------------------------------------
 #define ASU1 int
 #define ASU2 ivec2
 #define ASU3 ivec3
 #define ASU4 ivec4
//==============================================================================================================================
 #define AF1_AU1(x) uintBitsToFloat(AU1(x))
 #define AF2_AU2(x) uintBitsToFloat(AU2(x))
 #define AF3_AU3(x) uintBitsToFloat(AU3(x))
 #define AF4_AU4(x) uintBitsToFloat(AU4(x))
//------------------------------------------------------------------------------------------------------------------------------
 #define AU1_AF1(x) floatBitsToUint(AF1(x))
 #define AU2_AF2(x) floatBitsToUint(AF2(x))
 #define AU3_AF3(x) floatBitsToUint(AF3(x))
 #define AU4_AF4(x) floatBitsToUint(AF4(x))
//------------------------------------------------------------------------------------------------------------------------------
 AU1 AU1_AH1_AF1_x(AF1 a){return packHalf2x16(AF2(a,0.0));}
 #define AU1_AH1_AF1(a) AU1_AH1_AF1_x(AF1(a))
//------------------------------------------------------------------------------------------------------------------------------
 #define AU1_AH2_AF2 packHalf2x16
 #define AU1_AW2Unorm_AF2 packUnorm2x16
 #define AU1_AB4Unorm_AF4 packUnorm4x8
//------------------------------------------------------------------------------------------------------------------------------
 #define AF2_AH2_AU1 unpackHalf2x16
 #define AF2_AW2Unorm_AU1 unpackUnorm2x16
 #define AF4_AB4Unorm_AU1 unpackUnorm4x8
//==============================================================================================================================
 AF1 AF1_x(AF1 a){return AF1(a);}
 AF2 AF2_x(AF1 a){return AF2(a,a);}
 AF3 AF3_x(AF1 a){return AF3(a,a,a);}
 AF4 AF4_x(AF1 a){return AF4(a,a,a,a);}
 #define AF1_(a) AF1_x(AF1(a))
 #define AF2_(a) AF2_x(AF1(a))
 #define AF3_(a) AF3_x(AF1(a))
 #define AF4_(a) AF4_x(AF1(a))
//------------------------------------------------------------------------------------------------------------------------------
 AU1 AU1_x(AU1 a){return AU1(a);}
 AU2 AU2_x(AU1 a){return AU2(a,a);}
 AU3 AU3_x(AU1 a){return AU3(a,a,a);}
 AU4 AU4_x(AU1 a){return AU4(a,a,a,a);}
 #define AU1_(a) AU1_x(AU1(a))
 #define AU2_(a) AU2_x(AU1(a))
 #define AU3_(a) AU3_x(AU1(a))
 #define AU4_(a) AU4_x(AU1(a))
//==============================================================================================================================
 AU1 AAbsSU1(AU1 a){return AU1(abs(ASU1(a)));}
 AU2 AAbsSU2(AU2 a){return AU2(abs(ASU2(a)));}
 AU3 AAbsSU3(AU3 a){return AU3(abs(ASU3(a)));}
 AU4 AAbsSU4(AU4 a){return AU4(abs(ASU4(a)));}
//------------------------------------------------------------------------------------------------------------------------------
 AU1 ABfe(AU1 src,AU1 off,AU1 bits){return bitfieldExtract(src,ASU1(off),ASU1(bits));}
 AU1 ABfi(AU1 src,AU1 ins,AU1 mask){return (ins&mask)|(src&(~mask));}
 // Proxy for V_BFI_B32 where the 'mask' is set as 'bits', 'mask=(1<<bits)-1', and 'bits' needs to be an immediate.
 AU1 ABfiM(AU1 src,AU1 ins,AU1 bits){return bitfieldInsert(src,ins,0,ASU1(bits));}
//------------------------------------------------------------------------------------------------------------------------------
 // V_MED3_F32.
 AF1 AClampF1(AF1 x,AF1 n,AF1 m){return clamp(x,n,m);}
 AF2 AClampF2(AF2 x,AF2 n,AF2 m){return clamp(x,n,m);}
 AF3 AClampF3(AF3 x,AF3 n,AF3 m){return clamp(x,n,m);}
 AF4 AClampF4(AF4 x,AF4 n,AF4 m){return clamp(x,n,m);}
//------------------------------------------------------------------------------------------------------------------------------
 // V_FRACT_F32 (note DX frac() is different).
 AF1 AFractF1(AF1 x){return fract(x);}
 AF2 AFractF2(AF2 x){return fract(x);}
 AF3 AFractF3(AF3 x){return fract(x);}
 AF4 AFractF4(AF4 x){return fract(x);}
//------------------------------------------------------------------------------------------------------------------------------
 AF1 ALerpF1(AF1 x,AF1 y,AF1 a){return mix(x,y,a);}
 AF2 ALerpF2(AF2 x,AF2 y,AF2 a){return mix(x,y,a);}
 AF3 ALerpF3(AF3 x,AF3 y,AF3 a){return mix(x,y,a);}
 AF4 ALerpF4(AF4 x,AF4 y,AF4 a){return mix(x,y,a);}
//------------------------------------------------------------------------------------------------------------------------------
 // V_MAX3_F32.
 AF1 AMax3F1(AF1 x,AF1 y,AF1 z){return max(x,max(y,z));}
 AF2 AMax3F2(AF2 x,AF2 y,AF2 z){return max(x,max(y,z));}
 AF3 AMax3F3(AF3 x,AF3 y,AF3 z){return max(x,max(y,z));}
 AF4 AMax3F4(AF4 x,AF4 y,AF4 z){return max(x,max(y,z));}
//------------------------------------------------------------------------------------------------------------------------------
 AU1 AMax3SU1(AU1 x,AU1 y,AU1 z){return AU1(max(ASU1(x),max(ASU1(y),ASU1(z))));}
 AU2 AMax3SU2(AU2 x,AU2 y,AU2 z){return AU2(max(ASU2(x),max(ASU2(y),ASU2(z))));}
 AU3 AMax3SU3(AU3 x,AU3 y,AU3 z){return AU3(max(ASU3(x),max(ASU3(y),ASU3(z))));}
 AU4 AMax3SU4(AU4 x,AU4 y,AU4 z){return AU4(max(ASU4(x),max(ASU4(y),ASU4(z))));}
//------------------------------------------------------------------------------------------------------------------------------
 AU1 AMax3U1(AU1 x,AU1 y,AU1 z){return max(x,max(y,z));}
 AU2 AMax3U2(AU2 x,AU2 y,AU2 z){return max(x,max(y,z));}
 AU3 AMax3U3(AU3 x,AU3 y,AU3 z){return max(x,max(y,z));}
 AU4 AMax3U4(AU4 x,AU4 y,AU4 z){return max(x,max(y,z));}
//------------------------------------------------------------------------------------------------------------------------------
 AU1 AMaxSU1(AU1 a,AU1 b){return AU1(max(ASU1(a),ASU1(b)));}
 AU2 AMaxSU2(AU2 a,AU2 b){return AU2(max(ASU2(a),ASU2(b)));}
 AU3 AMaxSU3(AU3 a,AU3 b){return AU3(max(ASU3(a),ASU3(b)));}
 AU4 AMaxSU4(AU4 a,AU4 b){return AU4(max(ASU4(a),ASU4(b)));}
//------------------------------------------------------------------------------------------------------------------------------
 // Clamp has an easier pattern match for med3 when some ordering is known.
 // V_MED3_F32.
 AF1 AMed3F1(AF1 x,AF1 y,AF1 z){return max(min(x,y),min(max(x,y),z));}
 AF2 AMed3F2(AF2 x,AF2 y,AF2 z){return max(min(x,y),min(max(x,y),z));}
 AF3 AMed3F3(AF3 x,AF3 y,AF3 z){return max(min(x,y),min(max(x,y),z));}
 AF4 AMed3F4(AF4 x,AF4 y,AF4 z){return max(min(x,y),min(max(x,y),z));}
//------------------------------------------------------------------------------------------------------------------------------
 // V_MIN3_F32.
 AF1 AMin3F1(AF1 x,AF1 y,AF1 z){return min(x,min(y,z));}
 AF2 AMin3F2(AF2 x,AF2 y,AF2 z){return min(x,min(y,z));}
 AF3 AMin3F3(AF3 x,AF3 y,AF3 z){return min(x,min(y,z));}
 AF4 AMin3F4(AF4 x,AF4 y,AF4 z){return min(x,min(y,z));}
//------------------------------------------------------------------------------------------------------------------------------
 AU1 AMin3SU1(AU1 x,AU1 y,AU1 z){return AU1(min(ASU1(x),min(ASU1(y),ASU1(z))));}
 AU2 AMin3SU2(AU2 x,AU2 y,AU2 z){return AU2(min(ASU2(x),min(ASU2(y),ASU2(z))));}
 AU3 AMin3SU3(AU3 x,AU3 y,AU3 z){return AU3(min(ASU3(x),min(ASU3(y),ASU3(z))));}
 AU4 AMin3SU4(AU4 x,AU4 y,AU4 z){return AU4(min(ASU4(x),min(ASU4(y),ASU4(z))));}
//------------------------------------------------------------------------------------------------------------------------------
 AU1 AMin3U1(AU1 x,AU1 y,AU1 z){return min(x,min(y,z));}
 AU2 AMin3U2(AU2 x,AU2 y,AU2 z){return min(x,min(y,z));}
 AU3 AMin3U3(AU3 x,AU3 y,AU3 z){return min(x,min(y,z));}
 AU4 AMin3U4(AU4 x,AU4 y,AU4 z){return min(x,min(y,z));}
//------------------------------------------------------------------------------------------------------------------------------
 AU1 AMinSU1(AU1 a,AU1 b){return AU1(min(ASU1(a),ASU1(b)));}
 AU2 AMinSU2(AU2 a,AU2 b){return AU2(min(ASU2(a),ASU2(b)));}
 AU3 AMinSU3(AU3 a,AU3 b){return AU3(min(ASU3(a),ASU3(b)));}
 AU4 AMinSU4(AU4 a,AU4 b){return AU4(min(ASU4(a),ASU4(b)));}
//------------------------------------------------------------------------------------------------------------------------------
 // Normalized trig. Valid input domain is {-256 to +256}. No GLSL compiler intrinsic exists to map to this currently.
 // V_COS_F32.
 AF1 ANCosF1(AF1 x){return cos(x*AF1_(A_2PI));}
 AF2 ANCosF2(AF2 x){return cos(x*AF2_(A_2PI));}
 AF3 ANCosF3(AF3 x){return cos(x*AF3_(A_2PI));}
 AF4 ANCosF4(AF4 x){return cos(x*AF4_(A_2PI));}
//------------------------------------------------------------------------------------------------------------------------------
 // Normalized trig. Valid input domain is {-256 to +256}. No GLSL compiler intrinsic exists to map to this currently.
 // V_SIN_F32.
 AF1 ANSinF1(AF1 x){return sin(x*AF1_(A_2PI));}
 AF2 ANSinF2(AF2 x){return sin(x*AF2_(A_2PI));}
 AF3 ANSinF3(AF3 x){return sin(x*AF3_(A_2PI));}
 AF4 ANSinF4(AF4 x){return sin(x*AF4_(A_2PI));}
//------------------------------------------------------------------------------------------------------------------------------
 AF1 ARcpF1(AF1 x){return AF1_(1.0)/x;}
 AF2 ARcpF2(AF2 x){return AF2_(1.0)/x;}
 AF3 ARcpF3(AF3 x){return AF3_(1.0)/x;}
 AF4 ARcpF4(AF4 x){return AF4_(1.0)/x;}
//------------------------------------------------------------------------------------------------------------------------------
 AF1 ARsqF1(AF1 x){return AF1_(1.0)/sqrt(x);}
 AF2 ARsqF2(AF2 x){return AF2_(1.0)/sqrt(x);}
 AF3 ARsqF3(AF3 x){return AF3_(1.0)/sqrt(x);}
 AF4 ARsqF4(AF4 x){return AF4_(1.0)/sqrt(x);}
//------------------------------------------------------------------------------------------------------------------------------
 AF1 ASatF1(AF1 x){return clamp(x,AF1_(0.0),AF1_(1.0));}
 AF2 ASatF2(AF2 x){return clamp(x,AF2_(0.0),AF2_(1.0));}
 AF3 ASatF3(AF3 x){return clamp(x,AF3_(0.0),AF3_(1.0));}
 AF4 ASatF4(AF4 x){return clamp(x,AF4_(0.0),AF4_(1.0));}
//------------------------------------------------------------------------------------------------------------------------------
 AU1 AShrSU1(AU1 a,AU1 b){return AU1(ASU1(a)>>ASU1(b));}
 AU2 AShrSU2(AU2 a,AU2 b){return AU2(ASU2(a)>>ASU2(b));}
 AU3 AShrSU3(AU3 a,AU3 b){return AU3(ASU3(a)>>ASU3(b));}
 AU4 AShrSU4(AU4 a,AU4 b){return AU4(ASU4(a)>>ASU4(b));}
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//                                                          GLSL BYTE
//==============================================================================================================================
 #ifdef A_BYTE
  #define AB1 uint8_t
  #define AB2 u8vec2
  #define AB3 u8vec3
  #define AB4 u8vec4
//------------------------------------------------------------------------------------------------------------------------------
  #define ASB1 int8_t
  #define ASB2 i8vec2
  #define ASB3 i8vec3
  #define ASB4 i8vec4
//------------------------------------------------------------------------------------------------------------------------------
  AB1 AB1_x(AB1 a){return AB1(a);}
  AB2 AB2_x(AB1 a){return AB2(a,a);}
  AB3 AB3_x(AB1 a){return AB3(a,a,a);}
  AB4 AB4_x(AB1 a){return AB4(a,a,a,a);}
  #define AB1_(a) AB1_x(AB1(a))
  #define AB2_(a) AB2_x(AB1(a))
  #define AB3_(a) AB3_x(AB1(a))
  #define AB4_(a) AB4_x(AB1(a))
 #endif
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//                                                          GLSL HALF
//==============================================================================================================================
 #ifdef A_HALF
  #define AH1 float16_t
  #define AH2 f16vec2
  #define AH3 f16vec3
  #define AH4 f16vec4
//------------------------------------------------------------------------------------------------------------------------------
  #define AW1 uint16_t
  #define AW2 u16vec2
  #define AW3 u16vec3
  #define AW4 u16vec4
//------------------------------------------------------------------------------------------------------------------------------
  #define ASW1 int16_t
  #define ASW2 i16vec2
  #define ASW3 i16vec3
  #define ASW4 i16vec4
//==============================================================================================================================
  #define AH2_AU1(x) unpackFloat2x16(AU1(x))
  AH4 AH4_AU2_x(AU2 x){return AH4(unpackFloat2x16(x.x),unpackFloat2x16(x.y));}
  #define AH4_AU2(x) AH4_AU2_x(AU2(x))
  #define AW2_AU1(x) unpackUint2x16(AU1(x))
  #define AW4_AU2(x) unpackUint4x16(pack64(AU2(x)))
//------------------------------------------------------------------------------------------------------------------------------
  #define AU1_AH2(x) packFloat2x16(AH2(x))
  AU2 AU2_AH4_x(AH4 x){return AU2(packFloat2x16(x.xy),packFloat2x16(x.zw));}
  #define AU2_AH4(x) AU2_AH4_x(AH4(x))
  #define AU1_AW2(x) packUint2x16(AW2(x))
  #define AU2_AW4(x) unpack32(packUint4x16(AW4(x)))
//==============================================================================================================================
  #define AW1_AH1(x) halfBitsToUint16(AH1(x))
  #define AW2_AH2(x) halfBitsToUint16(AH2(x))
  #define AW3_AH3(x) halfBitsToUint16(AH3(x))
  #define AW4_AH4(x) halfBitsToUint16(AH4(x))
//------------------------------------------------------------------------------------------------------------------------------
  #define AH1_AW1(x) uint16BitsToHalf(AW1(x))
  #define AH2_AW2(x) uint16BitsToHalf(AW2(x))
  #define AH3_AW3(x) uint16BitsToHalf(AW3(x))
  #define AH4_AW4(x) uint16BitsToHalf(AW4(x))
//==============================================================================================================================
  AH1 AH1_x(AH1 a){return AH1(a);}
  AH2 AH2_x(AH1 a){return AH2(a,a);}
  AH3 AH3_x(AH1 a){return AH3(a,a,a);}
  AH4 AH4_x(AH1 a){return AH4(a,a,a,a);}
  #define AH1_(a) AH1_x(AH1(a))
  #define AH2_(a) AH2_x(AH1(a))
  #define AH3_(a) AH3_x(AH1(a))
  #define AH4_(a) AH4_x(AH1(a))
//------------------------------------------------------------------------------------------------------------------------------
  AW1 AW1_x(AW1 a){return AW1(a);}
  AW2 AW2_x(AW1 a){return AW2(a,a);}
  AW3 AW3_x(AW1 a){return AW3(a,a,a);}
  AW4 AW4_x(AW1 a){return AW4(a,a,a,a);}
  #define AW1_(a) AW1_x(AW1(a))
  #define AW2_(a) AW2_x(AW1(a))
  #define AW3_(a) AW3_x(AW1(a))
  #define AW4_(a) AW4_x(AW1(a))
//==============================================================================================================================
  AW1 AAbsSW1(AW1 a){return AW1(abs(ASW1(a)));}
  AW2 AAbsSW2(AW2 a){return AW2(abs(ASW2(a)));}
  AW3 AAbsSW3(AW3 a){return AW3(abs(ASW3(a)));}
  AW4 AAbsSW4(AW4 a){return AW4(abs(ASW4(a)));}
//------------------------------------------------------------------------------------------------------------------------------
  AH1 AClampH1(AH1 x,AH1 n,AH1 m){return clamp(x,n,m);}
  AH2 AClampH2(AH2 x,AH2 n,AH2 m){return clamp(x,n,m);}
  AH3 AClampH3(AH3 x,AH3 n,AH3 m){return clamp(x,n,m);}
  AH4 AClampH4(AH4 x,AH4 n,AH4 m){return clamp(x,n,m);}
//------------------------------------------------------------------------------------------------------------------------------
  AH1 AFractH1(AH1 x){return fract(x);}
  AH2 AFractH2(AH2 x){return fract(x);}
  AH3 AFractH3(AH3 x){return fract(x);}
  AH4 AFractH4(AH4 x){return fract(x);}
//------------------------------------------------------------------------------------------------------------------------------
  AH1 ALerpH1(AH1 x,AH1 y,AH1 a){return mix(x,y,a);}
  AH2 ALerpH2(AH2 x,AH2 y,AH2 a){return mix(x,y,a);}
  AH3 ALerpH3(AH3 x,AH3 y,AH3 a){return mix(x,y,a);}
  AH4 ALerpH4(AH4 x,AH4 y,AH4 a){return mix(x,y,a);}
//------------------------------------------------------------------------------------------------------------------------------
  // No packed version of max3.
  AH1 AMax3H1(AH1 x,AH1 y,AH1 z){return max(x,max(y,z));}
  AH2 AMax3H2(AH2 x,AH2 y,AH2 z){return max(x,max(y,z));}
  AH3 AMax3H3(AH3 x,AH3 y,AH3 z){return max(x,max(y,z));}
  AH4 AMax3H4(AH4 x,AH4 y,AH4 z){return max(x,max(y,z));}
//------------------------------------------------------------------------------------------------------------------------------
  AW1 AMaxSW1(AW1 a,AW1 b){return AW1(max(ASU1(a),ASU1(b)));}
  AW2 AMaxSW2(AW2 a,AW2 b){return AW2(max(ASU2(a),ASU2(b)));}
  AW3 AMaxSW3(AW3 a,AW3 b){return AW3(max(ASU3(a),ASU3(b)));}
  AW4 AMaxSW4(AW4 a,AW4 b){return AW4(max(ASU4(a),ASU4(b)));}
//------------------------------------------------------------------------------------------------------------------------------
  // No packed version of min3.
  AH1 AMin3H1(AH1 x,AH1 y,AH1 z){return min(x,min(y,z));}
  AH2 AMin3H2(AH2 x,AH2 y,AH2 z){return min(x,min(y,z));}
  AH3 AMin3H3(AH3 x,AH3 y,AH3 z){return min(x,min(y,z));}
  AH4 AMin3H4(AH4 x,AH4 y,AH4 z){return min(x,min(y,z));}
//------------------------------------------------------------------------------------------------------------------------------
  AW1 AMinSW1(AW1 a,AW1 b){return AW1(min(ASU1(a),ASU1(b)));}
  AW2 AMinSW2(AW2 a,AW2 b){return AW2(min(ASU2(a),ASU2(b)));}
  AW3 AMinSW3(AW3 a,AW3 b){return AW3(min(ASU3(a),ASU3(b)));}
  AW4 AMinSW4(AW4 a,AW4 b){return AW4(min(ASU4(a),ASU4(b)));}
//------------------------------------------------------------------------------------------------------------------------------
  AH1 ARcpH1(AH1 x){return AH1_(1.0)/x;}
  AH2 ARcpH2(AH2 x){return AH2_(1.0)/x;}
  AH3 ARcpH3(AH3 x){return AH3_(1.0)/x;}
  AH4 ARcpH4(AH4 x){return AH4_(1.0)/x;}
//------------------------------------------------------------------------------------------------------------------------------
  AH1 ARsqH1(AH1 x){return AH1_(1.0)/sqrt(x);}
  AH2 ARsqH2(AH2 x){return AH2_(1.0)/sqrt(x);}
  AH3 ARsqH3(AH3 x){return AH3_(1.0)/sqrt(x);}
  AH4 ARsqH4(AH4 x){return AH4_(1.0)/sqrt(x);}
//------------------------------------------------------------------------------------------------------------------------------
  AH1 ASatH1(AH1 x){return clamp(x,AH1_(0.0),AH1_(1.0));}
  AH2 ASatH2(AH2 x){return clamp(x,AH2_(0.0),AH2_(1.0));}
  AH3 ASatH3(AH3 x){return clamp(x,AH3_(0.0),AH3_(1.0));}
  AH4 ASatH4(AH4 x){return clamp(x,AH4_(0.0),AH4_(1.0));}
//------------------------------------------------------------------------------------------------------------------------------
  AW1 AShrSW1(AW1 a,AW1 b){return AW1(ASW1(a)>>ASW1(b));}
  AW2 AShrSW2(AW2 a,AW2 b){return AW2(ASW2(a)>>ASW2(b));}
  AW3 AShrSW3(AW3 a,AW3 b){return AW3(ASW3(a)>>ASW3(b));}
  AW4 AShrSW4(AW4 a,AW4 b){return AW4(ASW4(a)>>ASW4(b));}
 #endif
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//                                                         GLSL DOUBLE
//==============================================================================================================================
 #ifdef A_DUBL
  #define AD1 double
  #define AD2 dvec2
  #define AD3 dvec3
  #define AD4 dvec4
//------------------------------------------------------------------------------------------------------------------------------
  AD1 AD1_x(AD1 a){return AD1(a);}
  AD2 AD2_x(AD1 a){return AD2(a,a);}
  AD3 AD3_x(AD1 a){return AD3(a,a,a);}
  AD4 AD4_x(AD1 a){return AD4(a,a,a,a);}
  #define AD1_(a) AD1_x(AD1(a))
  #define AD2_(a) AD2_x(AD1(a))
  #define AD3_(a) AD3_x(AD1(a))
  #define AD4_(a) AD4_x(AD1(a))
//==============================================================================================================================
  AD1 AFractD1(AD1 x){return fract(x);}
  AD2 AFractD2(AD2 x){return fract(x);}
  AD3 AFractD3(AD3 x){return fract(x);}
  AD4 AFractD4(AD4 x){return fract(x);}
//------------------------------------------------------------------------------------------------------------------------------
  AD1 ALerpD1(AD1 x,AD1 y,AD1 a){return mix(x,y,a);}
  AD2 ALerpD2(AD2 x,AD2 y,AD2 a){return mix(x,y,a);}
  AD3 ALerpD3(AD3 x,AD3 y,AD3 a){return mix(x,y,a);}
  AD4 ALerpD4(AD4 x,AD4 y,AD4 a){return mix(x,y,a);}
//------------------------------------------------------------------------------------------------------------------------------
  AD1 ARcpD1(AD1 x){return AD1_(1.0)/x;}
  AD2 ARcpD2(AD2 x){return AD2_(1.0)/x;}
  AD3 ARcpD3(AD3 x){return AD3_(1.0)/x;}
  AD4 ARcpD4(AD4 x){return AD4_(1.0)/x;}
//------------------------------------------------------------------------------------------------------------------------------
  AD1 ARsqD1(AD1 x){return AD1_(1.0)/sqrt(x);}
  AD2 ARsqD2(AD2 x){return AD2_(1.0)/sqrt(x);}
  AD3 ARsqD3(AD3 x){return AD3_(1.0)/sqrt(x);}
  AD4 ARsqD4(AD4 x){return AD4_(1.0)/sqrt(x);}
//------------------------------------------------------------------------------------------------------------------------------
  AD1 ASatD1(AD1 x){return clamp(x,AD1_(0.0),AD1_(1.0));}
  AD2 ASatD2(AD2 x){return clamp(x,AD2_(0.0),AD2_(1.0));}
  AD3 ASatD3(AD3 x){return clamp(x,AD3_(0.0),AD3_(1.0));}
  AD4 ASatD4(AD4 x){return clamp(x,AD4_(0.0),AD4_(1.0));}
 #endif
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//                                                         GLSL LONG
//==============================================================================================================================
 #ifdef A_LONG
  #define AL1 uint64_t
  #define AL2 u64vec2
  #define AL3 u64vec3
  #define AL4 u64vec4
//------------------------------------------------------------------------------------------------------------------------------
  #define ASL1 int64_t
  #define ASL2 i64vec2
  #define ASL3 i64vec3
  #define ASL4 i64vec4
//------------------------------------------------------------------------------------------------------------------------------
  #define AL1_AU2(x) packUint2x32(AU2(x))
  #define AU2_AL1(x) unpackUint2x32(AL1(x))
//------------------------------------------------------------------------------------------------------------------------------
  AL1 AL1_x(AL1 a){return AL1(a);}
  AL2 AL2_x(AL1 a){return AL2(a,a);}
  AL3 AL3_x(AL1 a){return AL3(a,a,a);}
  AL4 AL4_x(AL1 a){return AL4(a,a,a,a);}
  #define AL1_(a) AL1_x(AL1(a))
  #define AL2_(a) AL2_x(AL1(a))
  #define AL3_(a) AL3_x(AL1(a))
  #define AL4_(a) AL4_x(AL1(a))
//==============================================================================================================================
  AL1 AAbsSL1(AL1 a){return AL1(abs(ASL1(a)));}
  AL2 AAbsSL2(AL2 a){return AL2(abs(ASL2(a)));}
  AL3 AAbsSL3(AL3 a){return AL3(abs(ASL3(a)));}
  AL4 AAbsSL4(AL4 a){return AL4(abs(ASL4(a)));}
//------------------------------------------------------------------------------------------------------------------------------
  AL1 AMaxSL1(AL1 a,AL1 b){return AL1(max(ASU1(a),ASU1(b)));}
  AL2 AMaxSL2(AL2 a,AL2 b){return AL2(max(ASU2(a),ASU2(b)));}
  AL3 AMaxSL3(AL3 a,AL3 b){return AL3(max(ASU3(a),ASU3(b)));}
  AL4 AMaxSL4(AL4 a,AL4 b){return AL4(max(ASU4(a),ASU4(b)));}
//------------------------------------------------------------------------------------------------------------------------------
  AL1 AMinSL1(AL1 a,AL1 b){return AL1(min(ASU1(a),ASU1(b)));}
  AL2 AMinSL2(AL2 a,AL2 b){return AL2(min(ASU2(a),ASU2(b)));}
  AL3 AMinSL3(AL3 a,AL3 b){return AL3(min(ASU3(a),ASU3(b)));}
  AL4 AMinSL4(AL4 a,AL4 b){return AL4(min(ASU4(a),ASU4(b)));}
 #endif
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//                                                      WAVE OPERATIONS
//==============================================================================================================================
 #ifdef A_WAVE
  // Where 'x' must be a compile time literal.
  AF1 AWaveXorF1(AF1 v,AU1 x){return subgroupShuffleXor(v,x);}
  AF2 AWaveXorF2(AF2 v,AU1 x){return subgroupShuffleXor(v,x);}
  AF3 AWaveXorF3(AF3 v,AU1 x){return subgroupShuffleXor(v,x);}
  AF4 AWaveXorF4(AF4 v,AU1 x){return subgroupShuffleXor(v,x);}
  AU1 AWaveXorU1(AU1 v,AU1 x){return subgroupShuffleXor(v,x);}
  AU2 AWaveXorU2(AU2 v,AU1 x){return subgroupShuffleXor(v,x);}
  AU3 AWaveXorU3(AU3 v,AU1 x){return subgroupShuffleXor(v,x);}
  AU4 AWaveXorU4(AU4 v,AU1 x){return subgroupShuffleXor(v,x);}
//------------------------------------------------------------------------------------------------------------------------------
  #ifdef A_HALF
   AH2 AWaveXorH2(AH2 v,AU1 x){return AH2_AU1(subgroupShuffleXor(AU1_AH2(v),x));}
   AH4 AWaveXorH4(AH4 v,AU1 x){return AH4_AU2(subgroupShuffleXor(AU2_AH4(v),x));}
   AW2 AWaveXorW2(AW2 v,AU1 x){return AW2_AU1(subgroupShuffleXor(AU1_AW2(v),x));}
   AW4 AWaveXorW4(AW4 v,AU1 x){return AW4_AU2(subgroupShuffleXor(AU2_AW4(v),x));}
  #endif
 #endif
//==============================================================================================================================
#endif
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//
//
//                                                            HLSL
//
//
//==============================================================================================================================
#if defined(A_HLSL) && defined(A_GPU)
 #ifdef A_HLSL_6_2
  #define AP1 bool
  #define AP2 bool2
  #define AP3 bool3
  #define AP4 bool4
//------------------------------------------------------------------------------------------------------------------------------
  #define AF1 float32_t
  #define AF2 float32_t2
  #define AF3 float32_t3
  #define AF4 float32_t4
//------------------------------------------------------------------------------------------------------------------------------
  #define AU1 uint32_t
  #define AU2 uint32_t2
  #define AU3 uint32_t3
  #define AU4 uint32_t4
//------------------------------------------------------------------------------------------------------------------------------
  #define ASU1 int32_t
  #define ASU2 int32_t2
  #define ASU3 int32_t3
  #define ASU4 int32_t4
 #else
  #define AP1 bool
  #define AP2 bool2
  #define AP3 bool3
  #define AP4 bool4
//------------------------------------------------------------------------------------------------------------------------------
  #define AF1 float
  #define AF2 float2
  #define AF3 float3
  #define AF4 float4
//------------------------------------------------------------------------------------------------------------------------------
  #define AU1 uint
  #define AU2 uint2
  #define AU3 uint3
  #define AU4 uint4
//------------------------------------------------------------------------------------------------------------------------------
  #define ASU1 int
  #define ASU2 int2
  #define ASU3 int3
  #define ASU4 int4
 #endif
//==============================================================================================================================
 #define AF1_AU1(x) asfloat(AU1(x))
 #define AF2_AU2(x) asfloat(AU2(x))
 #define AF3_AU3(x) asfloat(AU3(x))
 #define AF4_AU4(x) asfloat(AU4(x))
//------------------------------------------------------------------------------------------------------------------------------
 #define AU1_AF1(x) asuint(AF1(x))
 #define AU2_AF2(x) asuint(AF2(x))
 #define AU3_AF3(x) asuint(AF3(x))
 #define AU4_AF4(x) asuint(AF4(x))
//------------------------------------------------------------------------------------------------------------------------------
 AU1 AU1_AH1_AF1_x(AF1 a){return f32tof16(a);}
 #define AU1_AH1_AF1(a) AU1_AH1_AF1_x(AF1(a))
//------------------------------------------------------------------------------------------------------------------------------
 AU1 AU1_AH2_AF2_x(AF2 a){return f32tof16(a.x)|(f32tof16(a.y)<<16);}
 #define AU1_AH2_AF2(a) AU1_AH2_AF2_x(AF2(a))
 #define AU1_AB4Unorm_AF4(x) D3DCOLORtoUBYTE4(AF4(x))
//------------------------------------------------------------------------------------------------------------------------------
 AF2 AF2_AH2_AU1_x(AU1 x){return AF2(f16tof32(x&0xFFFF),f16tof32(x>>16));}
 #define AF2_AH2_AU1(x) AF2_AH2_AU1_x(AU1(x))
//==============================================================================================================================
 AF1 AF1_x(AF1 a){return AF1(a);}
 AF2 AF2_x(AF1 a){return AF2(a,a);}
 AF3 AF3_x(AF1 a){return AF3(a,a,a);}
 AF4 AF4_x(AF1 a){return AF4(a,a,a,a);}
 #define AF1_(a) AF1_x(AF1(a))
 #define AF2_(a) AF2_x(AF1(a))
 #define AF3_(a) AF3_x(AF1(a))
 #define AF4_(a) AF4_x(AF1(a))
//------------------------------------------------------------------------------------------------------------------------------
 AU1 AU1_x(AU1 a){return AU1(a);}
 AU2 AU2_x(AU1 a){return AU2(a,a);}
 AU3 AU3_x(AU1 a){return AU3(a,a,a);}
 AU4 AU4_x(AU1 a){return AU4(a,a,a,a);}
 #define AU1_(a) AU1_x(AU1(a))
 #define AU2_(a) AU2_x(AU1(a))
 #define AU3_(a) AU3_x(AU1(a))
 #define AU4_(a) AU4_x(AU1(a))
//==============================================================================================================================
 AU1 AAbsSU1(AU1 a){return AU1(abs(ASU1(a)));}
 AU2 AAbsSU2(AU2 a){return AU2(abs(ASU2(a)));}
 AU3 AAbsSU3(AU3 a){return AU3(abs(ASU3(a)));}
 AU4 AAbsSU4(AU4 a){return AU4(abs(ASU4(a)));}
//------------------------------------------------------------------------------------------------------------------------------
 AU1 ABfe(AU1 src,AU1 off,AU1 bits){AU1 mask=(1u<<bits)-1;return (src>>off)&mask;}
 AU1 ABfi(AU1 src,AU1 ins,AU1 mask){return (ins&mask)|(src&(~mask));}
 AU1 ABfiM(AU1 src,AU1 ins,AU1 bits){AU1 mask=(1u<<bits)-1;return (ins&mask)|(src&(~mask));}
//------------------------------------------------------------------------------------------------------------------------------
 AF1 AClampF1(AF1 x,AF1 n,AF1 m){return max(n,min(x,m));}
 AF2 AClampF2(AF2 x,AF2 n,AF2 m){return max(n,min(x,m));}
 AF3 AClampF3(AF3 x,AF3 n,AF3 m){return max(n,min(x,m));}
 AF4 AClampF4(AF4 x,AF4 n,AF4 m){return max(n,min(x,m));}
//------------------------------------------------------------------------------------------------------------------------------
 AF1 AFractF1(AF1 x){return x-floor(x);}
 AF2 AFractF2(AF2 x){return x-floor(x);}
 AF3 AFractF3(AF3 x){return x-floor(x);}
 AF4 AFractF4(AF4 x){return x-floor(x);}
//------------------------------------------------------------------------------------------------------------------------------
 AF1 ALerpF1(AF1 x,AF1 y,AF1 a){return lerp(x,y,a);}
 AF2 ALerpF2(AF2 x,AF2 y,AF2 a){return lerp(x,y,a);}
 AF3 ALerpF3(AF3 x,AF3 y,AF3 a){return lerp(x,y,a);}
 AF4 ALerpF4(AF4 x,AF4 y,AF4 a){return lerp(x,y,a);}
//------------------------------------------------------------------------------------------------------------------------------
 AF1 AMax3F1(AF1 x,AF1 y,AF1 z){return max(x,max(y,z));}
 AF2 AMax3F2(AF2 x,AF2 y,AF2 z){return max(x,max(y,z));}
 AF3 AMax3F3(AF3 x,AF3 y,AF3 z){return max(x,max(y,z));}
 AF4 AMax3F4(AF4 x,AF4 y,AF4 z){return max(x,max(y,z));}
//------------------------------------------------------------------------------------------------------------------------------
 AU1 AMax3SU1(AU1 x,AU1 y,AU1 z){return AU1(max(ASU1(x),max(ASU1(y),ASU1(z))));}
 AU2 AMax3SU2(AU2 x,AU2 y,AU2 z){return AU2(max(ASU2(x),max(ASU2(y),ASU2(z))));}
 AU3 AMax3SU3(AU3 x,AU3 y,AU3 z){return AU3(max(ASU3(x),max(ASU3(y),ASU3(z))));}
 AU4 AMax3SU4(AU4 x,AU4 y,AU4 z){return AU4(max(ASU4(x),max(ASU4(y),ASU4(z))));}
//------------------------------------------------------------------------------------------------------------------------------
 AU1 AMax3U1(AU1 x,AU1 y,AU1 z){return max(x,max(y,z));}
 AU2 AMax3U2(AU2 x,AU2 y,AU2 z){return max(x,max(y,z));}
 AU3 AMax3U3(AU3 x,AU3 y,AU3 z){return max(x,max(y,z));}
 AU4 AMax3U4(AU4 x,AU4 y,AU4 z){return max(x,max(y,z));}
//------------------------------------------------------------------------------------------------------------------------------
 AU1 AMaxSU1(AU1 a,AU1 b){return AU1(max(ASU1(a),ASU1(b)));}
 AU2 AMaxSU2(AU2 a,AU2 b){return AU2(max(ASU2(a),ASU2(b)));}
 AU3 AMaxSU3(AU3 a,AU3 b){return AU3(max(ASU3(a),ASU3(b)));}
 AU4 AMaxSU4(AU4 a,AU4 b){return AU4(max(ASU4(a),ASU4(b)));}
//------------------------------------------------------------------------------------------------------------------------------
 AF1 AMed3F1(AF1 x,AF1 y,AF1 z){return max(min(x,y),min(max(x,y),z));}
 AF2 AMed3F2(AF2 x,AF2 y,AF2 z){return max(min(x,y),min(max(x,y),z));}
 AF3 AMed3F3(AF3 x,AF3 y,AF3 z){return max(min(x,y),min(max(x,y),z));}
 AF4 AMed3F4(AF4 x,AF4 y,AF4 z){return max(min(x,y),min(max(x,y),z));}
//------------------------------------------------------------------------------------------------------------------------------
 AF1 AMin3F1(AF1 x,AF1 y,AF1 z){return min(x,min(y,z));}
 AF2 AMin3F2(AF2 x,AF2 y,AF2 z){return min(x,min(y,z));}
 AF3 AMin3F3(AF3 x,AF3 y,AF3 z){return min(x,min(y,z));}
 AF4 AMin3F4(AF4 x,AF4 y,AF4 z){return min(x,min(y,z));}
//------------------------------------------------------------------------------------------------------------------------------
 AU1 AMin3SU1(AU1 x,AU1 y,AU1 z){return AU1(min(ASU1(x),min(ASU1(y),ASU1(z))));}
 AU2 AMin3SU2(AU2 x,AU2 y,AU2 z){return AU2(min(ASU2(x),min(ASU2(y),ASU2(z))));}
 AU3 AMin3SU3(AU3 x,AU3 y,AU3 z){return AU3(min(ASU3(x),min(ASU3(y),ASU3(z))));}
 AU4 AMin3SU4(AU4 x,AU4 y,AU4 z){return AU4(min(ASU4(x),min(ASU4(y),ASU4(z))));}
//------------------------------------------------------------------------------------------------------------------------------
 AU1 AMin3U1(AU1 x,AU1 y,AU1 z){return min(x,min(y,z));}
 AU2 AMin3U2(AU2 x,AU2 y,AU2 z){return min(x,min(y,z));}
 AU3 AMin3U3(AU3 x,AU3 y,AU3 z){return min(x,min(y,z));}
 AU4 AMin3U4(AU4 x,AU4 y,AU4 z){return min(x,min(y,z));}
//------------------------------------------------------------------------------------------------------------------------------
 AU1 AMinSU1(AU1 a,AU1 b){return AU1(min(ASU1(a),ASU1(b)));}
 AU2 AMinSU2(AU2 a,AU2 b){return AU2(min(ASU2(a),ASU2(b)));}
 AU3 AMinSU3(AU3 a,AU3 b){return AU3(min(ASU3(a),ASU3(b)));}
 AU4 AMinSU4(AU4 a,AU4 b){return AU4(min(ASU4(a),ASU4(b)));}
//------------------------------------------------------------------------------------------------------------------------------
 AF1 ANCosF1(AF1 x){return cos(x*AF1_(A_2PI));}
 AF2 ANCosF2(AF2 x){return cos(x*AF2_(A_2PI));}
 AF3 ANCosF3(AF3 x){return cos(x*AF3_(A_2PI));}
 AF4 ANCosF4(AF4 x){return cos(x*AF4_(A_2PI));}
//------------------------------------------------------------------------------------------------------------------------------
 AF1 ANSinF1(AF1 x){return sin(x*AF1_(A_2PI));}
 AF2 ANSinF2(AF2 x){return sin(x*AF2_(A_2PI));}
 AF3 ANSinF3(AF3 x){return sin(x*AF3_(A_2PI));}
 AF4 ANSinF4(AF4 x){return sin(x*AF4_(A_2PI));}
//------------------------------------------------------------------------------------------------------------------------------
 AF1 ARcpF1(AF1 x){return rcp(x);}
 AF2 ARcpF2(AF2 x){return rcp(x);}
 AF3 ARcpF3(AF3 x){return rcp(x);}
 AF4 ARcpF4(AF4 x){return rcp(x);}
//------------------------------------------------------------------------------------------------------------------------------
 AF1 ARsqF1(AF1 x){return rsqrt(x);}
 AF2 ARsqF2(AF2 x){return rsqrt(x);}
 AF3 ARsqF3(AF3 x){return rsqrt(x);}
 AF4 ARsqF4(AF4 x){return rsqrt(x);}
//------------------------------------------------------------------------------------------------------------------------------
 AF1 ASatF1(AF1 x){return saturate(x);}
 AF2 ASatF2(AF2 x){return saturate(x);}
 AF3 ASatF3(AF3 x){return saturate(x);}
 AF4 ASatF4(AF4 x){return saturate(x);}
//------------------------------------------------------------------------------------------------------------------------------
 AU1 AShrSU1(AU1 a,AU1 b){return AU1(ASU1(a)>>ASU1(b));}
 AU2 AShrSU2(AU2 a,AU2 b){return AU2(ASU2(a)>>ASU2(b));}
 AU3 AShrSU3(AU3 a,AU3 b){return AU3(ASU3(a)>>ASU3(b));}
 AU4 AShrSU4(AU4 a,AU4 b){return AU4(ASU4(a)>>ASU4(b));}
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//                                                          HLSL BYTE
//==============================================================================================================================
 #ifdef A_BYTE
 #endif
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//                                                          HLSL HALF
//==============================================================================================================================
 #ifdef A_HALF
  #ifdef A_HLSL_6_2
   #define AH1 float16_t
   #define AH2 float16_t2
   #define AH3 float16_t3
   #define AH4 float16_t4
//------------------------------------------------------------------------------------------------------------------------------
   #define AW1 uint16_t
   #define AW2 uint16_t2
   #define AW3 uint16_t3
   #define AW4 uint16_t4
//------------------------------------------------------------------------------------------------------------------------------
   #define ASW1 int16_t
   #define ASW2 int16_t2
   #define ASW3 int16_t3
   #define ASW4 int16_t4
  #else
   #define AH1 min16float
   #define AH2 min16float2
   #define AH3 min16float3
   #define AH4 min16float4
//------------------------------------------------------------------------------------------------------------------------------
   #define AW1 min16uint
   #define AW2 min16uint2
   #define AW3 min16uint3
   #define AW4 min16uint4
//------------------------------------------------------------------------------------------------------------------------------
   #define ASW1 min16int
   #define ASW2 min16int2
   #define ASW3 min16int3
   #define ASW4 min16int4
  #endif
//==============================================================================================================================
  // Need to use manual unpack to get optimal execution (don't use packed types in buffers directly).
  // Unpack requires this pattern: https://gpuopen.com/first-steps-implementing-fp16/
  AH2 AH2_AU1_x(AU1 x){AF2 t=f16tof32(AU2(x&0xFFFF,x>>16));return AH2(t);}
  AH4 AH4_AU2_x(AU2 x){return AH4(AH2_AU1_x(x.x),AH2_AU1_x(x.y));}
  AW2 AW2_AU1_x(AU1 x){AU2 t=AU2(x&0xFFFF,x>>16);return AW2(t);}
  AW4 AW4_AU2_x(AU2 x){return AW4(AW2_AU1_x(x.x),AW2_AU1_x(x.y));}
  #define AH2_AU1(x) AH2_AU1_x(AU1(x))
  #define AH4_AU2(x) AH4_AU2_x(AU2(x))
  #define AW2_AU1(x) AW2_AU1_x(AU1(x))
  #define AW4_AU2(x) AW4_AU2_x(AU2(x))
//------------------------------------------------------------------------------------------------------------------------------
  AU1 AU1_AH2_x(AH2 x){return f32tof16(x.x)+(f32tof16(x.y)<<16);}
  AU2 AU2_AH4_x(AH4 x){return AU2(AU1_AH2_x(x.xy),AU1_AH2_x(x.zw));}
  AU1 AU1_AW2_x(AW2 x){return AU1(x.x)+(AU1(x.y)<<16);}
  AU2 AU2_AW4_x(AW4 x){return AU2(AU1_AW2_x(x.xy),AU1_AW2_x(x.zw));}
  #define AU1_AH2(x) AU1_AH2_x(AH2(x))
  #define AU2_AH4(x) AU2_AH4_x(AH4(x))
  #define AU1_AW2(x) AU1_AW2_x(AW2(x))
  #define AU2_AW4(x) AU2_AW4_x(AW4(x))
//==============================================================================================================================
  #if defined(A_HLSL_6_2) && !defined(A_NO_16_BIT_CAST)
   #define AW1_AH1(x) asuint16(x)
   #define AW2_AH2(x) asuint16(x)
   #define AW3_AH3(x) asuint16(x)
   #define AW4_AH4(x) asuint16(x)
  #else
   #define AW1_AH1(a) AW1(f32tof16(AF1(a)))
   #define AW2_AH2(a) AW2(AW1_AH1((a).x),AW1_AH1((a).y))
   #define AW3_AH3(a) AW3(AW1_AH1((a).x),AW1_AH1((a).y),AW1_AH1((a).z))
   #define AW4_AH4(a) AW4(AW1_AH1((a).x),AW1_AH1((a).y),AW1_AH1((a).z),AW1_AH1((a).w))
  #endif
//------------------------------------------------------------------------------------------------------------------------------
  #if defined(A_HLSL_6_2) && !defined(A_NO_16_BIT_CAST)
   #define AH1_AW1(x) asfloat16(x)
   #define AH2_AW2(x) asfloat16(x)
   #define AH3_AW3(x) asfloat16(x)
   #define AH4_AW4(x) asfloat16(x)
  #else
   #define AH1_AW1(a) AH1(f16tof32(AU1(a)))
   #define AH2_AW2(a) AH2(AH1_AW1((a).x),AH1_AW1((a).y))
   #define AH3_AW3(a) AH3(AH1_AW1((a).x),AH1_AW1((a).y),AH1_AW1((a).z))
   #define AH4_AW4(a) AH4(AH1_AW1((a).x),AH1_AW1((a).y),AH1_AW1((a).z),AH1_AW1((a).w))
  #endif
//==============================================================================================================================
  AH1 AH1_x(AH1 a){return AH1(a);}
  AH2 AH2_x(AH1 a){return AH2(a,a);}
  AH3 AH3_x(AH1 a){return AH3(a,a,a);}
  AH4 AH4_x(AH1 a){return AH4(a,a,a,a);}
  #define AH1_(a) AH1_x(AH1(a))
  #define AH2_(a) AH2_x(AH1(a))
  #define AH3_(a) AH3_x(AH1(a))
  #define AH4_(a) AH4_x(AH1(a))
//------------------------------------------------------------------------------------------------------------------------------
  AW1 AW1_x(AW1 a){return AW1(a);}
  AW2 AW2_x(AW1 a){return AW2(a,a);}
  AW3 AW3_x(AW1 a){return AW3(a,a,a);}
  AW4 AW4_x(AW1 a){return AW4(a,a,a,a);}
  #define AW1_(a) AW1_x(AW1(a))
  #define AW2_(a) AW2_x(AW1(a))
  #define AW3_(a) AW3_x(AW1(a))
  #define AW4_(a) AW4_x(AW1(a))
//==============================================================================================================================
  AW1 AAbsSW1(AW1 a){return AW1(abs(ASW1(a)));}
  AW2 AAbsSW2(AW2 a){return AW2(abs(ASW2(a)));}
  AW3 AAbsSW3(AW3 a){return AW3(abs(ASW3(a)));}
  AW4 AAbsSW4(AW4 a){return AW4(abs(ASW4(a)));}
//------------------------------------------------------------------------------------------------------------------------------
  AH1 AClampH1(AH1 x,AH1 n,AH1 m){return max(n,min(x,m));}
  AH2 AClampH2(AH2 x,AH2 n,AH2 m){return max(n,min(x,m));}
  AH3 AClampH3(AH3 x,AH3 n,AH3 m){return max(n,min(x,m));}
  AH4 AClampH4(AH4 x,AH4 n,AH4 m){return max(n,min(x,m));}
//------------------------------------------------------------------------------------------------------------------------------
 // V_FRACT_F16 (note DX frac() is different).
  AH1 AFractH1(AH1 x){return x-floor(x);}
  AH2 AFractH2(AH2 x){return x-floor(x);}
  AH3 AFractH3(AH3 x){return x-floor(x);}
  AH4 AFractH4(AH4 x){return x-floor(x);}
//------------------------------------------------------------------------------------------------------------------------------
  AH1 ALerpH1(AH1 x,AH1 y,AH1 a){return lerp(x,y,a);}
  AH2 ALerpH2(AH2 x,AH2 y,AH2 a){return lerp(x,y,a);}
  AH3 ALerpH3(AH3 x,AH3 y,AH3 a){return lerp(x,y,a);}
  AH4 ALerpH4(AH4 x,AH4 y,AH4 a){return lerp(x,y,a);}
//------------------------------------------------------------------------------------------------------------------------------
  AH1 AMax3H1(AH1 x,AH1 y,AH1 z){return max(x,max(y,z));}
  AH2 AMax3H2(AH2 x,AH2 y,AH2 z){return max(x,max(y,z));}
  AH3 AMax3H3(AH3 x,AH3 y,AH3 z){return max(x,max(y,z));}
  AH4 AMax3H4(AH4 x,AH4 y,AH4 z){return max(x,max(y,z));}
//------------------------------------------------------------------------------------------------------------------------------
  AW1 AMaxSW1(AW1 a,AW1 b){return AW1(max(ASU1(a),ASU1(b)));}
  AW2 AMaxSW2(AW2 a,AW2 b){return AW2(max(ASU2(a),ASU2(b)));}
  AW3 AMaxSW3(AW3 a,AW3 b){return AW3(max(ASU3(a),ASU3(b)));}
  AW4 AMaxSW4(AW4 a,AW4 b){return AW4(max(ASU4(a),ASU4(b)));}
//------------------------------------------------------------------------------------------------------------------------------
  AH1 AMin3H1(AH1 x,AH1 y,AH1 z){return min(x,min(y,z));}
  AH2 AMin3H2(AH2 x,AH2 y,AH2 z){return min(x,min(y,z));}
  AH3 AMin3H3(AH3 x,AH3 y,AH3 z){return min(x,min(y,z));}
  AH4 AMin3H4(AH4 x,AH4 y,AH4 z){return min(x,min(y,z));}
//------------------------------------------------------------------------------------------------------------------------------
  AW1 AMinSW1(AW1 a,AW1 b){return AW1(min(ASU1(a),ASU1(b)));}
  AW2 AMinSW2(AW2 a,AW2 b){return AW2(min(ASU2(a),ASU2(b)));}
  AW3 AMinSW3(AW3 a,AW3 b){return AW3(min(ASU3(a),ASU3(b)));}
  AW4 AMinSW4(AW4 a,AW4 b){return AW4(min(ASU4(a),ASU4(b)));}
//------------------------------------------------------------------------------------------------------------------------------
  AH1 ARcpH1(AH1 x){return rcp(x);}
  AH2 ARcpH2(AH2 x){return rcp(x);}
  AH3 ARcpH3(AH3 x){return rcp(x);}
  AH4 ARcpH4(AH4 x){return rcp(x);}
//------------------------------------------------------------------------------------------------------------------------------
  AH1 ARsqH1(AH1 x){return rsqrt(x);}
  AH2 ARsqH2(AH2 x){return rsqrt(x);}
  AH3 ARsqH3(AH3 x){return rsqrt(x);}
  AH4 ARsqH4(AH4 x){return rsqrt(x);}
//------------------------------------------------------------------------------------------------------------------------------
  AH1 ASatH1(AH1 x){return saturate(x);}
  AH2 ASatH2(AH2 x){return saturate(x);}
  AH3 ASatH3(AH3 x){return saturate(x);}
  AH4 ASatH4(AH4 x){return saturate(x);}
//------------------------------------------------------------------------------------------------------------------------------
  AW1 AShrSW1(AW1 a,AW1 b){return AW1(ASW1(a)>>ASW1(b));}
  AW2 AShrSW2(AW2 a,AW2 b){return AW2(ASW2(a)>>ASW2(b));}
  AW3 AShrSW3(AW3 a,AW3 b){return AW3(ASW3(a)>>ASW3(b));}
  AW4 AShrSW4(AW4 a,AW4 b){return AW4(ASW4(a)>>ASW4(b));}
 #endif
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//                                                         HLSL DOUBLE
//==============================================================================================================================
 #ifdef A_DUBL
  #ifdef A_HLSL_6_2
   #define AD1 float64_t
   #define AD2 float64_t2
   #define AD3 float64_t3
   #define AD4 float64_t4
  #else
   #define AD1 double
   #define AD2 double2
   #define AD3 double3
   #define AD4 double4
  #endif
//------------------------------------------------------------------------------------------------------------------------------
  AD1 AD1_x(AD1 a){return AD1(a);}
  AD2 AD2_x(AD1 a){return AD2(a,a);}
  AD3 AD3_x(AD1 a){return AD3(a,a,a);}
  AD4 AD4_x(AD1 a){return AD4(a,a,a,a);}
  #define AD1_(a) AD1_x(AD1(a))
  #define AD2_(a) AD2_x(AD1(a))
  #define AD3_(a) AD3_x(AD1(a))
  #define AD4_(a) AD4_x(AD1(a))
//==============================================================================================================================
  AD1 AFractD1(AD1 a){return a-floor(a);}
  AD2 AFractD2(AD2 a){return a-floor(a);}
  AD3 AFractD3(AD3 a){return a-floor(a);}
  AD4 AFractD4(AD4 a){return a-floor(a);}
//------------------------------------------------------------------------------------------------------------------------------
  AD1 ALerpD1(AD1 x,AD1 y,AD1 a){return lerp(x,y,a);}
  AD2 ALerpD2(AD2 x,AD2 y,AD2 a){return lerp(x,y,a);}
  AD3 ALerpD3(AD3 x,AD3 y,AD3 a){return lerp(x,y,a);}
  AD4 ALerpD4(AD4 x,AD4 y,AD4 a){return lerp(x,y,a);}
//------------------------------------------------------------------------------------------------------------------------------
  AD1 ARcpD1(AD1 x){return rcp(x);}
  AD2 ARcpD2(AD2 x){return rcp(x);}
  AD3 ARcpD3(AD3 x){return rcp(x);}
  AD4 ARcpD4(AD4 x){return rcp(x);}
//------------------------------------------------------------------------------------------------------------------------------
  AD1 ARsqD1(AD1 x){return rsqrt(x);}
  AD2 ARsqD2(AD2 x){return rsqrt(x);}
  AD3 ARsqD3(AD3 x){return rsqrt(x);}
  AD4 ARsqD4(AD4 x){return rsqrt(x);}
//------------------------------------------------------------------------------------------------------------------------------
  AD1 ASatD1(AD1 x){return saturate(x);}
  AD2 ASatD2(AD2 x){return saturate(x);}
  AD3 ASatD3(AD3 x){return saturate(x);}
  AD4 ASatD4(AD4 x){return saturate(x);}
 #endif
//==============================================================================================================================
//                                                         HLSL WAVE
//==============================================================================================================================
 #ifdef A_WAVE
  // Where 'x' must be a compile time literal.
  AF1 AWaveXorF1(AF1 v,AU1 x){return WaveReadLaneAt(v,WaveGetLaneIndex()^x);}
  AF2 AWaveXorF2(AF2 v,AU1 x){return WaveReadLaneAt(v,WaveGetLaneIndex()^x);}
  AF3 AWaveXorF3(AF3 v,AU1 x){return WaveReadLaneAt(v,WaveGetLaneIndex()^x);}
  AF4 AWaveXorF4(AF4 v,AU1 x){return WaveReadLaneAt(v,WaveGetLaneIndex()^x);}
  AU1 AWaveXorU1(AU1 v,AU1 x){return WaveReadLaneAt(v,WaveGetLaneIndex()^x);}
  AU2 AWaveXorU1(AU2 v,AU1 x){return WaveReadLaneAt(v,WaveGetLaneIndex()^x);}
  AU3 AWaveXorU1(AU3 v,AU1 x){return WaveReadLaneAt(v,WaveGetLaneIndex()^x);}
  AU4 AWaveXorU1(AU4 v,AU1 x){return WaveReadLaneAt(v,WaveGetLaneIndex()^x);}
//------------------------------------------------------------------------------------------------------------------------------
  #ifdef A_HALF
   AH2 AWaveXorH2(AH2 v,AU1 x){return AH2_AU1(WaveReadLaneAt(AU1_AH2(v),WaveGetLaneIndex()^x));}
   AH4 AWaveXorH4(AH4 v,AU1 x){return AH4_AU2(WaveReadLaneAt(AU2_AH4(v),WaveGetLaneIndex()^x));}
   AW2 AWaveXorW2(AW2 v,AU1 x){return AW2_AU1(WaveReadLaneAt(AU1_AW2(v),WaveGetLaneIndex()^x));}
   AW4 AWaveXorW4(AW4 v,AU1 x){return AW4_AU1(WaveReadLaneAt(AU1_AW4(v),WaveGetLaneIndex()^x));}
  #endif
 #endif
//==============================================================================================================================
#endif
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//
//
//                                                          GPU COMMON
//
//
//==============================================================================================================================
#ifdef A_GPU
 // Negative and positive infinity.
 #define A_INFP_F AF1_AU1(0x7f800000u)
 #define A_INFN_F AF1_AU1(0xff800000u)
//------------------------------------------------------------------------------------------------------------------------------
 // Copy sign from 's' to positive 'd'.
 AF1 ACpySgnF1(AF1 d,AF1 s){return AF1_AU1(AU1_AF1(d)|(AU1_AF1(s)&AU1_(0x80000000u)));}
 AF2 ACpySgnF2(AF2 d,AF2 s){return AF2_AU2(AU2_AF2(d)|(AU2_AF2(s)&AU2_(0x80000000u)));}
 AF3 ACpySgnF3(AF3 d,AF3 s){return AF3_AU3(AU3_AF3(d)|(AU3_AF3(s)&AU3_(0x80000000u)));}
 AF4 ACpySgnF4(AF4 d,AF4 s){return AF4_AU4(AU4_AF4(d)|(AU4_AF4(s)&AU4_(0x80000000u)));}
//------------------------------------------------------------------------------------------------------------------------------
 // Single operation to return (useful to create a mask to use in lerp for branch free logic),
 //  m=NaN := 0
 //  m>=0  := 0
 //  m<0   := 1
 // Uses the following useful floating point logic,
 //  saturate(+a*(-INF)==-INF) := 0
 //  saturate( 0*(-INF)== NaN) := 0
 //  saturate(-a*(-INF)==+INF) := 1
 AF1 ASignedF1(AF1 m){return ASatF1(m*AF1_(A_INFN_F));}
 AF2 ASignedF2(AF2 m){return ASatF2(m*AF2_(A_INFN_F));}
 AF3 ASignedF3(AF3 m){return ASatF3(m*AF3_(A_INFN_F));}
 AF4 ASignedF4(AF4 m){return ASatF4(m*AF4_(A_INFN_F));}
//------------------------------------------------------------------------------------------------------------------------------
 AF1 AGtZeroF1(AF1 m){return ASatF1(m*AF1_(A_INFP_F));}
 AF2 AGtZeroF2(AF2 m){return ASatF2(m*AF2_(A_INFP_F));}
 AF3 AGtZeroF3(AF3 m){return ASatF3(m*AF3_(A_INFP_F));}
 AF4 AGtZeroF4(AF4 m){return ASatF4(m*AF4_(A_INFP_F));}
//==============================================================================================================================
 #ifdef A_HALF
  #ifdef A_HLSL_6_2
   #define A_INFP_H AH1_AW1((uint16_t)0x7c00u)
   #define A_INFN_H AH1_AW1((uint16_t)0xfc00u)
  #else
   #define A_INFP_H AH1_AW1(0x7c00u)
   #define A_INFN_H AH1_AW1(0xfc00u)
  #endif

//------------------------------------------------------------------------------------------------------------------------------
  AH1 ACpySgnH1(AH1 d,AH1 s){return AH1_AW1(AW1_AH1(d)|(AW1_AH1(s)&AW1_(0x8000u)));}
  AH2 ACpySgnH2(AH2 d,AH2 s){return AH2_AW2(AW2_AH2(d)|(AW2_AH2(s)&AW2_(0x8000u)));}
  AH3 ACpySgnH3(AH3 d,AH3 s){return AH3_AW3(AW3_AH3(d)|(AW3_AH3(s)&AW3_(0x8000u)));}
  AH4 ACpySgnH4(AH4 d,AH4 s){return AH4_AW4(AW4_AH4(d)|(AW4_AH4(s)&AW4_(0x8000u)));}
//------------------------------------------------------------------------------------------------------------------------------
  AH1 ASignedH1(AH1 m){return ASatH1(m*AH1_(A_INFN_H));}
  AH2 ASignedH2(AH2 m){return ASatH2(m*AH2_(A_INFN_H));}
  AH3 ASignedH3(AH3 m){return ASatH3(m*AH3_(A_INFN_H));}
  AH4 ASignedH4(AH4 m){return ASatH4(m*AH4_(A_INFN_H));}
//------------------------------------------------------------------------------------------------------------------------------
  AH1 AGtZeroH1(AH1 m){return ASatH1(m*AH1_(A_INFP_H));}
  AH2 AGtZeroH2(AH2 m){return ASatH2(m*AH2_(A_INFP_H));}
  AH3 AGtZeroH3(AH3 m){return ASatH3(m*AH3_(A_INFP_H));}
  AH4 AGtZeroH4(AH4 m){return ASatH4(m*AH4_(A_INFP_H));}
 #endif
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//                                                [FIS] FLOAT INTEGER SORTABLE
//------------------------------------------------------------------------------------------------------------------------------
// Float to integer sortable.
//  - If sign bit=0, flip the sign bit (positives).
//  - If sign bit=1, flip all bits     (negatives).
// Integer sortable to float.
//  - If sign bit=1, flip the sign bit (positives).
//  - If sign bit=0, flip all bits     (negatives).
// Has nice side effects.
//  - Larger integers are more positive values.
//  - Float zero is mapped to center of integers (so clear to integer zero is a nice default for atomic max usage).
// Burns 3 ops for conversion {shift,or,xor}.
//==============================================================================================================================
 AU1 AFisToU1(AU1 x){return x^(( AShrSU1(x,AU1_(31)))|AU1_(0x80000000));}
 AU1 AFisFromU1(AU1 x){return x^((~AShrSU1(x,AU1_(31)))|AU1_(0x80000000));}
//------------------------------------------------------------------------------------------------------------------------------
 // Just adjust high 16-bit value (useful when upper part of 32-bit word is a 16-bit float value).
 AU1 AFisToHiU1(AU1 x){return x^(( AShrSU1(x,AU1_(15)))|AU1_(0x80000000));}
 AU1 AFisFromHiU1(AU1 x){return x^((~AShrSU1(x,AU1_(15)))|AU1_(0x80000000));}
//------------------------------------------------------------------------------------------------------------------------------
 #ifdef A_HALF
  AW1 AFisToW1(AW1 x){return x^(( AShrSW1(x,AW1_(15)))|AW1_(0x8000));}
  AW1 AFisFromW1(AW1 x){return x^((~AShrSW1(x,AW1_(15)))|AW1_(0x8000));}
//------------------------------------------------------------------------------------------------------------------------------
  AW2 AFisToW2(AW2 x){return x^(( AShrSW2(x,AW2_(15)))|AW2_(0x8000));}
  AW2 AFisFromW2(AW2 x){return x^((~AShrSW2(x,AW2_(15)))|AW2_(0x8000));}
 #endif
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//                                                      [PERM] V_PERM_B32
//------------------------------------------------------------------------------------------------------------------------------
// Support for V_PERM_B32 started in the 3rd generation of GCN.
//------------------------------------------------------------------------------------------------------------------------------
// yyyyxxxx - The 'i' input.
// 76543210
// ========
// HGFEDCBA - Naming on permutation.
//------------------------------------------------------------------------------------------------------------------------------
// TODO
// ====
//  - Make sure compiler optimizes this.
//==============================================================================================================================
 #ifdef A_HALF
  AU1 APerm0E0A(AU2 i){return((i.x    )&0xffu)|((i.y<<16)&0xff0000u);}
  AU1 APerm0F0B(AU2 i){return((i.x>> 8)&0xffu)|((i.y<< 8)&0xff0000u);}
  AU1 APerm0G0C(AU2 i){return((i.x>>16)&0xffu)|((i.y    )&0xff0000u);}
  AU1 APerm0H0D(AU2 i){return((i.x>>24)&0xffu)|((i.y>> 8)&0xff0000u);}
//------------------------------------------------------------------------------------------------------------------------------
  AU1 APermHGFA(AU2 i){return((i.x    )&0x000000ffu)|(i.y&0xffffff00u);}
  AU1 APermHGFC(AU2 i){return((i.x>>16)&0x000000ffu)|(i.y&0xffffff00u);}
  AU1 APermHGAE(AU2 i){return((i.x<< 8)&0x0000ff00u)|(i.y&0xffff00ffu);}
  AU1 APermHGCE(AU2 i){return((i.x>> 8)&0x0000ff00u)|(i.y&0xffff00ffu);}
  AU1 APermHAFE(AU2 i){return((i.x<<16)&0x00ff0000u)|(i.y&0xff00ffffu);}
  AU1 APermHCFE(AU2 i){return((i.x    )&0x00ff0000u)|(i.y&0xff00ffffu);}
  AU1 APermAGFE(AU2 i){return((i.x<<24)&0xff000000u)|(i.y&0x00ffffffu);}
  AU1 APermCGFE(AU2 i){return((i.x<< 8)&0xff000000u)|(i.y&0x00ffffffu);}
//------------------------------------------------------------------------------------------------------------------------------
  AU1 APermGCEA(AU2 i){return((i.x)&0x00ff00ffu)|((i.y<<8)&0xff00ff00u);}
  AU1 APermGECA(AU2 i){return(((i.x)&0xffu)|((i.x>>8)&0xff00u)|((i.y<<16)&0xff0000u)|((i.y<<8)&0xff000000u));}
 #endif
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//                                               [BUC] BYTE UNSIGNED CONVERSION
//------------------------------------------------------------------------------------------------------------------------------
// Designed to use the optimal conversion, enables the scaling to possibly be factored into other computation.
// Works on a range of {0 to A_BUC_<32,16>}, for <32-bit, and 16-bit> respectively.
//------------------------------------------------------------------------------------------------------------------------------
// OPCODE NOTES
// ============
// GCN does not do UNORM or SNORM for bytes in opcodes.
//  - V_CVT_F32_UBYTE{0,1,2,3} - Unsigned byte to float.
//  - V_CVT_PKACC_U8_F32 - Float to unsigned byte (does bit-field insert into 32-bit integer).
// V_PERM_B32 does byte packing with ability to zero fill bytes as well.
//  - Can pull out byte values from two sources, and zero fill upper 8-bits of packed hi and lo.
//------------------------------------------------------------------------------------------------------------------------------
// BYTE : FLOAT - ABuc{0,1,2,3}{To,From}U1() - Designed for V_CVT_F32_UBYTE* and V_CVT_PKACCUM_U8_F32 ops.
// ====   =====
//    0 : 0
//    1 : 1
//     ...
//  255 : 255
//      : 256 (just outside the encoding range)
//------------------------------------------------------------------------------------------------------------------------------
// BYTE : FLOAT - ABuc{0,1,2,3}{To,From}U2() - Designed for 16-bit denormal tricks and V_PERM_B32.
// ====   =====
//    0 : 0
//    1 : 1/512
//    2 : 1/256
//     ...
//   64 : 1/8
//  128 : 1/4
//  255 : 255/512
//      : 1/2 (just outside the encoding range)
//------------------------------------------------------------------------------------------------------------------------------
// OPTIMAL IMPLEMENTATIONS ON AMD ARCHITECTURES
// ============================================
// r=ABuc0FromU1(i)
//   V_CVT_F32_UBYTE0 r,i
// --------------------------------------------
// r=ABuc0ToU1(d,i)
//   V_CVT_PKACCUM_U8_F32 r,i,0,d
// --------------------------------------------
// d=ABuc0FromU2(i)
//   Where 'k0' is an SGPR with 0x0E0A
//   Where 'k1' is an SGPR with {32768.0} packed into the lower 16-bits
//   V_PERM_B32 d,i.x,i.y,k0
//   V_PK_FMA_F16 d,d,k1.x,0
// --------------------------------------------
// r=ABuc0ToU2(d,i)
//   Where 'k0' is an SGPR with {1.0/32768.0} packed into the lower 16-bits
//   Where 'k1' is an SGPR with 0x????
//   Where 'k2' is an SGPR with 0x????
//   V_PK_FMA_F16 i,i,k0.x,0
//   V_PERM_B32 r.x,i,i,k1
//   V_PERM_B32 r.y,i,i,k2
//==============================================================================================================================
 // Peak range for 32-bit and 16-bit operations.
 #define A_BUC_32 (255.0)
 #define A_BUC_16 (255.0/512.0)
//==============================================================================================================================
 #if 1
  // Designed to be one V_CVT_PKACCUM_U8_F32.
  // The extra min is required to pattern match to V_CVT_PKACCUM_U8_F32.
  AU1 ABuc0ToU1(AU1 d,AF1 i){return (d&0xffffff00u)|((min(AU1(i),255u)    )&(0x000000ffu));}
  AU1 ABuc1ToU1(AU1 d,AF1 i){return (d&0xffff00ffu)|((min(AU1(i),255u)<< 8)&(0x0000ff00u));}
  AU1 ABuc2ToU1(AU1 d,AF1 i){return (d&0xff00ffffu)|((min(AU1(i),255u)<<16)&(0x00ff0000u));}
  AU1 ABuc3ToU1(AU1 d,AF1 i){return (d&0x00ffffffu)|((min(AU1(i),255u)<<24)&(0xff000000u));}
//------------------------------------------------------------------------------------------------------------------------------
  // Designed to be one V_CVT_F32_UBYTE*.
  AF1 ABuc0FromU1(AU1 i){return AF1((i    )&255u);}
  AF1 ABuc1FromU1(AU1 i){return AF1((i>> 8)&255u);}
  AF1 ABuc2FromU1(AU1 i){return AF1((i>>16)&255u);}
  AF1 ABuc3FromU1(AU1 i){return AF1((i>>24)&255u);}
 #endif
//==============================================================================================================================
 #ifdef A_HALF
  // Takes {x0,x1} and {y0,y1} and builds {{x0,y0},{x1,y1}}.
  AW2 ABuc01ToW2(AH2 x,AH2 y){x*=AH2_(1.0/32768.0);y*=AH2_(1.0/32768.0);
   return AW2_AU1(APermGCEA(AU2(AU1_AW2(AW2_AH2(x)),AU1_AW2(AW2_AH2(y)))));}
//------------------------------------------------------------------------------------------------------------------------------
  // Designed for 3 ops to do SOA to AOS and conversion.
  AU2 ABuc0ToU2(AU2 d,AH2 i){AU1 b=AU1_AW2(AW2_AH2(i*AH2_(1.0/32768.0)));
   return AU2(APermHGFA(AU2(d.x,b)),APermHGFC(AU2(d.y,b)));}
  AU2 ABuc1ToU2(AU2 d,AH2 i){AU1 b=AU1_AW2(AW2_AH2(i*AH2_(1.0/32768.0)));
   return AU2(APermHGAE(AU2(d.x,b)),APermHGCE(AU2(d.y,b)));}
  AU2 ABuc2ToU2(AU2 d,AH2 i){AU1 b=AU1_AW2(AW2_AH2(i*AH2_(1.0/32768.0)));
   return AU2(APermHAFE(AU2(d.x,b)),APermHCFE(AU2(d.y,b)));}
  AU2 ABuc3ToU2(AU2 d,AH2 i){AU1 b=AU1_AW2(AW2_AH2(i*AH2_(1.0/32768.0)));
   return AU2(APermAGFE(AU2(d.x,b)),APermCGFE(AU2(d.y,b)));}
//------------------------------------------------------------------------------------------------------------------------------
  // Designed for 2 ops to do both AOS to SOA, and conversion.
  AH2 ABuc0FromU2(AU2 i){return AH2_AW2(AW2_AU1(APerm0E0A(i)))*AH2_(32768.0);}
  AH2 ABuc1FromU2(AU2 i){return AH2_AW2(AW2_AU1(APerm0F0B(i)))*AH2_(32768.0);}
  AH2 ABuc2FromU2(AU2 i){return AH2_AW2(AW2_AU1(APerm0G0C(i)))*AH2_(32768.0);}
  AH2 ABuc3FromU2(AU2 i){return AH2_AW2(AW2_AU1(APerm0H0D(i)))*AH2_(32768.0);}
 #endif
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//                                                 [BSC] BYTE SIGNED CONVERSION
//------------------------------------------------------------------------------------------------------------------------------
// Similar to [BUC].
// Works on a range of {-/+ A_BSC_<32,16>}, for <32-bit, and 16-bit> respectively.
//------------------------------------------------------------------------------------------------------------------------------
// ENCODING (without zero-based encoding)
// ========
//   0 = unused (can be used to mean something else)
//   1 = lowest value
// 128 = exact zero center (zero based encoding
// 255 = highest value
//------------------------------------------------------------------------------------------------------------------------------
// Zero-based [Zb] flips the MSB bit of the byte (making 128 "exact zero" actually zero).
// This is useful if there is a desire for cleared values to decode as zero.
//------------------------------------------------------------------------------------------------------------------------------
// BYTE : FLOAT - ABsc{0,1,2,3}{To,From}U2() - Designed for 16-bit denormal tricks and V_PERM_B32.
// ====   =====
//    0 : -127/512 (unused)
//    1 : -126/512
//    2 : -125/512
//     ...
//  128 : 0
//     ...
//  255 : 127/512
//      : 1/4 (just outside the encoding range)
//==============================================================================================================================
 // Peak range for 32-bit and 16-bit operations.
 #define A_BSC_32 (127.0)
 #define A_BSC_16 (127.0/512.0)
//==============================================================================================================================
 #if 1
  AU1 ABsc0ToU1(AU1 d,AF1 i){return (d&0xffffff00u)|((min(AU1(i+128.0),255u)    )&(0x000000ffu));}
  AU1 ABsc1ToU1(AU1 d,AF1 i){return (d&0xffff00ffu)|((min(AU1(i+128.0),255u)<< 8)&(0x0000ff00u));}
  AU1 ABsc2ToU1(AU1 d,AF1 i){return (d&0xff00ffffu)|((min(AU1(i+128.0),255u)<<16)&(0x00ff0000u));}
  AU1 ABsc3ToU1(AU1 d,AF1 i){return (d&0x00ffffffu)|((min(AU1(i+128.0),255u)<<24)&(0xff000000u));}
//------------------------------------------------------------------------------------------------------------------------------
  AU1 ABsc0ToZbU1(AU1 d,AF1 i){return ((d&0xffffff00u)|((min(AU1(trunc(i)+128.0),255u)    )&(0x000000ffu)))^0x00000080u;}
  AU1 ABsc1ToZbU1(AU1 d,AF1 i){return ((d&0xffff00ffu)|((min(AU1(trunc(i)+128.0),255u)<< 8)&(0x0000ff00u)))^0x00008000u;}
  AU1 ABsc2ToZbU1(AU1 d,AF1 i){return ((d&0xff00ffffu)|((min(AU1(trunc(i)+128.0),255u)<<16)&(0x00ff0000u)))^0x00800000u;}
  AU1 ABsc3ToZbU1(AU1 d,AF1 i){return ((d&0x00ffffffu)|((min(AU1(trunc(i)+128.0),255u)<<24)&(0xff000000u)))^0x80000000u;}
//------------------------------------------------------------------------------------------------------------------------------
  AF1 ABsc0FromU1(AU1 i){return AF1((i    )&255u)-128.0;}
  AF1 ABsc1FromU1(AU1 i){return AF1((i>> 8)&255u)-128.0;}
  AF1 ABsc2FromU1(AU1 i){return AF1((i>>16)&255u)-128.0;}
  AF1 ABsc3FromU1(AU1 i){return AF1((i>>24)&255u)-128.0;}
//------------------------------------------------------------------------------------------------------------------------------
  AF1 ABsc0FromZbU1(AU1 i){return AF1(((i    )&255u)^0x80u)-128.0;}
  AF1 ABsc1FromZbU1(AU1 i){return AF1(((i>> 8)&255u)^0x80u)-128.0;}
  AF1 ABsc2FromZbU1(AU1 i){return AF1(((i>>16)&255u)^0x80u)-128.0;}
  AF1 ABsc3FromZbU1(AU1 i){return AF1(((i>>24)&255u)^0x80u)-128.0;}
 #endif
//==============================================================================================================================
 #ifdef A_HALF
  // Takes {x0,x1} and {y0,y1} and builds {{x0,y0},{x1,y1}}.
  AW2 ABsc01ToW2(AH2 x,AH2 y){x=x*AH2_(1.0/32768.0)+AH2_(0.25/32768.0);y=y*AH2_(1.0/32768.0)+AH2_(0.25/32768.0);
   return AW2_AU1(APermGCEA(AU2(AU1_AW2(AW2_AH2(x)),AU1_AW2(AW2_AH2(y)))));}
//------------------------------------------------------------------------------------------------------------------------------
  AU2 ABsc0ToU2(AU2 d,AH2 i){AU1 b=AU1_AW2(AW2_AH2(i*AH2_(1.0/32768.0)+AH2_(0.25/32768.0)));
   return AU2(APermHGFA(AU2(d.x,b)),APermHGFC(AU2(d.y,b)));}
  AU2 ABsc1ToU2(AU2 d,AH2 i){AU1 b=AU1_AW2(AW2_AH2(i*AH2_(1.0/32768.0)+AH2_(0.25/32768.0)));
   return AU2(APermHGAE(AU2(d.x,b)),APermHGCE(AU2(d.y,b)));}
  AU2 ABsc2ToU2(AU2 d,AH2 i){AU1 b=AU1_AW2(AW2_AH2(i*AH2_(1.0/32768.0)+AH2_(0.25/32768.0)));
   return AU2(APermHAFE(AU2(d.x,b)),APermHCFE(AU2(d.y,b)));}
  AU2 ABsc3ToU2(AU2 d,AH2 i){AU1 b=AU1_AW2(AW2_AH2(i*AH2_(1.0/32768.0)+AH2_(0.25/32768.0)));
   return AU2(APermAGFE(AU2(d.x,b)),APermCGFE(AU2(d.y,b)));}
//------------------------------------------------------------------------------------------------------------------------------
  AU2 ABsc0ToZbU2(AU2 d,AH2 i){AU1 b=AU1_AW2(AW2_AH2(i*AH2_(1.0/32768.0)+AH2_(0.25/32768.0)))^0x00800080u;
   return AU2(APermHGFA(AU2(d.x,b)),APermHGFC(AU2(d.y,b)));}
  AU2 ABsc1ToZbU2(AU2 d,AH2 i){AU1 b=AU1_AW2(AW2_AH2(i*AH2_(1.0/32768.0)+AH2_(0.25/32768.0)))^0x00800080u;
   return AU2(APermHGAE(AU2(d.x,b)),APermHGCE(AU2(d.y,b)));}
  AU2 ABsc2ToZbU2(AU2 d,AH2 i){AU1 b=AU1_AW2(AW2_AH2(i*AH2_(1.0/32768.0)+AH2_(0.25/32768.0)))^0x00800080u;
   return AU2(APermHAFE(AU2(d.x,b)),APermHCFE(AU2(d.y,b)));}
  AU2 ABsc3ToZbU2(AU2 d,AH2 i){AU1 b=AU1_AW2(AW2_AH2(i*AH2_(1.0/32768.0)+AH2_(0.25/32768.0)))^0x00800080u;
   return AU2(APermAGFE(AU2(d.x,b)),APermCGFE(AU2(d.y,b)));}
//------------------------------------------------------------------------------------------------------------------------------
  AH2 ABsc0FromU2(AU2 i){return AH2_AW2(AW2_AU1(APerm0E0A(i)))*AH2_(32768.0)-AH2_(0.25);}
  AH2 ABsc1FromU2(AU2 i){return AH2_AW2(AW2_AU1(APerm0F0B(i)))*AH2_(32768.0)-AH2_(0.25);}
  AH2 ABsc2FromU2(AU2 i){return AH2_AW2(AW2_AU1(APerm0G0C(i)))*AH2_(32768.0)-AH2_(0.25);}
  AH2 ABsc3FromU2(AU2 i){return AH2_AW2(AW2_AU1(APerm0H0D(i)))*AH2_(32768.0)-AH2_(0.25);}
//------------------------------------------------------------------------------------------------------------------------------
  AH2 ABsc0FromZbU2(AU2 i){return AH2_AW2(AW2_AU1(APerm0E0A(i)^0x00800080u))*AH2_(32768.0)-AH2_(0.25);}
  AH2 ABsc1FromZbU2(AU2 i){return AH2_AW2(AW2_AU1(APerm0F0B(i)^0x00800080u))*AH2_(32768.0)-AH2_(0.25);}
  AH2 ABsc2FromZbU2(AU2 i){return AH2_AW2(AW2_AU1(APerm0G0C(i)^0x00800080u))*AH2_(32768.0)-AH2_(0.25);}
  AH2 ABsc3FromZbU2(AU2 i){return AH2_AW2(AW2_AU1(APerm0H0D(i)^0x00800080u))*AH2_(32768.0)-AH2_(0.25);}
 #endif
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//                                                     HALF APPROXIMATIONS
//------------------------------------------------------------------------------------------------------------------------------
// These support only positive inputs.
// Did not see value yet in specialization for range.
// Using quick testing, ended up mostly getting the same "best" approximation for various ranges.
// With hardware that can co-execute transcendentals, the value in approximations could be less than expected.
// However from a latency perspective, if execution of a transcendental is 4 clk, with no packed support, -> 8 clk total.
// And co-execution would require a compiler interleaving a lot of independent work for packed usage.
//------------------------------------------------------------------------------------------------------------------------------
// The one Newton Raphson iteration form of rsq() was skipped (requires 6 ops total).
// Same with sqrt(), as this could be x*rsq() (7 ops).
//==============================================================================================================================
 #ifdef A_HALF
  // Minimize squared error across full positive range, 2 ops.
  // The 0x1de2 based approximation maps {0 to 1} input maps to < 1 output.
  AH1 APrxLoSqrtH1(AH1 a){return AH1_AW1((AW1_AH1(a)>>AW1_(1))+AW1_(0x1de2));}
  AH2 APrxLoSqrtH2(AH2 a){return AH2_AW2((AW2_AH2(a)>>AW2_(1))+AW2_(0x1de2));}
  AH3 APrxLoSqrtH3(AH3 a){return AH3_AW3((AW3_AH3(a)>>AW3_(1))+AW3_(0x1de2));}
  AH4 APrxLoSqrtH4(AH4 a){return AH4_AW4((AW4_AH4(a)>>AW4_(1))+AW4_(0x1de2));}
//------------------------------------------------------------------------------------------------------------------------------
  // Lower precision estimation, 1 op.
  // Minimize squared error across {smallest normal to 16384.0}.
  AH1 APrxLoRcpH1(AH1 a){return AH1_AW1(AW1_(0x7784)-AW1_AH1(a));}
  AH2 APrxLoRcpH2(AH2 a){return AH2_AW2(AW2_(0x7784)-AW2_AH2(a));}
  AH3 APrxLoRcpH3(AH3 a){return AH3_AW3(AW3_(0x7784)-AW3_AH3(a));}
  AH4 APrxLoRcpH4(AH4 a){return AH4_AW4(AW4_(0x7784)-AW4_AH4(a));}
//------------------------------------------------------------------------------------------------------------------------------
  // Medium precision estimation, one Newton Raphson iteration, 3 ops.
  AH1 APrxMedRcpH1(AH1 a){AH1 b=AH1_AW1(AW1_(0x778d)-AW1_AH1(a));return b*(-b*a+AH1_(2.0));}
  AH2 APrxMedRcpH2(AH2 a){AH2 b=AH2_AW2(AW2_(0x778d)-AW2_AH2(a));return b*(-b*a+AH2_(2.0));}
  AH3 APrxMedRcpH3(AH3 a){AH3 b=AH3_AW3(AW3_(0x778d)-AW3_AH3(a));return b*(-b*a+AH3_(2.0));}
  AH4 APrxMedRcpH4(AH4 a){AH4 b=AH4_AW4(AW4_(0x778d)-AW4_AH4(a));return b*(-b*a+AH4_(2.0));}
//------------------------------------------------------------------------------------------------------------------------------
  // Minimize squared error across {smallest normal to 16384.0}, 2 ops.
  AH1 APrxLoRsqH1(AH1 a){return AH1_AW1(AW1_(0x59a3)-(AW1_AH1(a)>>AW1_(1)));}
  AH2 APrxLoRsqH2(AH2 a){return AH2_AW2(AW2_(0x59a3)-(AW2_AH2(a)>>AW2_(1)));}
  AH3 APrxLoRsqH3(AH3 a){return AH3_AW3(AW3_(0x59a3)-(AW3_AH3(a)>>AW3_(1)));}
  AH4 APrxLoRsqH4(AH4 a){return AH4_AW4(AW4_(0x59a3)-(AW4_AH4(a)>>AW4_(1)));}
 #endif
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//                                                    FLOAT APPROXIMATIONS
//------------------------------------------------------------------------------------------------------------------------------
// Michal Drobot has an excellent presentation on these: "Low Level Optimizations For GCN",
//  - Idea dates back to SGI, then to Quake 3, etc.
//  - https://michaldrobot.files.wordpress.com/2014/05/gcn_alu_opt_digitaldragons2014.pdf
//     - sqrt(x)=rsqrt(x)*x
//     - rcp(x)=rsqrt(x)*rsqrt(x) for positive x
//  - https://github.com/michaldrobot/ShaderFastLibs/blob/master/ShaderFastMathLib.h
//------------------------------------------------------------------------------------------------------------------------------
// These below are from perhaps less complete searching for optimal.
// Used FP16 normal range for testing with +4096 32-bit step size for sampling error.
// So these match up well with the half approximations.
//==============================================================================================================================
 AF1 APrxLoSqrtF1(AF1 a){return AF1_AU1((AU1_AF1(a)>>AU1_(1))+AU1_(0x1fbc4639));}
 AF1 APrxLoRcpF1(AF1 a){return AF1_AU1(AU1_(0x7ef07ebb)-AU1_AF1(a));}
 AF1 APrxMedRcpF1(AF1 a){AF1 b=AF1_AU1(AU1_(0x7ef19fff)-AU1_AF1(a));return b*(-b*a+AF1_(2.0));}
 AF1 APrxLoRsqF1(AF1 a){return AF1_AU1(AU1_(0x5f347d74)-(AU1_AF1(a)>>AU1_(1)));}
//------------------------------------------------------------------------------------------------------------------------------
 AF2 APrxLoSqrtF2(AF2 a){return AF2_AU2((AU2_AF2(a)>>AU2_(1))+AU2_(0x1fbc4639));}
 AF2 APrxLoRcpF2(AF2 a){return AF2_AU2(AU2_(0x7ef07ebb)-AU2_AF2(a));}
 AF2 APrxMedRcpF2(AF2 a){AF2 b=AF2_AU2(AU2_(0x7ef19fff)-AU2_AF2(a));return b*(-b*a+AF2_(2.0));}
 AF2 APrxLoRsqF2(AF2 a){return AF2_AU2(AU2_(0x5f347d74)-(AU2_AF2(a)>>AU2_(1)));}
//------------------------------------------------------------------------------------------------------------------------------
 AF3 APrxLoSqrtF3(AF3 a){return AF3_AU3((AU3_AF3(a)>>AU3_(1))+AU3_(0x1fbc4639));}
 AF3 APrxLoRcpF3(AF3 a){return AF3_AU3(AU3_(0x7ef07ebb)-AU3_AF3(a));}
 AF3 APrxMedRcpF3(AF3 a){AF3 b=AF3_AU3(AU3_(0x7ef19fff)-AU3_AF3(a));return b*(-b*a+AF3_(2.0));}
 AF3 APrxLoRsqF3(AF3 a){return AF3_AU3(AU3_(0x5f347d74)-(AU3_AF3(a)>>AU3_(1)));}
//------------------------------------------------------------------------------------------------------------------------------
 AF4 APrxLoSqrtF4(AF4 a){return AF4_AU4((AU4_AF4(a)>>AU4_(1))+AU4_(0x1fbc4639));}
 AF4 APrxLoRcpF4(AF4 a){return AF4_AU4(AU4_(0x7ef07ebb)-AU4_AF4(a));}
 AF4 APrxMedRcpF4(AF4 a){AF4 b=AF4_AU4(AU4_(0x7ef19fff)-AU4_AF4(a));return b*(-b*a+AF4_(2.0));}
 AF4 APrxLoRsqF4(AF4 a){return AF4_AU4(AU4_(0x5f347d74)-(AU4_AF4(a)>>AU4_(1)));}
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//                                                    PQ APPROXIMATIONS
//------------------------------------------------------------------------------------------------------------------------------
// PQ is very close to x^(1/8). The functions below Use the fast float approximation method to do
// PQ<~>Gamma2 (4th power and fast 4th root) and PQ<~>Linear (8th power and fast 8th root). Maximum error is ~0.2%.
//==============================================================================================================================
// Helpers
 AF1 Quart(AF1 a) { a = a * a; return a * a;}
 AF1 Oct(AF1 a) { a = a * a; a = a * a; return a * a; }
 AF2 Quart(AF2 a) { a = a * a; return a * a; }
 AF2 Oct(AF2 a) { a = a * a; a = a * a; return a * a; }
 AF3 Quart(AF3 a) { a = a * a; return a * a; }
 AF3 Oct(AF3 a) { a = a * a; a = a * a; return a * a; }
 AF4 Quart(AF4 a) { a = a * a; return a * a; }
 AF4 Oct(AF4 a) { a = a * a; a = a * a; return a * a; }
 //------------------------------------------------------------------------------------------------------------------------------
 AF1 APrxPQToGamma2(AF1 a) { return Quart(a); }
 AF1 APrxPQToLinear(AF1 a) { return Oct(a); }
 AF1 APrxLoGamma2ToPQ(AF1 a) { return AF1_AU1((AU1_AF1(a) >> AU1_(2)) + AU1_(0x2F9A4E46)); }
 AF1 APrxMedGamma2ToPQ(AF1 a) { AF1 b = AF1_AU1((AU1_AF1(a) >> AU1_(2)) + AU1_(0x2F9A4E46)); AF1 b4 = Quart(b); return b - b * (b4 - a) / (AF1_(4.0) * b4); }
 AF1 APrxHighGamma2ToPQ(AF1 a) { return sqrt(sqrt(a)); }
 AF1 APrxLoLinearToPQ(AF1 a) { return AF1_AU1((AU1_AF1(a) >> AU1_(3)) + AU1_(0x378D8723)); }
 AF1 APrxMedLinearToPQ(AF1 a) { AF1 b = AF1_AU1((AU1_AF1(a) >> AU1_(3)) + AU1_(0x378D8723)); AF1 b8 = Oct(b); return b - b * (b8 - a) / (AF1_(8.0) * b8); }
 AF1 APrxHighLinearToPQ(AF1 a) { return sqrt(sqrt(sqrt(a))); }
 //------------------------------------------------------------------------------------------------------------------------------
 AF2 APrxPQToGamma2(AF2 a) { return Quart(a); }
 AF2 APrxPQToLinear(AF2 a) { return Oct(a); }
 AF2 APrxLoGamma2ToPQ(AF2 a) { return AF2_AU2((AU2_AF2(a) >> AU2_(2)) + AU2_(0x2F9A4E46)); }
 AF2 APrxMedGamma2ToPQ(AF2 a) { AF2 b = AF2_AU2((AU2_AF2(a) >> AU2_(2)) + AU2_(0x2F9A4E46)); AF2 b4 = Quart(b); return b - b * (b4 - a) / (AF1_(4.0) * b4); }
 AF2 APrxHighGamma2ToPQ(AF2 a) { return sqrt(sqrt(a)); }
 AF2 APrxLoLinearToPQ(AF2 a) { return AF2_AU2((AU2_AF2(a) >> AU2_(3)) + AU2_(0x378D8723)); }
 AF2 APrxMedLinearToPQ(AF2 a) { AF2 b = AF2_AU2((AU2_AF2(a) >> AU2_(3)) + AU2_(0x378D8723)); AF2 b8 = Oct(b); return b - b * (b8 - a) / (AF1_(8.0) * b8); }
 AF2 APrxHighLinearToPQ(AF2 a) { return sqrt(sqrt(sqrt(a))); }
 //------------------------------------------------------------------------------------------------------------------------------
 AF3 APrxPQToGamma2(AF3 a) { return Quart(a); }
 AF3 APrxPQToLinear(AF3 a) { return Oct(a); }
 AF3 APrxLoGamma2ToPQ(AF3 a) { return AF3_AU3((AU3_AF3(a) >> AU3_(2)) + AU3_(0x2F9A4E46)); }
 AF3 APrxMedGamma2ToPQ(AF3 a) { AF3 b = AF3_AU3((AU3_AF3(a) >> AU3_(2)) + AU3_(0x2F9A4E46)); AF3 b4 = Quart(b); return b - b * (b4 - a) / (AF1_(4.0) * b4); }
 AF3 APrxHighGamma2ToPQ(AF3 a) { return sqrt(sqrt(a)); }
 AF3 APrxLoLinearToPQ(AF3 a) { return AF3_AU3((AU3_AF3(a) >> AU3_(3)) + AU3_(0x378D8723)); }
 AF3 APrxMedLinearToPQ(AF3 a) { AF3 b = AF3_AU3((AU3_AF3(a) >> AU3_(3)) + AU3_(0x378D8723)); AF3 b8 = Oct(b); return b - b * (b8 - a) / (AF1_(8.0) * b8); }
 AF3 APrxHighLinearToPQ(AF3 a) { return sqrt(sqrt(sqrt(a))); }
 //------------------------------------------------------------------------------------------------------------------------------
 AF4 APrxPQToGamma2(AF4 a) { return Quart(a); }
 AF4 APrxPQToLinear(AF4 a) { return Oct(a); }
 AF4 APrxLoGamma2ToPQ(AF4 a) { return AF4_AU4((AU4_AF4(a) >> AU4_(2)) + AU4_(0x2F9A4E46)); }
 AF4 APrxMedGamma2ToPQ(AF4 a) { AF4 b = AF4_AU4((AU4_AF4(a) >> AU4_(2)) + AU4_(0x2F9A4E46)); AF4 b4 = Quart(b); return b - b * (b4 - a) / (AF1_(4.0) * b4); }
 AF4 APrxHighGamma2ToPQ(AF4 a) { return sqrt(sqrt(a)); }
 AF4 APrxLoLinearToPQ(AF4 a) { return AF4_AU4((AU4_AF4(a) >> AU4_(3)) + AU4_(0x378D8723)); }
 AF4 APrxMedLinearToPQ(AF4 a) { AF4 b = AF4_AU4((AU4_AF4(a) >> AU4_(3)) + AU4_(0x378D8723)); AF4 b8 = Oct(b); return b - b * (b8 - a) / (AF1_(8.0) * b8); }
 AF4 APrxHighLinearToPQ(AF4 a) { return sqrt(sqrt(sqrt(a))); }
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//                                                    PARABOLIC SIN & COS
//------------------------------------------------------------------------------------------------------------------------------
// Approximate answers to transcendental questions.
//------------------------------------------------------------------------------------------------------------------------------
//==============================================================================================================================
 #if 1
  // Valid input range is {-1 to 1} representing {0 to 2 pi}.
  // Output range is {-1/4 to 1/4} representing {-1 to 1}.
  AF1 APSinF1(AF1 x){return x*abs(x)-x;} // MAD.
  AF2 APSinF2(AF2 x){return x*abs(x)-x;}
  AF1 APCosF1(AF1 x){x=AFractF1(x*AF1_(0.5)+AF1_(0.75));x=x*AF1_(2.0)-AF1_(1.0);return APSinF1(x);} // 3x MAD, FRACT
  AF2 APCosF2(AF2 x){x=AFractF2(x*AF2_(0.5)+AF2_(0.75));x=x*AF2_(2.0)-AF2_(1.0);return APSinF2(x);}
  AF2 APSinCosF1(AF1 x){AF1 y=AFractF1(x*AF1_(0.5)+AF1_(0.75));y=y*AF1_(2.0)-AF1_(1.0);return APSinF2(AF2(x,y));}
 #endif
//------------------------------------------------------------------------------------------------------------------------------
 #ifdef A_HALF
  // For a packed {sin,cos} pair,
  //  - Native takes 16 clocks and 4 issue slots (no packed transcendentals).
  //  - Parabolic takes 8 clocks and 8 issue slots (only fract is non-packed).
  AH1 APSinH1(AH1 x){return x*abs(x)-x;}
  AH2 APSinH2(AH2 x){return x*abs(x)-x;} // AND,FMA
  AH1 APCosH1(AH1 x){x=AFractH1(x*AH1_(0.5)+AH1_(0.75));x=x*AH1_(2.0)-AH1_(1.0);return APSinH1(x);}
  AH2 APCosH2(AH2 x){x=AFractH2(x*AH2_(0.5)+AH2_(0.75));x=x*AH2_(2.0)-AH2_(1.0);return APSinH2(x);} // 3x FMA, 2xFRACT, AND
  AH2 APSinCosH1(AH1 x){AH1 y=AFractH1(x*AH1_(0.5)+AH1_(0.75));y=y*AH1_(2.0)-AH1_(1.0);return APSinH2(AH2(x,y));}
 #endif
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//                                                     [ZOL] ZERO ONE LOGIC
//------------------------------------------------------------------------------------------------------------------------------
// Conditional free logic designed for easy 16-bit packing, and backwards porting to 32-bit.
//------------------------------------------------------------------------------------------------------------------------------
// 0 := false
// 1 := true
//------------------------------------------------------------------------------------------------------------------------------
// AndNot(x,y)   -> !(x&y) .... One op.
// AndOr(x,y,z)  -> (x&y)|z ... One op.
// GtZero(x)     -> x>0.0 ..... One op.
// Sel(x,y,z)    -> x?y:z ..... Two ops, has no precision loss.
// Signed(x)     -> x<0.0 ..... One op.
// ZeroPass(x,y) -> x?0:y ..... Two ops, 'y' is a pass through safe for aliasing as integer.
//------------------------------------------------------------------------------------------------------------------------------
// OPTIMIZATION NOTES
// ==================
// - On Vega to use 2 constants in a packed op, pass in as one AW2 or one AH2 'k.xy' and use as 'k.xx' and 'k.yy'.
//   For example 'a.xy*k.xx+k.yy'.
//==============================================================================================================================
 #if 1
  AU1 AZolAndU1(AU1 x,AU1 y){return min(x,y);}
  AU2 AZolAndU2(AU2 x,AU2 y){return min(x,y);}
  AU3 AZolAndU3(AU3 x,AU3 y){return min(x,y);}
  AU4 AZolAndU4(AU4 x,AU4 y){return min(x,y);}
//------------------------------------------------------------------------------------------------------------------------------
  AU1 AZolNotU1(AU1 x){return x^AU1_(1);}
  AU2 AZolNotU2(AU2 x){return x^AU2_(1);}
  AU3 AZolNotU3(AU3 x){return x^AU3_(1);}
  AU4 AZolNotU4(AU4 x){return x^AU4_(1);}
//------------------------------------------------------------------------------------------------------------------------------
  AU1 AZolOrU1(AU1 x,AU1 y){return max(x,y);}
  AU2 AZolOrU2(AU2 x,AU2 y){return max(x,y);}
  AU3 AZolOrU3(AU3 x,AU3 y){return max(x,y);}
  AU4 AZolOrU4(AU4 x,AU4 y){return max(x,y);}
//==============================================================================================================================
  AU1 AZolF1ToU1(AF1 x){return AU1(x);}
  AU2 AZolF2ToU2(AF2 x){return AU2(x);}
  AU3 AZolF3ToU3(AF3 x){return AU3(x);}
  AU4 AZolF4ToU4(AF4 x){return AU4(x);}
//------------------------------------------------------------------------------------------------------------------------------
  // 2 ops, denormals don't work in 32-bit on PC (and if they are enabled, OMOD is disabled).
  AU1 AZolNotF1ToU1(AF1 x){return AU1(AF1_(1.0)-x);}
  AU2 AZolNotF2ToU2(AF2 x){return AU2(AF2_(1.0)-x);}
  AU3 AZolNotF3ToU3(AF3 x){return AU3(AF3_(1.0)-x);}
  AU4 AZolNotF4ToU4(AF4 x){return AU4(AF4_(1.0)-x);}
//------------------------------------------------------------------------------------------------------------------------------
  AF1 AZolU1ToF1(AU1 x){return AF1(x);}
  AF2 AZolU2ToF2(AU2 x){return AF2(x);}
  AF3 AZolU3ToF3(AU3 x){return AF3(x);}
  AF4 AZolU4ToF4(AU4 x){return AF4(x);}
//==============================================================================================================================
  AF1 AZolAndF1(AF1 x,AF1 y){return min(x,y);}
  AF2 AZolAndF2(AF2 x,AF2 y){return min(x,y);}
  AF3 AZolAndF3(AF3 x,AF3 y){return min(x,y);}
  AF4 AZolAndF4(AF4 x,AF4 y){return min(x,y);}
//------------------------------------------------------------------------------------------------------------------------------
  AF1 ASolAndNotF1(AF1 x,AF1 y){return (-x)*y+AF1_(1.0);}
  AF2 ASolAndNotF2(AF2 x,AF2 y){return (-x)*y+AF2_(1.0);}
  AF3 ASolAndNotF3(AF3 x,AF3 y){return (-x)*y+AF3_(1.0);}
  AF4 ASolAndNotF4(AF4 x,AF4 y){return (-x)*y+AF4_(1.0);}
//------------------------------------------------------------------------------------------------------------------------------
  AF1 AZolAndOrF1(AF1 x,AF1 y,AF1 z){return ASatF1(x*y+z);}
  AF2 AZolAndOrF2(AF2 x,AF2 y,AF2 z){return ASatF2(x*y+z);}
  AF3 AZolAndOrF3(AF3 x,AF3 y,AF3 z){return ASatF3(x*y+z);}
  AF4 AZolAndOrF4(AF4 x,AF4 y,AF4 z){return ASatF4(x*y+z);}
//------------------------------------------------------------------------------------------------------------------------------
  AF1 AZolGtZeroF1(AF1 x){return ASatF1(x*AF1_(A_INFP_F));}
  AF2 AZolGtZeroF2(AF2 x){return ASatF2(x*AF2_(A_INFP_F));}
  AF3 AZolGtZeroF3(AF3 x){return ASatF3(x*AF3_(A_INFP_F));}
  AF4 AZolGtZeroF4(AF4 x){return ASatF4(x*AF4_(A_INFP_F));}
//------------------------------------------------------------------------------------------------------------------------------
  AF1 AZolNotF1(AF1 x){return AF1_(1.0)-x;}
  AF2 AZolNotF2(AF2 x){return AF2_(1.0)-x;}
  AF3 AZolNotF3(AF3 x){return AF3_(1.0)-x;}
  AF4 AZolNotF4(AF4 x){return AF4_(1.0)-x;}
//------------------------------------------------------------------------------------------------------------------------------
  AF1 AZolOrF1(AF1 x,AF1 y){return max(x,y);}
  AF2 AZolOrF2(AF2 x,AF2 y){return max(x,y);}
  AF3 AZolOrF3(AF3 x,AF3 y){return max(x,y);}
  AF4 AZolOrF4(AF4 x,AF4 y){return max(x,y);}
//------------------------------------------------------------------------------------------------------------------------------
  AF1 AZolSelF1(AF1 x,AF1 y,AF1 z){AF1 r=(-x)*z+z;return x*y+r;}
  AF2 AZolSelF2(AF2 x,AF2 y,AF2 z){AF2 r=(-x)*z+z;return x*y+r;}
  AF3 AZolSelF3(AF3 x,AF3 y,AF3 z){AF3 r=(-x)*z+z;return x*y+r;}
  AF4 AZolSelF4(AF4 x,AF4 y,AF4 z){AF4 r=(-x)*z+z;return x*y+r;}
//------------------------------------------------------------------------------------------------------------------------------
  AF1 AZolSignedF1(AF1 x){return ASatF1(x*AF1_(A_INFN_F));}
  AF2 AZolSignedF2(AF2 x){return ASatF2(x*AF2_(A_INFN_F));}
  AF3 AZolSignedF3(AF3 x){return ASatF3(x*AF3_(A_INFN_F));}
  AF4 AZolSignedF4(AF4 x){return ASatF4(x*AF4_(A_INFN_F));}
//------------------------------------------------------------------------------------------------------------------------------
  AF1 AZolZeroPassF1(AF1 x,AF1 y){return AF1_AU1((AU1_AF1(x)!=AU1_(0))?AU1_(0):AU1_AF1(y));}
  AF2 AZolZeroPassF2(AF2 x,AF2 y){return AF2_AU2((AU2_AF2(x)!=AU2_(0))?AU2_(0):AU2_AF2(y));}
  AF3 AZolZeroPassF3(AF3 x,AF3 y){return AF3_AU3((AU3_AF3(x)!=AU3_(0))?AU3_(0):AU3_AF3(y));}
  AF4 AZolZeroPassF4(AF4 x,AF4 y){return AF4_AU4((AU4_AF4(x)!=AU4_(0))?AU4_(0):AU4_AF4(y));}
 #endif
//==============================================================================================================================
 #ifdef A_HALF
  AW1 AZolAndW1(AW1 x,AW1 y){return min(x,y);}
  AW2 AZolAndW2(AW2 x,AW2 y){return min(x,y);}
  AW3 AZolAndW3(AW3 x,AW3 y){return min(x,y);}
  AW4 AZolAndW4(AW4 x,AW4 y){return min(x,y);}
//------------------------------------------------------------------------------------------------------------------------------
  AW1 AZolNotW1(AW1 x){return x^AW1_(1);}
  AW2 AZolNotW2(AW2 x){return x^AW2_(1);}
  AW3 AZolNotW3(AW3 x){return x^AW3_(1);}
  AW4 AZolNotW4(AW4 x){return x^AW4_(1);}
//------------------------------------------------------------------------------------------------------------------------------
  AW1 AZolOrW1(AW1 x,AW1 y){return max(x,y);}
  AW2 AZolOrW2(AW2 x,AW2 y){return max(x,y);}
  AW3 AZolOrW3(AW3 x,AW3 y){return max(x,y);}
  AW4 AZolOrW4(AW4 x,AW4 y){return max(x,y);}
//==============================================================================================================================
  // Uses denormal trick.
  AW1 AZolH1ToW1(AH1 x){return AW1_AH1(x*AH1_AW1(AW1_(1)));}
  AW2 AZolH2ToW2(AH2 x){return AW2_AH2(x*AH2_AW2(AW2_(1)));}
  AW3 AZolH3ToW3(AH3 x){return AW3_AH3(x*AH3_AW3(AW3_(1)));}
  AW4 AZolH4ToW4(AH4 x){return AW4_AH4(x*AH4_AW4(AW4_(1)));}
//------------------------------------------------------------------------------------------------------------------------------
  // AMD arch lacks a packed conversion opcode.
  AH1 AZolW1ToH1(AW1 x){return AH1_AW1(x*AW1_AH1(AH1_(1.0)));}
  AH2 AZolW2ToH2(AW2 x){return AH2_AW2(x*AW2_AH2(AH2_(1.0)));}
  AH3 AZolW1ToH3(AW3 x){return AH3_AW3(x*AW3_AH3(AH3_(1.0)));}
  AH4 AZolW2ToH4(AW4 x){return AH4_AW4(x*AW4_AH4(AH4_(1.0)));}
//==============================================================================================================================
  AH1 AZolAndH1(AH1 x,AH1 y){return min(x,y);}
  AH2 AZolAndH2(AH2 x,AH2 y){return min(x,y);}
  AH3 AZolAndH3(AH3 x,AH3 y){return min(x,y);}
  AH4 AZolAndH4(AH4 x,AH4 y){return min(x,y);}
//------------------------------------------------------------------------------------------------------------------------------
  AH1 ASolAndNotH1(AH1 x,AH1 y){return (-x)*y+AH1_(1.0);}
  AH2 ASolAndNotH2(AH2 x,AH2 y){return (-x)*y+AH2_(1.0);}
  AH3 ASolAndNotH3(AH3 x,AH3 y){return (-x)*y+AH3_(1.0);}
  AH4 ASolAndNotH4(AH4 x,AH4 y){return (-x)*y+AH4_(1.0);}
//------------------------------------------------------------------------------------------------------------------------------
  AH1 AZolAndOrH1(AH1 x,AH1 y,AH1 z){return ASatH1(x*y+z);}
  AH2 AZolAndOrH2(AH2 x,AH2 y,AH2 z){return ASatH2(x*y+z);}
  AH3 AZolAndOrH3(AH3 x,AH3 y,AH3 z){return ASatH3(x*y+z);}
  AH4 AZolAndOrH4(AH4 x,AH4 y,AH4 z){return ASatH4(x*y+z);}
//------------------------------------------------------------------------------------------------------------------------------
  AH1 AZolGtZeroH1(AH1 x){return ASatH1(x*AH1_(A_INFP_H));}
  AH2 AZolGtZeroH2(AH2 x){return ASatH2(x*AH2_(A_INFP_H));}
  AH3 AZolGtZeroH3(AH3 x){return ASatH3(x*AH3_(A_INFP_H));}
  AH4 AZolGtZeroH4(AH4 x){return ASatH4(x*AH4_(A_INFP_H));}
//------------------------------------------------------------------------------------------------------------------------------
  AH1 AZolNotH1(AH1 x){return AH1_(1.0)-x;}
  AH2 AZolNotH2(AH2 x){return AH2_(1.0)-x;}
  AH3 AZolNotH3(AH3 x){return AH3_(1.0)-x;}
  AH4 AZolNotH4(AH4 x){return AH4_(1.0)-x;}
//------------------------------------------------------------------------------------------------------------------------------
  AH1 AZolOrH1(AH1 x,AH1 y){return max(x,y);}
  AH2 AZolOrH2(AH2 x,AH2 y){return max(x,y);}
  AH3 AZolOrH3(AH3 x,AH3 y){return max(x,y);}
  AH4 AZolOrH4(AH4 x,AH4 y){return max(x,y);}
//------------------------------------------------------------------------------------------------------------------------------
  AH1 AZolSelH1(AH1 x,AH1 y,AH1 z){AH1 r=(-x)*z+z;return x*y+r;}
  AH2 AZolSelH2(AH2 x,AH2 y,AH2 z){AH2 r=(-x)*z+z;return x*y+r;}
  AH3 AZolSelH3(AH3 x,AH3 y,AH3 z){AH3 r=(-x)*z+z;return x*y+r;}
  AH4 AZolSelH4(AH4 x,AH4 y,AH4 z){AH4 r=(-x)*z+z;return x*y+r;}
//------------------------------------------------------------------------------------------------------------------------------
  AH1 AZolSignedH1(AH1 x){return ASatH1(x*AH1_(A_INFN_H));}
  AH2 AZolSignedH2(AH2 x){return ASatH2(x*AH2_(A_INFN_H));}
  AH3 AZolSignedH3(AH3 x){return ASatH3(x*AH3_(A_INFN_H));}
  AH4 AZolSignedH4(AH4 x){return ASatH4(x*AH4_(A_INFN_H));}
 #endif
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//                                                      COLOR CONVERSIONS
//------------------------------------------------------------------------------------------------------------------------------
// These are all linear to/from some other space (where 'linear' has been shortened out of the function name).
// So 'ToGamma' is 'LinearToGamma', and 'FromGamma' is 'LinearFromGamma'.
// These are branch free implementations.
// The AToSrgbF1() function is useful for stores for compute shaders for GPUs without hardware linear->sRGB store conversion.
//------------------------------------------------------------------------------------------------------------------------------
// TRANSFER FUNCTIONS
// ==================
// 709 ..... Rec709 used for some HDTVs
// Gamma ... Typically 2.2 for some PC displays, or 2.4-2.5 for CRTs, or 2.2 FreeSync2 native
// Pq ...... PQ native for HDR10
// Srgb .... The sRGB output, typical of PC displays, useful for 10-bit output, or storing to 8-bit UNORM without SRGB type
// Two ..... Gamma 2.0, fastest conversion (useful for intermediate pass approximations)
// Three ... Gamma 3.0, less fast, but good for HDR.
//------------------------------------------------------------------------------------------------------------------------------
// KEEPING TO SPEC
// ===============
// Both Rec.709 and sRGB have a linear segment which as spec'ed would intersect the curved segment 2 times.
//  (a.) For 8-bit sRGB, steps {0 to 10.3} are in the linear region (4% of the encoding range).
//  (b.) For 8-bit  709, steps {0 to 20.7} are in the linear region (8% of the encoding range).
// Also there is a slight step in the transition regions.
// Precision of the coefficients in the spec being the likely cause.
// Main usage case of the sRGB code is to do the linear->sRGB converstion in a compute shader before store.
// This is to work around lack of hardware (typically only ROP does the conversion for free).
// To "correct" the linear segment, would be to introduce error, because hardware decode of sRGB->linear is fixed (and free).
// So this header keeps with the spec.
// For linear->sRGB transforms, the linear segment in some respects reduces error, because rounding in that region is linear.
// Rounding in the curved region in hardware (and fast software code) introduces error due to rounding in non-linear.
//------------------------------------------------------------------------------------------------------------------------------
// FOR PQ
// ======
// Both input and output is {0.0-1.0}, and where output 1.0 represents 10000.0 cd/m^2.
// All constants are only specified to FP32 precision.
// External PQ source reference,
//  - https://github.com/ampas/aces-dev/blob/master/transforms/ctl/utilities/ACESlib.Utilities_Color.a1.0.1.ctl
//------------------------------------------------------------------------------------------------------------------------------
// PACKED VERSIONS
// ===============
// These are the A*H2() functions.
// There is no PQ functions as FP16 seemed to not have enough precision for the conversion.
// The remaining functions are "good enough" for 8-bit, and maybe 10-bit if not concerned about a few 1-bit errors.
// Precision is lowest in the 709 conversion, higher in sRGB, higher still in Two and Gamma (when using 2.2 at least).
//------------------------------------------------------------------------------------------------------------------------------
// NOTES
// =====
// Could be faster for PQ conversions to be in ALU or a texture lookup depending on usage case.
//==============================================================================================================================
 #if 1
  AF1 ATo709F1(AF1 c){AF3 j=AF3(0.018*4.5,4.5,0.45);AF2 k=AF2(1.099,-0.099);
   return clamp(j.x  ,c*j.y  ,pow(c,j.z  )*k.x  +k.y  );}
  AF2 ATo709F2(AF2 c){AF3 j=AF3(0.018*4.5,4.5,0.45);AF2 k=AF2(1.099,-0.099);
   return clamp(j.xx ,c*j.yy ,pow(c,j.zz )*k.xx +k.yy );}
  AF3 ATo709F3(AF3 c){AF3 j=AF3(0.018*4.5,4.5,0.45);AF2 k=AF2(1.099,-0.099);
   return clamp(j.xxx,c*j.yyy,pow(c,j.zzz)*k.xxx+k.yyy);}
//------------------------------------------------------------------------------------------------------------------------------
  // Note 'rcpX' is '1/x', where the 'x' is what would be used in AFromGamma().
  AF1 AToGammaF1(AF1 c,AF1 rcpX){return pow(c,AF1_(rcpX));}
  AF2 AToGammaF2(AF2 c,AF1 rcpX){return pow(c,AF2_(rcpX));}
  AF3 AToGammaF3(AF3 c,AF1 rcpX){return pow(c,AF3_(rcpX));}
//------------------------------------------------------------------------------------------------------------------------------
  AF1 AToPqF1(AF1 x){AF1 p=pow(x,AF1_(0.159302));
   return pow((AF1_(0.835938)+AF1_(18.8516)*p)/(AF1_(1.0)+AF1_(18.6875)*p),AF1_(78.8438));}
  AF2 AToPqF1(AF2 x){AF2 p=pow(x,AF2_(0.159302));
   return pow((AF2_(0.835938)+AF2_(18.8516)*p)/(AF2_(1.0)+AF2_(18.6875)*p),AF2_(78.8438));}
  AF3 AToPqF1(AF3 x){AF3 p=pow(x,AF3_(0.159302));
   return pow((AF3_(0.835938)+AF3_(18.8516)*p)/(AF3_(1.0)+AF3_(18.6875)*p),AF3_(78.8438));}
//------------------------------------------------------------------------------------------------------------------------------
  AF1 AToSrgbF1(AF1 c){AF3 j=AF3(0.0031308*12.92,12.92,1.0/2.4);AF2 k=AF2(1.055,-0.055);
   return clamp(j.x  ,c*j.y  ,pow(c,j.z  )*k.x  +k.y  );}
  AF2 AToSrgbF2(AF2 c){AF3 j=AF3(0.0031308*12.92,12.92,1.0/2.4);AF2 k=AF2(1.055,-0.055);
   return clamp(j.xx ,c*j.yy ,pow(c,j.zz )*k.xx +k.yy );}
  AF3 AToSrgbF3(AF3 c){AF3 j=AF3(0.0031308*12.92,12.92,1.0/2.4);AF2 k=AF2(1.055,-0.055);
   return clamp(j.xxx,c*j.yyy,pow(c,j.zzz)*k.xxx+k.yyy);}
//------------------------------------------------------------------------------------------------------------------------------
  AF1 AToTwoF1(AF1 c){return sqrt(c);}
  AF2 AToTwoF2(AF2 c){return sqrt(c);}
  AF3 AToTwoF3(AF3 c){return sqrt(c);}
//------------------------------------------------------------------------------------------------------------------------------
  AF1 AToThreeF1(AF1 c){return pow(c,AF1_(1.0/3.0));}
  AF2 AToThreeF2(AF2 c){return pow(c,AF2_(1.0/3.0));}
  AF3 AToThreeF3(AF3 c){return pow(c,AF3_(1.0/3.0));}
 #endif
//==============================================================================================================================
 #if 1
  // Unfortunately median won't work here.
  AF1 AFrom709F1(AF1 c){AF3 j=AF3(0.081/4.5,1.0/4.5,1.0/0.45);AF2 k=AF2(1.0/1.099,0.099/1.099);
   return AZolSelF1(AZolSignedF1(c-j.x  ),c*j.y  ,pow(c*k.x  +k.y  ,j.z  ));}
  AF2 AFrom709F2(AF2 c){AF3 j=AF3(0.081/4.5,1.0/4.5,1.0/0.45);AF2 k=AF2(1.0/1.099,0.099/1.099);
   return AZolSelF2(AZolSignedF2(c-j.xx ),c*j.yy ,pow(c*k.xx +k.yy ,j.zz ));}
  AF3 AFrom709F3(AF3 c){AF3 j=AF3(0.081/4.5,1.0/4.5,1.0/0.45);AF2 k=AF2(1.0/1.099,0.099/1.099);
   return AZolSelF3(AZolSignedF3(c-j.xxx),c*j.yyy,pow(c*k.xxx+k.yyy,j.zzz));}
//------------------------------------------------------------------------------------------------------------------------------
  AF1 AFromGammaF1(AF1 c,AF1 x){return pow(c,AF1_(x));}
  AF2 AFromGammaF2(AF2 c,AF1 x){return pow(c,AF2_(x));}
  AF3 AFromGammaF3(AF3 c,AF1 x){return pow(c,AF3_(x));}
//------------------------------------------------------------------------------------------------------------------------------
  AF1 AFromPqF1(AF1 x){AF1 p=pow(x,AF1_(0.0126833));
   return pow(ASatF1(p-AF1_(0.835938))/(AF1_(18.8516)-AF1_(18.6875)*p),AF1_(6.27739));}
  AF2 AFromPqF1(AF2 x){AF2 p=pow(x,AF2_(0.0126833));
   return pow(ASatF2(p-AF2_(0.835938))/(AF2_(18.8516)-AF2_(18.6875)*p),AF2_(6.27739));}
  AF3 AFromPqF1(AF3 x){AF3 p=pow(x,AF3_(0.0126833));
   return pow(ASatF3(p-AF3_(0.835938))/(AF3_(18.8516)-AF3_(18.6875)*p),AF3_(6.27739));}
//------------------------------------------------------------------------------------------------------------------------------
  // Unfortunately median won't work here.
  AF1 AFromSrgbF1(AF1 c){AF3 j=AF3(0.04045/12.92,1.0/12.92,2.4);AF2 k=AF2(1.0/1.055,0.055/1.055);
   return AZolSelF1(AZolSignedF1(c-j.x  ),c*j.y  ,pow(c*k.x  +k.y  ,j.z  ));}
  AF2 AFromSrgbF2(AF2 c){AF3 j=AF3(0.04045/12.92,1.0/12.92,2.4);AF2 k=AF2(1.0/1.055,0.055/1.055);
   return AZolSelF2(AZolSignedF2(c-j.xx ),c*j.yy ,pow(c*k.xx +k.yy ,j.zz ));}
  AF3 AFromSrgbF3(AF3 c){AF3 j=AF3(0.04045/12.92,1.0/12.92,2.4);AF2 k=AF2(1.0/1.055,0.055/1.055);
   return AZolSelF3(AZolSignedF3(c-j.xxx),c*j.yyy,pow(c*k.xxx+k.yyy,j.zzz));}
//------------------------------------------------------------------------------------------------------------------------------
  AF1 AFromTwoF1(AF1 c){return c*c;}
  AF2 AFromTwoF2(AF2 c){return c*c;}
  AF3 AFromTwoF3(AF3 c){return c*c;}
//------------------------------------------------------------------------------------------------------------------------------
  AF1 AFromThreeF1(AF1 c){return c*c*c;}
  AF2 AFromThreeF2(AF2 c){return c*c*c;}
  AF3 AFromThreeF3(AF3 c){return c*c*c;}
 #endif
//==============================================================================================================================
 #ifdef A_HALF
  AH1 ATo709H1(AH1 c){AH3 j=AH3(0.018*4.5,4.5,0.45);AH2 k=AH2(1.099,-0.099);
   return clamp(j.x  ,c*j.y  ,pow(c,j.z  )*k.x  +k.y  );}
  AH2 ATo709H2(AH2 c){AH3 j=AH3(0.018*4.5,4.5,0.45);AH2 k=AH2(1.099,-0.099);
   return clamp(j.xx ,c*j.yy ,pow(c,j.zz )*k.xx +k.yy );}
  AH3 ATo709H3(AH3 c){AH3 j=AH3(0.018*4.5,4.5,0.45);AH2 k=AH2(1.099,-0.099);
   return clamp(j.xxx,c*j.yyy,pow(c,j.zzz)*k.xxx+k.yyy);}
//------------------------------------------------------------------------------------------------------------------------------
  AH1 AToGammaH1(AH1 c,AH1 rcpX){return pow(c,AH1_(rcpX));}
  AH2 AToGammaH2(AH2 c,AH1 rcpX){return pow(c,AH2_(rcpX));}
  AH3 AToGammaH3(AH3 c,AH1 rcpX){return pow(c,AH3_(rcpX));}
//------------------------------------------------------------------------------------------------------------------------------
  AH1 AToSrgbH1(AH1 c){AH3 j=AH3(0.0031308*12.92,12.92,1.0/2.4);AH2 k=AH2(1.055,-0.055);
   return clamp(j.x  ,c*j.y  ,pow(c,j.z  )*k.x  +k.y  );}
  AH2 AToSrgbH2(AH2 c){AH3 j=AH3(0.0031308*12.92,12.92,1.0/2.4);AH2 k=AH2(1.055,-0.055);
   return clamp(j.xx ,c*j.yy ,pow(c,j.zz )*k.xx +k.yy );}
  AH3 AToSrgbH3(AH3 c){AH3 j=AH3(0.0031308*12.92,12.92,1.0/2.4);AH2 k=AH2(1.055,-0.055);
   return clamp(j.xxx,c*j.yyy,pow(c,j.zzz)*k.xxx+k.yyy);}
//------------------------------------------------------------------------------------------------------------------------------
  AH1 AToTwoH1(AH1 c){return sqrt(c);}
  AH2 AToTwoH2(AH2 c){return sqrt(c);}
  AH3 AToTwoH3(AH3 c){return sqrt(c);}
//------------------------------------------------------------------------------------------------------------------------------
  AH1 AToThreeF1(AH1 c){return pow(c,AH1_(1.0/3.0));}
  AH2 AToThreeF2(AH2 c){return pow(c,AH2_(1.0/3.0));}
  AH3 AToThreeF3(AH3 c){return pow(c,AH3_(1.0/3.0));}
 #endif
//==============================================================================================================================
 #ifdef A_HALF
  AH1 AFrom709H1(AH1 c){AH3 j=AH3(0.081/4.5,1.0/4.5,1.0/0.45);AH2 k=AH2(1.0/1.099,0.099/1.099);
   return AZolSelH1(AZolSignedH1(c-j.x  ),c*j.y  ,pow(c*k.x  +k.y  ,j.z  ));}
  AH2 AFrom709H2(AH2 c){AH3 j=AH3(0.081/4.5,1.0/4.5,1.0/0.45);AH2 k=AH2(1.0/1.099,0.099/1.099);
   return AZolSelH2(AZolSignedH2(c-j.xx ),c*j.yy ,pow(c*k.xx +k.yy ,j.zz ));}
  AH3 AFrom709H3(AH3 c){AH3 j=AH3(0.081/4.5,1.0/4.5,1.0/0.45);AH2 k=AH2(1.0/1.099,0.099/1.099);
   return AZolSelH3(AZolSignedH3(c-j.xxx),c*j.yyy,pow(c*k.xxx+k.yyy,j.zzz));}
//------------------------------------------------------------------------------------------------------------------------------
  AH1 AFromGammaH1(AH1 c,AH1 x){return pow(c,AH1_(x));}
  AH2 AFromGammaH2(AH2 c,AH1 x){return pow(c,AH2_(x));}
  AH3 AFromGammaH3(AH3 c,AH1 x){return pow(c,AH3_(x));}
//------------------------------------------------------------------------------------------------------------------------------
  AH1 AHromSrgbF1(AH1 c){AH3 j=AH3(0.04045/12.92,1.0/12.92,2.4);AH2 k=AH2(1.0/1.055,0.055/1.055);
   return AZolSelH1(AZolSignedH1(c-j.x  ),c*j.y  ,pow(c*k.x  +k.y  ,j.z  ));}
  AH2 AHromSrgbF2(AH2 c){AH3 j=AH3(0.04045/12.92,1.0/12.92,2.4);AH2 k=AH2(1.0/1.055,0.055/1.055);
   return AZolSelH2(AZolSignedH2(c-j.xx ),c*j.yy ,pow(c*k.xx +k.yy ,j.zz ));}
  AH3 AHromSrgbF3(AH3 c){AH3 j=AH3(0.04045/12.92,1.0/12.92,2.4);AH2 k=AH2(1.0/1.055,0.055/1.055);
   return AZolSelH3(AZolSignedH3(c-j.xxx),c*j.yyy,pow(c*k.xxx+k.yyy,j.zzz));}
//------------------------------------------------------------------------------------------------------------------------------
  AH1 AFromTwoH1(AH1 c){return c*c;}
  AH2 AFromTwoH2(AH2 c){return c*c;}
  AH3 AFromTwoH3(AH3 c){return c*c;}
//------------------------------------------------------------------------------------------------------------------------------
  AH1 AFromThreeH1(AH1 c){return c*c*c;}
  AH2 AFromThreeH2(AH2 c){return c*c*c;}
  AH3 AFromThreeH3(AH3 c){return c*c*c;}
 #endif
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//                                                          CS REMAP
//==============================================================================================================================
 // Simple remap 64x1 to 8x8 with rotated 2x2 pixel quads in quad linear.
 //  543210
 //  ======
 //  ..xxx.
 //  yy...y
 AU2 ARmp8x8(AU1 a){return AU2(ABfe(a,1u,3u),ABfiM(ABfe(a,3u,3u),a,1u));}
//==============================================================================================================================
 // More complex remap 64x1 to 8x8 which is necessary for 2D wave reductions.
 //  543210
 //  ======
 //  .xx..x
 //  y..yy.
 // Details,
 //  LANE TO 8x8 MAPPING
 //  ===================
 //  00 01 08 09 10 11 18 19
 //  02 03 0a 0b 12 13 1a 1b
 //  04 05 0c 0d 14 15 1c 1d
 //  06 07 0e 0f 16 17 1e 1f
 //  20 21 28 29 30 31 38 39
 //  22 23 2a 2b 32 33 3a 3b
 //  24 25 2c 2d 34 35 3c 3d
 //  26 27 2e 2f 36 37 3e 3f
 AU2 ARmpRed8x8(AU1 a){return AU2(ABfiM(ABfe(a,2u,3u),a,1u),ABfiM(ABfe(a,3u,3u),ABfe(a,1u,2u),2u));}
//==============================================================================================================================
 #ifdef A_HALF
  AW2 ARmp8x8H(AU1 a){return AW2(ABfe(a,1u,3u),ABfiM(ABfe(a,3u,3u),a,1u));}
  AW2 ARmpRed8x8H(AU1 a){return AW2(ABfiM(ABfe(a,2u,3u),a,1u),ABfiM(ABfe(a,3u,3u),ABfe(a,1u,2u),2u));}
 #endif
#endif
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//
//                                                          REFERENCE
//
//------------------------------------------------------------------------------------------------------------------------------
// IEEE FLOAT RULES
// ================
//  - saturate(NaN)=0, saturate(-INF)=0, saturate(+INF)=1
//  - {+/-}0 * {+/-}INF = NaN
//  - -INF + (+INF) = NaN
//  - {+/-}0 / {+/-}0 = NaN
//  - {+/-}INF / {+/-}INF = NaN
//  - a<(-0) := sqrt(a) = NaN (a=-0.0 won't NaN)
//  - 0 == -0
//  - 4/0 = +INF
//  - 4/-0 = -INF
//  - 4+INF = +INF
//  - 4-INF = -INF
//  - 4*(+INF) = +INF
//  - 4*(-INF) = -INF
//  - -4*(+INF) = -INF
//  - sqrt(+INF) = +INF
//------------------------------------------------------------------------------------------------------------------------------
// FP16 ENCODING
// =============
// fedcba9876543210
// ----------------
// ......mmmmmmmmmm  10-bit mantissa (encodes 11-bit 0.5 to 1.0 except for denormals)
// .eeeee..........  5-bit exponent
// .00000..........  denormals
// .00001..........  -14 exponent
// .11110..........   15 exponent
// .111110000000000  infinity
// .11111nnnnnnnnnn  NaN with n!=0
// s...............  sign
//------------------------------------------------------------------------------------------------------------------------------
// FP16/INT16 ALIASING DENORMAL
// ============================
// 11-bit unsigned integers alias with half float denormal/normal values,
//     1 = 2^(-24) = 1/16777216 ....................... first denormal value
//     2 = 2^(-23)
//   ...
//  1023 = 2^(-14)*(1-2^(-10)) = 2^(-14)*(1-1/1024) ... last denormal value
//  1024 = 2^(-14) = 1/16384 .......................... first normal value that still maps to integers
//  2047 .............................................. last normal value that still maps to integers
// Scaling limits,
//  2^15 = 32768 ...................................... largest power of 2 scaling
// Largest pow2 conversion mapping is at *32768,
//     1 : 2^(-9) = 1/512
//     2 : 1/256
//     4 : 1/128
//     8 : 1/64
//    16 : 1/32
//    32 : 1/16
//    64 : 1/8
//   128 : 1/4
//   256 : 1/2
//   512 : 1
//  1024 : 2
//  2047 : a little less than 4
//==============================================================================================================================
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//
//
//                                                     GPU/CPU PORTABILITY
//
//
//------------------------------------------------------------------------------------------------------------------------------
// This is the GPU implementation.
// See the CPU implementation for docs.
//==============================================================================================================================
#ifdef A_GPU
 #define A_TRUE true
 #define A_FALSE false
 #define A_STATIC
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//                                     VECTOR ARGUMENT/RETURN/INITIALIZATION PORTABILITY
//==============================================================================================================================
 #define retAD2 AD2
 #define retAD3 AD3
 #define retAD4 AD4
 #define retAF2 AF2
 #define retAF3 AF3
 #define retAF4 AF4
 #define retAL2 AL2
 #define retAL3 AL3
 #define retAL4 AL4
 #define retAU2 AU2
 #define retAU3 AU3
 #define retAU4 AU4
//------------------------------------------------------------------------------------------------------------------------------
 #define inAD2 in AD2
 #define inAD3 in AD3
 #define inAD4 in AD4
 #define inAF2 in AF2
 #define inAF3 in AF3
 #define inAF4 in AF4
 #define inAL2 in AL2
 #define inAL3 in AL3
 #define inAL4 in AL4
 #define inAU2 in AU2
 #define inAU3 in AU3
 #define inAU4 in AU4
//------------------------------------------------------------------------------------------------------------------------------
 #define inoutAD2 inout AD2
 #define inoutAD3 inout AD3
 #define inoutAD4 inout AD4
 #define inoutAF2 inout AF2
 #define inoutAF3 inout AF3
 #define inoutAF4 inout AF4
 #define inoutAL2 inout AL2
 #define inoutAL3 inout AL3
 #define inoutAL4 inout AL4
 #define inoutAU2 inout AU2
 #define inoutAU3 inout AU3
 #define inoutAU4 inout AU4
//------------------------------------------------------------------------------------------------------------------------------
 #define outAD2 out AD2
 #define outAD3 out AD3
 #define outAD4 out AD4
 #define outAF2 out AF2
 #define outAF3 out AF3
 #define outAF4 out AF4
 #define outAL2 out AL2
 #define outAL3 out AL3
 #define outAL4 out AL4
 #define outAU2 out AU2
 #define outAU3 out AU3
 #define outAU4 out AU4
//------------------------------------------------------------------------------------------------------------------------------
 #define varAD2(x) AD2 x
 #define varAD3(x) AD3 x
 #define varAD4(x) AD4 x
 #define varAF2(x) AF2 x
 #define varAF3(x) AF3 x
 #define varAF4(x) AF4 x
 #define varAL2(x) AL2 x
 #define varAL3(x) AL3 x
 #define varAL4(x) AL4 x
 #define varAU2(x) AU2 x
 #define varAU3(x) AU3 x
 #define varAU4(x) AU4 x
//------------------------------------------------------------------------------------------------------------------------------
 #define initAD2(x,y) AD2(x,y)
 #define initAD3(x,y,z) AD3(x,y,z)
 #define initAD4(x,y,z,w) AD4(x,y,z,w)
 #define initAF2(x,y) AF2(x,y)
 #define initAF3(x,y,z) AF3(x,y,z)
 #define initAF4(x,y,z,w) AF4(x,y,z,w)
 #define initAL2(x,y) AL2(x,y)
 #define initAL3(x,y,z) AL3(x,y,z)
 #define initAL4(x,y,z,w) AL4(x,y,z,w)
 #define initAU2(x,y) AU2(x,y)
 #define initAU3(x,y,z) AU3(x,y,z)
 #define initAU4(x,y,z,w) AU4(x,y,z,w)
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//                                                     SCALAR RETURN OPS
//==============================================================================================================================
 #define AAbsD1(a) abs(AD1(a))
 #define AAbsF1(a) abs(AF1(a))
//------------------------------------------------------------------------------------------------------------------------------
 #define ACosD1(a) cos(AD1(a))
 #define ACosF1(a) cos(AF1(a))
//------------------------------------------------------------------------------------------------------------------------------
 #define ADotD2(a,b) dot(AD2(a),AD2(b))
 #define ADotD3(a,b) dot(AD3(a),AD3(b))
 #define ADotD4(a,b) dot(AD4(a),AD4(b))
 #define ADotF2(a,b) dot(AF2(a),AF2(b))
 #define ADotF3(a,b) dot(AF3(a),AF3(b))
 #define ADotF4(a,b) dot(AF4(a),AF4(b))
//------------------------------------------------------------------------------------------------------------------------------
 #define AExp2D1(a) exp2(AD1(a))
 #define AExp2F1(a) exp2(AF1(a))
//------------------------------------------------------------------------------------------------------------------------------
 #define AFloorD1(a) floor(AD1(a))
 #define AFloorF1(a) floor(AF1(a))
//------------------------------------------------------------------------------------------------------------------------------
 #define ALog2D1(a) log2(AD1(a))
 #define ALog2F1(a) log2(AF1(a))
//------------------------------------------------------------------------------------------------------------------------------
 #define AMaxD1(a,b) max(a,b)
 #define AMaxF1(a,b) max(a,b)
 #define AMaxL1(a,b) max(a,b)
 #define AMaxU1(a,b) max(a,b)
//------------------------------------------------------------------------------------------------------------------------------
 #define AMinD1(a,b) min(a,b)
 #define AMinF1(a,b) min(a,b)
 #define AMinL1(a,b) min(a,b)
 #define AMinU1(a,b) min(a,b)
//------------------------------------------------------------------------------------------------------------------------------
 #define ASinD1(a) sin(AD1(a))
 #define ASinF1(a) sin(AF1(a))
//------------------------------------------------------------------------------------------------------------------------------
 #define ASqrtD1(a) sqrt(AD1(a))
 #define ASqrtF1(a) sqrt(AF1(a))
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//                                               SCALAR RETURN OPS - DEPENDENT
//==============================================================================================================================
 #define APowD1(a,b) pow(AD1(a),AF1(b))
 #define APowF1(a,b) pow(AF1(a),AF1(b))
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//                                                         VECTOR OPS
//------------------------------------------------------------------------------------------------------------------------------
// These are added as needed for production or prototyping, so not necessarily a complete set.
// They follow a convention of taking in a destination and also returning the destination value to increase utility.
//==============================================================================================================================
 #ifdef A_DUBL
  AD2 opAAbsD2(outAD2 d,inAD2 a){d=abs(a);return d;}
  AD3 opAAbsD3(outAD3 d,inAD3 a){d=abs(a);return d;}
  AD4 opAAbsD4(outAD4 d,inAD4 a){d=abs(a);return d;}
//------------------------------------------------------------------------------------------------------------------------------
  AD2 opAAddD2(outAD2 d,inAD2 a,inAD2 b){d=a+b;return d;}
  AD3 opAAddD3(outAD3 d,inAD3 a,inAD3 b){d=a+b;return d;}
  AD4 opAAddD4(outAD4 d,inAD4 a,inAD4 b){d=a+b;return d;}
//------------------------------------------------------------------------------------------------------------------------------
  AD2 opAAddOneD2(outAD2 d,inAD2 a,AD1 b){d=a+AD2_(b);return d;}
  AD3 opAAddOneD3(outAD3 d,inAD3 a,AD1 b){d=a+AD3_(b);return d;}
  AD4 opAAddOneD4(outAD4 d,inAD4 a,AD1 b){d=a+AD4_(b);return d;}
//------------------------------------------------------------------------------------------------------------------------------
  AD2 opACpyD2(outAD2 d,inAD2 a){d=a;return d;}
  AD3 opACpyD3(outAD3 d,inAD3 a){d=a;return d;}
  AD4 opACpyD4(outAD4 d,inAD4 a){d=a;return d;}
//------------------------------------------------------------------------------------------------------------------------------
  AD2 opALerpD2(outAD2 d,inAD2 a,inAD2 b,inAD2 c){d=ALerpD2(a,b,c);return d;}
  AD3 opALerpD3(outAD3 d,inAD3 a,inAD3 b,inAD3 c){d=ALerpD3(a,b,c);return d;}
  AD4 opALerpD4(outAD4 d,inAD4 a,inAD4 b,inAD4 c){d=ALerpD4(a,b,c);return d;}
//------------------------------------------------------------------------------------------------------------------------------
  AD2 opALerpOneD2(outAD2 d,inAD2 a,inAD2 b,AD1 c){d=ALerpD2(a,b,AD2_(c));return d;}
  AD3 opALerpOneD3(outAD3 d,inAD3 a,inAD3 b,AD1 c){d=ALerpD3(a,b,AD3_(c));return d;}
  AD4 opALerpOneD4(outAD4 d,inAD4 a,inAD4 b,AD1 c){d=ALerpD4(a,b,AD4_(c));return d;}
//------------------------------------------------------------------------------------------------------------------------------
  AD2 opAMaxD2(outAD2 d,inAD2 a,inAD2 b){d=max(a,b);return d;}
  AD3 opAMaxD3(outAD3 d,inAD3 a,inAD3 b){d=max(a,b);return d;}
  AD4 opAMaxD4(outAD4 d,inAD4 a,inAD4 b){d=max(a,b);return d;}
//------------------------------------------------------------------------------------------------------------------------------
  AD2 opAMinD2(outAD2 d,inAD2 a,inAD2 b){d=min(a,b);return d;}
  AD3 opAMinD3(outAD3 d,inAD3 a,inAD3 b){d=min(a,b);return d;}
  AD4 opAMinD4(outAD4 d,inAD4 a,inAD4 b){d=min(a,b);return d;}
//------------------------------------------------------------------------------------------------------------------------------
  AD2 opAMulD2(outAD2 d,inAD2 a,inAD2 b){d=a*b;return d;}
  AD3 opAMulD3(outAD3 d,inAD3 a,inAD3 b){d=a*b;return d;}
  AD4 opAMulD4(outAD4 d,inAD4 a,inAD4 b){d=a*b;return d;}
//------------------------------------------------------------------------------------------------------------------------------
  AD2 opAMulOneD2(outAD2 d,inAD2 a,AD1 b){d=a*AD2_(b);return d;}
  AD3 opAMulOneD3(outAD3 d,inAD3 a,AD1 b){d=a*AD3_(b);return d;}
  AD4 opAMulOneD4(outAD4 d,inAD4 a,AD1 b){d=a*AD4_(b);return d;}
//------------------------------------------------------------------------------------------------------------------------------
  AD2 opANegD2(outAD2 d,inAD2 a){d=-a;return d;}
  AD3 opANegD3(outAD3 d,inAD3 a){d=-a;return d;}
  AD4 opANegD4(outAD4 d,inAD4 a){d=-a;return d;}
//------------------------------------------------------------------------------------------------------------------------------
  AD2 opARcpD2(outAD2 d,inAD2 a){d=ARcpD2(a);return d;}
  AD3 opARcpD3(outAD3 d,inAD3 a){d=ARcpD3(a);return d;}
  AD4 opARcpD4(outAD4 d,inAD4 a){d=ARcpD4(a);return d;}
 #endif
//==============================================================================================================================
 AF2 opAAbsF2(outAF2 d,inAF2 a){d=abs(a);return d;}
 AF3 opAAbsF3(outAF3 d,inAF3 a){d=abs(a);return d;}
 AF4 opAAbsF4(outAF4 d,inAF4 a){d=abs(a);return d;}
//------------------------------------------------------------------------------------------------------------------------------
 AF2 opAAddF2(outAF2 d,inAF2 a,inAF2 b){d=a+b;return d;}
 AF3 opAAddF3(outAF3 d,inAF3 a,inAF3 b){d=a+b;return d;}
 AF4 opAAddF4(outAF4 d,inAF4 a,inAF4 b){d=a+b;return d;}
//------------------------------------------------------------------------------------------------------------------------------
 AF2 opAAddOneF2(outAF2 d,inAF2 a,AF1 b){d=a+AF2_(b);return d;}
 AF3 opAAddOneF3(outAF3 d,inAF3 a,AF1 b){d=a+AF3_(b);return d;}
 AF4 opAAddOneF4(outAF4 d,inAF4 a,AF1 b){d=a+AF4_(b);return d;}
//------------------------------------------------------------------------------------------------------------------------------
 AF2 opACpyF2(outAF2 d,inAF2 a){d=a;return d;}
 AF3 opACpyF3(outAF3 d,inAF3 a){d=a;return d;}
 AF4 opACpyF4(outAF4 d,inAF4 a){d=a;return d;}
//------------------------------------------------------------------------------------------------------------------------------
 AF2 opALerpF2(outAF2 d,inAF2 a,inAF2 b,inAF2 c){d=ALerpF2(a,b,c);return d;}
 AF3 opALerpF3(outAF3 d,inAF3 a,inAF3 b,inAF3 c){d=ALerpF3(a,b,c);return d;}
 AF4 opALerpF4(outAF4 d,inAF4 a,inAF4 b,inAF4 c){d=ALerpF4(a,b,c);return d;}
//------------------------------------------------------------------------------------------------------------------------------
 AF2 opALerpOneF2(outAF2 d,inAF2 a,inAF2 b,AF1 c){d=ALerpF2(a,b,AF2_(c));return d;}
 AF3 opALerpOneF3(outAF3 d,inAF3 a,inAF3 b,AF1 c){d=ALerpF3(a,b,AF3_(c));return d;}
 AF4 opALerpOneF4(outAF4 d,inAF4 a,inAF4 b,AF1 c){d=ALerpF4(a,b,AF4_(c));return d;}
//------------------------------------------------------------------------------------------------------------------------------
 AF2 opAMaxF2(outAF2 d,inAF2 a,inAF2 b){d=max(a,b);return d;}
 AF3 opAMaxF3(outAF3 d,inAF3 a,inAF3 b){d=max(a,b);return d;}
 AF4 opAMaxF4(outAF4 d,inAF4 a,inAF4 b){d=max(a,b);return d;}
//------------------------------------------------------------------------------------------------------------------------------
 AF2 opAMinF2(outAF2 d,inAF2 a,inAF2 b){d=min(a,b);return d;}
 AF3 opAMinF3(outAF3 d,inAF3 a,inAF3 b){d=min(a,b);return d;}
 AF4 opAMinF4(outAF4 d,inAF4 a,inAF4 b){d=min(a,b);return d;}
//------------------------------------------------------------------------------------------------------------------------------
 AF2 opAMulF2(outAF2 d,inAF2 a,inAF2 b){d=a*b;return d;}
 AF3 opAMulF3(outAF3 d,inAF3 a,inAF3 b){d=a*b;return d;}
 AF4 opAMulF4(outAF4 d,inAF4 a,inAF4 b){d=a*b;return d;}
//------------------------------------------------------------------------------------------------------------------------------
 AF2 opAMulOneF2(outAF2 d,inAF2 a,AF1 b){d=a*AF2_(b);return d;}
 AF3 opAMulOneF3(outAF3 d,inAF3 a,AF1 b){d=a*AF3_(b);return d;}
 AF4 opAMulOneF4(outAF4 d,inAF4 a,AF1 b){d=a*AF4_(b);return d;}
//------------------------------------------------------------------------------------------------------------------------------
 AF2 opANegF2(outAF2 d,inAF2 a){d=-a;return d;}
 AF3 opANegF3(outAF3 d,inAF3 a){d=-a;return d;}
 AF4 opANegF4(outAF4 d,inAF4 a){d=-a;return d;}
//------------------------------------------------------------------------------------------------------------------------------
 AF2 opARcpF2(outAF2 d,inAF2 a){d=ARcpF2(a);return d;}
 AF3 opARcpF3(outAF3 d,inAF3 a){d=ARcpF3(a);return d;}
 AF4 opARcpF4(outAF4 d,inAF4 a){d=ARcpF4(a);return d;}
#endif

//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//
//
//                    AMD FidelityFX SUPER RESOLUTION [FSR 1] ::: SPATIAL SCALING & EXTRAS - v1.20210629
//
//
//------------------------------------------------------------------------------------------------------------------------------
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//------------------------------------------------------------------------------------------------------------------------------
// FidelityFX Super Resolution Sample
//
// Copyright (c) 2021 Advanced Micro Devices, Inc. All rights reserved.
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files(the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and / or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions :
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.
//------------------------------------------------------------------------------------------------------------------------------
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//------------------------------------------------------------------------------------------------------------------------------
// ABOUT
// =====
// FSR is a collection of algorithms relating to generating a higher resolution image.
// This specific header focuses on single-image non-temporal image scaling, and related tools.
//
// The core functions are EASU and RCAS:
//  [EASU] Edge Adaptive Spatial Upsampling ....... 1x to 4x area range spatial scaling, clamped adaptive elliptical filter.
//  [RCAS] Robust Contrast Adaptive Sharpening .... A non-scaling variation on CAS.
// RCAS needs to be applied after EASU as a separate pass.
//
// Optional utility functions are:
//  [LFGA] Linear Film Grain Applicator ........... Tool to apply film grain after scaling.
//  [SRTM] Simple Reversible Tone-Mapper .......... Linear HDR {0 to FP16_MAX} to {0 to 1} and back.
//  [TEPD] Temporal Energy Preserving Dither ...... Temporally energy preserving dithered {0 to 1} linear to gamma 2.0 conversion.
// See each individual sub-section for inline documentation.
//------------------------------------------------------------------------------------------------------------------------------
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//------------------------------------------------------------------------------------------------------------------------------
// FUNCTION PERMUTATIONS
// =====================
// *F() ..... Single item computation with 32-bit.
// *H() ..... Single item computation with 16-bit, with packing (aka two 16-bit ops in parallel) when possible.
// *Hx2() ... Processing two items in parallel with 16-bit, easier packing.
//            Not all interfaces in this file have a *Hx2() form.
//==============================================================================================================================
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//
//                                        FSR - [EASU] EDGE ADAPTIVE SPATIAL UPSAMPLING
//
//------------------------------------------------------------------------------------------------------------------------------
// EASU provides a high quality spatial-only scaling at relatively low cost.
// Meaning EASU is appropiate for laptops and other low-end GPUs.
// Quality from 1x to 4x area scaling is good.
//------------------------------------------------------------------------------------------------------------------------------
// The scalar uses a modified fast approximation to the standard lanczos(size=2) kernel.
// EASU runs in a single pass, so it applies a directionally and anisotropically adaptive radial lanczos.
// This is also kept as simple as possible to have minimum runtime.
//------------------------------------------------------------------------------------------------------------------------------
// The lanzcos filter has negative lobes, so by itself it will introduce ringing.
// To remove all ringing, the algorithm uses the nearest 2x2 input texels as a neighborhood,
// and limits output to the minimum and maximum of that neighborhood.
//------------------------------------------------------------------------------------------------------------------------------
// Input image requirements:
//
// Color needs to be encoded as 3 channel[red, green, blue](e.g.XYZ not supported)
// Each channel needs to be in the range[0, 1]
// Any color primaries are supported
// Display / tonemapping curve needs to be as if presenting to sRGB display or similar(e.g.Gamma 2.0)
// There should be no banding in the input
// There should be no high amplitude noise in the input
// There should be no noise in the input that is not at input pixel granularity
// For performance purposes, use 32bpp formats
//------------------------------------------------------------------------------------------------------------------------------
// Best to apply EASU at the end of the frame after tonemapping
// but before film grain or composite of the UI.
//------------------------------------------------------------------------------------------------------------------------------
// Example of including this header for D3D HLSL :
//
//  #define A_GPU 1
//  #define A_HLSL 1
//  #define A_HALF 1
//  #include "ffx_a.h"
//  #define FSR_EASU_H 1
//  #define FSR_RCAS_H 1
//  //declare input callbacks
//  #include "ffx_fsr1.h"
//
// Example of including this header for Vulkan GLSL :
//
//  #define A_GPU 1
//  #define A_GLSL 1
//  #define A_HALF 1
//  #include "ffx_a.h"
//  #define FSR_EASU_H 1
//  #define FSR_RCAS_H 1
//  //declare input callbacks
//  #include "ffx_fsr1.h"
//
// Example of including this header for Vulkan HLSL :
//
//  #define A_GPU 1
//  #define A_HLSL 1
//  #define A_HLSL_6_2 1
//  #define A_NO_16_BIT_CAST 1
//  #define A_HALF 1
//  #include "ffx_a.h"
//  #define FSR_EASU_H 1
//  #define FSR_RCAS_H 1
//  //declare input callbacks
//  #include "ffx_fsr1.h"
//
//  Example of declaring the required input callbacks for GLSL :
//  The callbacks need to gather4 for each color channel using the specified texture coordinate 'p'.
//  EASU uses gather4 to reduce position computation logic and for free Arrays of Structures to Structures of Arrays conversion.
//
//  AH4 FsrEasuRH(AF2 p){return AH4(textureGather(sampler2D(tex,sam),p,0));}
//  AH4 FsrEasuGH(AF2 p){return AH4(textureGather(sampler2D(tex,sam),p,1));}
//  AH4 FsrEasuBH(AF2 p){return AH4(textureGather(sampler2D(tex,sam),p,2));}
//  ...
//  The FsrEasuCon function needs to be called from the CPU or GPU to set up constants.
//  The difference in viewport and input image size is there to support Dynamic Resolution Scaling.
//  To use FsrEasuCon() on the CPU, define A_CPU before including ffx_a and ffx_fsr1.
//  Including a GPU example here, the 'con0' through 'con3' values would be stored out to a constant buffer.
//  AU4 con0,con1,con2,con3;
//  FsrEasuCon(con0,con1,con2,con3,
//    1920.0,1080.0,  // Viewport size (top left aligned) in the input image which is to be scaled.
//    3840.0,2160.0,  // The size of the input image.
//    2560.0,1440.0); // The output resolution.
//==============================================================================================================================
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//                                                      CONSTANT SETUP
//==============================================================================================================================
// Call to setup required constant values (works on CPU or GPU).
A_STATIC void FsrEasuCon(
outAU4 con0,
outAU4 con1,
outAU4 con2,
outAU4 con3,
// This the rendered image resolution being upscaled
AF1 inputViewportInPixelsX,
AF1 inputViewportInPixelsY,
// This is the resolution of the resource containing the input image (useful for dynamic resolution)
AF1 inputSizeInPixelsX,
AF1 inputSizeInPixelsY,
// This is the display resolution which the input image gets upscaled to
AF1 outputSizeInPixelsX,
AF1 outputSizeInPixelsY){
 // Output integer position to a pixel position in viewport.
 con0[0]=AU1_AF1(inputViewportInPixelsX*ARcpF1(outputSizeInPixelsX));
 con0[1]=AU1_AF1(inputViewportInPixelsY*ARcpF1(outputSizeInPixelsY));
 con0[2]=AU1_AF1(AF1_(0.5)*inputViewportInPixelsX*ARcpF1(outputSizeInPixelsX)-AF1_(0.5));
 con0[3]=AU1_AF1(AF1_(0.5)*inputViewportInPixelsY*ARcpF1(outputSizeInPixelsY)-AF1_(0.5));
 // Viewport pixel position to normalized image space.
 // This is used to get upper-left of 'F' tap.
 con1[0]=AU1_AF1(ARcpF1(inputSizeInPixelsX));
 con1[1]=AU1_AF1(ARcpF1(inputSizeInPixelsY));
 // Centers of gather4, first offset from upper-left of 'F'.
 //      +---+---+
 //      |   |   |
 //      +--(0)--+
 //      | b | c |
 //  +---F---+---+---+
 //  | e | f | g | h |
 //  +--(1)--+--(2)--+
 //  | i | j | k | l |
 //  +---+---+---+---+
 //      | n | o |
 //      +--(3)--+
 //      |   |   |
 //      +---+---+
 con1[2]=AU1_AF1(AF1_( 1.0)*ARcpF1(inputSizeInPixelsX));
 con1[3]=AU1_AF1(AF1_(-1.0)*ARcpF1(inputSizeInPixelsY));
 // These are from (0) instead of 'F'.
 con2[0]=AU1_AF1(AF1_(-1.0)*ARcpF1(inputSizeInPixelsX));
 con2[1]=AU1_AF1(AF1_( 2.0)*ARcpF1(inputSizeInPixelsY));
 con2[2]=AU1_AF1(AF1_( 1.0)*ARcpF1(inputSizeInPixelsX));
 con2[3]=AU1_AF1(AF1_( 2.0)*ARcpF1(inputSizeInPixelsY));
 con3[0]=AU1_AF1(AF1_( 0.0)*ARcpF1(inputSizeInPixelsX));
 con3[1]=AU1_AF1(AF1_( 4.0)*ARcpF1(inputSizeInPixelsY));
 con3[2]=con3[3]=0;}

//If the an offset into the input image resource
A_STATIC void FsrEasuConOffset(
    outAU4 con0,
    outAU4 con1,
    outAU4 con2,
    outAU4 con3,
    // This the rendered image resolution being upscaled
    AF1 inputViewportInPixelsX,
    AF1 inputViewportInPixelsY,
    // This is the resolution of the resource containing the input image (useful for dynamic resolution)
    AF1 inputSizeInPixelsX,
    AF1 inputSizeInPixelsY,
    // This is the display resolution which the input image gets upscaled to
    AF1 outputSizeInPixelsX,
    AF1 outputSizeInPixelsY,
    // This is the input image offset into the resource containing it (useful for dynamic resolution)
    AF1 inputOffsetInPixelsX,
    AF1 inputOffsetInPixelsY) {
    FsrEasuCon(con0, con1, con2, con3, inputViewportInPixelsX, inputViewportInPixelsY, inputSizeInPixelsX, inputSizeInPixelsY, outputSizeInPixelsX, outputSizeInPixelsY);
    con0[2] = AU1_AF1(AF1_(0.5) * inputViewportInPixelsX * ARcpF1(outputSizeInPixelsX) - AF1_(0.5) + inputOffsetInPixelsX);
    con0[3] = AU1_AF1(AF1_(0.5) * inputViewportInPixelsY * ARcpF1(outputSizeInPixelsY) - AF1_(0.5) + inputOffsetInPixelsY);
}
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//                                                   NON-PACKED 32-BIT VERSION
//==============================================================================================================================
#if defined(A_GPU)&&defined(FSR_EASU_F)
 // Input callback prototypes, need to be implemented by calling shader
 AF4 FsrEasuRF(AF2 p);
 AF4 FsrEasuGF(AF2 p);
 AF4 FsrEasuBF(AF2 p);
//------------------------------------------------------------------------------------------------------------------------------
 // Filtering for a given tap for the scalar.
 void FsrEasuTapF(
 inout AF3 aC, // Accumulated color, with negative lobe.
 inout AF1 aW, // Accumulated weight.
 AF2 off, // Pixel offset from resolve position to tap.
 AF2 dir, // Gradient direction.
 AF2 len, // Length.
 AF1 lob, // Negative lobe strength.
 AF1 clp, // Clipping point.
 AF3 c){ // Tap color.
  // Rotate offset by direction.
  AF2 v;
  v.x=(off.x*( dir.x))+(off.y*dir.y);
  v.y=(off.x*(-dir.y))+(off.y*dir.x);
  // Anisotropy.
  v*=len;
  // Compute distance^2.
  AF1 d2=v.x*v.x+v.y*v.y;
  // Limit to the window as at corner, 2 taps can easily be outside.
  d2=min(d2,clp);
  // Approximation of lancos2 without sin() or rcp(), or sqrt() to get x.
  //  (25/16 * (2/5 * x^2 - 1)^2 - (25/16 - 1)) * (1/4 * x^2 - 1)^2
  //  |_______________________________________|   |_______________|
  //                   base                             window
  // The general form of the 'base' is,
  //  (a*(b*x^2-1)^2-(a-1))
  // Where 'a=1/(2*b-b^2)' and 'b' moves around the negative lobe.
  AF1 wB=AF1_(2.0/5.0)*d2+AF1_(-1.0);
  AF1 wA=lob*d2+AF1_(-1.0);
  wB*=wB;
  wA*=wA;
  wB=AF1_(25.0/16.0)*wB+AF1_(-(25.0/16.0-1.0));
  AF1 w=wB*wA;
  // Do weighted average.
  aC+=c*w;aW+=w;}
//------------------------------------------------------------------------------------------------------------------------------
 // Accumulate direction and length.
 void FsrEasuSetF(
 inout AF2 dir,
 inout AF1 len,
 AF2 pp,
 AP1 biS,AP1 biT,AP1 biU,AP1 biV,
 AF1 lA,AF1 lB,AF1 lC,AF1 lD,AF1 lE){
  // Compute bilinear weight, branches factor out as predicates are compiler time immediates.
  //  s t
  //  u v
  AF1 w = AF1_(0.0);
  if(biS)w=(AF1_(1.0)-pp.x)*(AF1_(1.0)-pp.y);
  if(biT)w=           pp.x *(AF1_(1.0)-pp.y);
  if(biU)w=(AF1_(1.0)-pp.x)*           pp.y ;
  if(biV)w=           pp.x *           pp.y ;
  // Direction is the '+' diff.
  //    a
  //  b c d
  //    e
  // Then takes magnitude from abs average of both sides of 'c'.
  // Length converts gradient reversal to 0, smoothly to non-reversal at 1, shaped, then adding horz and vert terms.
  AF1 dc=lD-lC;
  AF1 cb=lC-lB;
  AF1 lenX=max(abs(dc),abs(cb));
  lenX=APrxLoRcpF1(lenX);
  AF1 dirX=lD-lB;
  dir.x+=dirX*w;
  lenX=ASatF1(abs(dirX)*lenX);
  lenX*=lenX;
  len+=lenX*w;
  // Repeat for the y axis.
  AF1 ec=lE-lC;
  AF1 ca=lC-lA;
  AF1 lenY=max(abs(ec),abs(ca));
  lenY=APrxLoRcpF1(lenY);
  AF1 dirY=lE-lA;
  dir.y+=dirY*w;
  lenY=ASatF1(abs(dirY)*lenY);
  lenY*=lenY;
  len+=lenY*w;}
//------------------------------------------------------------------------------------------------------------------------------
 void FsrEasuF(
 out AF3 pix,
 AU2 ip, // Integer pixel position in output.
 AU4 con0, // Constants generated by FsrEasuCon().
 AU4 con1,
 AU4 con2,
 AU4 con3){
//------------------------------------------------------------------------------------------------------------------------------
  // Get position of 'f'.
  AF2 pp=AF2(ip)*AF2_AU2(con0.xy)+AF2_AU2(con0.zw);
  AF2 fp=floor(pp);
  pp-=fp;
//------------------------------------------------------------------------------------------------------------------------------
  // 12-tap kernel.
  //    b c
  //  e f g h
  //  i j k l
  //    n o
  // Gather 4 ordering.
  //  a b
  //  r g
  // For packed FP16, need either {rg} or {ab} so using the following setup for gather in all versions,
  //    a b    <- unused (z)
  //    r g
  //  a b a b
  //  r g r g
  //    a b
  //    r g    <- unused (z)
  // Allowing dead-code removal to remove the 'z's.
  AF2 p0=fp*AF2_AU2(con1.xy)+AF2_AU2(con1.zw);
  // These are from p0 to avoid pulling two constants on pre-Navi hardware.
  AF2 p1=p0+AF2_AU2(con2.xy);
  AF2 p2=p0+AF2_AU2(con2.zw);
  AF2 p3=p0+AF2_AU2(con3.xy);
  AF4 bczzR=FsrEasuRF(p0);
  AF4 bczzG=FsrEasuGF(p0);
  AF4 bczzB=FsrEasuBF(p0);
  AF4 ijfeR=FsrEasuRF(p1);
  AF4 ijfeG=FsrEasuGF(p1);
  AF4 ijfeB=FsrEasuBF(p1);
  AF4 klhgR=FsrEasuRF(p2);
  AF4 klhgG=FsrEasuGF(p2);
  AF4 klhgB=FsrEasuBF(p2);
  AF4 zzonR=FsrEasuRF(p3);
  AF4 zzonG=FsrEasuGF(p3);
  AF4 zzonB=FsrEasuBF(p3);
//------------------------------------------------------------------------------------------------------------------------------
  // Simplest multi-channel approximate luma possible (luma times 2, in 2 FMA/MAD).
  AF4 bczzL=bczzB*AF4_(0.5)+(bczzR*AF4_(0.5)+bczzG);
  AF4 ijfeL=ijfeB*AF4_(0.5)+(ijfeR*AF4_(0.5)+ijfeG);
  AF4 klhgL=klhgB*AF4_(0.5)+(klhgR*AF4_(0.5)+klhgG);
  AF4 zzonL=zzonB*AF4_(0.5)+(zzonR*AF4_(0.5)+zzonG);
  // Rename.
  AF1 bL=bczzL.x;
  AF1 cL=bczzL.y;
  AF1 iL=ijfeL.x;
  AF1 jL=ijfeL.y;
  AF1 fL=ijfeL.z;
  AF1 eL=ijfeL.w;
  AF1 kL=klhgL.x;
  AF1 lL=klhgL.y;
  AF1 hL=klhgL.z;
  AF1 gL=klhgL.w;
  AF1 oL=zzonL.z;
  AF1 nL=zzonL.w;
  // Accumulate for bilinear interpolation.
  AF2 dir=AF2_(0.0);
  AF1 len=AF1_(0.0);
  FsrEasuSetF(dir,len,pp,true, false,false,false,bL,eL,fL,gL,jL);
  FsrEasuSetF(dir,len,pp,false,true ,false,false,cL,fL,gL,hL,kL);
  FsrEasuSetF(dir,len,pp,false,false,true ,false,fL,iL,jL,kL,nL);
  FsrEasuSetF(dir,len,pp,false,false,false,true ,gL,jL,kL,lL,oL);
//------------------------------------------------------------------------------------------------------------------------------
  // Normalize with approximation, and cleanup close to zero.
  AF2 dir2=dir*dir;
  AF1 dirR=dir2.x+dir2.y;
  AP1 zro=dirR<AF1_(1.0/32768.0);
  dirR=APrxLoRsqF1(dirR);
  dirR=zro?AF1_(1.0):dirR;
  dir.x=zro?AF1_(1.0):dir.x;
  dir*=AF2_(dirR);
  // Transform from {0 to 2} to {0 to 1} range, and shape with square.
  len=len*AF1_(0.5);
  len*=len;
  // Stretch kernel {1.0 vert|horz, to sqrt(2.0) on diagonal}.
  AF1 stretch=(dir.x*dir.x+dir.y*dir.y)*APrxLoRcpF1(max(abs(dir.x),abs(dir.y)));
  // Anisotropic length after rotation,
  //  x := 1.0 lerp to 'stretch' on edges
  //  y := 1.0 lerp to 2x on edges
  AF2 len2=AF2(AF1_(1.0)+(stretch-AF1_(1.0))*len,AF1_(1.0)+AF1_(-0.5)*len);
  // Based on the amount of 'edge',
  // the window shifts from +/-{sqrt(2.0) to slightly beyond 2.0}.
  AF1 lob=AF1_(0.5)+AF1_((1.0/4.0-0.04)-0.5)*len;
  // Set distance^2 clipping point to the end of the adjustable window.
  AF1 clp=APrxLoRcpF1(lob);
//------------------------------------------------------------------------------------------------------------------------------
  // Accumulation mixed with min/max of 4 nearest.
  //    b c
  //  e f g h
  //  i j k l
  //    n o
  AF3 min4=min(AMin3F3(AF3(ijfeR.z,ijfeG.z,ijfeB.z),AF3(klhgR.w,klhgG.w,klhgB.w),AF3(ijfeR.y,ijfeG.y,ijfeB.y)),
               AF3(klhgR.x,klhgG.x,klhgB.x));
  AF3 max4=max(AMax3F3(AF3(ijfeR.z,ijfeG.z,ijfeB.z),AF3(klhgR.w,klhgG.w,klhgB.w),AF3(ijfeR.y,ijfeG.y,ijfeB.y)),
               AF3(klhgR.x,klhgG.x,klhgB.x));
  // Accumulation.
  AF3 aC=AF3_(0.0);
  AF1 aW=AF1_(0.0);
  FsrEasuTapF(aC,aW,AF2( 0.0,-1.0)-pp,dir,len2,lob,clp,AF3(bczzR.x,bczzG.x,bczzB.x)); // b
  FsrEasuTapF(aC,aW,AF2( 1.0,-1.0)-pp,dir,len2,lob,clp,AF3(bczzR.y,bczzG.y,bczzB.y)); // c
  FsrEasuTapF(aC,aW,AF2(-1.0, 1.0)-pp,dir,len2,lob,clp,AF3(ijfeR.x,ijfeG.x,ijfeB.x)); // i
  FsrEasuTapF(aC,aW,AF2( 0.0, 1.0)-pp,dir,len2,lob,clp,AF3(ijfeR.y,ijfeG.y,ijfeB.y)); // j
  FsrEasuTapF(aC,aW,AF2( 0.0, 0.0)-pp,dir,len2,lob,clp,AF3(ijfeR.z,ijfeG.z,ijfeB.z)); // f
  FsrEasuTapF(aC,aW,AF2(-1.0, 0.0)-pp,dir,len2,lob,clp,AF3(ijfeR.w,ijfeG.w,ijfeB.w)); // e
  FsrEasuTapF(aC,aW,AF2( 1.0, 1.0)-pp,dir,len2,lob,clp,AF3(klhgR.x,klhgG.x,klhgB.x)); // k
  FsrEasuTapF(aC,aW,AF2( 2.0, 1.0)-pp,dir,len2,lob,clp,AF3(klhgR.y,klhgG.y,klhgB.y)); // l
  FsrEasuTapF(aC,aW,AF2( 2.0, 0.0)-pp,dir,len2,lob,clp,AF3(klhgR.z,klhgG.z,klhgB.z)); // h
  FsrEasuTapF(aC,aW,AF2( 1.0, 0.0)-pp,dir,len2,lob,clp,AF3(klhgR.w,klhgG.w,klhgB.w)); // g
  FsrEasuTapF(aC,aW,AF2( 1.0, 2.0)-pp,dir,len2,lob,clp,AF3(zzonR.z,zzonG.z,zzonB.z)); // o
  FsrEasuTapF(aC,aW,AF2( 0.0, 2.0)-pp,dir,len2,lob,clp,AF3(zzonR.w,zzonG.w,zzonB.w)); // n
//------------------------------------------------------------------------------------------------------------------------------
  // Normalize and dering.
  pix=min(max4,max(min4,aC*AF3_(ARcpF1(aW))));}
#endif
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//                                                    PACKED 16-BIT VERSION
//==============================================================================================================================
#if defined(A_GPU)&&defined(A_HALF)&&defined(FSR_EASU_H)
// Input callback prototypes, need to be implemented by calling shader
 AH4 FsrEasuRH(AF2 p);
 AH4 FsrEasuGH(AF2 p);
 AH4 FsrEasuBH(AF2 p);
//------------------------------------------------------------------------------------------------------------------------------
 // This runs 2 taps in parallel.
 void FsrEasuTapH(
 inout AH2 aCR,inout AH2 aCG,inout AH2 aCB,
 inout AH2 aW,
 AH2 offX,AH2 offY,
 AH2 dir,
 AH2 len,
 AH1 lob,
 AH1 clp,
 AH2 cR,AH2 cG,AH2 cB){
  AH2 vX,vY;
  vX=offX*  dir.xx +offY*dir.yy;
  vY=offX*(-dir.yy)+offY*dir.xx;
  vX*=len.x;vY*=len.y;
  AH2 d2=vX*vX+vY*vY;
  d2=min(d2,AH2_(clp));
  AH2 wB=AH2_(2.0/5.0)*d2+AH2_(-1.0);
  AH2 wA=AH2_(lob)*d2+AH2_(-1.0);
  wB*=wB;
  wA*=wA;
  wB=AH2_(25.0/16.0)*wB+AH2_(-(25.0/16.0-1.0));
  AH2 w=wB*wA;
  aCR+=cR*w;aCG+=cG*w;aCB+=cB*w;aW+=w;}
//------------------------------------------------------------------------------------------------------------------------------
 // This runs 2 taps in parallel.
 void FsrEasuSetH(
 inout AH2 dirPX,inout AH2 dirPY,
 inout AH2 lenP,
 AH2 pp,
 AP1 biST,AP1 biUV,
 AH2 lA,AH2 lB,AH2 lC,AH2 lD,AH2 lE){
  AH2 w = AH2_(0.0);
  if(biST)w=(AH2(1.0,0.0)+AH2(-pp.x,pp.x))*AH2_(AH1_(1.0)-pp.y);
  if(biUV)w=(AH2(1.0,0.0)+AH2(-pp.x,pp.x))*AH2_(          pp.y);
  // ABS is not free in the packed FP16 path.
  AH2 dc=lD-lC;
  AH2 cb=lC-lB;
  AH2 lenX=max(abs(dc),abs(cb));
  lenX=ARcpH2(lenX);
  AH2 dirX=lD-lB;
  dirPX+=dirX*w;
  lenX=ASatH2(abs(dirX)*lenX);
  lenX*=lenX;
  lenP+=lenX*w;
  AH2 ec=lE-lC;
  AH2 ca=lC-lA;
  AH2 lenY=max(abs(ec),abs(ca));
  lenY=ARcpH2(lenY);
  AH2 dirY=lE-lA;
  dirPY+=dirY*w;
  lenY=ASatH2(abs(dirY)*lenY);
  lenY*=lenY;
  lenP+=lenY*w;}
//------------------------------------------------------------------------------------------------------------------------------
 void FsrEasuH(
 out AH3 pix,
 AU2 ip,
 AU4 con0,
 AU4 con1,
 AU4 con2,
 AU4 con3){
//------------------------------------------------------------------------------------------------------------------------------
  AF2 pp=AF2(ip)*AF2_AU2(con0.xy)+AF2_AU2(con0.zw);
  AF2 fp=floor(pp);
  pp-=fp;
  AH2 ppp=AH2(pp);
//------------------------------------------------------------------------------------------------------------------------------
  AF2 p0=fp*AF2_AU2(con1.xy)+AF2_AU2(con1.zw);
  AF2 p1=p0+AF2_AU2(con2.xy);
  AF2 p2=p0+AF2_AU2(con2.zw);
  AF2 p3=p0+AF2_AU2(con3.xy);
  AH4 bczzR=FsrEasuRH(p0);
  AH4 bczzG=FsrEasuGH(p0);
  AH4 bczzB=FsrEasuBH(p0);
  AH4 ijfeR=FsrEasuRH(p1);
  AH4 ijfeG=FsrEasuGH(p1);
  AH4 ijfeB=FsrEasuBH(p1);
  AH4 klhgR=FsrEasuRH(p2);
  AH4 klhgG=FsrEasuGH(p2);
  AH4 klhgB=FsrEasuBH(p2);
  AH4 zzonR=FsrEasuRH(p3);
  AH4 zzonG=FsrEasuGH(p3);
  AH4 zzonB=FsrEasuBH(p3);
//------------------------------------------------------------------------------------------------------------------------------
  AH4 bczzL=bczzB*AH4_(0.5)+(bczzR*AH4_(0.5)+bczzG);
  AH4 ijfeL=ijfeB*AH4_(0.5)+(ijfeR*AH4_(0.5)+ijfeG);
  AH4 klhgL=klhgB*AH4_(0.5)+(klhgR*AH4_(0.5)+klhgG);
  AH4 zzonL=zzonB*AH4_(0.5)+(zzonR*AH4_(0.5)+zzonG);
  AH1 bL=bczzL.x;
  AH1 cL=bczzL.y;
  AH1 iL=ijfeL.x;
  AH1 jL=ijfeL.y;
  AH1 fL=ijfeL.z;
  AH1 eL=ijfeL.w;
  AH1 kL=klhgL.x;
  AH1 lL=klhgL.y;
  AH1 hL=klhgL.z;
  AH1 gL=klhgL.w;
  AH1 oL=zzonL.z;
  AH1 nL=zzonL.w;
  // This part is different, accumulating 2 taps in parallel.
  AH2 dirPX=AH2_(0.0);
  AH2 dirPY=AH2_(0.0);
  AH2 lenP=AH2_(0.0);
  FsrEasuSetH(dirPX,dirPY,lenP,ppp,true, false,AH2(bL,cL),AH2(eL,fL),AH2(fL,gL),AH2(gL,hL),AH2(jL,kL));
  FsrEasuSetH(dirPX,dirPY,lenP,ppp,false,true ,AH2(fL,gL),AH2(iL,jL),AH2(jL,kL),AH2(kL,lL),AH2(nL,oL));
  AH2 dir=AH2(dirPX.r+dirPX.g,dirPY.r+dirPY.g);
  AH1 len=lenP.r+lenP.g;
//------------------------------------------------------------------------------------------------------------------------------
  AH2 dir2=dir*dir;
  AH1 dirR=dir2.x+dir2.y;
  AP1 zro=dirR<AH1_(1.0/32768.0);
  dirR=APrxLoRsqH1(dirR);
  dirR=zro?AH1_(1.0):dirR;
  dir.x=zro?AH1_(1.0):dir.x;
  dir*=AH2_(dirR);
  len=len*AH1_(0.5);
  len*=len;
  AH1 stretch=(dir.x*dir.x+dir.y*dir.y)*APrxLoRcpH1(max(abs(dir.x),abs(dir.y)));
  AH2 len2=AH2(AH1_(1.0)+(stretch-AH1_(1.0))*len,AH1_(1.0)+AH1_(-0.5)*len);
  AH1 lob=AH1_(0.5)+AH1_((1.0/4.0-0.04)-0.5)*len;
  AH1 clp=APrxLoRcpH1(lob);
//------------------------------------------------------------------------------------------------------------------------------
  // FP16 is different, using packed trick to do min and max in same operation.
  AH2 bothR=max(max(AH2(-ijfeR.z,ijfeR.z),AH2(-klhgR.w,klhgR.w)),max(AH2(-ijfeR.y,ijfeR.y),AH2(-klhgR.x,klhgR.x)));
  AH2 bothG=max(max(AH2(-ijfeG.z,ijfeG.z),AH2(-klhgG.w,klhgG.w)),max(AH2(-ijfeG.y,ijfeG.y),AH2(-klhgG.x,klhgG.x)));
  AH2 bothB=max(max(AH2(-ijfeB.z,ijfeB.z),AH2(-klhgB.w,klhgB.w)),max(AH2(-ijfeB.y,ijfeB.y),AH2(-klhgB.x,klhgB.x)));
  // This part is different for FP16, working pairs of taps at a time.
  AH2 pR=AH2_(0.0);
  AH2 pG=AH2_(0.0);
  AH2 pB=AH2_(0.0);
  AH2 pW=AH2_(0.0);
  FsrEasuTapH(pR,pG,pB,pW,AH2( 0.0, 1.0)-ppp.xx,AH2(-1.0,-1.0)-ppp.yy,dir,len2,lob,clp,bczzR.xy,bczzG.xy,bczzB.xy);
  FsrEasuTapH(pR,pG,pB,pW,AH2(-1.0, 0.0)-ppp.xx,AH2( 1.0, 1.0)-ppp.yy,dir,len2,lob,clp,ijfeR.xy,ijfeG.xy,ijfeB.xy);
  FsrEasuTapH(pR,pG,pB,pW,AH2( 0.0,-1.0)-ppp.xx,AH2( 0.0, 0.0)-ppp.yy,dir,len2,lob,clp,ijfeR.zw,ijfeG.zw,ijfeB.zw);
  FsrEasuTapH(pR,pG,pB,pW,AH2( 1.0, 2.0)-ppp.xx,AH2( 1.0, 1.0)-ppp.yy,dir,len2,lob,clp,klhgR.xy,klhgG.xy,klhgB.xy);
  FsrEasuTapH(pR,pG,pB,pW,AH2( 2.0, 1.0)-ppp.xx,AH2( 0.0, 0.0)-ppp.yy,dir,len2,lob,clp,klhgR.zw,klhgG.zw,klhgB.zw);
  FsrEasuTapH(pR,pG,pB,pW,AH2( 1.0, 0.0)-ppp.xx,AH2( 2.0, 2.0)-ppp.yy,dir,len2,lob,clp,zzonR.zw,zzonG.zw,zzonB.zw);
  AH3 aC=AH3(pR.x+pR.y,pG.x+pG.y,pB.x+pB.y);
  AH1 aW=pW.x+pW.y;
//------------------------------------------------------------------------------------------------------------------------------
  // Slightly different for FP16 version due to combined min and max.
  pix=min(AH3(bothR.y,bothG.y,bothB.y),max(-AH3(bothR.x,bothG.x,bothB.x),aC*AH3_(ARcpH1(aW))));}
#endif
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//
//                                      FSR - [RCAS] ROBUST CONTRAST ADAPTIVE SHARPENING
//
//------------------------------------------------------------------------------------------------------------------------------
// CAS uses a simplified mechanism to convert local contrast into a variable amount of sharpness.
// RCAS uses a more exact mechanism, solving for the maximum local sharpness possible before clipping.
// RCAS also has a built in process to limit sharpening of what it detects as possible noise.
// RCAS sharper does not support scaling, as it should be applied after EASU scaling.
// Pass EASU output straight into RCAS, no color conversions necessary.
//------------------------------------------------------------------------------------------------------------------------------
// RCAS is based on the following logic.
// RCAS uses a 5 tap filter in a cross pattern (same as CAS),
//    w                n
//  w 1 w  for taps  w m e
//    w                s
// Where 'w' is the negative lobe weight.
//  output = (w*(n+e+w+s)+m)/(4*w+1)
// RCAS solves for 'w' by seeing where the signal might clip out of the {0 to 1} input range,
//  0 == (w*(n+e+w+s)+m)/(4*w+1) -> w = -m/(n+e+w+s)
//  1 == (w*(n+e+w+s)+m)/(4*w+1) -> w = (1-m)/(n+e+w+s-4*1)
// Then chooses the 'w' which results in no clipping, limits 'w', and multiplies by the 'sharp' amount.
// This solution above has issues with MSAA input as the steps along the gradient cause edge detection issues.
// So RCAS uses 4x the maximum and 4x the minimum (depending on equation)in place of the individual taps.
// As well as switching from 'm' to either the minimum or maximum (depending on side), to help in energy conservation.
// This stabilizes RCAS.
// RCAS does a simple highpass which is normalized against the local contrast then shaped,
//       0.25
//  0.25  -1  0.25
//       0.25
// This is used as a noise detection filter, to reduce the effect of RCAS on grain, and focus on real edges.
//
//  GLSL example for the required callbacks :
//
//  AH4 FsrRcasLoadH(ASW2 p){return AH4(imageLoad(imgSrc,ASU2(p)));}
//  void FsrRcasInputH(inout AH1 r,inout AH1 g,inout AH1 b)
//  {
//    //do any simple input color conversions here or leave empty if none needed
//  }
//
//  FsrRcasCon need to be called from the CPU or GPU to set up constants.
//  Including a GPU example here, the 'con' value would be stored out to a constant buffer.
//
//  AU4 con;
//  FsrRcasCon(con,
//   0.0); // The scale is {0.0 := maximum sharpness, to N>0, where N is the number of stops (halving) of the reduction of sharpness}.
// ---------------
// RCAS sharpening supports a CAS-like pass-through alpha via,
//  #define FSR_RCAS_PASSTHROUGH_ALPHA 1
// RCAS also supports a define to enable a more expensive path to avoid some sharpening of noise.
// Would suggest it is better to apply film grain after RCAS sharpening (and after scaling) instead of using this define,
//  #define FSR_RCAS_DENOISE 1
//==============================================================================================================================
// This is set at the limit of providing unnatural results for sharpening.
#define FSR_RCAS_LIMIT (0.25-(1.0/16.0))
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//                                                      CONSTANT SETUP
//==============================================================================================================================
// Call to setup required constant values (works on CPU or GPU).
A_STATIC void FsrRcasCon(
outAU4 con,
// The scale is {0.0 := maximum, to N>0, where N is the number of stops (halving) of the reduction of sharpness}.
AF1 sharpness){
 // Transform from stops to linear value.
 sharpness=AExp2F1(-sharpness);
 varAF2(hSharp)=initAF2(sharpness,sharpness);
 con[0]=AU1_AF1(sharpness);
 con[1]=AU1_AH2_AF2(hSharp);
 con[2]=0;
 con[3]=0;}
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//                                                   NON-PACKED 32-BIT VERSION
//==============================================================================================================================
#if defined(A_GPU)&&defined(FSR_RCAS_F)
 // Input callback prototypes that need to be implemented by calling shader
 AF4 FsrRcasLoadF(ASU2 p);
 void FsrRcasInputF(inout AF1 r,inout AF1 g,inout AF1 b);
//------------------------------------------------------------------------------------------------------------------------------
 void FsrRcasF(
 out AF1 pixR, // Output values, non-vector so port between RcasFilter() and RcasFilterH() is easy.
 out AF1 pixG,
 out AF1 pixB,
 #ifdef FSR_RCAS_PASSTHROUGH_ALPHA
  out AF1 pixA,
 #endif
 AU2 ip, // Integer pixel position in output.
 AU4 con){ // Constant generated by RcasSetup().
  // Algorithm uses minimal 3x3 pixel neighborhood.
  //    b
  //  d e f
  //    h
  ASU2 sp=ASU2(ip);
  AF3 b=FsrRcasLoadF(sp+ASU2( 0,-1)).rgb;
  AF3 d=FsrRcasLoadF(sp+ASU2(-1, 0)).rgb;
  #ifdef FSR_RCAS_PASSTHROUGH_ALPHA
   AF4 ee=FsrRcasLoadF(sp);
   AF3 e=ee.rgb;pixA=ee.a;
  #else
   AF3 e=FsrRcasLoadF(sp).rgb;
  #endif
  AF3 f=FsrRcasLoadF(sp+ASU2( 1, 0)).rgb;
  AF3 h=FsrRcasLoadF(sp+ASU2( 0, 1)).rgb;
  // Rename (32-bit) or regroup (16-bit).
  AF1 bR=b.r;
  AF1 bG=b.g;
  AF1 bB=b.b;
  AF1 dR=d.r;
  AF1 dG=d.g;
  AF1 dB=d.b;
  AF1 eR=e.r;
  AF1 eG=e.g;
  AF1 eB=e.b;
  AF1 fR=f.r;
  AF1 fG=f.g;
  AF1 fB=f.b;
  AF1 hR=h.r;
  AF1 hG=h.g;
  AF1 hB=h.b;
  // Run optional input transform.
  FsrRcasInputF(bR,bG,bB);
  FsrRcasInputF(dR,dG,dB);
  FsrRcasInputF(eR,eG,eB);
  FsrRcasInputF(fR,fG,fB);
  FsrRcasInputF(hR,hG,hB);
  // Luma times 2.
  AF1 bL=bB*AF1_(0.5)+(bR*AF1_(0.5)+bG);
  AF1 dL=dB*AF1_(0.5)+(dR*AF1_(0.5)+dG);
  AF1 eL=eB*AF1_(0.5)+(eR*AF1_(0.5)+eG);
  AF1 fL=fB*AF1_(0.5)+(fR*AF1_(0.5)+fG);
  AF1 hL=hB*AF1_(0.5)+(hR*AF1_(0.5)+hG);
  // Noise detection.
  AF1 nz=AF1_(0.25)*bL+AF1_(0.25)*dL+AF1_(0.25)*fL+AF1_(0.25)*hL-eL;
  nz=ASatF1(abs(nz)*APrxMedRcpF1(AMax3F1(AMax3F1(bL,dL,eL),fL,hL)-AMin3F1(AMin3F1(bL,dL,eL),fL,hL)));
  nz=AF1_(-0.5)*nz+AF1_(1.0);
  // Min and max of ring.
  AF1 mn4R=min(AMin3F1(bR,dR,fR),hR);
  AF1 mn4G=min(AMin3F1(bG,dG,fG),hG);
  AF1 mn4B=min(AMin3F1(bB,dB,fB),hB);
  AF1 mx4R=max(AMax3F1(bR,dR,fR),hR);
  AF1 mx4G=max(AMax3F1(bG,dG,fG),hG);
  AF1 mx4B=max(AMax3F1(bB,dB,fB),hB);
  // Immediate constants for peak range.
  AF2 peakC=AF2(1.0,-1.0*4.0);
  // Limiters, these need to be high precision RCPs.
  AF1 hitMinR=min(mn4R,eR)*ARcpF1(AF1_(4.0)*mx4R);
  AF1 hitMinG=min(mn4G,eG)*ARcpF1(AF1_(4.0)*mx4G);
  AF1 hitMinB=min(mn4B,eB)*ARcpF1(AF1_(4.0)*mx4B);
  AF1 hitMaxR=(peakC.x-max(mx4R,eR))*ARcpF1(AF1_(4.0)*mn4R+peakC.y);
  AF1 hitMaxG=(peakC.x-max(mx4G,eG))*ARcpF1(AF1_(4.0)*mn4G+peakC.y);
  AF1 hitMaxB=(peakC.x-max(mx4B,eB))*ARcpF1(AF1_(4.0)*mn4B+peakC.y);
  AF1 lobeR=max(-hitMinR,hitMaxR);
  AF1 lobeG=max(-hitMinG,hitMaxG);
  AF1 lobeB=max(-hitMinB,hitMaxB);
  AF1 lobe=max(AF1_(-FSR_RCAS_LIMIT),min(AMax3F1(lobeR,lobeG,lobeB),AF1_(0.0)))*AF1_AU1(con.x);
  // Apply noise removal.
  #ifdef FSR_RCAS_DENOISE
   lobe*=nz;
  #endif
  // Resolve, which needs the medium precision rcp approximation to avoid visible tonality changes.
  AF1 rcpL=APrxMedRcpF1(AF1_(4.0)*lobe+AF1_(1.0));
  pixR=(lobe*bR+lobe*dR+lobe*hR+lobe*fR+eR)*rcpL;
  pixG=(lobe*bG+lobe*dG+lobe*hG+lobe*fG+eG)*rcpL;
  pixB=(lobe*bB+lobe*dB+lobe*hB+lobe*fB+eB)*rcpL;
  return;}
#endif
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//                                                  NON-PACKED 16-BIT VERSION
//==============================================================================================================================
#if defined(A_GPU)&&defined(A_HALF)&&defined(FSR_RCAS_H)
 // Input callback prototypes that need to be implemented by calling shader
 AH4 FsrRcasLoadH(ASW2 p);
 void FsrRcasInputH(inout AH1 r,inout AH1 g,inout AH1 b);
//------------------------------------------------------------------------------------------------------------------------------
 void FsrRcasH(
 out AH1 pixR, // Output values, non-vector so port between RcasFilter() and RcasFilterH() is easy.
 out AH1 pixG,
 out AH1 pixB,
 #ifdef FSR_RCAS_PASSTHROUGH_ALPHA
  out AH1 pixA,
 #endif
 AU2 ip, // Integer pixel position in output.
 AU4 con){ // Constant generated by RcasSetup().
  // Sharpening algorithm uses minimal 3x3 pixel neighborhood.
  //    b
  //  d e f
  //    h
  ASW2 sp=ASW2(ip);
  AH3 b=FsrRcasLoadH(sp+ASW2( 0,-1)).rgb;
  AH3 d=FsrRcasLoadH(sp+ASW2(-1, 0)).rgb;
  #ifdef FSR_RCAS_PASSTHROUGH_ALPHA
   AH4 ee=FsrRcasLoadH(sp);
   AH3 e=ee.rgb;pixA=ee.a;
  #else
   AH3 e=FsrRcasLoadH(sp).rgb;
  #endif
  AH3 f=FsrRcasLoadH(sp+ASW2( 1, 0)).rgb;
  AH3 h=FsrRcasLoadH(sp+ASW2( 0, 1)).rgb;
  // Rename (32-bit) or regroup (16-bit).
  AH1 bR=b.r;
  AH1 bG=b.g;
  AH1 bB=b.b;
  AH1 dR=d.r;
  AH1 dG=d.g;
  AH1 dB=d.b;
  AH1 eR=e.r;
  AH1 eG=e.g;
  AH1 eB=e.b;
  AH1 fR=f.r;
  AH1 fG=f.g;
  AH1 fB=f.b;
  AH1 hR=h.r;
  AH1 hG=h.g;
  AH1 hB=h.b;
  // Run optional input transform.
  FsrRcasInputH(bR,bG,bB);
  FsrRcasInputH(dR,dG,dB);
  FsrRcasInputH(eR,eG,eB);
  FsrRcasInputH(fR,fG,fB);
  FsrRcasInputH(hR,hG,hB);
  // Luma times 2.
  AH1 bL=bB*AH1_(0.5)+(bR*AH1_(0.5)+bG);
  AH1 dL=dB*AH1_(0.5)+(dR*AH1_(0.5)+dG);
  AH1 eL=eB*AH1_(0.5)+(eR*AH1_(0.5)+eG);
  AH1 fL=fB*AH1_(0.5)+(fR*AH1_(0.5)+fG);
  AH1 hL=hB*AH1_(0.5)+(hR*AH1_(0.5)+hG);
  // Noise detection.
  AH1 nz=AH1_(0.25)*bL+AH1_(0.25)*dL+AH1_(0.25)*fL+AH1_(0.25)*hL-eL;
  nz=ASatH1(abs(nz)*APrxMedRcpH1(AMax3H1(AMax3H1(bL,dL,eL),fL,hL)-AMin3H1(AMin3H1(bL,dL,eL),fL,hL)));
  nz=AH1_(-0.5)*nz+AH1_(1.0);
  // Min and max of ring.
  AH1 mn4R=min(AMin3H1(bR,dR,fR),hR);
  AH1 mn4G=min(AMin3H1(bG,dG,fG),hG);
  AH1 mn4B=min(AMin3H1(bB,dB,fB),hB);
  AH1 mx4R=max(AMax3H1(bR,dR,fR),hR);
  AH1 mx4G=max(AMax3H1(bG,dG,fG),hG);
  AH1 mx4B=max(AMax3H1(bB,dB,fB),hB);
  // Immediate constants for peak range.
  AH2 peakC=AH2(1.0,-1.0*4.0);
  // Limiters, these need to be high precision RCPs.
  AH1 hitMinR=min(mn4R,eR)*ARcpH1(AH1_(4.0)*mx4R);
  AH1 hitMinG=min(mn4G,eG)*ARcpH1(AH1_(4.0)*mx4G);
  AH1 hitMinB=min(mn4B,eB)*ARcpH1(AH1_(4.0)*mx4B);
  AH1 hitMaxR=(peakC.x-max(mx4R,eR))*ARcpH1(AH1_(4.0)*mn4R+peakC.y);
  AH1 hitMaxG=(peakC.x-max(mx4G,eG))*ARcpH1(AH1_(4.0)*mn4G+peakC.y);
  AH1 hitMaxB=(peakC.x-max(mx4B,eB))*ARcpH1(AH1_(4.0)*mn4B+peakC.y);
  AH1 lobeR=max(-hitMinR,hitMaxR);
  AH1 lobeG=max(-hitMinG,hitMaxG);
  AH1 lobeB=max(-hitMinB,hitMaxB);
  AH1 lobe=max(AH1_(-FSR_RCAS_LIMIT),min(AMax3H1(lobeR,lobeG,lobeB),AH1_(0.0)))*AH2_AU1(con.y).x;
  // Apply noise removal.
  #ifdef FSR_RCAS_DENOISE
   lobe*=nz;
  #endif
  // Resolve, which needs the medium precision rcp approximation to avoid visible tonality changes.
  AH1 rcpL=APrxMedRcpH1(AH1_(4.0)*lobe+AH1_(1.0));
  pixR=(lobe*bR+lobe*dR+lobe*hR+lobe*fR+eR)*rcpL;
  pixG=(lobe*bG+lobe*dG+lobe*hG+lobe*fG+eG)*rcpL;
  pixB=(lobe*bB+lobe*dB+lobe*hB+lobe*fB+eB)*rcpL;}
#endif
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//                                                     PACKED 16-BIT VERSION
//==============================================================================================================================
#if defined(A_GPU)&&defined(A_HALF)&&defined(FSR_RCAS_HX2)
 // Input callback prototypes that need to be implemented by the calling shader
 AH4 FsrRcasLoadHx2(ASW2 p);
 void FsrRcasInputHx2(inout AH2 r,inout AH2 g,inout AH2 b);
//------------------------------------------------------------------------------------------------------------------------------
 // Can be used to convert from packed Structures of Arrays to Arrays of Structures for store.
 void FsrRcasDepackHx2(out AH4 pix0,out AH4 pix1,AH2 pixR,AH2 pixG,AH2 pixB){
  #ifdef A_HLSL
   // Invoke a slower path for DX only, since it won't allow uninitialized values.
   pix0.a=pix1.a=0.0;
  #endif
  pix0.rgb=AH3(pixR.x,pixG.x,pixB.x);
  pix1.rgb=AH3(pixR.y,pixG.y,pixB.y);}
//------------------------------------------------------------------------------------------------------------------------------
 void FsrRcasHx2(
 // Output values are for 2 8x8 tiles in a 16x8 region.
 //  pix<R,G,B>.x =  left 8x8 tile
 //  pix<R,G,B>.y = right 8x8 tile
 // This enables later processing to easily be packed as well.
 out AH2 pixR,
 out AH2 pixG,
 out AH2 pixB,
 #ifdef FSR_RCAS_PASSTHROUGH_ALPHA
  out AH2 pixA,
 #endif
 AU2 ip, // Integer pixel position in output.
 AU4 con){ // Constant generated by RcasSetup().
  // No scaling algorithm uses minimal 3x3 pixel neighborhood.
  ASW2 sp0=ASW2(ip);
  AH3 b0=FsrRcasLoadHx2(sp0+ASW2( 0,-1)).rgb;
  AH3 d0=FsrRcasLoadHx2(sp0+ASW2(-1, 0)).rgb;
  #ifdef FSR_RCAS_PASSTHROUGH_ALPHA
   AH4 ee0=FsrRcasLoadHx2(sp0);
   AH3 e0=ee0.rgb;pixA.r=ee0.a;
  #else
   AH3 e0=FsrRcasLoadHx2(sp0).rgb;
  #endif
  AH3 f0=FsrRcasLoadHx2(sp0+ASW2( 1, 0)).rgb;
  AH3 h0=FsrRcasLoadHx2(sp0+ASW2( 0, 1)).rgb;
  ASW2 sp1=sp0+ASW2(8,0);
  AH3 b1=FsrRcasLoadHx2(sp1+ASW2( 0,-1)).rgb;
  AH3 d1=FsrRcasLoadHx2(sp1+ASW2(-1, 0)).rgb;
  #ifdef FSR_RCAS_PASSTHROUGH_ALPHA
   AH4 ee1=FsrRcasLoadHx2(sp1);
   AH3 e1=ee1.rgb;pixA.g=ee1.a;
  #else
   AH3 e1=FsrRcasLoadHx2(sp1).rgb;
  #endif
  AH3 f1=FsrRcasLoadHx2(sp1+ASW2( 1, 0)).rgb;
  AH3 h1=FsrRcasLoadHx2(sp1+ASW2( 0, 1)).rgb;
  // Arrays of Structures to Structures of Arrays conversion.
  AH2 bR=AH2(b0.r,b1.r);
  AH2 bG=AH2(b0.g,b1.g);
  AH2 bB=AH2(b0.b,b1.b);
  AH2 dR=AH2(d0.r,d1.r);
  AH2 dG=AH2(d0.g,d1.g);
  AH2 dB=AH2(d0.b,d1.b);
  AH2 eR=AH2(e0.r,e1.r);
  AH2 eG=AH2(e0.g,e1.g);
  AH2 eB=AH2(e0.b,e1.b);
  AH2 fR=AH2(f0.r,f1.r);
  AH2 fG=AH2(f0.g,f1.g);
  AH2 fB=AH2(f0.b,f1.b);
  AH2 hR=AH2(h0.r,h1.r);
  AH2 hG=AH2(h0.g,h1.g);
  AH2 hB=AH2(h0.b,h1.b);
  // Run optional input transform.
  FsrRcasInputHx2(bR,bG,bB);
  FsrRcasInputHx2(dR,dG,dB);
  FsrRcasInputHx2(eR,eG,eB);
  FsrRcasInputHx2(fR,fG,fB);
  FsrRcasInputHx2(hR,hG,hB);
  // Luma times 2.
  AH2 bL=bB*AH2_(0.5)+(bR*AH2_(0.5)+bG);
  AH2 dL=dB*AH2_(0.5)+(dR*AH2_(0.5)+dG);
  AH2 eL=eB*AH2_(0.5)+(eR*AH2_(0.5)+eG);
  AH2 fL=fB*AH2_(0.5)+(fR*AH2_(0.5)+fG);
  AH2 hL=hB*AH2_(0.5)+(hR*AH2_(0.5)+hG);
  // Noise detection.
  AH2 nz=AH2_(0.25)*bL+AH2_(0.25)*dL+AH2_(0.25)*fL+AH2_(0.25)*hL-eL;
  nz=ASatH2(abs(nz)*APrxMedRcpH2(AMax3H2(AMax3H2(bL,dL,eL),fL,hL)-AMin3H2(AMin3H2(bL,dL,eL),fL,hL)));
  nz=AH2_(-0.5)*nz+AH2_(1.0);
  // Min and max of ring.
  AH2 mn4R=min(AMin3H2(bR,dR,fR),hR);
  AH2 mn4G=min(AMin3H2(bG,dG,fG),hG);
  AH2 mn4B=min(AMin3H2(bB,dB,fB),hB);
  AH2 mx4R=max(AMax3H2(bR,dR,fR),hR);
  AH2 mx4G=max(AMax3H2(bG,dG,fG),hG);
  AH2 mx4B=max(AMax3H2(bB,dB,fB),hB);
  // Immediate constants for peak range.
  AH2 peakC=AH2(1.0,-1.0*4.0);
  // Limiters, these need to be high precision RCPs.
  AH2 hitMinR=min(mn4R,eR)*ARcpH2(AH2_(4.0)*mx4R);
  AH2 hitMinG=min(mn4G,eG)*ARcpH2(AH2_(4.0)*mx4G);
  AH2 hitMinB=min(mn4B,eB)*ARcpH2(AH2_(4.0)*mx4B);
  AH2 hitMaxR=(peakC.x-max(mx4R,eR))*ARcpH2(AH2_(4.0)*mn4R+peakC.y);
  AH2 hitMaxG=(peakC.x-max(mx4G,eG))*ARcpH2(AH2_(4.0)*mn4G+peakC.y);
  AH2 hitMaxB=(peakC.x-max(mx4B,eB))*ARcpH2(AH2_(4.0)*mn4B+peakC.y);
  AH2 lobeR=max(-hitMinR,hitMaxR);
  AH2 lobeG=max(-hitMinG,hitMaxG);
  AH2 lobeB=max(-hitMinB,hitMaxB);
  AH2 lobe=max(AH2_(-FSR_RCAS_LIMIT),min(AMax3H2(lobeR,lobeG,lobeB),AH2_(0.0)))*AH2_(AH2_AU1(con.y).x);
  // Apply noise removal.
  #ifdef FSR_RCAS_DENOISE
   lobe*=nz;
  #endif
  // Resolve, which needs the medium precision rcp approximation to avoid visible tonality changes.
  AH2 rcpL=APrxMedRcpH2(AH2_(4.0)*lobe+AH2_(1.0));
  pixR=(lobe*bR+lobe*dR+lobe*hR+lobe*fR+eR)*rcpL;
  pixG=(lobe*bG+lobe*dG+lobe*hG+lobe*fG+eG)*rcpL;
  pixB=(lobe*bB+lobe*dB+lobe*hB+lobe*fB+eB)*rcpL;}
#endif
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//
//                                          FSR - [LFGA] LINEAR FILM GRAIN APPLICATOR
//
//------------------------------------------------------------------------------------------------------------------------------
// Adding output-resolution film grain after scaling is a good way to mask both rendering and scaling artifacts.
// Suggest using tiled blue noise as film grain input, with peak noise frequency set for a specific look and feel.
// The 'Lfga*()' functions provide a convenient way to introduce grain.
// These functions limit grain based on distance to signal limits.
// This is done so that the grain is temporally energy preserving, and thus won't modify image tonality.
// Grain application should be done in a linear colorspace.
// The grain should be temporally changing, but have a temporal sum per pixel that adds to zero (non-biased).
//------------------------------------------------------------------------------------------------------------------------------
// Usage,
//   FsrLfga*(
//    color, // In/out linear colorspace color {0 to 1} ranged.
//    grain, // Per pixel grain texture value {-0.5 to 0.5} ranged, input is 3-channel to support colored grain.
//    amount); // Amount of grain (0 to 1} ranged.
//------------------------------------------------------------------------------------------------------------------------------
// Example if grain texture is monochrome: 'FsrLfgaF(color,AF3_(grain),amount)'
//==============================================================================================================================
#if defined(A_GPU)
 // Maximum grain is the minimum distance to the signal limit.
 void FsrLfgaF(inout AF3 c,AF3 t,AF1 a){c+=(t*AF3_(a))*min(AF3_(1.0)-c,c);}
#endif
//==============================================================================================================================
#if defined(A_GPU)&&defined(A_HALF)
 // Half precision version (slower).
 void FsrLfgaH(inout AH3 c,AH3 t,AH1 a){c+=(t*AH3_(a))*min(AH3_(1.0)-c,c);}
//------------------------------------------------------------------------------------------------------------------------------
 // Packed half precision version (faster).
 void FsrLfgaHx2(inout AH2 cR,inout AH2 cG,inout AH2 cB,AH2 tR,AH2 tG,AH2 tB,AH1 a){
  cR+=(tR*AH2_(a))*min(AH2_(1.0)-cR,cR);cG+=(tG*AH2_(a))*min(AH2_(1.0)-cG,cG);cB+=(tB*AH2_(a))*min(AH2_(1.0)-cB,cB);}
#endif
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//
//                                          FSR - [SRTM] SIMPLE REVERSIBLE TONE-MAPPER
//
//------------------------------------------------------------------------------------------------------------------------------
// This provides a way to take linear HDR color {0 to FP16_MAX} and convert it into a temporary {0 to 1} ranged post-tonemapped linear.
// The tonemapper preserves RGB ratio, which helps maintain HDR color bleed during filtering.
//------------------------------------------------------------------------------------------------------------------------------
// Reversible tonemapper usage,
//  FsrSrtm*(color); // {0 to FP16_MAX} converted to {0 to 1}.
//  FsrSrtmInv*(color); // {0 to 1} converted into {0 to 32768, output peak safe for FP16}.
//==============================================================================================================================
#if defined(A_GPU)
 void FsrSrtmF(inout AF3 c){c*=AF3_(ARcpF1(AMax3F1(c.r,c.g,c.b)+AF1_(1.0)));}
 // The extra max solves the c=1.0 case (which is a /0).
 void FsrSrtmInvF(inout AF3 c){c*=AF3_(ARcpF1(max(AF1_(1.0/32768.0),AF1_(1.0)-AMax3F1(c.r,c.g,c.b))));}
#endif
//==============================================================================================================================
#if defined(A_GPU)&&defined(A_HALF)
 void FsrSrtmH(inout AH3 c){c*=AH3_(ARcpH1(AMax3H1(c.r,c.g,c.b)+AH1_(1.0)));}
 void FsrSrtmInvH(inout AH3 c){c*=AH3_(ARcpH1(max(AH1_(1.0/32768.0),AH1_(1.0)-AMax3H1(c.r,c.g,c.b))));}
//------------------------------------------------------------------------------------------------------------------------------
 void FsrSrtmHx2(inout AH2 cR,inout AH2 cG,inout AH2 cB){
  AH2 rcp=ARcpH2(AMax3H2(cR,cG,cB)+AH2_(1.0));cR*=rcp;cG*=rcp;cB*=rcp;}
 void FsrSrtmInvHx2(inout AH2 cR,inout AH2 cG,inout AH2 cB){
  AH2 rcp=ARcpH2(max(AH2_(1.0/32768.0),AH2_(1.0)-AMax3H2(cR,cG,cB)));cR*=rcp;cG*=rcp;cB*=rcp;}
#endif
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//_____________________________________________________________/\_______________________________________________________________
//==============================================================================================================================
//
//                                       FSR - [TEPD] TEMPORAL ENERGY PRESERVING DITHER
//
//------------------------------------------------------------------------------------------------------------------------------
// Temporally energy preserving dithered {0 to 1} linear to gamma 2.0 conversion.
// Gamma 2.0 is used so that the conversion back to linear is just to square the color.
// The conversion comes in 8-bit and 10-bit modes, designed for output to 8-bit UNORM or 10:10:10:2 respectively.
// Given good non-biased temporal blue noise as dither input,
// the output dither will temporally conserve energy.
// This is done by choosing the linear nearest step point instead of perceptual nearest.
// See code below for details.
//------------------------------------------------------------------------------------------------------------------------------
// DX SPEC RULES FOR FLOAT->UNORM 8-BIT CONVERSION
// ===============================================
// - Output is 'uint(floor(saturate(n)*255.0+0.5))'.
// - Thus rounding is to nearest.
// - NaN gets converted to zero.
// - INF is clamped to {0.0 to 1.0}.
//==============================================================================================================================
#if defined(A_GPU)
 // Hand tuned integer position to dither value, with more values than simple checkerboard.
 // Only 32-bit has enough precision for this compddation.
 // Output is {0 to <1}.
 AF1 FsrTepdDitF(AU2 p,AU1 f){
  AF1 x=AF1_(p.x+f);
  AF1 y=AF1_(p.y);
  // The 1.61803 golden ratio.
  AF1 a=AF1_((1.0+sqrt(5.0))/2.0);
  // Number designed to provide a good visual pattern.
  AF1 b=AF1_(1.0/3.69);
  x=x*a+(y*b);
  return AFractF1(x);}
//------------------------------------------------------------------------------------------------------------------------------
 // This version is 8-bit gamma 2.0.
 // The 'c' input is {0 to 1}.
 // Output is {0 to 1} ready for image store.
 void FsrTepdC8F(inout AF3 c,AF1 dit){
  AF3 n=sqrt(c);
  n=floor(n*AF3_(255.0))*AF3_(1.0/255.0);
  AF3 a=n*n;
  AF3 b=n+AF3_(1.0/255.0);b=b*b;
  // Ratio of 'a' to 'b' required to produce 'c'.
  // APrxLoRcpF1() won't work here (at least for very high dynamic ranges).
  // APrxMedRcpF1() is an IADD,FMA,MUL.
  AF3 r=(c-b)*APrxMedRcpF3(a-b);
  // Use the ratio as a cutoff to choose 'a' or 'b'.
  // AGtZeroF1() is a MUL.
  c=ASatF3(n+AGtZeroF3(AF3_(dit)-r)*AF3_(1.0/255.0));}
//------------------------------------------------------------------------------------------------------------------------------
 // This version is 10-bit gamma 2.0.
 // The 'c' input is {0 to 1}.
 // Output is {0 to 1} ready for image store.
 void FsrTepdC10F(inout AF3 c,AF1 dit){
  AF3 n=sqrt(c);
  n=floor(n*AF3_(1023.0))*AF3_(1.0/1023.0);
  AF3 a=n*n;
  AF3 b=n+AF3_(1.0/1023.0);b=b*b;
  AF3 r=(c-b)*APrxMedRcpF3(a-b);
  c=ASatF3(n+AGtZeroF3(AF3_(dit)-r)*AF3_(1.0/1023.0));}
#endif
//==============================================================================================================================
#if defined(A_GPU)&&defined(A_HALF)
 AH1 FsrTepdDitH(AU2 p,AU1 f){
  AF1 x=AF1_(p.x+f);
  AF1 y=AF1_(p.y);
  AF1 a=AF1_((1.0+sqrt(5.0))/2.0);
  AF1 b=AF1_(1.0/3.69);
  x=x*a+(y*b);
  return AH1(AFractF1(x));}
//------------------------------------------------------------------------------------------------------------------------------
 void FsrTepdC8H(inout AH3 c,AH1 dit){
  AH3 n=sqrt(c);
  n=floor(n*AH3_(255.0))*AH3_(1.0/255.0);
  AH3 a=n*n;
  AH3 b=n+AH3_(1.0/255.0);b=b*b;
  AH3 r=(c-b)*APrxMedRcpH3(a-b);
  c=ASatH3(n+AGtZeroH3(AH3_(dit)-r)*AH3_(1.0/255.0));}
//------------------------------------------------------------------------------------------------------------------------------
 void FsrTepdC10H(inout AH3 c,AH1 dit){
  AH3 n=sqrt(c);
  n=floor(n*AH3_(1023.0))*AH3_(1.0/1023.0);
  AH3 a=n*n;
  AH3 b=n+AH3_(1.0/1023.0);b=b*b;
  AH3 r=(c-b)*APrxMedRcpH3(a-b);
  c=ASatH3(n+AGtZeroH3(AH3_(dit)-r)*AH3_(1.0/1023.0));}
//==============================================================================================================================
 // This computes dither for positions 'p' and 'p+{8,0}'.
 AH2 FsrTepdDitHx2(AU2 p,AU1 f){
  AF2 x;
  x.x=AF1_(p.x+f);
  x.y=x.x+AF1_(8.0);
  AF1 y=AF1_(p.y);
  AF1 a=AF1_((1.0+sqrt(5.0))/2.0);
  AF1 b=AF1_(1.0/3.69);
  x=x*AF2_(a)+AF2_(y*b);
  return AH2(AFractF2(x));}
//------------------------------------------------------------------------------------------------------------------------------
 void FsrTepdC8Hx2(inout AH2 cR,inout AH2 cG,inout AH2 cB,AH2 dit){
  AH2 nR=sqrt(cR);
  AH2 nG=sqrt(cG);
  AH2 nB=sqrt(cB);
  nR=floor(nR*AH2_(255.0))*AH2_(1.0/255.0);
  nG=floor(nG*AH2_(255.0))*AH2_(1.0/255.0);
  nB=floor(nB*AH2_(255.0))*AH2_(1.0/255.0);
  AH2 aR=nR*nR;
  AH2 aG=nG*nG;
  AH2 aB=nB*nB;
  AH2 bR=nR+AH2_(1.0/255.0);bR=bR*bR;
  AH2 bG=nG+AH2_(1.0/255.0);bG=bG*bG;
  AH2 bB=nB+AH2_(1.0/255.0);bB=bB*bB;
  AH2 rR=(cR-bR)*APrxMedRcpH2(aR-bR);
  AH2 rG=(cG-bG)*APrxMedRcpH2(aG-bG);
  AH2 rB=(cB-bB)*APrxMedRcpH2(aB-bB);
  cR=ASatH2(nR+AGtZeroH2(dit-rR)*AH2_(1.0/255.0));
  cG=ASatH2(nG+AGtZeroH2(dit-rG)*AH2_(1.0/255.0));
  cB=ASatH2(nB+AGtZeroH2(dit-rB)*AH2_(1.0/255.0));}
//------------------------------------------------------------------------------------------------------------------------------
 void FsrTepdC10Hx2(inout AH2 cR,inout AH2 cG,inout AH2 cB,AH2 dit){
  AH2 nR=sqrt(cR);
  AH2 nG=sqrt(cG);
  AH2 nB=sqrt(cB);
  nR=floor(nR*AH2_(1023.0))*AH2_(1.0/1023.0);
  nG=floor(nG*AH2_(1023.0))*AH2_(1.0/1023.0);
  nB=floor(nB*AH2_(1023.0))*AH2_(1.0/1023.0);
  AH2 aR=nR*nR;
  AH2 aG=nG*nG;
  AH2 aB=nB*nB;
  AH2 bR=nR+AH2_(1.0/1023.0);bR=bR*bR;
  AH2 bG=nG+AH2_(1.0/1023.0);bG=bG*bG;
  AH2 bB=nB+AH2_(1.0/1023.0);bB=bB*bB;
  AH2 rR=(cR-bR)*APrxMedRcpH2(aR-bR);
  AH2 rG=(cG-bG)*APrxMedRcpH2(aG-bG);
  AH2 rB=(cB-bB)*APrxMedRcpH2(aB-bB);
  cR=ASatH2(nR+AGtZeroH2(dit-rR)*AH2_(1.0/1023.0));
  cG=ASatH2(nG+AGtZeroH2(dit-rG)*AH2_(1.0/1023.0));
  cB=ASatH2(nB+AGtZeroH2(dit-rB)*AH2_(1.0/1023.0));}
#endif


// Half-float HDR scene to bounded perceptual channels, then invert before bloom and filmic mapping.
float4 Q8C(float4 s) {
    s=max(s,0.0);
    return sqrt(s/(1.0+s));
}
float4 FsrEasuRF(float2 p) {return Q8C(tmScene.GatherRed(tmSceneSamp,p));}
float4 FsrEasuGF(float2 p) {return Q8C(tmScene.GatherGreen(tmSceneSamp,p));}
float4 FsrEasuBF(float2 p) {return Q8C(tmScene.GatherBlue(tmSceneSamp,p));}
float3 Q8Easu(float2 uv){
    uint w,h;tmScene.GetDimensions(w,h);
    float2 wh=float2(w,h);
    float2 stepPx=float2(ddx(uv.x),ddy(uv.y))*wh;
    if(min(abs(stepPx.x),abs(stepPx.y))>=0.995)return tmScene.SampleLevel(tmSceneSamp,uv,0).rgb;
    uint4 c0,c1,c2,c3;
    FsrEasuCon(c0,c1,c2,c3,wh.x,wh.y,wh.x,wh.y,wh.x,wh.y);
    c0.zw=asuint(uv*wh-0.5);
    float3 x;
    FsrEasuF(x,uint2(0,0),c0,c1,c2,c3);
    x=x*x;
    return x/max(1.0-x,1.0/32768.0);
}
float4 tonemap_fs(TmIn i) : SV_Target {

    float3 s = Q8Easu(i.uv) * i.color.rgb;
    if (tmE.x > 0.0) {
        uint fw, fh;
        tmScene.GetDimensions(fw, fh);
        const float2 stepUV = 1.0 / float2(fw, fh);
        const float3 luma = float3(0.2126, 0.7152, 0.0722);
        const float y = dot(s,luma);
        const float a = dot(tmScene.SampleLevel(tmSceneSamp,i.uv+float2(stepUV.x,0),0).rgb,luma);
        const float b = dot(tmScene.SampleLevel(tmSceneSamp,i.uv-float2(stepUV.x,0),0).rgb,luma);
        const float c0 = dot(tmScene.SampleLevel(tmSceneSamp,i.uv+float2(0,stepUV.y),0).rgb,luma);
        const float d = dot(tmScene.SampleLevel(tmSceneSamp,i.uv-float2(0,stepUV.y),0).rgb,luma);
        const float lo = min(min(a,b),min(c0,d));
        const float hi = max(max(a,b),max(c0,d));
        const float edge = hi-lo;
        const float gain = 0.32 * smoothstep(0.009,0.042,edge) * (1.0-smoothstep(0.22,0.55,edge));
        const float delta = clamp((y-0.25*(a+b+c0+d))*gain,max(-0.021,min(0.0,lo-y)),
                                   min(0.021,max(0.0,hi-y)));
        s *= 1.0 + delta / max(y,0.08);
    }
    const float3 bl = max(tmBloom.Sample(tmBloomSamp, i.uv * tmB.xy).rgb, 0.0) * tmA.w;
    float3 c = tmB.z > 0.5 ? max(s, 0.0) + bl : tmToLin(s + tmToSrgb(bl));
    c *= tmA.x;
    const float m = max(c.r, max(c.g, c.b));
    const float knee = tmA.z, peak = tmA.y, room = peak - knee;
    if (m > knee) {
        if (room <= 1e-4) {
            c = min(c, peak);
        } else {
            const float mm = knee + room * (1.0 - exp(-(m - knee) / room));
            const float3 t = c * (mm / m);
            const float w = saturate((m - peak) / (3.0 * peak)) * tmC.x;
            // towards the per-channel shoulder (orange -> yellow -> white, not through pink; see the MSL twin)
            const float3 pc = min(c, knee) + room * (1.0 - exp(-max(c - knee, 0.0) / room));
            c = lerp(t, pc, w);
        }
    }
    if (tmE.x > 0.0) c = tmNaturalGrade(c, tmE);
    if (tmC.y > 0.5) c = tmDisplayAdjust(c, tmD);
    return float4(tmB.w > 0.5 ? c : tmToSrgb(c), 1.0);
}

// ================================================================================== cinematic particles
// HLSL twin of render3d/cinematic_msl.hpp (render3d/cinematic_fx.*, docs/3d-mode.md "Reimagined"): the
// instance layout, modes and the look are described there.
struct FxIn {
    float4 posSize : TEXCOORD0;  // world xyz, size (px)
    float4 velRot : TEXCOORD1;   // world velocity (sparks), rotation (radians)
    float4 albedo : TEXCOORD2;   // rgb, alpha
    float4 emit : TEXCOORD3;     // emissive rgb, mode
    float4 extra : TEXCOORD4;    // ground height, streak length, soft fade, heat
    float4 light : TEXCOORD5;    // nearby light rgb, age 0..1
    float4 aux : TEXCOORD6;      // seed, noise scale, erosion, rays
    float4 corners : TEXCOORD7;  // ground marks: corner heights
};
struct FxOut {
    float4 pos : SV_Position;
    float2 q : TEXCOORD0;
    float3 wpos : TEXCOORD1;
    float3 ax : TEXCOORD2;
    float3 ay : TEXCOORD3;
    float4 albedo : TEXCOORD4;
    float4 emit : TEXCOORD5;
    float4 extra : TEXCOORD6;
    float4 light : TEXCOORD7;
    float4 aux : TEXCOORD8;
    float3 vel : TEXCOORD9;  // ground marks: the scorch rim's dust colour
    float dust : TEXCOORD10; // puffs: ground dust (corners.x); unused since every puff has the plume lighting
};
cbuffer FxVU : register(b0, space1) {
    float4x4 fxViewProj;
    float4 fxRight;
    float4 fxUp;
    float4 fxEye;
};
static const float2 kFxCorners[6] = {float2(-1, -1), float2(1, -1), float2(1, 1), float2(-1, -1), float2(1, 1), float2(-1, 1)};
FxOut fx_vs(FxIn i, uint vid : SV_VertexID) {
    const float2 c = kFxCorners[vid % 6];
    const float mode = i.emit.w;
    const float3 R = fxRight.xyz, U = fxUp.xyz;
    float3 ax, ay, p;
    float2 q = c;
    float fade = 1.0;
    if (mode > 0.5 && mode < 1.5) {
        float2 v = float2(dot(i.velRot.xyz, R), dot(i.velRot.xyz, U));
        const float l = length(v);
        v = l > 1e-4 ? v / l : float2(1.0, 0.0);
        ax = R * v.x + U * v.y;
        ay = R * -v.y + U * v.x;
        const float len = max(i.extra.y, i.posSize.w);
        p = i.posSize.xyz + ax * ((c.x - 1.0) * 0.5 * len) + ay * (c.y * 0.5 * i.posSize.w);
    } else if (mode > 3.5) {
        const float cs = cos(i.velRot.w), sn = sin(i.velRot.w);
        ax = float3(cs, 0.0, sn);
        ay = float3(-sn, 0.0, cs);
        // a corner: its height in 1/4 px (floor) + its fade (fract / 0.99: none on steep faces / up walls)
        const float hv = c.x < 0.0 ? (c.y < 0.0 ? i.corners.x : i.corners.w) : (c.y < 0.0 ? i.corners.y : i.corners.z);
        const float h = floor(hv) * 0.25;
        fade = saturate((hv - floor(hv)) / 0.99);
        // one cell of the mark's n x n grid (extra.y = n * 256 + row * 16 + column, 0 = the whole mark)
        const float g = i.extra.y;
        const float n = max(1.0, floor(g / 256.0 + 0.001));
        const float cell = g - floor(g / 256.0 + 0.001) * 256.0;
        const float2 ij = float2(cell - floor(cell / 16.0 + 0.001) * 16.0, floor(cell / 16.0 + 0.001));
        q = -1.0 + (ij + (c * 0.5 + 0.5)) * (2.0 / n);
        p = i.posSize.xyz + (ax * q.x + ay * q.y) * (0.5 * i.posSize.w);
        p.y = i.posSize.y + h;
        p += normalize(fxEye.xyz - p) * 1.5;
    } else {
        const float cs = cos(i.velRot.w), sn = sin(i.velRot.w);
        ax = R * cs + U * sn;
        ay = U * cs - R * sn;
        p = i.posSize.xyz + (ax * c.x + ay * c.y) * (0.5 * i.posSize.w);
    }
    FxOut o;
    o.pos = mul(fxViewProj, float4(p, 1.0));
    o.q = q;
    o.wpos = p;
    o.ax = ax;
    o.ay = ay;
    o.vel = i.velRot.xyz;
    o.albedo = i.albedo;
    o.albedo.a *= fade;
    o.emit = i.emit;
    o.extra = i.extra;
    o.light = i.light;
    o.aux = i.aux;
    o.dust = i.corners.x;
    return o;
}

Texture3D<float4> FxNoise : register(t0, space2);
SamplerState FxNoiseSamp : register(s0, space2);
cbuffer FxFU : register(b0, space3) {
    float4 fxSunDir;
    float4 fxSunCol;
    float4 fxAmbCol;
    float4 fxFogColor;
    float4 fxFog;
    float4 fxFog2;
};
float3 fxFireRamp(float T) {
    float3 c = float3(0.0, 0.0, 0.0);
    c = lerp(c, float3(0.42, 0.035, 0.0), smoothstep(0.03, 0.25, T));
    c = lerp(c, float3(1.0, 0.28, 0.035), smoothstep(0.2, 0.5, T));
    c = lerp(c, float3(1.0, 0.62, 0.17), smoothstep(0.45, 0.76, T));
    c = lerp(c, float3(1.0, 0.93, 0.78), smoothstep(0.74, 1.0, T));
    return c * (0.5 + T * T * 9.0);
}
float4 fx_fs(FxOut i) : SV_Target0 {
    const float mode = i.emit.w;
    const float2 q = i.q;
    const float r2 = dot(q, q);
    const float f = smoothstep(fxFog.w, fxFog2.x, distance(i.wpos, fxFog.xyz)) * (1.0 - fxFog2.y);
    const float seed = i.aux.x;
    const float t = i.light.w;
    if (mode > 0.5 && mode < 2.5) {
        float k;
        if (mode < 1.5) {
            const float along = q.x * 0.5 + 0.5;
            k = exp(-q.y * q.y * 6.0) * along * along * smoothstep(1.0, 0.85, q.x);
        } else {
            const float rf = sqrt(r2);
            if (i.aux.w > 0.5 && i.aux.w < 1.5) {
                // Model-mounted flash. q = 0 is the animated tip, +x follows its projected axis.
                const float along = q.x / max(0.24, i.aux.y);
                const float run = saturate(along);
                const float4 n = FxNoise.Sample(FxNoiseSamp, float3(along * 0.58 - t * 0.26, q.y * 1.85, seed * 5.2 + t * 0.1));
                const float breakup = n.r + 0.45 * n.g - 0.725;
                const float y = q.y + (breakup * 0.17 + (seed - 0.5) * 0.085) * run;
                const float w = y / (0.034 + run * (0.163 - 0.12 * run));
                const float lengthK = 0.77 + breakup * 0.52 - t * 0.31;
                const float start = smoothstep(-0.02, 0.066, along);
                const float jet = exp(-w * w * 1.8) * start * (1.0 - smoothstep(0.08, max(0.2, lengthK), along));
                const float wing = abs(y) - run * (0.63 + seed * 0.2);
                const float fork = exp(-wing * wing * 890.0) * smoothstep(0.015, 0.13, along)
                                 * (1.0 - smoothstep(0.14, 0.42, along - breakup * 0.24)) * (1.0 - t);
                const float root = exp(-r2 * 245.0);
                const float halo = exp(-r2 * 10.0) * 0.032;
                const float mist = exp(-y * y * 31.0 - (along - 0.25) * (along - 0.25) * 8.0)
                                * saturate(0.21 + breakup * 1.22) * start;
                const float3 rgb = i.emit.rgb * (jet * 0.92 + fork * 0.29 + root + halo)
                                 + float3(0.91, 1.55, 2.45) * (root + jet * jet)
                                 + float3(1.45, 0.51, 0.064) * mist;
                return float4(rgb * i.albedo.a * (1.0 - f) * saturate(1.0 - r2), 0.0);
            }
            if (i.aux.w < -0.5) {
                // glint (rays < 0: a gem catching the light): a tight white-hot core, a faint halo, -rays thin
                // straight rays (no muzzle tongue)
                const float ang = atan2(q.y, q.x);
                const float ray = pow(abs(cos(ang * -i.aux.w * 0.5)), 80.0) * exp(-rf * 2.6) * saturate(1.0 - rf);
                const float core = exp(-r2 * 70.0);
                k = core * 1.6 + exp(-r2 * 9.0) * 0.18 * saturate(1.0 - r2) + ray * 1.1;
                const float a = i.albedo.a * (1.0 - f);
                return float4((i.emit.rgb * k + dot(i.emit.rgb, float3(0.333, 0.333, 0.333)) * core * 1.2) * a, 0.0);
            }
            k = exp(-r2 * 5.0) * 0.7 + exp(-r2 * 24.0);
            if (i.aux.w > 0.5) {
                const float ang = atan2(q.y, q.x);
                const float ray = pow(abs(cos(ang * i.aux.w * 0.5 + seed * 6.0)), 10.0);
                k += ray * exp(-rf * 3.5) * 0.9;
                k += exp(-q.y * q.y * 40.0) * saturate(q.x) * exp(-q.x * 1.5) * 1.4;
            }
            k *= saturate(1.0 - r2);
        }
        return float4(i.emit.rgb * (k * i.albedo.a * (1.0 - f)), 0.0);
    }
    if (r2 >= 1.0) discard;
    const float r = sqrt(r2);
    if (mode > 3.5) {
        const float3 P = float3(q * 0.55, seed * 7.0);
        const float4 n1 = FxNoise.Sample(FxNoiseSamp, P);
        const float4 n2 = FxNoise.Sample(FxNoiseSamp, P * 2.7 + float3(0.31, 0.17, 0.0));
        const float n = n1.r * 0.6 + n2.r * 0.4;
        if (mode > 5.5) {
            // ground dust shadow (MSL twin: cinematic_msl.hpp)
            const float d = exp(-r2 * 3.0) * saturate(0.8 + (n - 0.5) * 0.6) * smoothstep(1.0, 0.5, r);
            const float a = d * i.albedo.a * (1.0 - f);
            if (a < 0.002) discard;
            return float4(0.0, 0.0, 0.0, a);
        }
        if (mode < 4.5) {
            const float ang = atan2(q.y, q.x);
            const float streak = FxNoise.Sample(FxNoiseSamp, float3(cos(ang) * 0.45, sin(ang) * 0.45, seed * 3.0 + r * 0.08)).r;
            float d = saturate((0.78 - r) * 2.2 + (n - 0.5) * 1.3 + (streak - 0.5) * 1.2 * r - 0.15);
            d = d * d * (3.0 - 2.0 * d);
            const float rn = r + (n - 0.5) * 0.18;
            const float rim = smoothstep(0.3, 0.5, rn) * (1.0 - smoothstep(0.55, 0.9, rn));
            const float bowl = 1.0 - smoothstep(0.28, 0.5, rn);
            const float3 radial = (i.ax * q.x + i.ay * q.y) / max(r, 1e-3);
            const float slope = rim * 0.6 - bowl * smoothstep(0.05, 0.4, r) * 0.8;
            const float3 nW = normalize(float3(0.0, 1.0, 0.0) + radial * slope);
            const float shade = saturate(dot(nW, fxSunDir.xyz) * 0.8 + 0.35) / max(0.2, saturate(fxSunDir.y * 0.8 + 0.35));
            const float3 light = fxAmbCol.rgb * fxSunCol.a + fxSunCol.rgb * saturate(fxSunDir.y) * shade + i.light.rgb;
            const float ab = d * (0.75 + 0.25 * bowl);
            const float ae = rim * (0.35 + 0.4 * n2.r);
            const float aa = (ab + ae * (1.0 - ab)) * i.albedo.a * smoothstep(1.0, 0.88, r);
            if (aa < 0.003) discard;
            const float3 cb = i.albedo.rgb * (0.65 + 0.7 * n2.r) * light;
            const float3 ce = i.vel * (0.8 + 0.35 * n1.r) * light;
            float3 lit = (cb * ab + ce * ae * (1.0 - ab)) / max(1e-3, ab + ae * (1.0 - ab));
            lit = lerp(lit, fxFogColor.rgb, f);
            const float ember = smoothstep(0.6, 0.82, n2.r) * smoothstep(0.6, 0.05, r) * i.extra.w;
            const float3 e = float3(1.0, 0.32, 0.05) * ember * 4.0 * (1.0 - f);
            return float4((lit + e) * aa, aa);
        }
        const float rr = (r - 0.7) / 0.17;
        float d = exp(-rr * rr) * (0.45 + 1.1 * (n - 0.35)) + exp(-r2 * 3.0) * 0.3 * (1.0 - t) * n;
        d = saturate(d) * smoothstep(1.0, 0.86, r);
        const float a = d * i.albedo.a;
        if (a < 0.003) discard;
        const float sunT = saturate(fxSunDir.y * 0.7 + 0.3);
        float3 lit = i.albedo.rgb * (fxAmbCol.rgb * fxSunCol.a + fxSunCol.rgb * sunT + i.light.rgb) * (0.8 + 0.4 * n2.r);
        lit = lerp(lit, fxFogColor.rgb, f);
        return float4(lit * a, a);
    }
    const float sph = sqrt(1.0 - r2);
    const float3 toEye = normalize(fxFog.xyz - i.wpos);
    const float sc = i.aux.y;
    const float3 P = float3(q * 0.42 * sc, sph * 0.3) + float3(seed * 13.7, seed * 5.3, seed * 9.1) + float3(0.0, -t * 0.32, t * 0.22);
    const float4 n1 = FxNoise.Sample(FxNoiseSamp, P);
    const float4 n2 = FxNoise.Sample(FxNoiseSamp, P * 2.6 + (n1.gba - 0.5) * 0.2);
    const float n = n1.r * 0.62 + n2.r * 0.38;
    const float3 g = (n1.gba - 0.5) * 2.0 * 0.9 + (n2.gba - 0.5) * 2.0 * 0.5;
    if (mode > 2.5) {
        if (r > 0.5 + (n - 0.5) * 0.9) discard;
        const float3 nq = normalize(float3(q, sph) - g * 0.8);
        const float3 nW = normalize(i.ax * nq.x + i.ay * nq.y + toEye * nq.z);
        const float sunT = saturate(dot(nW, fxSunDir.xyz) * 0.8 + 0.2);
        float3 lit = i.albedo.rgb * (fxAmbCol.rgb * fxSunCol.a * (0.7 + 0.3 * nW.y) + fxSunCol.rgb * sunT + i.light.rgb);
        lit = lerp(lit, fxFogColor.rgb, f);
        const float3 hot = i.emit.rgb * i.extra.w * (0.4 + 0.6 * n2.r) * (1.0 - f);
        return float4((lit + hot) * i.albedo.a, i.albedo.a);
    }
    // Wisps, not discs: the noise pushes the outline about (more as the puff ages), then erodes it.
    const float2 qw = q * (1.12 + (n1.r - 0.45) * 0.8) + (n1.gb - 0.5) * (0.5 + 0.5 * t);
    const float sphW = sqrt(saturate(1.0 - dot(qw, qw)));
    const float erode = i.aux.z;
    const float soot = i.aux.w;  // 0 dust .. 1 black smoke: how much of the light the puff swallows
    float dens = saturate((sphW * 1.15 + (n - 0.5) * (1.5 + 0.5 * t) - erode) * (2.2 - 0.7 * soot)) * smoothstep(1.0, 0.72, r);
    float a = dens * i.albedo.a;
    // Soft against the ground under it.
    if (i.extra.z > 0.0) a *= smoothstep(0.0, i.extra.z, i.wpos.y - i.extra.x);
    if (a < 0.003) discard;
    const float3 nq = normalize(float3(qw, sphW * 1.0 + 0.12) - g * 0.7);
    const float3 nW = normalize(i.ax * nq.x + i.ay * nq.y + toEye * nq.z);
    // Self-shadow: how much of the cloud lies between this point and the sun (soot swallows more).
    const float3 sq = float3(dot(fxSunDir.xyz, i.ax), dot(fxSunDir.xyz, i.ay), dot(fxSunDir.xyz, toEye));
    const float2 qs = qw + sq.xy * 0.5;
    const float sphS = sqrt(saturate(1.0 - dot(qs, qs)));
    const float nS = FxNoise.Sample(FxNoiseSamp, P + float3(sq.xy * 0.21 * sc, 0.0)).r;
    const float occ = saturate(sphS * 1.15 + (nS * 0.62 + n2.r * 0.38 - 0.5) * 1.5 - erode);
    const float selfShadow = exp(-occ * (1.2 + 0.5 * soot) * i.albedo.a);
    const float ndl = dot(nW, fxSunDir.xyz);
    const float thin = 1.0 - dens;  // thin parts let the light through (no dark rims)
    const float hb = saturate((i.wpos.y - i.extra.x) / 80.0);  // height above the ground
    // One plume lighting for smoke and dust: the sun side and top bright and warm, the side away from the sun and
    // the underside in the cloud's own shade, cooler (sky light, never black); the thin edges scatter the sun -
    // a little on the sun side, a bright rim when the sun stands behind the smoke.
    const float sunD = pow(saturate(ndl * 0.6 + 0.4), 1.5) * lerp(1.0, selfShadow, 0.85 * dens) +
                       thin * (0.08 + 0.22 * soot * saturate(ndl * 0.5 + 0.5) + pow(saturate(-sq.z), 3.0) * (0.35 + 0.5 * soot));
    const float up = saturate(nW.y * 0.5 + 0.5);
    const float under = 1.0 - up;
    // A smoke column stands in its own shade at its base and in its dense core.
    const float deep = 1.0 - soot * (0.3 * (1.0 - hb) + 0.2 * dens * dens * under);
    const float skyD = (0.5 + 0.5 * up + thin * 0.1) * deep;
    // The sunlit ground under it throws warm light back up.
    const float3 bounce = fxSunCol.rgb * float3(1.0, 0.84, 0.62) * (saturate(fxSunDir.y) * under * 0.1);
    const float3 fire = i.light.rgb * (0.4 + 0.6 * under);  // fires light it from below
    const float3 alb = i.albedo.rgb * (1.0 + 0.3 * soot * thin);  // wisps are paler than the dense body
    float3 lit = alb * (fxAmbCol.rgb * float3(0.94, 0.97, 1.04) * skyD * fxSunCol.a +
                        fxSunCol.rgb * float3(1.08, 1.0, 0.88) * sunD * lerp(1.0, deep, 0.5) + bounce + fire);
    lit += i.light.rgb * (soot * dens * (1.0 - hb) * (0.12 + 0.25 * under));  // firelight caught in the base
    // Heat: the dense core stays hot longest (fire cools from the outside in).
    const float heat = i.extra.w;
    float3 em = float3(0.0, 0.0, 0.0);
    if (heat > 0.001) {
        const float core = sphW * 0.85 + (n - 0.5) * 1.6 + 0.2;
        const float T = saturate(core * heat * 0.98 - (1.0 - heat) * 0.55);
        em = fxFireRamp(T) * i.emit.rgb;
        lit *= 1.0 - 0.5 * saturate(heat * 2.0 - 0.6);  // only while it still glows
        a = min(1.0, a * (1.0 + heat * 0.6));
    }
    lit = lerp(lit, fxFogColor.rgb, f);
    return float4((lit + em * (1.0 - f)) * a, a);
}

// The half-resolution particles blended over the resolved scene (cinematic_msl.hpp fxc_vs / fxc_fs).
float4 fxc_vs(uint vid : SV_VertexID) : SV_Position {
    const float2 p = float2(float((vid << 1) & 2), float(vid & 2));
    return float4(p * 2.0 - 1.0, 0.0, 1.0);
}
Texture2D<float4> FxcHalf : register(t0, space2);
SamplerState FxcHalfSamp : register(s0, space2);
cbuffer FxcFU : register(b0, space3) {
    float4 fxcScale;
};
float4 fxc_fs(float4 pos : SV_Position) : SV_Target0 {
    return FxcHalf.Sample(FxcHalfSamp, pos.xy * fxcScale.xy);
}

// ================================================================================== ambient occlusion
// Screen-space ambient occlusion (render3d/ssao.*, docs/3d-mode.md "Ambient occlusion"; MSL twin
// render3d/ssao_msl.hpp): ssao_fs from the half-size scene depth, ssaoblur_fs its depth-aware 5 x 5 blur. Both
// full-screen (vertex shader fxc_vs).
Texture2D<float4> SsDepth : register(t0, space2);
SamplerState SsDepthSamp : register(s0, space2);
cbuffer SsaoFU : register(b0, space3) {
    float4 ssProj;  // x, y = tan of half the horizontal / vertical field of view, z = near plane, w = far plane
    float4 ssTex;   // xy = 1 / the depth texture's size, zw = the half-resolution viewport (px)
    float4 ssK;     // x radius on screen (world px), y strength, z angle bias, w reach (world px: an occluder's distance)
    float4 ssK2;    // the crease term (green; model shaders only): x radius (world px; 0 = none), y strength, z reach; w the stereo eye's NDC x shift (0 mono)
};
float ssDist(float z) { return ssProj.z * ssProj.w / (ssProj.w - z * (ssProj.w - ssProj.z)); }
float3 ssPos(float2 px) {
    const float dist = ssDist(SsDepth.SampleLevel(SsDepthSamp, px * ssTex.xy, 0.0).r);
    const float2 ndc = float2(px.x / ssTex.z * 2.0 - 1.0, 1.0 - px.y / ssTex.w * 2.0);
    return float3((ndc + float2(ssK2.w, 0.0)) * ssProj.xy * dist, dist);
}
float4 ssao_fs(float4 pos : SV_Position) : SV_Target0 {
    const float2 px = pos.xy;
    if (SsDepth.SampleLevel(SsDepthSamp, px * ssTex.xy, 0.0).r >= 0.99999) return float4(1.0, 1.0, 1.0, 1.0);
    const float3 P = ssPos(px);
    const float3 Pl = ssPos(px - float2(1.0, 0.0)), Pr = ssPos(px + float2(1.0, 0.0));
    const float3 Pt = ssPos(px - float2(0.0, 1.0)), Pb = ssPos(px + float2(0.0, 1.0));
    const float3 dx = abs(Pr.z - P.z) < abs(P.z - Pl.z) ? Pr - P : P - Pl;
    const float3 dy = abs(Pb.z - P.z) < abs(P.z - Pt.z) ? Pb - P : P - Pt;
    float3 n = normalize(cross(dy, dx));
    if (dot(n, P) > 0.0) n = -n;  // towards the eye
    const float rpx = min(ssK.x / (P.z * ssProj.x) * ssTex.z * 0.5, 40.0);
    const float rot = 6.2831853 * frac(52.9829189 * frac(dot(px, float2(0.06711056, 0.00583715))));
    const float r2 = ssK.w * ssK.w;
    float occ = 0.0;
    [unroll] for (int i = 0; i < 10; ++i) {
        const float t = (float(i) + 0.5) / 10.0;
        const float a = rot + float(i) * 2.399963;
        const float2 q = floor(px + float2(cos(a), sin(a)) * (rpx * pow(t, 0.75) + 0.8)) + 0.5;
        const float3 v = ssPos(q) - P;
        const float vv = dot(v, v);
        occ += max(dot(v, n) * rsqrt(vv + 1e-3) - ssK.z, 0.0) * saturate(1.0 - vv / r2);
    }
    const float on = smoothstep(0.6, 1.6, rpx);
    const float ao = lerp(1.0, saturate(1.0 - occ * (ssK.y / 10.0)), on);
    // The crease term: the same taps at a small scale (models only).
    float cao = 1.0;
    if (ssK2.x > 0.0) {
        const float cpx = min(ssK2.x / (P.z * ssProj.x) * ssTex.z * 0.5, 16.0);
        const float c2 = ssK2.z * ssK2.z;
        float cocc = 0.0;
        [unroll] for (int k = 0; k < 6; ++k) {
            const float t = (float(k) + 0.5) / 6.0;
            const float a = rot + 1.3 + float(k) * 2.399963;
            const float2 q = floor(px + float2(cos(a), sin(a)) * (cpx * t + 0.8)) + 0.5;
            const float3 v = ssPos(q) - P;
            const float vv = dot(v, v);
            cocc += max(dot(v, n) * rsqrt(vv + 1e-3) - ssK.z, 0.0) * saturate(1.0 - vv / c2);
        }
        cao = lerp(1.0, saturate(1.0 - cocc * (ssK2.y / 6.0)), smoothstep(0.6, 1.6, cpx));
    }
    return float4(ao, cao, 1.0, 1.0);
}
// ssaoblur_fs: t0 the raw occlusion, t1 the depth.
Texture2D<float4> SsbAo : register(t0, space2);
SamplerState SsbAoSamp : register(s0, space2);
Texture2D<float4> SsbDepth : register(t1, space2);
SamplerState SsbDepthSamp : register(s1, space2);
float4 ssaoblur_fs(float4 pos : SV_Position) : SV_Target0 {
    const float2 px = pos.xy;
    const float z0 = SsbDepth.SampleLevel(SsbDepthSamp, px * ssTex.xy, 0.0).r;
    if (z0 >= 0.99999) return float4(1.0, 1.0, 1.0, 1.0);
    const float d0 = ssDist(z0);
    const float wpp = d0 * ssProj.y * 2.0 / ssTex.w;  // world px per half-resolution pixel at this depth
    float2 sum = float2(0.0, 0.0);
    float wsum = 0.0;
    [unroll] for (int j = -2; j <= 2; ++j)
        [unroll] for (int i = -2; i <= 2; ++i) {
            const float2 o = float2(float(i), float(j));
            const float2 uv = (px + o) * ssTex.xy;
            const float d = ssDist(SsbDepth.SampleLevel(SsbDepthSamp, uv, 0.0).r);
            const float w = saturate(1.0 - abs(d - d0) / ((1.5 + 1.5 * length(o)) * wpp + 0.5)) * (1.0 - 0.06 * dot(o, o));
            sum += SsbAo.SampleLevel(SsbAoSamp, uv, 0.0).rg * w;
            wsum += w;
        }
    const float2 ao = sum / max(wsum, 1e-4);
    return float4(ao, 1.0, 1.0);
}

// ================================================================================== sandstorm shroud
// The "Sandstorm" shroud look (Settings::shroudLook; docs/enhanced-graphics.md / docs/3d-mode.md "Sandstorm shroud";
// MSL twin render3d/haze_msl.hpp - change both together): the unexplored ground under an opaque storm of wind-blown
// dust instead of black. hazePattern = the look, from a point on the ground plane only (2D: the map pixel; 3D: where
// the view ray meets a flat plane - never the terrain, so no relief shows): the top of the dust as a height field
// with its slope (procedural masses and walls + layers of the two noise textures of render/haze_noise.hpp), lit
// slightly from the sun's / moon's side, coloured by its density (a haboob, not clouds: nothing pale), with the
// sand's grain inside, slow surges and the storm's lightning. haze2d_fs: a custom
// shader of SDL's GPU renderer drawing the 2D soft shroud mask (alpha = its darkness) over the view. haze3d_fs:
// full screen over the 3D scene (fxc_vs): the darkness of each pixel's surface from the half-size scene depth
// (shroudAt at its world position), the haze added times it, covering the scene towards full darkness.
cbuffer HazeU : register(b0, space3) {  // render::HazeLook (render/haze_look.hpp)
    float4 hzLo;        // rgb the dust's dense curtains (sRGB-coded, lit for the time of day), a the relief's strength
    float4 hzMid;       // rgb its body, a overall detail strength
    float4 hzHi;        // rgb its thin stretches (a lighter ochre, never pale), a spare
    float4 hzWind;      // xy wind direction (world x, z = 2D y), z clock (s), w world px per screen px (2D)
    float4 hzMap;       // xy the map's size (px), z 1 = the storm goes on beyond the map (2D)
    float4 hzSun;       // xy the ground direction towards the light, z night 0..1
    float4 hzWarm;      // rgb the warm patches' tint, a their strength
    float4 hzFlash;     // lightning: xy its ground point, z its reach (px), w its glow now
    float4 hzFlashCol;  // rgb its light, a the bolt's strength now
    float4 hzBolt[6];   // the bolt: 12 points (xy, zw), 0..7 the channel, 8..11 a branch
    float4 hzPuff[4];   // small gusts (render/storm_gusts.hpp): xy a puff's centre, z half its length, w its strength now
    float4 hzDisc[24];  // the own units' clear discs (render/storm_clear.hpp): xy centre, z full-clear radius, w where it ends (0: unused)
};
// The noise textures (repeat, trilinear): slots 1 / 2 of both shaders.
Texture2D<float4> HzCloud : register(t1, space2);
SamplerState HzCloudSamp : register(s1, space2);
Texture2D<float4> HzWisp : register(t2, space2);
SamplerState HzWispSamp : register(s2, space2);
float hazeHash(float2 p) {
    float3 p3 = frac(float3(p.x, p.y, p.x) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return frac((p3.x + p3.y) * p3.z);
}
float hazeNoise(float2 p) {
    const float2 i = floor(p), f = p - i;
    const float2 s = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    const float a = hazeHash(i), b = hazeHash(i + float2(1.0, 0.0)), c = hazeHash(i + float2(0.0, 1.0)), d = hazeHash(i + float2(1.0, 1.0));
    return lerp(lerp(a, b, s.x), lerp(c, d, s.x), s.y);
}
// The same value noise with its slope: x = the noise 0..1, yz = d noise / d p.
float3 hazeNoiseD(float2 p) {
    const float2 i = floor(p), f = p - i;
    const float2 s = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    const float2 ds = 30.0 * f * f * (f * (f - 2.0) + 1.0);
    const float a = hazeHash(i), b = hazeHash(i + float2(1.0, 0.0)), c = hazeHash(i + float2(0.0, 1.0)), d = hazeHash(i + float2(1.0, 1.0));
    const float k1 = b - a, k2 = c - a, k4 = a - b - c + d;
    return float3(a + k1 * s.x + k2 * s.y + k4 * s.x * s.y, ds * (float2(k1, k2) + k4 * s.yx));
}
// One layer of a noise texture laid over the ground (hzLayer in haze_msl.hpp): x = height 0..1, yz = the height's
// slope in the world (per px), w = alpha.
float4 hzLayerOf(float4 s, float2 ax, float2 inv) {
    const float2 cx = float2(-ax.y, ax.x);
    const float2 g = (s.yz - 0.50196) * 64.25 * inv;  // (the slope code: HazeNoise::kSlopeRange 32 x 255 / 127)
    return float4(s.x, ax * g.x + cx * g.y, s.w);
}
float4 hzCloudLayer(float2 pos, float2 ax, float2 inv, float lod) {
    const float2 cx = float2(-ax.y, ax.x);
    return hzLayerOf(HzCloud.SampleLevel(HzCloudSamp, float2(dot(pos, ax), dot(pos, cx)) * inv, lod), ax, inv);
}
float4 hzWispLayer(float2 pos, float2 ax, float2 inv, float lod) {
    const float2 cx = float2(-ax.y, ax.x);
    return hzLayerOf(HzWisp.SampleLevel(HzWispSamp, float2(dot(pos, ax), dot(pos, cx)) * inv, lod), ax, inv);
}
float hzSeg(float2 p, float2 a, float2 b) {
    const float2 pa = p - a, ba = b - a;
    return length(pa - ba * clamp(dot(pa, ba) / max(dot(ba, ba), 1e-4), 0.0, 1.0));
}
float2 hzBoltPt(int i) {
    const float4 v = hzBolt[i >> 1];
    return (i & 1) != 0 ? v.zw : v.xy;
}
// The own units' clear discs (hzClear in haze_msl.hpp): how much the storm is faded at ground point p, 0 .. 1.
float hzClear(float2 p) {
    float k = 0.0;
    [loop] for (int i = 0; i < 24; ++i) {
        const float4 q = hzDisc[i];
        if (q.w <= 0.0) break;
        const float2 d = p - q.xy;
        if (dot(d, d) < q.w * q.w) k = max(k, 1.0 - smoothstep(q.z, q.w, length(d)));
    }
    return k;
}
// The lightning's light at ground point p (hzLightning in haze_msl.hpp).
float3 hzLightning(float2 p, float fp, float H, float2 G) {
    const float2 dl = p - hzFlash.xy;
    const float r2 = dot(dl, dl) / (hzFlash.z * hzFlash.z);
    if (hzFlash.w <= 0.0 || r2 >= 1.0) return float3(0.0, 0.0, 0.0);
    const float win = (1.0 - r2) * (1.0 - r2);
    const float thin = clamp(1.75 - 1.9 * H, 0.25, 1.6);
    const float face = 1.0 + clamp(dot(G, dl) * rsqrt(dot(dl, dl) + 64.0) * 1.8, -0.6, 1.0);
    float3 c = hzFlashCol.rgb * (hzFlash.w * win * exp(-1.9 * r2) * thin * face);
    if (hzFlashCol.a > 0.0) {
        const float2 pb = p + (float2(hazeNoise(p * (1.0 / 13.0) + 3.7), hazeNoise(p * (1.0 / 13.0) + 41.2)) - 0.5) * 11.0 +
                          (float2(hazeNoise(p * (1.0 / 37.0) + 9.1), hazeNoise(p * (1.0 / 37.0) + 77.7)) - 0.5) * 22.0;
        float dm = 1e9;
        [unroll] for (int i = 0; i < 7; ++i) dm = min(dm, hzSeg(pb, hzBoltPt(i), hzBoltPt(i + 1)));
        float db = 1e9;
        [unroll] for (int j = 8; j < 11; ++j) db = min(db, hzSeg(pb, hzBoltPt(j), hzBoltPt(j + 1)));
        const float wd = max(1.0 * fp, 1.2);
        const float core = exp(-dm * dm / (wd * wd)) + 0.55 * exp(-db * db / (wd * wd * 0.6));
        const float halo = exp(-min(dm, db * 1.4) / (12.0 + 5.0 * fp));
        const float cover = smoothstep(0.27, 0.50, H + (hazeNoise(p * (1.0 / 45.0) + 5.5) - 0.5) * 0.5);
        c += (hzFlashCol.rgb * 2.4 + 0.3) * (hzFlashCol.a * win * (core * (1.0 - 0.93 * cover) + halo * 0.3));
    }
    return c;
}
// The storm's motion at ground point p (hzMotion in haze_msl.hpp, where it is explained): x = the local time (1/3 .. 1/2
// of the clock's speed, varying over the map), yz = the extra drift of this area's own wind.
float3 hzMotion(float2 p) {
    const float t = hzWind.z;
    const float x1 = t * 0.029920 + hazeNoise(p * (1.0 / 980.0) + float2(11.3, 5.7)) * 6.2832;
    const float x2 = t * 0.018644 + hazeNoise(p * (1.0 / 1450.0) + float2(29.1, 3.3)) * 6.2832;
    const float te = 0.416667 * t + 0.0416667 * (33.42 * sin(x1) + 53.64 * sin(x2));
    const float y1 = t * 0.062832 + hazeNoise(p * (1.0 / 800.0) + float2(7.9, 41.3)) * 6.2832;
    const float y2 = t * 0.036960 + hazeNoise(p * (1.0 / 1920.0) + float2(53.1, 17.7)) * 6.2832;
    const float2 dv = 4.138 * float2(sin(y1), -cos(y1)) + 3.788 * float2(sin(y2), -cos(y2));
    return float3(te, dv);
}
// The storm at ground point p (world px); fp = world px per screen px there (hazePattern in haze_msl.hpp, where
// the parts are explained): a haboob's dust - its colour from its density, a slight light, the sand's grain.
float3 hazePattern(float2 p, float fp, float3 mo) {
    const float t = mo.x;  // the local time (hzMotion)
    const float2 w = hzWind.xy, n = float2(-w.y, w.x);
    const float2 wd = w * t + mo.yz;  // the drift: the main wind plus this area's own turning
    const float lf = log2(max(fp, 0.03125));
    const float det = hzMid.a;
    const float al = dot(p, w), ac = dot(p, n);
    // A slow, large warp of the layers' look-ups (nothing tiles: no period shows).
    const float2 wpq = (p - wd * 3.0) * (1.0 / 1100.0);
    const float2 wp = (float2(hazeNoise(wpq + float2(5.3, 9.1)), hazeNoise(wpq + float2(41.7, 23.9))) - 0.5) * 320.0;
    // The big shapes, the dust walls, the slow surges (procedural).
    const float2 q = (p - wd * 2.5) * (1.0 / 1250.0);
    const float3 n0 = hazeNoiseD(q + float2(t * 0.0025, -t * 0.0017));
    const float3 n1 = hazeNoiseD(float2(0.8 * q.x - 0.6 * q.y, 0.6 * q.x + 0.8 * q.y) * 2.07 + float2(17.1 - t * 0.0045, 5.3));
    const float mH = n0.x * 0.64 + n1.x * 0.36;
    const float2 mD = n0.yz * 0.64 + float2(0.8 * n1.y + 0.6 * n1.z, -0.6 * n1.y + 0.8 * n1.z) * 0.745;
    const float3 nd = hazeNoiseD(float2((al - dot(wd, w) * 4.0) * (1.0 / 2100.0), (ac - dot(wd, n) * 4.0) * (1.0 / 5200.0) + t * 0.0006) + 31.7);
    const float wx = clamp((nd.x - 0.52) / 0.28, 0.0, 1.0);
    const float wall = wx * wx * (3.0 - 2.0 * wx);
    const float2 wallG = (w * (nd.y / 2100.0) + n * (nd.z / 5200.0)) * (6.0 * wx * (1.0 - wx) / 0.28);
    const float thin = 1.0 - smoothstep(0.16, 0.44, nd.x);
    const float gust = smoothstep(0.62, 0.9, hazeNoise(float2((al - dot(wd, w) * 70.0) * (1.0 / 1800.0), (ac - dot(wd, n) * 70.0) * (1.0 / 2600.0) - t * 0.004) + 71.3));
    const float2 flow = float2(-mD.y, mD.x);
    // Billows of dust in three sizes, a fine turbulence.
    const float4 c1 = hzCloudLayer(p - wd * 4.0 + n * (t * 0.5) + flow * 60.0 + wp, w, float2(1.0 / 1900.0, 1.0 / 1900.0), max(lf - 2.89, 0.0) + 1.0);
    const float2 a2 = float2(0.9397 * w.x - 0.3420 * w.y, 0.3420 * w.x + 0.9397 * w.y);
    const float4 c2 = hzCloudLayer(p - wd * 8.0 + flow * 80.0 + wp * 0.5 + c1.yz * 8000.0 + float2(311.0, 173.0), a2, float2(1.0 / 760.0, 1.0 / 760.0), max(lf - 1.57, 0.0) + 1.0);
    const float2 a3 = float2(0.8192 * w.x + 0.5736 * w.y, -0.5736 * w.x + 0.8192 * w.y);
    const float4 c3 = hzCloudLayer(p - wd * 13.0 + flow * 50.0 + float2(97.0, 541.0), a3, float2(1.0 / 290.0, 1.0 / 290.0), max(lf - 0.18, 0.0) + 1.0);
    const float2 a4 = float2(0.7660 * w.x - 0.6428 * w.y, 0.6428 * w.x + 0.7660 * w.y);
    const float4 f4 = hzWispLayer(p - wd * 18.0 + flow * 40.0 + c2.yz * 5000.0 + float2(419.0, 67.0), a4, float2(1.0 / 430.0, 1.0 / 430.0), lf + 0.25);
    // The density and the slope; the colour from the density, a slight light from the sun's / moon's side.
    const float H = mH * 0.34 + wall * 0.14 + c1.x * 0.26 + c2.x * 0.17 + c3.x * 0.09;
    const float2 G = mD * (250.0 / 1250.0) + wallG * 220.0 + c1.yz * 190.0 + c2.yz * 48.0 + c3.yz * 8.0;
    float lit = -dot(G, hzSun.xy) * (hzLo.a * det * 0.9);
    lit *= rsqrt(1.0 + lit * lit);
    const float dens = smoothstep(0.38, 0.66, H + wall * 0.06 + gust * 0.04);
    float3 c = hzMid.rgb + (hzHi.rgb - hzMid.rgb) * (saturate((1.0 - dens) * 0.9 + max(lit, 0.0) * 0.35) * det) +
               (hzLo.rgb - hzMid.rgb) * (min(dens * 0.8 + max(-lit, 0.0) * 0.35, 1.0) * det);
    // Warm / cool patches, walls, thin stretches, the turbulence.
    const float3 cool = 1.0 + (1.0 - hzWarm.rgb) * 0.2;
    c *= lerp(cool, hzWarm.rgb, smoothstep(0.32, 0.68, c1.w) * hzWarm.a);
    c *= 1.0 - wall * 0.14;
    c = lerp(c, hzHi.rgb, thin * 0.10);
    c *= 1.0 + (f4.x - 0.5) * (0.10 * det);
    // The sand's grain: granular mottling at two scales, dark specks at two depths (never lighter than the dust).
    const float2 pg = p - wd * 13.0 + flow * 50.0;
    const float g1 = HzWisp.SampleLevel(HzWispSamp, float2(dot(pg, a4), dot(pg, float2(-a4.y, a4.x))) * (1.0 / 150.0) + float2(0.41, 0.13), lf + 1.77).x;
    const float g2 = HzWisp.SampleLevel(HzWispSamp, float2(dot(pg, a2), dot(pg, float2(-a2.y, a2.x))) * (1.0 / 62.0) + float2(0.07, 0.59), lf + 3.05).x;
    c *= 1.0 + ((g1 - 0.5) * 0.20 + (g2 - 0.5) * 0.24) * det * (1.0 + 0.3 * gust);
    const float k1 = HzWisp.SampleLevel(HzWispSamp, (pg + n * ((mH - 0.5) * 60.0)) * (1.0 / 150.0) + float2(0.13, 0.71), lf + 1.77).w;
    const float k2 = HzWisp.SampleLevel(HzWispSamp, (p - wd * 21.0) * (1.0 / 210.0) + float2(0.57, 0.29), lf + 1.29).w;
    c *= 1.0 - saturate(smoothstep(0.3, 0.8, k1) * 0.22 + smoothstep(0.35, 0.85, k2) * 0.14) * (0.4 + 0.6 * dens) * det;
    c += hzLightning(p, fp, H, G);
    return max(c, float3(0.0, 0.0, 0.0));
}
// ---- The edge (separate from the pattern above; twin of the edge block of haze_msl.hpp, where it is explained):
// the storm's end in stages - its body thinning out in billows, a broken zone of clumps and strands, thin veils and
// streamers, loose sand, the small gusts' puffs - measured from the mask's darkness (= a distance) at a bent
// look-up point and 64 / 128 px upwind of it. ----
float hazeDist(float d) {  // px from the nearest fully shrouded cell: 16 at d = 1 .. 96 at d = 0
    return 56.0 - 80.0 * sin(asin(2.0 * saturate(d) - 1.0) / 3.0);
}
float2 hazeEdgeWarp(float2 p, float3 mo) {
    const float4 c = HzCloud.SampleLevel(HzCloudSamp, (p - (hzWind.xy * mo.x + mo.yz) * 4.0) * (1.0 / 540.0) + float2(0.21, 0.67), 0.0);
    const float2 e = min(p, hzMap.xy - p);  // (none at the map's edges, full again a few cells beyond them)
    return (c.xw - 0.5) * (2.7 * 40.0 * smoothstep(8.0, 72.0, abs(min(e.x, e.y))));
}
// The world beyond the map: the distant storm's ramp (darkness for the stages) and its thin airlight (haze_msl.hpp).
float hazeBeyond(float o) {
    return smoothstep(16.0, 224.0, o);
}
float hazeBeyondVeil(float o) {
    return 0.3 * smoothstep(0.0, 160.0, o);
}
// The darkness the scene already has where the mask's darkness is d (shroudLit above; 2D: the same floor).
float hazeFloor(float d) {
    const float x = saturate((1.0 - d) * 5.0);
    return 1.0 - x * x;
}
struct HzFront {
    float dense;  // stages 2 + 3: the storm's dense dust here (the pattern's colour), 0..1
    float veil;   // stage 4 and the gusts' puffs: thin dust over the ground
    float sand;   // stage 5: sand grains and streams (pale)
};
// dw: the mask's darkness at the bent look-up point, m1 / m2: 64 / 128 px upwind of it.
HzFront hazeFront(float2 p, float fp, float3 mo, float dw, float m1, float m2, float widen = 1.0) {  // (widen: haze_msl.hpp)
    const float t = mo.x;
    const float2 w = hzWind.xy, n = float2(-w.y, w.x);
    const float2 wd = w * t + mo.yz;
    const float lf = log2(max(fp, 0.03125));
    const float al = dot(p, w), ac = dot(p, n);
    const bool here = dw > 0.002;
    const float xb = hazeDist(dw) - 16.0;
    const float xu = min(m1 > 0.002 ? hazeDist(m1) + 48.0 : 1e3, m2 > 0.002 ? hazeDist(m2) + 112.0 : 1e3);
    const float X = min(here ? xb + 220.0 * smoothstep(58.0, 80.0, xb) : 1e3, xu);
    const float up = here ? saturate(1.0 - (xu - xb) / 128.0) : 1.0;
    const float gust = smoothstep(0.62, 0.9, hazeNoise(float2((al - dot(wd, w) * 70.0) * (1.0 / 1800.0), (ac - dot(wd, n) * 70.0) * (1.0 / 2600.0) - t * 0.004) + 71.3));
    const float vn = HzWisp.SampleLevel(HzWispSamp, float2(al - dot(wd, w) * 25.0, ac - dot(wd, n) * 25.0) * float2(1.0 / 1100.0, 1.0 / 340.0) + float2(0.31, 0.77), lf + 0.98).x;
    const float sr = HzWisp.SampleLevel(HzWispSamp, float2(al - dot(wd, w) * 34.0, ac - dot(wd, n) * 34.0 + (vn - 0.5) * 50.0) * float2(1.0 / 1800.0, 1.0 / 520.0) + float2(0.55, 0.08), lf + 0.5).x;
    const float sn = HzWisp.SampleLevel(HzWispSamp, float2(al - dot(wd, w) * 30.0, ac - dot(wd, n) * 30.0 + (vn - 0.5) * 36.0) * float2(1.0 / 520.0, 1.0 / 200.0) + float2(0.83, 0.19), lf + 1.4).x;
    const float curl = HzCloud.SampleLevel(HzCloudSamp, (p - wd * 8.0 + n * (t * 1.0)) * (1.0 / 330.0) + float2(0.47, 0.61), max(lf - 0.37, 0.0)).x;
    const float lump = HzCloud.SampleLevel(HzCloudSamp, (p - wd * 12.0 - n * (t * 0.7) + n * ((vn - 0.5) * 30.0)) * (1.0 / 190.0) + float2(0.09, 0.35), max(lf + 0.43, 0.0)).x;
    HzFront f;
    // 2 + 3: a soft ramp over about three cells, moved to and fro by billows, clumps and soft veils.
    // (puffs that grow and thin out in place, each at its own phase and rate: the edge changes shape with the dust
    // itself instead of a pattern sliding under a fixed outline; owner 2026-11-27: "the edges feel just cut")
    const float ph1 = HzCloud.SampleLevel(HzCloudSamp, (p - wd * 3.0) * (1.0 / 420.0) + float2(0.71, 0.27), 0.0).w;
    const float ph2 = HzCloud.SampleLevel(HzCloudSamp, (p - wd * 5.0 + n * (t * 1.5)) * (1.0 / 230.0) + float2(0.13, 0.89), 0.0).w;
    const float grow = (sin(t * 0.31 + ph1 * 25.0) * 0.5) * 0.9 + (sin(t * 0.47 + ph2 * 31.0) * 0.5) * 0.6;
    // (the dense dust is over within about a cell and a half of the full storm - the dissolve sits on the storm's
    // side, so small explored pockets stay readable; owner 2026-11-27)
    const float cov = 1.3 - 1.35 * (X / (44.0 * widen)) + (curl - 0.5) * 1.4 + (lump - 0.5) * 1.1 + (vn - 0.5) * 0.4 + grow * 1.2 + up * gust * 0.2 +
                      0.8 * (1.0 - smoothstep(0.0, 16.0, X));  // (the innermost half cell stays dense: the rim next to full shroud)
    // (a wide soft range: the dust thins out in volume - translucent, lighter puffs - instead of ending along a line)
    f.dense = smoothstep(-0.15, 1.05, cov);
    // 4: thin veils and broad streamers; a faint patchy halo all round within the band.
    const float f4 = 1.0 - smoothstep(16.0, 140.0 * (0.9 + 0.1 * gust), X);
    const float halo = here ? 1.0 - smoothstep(6.0, 46.0, xb) : 0.0;
    float veil = max(f4 * (0.02 + 0.12 * smoothstep(0.4, 0.78, vn) + 0.08 * smoothstep(0.62, 0.86, sr)) * (0.6 + 0.8 * saturate(grow + 0.5)),
                     halo * (0.02 + 0.16 * smoothstep(0.4, 0.74, (lump + vn) * 0.5)));
    // The small gusts' puffs.
    const float f5 = 1.0 - smoothstep(24.0, 150.0, X);
    float puff = 0.0;
    [unroll] for (int i = 0; i < 4; ++i) {
        const float4 q = hzPuff[i];
        const float2 dl = p - q.xy;
        const float pa = dot(dl, w) / q.z, pc = dot(dl, n) / (q.z * 0.42);
        const float r2 = pa * pa * (pa > 0.0 ? 1.7 : 0.75) + pc * pc;
        puff = max(puff, q.w * saturate(1.0 - r2));
    }
    veil = 1.0 - (1.0 - veil) * (1.0 - puff * (0.35 + 0.65 * smoothstep(0.25, 0.7, (vn + lump) * 0.5)) * smoothstep(0.0, 0.35, f5) * 1.4);
    f.veil = min(veil, 0.5);
    // 5: loose sand - darker grains and faint soft drifts low over the ground (slow).
    const float grain = HzWisp.SampleLevel(HzWispSamp, float2(al - dot(wd, w) * 50.0, ac - dot(wd, n) * 50.0) * float2(1.0 / 420.0, 1.0 / 260.0) + float2(0.13, 0.71), lf + 0.8).w;
    f.sand = f5 * min(smoothstep(0.55, 0.84, sn) * (0.10 + 0.04 * gust) + smoothstep(0.1, 0.55, grain) * (0.08 + 0.05 * gust), 0.3);
    return f;
}
struct HzOver {
    float3 rgb;  // the colour times its coverage
    float a;     // the coverage
};
// The storm over its dust over the ground, at least `lowest` of it (the scene's own darkness: hazeFloor).
HzOver hazeOver(HzFront f, float lowest, float3 pattern) {
    const float3 veil = lerp(hzMid.rgb, hzHi.rgb, 0.4);
    const float fv = f.veil * (1.0 - lowest), fs = f.sand * (1.0 - lowest);  // (none where the floor reaches 1)
    const float aD = 1.0 - (1.0 - fv) * (1.0 - fs);
    HzOver o;
    o.rgb = lerp(veil, pattern, smoothstep(0.08, 0.6, f.dense)) * f.dense +
            (lerp(hzMid.rgb, hzHi.rgb, 0.5) * fs + lerp(hzMid.rgb, hzHi.rgb, 0.55) * (fv * (1.0 - fs))) * (1.0 - f.dense);
    o.a = f.dense + (1.0 - f.dense) * aD;
    const float more = max(lowest - o.a, 0.0);
    o.rgb += pattern * more;
    o.a += more;
    return o;
}
// The storm faded by k (hzClear), never below `lowest` (the black shroud's darkness there: shrouded ground stays covered).
HzOver hazeClearOver(HzOver o, float k, float lowest) {
    if (k > 0.0) {
        const float a2 = max(o.a * (1.0 - k), lowest);
        o.rgb *= a2 / max(o.a, 1e-4);
        o.a = a2;
    }
    return o;
}

// Previously explored ground gets two low sheets moving at different
// speeds. They sample world coordinates, so the camera never drags them.
// Neither layer contributes to the opaque storm or the raised dust.
float4 hzExplored(float2 p, float fp, Texture2D<float4> mask, SamplerState ms) {
    if (hzMap.w < 0.5 || any(p < 0.0) || any(p > hzMap.xy)) return float4(0.0, 0.0, 0.0, 0.0);
    const float fog = mask.SampleLevel(ms, p / hzMap.xy, 0.0).r;
    if (fog < 0.002) return float4(0.0, 0.0, 0.0, 0.0);
    const float2 wind = hzWind.xy;
    const float2 q = float2(dot(p, wind), dot(p, float2(-wind.y, wind.x)));
    const float t = hzWind.z / 3600.0;
    const float lf = log2(max(fp, 0.5));
    const float2 uv = q / float2(640.0, 352.0) - float2(82.0, 4.0) * t;
    const float4 cloud = HzCloud.SampleLevel(HzCloudSamp, uv, max(0.0, lf - 0.5));
    const float2 eddy = q / float2(492.0, 285.0) - float2(149.0, 9.0) * t + cloud.ar * 0.18;
    const float veil = HzCloud.SampleLevel(HzCloudSamp, eddy, max(0.0, lf + 1.0)).a;
    const float2 streak = q / float2(612.0, 258.0) - float2(207.0, 11.0) * t + float2(cloud.r, veil) * 0.29;
    const float wisp = HzWisp.SampleLevel(HzWispSamp, streak, max(0.0, lf + 3.0)).r;
    // Two rolling layers break up the faster, wind-combed dust.
    // Red reaches zero at the clear side even as the boundary stirs.
    const float body = saturate(0.5 + (cloud.a + veil - 1.0) * 1.1 + (cloud.r - 0.5) * 0.61);
    const float wisps = smoothstep(0.19, 0.82, wisp);
    const float rim = fog + fog * (1.0 - fog) * (cloud.r - 0.5) * 1.6;
    const float light = saturate(0.06 + body * 0.55 + wisps * 0.43);
    const float3 glow = hzHi.rgb * lerp(float3(1.04, 1.06, 1.08), float3(1.41, 1.69, 1.82), hzSun.z);
    const float3 dust = lerp(hzLo.rgb * 0.42, glow, light * light);
    const float a = smoothstep(0.0, 1.0, rim) * (0.36 + 0.16 * body + 0.09 * wisps);
    return float4(dust * a, a);
}
HzOver hzOverExplored(HzOver storm, float4 dust) {
    const float openGround = 1.0 - storm.a;
    storm.rgb += openGround * dust.rgb;
    storm.a += openGround * dust.a;
    return storm;
}

// haze2d_fs: SDL's GPU-renderer vertex stage (TmIn: colour, uv); slot 0 = the drawn soft shroud mask (uv 0..1 over
// the map, beyond for the view outside it), slots 1 / 2 = the noise textures.
Texture2D<float4> Hz2Mask : register(t0, space2);
SamplerState Hz2MaskSamp : register(s0, space2);
// The mask's darkness at map pixel q (hz2Dark in haze_msl.hpp: hzMap.z 2 = the ground beyond the map under the
// distant storm; 1 = full darkness beyond, rising over the map's last 16 px).
float hz2Dark(float2 q, float k) {
    const float2 m = hzMap.xy;
    float d = Hz2Mask.SampleLevel(Hz2MaskSamp, clamp(q / m, 0.0, 1.0), 0.0).a * k;
    if (hzMap.z > 1.5) {
        const float2 o = max(max(-q, q - m), float2(0.0, 0.0));
        if (o.x + o.y > 0.0) d = 1.0 - (1.0 - d) * (1.0 - hazeBeyond(length(o)));
    } else if (hzMap.z > 0.5) {
        const float2 e = min(q, hzMap.xy - q);
        d = max(d, 1.0 - smoothstep(0.0, 16.0, min(e.x, e.y)));
    }
    return d;
}
float4 haze2d_fs(TmIn i) : SV_Target {
    const float2 p = i.uv * hzMap.xy;
    const float d = hz2Dark(p, i.color.a);
    const bool deep = d >= 0.999;  // deep in the storm: the pattern alone
    const float4 dust = deep ? float4(0.0, 0.0, 0.0, 0.0) : hzExplored(p, hzWind.w, Hz2Mask, Hz2MaskSamp);
    const float3 mo = hzMotion(p);
    HzFront f;
    f.dense = 1.0;
    f.veil = f.sand = 0.0;
    if (!deep) {
        const float2 pw = p + hazeEdgeWarp(p, mo);
        const float dw = hz2Dark(pw, i.color.a);
        const float m1 = hz2Dark(pw - hzWind.xy * 64.0, i.color.a);
        const float m2 = hz2Dark(pw - hzWind.xy * 128.0, i.color.a);
        if (max(max(d, dw), max(m1, m2)) < 0.002) return float4(dust.rgb / max(dust.a, 1e-4), dust.a);  // clear ground, no storm near
        f = hazeFront(p, hzWind.w, mo, dw, m1, m2);
        if (hzMap.z > 1.5) f.veil = max(f.veil, hazeBeyondVeil(length(max(max(-p, p - hzMap.xy), float2(0.0, 0.0)))));
    }
    const float lowest = hazeFloor(d);
    float3 pat = hzMid.rgb;
    if (max(f.dense, lowest) > 0.003) pat = hazePattern(p, hzWind.w, mo);
    if (deep) return float4(pat, 1.0);
    const HzOver o = hzOverExplored(hazeClearOver(hazeOver(f, lowest, pat), hzClear(p), lowest), dust);
    return float4(o.rgb / max(o.a, 1e-4), o.a);
}

// haze3d_fs: slot 0 = the half-size scene depth, slots 1 / 2 = the noise textures, slot 3 = the shroud mask (linear
// clamp); b1 = Haze3U.
Texture2D<float4> Hz3Depth : register(t0, space2);
SamplerState Hz3DepthSamp : register(s0, space2);
Texture2D<float4> Hz3Mask : register(t3, space2);
SamplerState Hz3MaskSamp : register(s3, space2);
cbuffer Haze3U : register(b1, space3) {
    float4 hz3Eye;    // xyz the camera, w the haze plane's height (world px)
    float4 hz3Fwd;    // xyz view direction, w tan of half the horizontal field of view
    float4 hz3Right;  // xyz screen right, w tan of half the vertical field of view
    float4 hz3Up;     // xyz screen up, w near plane
    float4 hz3View;   // xy the scene viewport (px), z far plane, w the depth's px per scene px
    float4 hz3Tex;    // xy 1 / the depth texture's size, z darkness where nothing was drawn, w the map edge fade on
    float4 hz3Edge;   // the world beyond the map (PointLightsU::edge; x 0 = off)
    float4 hz3Xtra;   // x the edge's dust thins with the surface's height over the storm's floor (px; 0 = off; > 0: the sand smoke's base), y the edge ramp's widening, w the stereo eye's NDC x shift (Camera3D::ndcShiftX; 0 mono)
};
float3 hz3Ray(float2 px) {
    const float2 ndc = float2(px.x / hz3View.x * 2.0 - 1.0, 1.0 - px.y / hz3View.y * 2.0);
    return hz3Fwd.xyz + hz3Right.xyz * ((ndc.x + hz3Xtra.w) * hz3Fwd.w) + hz3Up.xyz * (ndc.y * hz3Right.w);
}
// The shroud at world point p (xz) - twin of shroudAt in lights_msl.hpp / SHROUD_AT above, with hz3Edge: x = its
// darkness (the storm's), y = the darkness the lit shaders gave the surface there (shroudLit with this pass on; the
// map's edge fade as it is).
float2 hz3ShroudT(Texture2D<float4> T, SamplerState S, float2 p) {
    const float2 m = hzMap.xy;
    const float2 o = max(max(-p, p - m), float2(0.0, 0.0));
    float s;
    if (hz3Edge.x < 0.5 || o.x + o.y <= 0.0) {
        s = T.SampleLevel(S, p / m, 0.0).a;
    } else if (dot(o, o) >= 224.0 * 224.0) {
        s = 1.0;  // (the world beyond the map: the full storm from 7 cells out)
    } else {
        const float d = length(o);
        const float2 e = clamp(p, float2(0.0, 0.0), m);
        const float r = 80.0 * smoothstep(0.0, 96.0, d);
        const float wgt = o.x / (o.x + o.y);
        float a = 0.0, sum = 0.0;
        [unroll] for (int k = -3; k <= 3; ++k) {
            const float kw = exp(-float(k * k) / 5.0), of = float(k) * (r / 3.0);
            float val = 0.0;
            if (wgt > 0.0) val += wgt * T.SampleLevel(S, float2(e.x, clamp(e.y + of, 0.0, m.y)) / m, 0.0).a;
            if (wgt < 1.0) val += (1.0 - wgt) * T.SampleLevel(S, float2(clamp(e.x + of, 0.0, m.x), e.y) / m, 0.0).a;
            a += kw * val;
            sum += kw;
        }
        s = 1.0 - (1.0 - a / sum) * (1.0 - hazeBeyond(d));  // (the lit shaders' storm rule, both modes)
    }
    float lit = hazeFloor(s);
    if (hz3Tex.w > 0.5) {
        const float2 e = min(p, m - p);
        const float fade = 1.0 - smoothstep(0.0, 8.0, min(e.x, e.y));
        s = max(s, fade);
        lit = max(lit, fade);
    }
    return float2(s, lit);
}
float2 hz3Shroud(float2 p) { return hz3ShroudT(Hz3Mask, Hz3MaskSamp, p); }
// The surface the depth texel q (its px) shows: xy = hz3Shroud there, zw = its ground point (world xz; where nothing
// was drawn: full darkness at the haze plane's point g).
float4 hz3Dark(float2 q, float2 g) {
    const float z = Hz3Depth.SampleLevel(Hz3DepthSamp, q * hz3Tex.xy, 0.0).r;
    if (z >= 0.99999) return float4(hz3Tex.z, hz3Tex.z, g);
    const float n = hz3Up.w, f = hz3View.z;
    const float dist = n * f / (f - z * (f - n));
    const float3 P = hz3Eye.xyz + hz3Ray(q / hz3View.w) * dist;
    return float4(hz3Shroud(P.xz), P.xz);
}
// The mask's darkness at ground point q for the edge's other look-ups (hz3Upwind in haze_msl.hpp).
float hz3UpwindT(Texture2D<float4> T, SamplerState S, float2 q) {
    const float2 m = hzMap.xy;
    float s = T.SampleLevel(S, clamp(q, float2(0.0, 0.0), m) / m, 0.0).a;
    if (hz3Edge.x > 0.5) s = max(s, hazeBeyond(length(max(max(-q, q - m), float2(0.0, 0.0)))));
    if (hz3Tex.w > 0.5) {
        const float2 e = min(q, m - q);
        s = max(s, 1.0 - smoothstep(0.0, 16.0, min(e.x, e.y)));
    }
    return s;
}
float hz3Upwind(float2 q) { return hz3UpwindT(Hz3Mask, Hz3MaskSamp, q); }
Texture2D<float4> Hz3Eased : register(t4, space2);  // (the sand smoke's base: the time-eased mask - haze_msl.hpp haze3d_fs)
SamplerState Hz3EasedSamp : register(s4, space2);
float4 haze3d_fs(float4 pos : SV_Position) : SV_Target0 {
    const float2 px = pos.xy;
    const float3 r = hz3Ray(px);
    const float t = r.y < -1e-4 ? min((hz3Eye.w - hz3Eye.y) / r.y, hz3View.z) : hz3View.z;
    const float2 g = hz3Eye.xz + r.xz * t;
    const float fp = max(length(ddx(g)), length(ddy(g)));
    // (a full-size depth - the sand smoke's base, smoke2 - is read half a texel off: its four taps make a 2 x 2 box, a
    // one-pixel soft edge beside the multisampled geometry instead of stairs; the half-size depth as before)
    // (stormedge: the full-size depth as a cross centred on the pixel + `seam`, a hidden neighbour's storm over it -
    // haze_msl.hpp)
    float4 dm;
    float seam = 0.0;
    if (hz3View.w > 0.99) {
        const float2 c = floor(px) + 0.5;
        const float4 dc = hz3Dark(c, g), dl = hz3Dark(c - float2(1.0, 0.0), g), dr = hz3Dark(c + float2(1.0, 0.0), g);
        const float4 du = hz3Dark(c - float2(0.0, 1.0), g), dd = hz3Dark(c + float2(0.0, 1.0), g);
        dm = (dc * 4.0 + dl + dr + du + dd) * 0.125;
        seam = 0.85 * smoothstep(0.8, 0.98, max(max(dl.x, dr.x), max(du.x, dd.x)));
    } else {
        const float2 h = px * hz3View.w - 0.5;
        const float2 b = floor(h), f = h - b;
        const float4 d00 = hz3Dark(b + float2(0.5, 0.5), g), d10 = hz3Dark(b + float2(1.5, 0.5), g);
        const float4 d01 = hz3Dark(b + float2(0.5, 1.5), g), d11 = hz3Dark(b + float2(1.5, 1.5), g);
        dm = lerp(lerp(d00, d10, f.x), lerp(d01, d11, f.x), f.y);
    }
    const bool smoke = hz3Xtra.x > 0.0;  // (smoke4: the sand smoke's base - haze_msl.hpp)
    float d = saturate(dm.x);
    const float lit = saturate(dm.y);
    if (smoke && d < 0.999 && all(dm.zw >= float2(0.0, 0.0)) && all(dm.zw <= hzMap.xy))
        d = max(d, Hz3Eased.SampleLevel(Hz3EasedSamp, dm.zw / hzMap.xy, 0.0).a);
    const bool deep = d >= 0.999;  // deep in the storm: the pattern alone
    const float4 dust = deep ? float4(0.0, 0.0, 0.0, 0.0) : hzExplored(dm.zw, fp, Hz3Mask, Hz3MaskSamp);
    const float3 mo = hzMotion(g);
    HzFront e;
    e.dense = 1.0;
    e.veil = e.sand = 0.0;
    if (!deep) {
        const float2 pw = dm.zw + hazeEdgeWarp(g, mo);
        float dw = hz3Upwind(pw);
        float m1 = hz3Upwind(pw - hzWind.xy * 64.0), m2 = hz3Upwind(pw - hzWind.xy * 128.0);
        if (smoke) {
            dw = max(dw, hz3UpwindT(Hz3Eased, Hz3EasedSamp, pw));
            m1 = max(m1, hz3UpwindT(Hz3Eased, Hz3EasedSamp, pw - hzWind.xy * 64.0));
            m2 = max(m2, hz3UpwindT(Hz3Eased, Hz3EasedSamp, pw - hzWind.xy * 128.0));
        }
        if (max(max(d, dw), max(m1, m2)) < 0.002) return dust;
        e = hazeFront(g, fp, mo, dw, m1, m2, smoke ? hz3Xtra.y : 1.0);
        if (smoke) {
            const float kb = smoothstep(0.02, 0.3, dw);
            e.veil *= kb;
            e.sand *= kb;
        }
        if (hz3Xtra.x > 0.0) {  // (smoke3: the edge's dust thins with the surface's height: haze_msl.hpp)
            const float zc = Hz3Depth.SampleLevel(Hz3DepthSamp, px * hz3View.w * hz3Tex.xy, 0.0).r;
            if (zc < 0.99999) {
                const float zd = hz3Up.w * hz3View.z / (hz3View.z - zc * (hz3View.z - hz3Up.w));
                const float hs = max(hz3Eye.y + r.y * zd - hz3Eye.w, 0.0);
                const float fall0 = exp(-hs / hz3Xtra.x);
                // (none towards full darkness - exactly none from 0.98: no hidden surface's height shapes the opaque storm)
                const float kd = smoothstep(0.8, 0.98, d);
                const float fall = kd >= 1.0 ? 1.0 : lerp(fall0, 1.0, kd);
                e.dense *= fall;
                e.veil *= fall;
                e.sand *= fall;
            }
        }
        if (hz3Edge.x > 0.5) e.veil = max(e.veil, hazeBeyondVeil(length(max(max(-dm.zw, dm.zw - hzMap.xy), float2(0.0, 0.0)))));
    }
    float3 pat = hzMid.rgb;
    if (max(max(e.dense, lit), seam) > 0.003) pat = hazePattern(g, fp, mo);
    if (deep) return float4(pat, 1.0);
    float kc = hzClear(dm.zw);
    if (smoke && kc > 0.0)
        kc = saturate(kc * 1.5 + (hazeNoise(dm.zw * (1.0 / 23.0) + 7.1) * 0.65 + hazeNoise(dm.zw * (1.0 / 9.0) + 2.3) * 0.35 - 0.5) * 0.9);
    const HzOver o = hzOverExplored(hazeClearOver(hazeOver(e, lit, pat), kc, lit), dust);
    const float a = max(1.0 - (1.0 - o.a) / max(1.0 - lit, 1e-3), smoothstep(0.8, 0.98, d));
    return float4(lerp(o.rgb, pat, seam), lerp(a, 1.0, seam));  // (stormedge: the seam - haze_msl.hpp)
}

// The volumetric storm (3D Reimagined; docs/3d-mode.md "Volumetric sandstorm"; MSL twin kHaze3dVol in haze_msl.hpp, where
// it is explained): haze3dmap_fs the world-space dust map, haze3dvol_fs the half-resolution march, haze3dcomp_fs the
// full-resolution composite. Slot 4 = the dust map, slot 5 = the march (both linear clamp); b2 = Haze3VU.
Texture2D<float4> Hz3Dust : register(t4, space2);
SamplerState Hz3DustSamp : register(s4, space2);
Texture2D<float4> Hz3Vol : register(t5, space2);
SamplerState Hz3VolSamp : register(s5, space2);
Texture2D<float4> Hz3Hgt : register(t4, space2);    // (the map pass: the terrain's height, R16 (h + 64) / 512)
SamplerState Hz3HgtSamp : register(s4, space2);
Texture3D<float4> Hz3Noise : register(t5, space2);  // (the march: the tiling 3D noise)
SamplerState Hz3NoiseSamp : register(s5, space2);
cbuffer Haze3VU : register(b2, space3) {
    float4 hz3vRegion;  // xy the dust map's world origin (px), zw its world size (px)
    float4 hz3vVol;     // x the march's floor below the camera's ground (px), y its top above it (px), z -, w the steps
    float4 hz3vLight;   // x the light's height (sin of its elevation), y / z the darkest / brightest light, w jitter on
    float4 hz3vMisc;    // x 1 / steps, y the dust's scale height H (px), z a plume's extra (x H), w the density gain
    float4 hz3vSun;     // xyz towards the light (unit), w the self-shadow probe's length (px)
    float4 hz3vNoise;   // x 1 / the 3D noise's period (per px), y its rise (px/s), z the warp's strength, w the drift scale
    float4 hz3vPrevEye;    // the temporal resolve: last frame's camera in this frame's coordinates, w 1 = history valid
    float4 hz3vPrevFwd;    // w tan of half the horizontal field of view
    float4 hz3vPrevRight;  // w tan of half the vertical field of view
    float4 hz3vPrevUp;     // w the new frame's weight
    float4 hz3vPrevShift;  // x last frame's NDC x shift (the same eye's: Camera3D::ndcShiftX; 0 mono)
};
Texture2D<float4> Hz3Cur : register(t4, space2);  // (the resolve: this frame's march; slot 5 Hz3Vol = the history)
SamplerState Hz3CurSamp : register(s4, space2);
float hzGroundRaw(float2 p) {
    return Hz3Hgt.SampleLevel(Hz3HgtSamp, (p - hz3vRegion.xy) / hz3vRegion.zw, 0.0).r * 512.0 - 64.0 - hz3vVol.z;
}
float hzGround(float2 p, float s) {
    const float k = smoothstep(0.8, 0.98, s);
    return k >= 1.0 ? hz3Eye.w : lerp(hzGroundRaw(p), hz3Eye.w, k);
}
float hzPlume(float2 p, float3 mo) {
    const float2 wd = hzWind.xy * mo.x + mo.yz;
    const float2 q = (p - wd * 5.0) * (1.0 / 520.0);
    const float a = hazeNoise(q + float2(3.1, 7.7) + mo.x * 0.004);
    const float c = HzCloud.SampleLevel(HzCloudSamp, (p - wd * 8.0) * (1.0 / 700.0) + float2(0.37, 0.11), 1.0).w;
    return smoothstep(0.55, 0.85, a * 0.6 + c * 0.5);
}
float4 haze3dmap_fs(float4 pos : SV_Position) : SV_Target0 {
    const float k = hz3vRegion.z / hz3View.x;
    const float2 p = hz3vRegion.xy + pos.xy * k;
    const float3 mo = hzMotion(p);
    const float pl = hzPlume(p, mo);
    const float2 sh = hz3Shroud(p);
    const float d = saturate(sh.x), lowest = saturate(sh.y);
    const float hG = hzGround(p, d);
    const float gEnc = saturate((hG - hz3Eye.w + 64.0) / 320.0);
    const float hm = (0.4 + 0.6 * d * d) * (1.0 + hz3vMisc.z * pl * d * d * d * d) / (1.0 + hz3vMisc.z);
    if (d >= 0.999) return float4(1.0, 1.0, hm, gEnc);
    float avg = 0.0;
    [unroll] for (int i = 0; i < 4; ++i) {
        const float2 o = float2(i == 0 ? 64.0 : i == 1 ? -64.0 : 0.0, i == 2 ? 64.0 : i == 3 ? -64.0 : 0.0);
        avg += hzGround(p + o, hz3Upwind(p + o));
    }
    const float low = saturate((avg * 0.25 - hG) / 40.0);
    const float2 pw = p + hazeEdgeWarp(p, mo);
    const float dw = hz3Upwind(pw);
    const float m1 = hz3Upwind(pw - hzWind.xy * 64.0), m2 = hz3Upwind(pw - hzWind.xy * 128.0);
    const float beyond = hz3Edge.x > 0.5 ? hazeBeyondVeil(length(max(max(-p, p - hzMap.xy), float2(0.0, 0.0)))) : 0.0;
    if (max(max(d, dw), max(m1, m2)) < 0.002 && beyond <= 0.0) return float4(0.0, 1.0, hm, gEnc);
    HzFront e = hazeFront(p, k, mo, dw, m1, m2);
    e.veil = max(e.veil, beyond);
    const HzOver o1 = hazeOver(e, lowest, float3(1.0, 1.0, 1.0)), o0 = hazeOver(e, lowest, float3(0.0, 0.0, 0.0));
    const float a = saturate(o1.a);
    const float aLow = 1.0 - pow(1.0 - min(a, 0.999), 1.0 + 0.8 * low);
    return float4(aLow, saturate((o1.rgb.g - o0.rgb.g) / max(a, 1e-4)), hm, gEnc);
}
float hzIgn(float2 q, float frame) {
    q += 5.588238 * frame;
    return frac(52.9829189 * frac(dot(q, float2(0.06711056, 0.00583715))));
}
float hzSmoke(float3 q, float warp) {
    const float w = Hz3Noise.SampleLevel(Hz3NoiseSamp, q * 0.43 + float3(0.31, 0.17, 0.73), 0.0).r;
    q += (w - 0.5) * warp;
    return Hz3Noise.SampleLevel(Hz3NoiseSamp, q, 0.0).r * 0.62 + Hz3Noise.SampleLevel(Hz3NoiseSamp, q * 2.03 + float3(0.5, 0.2, 0.9), 0.0).r * 0.38;
}
float4 haze3dvol_fs(float4 pos : SV_Position) : SV_Target0 {
    const float2 q = pos.xy;
    const float3 r = hz3Ray(q / hz3View.w);
    const float rl = length(r);
    const float z = Hz3Depth.SampleLevel(Hz3DepthSamp, q * hz3Tex.xy, 0.0).r;
    const float n = hz3Up.w, f = hz3View.z;
    float tHit = f, dHit = hz3Tex.z;
    if (z < 0.99999) {
        tHit = n * f / (f - z * (f - n));
        dHit = hz3Shroud((hz3Eye.xyz + r * tHit).xz).x;
    }
    const float tFloor = r.y < -1e-4 ? (hz3Eye.w - hz3Eye.y) / r.y : f;
    const float kEnd = smoothstep(0.8, 0.98, dHit);
    const float tEnd = min(kEnd >= 1.0 ? tFloor : lerp(tHit, tFloor, kEnd), f);  // (exactly tFloor: not a rounding of the hidden depth)
    const float kc = (z < 0.99999 && dHit < 0.8) ? hzClear((hz3Eye.xyz + r * tHit).xz) : 0.0;
    const float thin = lerp(0.6, 1.0, smoothstep(0.3, 0.9, dHit)) * (1.0 - 0.9 * kc);
    const float yLo = hz3Eye.w + hz3vVol.x, yHi = hz3Eye.w + hz3vVol.y;
    float tA = 0.0, tB = tEnd;
    if (abs(r.y) > 1e-5) {
        const float ta = (yHi - hz3Eye.y) / r.y, tb = (yLo - hz3Eye.y) / r.y;
        tA = max(min(ta, tb), 0.0);
        tB = min(max(ta, tb), tEnd);
    } else if (hz3Eye.y > yHi || hz3Eye.y < yLo) {
        tB = 0.0;
    }
    if (tB <= tA) return float4(0.0, 1.0, 1.0, tEnd / f);
    const float te = hzWind.z * 0.416667;
    const float2 wd = hzWind.xy * te * hz3vNoise.w;
    const float3 o3 = float3(-wd.x, -te * hz3vNoise.y - hz3Eye.w, -wd.y);
    const int N = int(hz3vVol.w);
    const float span = tB - tA;
    const float j = hz3vLight.w > 0.5 ? hzIgn(q, hz3vLight.w - 1.0) : 0.5;
    const float2 inv = 1.0 / hz3vRegion.zw;
    const float3 sunP = hz3vSun.xyz * hz3vSun.w;
    float T = 1.0, sF = 0.0, sL = 0.0, sT = 0.0;
    [loop] for (int i = 0; i < N; ++i) {
        const float s = (float(i) + j) * hz3vMisc.x;
        const float t = tA + span * (1.0 - (1.0 - s) * (1.0 - s));
        const float dl = span * 2.0 * (1.0 - s) * hz3vMisc.x * rl;
        const float3 P = hz3Eye.xyz + r * t;
        const float4 m = Hz3Dust.SampleLevel(Hz3DustSamp, (P.xz - hz3vRegion.xy) * inv, 0.0);
        if (m.r <= 0.0) continue;
        const float hG = m.a * 320.0 - 64.0 + hz3Eye.w;
        const float H = hz3vMisc.y * (1.0 + hz3vMisc.z) * max(m.b, 0.05);
        const float h = max(P.y - hG, 0.0);
        const float prof = exp(-h / H);
        if (prof < 0.004) continue;
        const float3 nq = (P + o3) * hz3vNoise.x;
        const float sm = hzSmoke(nq, hz3vNoise.z);
        const float shape = smoothstep(0.30, 0.78, sm + 0.42 * prof);
        const float tc = -log(1.0 - min(m.r, 0.999));
        const float rho = tc / H * prof * shape * hz3vMisc.w * thin;
        const float a = 1.0 - exp(-rho * dl);
        if (a <= 0.0) continue;
        const float profS = exp(-max(h + sunP.y, 0.0) / H);
        const float shS = smoothstep(0.30, 0.78, hzSmoke(nq + sunP * hz3vNoise.x, hz3vNoise.z) + 0.42 * profS);
        const float occ = tc / H * profS * shS * hz3vMisc.w * hz3vSun.w;
        const float lt = lerp(hz3vLight.y, hz3vLight.z, exp(-occ * 0.9)) * (0.92 + 0.12 * (1.0 - prof));
        const float wgt = T * a;
        sF += wgt * m.g;
        sL += wgt * lt;
        sT += wgt * t;
        T *= 1.0 - a;
        if (T < 0.003) break;
    }
    const float A = 1.0 - T;
    if (A < 1e-4) return float4(0.0, 1.0, 1.0, tEnd / f);
    return float4(A, sF / A, sL / A, sT / A / f);
}
// The temporal resolve (haze3dres_fs in haze_msl.hpp).
float4 haze3dres_fs(float4 pos : SV_Position) : SV_Target0 {
    const float2 q = pos.xy;
    const float4 c = Hz3Cur.SampleLevel(Hz3CurSamp, q * hz3Tex.xy, 0.0);
    if (hz3vPrevEye.w < 0.5) return c;
    float4 mn = c, mx = c;
    [unroll] for (int y = -1; y <= 1; ++y)
        [unroll] for (int x = -1; x <= 1; ++x) {
            if (x == 0 && y == 0) continue;
            const float4 sv = Hz3Cur.SampleLevel(Hz3CurSamp, (q + float2(x, y)) * hz3Tex.xy, 0.0);
            mn = min(mn, sv);
            mx = max(mx, sv);
        }
    const float3 P = hz3Eye.xyz + hz3Ray(q / hz3View.w) * (c.a * hz3View.z);
    const float3 dp = P - hz3vPrevEye.xyz;
    const float zf = dot(dp, hz3vPrevFwd.xyz);
    if (zf <= 1.0) return c;
    const float2 ndc = float2(dot(dp, hz3vPrevRight.xyz) / (zf * hz3vPrevFwd.w) - hz3vPrevShift.x, dot(dp, hz3vPrevUp.xyz) / (zf * hz3vPrevRight.w));
    const float2 qp = float2((ndc.x + 1.0) * 0.5 * hz3View.x, (1.0 - ndc.y) * 0.5 * hz3View.y) * hz3View.w;
    if (any(qp < float2(0.0, 0.0)) || any(qp > hz3View.xy * hz3View.w)) return c;
    const float4 h = clamp(Hz3Vol.SampleLevel(Hz3VolSamp, qp * hz3Tex.xy, 0.0), mn, mx);
    return lerp(h, c, hz3vPrevUp.w);
}
float4 haze3dcomp_fs(float4 pos : SV_Position) : SV_Target0 {
    const float2 px = pos.xy;
    const float3 r = hz3Ray(px);
    const float tP = r.y < -1e-4 ? min((hz3Eye.w - hz3Eye.y) / r.y, hz3View.z) : hz3View.z;
    const float2 g = hz3Eye.xz + r.xz * tP;
    const float fpP = max(length(ddx(g)), length(ddy(g)));
    const float2 h = px * hz3View.w - 0.5;
    const float2 b = floor(h), f = h - b;
    const float4 d00 = hz3Dark(b + float2(0.5, 0.5), g), d10 = hz3Dark(b + float2(1.5, 0.5), g);
    const float4 d01 = hz3Dark(b + float2(0.5, 1.5), g), d11 = hz3Dark(b + float2(1.5, 1.5), g);
    const float4 dm = lerp(lerp(d00, d10, f.x), lerp(d01, d11, f.x), f.y);
    const float d = saturate(dm.x), lit = saturate(dm.y);
    const float2 o4[4] = {float2(0.5, 0.5), float2(1.5, 0.5), float2(0.5, 1.5), float2(1.5, 1.5)};
    const float bw[4] = {(1.0 - f.x) * (1.0 - f.y), f.x * (1.0 - f.y), (1.0 - f.x) * f.y, f.x * f.y};
    float zl[4];
    [unroll] for (int i = 0; i < 4; ++i) {
        const float zz = Hz3Depth.SampleLevel(Hz3DepthSamp, (b + o4[i]) * hz3Tex.xy, 0.0).r;
        zl[i] = hz3Up.w * hz3View.z / (hz3View.z - zz * (hz3View.z - hz3Up.w));
    }
    const int ni = (f.x < 0.5 ? 0 : 1) + (f.y < 0.5 ? 0 : 2);
    const float kh = smoothstep(0.8, 0.98, d);
    float4 vm = float4(0.0, 0.0, 0.0, 0.0);
    float ws = 0.0;
    [unroll] for (int k = 0; k < 4; ++k) {
        const float wgt = bw[k] * (kh >= 1.0 ? 1.0 : lerp(exp(-abs(zl[k] - zl[ni]) / (0.03 * zl[ni])), 1.0, kh)) + 1e-5;
        vm += wgt * Hz3Vol.SampleLevel(Hz3VolSamp, (b + o4[k]) * hz3Tex.xy, 0.0);
        ws += wgt;
    }
    vm /= ws;
    const float A = saturate(vm.r);
    const float4 dust = hzExplored(dm.zw, fpP, Hz3Mask, Hz3MaskSamp);
    if (A < 0.002 && lit < 0.002 && d < 0.002) return dust;
    const float tc = max(vm.a * hz3View.z, 1.0);
    const float2 fh = normalize(hz3Fwd.xz + float2(1e-5, 0.0));
    const float2 pv = hz3Eye.xz + r.xz * tc + fh * (hz3Eye.y - hz3Eye.w + r.y * tc);
    const float2 pc = lerp(g, pv, 0.5);
    const float fp = fpP * clamp(tc / max(tP, 1.0), 0.25, 4.0) * lerp(2.2, 1.0, abs(hz3Fwd.y));
    const float3 pat = hazePattern(pc, fp, hzMotion(pc));
    const float3 veil = lerp(hzMid.rgb, hzHi.rgb, 0.45);
    HzOver o;
    o.rgb = (pat * vm.g + veil * (1.0 - vm.g)) * (vm.b * A);
    o.a = A;
    const float more = max(lit - o.a, 0.0);
    o.rgb += pat * more;
    o.a += more;
    if (d >= 0.999 && o.a >= 0.999) return float4(o.rgb / o.a, 1.0);
    o = hzOverExplored(hazeClearOver(o, hzClear(dm.zw), lit), dust);
    return float4(o.rgb, max(1.0 - (1.0 - o.a) / max(1.0 - lit, 1e-3), smoothstep(0.8, 0.98, d)));
}

// The sand smoke (3D Reimagined; docs/3d-mode.md "Sand smoke"; MSL twin kHaze3dPuff in haze_msl.hpp, where it is
// explained): haze3dpuff_vs one world-anchored puff per instance, haze3dpuff_fs its impostor at half resolution into two
// targets (weighted blended OIT), haze3dpuffc_fs their resolve over the scene (with fxc_vs).
cbuffer PuffVU : register(b0, space1) {
    float4 pfEye;     // xyz the camera (y relative to the camera's ground), w the camera's ground (world y)
    float4 pfFwd;     // xyz, w tan of half the horizontal field of view
    float4 pfRight;   // xyz, w tan of half the vertical field of view
    float4 pfUp;      // xyz, w near plane
    float4 pfView;    // x far plane, y the camera's distance, z the storm's clock (s), w the tallest puff's height (px)
    float4 pfGrid;    // xy the grid's first slot, z its slots per row, w the spacing (px)
    float4 pfWind;    // xy the wind (unit), zw the map's size (px)
    float4 pfRegion;  // the height texture: xy its world origin, zw its world size (px)
    float4 pfFlags;   // x the world beyond the map on, y the map edge fade on, z lifecycles per slot, w the alpha gain
    float4 pfSize;    // x / y the smallest / largest radius (px), z / w the shortest / longest life (s)
    float4 pfDisc[24];  // the own units' clear discs (HazeU's: render/storm_clear.hpp)
    float4 pfShift;     // x the stereo eye's NDC x shift (Camera3D::ndcShiftX; 0 mono)
};
Texture2D<float4> PfMask : register(t0, space0);
SamplerState PfMaskSamp : register(s0, space0);
Texture2D<float4> PfHgt : register(t1, space0);
SamplerState PfHgtSamp : register(s1, space0);
struct PfOut {
    float4 pos : SV_Position;
    float2 q : TEXCOORD0;
    float4 sd : TEXCOORD1;  // x spin (rad), yz seed, w erosion
    float4 dat : TEXCOORD2;
    float3 ax : TEXCOORD3;
    float3 ay : TEXCOORD4;
    float3 ctr : TEXCOORD5;
    float tint : TEXCOORD6;
};
float4 pfHash4(float2 c, float k) {
    float4 p4 = frac(float4(c.x, c.y, k, c.x + c.y * 1.37 + k * 3.11) * float4(0.1031, 0.1030, 0.0973, 0.1099));
    p4 += dot(p4, p4.wzxy + 33.33);
    return frac((p4.xxyz + p4.yzzw) * p4.zywx);
}
float3 pfMotion(float2 p, float t) {
    const float x1 = t * 0.029920 + hazeNoise(p * (1.0 / 980.0) + float2(11.3, 5.7)) * 6.2832;
    const float x2 = t * 0.018644 + hazeNoise(p * (1.0 / 1450.0) + float2(29.1, 3.3)) * 6.2832;
    const float te = 0.416667 * t + 0.0416667 * (33.42 * sin(x1) + 53.64 * sin(x2));
    const float y1 = t * 0.062832 + hazeNoise(p * (1.0 / 800.0) + float2(7.9, 41.3)) * 6.2832;
    const float y2 = t * 0.036960 + hazeNoise(p * (1.0 / 1920.0) + float2(53.1, 17.7)) * 6.2832;
    return float3(te, 4.138 * float2(sin(y1), -cos(y1)) + 3.788 * float2(sin(y2), -cos(y2)));
}
float pfDark(float2 q) {
    const float2 m = pfWind.zw;
    float s = PfMask.SampleLevel(PfMaskSamp, clamp(q, float2(0.0, 0.0), m) / m, 0.0).a;
    if (pfFlags.x > 0.5) s = max(s, hazeBeyond(length(max(max(-q, q - m), float2(0.0, 0.0)))));
    if (pfFlags.y > 0.5) {
        const float2 e = min(q, m - q);
        s = max(s, 1.0 - smoothstep(0.0, 16.0, min(e.x, e.y)));
    }
    return s;
}
PfOut haze3dpuff_vs(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    const float2 corners[6] = {float2(-1, -1), float2(1, -1), float2(1, 1), float2(-1, -1), float2(1, 1), float2(-1, 1)};
    const float2 c = corners[vid % 6];
    PfOut o;
    o.pos = float4(2.0, 2.0, 2.0, 1.0);
    o.q = c;
    o.sd = float4(0.0, 0.0, 0.0, 0.0);
    o.dat = float4(0.0, 0.0, 0.0, 0.0);
    o.ax = float3(0.0, 0.0, 0.0);
    o.ay = float3(0.0, 0.0, 0.0);
    o.ctr = float3(0.0, 0.0, 0.0);
    o.tint = 1.0;
    const uint K = uint(pfFlags.z), nx = uint(pfGrid.z);
    const uint slot = iid / K, k = iid - slot * K;
    const float2 cell = pfGrid.xy + float2(float(slot % nx), float(slot / nx));
    const float S = pfGrid.w, t = pfView.z;
    const float4 h0 = pfHash4(cell, float(k));
    const float life = lerp(pfSize.z, pfSize.w, h0.x);
    const float ph = t / life + h0.y + float(k) / float(K);
    const float inc = floor(ph), age = ph - inc;
    const float4 s1 = pfHash4(cell + float2(inc * 0.6180, inc * 0.3819), float(k) + 11.0);
    const float4 s2 = pfHash4(cell.yx + float2(inc * 0.4142, inc * 0.7320), float(k) + 23.0);
    const float2 base = (cell + 0.5 + (s1.xy - 0.5) * 0.9) * S;
    const float3 mN = pfMotion(base, t), mB = pfMotion(base, t - age * life);
    const float2 pos = base + (pfWind.xy * (mN.x - mB.x) + (mN.yz - mB.yz)) * 6.0;
    const float d = pfDark(pos);
    if (d < 0.85) return o;  // (smoke4: well on the storm's side of the soft band - no puff at a cliff on explored ground)
    const float e1 = 80.0, e2 = 160.0;
    const float r1 = min(min(pfDark(pos + float2(e1, 0.0)), pfDark(pos - float2(e1, 0.0))),
                         min(pfDark(pos + float2(0.0, e1)), pfDark(pos - float2(0.0, e1))));
    const float r2 = min(min(pfDark(pos + float2(e2, e2) * 0.7071), pfDark(pos - float2(e2, e2) * 0.7071)),
                         min(pfDark(pos + float2(e2, -e2) * 0.7071), pfDark(pos - float2(e2, -e2) * 0.7071)));
    const float deep = smoothstep(0.6, 1.0, min(d, r1));
    const float tall = lerp(0.25, 1.0, deep) * lerp(0.4, 1.0, smoothstep(0.75, 1.0, r2));
    // Billow towers and valleys: a slow world-space field (~8 cells, drifting with the wind, read at the puff's birth point)
    // piles the puffs into tall columns with lower, darker dust between them - the tops lit, the valleys in shadow.
    const float2 tq = (base - pfWind.xy * (mB.x * 6.0)) * (1.0 / 270.0);
    const float tower = smoothstep(0.3, 0.75, hazeNoise(tq + float2(13.7, 4.1)) * 0.7 + hazeNoise(tq * 2.3 + float2(2.9, 8.3)) * 0.3);
    const float env = smoothstep(0.0, 0.22, age) * (1.0 - smoothstep(0.6, 1.0, age));
    float alpha = env * smoothstep(0.85, 0.99, d) * lerp(0.55, 1.15, deep) * lerp(0.55, 1.0, lerp(tower, 1.0, 1.0 - deep)) * lerp(0.7, 1.0, s2.z) * pfFlags.w;
    if (alpha < 0.004) return o;
    const float R = lerp(pfSize.x, pfSize.y, s1.z) * lerp(0.6, 1.0, deep) * lerp(0.75, 1.15, tower * deep) * (0.78 + lerp(0.45, 0.3, deep) * age);
    const float kG = smoothstep(0.8, 0.98, d);
    const float hT = PfHgt.SampleLevel(PfHgtSamp, (pos - pfRegion.xy) / pfRegion.zw, 0.0).r * 512.0 - 64.0 - pfEye.w;
    const float gy = kG >= 1.0 ? 0.0 : lerp(hT, 0.0, kG);
    const float hf = (0.12 + 0.88 * tower) * (0.35 + 0.65 * s1.w) * tall;
    const float3 ctr = float3(pos.x, gy + R * 0.3 + pfView.w * hf + age * lerp(0.45, 0.15, deep) * R, pos.y);
    const float3 vdir = ctr - pfEye.xyz;
    const float zc = dot(vdir, pfFwd.xyz);
    {   // a puff standing at an own unit's clear disc mostly clear - by its place in the world
        float kc = 0.0;
        [loop] for (int di = 0; di < 24; ++di) {
            const float4 dq = pfDisc[di];
            if (dq.w <= 0.0) break;
            const float2 dd = pos - dq.xy;
            if (dot(dd, dd) < dq.w * dq.w) kc = max(kc, 1.0 - smoothstep(dq.z, dq.w, length(dd)));
        }
        alpha *= 1.0 - 0.9 * kc;
    }
    if (zc < pfUp.w) return o;
    alpha *= smoothstep(pfUp.w + 0.3 * R, pfUp.w + 1.5 * R, zc);  // (right in front of the eye: faded, never cut)
    if (alpha < 0.004) return o;
    const float3 vd = normalize(vdir);
    const float spin = s2.x * 6.2832 + t * (s2.y - 0.5) * lerp(0.22, 0.05, deep);
    const float3 a = float3(cos(spin), 0.0, sin(spin));
    float3 ax = a - dot(a, vd) * vd;
    ax = dot(ax, ax) > 1e-6 ? normalize(ax) : pfRight.xyz;
    const float3 ay = cross(vd, ax);
    const float3 W = ctr + (ax * c.x + ay * c.y) * R;
    const float3 rel = W - pfEye.xyz;
    const float z = max(dot(rel, pfFwd.xyz), pfUp.w);
    o.pos = float4(dot(rel, pfRight.xyz) / pfFwd.w - pfShift.x * z, dot(rel, pfUp.xyz) / pfRight.w, 0.5 * z, z);
    o.sd = float4(spin, s2.w * 7.31, s1.y * 5.17, age * (1.0 - deep) * 0.5);
    o.dat = float4(zc, R, alpha, saturate((ctr.y - gy) / (pfView.w + pfSize.y)));
    o.ax = ax;
    o.ay = ay;
    o.ctr = ctr;
    o.tint = 0.93 + 0.14 * s1.y;
    return o;
}
Texture3D<float4> PfNoise : register(t1, space2);  // the tiling 3D noise (the volume's)
SamplerState PfNoiseSamp : register(s1, space2);
cbuffer PuffFU : register(b2, space3) {
    float4 pffSun;   // xyz towards the light (unit), w the soft-particle fade (x radius)
    float4 pffMisc;  // x the camera's distance, y the OIT weight's depth scale (px per factor e)
};
struct PfTargets {
    float4 accum : SV_Target0;
    float4 reveal : SV_Target1;
};
PfTargets haze3dpuff_fs(PfOut i) {
    PfTargets o;
    o.accum = float4(0.0, 0.0, 0.0, 0.0);
    o.reveal = float4(0.0, 0.0, 0.0, 0.0);
    const float r2 = dot(i.q, i.q);
    if (r2 >= 1.0) return o;
    const float rr = sqrt(r2), bulge = sqrt(1.0 - r2);
    // The blob's shape from 3D noise on the sphere the impostor stands for, read in the puff's own frame (it turns with
    // the puff's spin, never with the camera): turning or tilting the view shows another side of the same blob.
    const float3 vd = normalize(i.ctr - hz3Eye.xyz);
    const float3 sp = i.ax * i.q.x + i.ay * i.q.y - vd * bulge;
    const float cs = cos(i.sd.x), sn = sin(i.sd.x);
    const float3 lp = float3(cs * sp.x - sn * sp.z, sp.y, sn * sp.x + cs * sp.z);
    const float3 sd3 = float3(i.sd.y, i.sd.z, i.sd.y + i.sd.z);
    const float nA = PfNoise.SampleLevel(PfNoiseSamp, lp * 0.2 + sd3, 0.0).r;
    const float nB = PfNoise.SampleLevel(PfNoiseSamp, lp * 0.42 + sd3 * 1.7 + 0.37, 0.0).r;
    const float edge = rr * (1.0 + (nA - 0.5) * 1.2 + (nB - 0.5) * 0.5);
    const float core = 1.0 - smoothstep(0.30, 0.90, edge - (nB - 0.5) * 0.25);
    float den = core * (0.7 + 0.45 * nB) + (1.0 - core) * smoothstep(0.58, 0.8, nB * 0.65 + nA * 0.35) * 0.3 * (1.0 - smoothstep(0.7, 0.95, rr));
    den *= 1.0 - smoothstep(0.82, 0.98, rr);
    den = saturate((den - i.sd.w) / max(1.0 - i.sd.w, 0.05));  // (edge puffs erode into wisps as they age)
    if (den < 0.004) return o;
    const float R = i.dat.y;
    // (the impostor's front 0.4 x radius before its centre: a puff whose centre lies behind a hill does not show over its crest)
    const float zf = i.dat.x - R * 0.25 * bulge;
    const float2 q = i.pos.xy;
    const float3 r = hz3Ray(q / hz3View.w);
    const float zd = Hz3Depth.SampleLevel(Hz3DepthSamp, q * hz3Tex.xy, 0.0).r;
    const float n = hz3Up.w, f = hz3View.z;
    float zs = f, dHit = hz3Tex.z;
    float2 P = float2(0.0, 0.0);
    if (zd < 0.99999) {
        zs = n * f / (f - zd * (f - n));
        P = hz3Eye.xz + r.xz * zs;
        dHit = hz3Shroud(P).x;
    }
    const float zFloor = r.y < -1e-4 ? (hz3Eye.w - hz3Eye.y) / r.y : f;
    const float kEnd = smoothstep(0.8, 0.98, dHit);
    const float zEnd = min(kEnd >= 1.0 ? zFloor : lerp(zs, zFloor, kEnd), f);
    const float soft = saturate((zEnd - zf) / (pffSun.w * R * 0.6 + 6.0));
    const float a = saturate(den * i.dat.z * soft);
    if (a < 0.002) return o;
    // (the billows' relief: the blurred density's slope bends the sphere's normal - lumps lit on their sun side)
    // (the billows' relief: the noise's slope across the blob bends the sphere's normal - lumps lit on their sun side)
    // (the noise's slope across the quad from the screen derivatives - chain rule through q's own: no extra samples)
    const float2 nq = float2(ddx(nB), ddy(nB));
    const float2 qx = ddx(i.q), qy = ddy(i.q);
    const float det = qx.x * qy.y - qx.y * qy.x;
    const float2 gq = abs(det) > 1e-8 ? float2(qy.y * nq.x - qx.y * nq.y, -qy.x * nq.x + qx.x * nq.y) / det : float2(0.0, 0.0);
    const float gx = clamp(gq.x * 0.6, -2.5, 2.5), gy = clamp(gq.y * 0.6, -2.5, 2.5);
    const float3 nrm = normalize(sp - vd * 0.15 - (i.ax * gx + i.ay * gy) * 0.35);
    const float dif = saturate(dot(nrm, pffSun.xyz) * 0.55 + 0.45);
    const float under = saturate(-nrm.y);
    const float Lb = saturate(0.70 * dif + 0.45 * i.dat.w - 0.12 - 0.25 * under);
    // (thin dust - a puff's rim, the gaps between puffs where only rims overlap - takes a light mid tone: never dark lines)
    const float L = lerp(0.56, Lb, smoothstep(0.12, 0.65, den));
    // (the dust's tones by the light, and a brightness range of its own: the dusk / night tones lie close together)
    float3 col = (L < 0.5 ? lerp(hzLo.rgb, hzMid.rgb, L * 2.0) : lerp(hzMid.rgb, hzHi.rgb, (L - 0.5) * 2.0)) * (0.62 + 0.62 * L);
    col *= i.tint;
    if (hzFlash.w > 0.0) {
        // Lit from inside: the puffs round the strike glow, the thin dust most (light through it).
        const float2 dl = i.ctr.xz - hzFlash.xy;
        const float rf = dot(dl, dl) / (hzFlash.z * hzFlash.z);
        if (rf < 1.0) col += hzFlashCol.rgb * (hzFlash.w * (1.0 - rf) * (1.0 - rf) * exp(-1.9 * rf) * (0.7 + 0.9 * (1.0 - den)) * (0.7 + 0.3 * dif) * 1.3);
        // The bolt seen through the dust: its channel where this pixel's view ray meets the storm's floor (the base draws
        // it there, with the same wobble), soft and diffused by the dust in front - never hidden behind the puffs.
        if (hzFlashCol.a > 0.0) {
            const float2 g = hz3Eye.xz + r.xz * zFloor;
            const float2 dg = g - hzFlash.xy;
            const float rg = dot(dg, dg) / (hzFlash.z * hzFlash.z);
            if (rg < 1.0) {
                const float2 pb = g + (float2(hazeNoise(g * (1.0 / 13.0) + 3.7), hazeNoise(g * (1.0 / 13.0) + 41.2)) - 0.5) * 11.0 +
                                  (float2(hazeNoise(g * (1.0 / 37.0) + 9.1), hazeNoise(g * (1.0 / 37.0) + 77.7)) - 0.5) * 22.0;
                float dm = 1e9, db = 1e9;
                for (int k = 0; k < 7; ++k) dm = min(dm, hzSeg(pb, hzBoltPt(k), hzBoltPt(k + 1)));
                for (int k = 8; k < 11; ++k) db = min(db, hzSeg(pb, hzBoltPt(k), hzBoltPt(k + 1)));
                const float core = exp(-dm * dm / 36.0) + 0.55 * exp(-db * db / 22.0);
                const float halo = exp(-min(dm, db * 1.4) / 20.0);
                col += (hzFlashCol.rgb * 2.4 + 0.3) * (hzFlashCol.a * (1.0 - rg) * (1.0 - rg) * (core * 0.8 + halo * 0.35) * (0.5 + 0.5 * (1.0 - den)));
            }
        }
    }
    const float wgt = exp(clamp((zEnd - zf) / pffMisc.y, 0.0, 6.0)) * a;
    o.accum = float4(col * a, a) * wgt;
    o.reveal = float4(a, a, a, a);
    return o;
}
Texture2D<float4> PfcAccum : register(t0, space2);
SamplerState PfcAccumSamp : register(s0, space2);
Texture2D<float4> PfcReveal : register(t1, space2);
SamplerState PfcRevealSamp : register(s1, space2);
Texture2D<float4> PfcDepth : register(t2, space2);
SamplerState PfcDepthSamp : register(s2, space2);
cbuffer PuffCU : register(b2, space3) {
    float4 pfcScale;  // xy a low-res texel's size in full-res px, zw the low-res targets' size (texels)
    float4 pfcDepth;  // xy 1 / the full-res depth's size, z near plane, w far plane
};
// (the depth as the puffs see it - the storm's floor under full shroud: pfDepthAt in haze_msl.hpp)
float pfDepthAt(float2 q) {
    const float z = PfcDepth.SampleLevel(PfcDepthSamp, q * pfcDepth.xy, 0.0).r;
    const float3 r = hz3Ray(q);
    const float f = pfcDepth.w;
    const float zFloor = r.y < -1e-4 ? min((hz3Eye.w - hz3Eye.y) / r.y, f) : f;
    if (z >= 0.99999) return zFloor;
    const float zs = pfcDepth.z * f / (f - z * (f - pfcDepth.z));
    const float k = smoothstep(0.8, 0.98, hz3Shroud(hz3Eye.xz + r.xz * zs).x);
    return k >= 1.0 ? zFloor : lerp(zs, zFloor, k);
}
Texture2D<float4> PfcZlo : register(t4, space2);  // (the resolve: pfDepthAt at each low-res texel's centre)
SamplerState PfcZloSamp : register(s4, space2);
float4 haze3dpfz_fs(float4 pos : SV_Position) : SV_Target0 {
    const float z = pfDepthAt((floor(pos.xy) + 0.5) * pfcScale.xy);
    return float4(z, z, z, z);
}
float4 haze3dpuffc_fs(float4 pos : SV_Position) : SV_Target0 {
    const float2 px = pos.xy;
    const float zp = pfDepthAt(px);
    const float2 h = px / pfcScale.xy - 0.5;
    const float2 b = floor(h + 0.5);
    float4 sum = float4(0.0, 0.0, 0.0, 0.0);
    float ws = 0.0;
    [unroll] for (int k = 0; k < 9; ++k) {
        const float2 o = float2(float(k % 3) - 1.0, float(k / 3) - 1.0);
        const float2 t = clamp(b + o, float2(0.0, 0.0), pfcScale.zw - 1.0);
        const float zl = PfcZlo.Load(int3(int2(t), 0)).r;
        const float2 dd = t - h;
        const float w = exp(-dot(dd, dd) * 1.6) * (exp(-abs(zl - zp) / (0.015 * zp + 1.0)) + 1e-6);
        const float cov = 1.0 - PfcReveal.Load(int3(int2(t), 0)).r;
        const float4 A = PfcAccum.Load(int3(int2(t), 0));
        sum += w * float4(A.rgb / max(A.a, 1e-5) * cov, cov);
        ws += w;
    }
    const float4 r = sum / max(ws, 1e-12);
    if (r.a < 0.002) return float4(0.0, 0.0, 0.0, 0.0);
    return r;
}
// The puffs' mask eased over time (haze3dsm_fs in haze_msl.hpp).
Texture2D<float4> SmCur : register(t0, space2);
SamplerState SmCurSamp : register(s0, space2);
Texture2D<float4> SmPrev : register(t1, space2);
SamplerState SmPrevSamp : register(s1, space2);
cbuffer SmoothU : register(b0, space3) {
    float4 smK;  // x the frame's time (s), y the slow return factor, z 1 = history valid, w a linear step
};
float4 haze3dsm_fs(float4 pos : SV_Position) : SV_Target0 {
    const int3 q = int3(int2(pos.xy), 0);
    const float c = SmCur.Load(q).a;
    if (smK.z < 0.5 || c >= 0.999) return float4(c, c, c, c);
    const float p = SmPrev.Load(q).a;
    const float2 fq = float2(q.xy);
    const float nz = hazeNoise(fq * (1.0 / 5.3) + 3.1) * 0.65 + hazeNoise(fq * (1.0 / 1.9) + 8.7) * 0.35;
    const float kx = exp(-smK.x / (0.75 * (0.45 + 1.1 * nz)));
    const float d = c < p ? max(c, c + (p - c) * kx - smK.w) : min(c, c + (p - c) * smK.y + smK.w * 0.1);
    return float4(d, d, d, d);
}
