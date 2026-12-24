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

struct Skin9 {float4x4 model;float4 skin;float4 drive;};
cbuffer Prev9:register(b0,space1){float4x4 view9[2];float4 dims9;Skin9 pair9[40];};
static uint current9;

// GPU skinning (docs/3d-models.md "Animation"): vertex storage buffer 0 (SPIR-V set 0, DXIL
// t0 space0) = the joint palette, column-major matrices as 4 float4 columns each; a vertex = the
// weighted sum of its (up to) four joints' matrices applied to it (v.w = 1 points, 0 directions).
// (A ByteAddressBuffer, as the light grids: SDL_gpu's Direct3D 12 backend makes every storage buffer view RAW -
// R32_TYPELESS, stride 0 - and a StructuredBuffer read through a raw view is undefined: NVIDIA tolerates it, AMD does
// not (SDL issue #12200; the AMD "no 3D battlefield on Direct3D 12" of #7). Same bytes and layout; SPIR-V maps it to
// the same storage buffer.)
ByteAddressBuffer ModelPalette : register(t0, space0);
float4 Skinned(float4 j, float4 w, float4 v) {
    if (pair9[current9].skin.x < 0.0 || w.x + w.y + w.z + w.w < 0.001) return v;
    const int base = int(pair9[current9].skin.x + 0.5);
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
    if (pair9[current9].skin.y < 0.5 || y <= 0.0) return y;
    const float t = pair9[current9].skin.y - 1.0;
    const float bh = max(pair9[current9].skin.z, 1.0) * 0.25;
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
    if (pair9[current9].drive.x < 0.5 || t.w > 0.0) return;
    const int kind = int(t.x * 255.0 + 0.5);
    if (kind < 1 || kind > 3) return;
    const float x = (t.y * 255.0 * 256.0 + t.z * 255.0) / 256.0 - 128.0;
    const float dist = pair9[current9].drive.y - pair9[current9].drive.z * x;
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
    if (pair9[current9].skin.w > 0.5) {  // Assemble (pbr.z = cut edge, pbr.w = seam glow for the fragment shaders)
        const float4 m = Skinned(i.joints, i.weights, float4(i.pos, 1.0));
        const float4 mn = Skinned(i.joints, i.weights, float4(i.nrm, 0.0));
        const Assembled as = Assemble(m.xyz, mn.xyz, i.apart, i.atime, pair9[current9].skin.w - 1.0);
        const float4 w = mul(pair9[current9].model, float4(as.p, 1.0));
        o.pos = mul(view9[current9&1u], w);
        o.wpos = w.xyz;
        o.nrm = mul(pair9[current9].model, float4(as.n, 0.0)).xyz;
        o.pbr.zw = float2(as.edge, as.seam);
    } else {
        float3 p = i.pos, gn = i.nrm;
        DriveGear(p, gn, i.apart, i.atime);
        float4 m = Skinned(i.joints, i.weights, float4(p, 1.0));
        float k;
        m.y = UnfoldY(m.y, k);
        const float4 w = mul(pair9[current9].model, m);
        o.pos = mul(view9[current9&1u], w);
        o.wpos = w.xyz;
        float4 mn = Skinned(i.joints, i.weights, float4(gn, 0.0));
        mn.y /= k;
        o.nrm = mul(pair9[current9].model, mn).xyz;
    }
    o.uv = i.uv;
    o.color = i.color;
    o.params = i.params;
    return o;
}


#define GEOM9
// 한 프레임 앞의 위치를 현재 보이는 표면에 대응시킨다. 단위는 렌더 픽셀, +Y는 아래.
struct Output9 {
    float4 pos : SV_Position;
    float4 now : TEXCOORD0;
    float4 old : TEXCOORD1;
    nointerpolation float valid : TEXCOORD2;
    nointerpolation float2 extent : TEXCOORD3;
};
#ifdef GEOM9
Output9 velocity9_vs(MVIn i,uint instance:SV_InstanceID){
    Output9 o;
    current9=instance*2;
    o.pos=model_vs(i).pos;
    o.now=o.pos;
    current9++;
    o.old=model_vs(i).pos;
    o.valid=pair9[current9].drive.w;
    o.extent=dims9.xy;
    return o;
}
#else
float4 velocity9_fs(Output9 i):SV_Target0 {
    if(i.valid<0.0 || i.old.w<0.00001 || i.now.w<0.00001)return float4(0,0,0,-1);
    float2 delta=(i.old.xy/i.old.w-i.now.xy/i.now.w)*float2(0.5,-0.5)*i.extent;
    return float4(delta,i.old.z/i.old.w,i.valid);
}
#endif
